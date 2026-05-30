from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from train.data import AECDataset
from train.model import CompactDTLNAEC, count_parameters


def atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_best_checkpoint(ckpt: dict, out_dir: Path, epoch: int) -> None:
    stable_path = out_dir / f"best_epoch_{epoch:04d}.pt"
    atomic_torch_save(ckpt, stable_path)
    (out_dir / "best_checkpoint.txt").write_text(stable_path.name + "\n", encoding="utf-8")
    try:
        atomic_torch_save(ckpt, out_dir / "best.pt")
    except PermissionError as exc:
        print(f"warning: could not update best.pt ({exc}); use {stable_path.name}")


def si_sdr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    scale = (pred * target).sum(dim=-1, keepdim=True) / (target.square().sum(dim=-1, keepdim=True) + eps)
    projection = scale * target
    noise = pred - projection
    ratio = projection.square().sum(dim=-1) / (noise.square().sum(dim=-1) + eps)
    loss = -10.0 * torch.log10(ratio + eps)
    active = target.square().mean(dim=-1) > 1e-6
    return loss[active].mean() if active.any() else pred.new_zeros(())


def spectral_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(512, device=pred.device, dtype=pred.dtype)
    pred_mag = torch.stft(pred, 512, 128, window=window, return_complex=True).abs()
    target_mag = torch.stft(target, 512, 128, window=window, return_complex=True).abs()
    return nn.functional.l1_loss(torch.log1p(pred_mag), torch.log1p(target_mag))


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, l1: nn.Module) -> torch.Tensor:
    relative_l1 = (pred - target).abs().mean(dim=-1) / (target.abs().mean(dim=-1) + 0.01)
    return l1(pred, target) + 0.1 * relative_l1.mean() + 0.025 * si_sdr_loss(pred, target) + 0.1 * spectral_loss(pred, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the half-size PyTorch DTLN-AEC model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out-dir", type=Path, default=Path("train/runs/half_dtln"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--segment-seconds", type=float, default=4.0)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto' resumes from out-dir/last.pt when present, 'none' starts fresh, or pass a checkpoint path.",
    )
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = AECDataset(args.data_dir, segment_seconds=args.segment_seconds)
    val_dataset = AECDataset(args.data_dir, segment_seconds=args.segment_seconds, random_segments=False)
    val_size = max(1, int(0.1 * len(train_dataset)))
    train_size = len(train_dataset) - val_size
    split_gen = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(train_dataset), generator=split_gen).tolist()
    train_set = Subset(train_dataset, indices[:train_size])
    val_set = Subset(val_dataset, indices[train_size:])
    device = torch.device(args.device)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = CompactDTLNAEC(hidden_size=args.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    l1 = nn.L1Loss()
    best_val = float("inf")
    history = []
    start_epoch = 1

    resume_path: Path | None
    if args.resume == "none":
        resume_path = None
    elif args.resume == "auto":
        resume_path = args.out_dir / "last.pt"
    else:
        resume_path = Path(args.resume)

    if resume_path and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        history = list(ckpt.get("history", []))
        best_val = float(ckpt.get("best_val", min((row["val_loss"] for row in history), default=float("inf"))))
        start_epoch = int(ckpt.get("epoch", len(history))) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    print(f"Train examples={len(train_set)} val={len(val_set)} params={count_parameters(model):,} device={device}")
    if start_epoch > args.epochs:
        print(f"Checkpoint already reached epoch {start_epoch - 1}; target epochs={args.epochs}")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch} train"):
            mic = batch["mic"].to(device, non_blocking=True)
            lpb = batch["lpb"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            pred = model(mic, lpb)
            loss = reconstruction_loss(pred, target, l1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_loss += loss.item() * mic.shape[0]
        train_loss /= max(1, len(train_set))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"epoch {epoch} val"):
                mic = batch["mic"].to(device, non_blocking=True)
                lpb = batch["lpb"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                pred = model(mic, lpb)
                loss = reconstruction_loss(pred, target, l1)
                val_loss += loss.item() * mic.shape[0]
        val_loss /= max(1, len(val_set))
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        ckpt = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "best_val": min(best_val, val_loss),
            "config": {
                "hidden_size": args.hidden_size,
                "block_len": model.block_len,
                "block_shift": model.block_shift,
            },
            "history": history,
        }
        atomic_torch_save(ckpt, args.out_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            save_best_checkpoint(ckpt, args.out_dir, epoch)


if __name__ == "__main__":
    main()
