from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from train.data import AECDataset
from train.model import CompactDTLNAEC, count_parameters


LOGGER = logging.getLogger("train_torch")


def setup_logging(log_file: Path, log_level: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(console)
    LOGGER.addHandler(file_handler)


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
        LOGGER.warning("Could not update best.pt (%s); use %s", exc, stable_path.name)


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
    parser.add_argument("--data-dir", type=Path, action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("train/runs/half_dtln"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--segment-seconds", type=float, default=4.0)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-file", type=Path, help="Log path. Defaults to out-dir/train.log.")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-every-batches", type=int, default=10)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize model weights for a new training stage.")
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto' resumes from out-dir/last.pt when present, 'none' starts fresh, or pass a checkpoint path.",
    )
    args = parser.parse_args()
    args.data_dir = args.data_dir or [Path("data/synthetic")]
    return args


def run_epoch(
    *,
    epoch: int,
    phase: str,
    loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    l1: nn.Module,
    opt: torch.optim.Optimizer | None,
    log_every_batches: int,
) -> float:
    training = opt is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    started = time.monotonic()
    batches = len(loader)

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(loader, start=1):
            mic = batch["mic"].to(device, non_blocking=True)
            lpb = batch["lpb"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            pred = model(mic, lpb)
            loss = reconstruction_loss(pred, target, l1)
            if training:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            batch_samples = mic.shape[0]
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples
            should_log = batch_index == 1 or batch_index == batches or batch_index % max(1, log_every_batches) == 0
            if should_log:
                elapsed = time.monotonic() - started
                LOGGER.info(
                    "progress epoch=%d phase=%s batch=%d/%d samples=%d avg_loss=%.6f elapsed_sec=%.1f samples_per_sec=%.1f",
                    epoch,
                    phase,
                    batch_index,
                    batches,
                    total_samples,
                    total_loss / max(1, total_samples),
                    elapsed,
                    total_samples / max(elapsed, 1e-6),
                )
    return total_loss / max(1, total_samples)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_file or args.out_dir / "train.log", args.log_level)
    LOGGER.info("args %s", json.dumps(vars(args), ensure_ascii=False, default=str, sort_keys=True))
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
        LOGGER.info("Resumed from %s at epoch %d", resume_path, start_epoch)
    elif args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        LOGGER.info("Initialized model weights from %s", args.init_checkpoint)

    LOGGER.info(
        "dataset train_examples=%d val_examples=%d params=%d device=%s",
        len(train_set),
        len(val_set),
        count_parameters(model),
        device,
    )
    if start_epoch > args.epochs:
        LOGGER.info("Checkpoint already reached epoch %d; target epochs=%d", start_epoch - 1, args.epochs)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.monotonic()
        LOGGER.info("epoch_start epoch=%d/%d lr=%.8f", epoch, args.epochs, opt.param_groups[0]["lr"])
        train_loss = run_epoch(
            epoch=epoch,
            phase="train",
            loader=train_loader,
            model=model,
            device=device,
            l1=l1,
            opt=opt,
            log_every_batches=args.log_every_batches,
        )
        val_loss = run_epoch(
            epoch=epoch,
            phase="val",
            loader=val_loader,
            model=model,
            device=device,
            l1=l1,
            opt=None,
            log_every_batches=args.log_every_batches,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "elapsed_sec": time.monotonic() - epoch_started,
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(row)
        LOGGER.info("epoch_end %s", json.dumps(row, ensure_ascii=False, sort_keys=True))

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
        LOGGER.info("checkpoint_saved path=%s", args.out_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            save_best_checkpoint(ckpt, args.out_dir, epoch)
            LOGGER.info("best_checkpoint_saved epoch=%d val_loss=%.6f", epoch, val_loss)


if __name__ == "__main__":
    main()
