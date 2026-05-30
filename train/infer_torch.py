from __future__ import annotations

import argparse
from pathlib import Path

import torch

from train.data import read_mono, write_wav
from train.model import CompactDTLNAEC, LegacyCompactDTLNAEC


def load_model(checkpoint: Path, device: torch.device) -> CompactDTLNAEC:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_class = LegacyCompactDTLNAEC if "frame_decoder.weight" in ckpt["model"] else CompactDTLNAEC
    model = model_class(
        hidden_size=int(cfg.get("hidden_size", 64)),
        block_len=int(cfg.get("block_len", 512)),
        block_shift=int(cfg.get("block_shift", 128)),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def process_pair(
    model: CompactDTLNAEC,
    mic_path: Path,
    out_path: Path,
    device: torch.device,
    secondary_model: CompactDTLNAEC | None = None,
    primary_weight: float = 1.0,
) -> None:
    lpb_path = mic_path.with_name(mic_path.name.replace("_mic.wav", "_lpb.wav"))
    if not lpb_path.exists():
        raise FileNotFoundError(f"Missing loopback file for {mic_path}: {lpb_path}")
    mic = torch.from_numpy(read_mono(mic_path)).to(device)
    lpb = torch.from_numpy(read_mono(lpb_path)).to(device)
    with torch.no_grad():
        enhanced = model(mic.unsqueeze(0), lpb.unsqueeze(0)).squeeze(0).cpu().numpy()
        if secondary_model is not None:
            secondary = secondary_model(mic.unsqueeze(0), lpb.unsqueeze(0)).squeeze(0).cpu().numpy()
            enhanced = primary_weight * enhanced + (1.0 - primary_weight) * secondary
    write_wav(out_path, enhanced)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch half-size DTLN-AEC inference.")
    parser.add_argument("--checkpoint", type=Path, default=Path("train/runs/half_dtln/best.pt"))
    parser.add_argument("--secondary-checkpoint", type=Path)
    parser.add_argument("--primary-weight", type=float, default=1.0)
    parser.add_argument("--in-dir", type=Path, default=Path("audio_samples"))
    parser.add_argument("--out-dir", type=Path, default=Path("train/outputs/half_dtln_audio_samples"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    secondary_model = load_model(args.secondary_checkpoint, device) if args.secondary_checkpoint else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mic_path in sorted(args.in_dir.rglob("*_mic.wav")):
        out_name = mic_path.name.replace("_mic.wav", "_torch_half_processed.wav")
        out_path = args.out_dir / out_name
        process_pair(model, mic_path, out_path, device, secondary_model, args.primary_weight)
        print(out_path)


if __name__ == "__main__":
    main()
