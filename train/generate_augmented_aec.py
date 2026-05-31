from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from train.data import SAMPLE_RATE, write_wav


def audio_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in {".wav", ".flac"})


def read_resampled(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        audio = resample_poly(audio, sample_rate, sr).astype(np.float32)
    return np.asarray(audio, dtype=np.float32)


def segment(audio: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    if len(audio) < samples:
        repeats = (samples + len(audio) - 1) // max(1, len(audio))
        audio = np.tile(audio, repeats)
    start = int(rng.integers(0, max(1, len(audio) - samples + 1)))
    return audio[start : start + samples].copy()


def scaled(signal: np.ndarray, rms: float) -> np.ndarray:
    return signal * (rms / (np.sqrt(np.mean(signal**2)) + 1e-8))


def synthesize(
    *,
    near_path: Path,
    far_path: Path,
    noise_path: Path,
    rir_path: Path,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    near = segment(read_resampled(near_path), samples, rng)
    far = segment(read_resampled(far_path), samples, rng)
    noise = segment(read_resampled(noise_path), samples, rng)
    rir = read_resampled(rir_path)
    rir = rir[: min(len(rir), SAMPLE_RATE)]
    rir /= np.sqrt(np.sum(rir**2)) + 1e-8

    near = scaled(near, 10 ** (rng.uniform(-28, -16) / 20))
    far = scaled(far, 10 ** (rng.uniform(-24, -12) / 20))
    echo = fftconvolve(far, rir, mode="full")[:samples].astype(np.float32)
    echo = scaled(echo, (np.sqrt(np.mean(near**2)) + 1e-8) * 10 ** (rng.uniform(-8, 12) / 20))
    noise = scaled(noise, (np.sqrt(np.mean(near**2)) + 1e-8) * 10 ** (-rng.uniform(10, 35) / 20))
    delay = int(rng.uniform(0.0, 0.12) * SAMPLE_RATE)
    if delay:
        echo = np.pad(echo, (delay, 0))[:samples]
    mic = near + echo + noise
    peak = max(1.0, float(np.max(np.abs(mic))) / 0.99)
    return mic / peak, far / peak, near / peak


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate scalable supervised AEC mixtures.")
    parser.add_argument("--speech-dir", type=Path, action="append", required=True)
    parser.add_argument("--noise-dir", type=Path, required=True)
    parser.add_argument("--rir-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=20000)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    speech = [path for root in args.speech_dir for path in audio_files(root)]
    noise = audio_files(args.noise_dir)
    rir = audio_files(args.rir_dir)
    if len(speech) < 2 or not noise or not rir:
        raise ValueError(f"Need speech>=2, noise>=1, rir>=1; got {len(speech)}, {len(noise)}, {len(rir)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    samples = int(args.seconds * SAMPLE_RATE)
    manifest = args.out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as writer:
        for index in range(args.examples):
            near_path, far_path = rng.choice(speech, size=2, replace=False)
            noise_path = rng.choice(noise)
            rir_path = rng.choice(rir)
            mic, lpb, near = synthesize(
                near_path=near_path,
                far_path=far_path,
                noise_path=noise_path,
                rir_path=rir_path,
                samples=samples,
                rng=rng,
            )
            stem = f"aug_{index:07d}"
            write_wav(args.out_dir / f"{stem}_mic.wav", mic)
            write_wav(args.out_dir / f"{stem}_lpb.wav", lpb)
            write_wav(args.out_dir / f"{stem}_near.wav", near)
            writer.write(
                json.dumps(
                    {"stem": stem, "near": str(near_path), "far": str(far_path), "noise": str(noise_path), "rir": str(rir_path)},
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (index + 1) % 100 == 0 or index + 1 == args.examples:
                print(f"generated {index + 1}/{args.examples}", flush=True)


if __name__ == "__main__":
    main()
