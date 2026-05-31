from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


SAMPLE_RATE = 16000


@dataclass(frozen=True)
class AECExample:
    mic: Path
    lpb: Path
    target: Path


def read_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        raise ValueError(f"{path} has sample rate {sr}; expected {sample_rate}.")
    return audio.astype(np.float32)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak * 0.99
    sf.write(path, audio, sample_rate)


def _speech_like(rng: np.random.Generator, samples: int, sr: int) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / sr
    signal = np.zeros(samples, dtype=np.float32)
    cursor = 0
    while cursor < samples:
        seg_len = int(rng.uniform(0.08, 0.45) * sr)
        gap = int(rng.uniform(0.02, 0.25) * sr)
        end = min(samples, cursor + seg_len)
        f0 = rng.uniform(90, 260)
        phase = rng.uniform(0, 2 * math.pi)
        for harmonic in range(1, 7):
            amp = (1.0 / harmonic) * rng.uniform(0.35, 1.0)
            signal[cursor:end] += amp * np.sin(2 * math.pi * f0 * harmonic * t[cursor:end] + phase)
        env = np.hanning(max(4, (end - cursor) * 2))[: end - cursor]
        signal[cursor:end] *= env
        cursor = end + gap
    signal += 0.015 * rng.standard_normal(samples).astype(np.float32)
    peak = np.max(np.abs(signal)) + 1e-8
    return (0.45 * signal / peak).astype(np.float32)


def _random_echo(rng: np.random.Generator, far: np.ndarray, sr: int) -> np.ndarray:
    taps = int(rng.uniform(0.08, 0.42) * sr)
    rir = np.zeros(taps, dtype=np.float32)
    delay = int(rng.uniform(0.01, 0.08) * sr)
    for _ in range(rng.integers(5, 18)):
        pos = min(taps - 1, delay + int(rng.exponential(0.04) * sr))
        rir[pos] += rng.uniform(0.05, 0.6) * ((-1.0) ** rng.integers(0, 2))
    decay = np.exp(-np.arange(taps) / rng.uniform(0.04, 0.18) / sr).astype(np.float32)
    rir *= decay
    echo = np.convolve(far, rir, mode="full")[: len(far)]
    echo *= rng.uniform(0.25, 0.9) / (np.max(np.abs(echo)) + 1e-8)
    return echo.astype(np.float32)


def generate_synthetic_dataset(
    out_dir: Path,
    examples: int = 128,
    seconds: float = 4.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    samples = int(seconds * sample_rate)
    for idx in range(examples):
        near = _speech_like(rng, samples, sample_rate)
        far = _speech_like(rng, samples, sample_rate)
        echo = _random_echo(rng, far, sample_rate)
        noise = rng.uniform(0.001, 0.018) * rng.standard_normal(samples).astype(np.float32)
        mic = near + echo + noise
        stem = f"synthetic_{idx:06d}"
        write_wav(out_dir / f"{stem}_near.wav", near, sample_rate)
        write_wav(out_dir / f"{stem}_lpb.wav", far, sample_rate)
        write_wav(out_dir / f"{stem}_mic.wav", mic, sample_rate)


def discover_examples(root: Path) -> list[AECExample]:
    examples: list[AECExample] = []
    for mic in sorted(root.rglob("*_mic.wav")) + sorted(root.rglob("*_mic.flac")):
        stem = mic.name.rsplit("_mic", 1)[0]
        lpb = mic.with_name(stem + "_lpb" + mic.suffix)
        candidates = [
            mic.with_name(stem + "_near" + mic.suffix),
            mic.with_name(stem + "_target" + mic.suffix),
            mic.with_name(stem + "_mic_c" + mic.suffix),
        ]
        target = next((p for p in candidates if p.exists()), None)
        if lpb.exists() and target is not None:
            examples.append(AECExample(mic=mic, lpb=lpb, target=target))

    # Hugging Face `richiejp/aec-challenge-16k` synthetic shards use this
    # component naming after extraction.
    for mic in sorted(root.rglob("nearend_mic_fileid_*.flac")):
        fileid = mic.stem.rsplit("_", 1)[-1]
        lpb = mic.with_name(f"farend_speech_fileid_{fileid}.flac")
        target = mic.with_name(f"nearend_speech_fileid_{fileid}.flac")
        if lpb.exists() and target.exists():
            examples.append(AECExample(mic=mic, lpb=lpb, target=target))
    return examples


class AECDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        root: Path | list[Path],
        segment_seconds: float = 4.0,
        sample_rate: int = SAMPLE_RATE,
        random_segments: bool = True,
    ) -> None:
        roots = [root] if isinstance(root, Path) else root
        self.examples = [example for item in roots for example in discover_examples(item)]
        if not self.examples:
            raise ValueError(f"No paired AEC examples found under {roots}.")
        self.segment_samples = int(segment_seconds * sample_rate)
        self.sample_rate = sample_rate
        self.random_segments = random_segments

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ex = self.examples[index]
        mic = read_mono(ex.mic, self.sample_rate)
        lpb = read_mono(ex.lpb, self.sample_rate)
        target = read_mono(ex.target, self.sample_rate)
        length = min(len(mic), len(lpb), len(target))
        mic, lpb, target = mic[:length], lpb[:length], target[:length]
        if length < self.segment_samples:
            pad = self.segment_samples - length
            mic = np.pad(mic, (0, pad))
            lpb = np.pad(lpb, (0, pad))
            target = np.pad(target, (0, pad))
        elif length > self.segment_samples:
            if self.random_segments:
                start = random.randint(0, length - self.segment_samples)
            else:
                start = 0
            end = start + self.segment_samples
            mic, lpb, target = mic[start:end], lpb[start:end], target[start:end]
        return {
            "mic": torch.from_numpy(mic.copy()),
            "lpb": torch.from_numpy(lpb.copy()),
            "target": torch.from_numpy(target.copy()),
        }
