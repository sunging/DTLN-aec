from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from train.data import read_mono


def erle_db(mic: np.ndarray, enh: np.ndarray, eps: float = 1e-8) -> float:
    return float(10.0 * np.log10((np.mean(mic**2) + eps) / (np.mean(enh**2) + eps)))


def si_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    est = est - np.mean(est)
    ref = ref - np.mean(ref)
    scale = np.sum(est * ref) / (np.sum(ref**2) + eps)
    target = scale * ref
    noise = est - target
    return float(10.0 * np.log10((np.sum(target**2) + eps) / (np.sum(noise**2) + eps)))


def infer_talk_type(name: str) -> str | None:
    lower = name.lower()
    if "doubletalk" in lower or "_dt_" in lower:
        return "dt"
    if "nearend_singletalk" in lower:
        return "nst"
    if "farend_singletalk" in lower:
        return "st"
    return None


def audio_segments(
    lpb: np.ndarray,
    mic: np.ndarray,
    enh: np.ndarray,
    *,
    window_samples: int,
    hop_samples: int,
) -> list[dict[str, np.ndarray]]:
    length = min(len(lpb), len(mic), len(enh))
    if length <= window_samples:
        starts = [0]
    else:
        starts = list(range(0, length - window_samples + 1, hop_samples))
        last_start = length - window_samples
        if starts[-1] != last_start:
            starts.append(last_start)

    segments = []
    for start in starts:
        end = min(length, start + window_samples)
        sample = {}
        for key, audio in (("lpb", lpb), ("mic", mic), ("enh", enh)):
            chunk = audio[start:end]
            if len(chunk) < window_samples:
                chunk = np.pad(chunk, (0, window_samples - len(chunk)))
            sample[key] = np.clip(chunk, -1.0, 1.0).astype(np.float32)
        segments.append(sample)
    return segments


def maybe_aecmos(
    lpb_audio: np.ndarray,
    mic_audio: np.ndarray,
    enh_audio: np.ndarray,
    *,
    mic_name: str,
    window_seconds: float,
    hop_seconds: float,
) -> dict[str, float | int | str]:
    try:
        from speechmos import aecmos
    except Exception as exc:
        return {"aecmos_status": f"unavailable: {exc}"}
    talk_type = infer_talk_type(mic_name)
    try:
        segments = audio_segments(
            lpb_audio,
            mic_audio,
            enh_audio,
            window_samples=int(window_seconds * 16000),
            hop_samples=int(hop_seconds * 16000),
        )
        results = aecmos.run(
            segments,
            sr=16000,
            talk_type=talk_type,
            return_df=False,
        )
        echo = np.asarray([result["echo_mos"] for result in results], dtype=np.float32)
        deg = np.asarray([result["deg_mos"] for result in results], dtype=np.float32)
        return {
            "aecmos_echo": float(np.mean(echo)),
            "aecmos_echo_min": float(np.min(echo)),
            "aecmos_deg": float(np.mean(deg)),
            "aecmos_deg_min": float(np.min(deg)),
            "aecmos_segments": len(results),
            "aecmos_talk_type": results[0]["talk_type"] or "scenarioless",
            "aecmos_status": "ok",
        }
    except Exception as exc:
        return {"aecmos_status": f"failed: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate processed AEC outputs, including AECMOS.")
    parser.add_argument("--enh-dir", type=Path, default=Path("train/outputs/half_dtln_audio_samples"))
    parser.add_argument("--ref-dir", type=Path, default=Path("audio_samples"))
    parser.add_argument("--csv", type=Path, default=Path("train/outputs/half_dtln_eval.csv"))
    parser.add_argument("--enh-suffix", default="_torch_half_processed.wav")
    parser.add_argument("--aecmos-window-seconds", type=float, default=19.5)
    parser.add_argument("--aecmos-hop-seconds", type=float, default=19.5)
    args = parser.parse_args()
    if args.aecmos_window_seconds <= 0 or args.aecmos_hop_seconds <= 0:
        raise ValueError("AECMOS window and hop seconds must be positive.")
    if args.aecmos_window_seconds >= 20.0:
        raise ValueError("AECMOS window seconds must stay below speechmos's 20-second internal limit.")

    rows = []
    for enh in sorted(args.enh_dir.rglob(f"*{args.enh_suffix}")):
        mic_name = enh.name.removesuffix(args.enh_suffix) + "_mic.wav"
        mic = args.ref_dir / mic_name
        lpb = args.ref_dir / mic_name.replace("_mic.wav", "_lpb.wav")
        target = args.ref_dir / mic_name.replace("_mic.wav", "_processed.wav")
        if not mic.exists() or not lpb.exists():
            continue
        mic_audio = read_mono(mic)
        lpb_audio = read_mono(lpb)
        enh_audio = read_mono(enh)
        n = min(len(mic_audio), len(enh_audio))
        row: dict[str, float | str] = {
            "file": enh.name,
            "erle_db": erle_db(mic_audio[:n], enh_audio[:n]),
        }
        if target.exists():
            target_audio = read_mono(target)
            m = min(n, len(target_audio))
            row["si_sdr_vs_existing_processed_db"] = si_sdr_db(enh_audio[:m], target_audio[:m])
        row.update(
            maybe_aecmos(
                lpb_audio,
                mic_audio,
                enh_audio,
                mic_name=mic.name,
                window_seconds=args.aecmos_window_seconds,
                hop_seconds=args.aecmos_hop_seconds,
            )
        )
        rows.append(row)
        print(row)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
