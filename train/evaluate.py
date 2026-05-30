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


def maybe_aecmos(lpb: Path, mic: Path, enh: Path) -> dict[str, float | str]:
    try:
        from speechmos import aecmos
    except Exception as exc:
        return {"aecmos_status": f"unavailable: {exc}"}
    talk_type = infer_talk_type(mic.name)
    try:
        result = aecmos.run(
            {"lpb": str(lpb), "mic": str(mic), "enh": str(enh)},
            sr=16000,
            talk_type=talk_type,
            return_df=False,
        )
        return {
            "aecmos_echo": float(result["echo_mos"]),
            "aecmos_deg": float(result["deg_mos"]),
            "aecmos_talk_type": result["talk_type"] or "scenarioless",
            "aecmos_status": "ok",
        }
    except Exception as exc:
        return {"aecmos_status": f"failed: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate processed AEC outputs, including AECMOS.")
    parser.add_argument("--enh-dir", type=Path, default=Path("train/outputs/half_dtln_audio_samples"))
    parser.add_argument("--ref-dir", type=Path, default=Path("audio_samples"))
    parser.add_argument("--csv", type=Path, default=Path("train/outputs/half_dtln_eval.csv"))
    args = parser.parse_args()

    rows = []
    for enh in sorted(args.enh_dir.rglob("*_torch_half_processed.wav")):
        mic_name = enh.name.replace("_torch_half_processed.wav", "_mic.wav")
        mic = args.ref_dir / mic_name
        lpb = args.ref_dir / mic_name.replace("_mic.wav", "_lpb.wav")
        target = args.ref_dir / mic_name.replace("_mic.wav", "_processed.wav")
        if not mic.exists() or not lpb.exists():
            continue
        mic_audio = read_mono(mic)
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
        row.update(maybe_aecmos(lpb, mic, enh))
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
