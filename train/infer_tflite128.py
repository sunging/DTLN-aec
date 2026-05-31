from __future__ import annotations

import argparse
from pathlib import Path

from ai_edge_litert import interpreter as tflite

from run_aec import process_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the original DTLN-AEC 128-unit TFLite baseline.")
    parser.add_argument("--model", type=Path, default=Path("pretrained_models/dtln_aec_128"))
    parser.add_argument("--in-dir", type=Path, default=Path("audio_samples"))
    parser.add_argument("--out-dir", type=Path, default=Path("train/outputs/tflite128_audio_samples"))
    args = parser.parse_args()

    interpreter_1 = tflite.Interpreter(model_path=str(args.model) + "_1.tflite")
    interpreter_1.allocate_tensors()
    interpreter_2 = tflite.Interpreter(model_path=str(args.model) + "_2.tflite")
    interpreter_2.allocate_tensors()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for mic_path in sorted(args.in_dir.rglob("*_mic.wav")):
        out_name = mic_path.name.replace("_mic.wav", "_tflite128_processed.wav")
        out_path = args.out_dir / out_name
        process_file(interpreter_1, interpreter_2, str(mic_path), str(out_path))
        print(out_path)


if __name__ == "__main__":
    main()
