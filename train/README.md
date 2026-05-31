# PyTorch half-size DTLN-AEC training

This directory contains the PyTorch training path for a compact DTLN-AEC model.
The reference `dtln_aec_128` TFLite pair uses two recurrent stages with 128
units per layer and state tensors shaped `[1, 2, 128, 2]`; this implementation
keeps the same 512 sample block length, 128 sample shift, and two-stage
frequency/time-domain flow, but reduces the recurrent hidden size to 64.

## Data

Recommended expandable source:

- `richiejp/aec-challenge-16k` on Hugging Face, a 16 kHz lossless FLAC/tar
  conversion of Microsoft AEC Challenge data. It contains real recordings and
  synthetic AEC components. Keep `--max-gb <= 100`.

Small local smoke data:

```powershell
uv run python -m train.prepare_synthetic --out-dir data/synthetic --examples 128 --seconds 4
```

Optional capped download:

```powershell
uv run python -m train.download_data --out-dir data/raw/aec-challenge-16k --extract-dir data/full/aec-challenge-16k --max-gb 100 --extract
```

This downloads directly to the local workspace and extracts tar shards for
training. Increase or restrict `--pattern` as needed; keep `--max-gb <= 100`.
If Hugging Face Hub stalls, use the curl downloader with visible progress and
resume support:

```powershell
uv run python -m train.download_full_data_direct --extract --jobs 4
```

Temporary storage-first flow:

```bash
bash train/download_full_data_to_storage.sh /mydata/download/corpus/aec-challenge-16k 8
```

Then mount that storage path on the Windows workstation and sync locally with
multi-threaded `robocopy`:

```powershell
powershell -ExecutionPolicy Bypass -File train/sync_from_storage.ps1 -StorageDir Z:\aec-challenge-16k -LocalRawDir data/raw/aec-challenge-16k -ExtractDir data/full/aec-challenge-16k -Threads 16 -Extract
```

Additional augmentation corpora stay below the 100 GB training-data budget:

| Corpus | Role | Approx. archive size |
| --- | --- | ---: |
| AEC Challenge 16 kHz | supervised baseline | 17 GB |
| LibriSpeech train-clean-100 + train-clean-360 | English speech | 28 GB |
| AISHELL-1 | Mandarin speech | 15 GB |
| MUSAN | noise | 11 GB |
| RIRS_NOISES | room impulse responses and noise | 1.3 GB |

Download the additional corpora on `storage`, then copy them to the workstation:

```bash
bash train/storage_download_aug_corpora.sh /mydata/download/corpus/aec-augmentation 3
```

```powershell
powershell -ExecutionPolicy Bypass -File train/sync_aug_corpora_from_storage.ps1 -Jobs 4
```

After extracting the archives, create expandable supervised mixtures. Increase
`--examples` without changing the training code:

```powershell
uv run python -m train.generate_augmented_aec --speech-dir data/corpora/LibriSpeech/train-clean-100 --speech-dir data/corpora/LibriSpeech/train-clean-360 --speech-dir data/corpora/aishell-1 --noise-dir data/corpora/musan --rir-dir data/corpora/rirs-noises --out-dir data/full/aec-augmentation --examples 20000
```

The generator also creates balanced double-talk, far-end single-talk, and
near-end single-talk scenarios, near-end room paths, nonlinear echo, and delays
up to 250 ms. The current expanded dataset was generated with:

```powershell
uv run python -m train.generate_augmented_aec --speech-dir data/corpora/LibriSpeech/train-clean-100 --speech-dir data/corpora/LibriSpeech/train-clean-360 --speech-dir data/corpora/aishell-1 --noise-dir data/corpora/musan --rir-dir data/corpora/rirs-noises --out-dir data/full/aec-augmentation-v2 --examples 30000 --seed 3105
```

## Train

The project locks PyTorch to CUDA 13.0 wheels from the Aliyun mirror, so normal
`uv sync` keeps the GPU build:

```powershell
powershell -ExecutionPolicy Bypass -File train/install_cuda_torch.ps1
```

```powershell
uv run python -m train.train_torch --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_v3_gpu --epochs 30 --batch-size 128 --num-workers 4 --device cuda
```

Checkpoints are written to `best.pt`, `last.pt`, and stable
`best_epoch_XXXX.pt` files. `best_checkpoint.txt` points to the best stable
checkpoint. The default `--resume auto` resumes from `last.pt` when present.

Python logging writes to the console and appends to `out-dir/train.log`.
Progress, average loss, throughput, epoch loss, learning rate, and checkpoint
events are recorded. The default interval is 10 batches and can be changed:

```powershell
uv run python -m train.train_torch --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_v3_gpu --epochs 40 --batch-size 128 --num-workers 4 --device cuda --log-every-batches 5
```

Use `--log-file train/logs/custom.log` to write to a separate log path.

Recommended staged training:

```powershell
# Stage 1: learn broad synthetic echo, room, language, and noise variation.
uv run python -m train.train_torch --data-dir data/full/aec-augmentation --out-dir train/runs/half_dtln_aug_pretrain --epochs 30 --batch-size 128 --num-workers 4 --device cuda

# Stage 2: combine augmentation data with challenge-style supervised data.
uv run python -m train.train_torch --data-dir data/full/aec-augmentation --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_aug_mix --init-checkpoint train/runs/half_dtln_aug_pretrain/best.pt --epochs 20 --batch-size 128 --num-workers 4 --device cuda

# Stage 3: fine-tune on challenge-style data using a lower learning rate.
uv run python -m train.train_torch --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_aec_finetune --init-checkpoint train/runs/half_dtln_aug_mix/best.pt --epochs 10 --batch-size 128 --num-workers 4 --device cuda --lr 0.0001
```

Scenario-balanced v2 adaptation from the staged model:

```powershell
uv run python -m train.train_torch --data-dir data/full/aec-augmentation-v2 --out-dir train/runs/half_dtln_aug_v2_adapt --init-checkpoint train/runs/half_dtln_aec_finetune/best.pt --epochs 20 --batch-size 256 --num-workers 4 --device cuda --lr 0.0002

uv run python -m train.train_torch --data-dir data/full/aec-augmentation-v2 --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_aug_v2_mix --init-checkpoint train/runs/half_dtln_aug_v2_adapt/best.pt --epochs 12 --batch-size 256 --num-workers 4 --device cuda --lr 0.0001

uv run python -m train.train_torch --data-dir data/full/aec-challenge-16k --out-dir train/runs/half_dtln_aug_v2_finetune --init-checkpoint train/runs/half_dtln_aug_v2_mix/best.pt --epochs 8 --batch-size 256 --num-workers 4 --device cuda --lr 0.00005
```

Recommended single-model refinement:

```powershell
uv run python -m train.train_torch --data-dir data/full/aec-augmentation-v2 --out-dir train/runs/single_dtln_h64_aug_v2_refine --init-checkpoint train/runs/half_dtln_aug_v2_adapt/best.pt --resume none --epochs 12 --batch-size 256 --hidden-size 64 --num-workers 4 --device cuda --lr 0.00005
```

## Infer audio_samples

```powershell
uv run python -m train.infer_torch --checkpoint train/runs/half_dtln_gpu/best.pt --in-dir audio_samples --out-dir train/outputs/half_dtln_gpu_audio_samples --device cuda
```

Inference always runs one trained checkpoint. Model blending is intentionally
not supported:

```powershell
uv run python -m train.infer_torch --checkpoint train/runs/half_dtln_aug_v2_adapt/best.pt --in-dir audio_samples --out-dir train/outputs/half_dtln_aug_v2_adapt_audio_samples --device cuda
```

Run the original 128-unit TFLite model for comparison:

```powershell
uv run python -m train.infer_tflite128 --in-dir audio_samples --out-dir train/outputs/tflite128_audio_samples
```

## Evaluate with AECMOS

```powershell
uv run python -m train.evaluate --enh-dir train/outputs/half_dtln_gpu_audio_samples --ref-dir audio_samples --csv train/outputs/half_dtln_gpu_eval.csv
```

Evaluate the original 128-unit TFLite baseline with the same segmented AECMOS
path:

```powershell
uv run python -m train.evaluate --enh-dir train/outputs/tflite128_audio_samples --enh-suffix _tflite128_processed.wav --ref-dir audio_samples --csv train/outputs/tflite128_segmented_eval.csv
```

The evaluator reports AECMOS `echo_mos` and `deg_mos` via `speechmos` when its
ONNX models are available, plus local ERLE and SI-SDR against existing
`*_processed.wav` references when present. Long files are split into 19.5
second windows so the whole recording is scored instead of only the first 20
seconds. The CSV includes the mean, minimum, and number of AECMOS segments. Use
`--aecmos-window-seconds` and `--aecmos-hop-seconds` to adjust segmentation.
