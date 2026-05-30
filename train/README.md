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

## Infer audio_samples

```powershell
uv run python -m train.infer_torch --checkpoint train/runs/half_dtln_gpu/best.pt --in-dir audio_samples --out-dir train/outputs/half_dtln_gpu_audio_samples --device cuda
```

For the current sample set, the best AECMOS balance uses 25% of the conservative
time-mask model and 75% of the stronger-suppression legacy model:

```powershell
uv run python -m train.infer_torch --checkpoint train/runs/half_dtln_v3_gpu/best.pt --secondary-checkpoint train/runs/half_dtln_full_gpu/best.pt --primary-weight 0.25 --in-dir audio_samples --out-dir train/outputs/half_dtln_blend025_audio_samples --device cuda
```

## Evaluate with AECMOS

```powershell
uv run python -m train.evaluate --enh-dir train/outputs/half_dtln_gpu_audio_samples --ref-dir audio_samples --csv train/outputs/half_dtln_gpu_eval.csv
```

The evaluator reports AECMOS `echo_mos` and `deg_mos` via `speechmos` when its
ONNX models are available, plus local ERLE and SI-SDR against existing
`*_processed.wav` references when present.
