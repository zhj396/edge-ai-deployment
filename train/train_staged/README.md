# `train_staged/` — Three-Stage Long-Tail Training

From the repository root, use
`python train/train_staged/train.py --config train/train_staged/config.yaml`.
Set `data.src` to the subset directory and use `--stage` to select A, B, C, or
all three stages. The checked-in config leaves `train.device` unset, so every
visible GPU is used, with DDP when more than one is present. The reference
configuration selects a single GPU with `train.device=[0]`.

To train directly from a Kaggle mount, set `data.src` and `data.dst` to the same
subset directory under `/kaggle/input`. Keep `data.yaml` under `/kaggle/working`.
Ultralytics can read the labels even when its label cache directory is read-only.

The training guide covers the stage settings in §5 and the reference
evaluation in §6. [`docs/TRAINING.md`](../../docs/TRAINING.md)
