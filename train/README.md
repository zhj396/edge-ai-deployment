# `train/` — COCO Subset and YOLOv8s Training

Build and analyze the COCO 12-class subset, then train a YOLOv8s baseline or
a three-stage model. Both training runs save checkpoints in their Ultralytics
run directories.

See the training guide for commands, the local reference dataset, and
evaluation settings. [`docs/TRAINING.md`](../docs/TRAINING.md)

| Script | Stage | Role | Env |
|--------|-------|------|-----|
| `dataset/build_coco_subset.py` | 1. build | COCO 2017 → 12-class subset with default image budgets of 12k train and 1k val → YOLO labels + `data.yaml` | local CPU |
| `dataset/analyze_dataset.py` | 2. measure | per-class counts, imbalance ratio, long-tail split, train↔val KL divergence, plots → `data/analysis_results/` | local CPU |
| `train_baseline.py` | 3a. baseline | Single-stage SGD fine-tuning with final validation and a results tarball. | Kaggle GPU |
| `train_staged/train.py` | 3b. experiment | Three-stage AdamW training with class weights in B/C. | Single GPU in the reference configuration |
| `requirements.txt` | — | Install dataset build, analysis, and training dependencies with `pip install -r train/requirements.txt`. Training uses `ultralytics==8.4.114`. | local CPU / Kaggle |

## Environments

The dataset tools run locally on CPU. The training path defaults target a
Kaggle dataset mount. Set `--src-data` for the baseline and `data.src` for the
staged entry point to choose a subset. Set `train.device=[0]` for the staged
reference configuration.
