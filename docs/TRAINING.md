# Training — COCO 12-Class Subset (YOLOv8s)

> This guide covers **dataset build → analysis → baseline → staged long-tail
> training**. The handoff consists of the trained YOLOv8s checkpoint, the 12-class
> subset, and the validation protocol in §6.

Two environments, split by stage:

- **Dataset build + analysis** (`train/dataset/`) runs **locally on CPU** — no GPU
  required. Install the local dependencies with `pip install -r train/dataset/requirements.txt`.
  Both scripts use relative paths by default.
- **Training** (`train/train_baseline.py`, `train/train_staged/`) runs on **Kaggle
  Tesla T4 ×2** (12 h/session limit; provision the notebook with
  `pip install -r train/requirements.txt` in the first cell before executing either
  training script — it pins `ultralytics==8.4.114`, the exact release the whole pipeline
  is validated against; do **not** `pip install -U ultralytics`, which floats to the
  latest release and silently drifts the environment away from the validated pin. The
  native `class_weights` hook the injection relies on only exists in ultralytics >= 8.4).
  One Kaggle dataset upload backs the runs: both training scripts read the same
  `coco-subset` slug (inner dir `coco_subset_12cls/`) — `train/train_baseline.py` via its
  `SRC_DATA` default, `train/train_staged/config.yaml` via `data.src`. The default
  `/kaggle/...` paths target the Kaggle environment; override them for other hosts.

Choose a new or empty staging destination for the first training run. A populated
destination can be refreshed once its dataset ownership and file inventory are
verified. Reuse requires matching SHA-256 file contents. Keep other files outside
the staging destination.

§5 documents the class-weight injection mechanism. The heavyweight training
dependencies (`ultralytics`, `imagehash`) stay out of the default test
suite, and the scripts are linted under the same `flake8` gate as the rest of the
repo. The one deliberate exception: `tests/test_train_staged_retry.py` loads
`train_staged/utils.py` in isolation (numpy/torch only, no ultralytics) to cover
the retry/resume state machine.

---

## 1. Pipeline

```
COCO 2017 (full)
   │  train/dataset/build_coco_subset.py   target 12k train + 1k val, 12 classes,
   │                                       phash dedup + ResNet-18 embedding diversity,
   │                                       person-cap & multi-label control, val matched
   │                                       to train distribution → YOLO format + data.yaml
   ▼
coco_subset_12cls/
   │  train/dataset/analyze_dataset.py     per-class instance counts, imbalance ratio,
   │                                       long-tail head/tail split, train↔val KL
   │                                       divergence, distribution plots
   ▼
diagnosis: moderate long tail (max/min ≈ 8.03) — motivates the staged schedule
   │
   ├─ train/train_baseline.py        single-stage SGD fine-tune — the FINAL
   │                                 checkpoint producer (measured results in §6)
   │
   └─ train/train_staged/            three-stage (A/B/C) AdamW training with custom
                                     class weights — the long-tail experiment;
                                     measured results in §6
   ▼
yolov8s.pt (12 cls, baseline run) + the validation subset and recorded metrics
```

---

## 2. Dataset construction (`train/dataset/build_coco_subset.py`)

12 classes: `person, bicycle, car, bus, truck, motorcycle, dog, cat, chair, bottle,
backpack, traffic light`.

Selection controls (why the subset is not a random sample):

- **Class quotas** — `size/12 × 1.2` per class, long-tail classes ×1.5, `person` capped
  at 18 % of the set. The cap is the stop rule of the person-primary sampling pass
  (person appears in a large fraction of COCO images; bounding it keeps usable budget
  for the remaining 11 classes); person instances carried by images selected under
  another primary class are not capped by it (realized person total: §3). At the 12k
  default this yields quotas of 1200 (normal classes), 1500 (the 9 tail classes),
  and 2160 (person) — the realized train distribution is in §3.
- **phash dedup** — perceptual-hash Hamming distance < threshold (default 6) drops
  near-duplicates. Hashes are packed into one `uint64` array and scanned with a
  vectorized XOR + popcount lookup (see implementation notes below); a candidate's
  hash is registered **only on accept**, so rejected images never block
  near-duplicates of themselves.
- **Embedding diversity** — ResNet-18 (pretrained, penultimate layer, L2-normalized)
  cosine similarity > 0.9 against already-selected images rejects visually redundant
  picks. For a cache inside the output directory, the working copy is checkpointed
  beside that directory and published with the completed dataset. A retry reuses
  the saved embeddings. The default published cache is `embed_cache.npy`.
- **person pollution control** — an image whose primary class is not `person` but which
  carries `person` and more than 2 annotation instances is skipped (the guard counts
  instances, duplicates included — not distinct classes; the multi-label cap below is
  the distinct-class check).
- **Multi-label cap** — ≤ 4 distinct classes per image.
- **Val mirrors train** — val quotas are derived from the realized train distribution
  (floor 30/class), with a look-ahead guard rejecting picks that would push any class
  over 1.3× its quota (prevents val distribution blow-up).

Output: `images/{train,val}`, `labels/{train,val}` (YOLO format), `data.yaml`. A build
publishes a complete subset directory with a `.dataset-build.json` inventory.
A rebuild checks the inventory before replacing the directory. Use a new or empty
`--out_root` for an older build without an inventory, and keep extra files outside
the output directory. The sampling targets are upper bounds and the filters can
yield fewer images.

```bash
# --coco_root defaults to ./data/COCO (annotations/ + train2017/ + val2017/)
# --train_size / --val_size / --phash_th default to 12000 / 1000 / 6
python train/dataset/build_coco_subset.py --out_root data/coco_subset_12cls
```

`--seed` (default 42) seeds the RNG for reproducible selection.

### Implementation notes

- `FastDedup.add()` registers a hash only on accept and `is_dup()` is a pure check, so
  the dedup set always equals the accepted set — a candidate rejected by a downstream
  filter never blocks near-duplicates of itself.
- The vectorized Hamming scan preserves brute-force semantics (same greedy order, same
  threshold). Each duplicate check is one vectorized scan over the packed hashes; a
  per-pair Python `ImageHash` loop is O(N²) comparisons at the 12k scale.
- The ResNet-18 embedding similarity check is O(N²) numpy over a growing list — an
  acceptable cost at the 12k scale.

## 3. Dataset analysis (`analyze_dataset.py`)

Run on the built subset; writes to a **hardcoded `data/analysis_results/`** (relative
to the cwd, independent of `--root`): four plots, `results.json`, and a `report.txt`
with the printed analysis. Both splits must contain valid labeled instances before
the script writes a report. Bounding boxes must have positive dimensions and fit
inside the image. Polygons must have at least three normalized coordinate pairs
and enclose a positive area. Label errors include the path and line number.
Class names are read from the subset's `data.yaml` when present (both list- and
mapping-style `names`); the hardcoded 12-class list is only a fallback for subsets
without one.

```bash
python train/dataset/analyze_dataset.py --root data/coco_subset_12cls
```

The tables below describe the subset used in the recorded runs in §6.

### Train distribution (20,816 instances)

| ID | Class         | Count | Percent |
|----|---------------|-------|---------|
| 0  | person        | 3152  | 15.14 % |
| 1  | bicycle       | 878   | 4.22 %  |
| 2  | car           | 4481  | 21.53 % |
| 3  | bus           | 1291  | 6.20 %  |
| 4  | truck         | 1670  | 8.02 %  |
| 5  | motorcycle    | 1419  | 6.82 %  |
| 6  | dog           | 1527  | 7.34 %  |
| 7  | cat           | 1521  | 7.31 %  |
| 8  | chair         | 1200  | 5.76 %  |
| 9  | bottle        | 1618  | 7.77 %  |
| 10 | backpack      | 558   | 2.68 %  |
| 11 | traffic light | 1501  | 7.21 %  |

### Val distribution (1,126 instances)

| ID | Class         | Count | Percent |
|----|---------------|-------|---------|
| 0  | person        | 196   | 17.41 % |
| 1  | bicycle       | 30    | 2.66 %  |
| 2  | car           | 279   | 24.78 % |
| 3  | bus           | 62    | 5.51 %  |
| 4  | truck         | 92    | 8.17 %  |
| 5  | motorcycle    | 70    | 6.22 %  |
| 6  | dog           | 78    | 6.93 %  |
| 7  | cat           | 74    | 6.57 %  |
| 8  | chair         | 70    | 6.22 %  |
| 9  | bottle        | 93    | 8.26 %  |
| 10 | backpack      | 10    | 0.89 %  |
| 11 | traffic light | 72    | 6.39 %  |

### Diagnosis

- **Imbalance ratio (max/min):** train **8.03**, val **27.90** — moderate long tail;
  val is more skewed than train (backpack drops to 0.89 %).
- **KL(train ‖ val) = 0.0213** — val distribution tracks train closely enough for
  reliable model selection.
- **Head classes:** car, person (~37 % of train instances). **Tail classes:**
  backpack (2.68 %, worst), bicycle (4.22 %).

This diagnosis is the direct input to the staged design below: the tail classes get
custom class weights and a progressively stronger `cls` loss gain.

---

## 4. Baseline training (`train_baseline.py`)

Single-stage fine-tune of pretrained `yolov8s.pt`: **SGD**, `lr0=0.008`, 200 epochs
(`patience=80`), `imgsz=640`, `batch=16`, loss weights `box=7.5, dfl=1.5` (Ultralytics
defaults) with `cls` raised to 1.2 (Ultralytics default is 0.5), strong augmentation
(`mosaic=0.8, mixup=0.05, copy_paste=0.2`). Copy-Paste for bounding-box labels
flips an object's rectangular crop horizontally and adds a matching box and
class at the mirrored location. The sampler skips crops containing another
annotated object and placements overlapping an existing or pasted box.
For bbox labels, `copy_paste` is the probability of selecting each eligible
crop. Set it to `0.0` to disable Copy-Paste. Polygon labels use Ultralytics'
mask-based Copy-Paste.
`--seed` (default 42) seeds Python, NumPy, and PyTorch and passes the same value to
Ultralytics for training. The baseline enables deterministic cuDNN operations.
Ends by packaging `runs/` into a tarball for download from the Kaggle notebook. Every
`TrainConfig` field has a matching CLI flag (`--epochs`, `--imgsz`, `--batch`, `--lr0`,
`--mosaic`, …) that overrides the dataclass default (mirrors the staged script's
argparse override pattern; omitted flags leave the config values untouched).

Role in the project: single-stage reference without class weighting — same subset, same
backbone. Per the unified evaluation in §6, it is the **final checkpoint producer**.

Usage (from the repo root; the script's path defaults are Kaggle paths — other hosts
pass them by flag, no code edit):

```bash
pip install -r train/requirements.txt                  # pins ultralytics==8.4.114
python train/train_baseline.py                         # config defaults as documented above
python train/train_baseline.py --epochs 100 --batch 8  # any TrainConfig flag overrides its default
python train/train_baseline.py --src-data /path/to/coco_subset_12cls \
                               --dst-data /tmp/coco_subset_12cls \
                               --data-yaml /tmp/coco_subset.yaml \
                               --pretrained yolov8s.pt      # non-Kaggle path overrides
```

## 5. Staged long-tail training (`train_staged/`) — the long-tail experiment

> Measured outcome: see §6. The mechanism documentation below describes the three-stage
> design.

Module layout: `train.py` (entry + final val/visualization), `trainer.py` (per-stage
`YOLO.train` orchestration and the per-rank detection trainer), `dataset.py` (Kaggle
dataset staging and `data.yaml` generation), `utils.py` (seed,
device, config override, logging, failure-safe `safe_run` with `on_retry` hook,
`checkpoint_retry_runner` for resume-on-retry, `log_environment` version-drift guard),
`config.yaml` (all stage/optimizer/augmentation params).

### Custom class weights (computed from train label frequencies, smoothed + normalized)

Computed at runtime from the training dataloader's validated labels on each rank
(inverse-frequency `1/(count+ε)^0.7`, normalized to mean 1 over classes with labeled
instances). Missing classes have a neutral weight of 1. Values below are rounded to 2
decimals — the exact 4-decimal list from the run is in the §6 run log.

```python
custom_class_weights = [
    0.56,   # 0 person
    1.38,   # 1 bicycle
    0.44,   # 2 car
    1.05,   # 3 bus
    0.88,   # 4 truck
    0.98,   # 5 motorcycle
    0.93,   # 6 dog
    0.94,   # 7 cat
    1.11,   # 8 chair
    0.90,   # 9 bottle
    1.89,   # 10 backpack   ← largest boost (worst tail class)
    0.95,   # 11 traffic light
]
```

Stage A uses unweighted classification loss. B/C set `cls_pw=0.7` and run
`StageDetectionTrainer.set_class_weights()` on each training rank. The hook uses
the loaded labels to compute mean-normalized weights and attaches them to the
unwrapped `DetectionModel` before the loss criterion is initialized. The DDP
launcher imports the trainer class in each worker. Ultralytics stores `cls_pw` in
the checkpoint configuration, so the same hook runs with the stage's power
during resume.

`v8DetectionLoss` reshapes the model's `class_weights` and multiplies the
per-class BCE loss by those weights.

### Three-stage schedule

| Param                    | Stage A (warm-up) | Stage B (main)          | Stage C (refine) | Trend & rationale |
|--------------------------|-------------------|-------------------------|------------------|-------------------|
| epochs                   | 50                | 100                     | 70               | — |
| freeze                   | `[0]` (light)     | none                    | none             | warm-up protects pretrained stem |
| box                      | 8.0               | 7.5                     | 7.0              | high→low: establish box regression first, then yield to classification |
| cls                      | 1.35              | 1.75                    | 2.10             | low→high: progressively force attention on tail classes (with custom weights) |
| dfl                      | 1.3               | 1.7                     | 2.0              | rising: sharper box-boundary distributions late, helps small objects (backpack, bottle) |
| mosaic                   | 0.90              | 0.85                    | 0.75             | strong→weak augmentation: explore early, converge on near-real distribution late |
| mixup                    | 0.15              | 0.10                    | 0.05             | same |
| copy_paste               | 0.35              | 0.28                    | 0.18             | bbox crop sampling probability |
| degrees                  | 12.0              | 8.0                     | 5.0              | rotation: explore early, avoid distorting object shapes late |
| scale                    | 0.60              | 0.55                    | 0.50             | small-object friendly, tapered |
| shear                    | 2.0               | 1.5                     | 1.0              | same |
| hsv_s / hsv_v            | 0.70 / 0.40       | 0.60 / 0.38             | 0.50 / 0.35      | photometric noise tapered |
| hsv_h, translate, fliplr | 0.015, 0.1, 0.5   | (global, not per-stage) |                  | symmetric classes dominate → keep fliplr |

Optimizer: **AdamW**, `lr0=0.0015`, cosine LR, `weight_decay=5e-4`, 3-epoch warm-up;
`imgsz=768`, `batch=16`, `multi_scale=0.5` (±50% size range — in ultralytics ≥8.4
`multi_scale` is a float fraction of `imgsz`; the legacy boolean `True` maps to ±100%
and can shrink inputs to a 1×1 feature map, crashing BatchNorm on single-image DDP
tail batches), `seed=42`. In the full schedule, stages B and C initialize from
the previous stage's `best.pt`.

On failure, `checkpoint_retry_runner` checks the actual trainer's `weights/last.pt`
for the current stage. A new checkpoint with optimizer state and epochs remaining
continues the same stage via `YOLO(last.pt).train(resume=True)`. When that checkpoint
is unavailable, the retry initializes the stage again from its input weights.

Monitoring heuristic applied when tuning: **Precision dropping fast → lower `cls`/`dfl`;
Recall improving slowly → raise `cls` toward 2.2–2.4.**

### Usage

```bash
pip install -r train/requirements.txt  # from repo root — pins ultralytics==8.4.114
cd train/train_staged
python train.py                                    # all three stages
python train.py --stage B --lr0 0.0012 stages.B.cls=2.2  # single stage + overrides
                                                         # NOTE: bare --cls applies to ALL three stages
                                                         # (see train/train_staged/utils.py); use the
                                                         # dotted-key form stages.<X>.cls=... to scope.
python train.py --stage C stages.C.cls=2.3         # dotted config overrides
                                                   # NOTE: a single-stage run starts from
                                                   # model.base (pretrained yolov8s.pt), not
                                                   # from the previous stage's best — to continue
                                                   # stage C training from a finished stage B, pass
                                                   # model.base=<path to B's best.pt> explicitly.
```

Paths (`data.src` / `data.dst` / `data.yaml` in `config.yaml`, Kaggle defaults) are
overridable the same dotted way, so hosts other than Kaggle need no config edit:

```bash
python train.py data.src=$HOME/data/coco_subset_12cls \
                data.dst=/tmp/coco_subset_12cls \
                data.yaml=/tmp/coco_subset.yaml
```

`train.device` works the same way: leave it unset in `config.yaml` for auto-detection
(every visible GPU, DDP), or set it explicitly — `[0]` single GPU, `"0,1"` two GPUs,
`train.device=0` (int 0) on the command line.

Final step in `train.py`: `model.val()` on the val split (mAP50 / mAP50-95 / P / R) +
one random visualization inference. The command fails if the checkpoint cannot be
loaded or final validation fails.

---

## 6. Results

The recorded runs used the subset in §3 with bbox Copy-Paste inactive. The staged run
used one GPU (`[0]`) on the Kaggle Tesla T4 ×2 host. The baseline log identifies the
host and leaves its active GPU count unspecified. The recorded baseline used
script-level seed 42 and Ultralytics trainer seed 0. These overrides select
the recorded trainer seed, augmentation settings, and staged device:

```bash
# Baseline, from the repository root
python train/train_baseline.py --seed 0 --copy_paste 0.0
# Staged, from train/train_staged
python train.py 'train.device=[0]' stages.A.copy_paste=0.0 stages.B.copy_paste=0.0 stages.C.copy_paste=0.0
```

### Unified re-evaluation

The two tables below report the recorded 640-pixel re-evaluation on the same
397-image, 1,126-instance validation split from §3. Evaluate the baseline and the
`weights/best.pt` from stages A, B, and C in that order. Use the archived subset
with its original class order and set `path` in its `data.yaml` to the absolute
dataset root on the evaluation host. Its `val` entry is `images/val`.

Run this recipe with Ultralytics 8.4.114 from `train/requirements.txt`. It specifies
the parameters for a repeatable comparison on one GPU and prints input SHA-256
digests with the metrics. The historical record specifies the split, image size,
and baseline checkpoint digest. The remaining settings below define the rerun.

```bash
python - /path/to/subset/data.yaml /path/to/baseline/weights/best.pt \
  /path/to/stage_A/weights/best.pt /path/to/stage_B/weights/best.pt \
  /path/to/stage_C/weights/best.pt <<'PY'
import sys
from hashlib import sha256
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, img2label_paths

data, *checkpoints = [Path(arg).resolve(strict=True) for arg in sys.argv[1:]]
root = data.parent
config = yaml.safe_load(data.read_text(encoding="utf-8"))
if Path(config["path"]) != root or config["val"] != "images/val":
    raise SystemExit("Set data.yaml's path to its absolute parent and val to images/val")

images = sorted(
    file for file in (root / "images/val").rglob("*")
    if file.is_file() and file.suffix[1:].lower() in IMG_FORMATS
)
labels = [Path(file) for file in img2label_paths([str(image) for image in images])]
instances = sum(
    bool(line.strip()) for label in labels
    for line in label.read_text(encoding="utf-8").splitlines()
)
if (len(images), instances) != (397, 1126):
    raise SystemExit(f"Expected 397 images and 1126 labels, found {len(images)} and {instances}")
split_digest = sha256()
for file in images + labels:
    digest = sha256(file.read_bytes()).hexdigest()
    split_digest.update(f"{digest}  {file.relative_to(root).as_posix()}\n".encode("utf-8"))
print("Validation split SHA-256", split_digest.hexdigest())

for run, checkpoint in zip(("baseline", "A", "B", "C"), checkpoints, strict=True):
    print(run, checkpoint, "SHA-256", sha256(checkpoint.read_bytes()).hexdigest())
    metrics = YOLO(str(checkpoint)).val(
        data=str(data), split="val", imgsz=640, batch=16, device=0, workers=0,
        conf=0.001, iou=0.7, max_det=300, rect=True, quantize=None,
        augment=False, agnostic_nms=False, single_cls=False, plots=False,
    )
    if int(metrics.nt_per_class.sum()) != instances:
        raise SystemExit(f"{run} did not validate all {instances} labeled instances")
    print(run, "mAP50-95", metrics.box.map, "mAP50", metrics.box.map50,
          "precision", metrics.box.mp, "recall", metrics.box.mr)
    print(run, "per-class mAP50-95", metrics.box.maps.tolist())
PY
```

Compare the baseline digest with the run log below. That log records the baseline
digest alone. Save the staged checkpoint digests and split digest with rerun
results.

| Run | mAP50-95 | mAP50 | Precision | Recall | Notes |
|-----|----------|-------|-----------|--------|-------|
| baseline (`train_baseline.py`) | **0.411** | **0.601** | 0.694 | **0.560** | single-stage SGD, train/eval imgsz 640, early-stopped at 161/200 epochs — **final checkpoint** |
| staged + class weights (B/C) | 0.370 | 0.549 | **0.708** | 0.506 | Stage C with the overrides above, train imgsz 768 / unified eval imgsz 640. Stage B scored 0.380. |

Per-stage progression of the staged run (each stage's `best.pt`, re-evaluated at imgsz 640):

| Stage          | Epochs | mAP50-95 | mAP50 | P     | R     |
|----------------|--------|----------|-------|-------|-------|
| A (unweighted) | 50     | 0.363    | 0.569 | 0.700 | 0.513 |
| B (weighted)   | 100    | 0.380    | 0.556 | 0.650 | 0.522 |
| C (weighted)   | 70     | 0.370    | 0.549 | 0.708 | 0.506 |

**Measured result: at unified evaluation the staged long-tail recipe measured below the
single-stage baseline — overall *and* on the tail classes.** At unified imgsz-640
evaluation the four lowest-frequency classes are all better under baseline (mAP50-95,
baseline vs staged C): backpack **0.420** vs 0.281, bicycle **0.390** vs 0.325, chair
**0.204** vs 0.141, bus **0.358** vs 0.317. The class-weight injection mechanism worked
as described in §5; the measured accuracy values are above. The evaluation-resolution
confound was eliminated by re-evaluating every checkpoint at 640 — the staged run's
native 768 evaluation scored 0.387; the unified 640 re-evaluation scored 0.370.
Candidate explanations are in the run log below.

### Run log (Kaggle Tesla T4 ×2)

- Environment (`log_environment()`): ultralytics 8.4.114 (matching the
  `train/requirements.txt` pin), torch 2.10.0+cu128, numpy 2.0.2, CUDA available.
- baseline: SGD lr0=0.008, imgsz 640, batch 16, 200-epoch cap with patience 80 →
  early-stopped at 161 epochs.
- staged: AdamW per `config.yaml`, imgsz 768; stages A/B/C = 50/100/70 epochs, all
  ran to completion (no early stop). Class weights (inverse-frequency
  `1/(count+1e-5)^0.7`, mean-normalized) applied on B/C:
  `[0.5625, 1.3763, 0.4397, 1.0507, 0.8775, 0.9835, 0.9342, 0.9368, 1.1059, 0.8971, 1.8902, 0.9455]`
- **Checkpoint selected for deployment**: baseline `best.pt`,
  21.5 MiB, sha256 `523b21a075a67eccd06071a6313c49e6acb252677984e3ee02ebc8f9e265c5f6`.
- Uncontrolled variables between the runs (not separately ablated): train-time imgsz
  differed alongside optimizer and schedule (768 staged vs 640 baseline); power=0.7
  weighting may over-boost a *moderate* tail (max/min ≈ 8); stage C's regression hints
  at late-schedule overfitting.

## 7. Training outputs

Fresh DDP launches use a unique run directory under the configured project. A
staged checkpoint resume uses the run directory recorded in the checkpoint.

The handoff includes the baseline `best.pt`, the subset with `data.yaml` and
`images/val` and `labels/val`, and the unified validation protocol in §6.
The recorded checkpoint is identified by the SHA-256 in the run log.
