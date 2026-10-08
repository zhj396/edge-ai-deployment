# Training — COCO 12-Class Subset (YOLOv8s)

Build and analyze a COCO 12-class subset, train a YOLOv8s baseline and a
three-stage variant, and collect the run checkpoints.

Two environments, split by stage:

- **Dataset build + analysis** (`train/dataset/`) runs locally on CPU. Install
  the dependencies with `pip install -r train/requirements.txt`. The builder
  accepts local paths through `--coco_root` and `--out_root`. The analyzer accepts
  the subset path through `--root`.
- **Training** (`train/train_baseline.py`, `train/train_staged/train.py`) uses
  `ultralytics==8.4.114` from `train/requirements.txt`. The Kaggle path defaults
  expect a `coco-subset` dataset with a `coco_subset_12cls/` directory. Set the
  source with `--src-data` for baseline or `data.src` for staged training. The
  reference training settings and evaluation command are in §6.

The default test suite covers dataset staging and checkpoint retry decisions.
The optional integration tests exercise the dataset and training entry points
with their respective dependencies installed.

---

## 1. Pipeline

```
COCO 2017 (full)
   │  train/dataset/build_coco_subset.py   12 classes, 12k train / 1k val image budgets,
   │                                       phash dedup + ResNet-18 embedding diversity,
   │                                       person-cap & multi-label control, val matched
   │                                       to train distribution → YOLO format + data.yaml
   ▼
coco_subset_12cls/
   │  train/dataset/analyze_dataset.py     per-class instance counts, imbalance ratio,
   │                                       long-tail head/tail split, train↔val KL
   │                                       divergence, distribution plots
   ▼
per-class distributions and train/val diagnostics
   │
   ├─ train/train_baseline.py        single-stage SGD fine-tune
   │                                 weights/best.pt and results tarball
   │
   └─ train/train_staged/            three-stage AdamW with B/C class weights
                                     checkpoint for each stage
```

---

## 2. Dataset construction (`train/dataset/build_coco_subset.py`)

12 classes: `person, bicycle, car, bus, truck, motorcycle, dog, cat, chair, bottle,
backpack, traffic light`.

Selection controls (why the subset is not a random sample):

- **COCO crowd regions** — sampling, instance counts, and YOLO labels exclude
  `iscrowd=1` annotations. Each candidate image needs at least one individual
  instance of a selected class.
- **Duplicate boxes** — before sampling, keep the first annotation for each
  exact match on image ID, category ID, and all four box coordinates. Each split
  logs the kept and dropped source annotation IDs and a removal count.
- **Primary class** — an image is claimed under its rarest selected class: the one with
  the fewest instances in the image after box deduplication; ties keep the first class
  in annotation order.
- **Class quotas** — instance quotas of `int((size // 12) × 1.2)` for the regular
  classes and `int((size // 12) × 1.5)` for nine tail classes (bicycle, bus, truck,
  motorcycle, dog, cat, bottle, backpack, traffic light — a quota set separate from
  the §3 head/tail split), with `person` instances capped at `int(size × 0.18)`.
  `size` is `--train_size`. The cap is the stop rule of the person-primary sampling
  pass (person appears in a large fraction of COCO images; bounding it keeps usable
  budget for the remaining 11 classes); person instances carried by images selected
  under another primary class are not capped by it (realized person total: §3). At the
  12k default this yields instance quotas of 1200 (regular classes), 1500 (the 9 tail
  classes), and 2160 (person) — the realized train distribution is in §3.
- **phash dedup** — perceptual-hash Hamming distance < threshold (default 6) drops
  near-duplicates. Hashes are packed into one `uint64` array and scanned with a
  vectorized XOR + popcount lookup (see implementation notes below); a candidate's
  hash is registered **only on accept**, so rejected images never block
  near-duplicates of themselves.
- **Embedding diversity** — ResNet-18 (pretrained, penultimate layer, L2-normalized)
  cosine similarity > 0.9 against already-selected images rejects visually redundant
  picks. `embed_cache.npy` reuses an embedding when the image's SHA-256 matches
  its saved digest. The builder recomputes entries from path-only caches as needed.
- **person pollution control** — an image whose primary class is not `person` but which
  carries more than 2 `person` instances after box deduplication is skipped.
- **Multi-label cap** — ≤ 4 distinct selected classes per image.
- **Val mirrors train** — when the training split has instances, validation quotas are
  `max(30, int(train share × val_size))` instances for every configured class, with 30
  for classes absent from training. The quota guard rejects any candidate that would
  push a class past 1.3× its quota.

Output: `images/{train,val}`, `labels/{train,val}` (YOLO format), `data.yaml`.
The builder writes both splits in a staging directory and checks their filenames
against the selected COCO records before publishing them. Both training entry
points compare the source and working copy by relative path and SHA-256. A
changed or incomplete copy is refreshed before training. The working copy tracks
which top-level entries it received and removes them when the source drops them.
For copies made before tracking, the next sync records the top-level entries
present in the source. The training run holds the working directory and its YAML
under a host-local lock until it finishes. An interrupted publication is recovered
on the next access.

```bash
# --coco_root defaults to ./data/COCO (annotations/ + train2017/ + val2017/)
# --train_size / --val_size / --phash_th default to 12000 / 1000 / 6
python train/dataset/build_coco_subset.py --out_root data/coco_subset_12cls
```

`--train_size` and `--val_size` cap the selected image counts. The final sizes
depend on the available candidates and selection filters. `--seed` defaults to
42 and seeds candidate selection.

### Implementation notes

- `FastDedup.add()` registers a hash only on accept and `is_dup()` is a pure check, so
  the dedup set always equals the accepted set — a candidate rejected by a downstream
  filter never blocks near-duplicates of itself.
- The vectorized Hamming scan keeps the greedy selection order and the Hamming
  threshold. Each duplicate check scans every packed hash once with one XOR and
  popcount lookup, O(N) numpy work per candidate.
- The ResNet-18 embedding similarity check is O(N²) numpy over a growing list — an
  acceptable cost at the 12k scale.

## 3. Dataset analysis (`analyze_dataset.py`)

Run on the built subset; writes to a **hardcoded `data/analysis_results/`** (relative
to the cwd, independent of `--root`): four plots, `results.json`, and a `report.txt`
stdout tee of the whole analysis.
Class names come from the subset's `data.yaml`. Mapping keys are read as
consecutive integer IDs starting at zero, including quoted IDs. Subsets without a
YAML use the standard 12-class list. The analyzer requires labeled objects in both
splits and validates class IDs before it writes the report.

```bash
python train/dataset/analyze_dataset.py --root data/coco_subset_12cls
```

The tables below describe the [local reference subset](#reference-artifacts).
The per-class counts are in `data/analysis_results/results.json` and the
diagnostics are in `data/analysis_results/report.txt`. Image totals come from
the matching image and label files in each split.

### Train distribution (8,086 images, 26,657 instances)

| ID | Class         | Count | Percent |
|----|---------------|-------|---------|
| 0  | person        | 5979  | 22.43 % |
| 1  | bicycle       | 1412  | 5.30 %  |
| 2  | car           | 5699  | 21.38 % |
| 3  | bus           | 1590  | 5.96 %  |
| 4  | truck         | 1747  | 6.55 %  |
| 5  | motorcycle    | 1556  | 5.84 %  |
| 6  | dog           | 1536  | 5.76 %  |
| 7  | cat           | 1518  | 5.69 %  |
| 8  | chair         | 1388  | 5.21 %  |
| 9  | bottle        | 1664  | 6.24 %  |
| 10 | backpack      | 1068  | 4.01 %  |
| 11 | traffic light | 1500  | 5.63 %  |

### Val distribution (376 images, 1,147 instances)

| ID | Class         | Count | Percent |
|----|---------------|-------|---------|
| 0  | person        | 291   | 25.37 % |
| 1  | bicycle       | 35    | 3.05 %  |
| 2  | car           | 276   | 24.06 % |
| 3  | bus           | 59    | 5.14 %  |
| 4  | truck         | 80    | 6.97 %  |
| 5  | motorcycle    | 60    | 5.23 %  |
| 6  | dog           | 59    | 5.14 %  |
| 7  | cat           | 57    | 4.97 %  |
| 8  | chair         | 66    | 5.75 %  |
| 9  | bottle        | 80    | 6.97 %  |
| 10 | backpack      | 12    | 1.05 %  |
| 11 | traffic light | 72    | 6.28 %  |

### Diagnosis

- The max/min imbalance ratio is **5.60** for train and **24.25** for val.
- **KL(train ‖ val) = 0.0373**.

The analyzer ranks all configured classes for each split, including classes
with zero instances. The head and tail are disjoint. For this 12-class subset,
the head contains the two most frequent classes and the tail contains the six
least frequent. Person and car form the head of both splits.

| Split | Head instances | Head share | Tail instances | Tail share |
|-------|----------------|------------|----------------|------------|
| Train | 11,678         | 43.81 %    | 8,422          | 31.59 %    |
| Val   | 567            | 49.43 %    | 282            | 24.59 %    |

---

## 4. Baseline training (`train_baseline.py`)

Single-stage fine-tuning starts from `yolov8s.pt` and uses **SGD**, `lr0=0.008`,
200 epochs (`patience=80`), `imgsz=640`, and `batch=16`. Loss weights are `box=7.5`,
`cls=1.2`, and `dfl=1.5`. Augmentations include `mosaic=0.8` and `mixup=0.05`.
The `--seed` value (default 42) seeds Python, NumPy, and Torch
and is passed to Ultralytics for training. Both training and final validation
use the generated YAML's absolute path, including when the CLI paths are relative.
Final validation uses the configured batch size with the saved training batch as
an upper bound. With single-device AutoBatch (`--batch -1`), validation uses the
saved batch size and falls back to 1 if it is missing or invalid.
The run ends by publishing a tarball of the trainer output and dataset YAML.
Final validation and archive errors exit with a failure status. Every
`TrainConfig` field has a matching CLI flag (`--epochs`, `--imgsz`, `--batch`, `--lr0`,
`--mosaic`, …) that overrides the dataclass default (mirrors the staged script's
argparse override pattern; omitted flags leave the config values untouched).

Run from the repository root with the subset produced in §2. On Kaggle,
set `--src-data` to the mounted subset directory. Dataset staging (source
hashing, the working copy, and its verification) logs its progress at INFO to
stdout, so those lines precede the training banner.

```bash
pip install -r train/requirements.txt
python train/train_baseline.py \
    --src-data data/coco_subset_12cls \
    --dst-data data/coco_subset_baseline \
    --data-yaml data/coco_subset_baseline.yaml
```

## 5. Staged long-tail training (`train_staged/`) — the long-tail experiment

Module layout: `train.py` (entry + final val/visualization), `trainer.py` (per-stage
`YOLO.train` orchestration and weighted detection trainer), `dataset.py` (Kaggle
dataset prep, `data.yaml` generation, class-weight computation), `utils.py` (seed,
device, config override, logging, failure-safe `safe_run` with `on_retry` hook,
`checkpoint_retry_runner` for resume-on-retry, `log_environment` version-drift guard),
`config.yaml` (all stage/optimizer/augmentation params).

### Custom class weights (computed from train label frequencies, smoothed + normalized)

Computed at runtime by `train_staged/dataset.py::compute_class_weights`.
Classes with training instances use `1/(count+ε)^0.7`, normalized to mean 1
across those classes. Missing classes use weight 1 for negative classification
examples. For runs that include B or C, `compute_class_weights` logs the vector once
before the stage loop.

`custom_class_weights`: `_TBD_`, read from the staged run's
`Class weights (power=0.7)` log line.

Stage A uses the standard detection trainer. Stages B and C pass the computed
vector to `WeightedDetectionTrainer` on fresh runs and checkpoint resumes.

### Class-weight injection in Ultralytics 8.4.114

`v8DetectionLoss.__init__` reads `getattr(model, "class_weights", None)` off the
**DetectionModel** and scales the per-class BCE loss
(`bce_loss *= self.class_weights` in `get_assigned_targets_and_loss`).

`WeightedDetectionTrainer` attaches the vector to the detection model during
model initialization. The DDP launcher passes the vector to each worker. Before
the first training batch, each rank checks that its detection loss holds the
configured weights and raises an error if they are missing or differ.

With the training dependencies installed, `python -m pytest -q
tests/staged_training_integration.py` exercises the generated worker script on
CPU with the framework's optional class-weight hook skipped. It also checks
that a loss without the configured weights stops setup.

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
| copy_paste               | 0.0               | 0.0                     | 0.0              | requires polygon labels |
| degrees                  | 12.0              | 8.0                     | 5.0              | rotation: explore early, avoid distorting object shapes late |
| scale                    | 0.60              | 0.55                    | 0.50             | small-object friendly, tapered |
| shear                    | 2.0               | 1.5                     | 1.0              | same |
| hsv_s / hsv_v            | 0.70 / 0.40       | 0.60 / 0.38             | 0.50 / 0.35      | photometric noise tapered |
| hsv_h, translate, fliplr | 0.015, 0.1, 0.5   | (global, not per-stage) |                  | symmetric classes dominate → keep fliplr |

Both training entry points default to `copy_paste=0.0` for the bounding-box
subset. A positive override takes effect when the training labels provide
polygons throughout. A box-only or mixed dataset runs with CopyPaste disabled
and reports the reason.

Training uses **AdamW** with `lr0=0.0015`, cosine LR, `weight_decay=5e-4`, and a
3-epoch warm-up. The defaults are `imgsz=768`, `batch=16`, and `seed=42`.
`multi_scale=0.5` sets the training image size range to ±50% of `imgsz` before
stride alignment. In a full A/B/C run, each successive stage starts from the
previous stage's selected checkpoint. A completed stage selects `best.pt` when
available, with `last.pt` as the fallback. Final validation uses the last stage's
selected checkpoint.

At trainer creation the retry runner records `trainer.last` and the existing
file signature. This follows the configured Ultralytics runs directory and
auto-numbered run names. A retry resumes from that exact path when the
checkpoint's signature changed since trainer creation and the checkpoint
contains saved optimizer state, training settings, and remaining epochs. A
fresh attempt uses the stage's input weights and full configuration. Once a
trainer has selected an output directory, a fresh retry reserves an idle
directory: a new run name when the previous directory still exists.

Monitoring heuristic applied when tuning: **Precision dropping fast → lower `cls`/`dfl`;
Recall improving slowly → raise `cls` toward 2.2–2.4.**

### Usage

Run from the repository root. The staged reference configuration in §6 selects
a single GPU with `train.device=[0]`.

```bash
pip install -r train/requirements.txt
python train/train_staged/train.py --config train/train_staged/config.yaml \
    data.src=data/coco_subset_12cls \
    data.dst=data/coco_subset_staged \
    data.yaml=data/coco_subset_staged.yaml \
    'train.device=[0]'
```

An unset `train.device` selects all visible GPUs and uses DDP when multiple
GPUs are available. Use `train.device=cpu` for a CPU run.

Single-device training supports `--batch -1`. When training selects the
batch automatically, final validation uses the batch recorded in the final
checkpoint. Validation uses a batch of 1 if the saved value is missing or invalid.

Use `--stage B` to run one stage and `--epochsB` to set its epoch count.
`--cls` sets the loss gain for all three stages. A dotted override such as
`stages.B.cls=2.2` sets it for B. Place named flags before the dotted overrides.
For a standalone stage C run, set `model.base` to stage B's selected checkpoint.

Final validation in `train.py` reports mAP50, mAP50-95, precision, and recall.
A validation error fails the run. The script also attempts one optional
prediction preview.

---

## 6. Results

The reference evaluation uses `imgsz=640` on the validation split of the
[local reference subset](#reference-artifacts), with 376 images and 1,147
instances. `_TBD_` marks a pending run value or artifact.

| Run | mAP50-95 | mAP50 | Precision | Recall | Notes |
|-----|----------|-------|-----------|--------|-------|
| baseline (`train_baseline.py`) | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | Single-stage SGD, 200 epochs, training `imgsz=640` |
| staged + class weights (B/C) | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` | Stage C `best.pt`, training `imgsz=768` |

Evaluation of each stage's `best.pt` at `imgsz=640`.

| Stage | Scheduled epochs | mAP50-95 | mAP50 | Precision | Recall |
|-------|------------------|----------|-------|-----------|--------|
| A (unweighted) | 50  | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |
| B (weighted)   | 100 | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |
| C (weighted)   | 70  | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |

At the 640 evaluation, the per-class mAP50-95 for the four least frequent training
classes (backpack, chair, bicycle, traffic light) is `_TBD_`. The matching stage C
values and the native stage C validation at `imgsz=768` are `_TBD_`.

### Evaluation command

In the environment installed from `train/requirements.txt`, use the same reference
validation split for each checkpoint. Set `dataset_yaml` to the generated dataset
YAML that points to that split on the evaluation host. Choose a distinct `run_name`
for each evaluation. The log captures the input SHA-256 hashes, the evaluation
command, and the aggregate and per-class metrics.

```bash
set -e -o pipefail
checkpoint=path/to/weights/best.pt
dataset_yaml=path/to/reference/data.yaml
run_name=baseline-640
eval_dir="$PWD/results/reference_eval"
mkdir -p "$eval_dir"

{
    sha256sum -- "$checkpoint" "$dataset_yaml"
    set -x
    yolo detect val model="$checkpoint" data="$dataset_yaml" \
        split=val imgsz=640 batch=16 device=0 workers=0 rect=True \
        conf=0.001 iou=0.7 max_det=300 quantize=32 augment=False verbose=True \
        plots=False project="$eval_dir" name="$run_name"
} 2>&1 | tee "$eval_dir/$run_name.log"
```

Use `imgsz=768` and a distinct run name for the native Stage C evaluation.

### Reference artifacts

The reference dataset is the locally built COCO 2017 subset archived as
`data/coco_subset_12cls.tar.gz`. Inside its `coco_subset_12cls/` root, `data.yaml`
and both image and label splits match the files in `data/coco_subset_12cls`.
The reference validation split uses `images/val` and `labels/val` from this
snapshot. The archive and analysis reports are stored locally under `data/`.

| Local artifact | SHA-256 |
|----------------|---------|
| `data/coco_subset_12cls.tar.gz` | `e94f281201e8f504dc85bf41c5c8e744f30dc4338b38112efa248976584c6c61` |
| `data/coco_subset_12cls/data.yaml` | `4eff05901bc14eba9ff2198a6410d1037cec8944959ac0ad3663f62abb95affc` |
| `data/analysis_results/report.txt` | `e1eb1bd0898a4793a1597607f21ab37629bf4d17056f8983102a1bdac5e55558` |
| `data/analysis_results/results.json` | `657f28194203677b1661c7134f063c89e995d72520e412c4491d691c5669b778` |

| Run | Checkpoint artifact | Checkpoint SHA-256 | Training log | Validation log |
|-----|---------------------|--------------------|--------------|----------------|
| Baseline `best.pt` | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |
| Stage A `best.pt`  | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |
| Stage B `best.pt`  | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |
| Stage C `best.pt`  | `_TBD_` | `_TBD_` | `_TBD_` | `_TBD_` |

### Reference training settings

- The recorded Kaggle environment (GPU type, Python, Ultralytics, torch, NumPy,
  CUDA) is `_TBD_`.
- The baseline uses SGD with `lr0=0.008`, `imgsz=640`, batch 16, seed 42,
  patience 80, and 200 epochs on the visible GPUs (DDP when more than one is
  available). The run log, elapsed training time, and `weights/best.pt` size
  are `_TBD_`. The subset image and instance counts are in §3.
- The staged configuration uses AdamW, batch 16, one GPU (`train.device=[0]`),
  and 50/100/70 epochs for A/B/C. The recorded run time is `_TBD_`. The B/C
  weight vector is `_TBD_` from the `Class weights (power=0.7)` training log
  line.

## 7. Training artifacts

Both training entry points reserve run directories before launching trainers
and hold their locks through retries and final validation. By default, each
fresh run uses the next available name. Set `--exist_ok true` for baseline or
`exist_ok=true` for staged training to allow reuse of the named directory when
it is idle. A resumed stage retains its original run directory.

The baseline tarball defaults to `<run-directory>.tar.gz` beside the run
directory. If that path is occupied, the archive name gets a numeric suffix.
Use `--pack-name` to set a custom path without the extension. The archive
contains the generated dataset YAML and `runs/weights/best.pt` under the
`yolov8s_12cls_baseline/` prefix by default. A custom archive uses the supplied
basename as its member prefix.

Staged training reports its selected checkpoint for each stage and the final
training checkpoint.
