"""YOLOv8s training script — COCO 12-class subset (single-stage SGD baseline).

Single-stage SGD fine-tuning produces a best.pt checkpoint and a results
archive. The reference validation results are in docs/TRAINING.md §6.

On Kaggle, install the training dependencies with
`pip install -r train/requirements.txt`. Training uses Ultralytics 8.4.114.
Dataset staging (hashing, copying, and verifying the working copy) logs its
progress at INFO to stdout, ahead of the training banner.
"""

import argparse
import logging
import os
import random
import sys
import tarfile
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from itertools import count
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, gettempdir
from typing import List

import torch
import numpy as np
from filelock import FileLock
from ultralytics import YOLO

if __package__:
    from .ddp import normalize_ddp_model_path
    from .run_storage import reserve_training_run, training_run_dir
    from .subset_storage import training_subset, write_training_yaml
    from .yolo_labels import effective_copy_paste
else:
    from ddp import normalize_ddp_model_path
    from run_storage import reserve_training_run, training_run_dir
    from subset_storage import training_subset, write_training_yaml
    from yolo_labels import effective_copy_paste


# ====================== Configuration ======================
@dataclass
class TrainConfig:
    epochs: int = 200
    patience: int = 80
    imgsz: int = 640
    batch: int = 16
    workers: int = 8

    optimizer: str = "SGD"
    lr0: float = 0.008
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005

    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1

    # Loss weights
    box: float = 7.5
    cls: float = 1.2
    dfl: float = 1.5

    # Augmentation
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 10.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 2.0
    fliplr: float = 0.5
    mosaic: float = 0.8
    mixup: float = 0.05
    copy_paste: float = 0.0

    # Misc
    val: bool = True
    plots: bool = True
    save: bool = True
    exist_ok: bool = False
    project: str = "yolov8_coco_subset"
    name: str = "yolov8s_12cls_SGD"


# ====================== Global paths (Kaggle, CLI-overridable) ======================
SRC_DATA = Path("/kaggle/input/datasets/<KAGGLE_USERNAME>/coco-subset/coco_subset_12cls")
DST_DATA = Path("/kaggle/working/coco_subset_12cls")
DATA_YAML = Path("/kaggle/working/coco_subset.yaml")
PRETRAINED = "yolov8s.pt"


# ====================== Helpers ======================
def setup_logging():
    """Send the dataset-staging INFO logs to stdout (logging defaults to WARNING/stderr)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        stream=sys.stdout,
    )
    # Notebook `!python` cells pipe stdout, so block buffering would hide every print
    # until exit; line buffering keeps the banner and progress lines live.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)


def str2bool(v) -> bool:
    """Parse boolean CLI values (--flag yes/no/true/false/1/0)."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def set_seed(seed: int = 42):
    """Pin RNG seeds (python / numpy / torch / cudnn deterministic)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> List[int] | str:
    """Detect the available devices (all GPUs if present, else CPU)."""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"Detected {device_count} GPU(s)")
        return list(range(device_count))
    return "cpu"


def prepare_dataset(src_data: Path, dst_data: Path, data_yaml: Path):
    """Stage the dataset into dst_data and generate the data YAML."""
    with training_subset(src_data, dst_data, data_yaml) as root:
        write_training_yaml(root, data_yaml)


def _publish_archive(pending: Path, tar_path: Path, *, keep_existing: bool) -> Path:
    directory = os.path.normcase(str(tar_path.parent.resolve()))
    key = sha256(os.fsencode(directory)).hexdigest()
    with FileLock(Path(gettempdir()) / f"baseline-archive-{key}.lock"):
        if keep_existing:
            stem = tar_path.name.removesuffix(".tar.gz")
            for number in count(2):
                if not os.path.lexists(tar_path):
                    break
                tar_path = tar_path.with_name(f"{stem}-{number}.tar.gz")
        pending.replace(tar_path)
    return tar_path


def package_results(save_dir: Path, data_yaml: Path, pretrained: str, pack_name: str | None = None):
    """Package the training results into a tarball for notebook download.

    ``save_dir``: the trainer's output directory (``model.trainer.save_dir``).
    """
    save_dir = save_dir.resolve()
    if not save_dir.is_dir():
        raise FileNotFoundError(f"Training output directory is missing: {save_dir}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML is missing: {data_yaml}")

    package = save_dir if pack_name is None else Path(pack_name)
    archive_root = "yolov8s_12cls_baseline" if pack_name is None else package.name
    tar_path = package.with_name(f"{package.name}.tar.gz")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=tar_path.parent, prefix=f".{package.name}-") as tmp:
        staging = Path(tmp).resolve()
        pending = staging / tar_path.name
        runs = f"{archive_root}/runs"
        excluded = {tar_path.resolve(), staging}

        def include_run_file(member):
            relative = PurePosixPath(member.name).relative_to(runs)
            if (save_dir / relative) in excluded:
                return None
            return member

        with tarfile.open(pending, "w:gz") as archive:
            archive.add(data_yaml.resolve(), arcname=f"{archive_root}/{data_yaml.name}")
            pretrained_path = Path(pretrained)
            if pretrained_path.is_file():
                archive.add(pretrained_path.resolve(),
                            arcname=f"{archive_root}/{pretrained_path.name}")
            archive.add(save_dir, arcname=runs, filter=include_run_file)
        tar_path = _publish_archive(pending, tar_path, keep_existing=pack_name is None)

    print(f"Model packaged: {tar_path}")
    try:
        from IPython.display import FileLink, display
        cwd = Path.cwd()
        link_path = tar_path.relative_to(cwd) if tar_path.is_relative_to(cwd) else tar_path
        display(FileLink(str(link_path)))
    except ImportError:
        print(f"Download {tar_path} from the notebook's file browser")
    except Exception as error:
        print(f"Archive saved at {tar_path}. The notebook link failed to display ({error}).",
              file=sys.stderr)


# ====================== Main ======================
def parse_args() -> argparse.Namespace:
    """CLI overrides for every TrainConfig field (None = keep config default),
    plus paths and runtime options."""
    parser = argparse.ArgumentParser(description=__doc__)

    # One flag per TrainConfig field, defaults left to the dataclass
    for f in fields(TrainConfig):
        if isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", type=str2bool, nargs="?", const=True,
                                default=None, help=f"default: {f.default}")
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=None,
                                help=f"default: {f.default}")

    # Paths / runtime options outside TrainConfig
    parser.add_argument("--src-data", type=Path, default=SRC_DATA,
                        help="Source dataset (Kaggle input path)")
    parser.add_argument("--dst-data", type=Path, default=DST_DATA,
                        help="Working copy of the dataset")
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML,
                        help="Where to write the generated data YAML")
    parser.add_argument("--pretrained", default=PRETRAINED,
                        help="Pretrained weights to fine-tune from")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for reproducibility")
    parser.add_argument(
        "--pack-name",
        help="Tarball path without extension. Defaults to a file beside the run directory.",
    )

    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()
    with training_subset(args.src_data, args.dst_data, args.data_yaml) as root:
        write_training_yaml(root, args.data_yaml)
        train_baseline(args)


def train_baseline(args):
    print("=" * 60)
    print("YOLOv8s COCO 12-class training — start")
    print("=" * 60)

    # Environment info
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Seeds
    set_seed(args.seed)

    # Model
    print(f"Loading pretrained model: {args.pretrained}")
    model = YOLO(args.pretrained)

    # Training config — TrainConfig defaults, overridden by any CLI flags
    config_names = {f.name for f in fields(TrainConfig)}
    overrides = {k: v for k, v in vars(args).items()
                 if v is not None and k in config_names}
    config = replace(TrainConfig(), **overrides)
    if overrides:
        print(f"CLI overrides: {overrides}")
    device = get_device()
    data_yaml = args.data_yaml.resolve()

    train_params = asdict(config)
    train_params.update({
        "data": str(data_yaml),
        "device": device,
        "seed": args.seed,
        "copy_paste": effective_copy_paste(config.copy_paste, args.dst_data / "labels/train"),
    })

    def make_trainer(**kwargs):
        trainer = model.task_map[model.task]["trainer"](**kwargs)
        normalize_ddp_model_path(trainer)
        return trainer

    preferred = training_run_dir(config.project, config.name, args.pretrained)
    with reserve_training_run(preferred, exist_ok=config.exist_ok) as save_dir:
        train_params["save_dir"] = str(save_dir)
        print("Training config:")
        for k, v in train_params.items():
            print(f"  {k}={v}")

        print("Training...")
        model.train(trainer=make_trainer, **train_params)

        # Best weights path (from the trainer).
        best_weights = Path(model.trainer.best)
        print(f"Best training weights: {best_weights}")

        # Final validation
        final_model = YOLO(best_weights)
        checkpoint_args = (final_model.ckpt or {}).get("train_args") or {}
        batch_sizes = (config.batch, checkpoint_args.get("batch"))
        validation_batch = min(
            (size for size in batch_sizes if type(size) is int and size > 0),
            default=1,
        )
        print(f"Running final validation with batch size {validation_batch}...")
        metrics = final_model.val(data=str(data_yaml), imgsz=config.imgsz, batch=validation_batch)
        if metrics is None:
            raise RuntimeError("Final validation returned no metrics")
        print(metrics)

        # Visualization example
        val_dir = args.dst_data / "images/val"
        val_imgs = list(val_dir.glob("*.jpg")) + list(val_dir.glob("*.png"))
        if val_imgs:
            try:
                test_img = random.choice(val_imgs)
                print(f"Visualization inference example: {test_img}")
                results = final_model.predict(
                    source=test_img,
                    conf=0.25,
                    iou=0.7,
                    save=True
                )
                print(f"Predictions saved to: {results[0].save_dir}")
            except Exception as error:
                print(f"Could not save the optional prediction preview: {error}", file=sys.stderr)

        # Package results
        package_results(Path(model.trainer.save_dir), data_yaml,
                        args.pretrained, args.pack_name)

    print("=" * 60)
    print("Training, validation, and packaging complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
