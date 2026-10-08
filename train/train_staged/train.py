"""YOLOv8s multi-stage long-tail training (staged A/B/C, AdamW + class weights).

On Kaggle, install the training dependencies with
`pip install -r train/requirements.txt`. The staged trainer uses Ultralytics
8.4.114 for class weights and fractional `multi_scale`. `log_environment()`
records runtime versions and reports a mismatch with the pin.
"""

import random
import sys
from pathlib import Path

import yaml
import argparse

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.train_staged"

from ..run_storage import TrainingRuns
from ..subset_storage import training_subset
from .dataset import compute_class_weights, create_yaml
from .trainer import train_stage
from .utils import (RetryCheckpoint, checkpoint_retry_runner, get_device, log_environment,
                    logger, override_config, safe_run, set_seed)


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8s multi-stage long-tail training")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to the config file")
    parser.add_argument("--stage", type=str, choices=["A", "B", "C", "all"], default="all",
                        help="Run a single stage or all of them")

    # ==================== Key tunable parameters ====================
    # 1. Global parameters
    parser.add_argument("--lr0", type=float, default=None,
                        help="Initial learning rate (e.g. 0.001)")
    parser.add_argument("--batch", type=int, default=None,
                        help="Training batch size (-1 = auto on one device)")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Input image size")
    parser.add_argument("--epochsA", type=int, default=None,
                        help="Stage A epochs")
    parser.add_argument("--epochsB", type=int, default=None,
                        help="Stage B epochs")
    parser.add_argument("--epochsC", type=int, default=None,
                        help="Stage C epochs")

    # 2. Loss gains (most frequently tuned)
    parser.add_argument("--box", type=float, default=None,
                        help="box loss gain")
    parser.add_argument("--cls", type=float, default=None,
                        help="cls loss gain")
    parser.add_argument("--dfl", type=float, default=None,
                        help="dfl loss gain")

    # 3. Augmentation (frequently tuned)
    parser.add_argument("--mosaic", type=float, default=None)
    parser.add_argument("--copy_paste", type=float, default=None,
                        help="CopyPaste probability for polygon-labeled training data")
    parser.add_argument("--mixup", type=float, default=None)
    parser.add_argument("--degrees", type=float, default=None)
    parser.add_argument("--scale", type=float, default=None)

    # Other common knobs
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("opts", nargs=argparse.REMAINDER,
                        help="Dotted config overrides, e.g. optimizer.lr0=0.002 stages.A.cls=1.5")

    return parser.parse_args()


def load_config():
    args = parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    cfg = override_config(cfg, args)

    return cfg, args


def main():
    cfg, args = load_config()
    data = cfg["data"]
    with training_subset(data["src"], data["dst"], data["yaml"]) as root:
        create_yaml(root, data["yaml"])
        train_stages(cfg, args)


def train_stages(cfg, args):
    set_seed(cfg.get("seed", 42))
    # Fill in the device only when the config leaves it unset (None / "" /
    # []) — an explicit train.device always wins, including int 0 from a
    # dotted override (train.device=0). The fallback auto-detects and uses
    # every visible GPU.
    if cfg["train"].get("device") in (None, "", []):
        cfg["train"]["device"] = get_device()
    log_environment()

    logger.info("Starting YOLOv8s multi-stage training")
    logger.info(f"Config: Stage={args.stage}")

    # Multi-stage training
    weights = cfg["model"]["base"]
    stages = ["A", "B", "C"] if args.stage == "all" else [args.stage]
    class_weights = None
    if any(stage != "A" for stage in stages):
        class_weights = compute_class_weights(Path(cfg["data"]["dst"]) / "labels/train")

    with TrainingRuns() as runs:
        for stage in stages:
            cw = class_weights if stage != "A" else None
            w_in = weights  # bind per-iteration: stage N starts from stage N-1's best
            checkpoint = RetryCheckpoint()

            def _run_stage(resume, s=stage, w=w_in, cw=cw, checkpoint=checkpoint):
                return train_stage(cfg, s, w, cw, resume=resume, checkpoint=checkpoint, runs=runs)

            # Retry with resume-from-checkpoint (see checkpoint_retry_runner).
            run_stage, on_retry = checkpoint_retry_runner(
                _run_stage, checkpoint, name=f"Stage {stage}")
            weights = safe_run(run_stage, name=f"Stage {stage}", on_retry=on_retry)

        _validate_final(cfg, weights)


def _validate_final(cfg, weights):
    logger.info(f"Final training checkpoint: {weights}")

    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("Running final validation...")
    print("=" * 60)
    final_model = YOLO(weights)
    batch = cfg["train"].get("batch", 16)
    if type(batch) is not int or batch < 1:
        train_args = (final_model.ckpt or {}).get("train_args") or {}
        trained_batch = train_args.get("batch")
        batch = trained_batch if type(trained_batch) is int and trained_batch > 0 else 1
    metrics = final_model.val(
        data=cfg["data"]["yaml"],
        imgsz=cfg["model"].get("imgsz", 768),
        batch=batch,
        device=cfg["train"]["device"],
        plots=True,
    )
    if metrics is None:
        raise RuntimeError("Final validation returned no metrics")

    print("\nFinal validation metrics:")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

    try:
        val_dir = Path(cfg["data"]["dst"]) / "images/val"
        val_imgs = [*val_dir.glob("*.jpg"), *val_dir.glob("*.png")]
        if val_imgs:
            test_img = random.choice(val_imgs)
            print(f"\nRandom visualization example: {test_img}")

            results = final_model.predict(
                source=str(test_img),
                conf=0.25,
                iou=0.7,
                save=True,
                save_conf=True,
                line_width=2
            )

            save_dir = (
                results[0].save_dir if hasattr(results[0], "save_dir") else "runs/detect/predict"
            )
            print(f"Predictions saved to: {save_dir}")
        else:
            print("No val images found — skipping visualization inference")

    except Exception as error:
        logger.warning(f"Could not save the optional prediction preview: {error}")

    logger.info("Staged training and final validation complete.")


if __name__ == "__main__":
    main()
