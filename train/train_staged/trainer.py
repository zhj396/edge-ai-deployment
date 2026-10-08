import os
import sys
from contextlib import nullcontext
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import unwrap_model
import torch

if not __package__ or __package__ == "train_staged":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.train_staged"

from ..ddp import normalize_ddp_model_path
from ..run_storage import TrainingRuns, training_run_dir
from ..yolo_labels import effective_copy_paste
from .utils import logger


def stage_checkpoint(cfg, stage):
    """Resolve the named run for an explicit standalone resume."""
    return training_run_dir(cfg["project"], f"{cfg['experiment']}_{stage}") / "weights" / "last.pt"


def _load_resume_model(path):
    """Load a checkpoint with the state needed to continue an unfinished run."""
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Checkpoint file is missing at {path}")
    model = YOLO(str(path))
    state = model.ckpt
    epoch = state.get("epoch")
    train_args = state.get("train_args", {})
    epochs = train_args.get("epochs")
    if not isinstance(epoch, int) or epoch < 0 or state.get("optimizer") is None:
        raise ValueError("Checkpoint is missing the saved epoch or optimizer state")
    if not isinstance(epochs, int) or epochs <= 0 or not train_args.get("optimizer"):
        raise ValueError("Checkpoint is missing the training schedule or optimizer setting")
    if epoch + 1 >= epochs:
        raise ValueError(f"Checkpoint has reached its {epochs} configured epochs")
    return model


def _completed_checkpoint(trainer, stage):
    """Select the completed stage's checkpoint for validation or the next stage."""
    if trainer.best.is_file():
        logger.info("Stage %s completed with checkpoint %s", stage, trainer.best)
        return str(trainer.best)
    if trainer.last.is_file():
        logger.warning("Stage %s selected the last checkpoint at %s", stage, trainer.last)
        return str(trainer.last)
    raise FileNotFoundError(
        f"Stage {stage} expected a checkpoint at {trainer.best} or {trainer.last}"
    )


class WeightedDetectionTrainer(DetectionTrainer):
    """Install the stage's weight vector on the detection model on every rank."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, *, class_weights=None):
        overrides = dict(overrides or {})
        self.stage_weights = overrides.pop("stage_class_weights", class_weights)
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)
        if self.ddp:
            # Ultralytics serializes the parent trainer's arguments into its worker script.
            self.args.stage_class_weights = [float(weight) for weight in self.stage_weights]
            # The generated launcher imports this module from outside the repository.
            root = str(Path(__file__).resolve().parents[__name__.count(".")])
            existing = os.environ.get("PYTHONPATH", "")
            if root not in existing.split(os.pathsep):
                os.environ["PYTHONPATH"] = os.pathsep.join([root, existing]) if existing else root

    def set_model_attributes(self):
        super().set_model_attributes()
        # The stage vector is ready before Ultralytics' optional automatic weighting step.
        self.set_class_weights()

    def set_class_weights(self):
        model = unwrap_model(self.model)
        model.class_weights = torch.as_tensor(self.stage_weights, dtype=torch.float32,
                                              device=self.device)

    def _setup_train(self):
        super()._setup_train()
        model = unwrap_model(self.model)
        expected = torch.as_tensor(
            self.stage_weights, dtype=torch.float32, device=self.device
        ).flatten()
        num_classes = self.data["nc"]
        if expected.numel() != num_classes:
            raise ValueError(f"Expected {num_classes} stage class weights, got {expected.numel()}.")

        # Reuse any criterion initialized by resume_training, including its schedule state.
        if getattr(model, "criterion", None) is None:
            model.criterion = model.init_criterion()
        criterion = model.criterion
        losses = (criterion,)
        if getattr(model, "end2end", False):
            losses = (getattr(criterion, "one2many", None), getattr(criterion, "one2one", None))
        for loss in losses:
            actual = getattr(loss, "class_weights", None)
            if not isinstance(actual, torch.Tensor) or not torch.equal(actual.flatten(), expected):
                raise RuntimeError(
                    "Detection loss did not receive the configured stage class weights. "
                    "Check the Ultralytics version pinned in train/requirements.txt."
                )


def train_stage(cfg, stage: str, weights: str, class_weights=None, resume: bool = False,
                checkpoint=None, *, runs=None):
    with (TrainingRuns() if runs is None else nullcontext(runs)) as training_runs:
        return _train_stage(cfg, stage, weights, class_weights, resume, checkpoint, training_runs)


def _train_stage(cfg, stage, weights, class_weights, resume, checkpoint, runs):
    def make_trainer(**kwargs):
        if class_weights is None:
            trainer = DetectionTrainer(**kwargs)
        else:
            trainer = WeightedDetectionTrainer(**kwargs, class_weights=class_weights)
        normalize_ddp_model_path(trainer)
        if checkpoint is not None:
            checkpoint.watch(trainer.last)
        return trainer

    if resume:
        last_ckpt = checkpoint.path if checkpoint is not None else stage_checkpoint(cfg, stage)
        run_dir = None
        if last_ckpt is not None:
            run_dir = runs.lock_existing(last_ckpt.parent.parent)
        try:
            model = _load_resume_model(last_ckpt)
        except (OSError, TypeError, ValueError) as error:
            if checkpoint is None:
                raise
            logger.warning("Stage %s cannot resume from %s (%s). Starting a fresh run from %s.",
                           stage, last_ckpt, error, weights)
        else:
            logger.info(f"=== Stage {stage}: resume from {last_ckpt} ===")
            model.train(trainer=make_trainer, resume=str(last_ckpt),
                        save_dir=str(run_dir), data=cfg["data"]["yaml"])
            return _completed_checkpoint(model.trainer, stage)

    is_retry = resume or (checkpoint is not None and checkpoint.path is not None)
    logger.info(f"=== Stage {stage}: start ===")
    model = YOLO(weights)

    # ====================== Stage-specific parameters ======================
    stage_cfg = cfg["stages"][stage]
    copy_paste = effective_copy_paste(stage_cfg.get("copy_paste", 0.0),
                                      Path(cfg["data"]["dst"]) / "labels/train")

    overrides = {
        "data": cfg["data"]["yaml"],
        "imgsz": cfg["model"]["imgsz"],
        "device": cfg["train"]["device"],
        "batch": cfg["train"]["batch"],
        "workers": cfg["train"]["workers"],
        "multi_scale": cfg["train"]["multi_scale"],
        "epochs": cfg["train"]["epochs"][stage],
        "patience": cfg["train"].get("patience", 50),
        "save_period": cfg["train"].get("save_period", 10),
        "amp": True,

        # Optimizer
        "optimizer": cfg["optimizer"]["name"],
        "lr0": cfg["optimizer"]["lr0"],
        "lrf": cfg["optimizer"]["lrf"],
        "weight_decay": cfg["optimizer"]["weight_decay"],
        "cos_lr": cfg["optimizer"].get("cos_lr", True),
        "warmup_epochs": cfg["optimizer"].get("warmup_epochs", 3.0),
        "warmup_momentum": cfg["optimizer"].get("warmup_momentum", 0.8),
        "warmup_bias_lr": cfg["optimizer"].get("warmup_bias_lr", 0.1),

        # Loss gains — read from the per-stage config (highest priority)
        "box": stage_cfg["box"],
        "cls": stage_cfg["cls"],
        "dfl": stage_cfg["dfl"],

        # Augmentation — per-stage values override the global defaults
        "mosaic": stage_cfg["mosaic"],
        "mixup": stage_cfg["mixup"],
        "copy_paste": copy_paste,
        "hsv_h": cfg["augment"].get("hsv_h", 0.015),
        "hsv_s": stage_cfg.get("hsv_s", cfg["augment"].get("hsv_s", 0.7)),
        "hsv_v": stage_cfg.get("hsv_v", cfg["augment"].get("hsv_v", 0.4)),
        "degrees": stage_cfg.get("degrees", cfg["augment"].get("degrees", 10.0)),
        "translate": cfg["augment"].get("translate", 0.1),
        "scale": stage_cfg.get("scale", cfg["augment"].get("scale", 0.5)),
        "shear": stage_cfg.get("shear", cfg["augment"].get("shear", 2.0)),
        "fliplr": cfg["augment"].get("fliplr", 0.5),

        # Project settings
        "project": cfg["project"],
        "name": f"{cfg['experiment']}_{stage}",
        "seed": cfg.get("seed", 42),
        "deterministic": cfg.get("deterministic", False),
        "val": cfg.get("val", True),
        "plots": cfg.get("plots", True),
        "save": cfg.get("save", True),
        "exist_ok": not is_retry and cfg.get("exist_ok", False),
    }

    # ====================== Freeze setting (light or off) ======================
    if "freeze" in stage_cfg:
        overrides["freeze"] = stage_cfg["freeze"]
    else:
        overrides["freeze"] = None  # freeze nothing

    # ====================== Train ======================
    preferred = training_run_dir(overrides["project"], overrides["name"], weights)
    save_dir = runs.reserve(preferred, exist_ok=overrides["exist_ok"])
    model.train(trainer=make_trainer, resume=False, save_dir=str(save_dir), **overrides)
    return _completed_checkpoint(model.trainer, stage)
