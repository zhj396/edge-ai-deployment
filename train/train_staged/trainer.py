import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import unwrap_model

from utils import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_trainer import CopyPasteDetectionTrainer  # noqa: E402


class StageDetectionTrainer(CopyPasteDetectionTrainer):
    """Apply stage-specific class weights to the model on each training rank."""

    def set_class_weights(self):
        if not self.args.cls_pw:
            return
        counts = self.get_class_counts().astype(np.float64)
        present = counts > 0
        weights = np.ones_like(counts)
        if present.any():
            observed_weights = (counts[present] + 1e-5) ** -self.args.cls_pw
            weights[present] = observed_weights / observed_weights.mean()
        model = unwrap_model(self.model)
        model.class_weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        if self.world_size <= 1 or self.device.index == 0:
            logger.info(f"Class weights: {weights.round(4).tolist()}")


def _resumable_model(checkpoint):
    """Load a checkpoint with optimizer state and at least one epoch remaining."""
    try:
        if checkpoint.is_file():
            model = YOLO(checkpoint.as_posix())
            state = model.ckpt or {}
            epoch = state.get("epoch", -1)
            epochs = (state.get("train_args") or {}).get("epochs", 0)
            if 0 <= epoch < epochs - 1 and state.get("optimizer") is not None:
                return model
    except Exception as error:
        logger.warning(f"Cannot load checkpoint {checkpoint}: {error}")
    logger.warning(f"Checkpoint {checkpoint} is unavailable for resume; starting a fresh attempt")
    return None


def train_stage(cfg, stage, weights, resume_checkpoint, track_checkpoint):
    if resume_checkpoint is not None:
        model = _resumable_model(resume_checkpoint)
        if model is not None:
            logger.info(f"=== Stage {stage}: resume from {resume_checkpoint} ===")
            model.train(trainer=StageDetectionTrainer, resume=True)
            return str(model.trainer.best)

    logger.info(f"=== Stage {stage}: start ===")
    model = YOLO(weights)

    # ====================== Stage-specific parameters ======================
    stage_cfg = cfg["stages"][stage]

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
        "cls_pw": 0.0 if stage == "A" else 0.7,
        "dfl": stage_cfg["dfl"],

        # Augmentation — per-stage values override the global defaults
        "mosaic": stage_cfg["mosaic"],
        "mixup": stage_cfg["mixup"],
        "copy_paste": stage_cfg.get("copy_paste", 0.0),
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
        "exist_ok": cfg.get("exist_ok", True),
    }

    # ====================== Freeze setting (light or off) ======================
    if "freeze" in stage_cfg:
        overrides["freeze"] = stage_cfg["freeze"]
    else:
        overrides["freeze"] = None  # freeze nothing

    def new_trainer(**kwargs):
        trainer = StageDetectionTrainer(**kwargs)
        track_checkpoint(trainer.last)
        return trainer

    model.train(trainer=new_trainer, **overrides)
    best_path = str(model.trainer.best)
    logger.info(f"Stage {stage}: done ? best weights: {best_path}")
    return best_path
