import sys
from pathlib import Path
import numpy as np

if not __package__ or __package__ == "train_staged":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "train.train_staged"

from ..subset_storage import stage_subset, write_training_yaml
from ..yolo_labels import count_instances
from .utils import logger


def prepare_dataset(src, dst):
    """Prepare the writable copy of the selected COCO subset."""
    stage_subset(src, dst)


def create_yaml(dst, yaml_path):
    write_training_yaml(dst, yaml_path)
    logger.info(f"Dataset config written: {yaml_path}")


def compute_class_weights(label_dir, num_classes=12, power=0.7, smooth=1e-5):
    """Normalize inverse-frequency weights for the classes present in the labels.

    Absent classes retain unit weight for negative classification examples.

    ``power`` controls the weighting strength:
        0.0 → no weighting at all
        0.5 → mild
        0.7 → recommended (used for the staged runs)
        1.0 → strong
    """
    logger.info("Counting class instances in %s", label_dir)
    counts = count_instances(label_dir, num_classes)
    arr = np.array([counts.get(i, 0) for i in range(num_classes)], dtype=float)
    present = arr > 0
    inverse = 1.0 / np.power(arr[present] + smooth, power)
    weights = np.ones_like(arr)
    weights[present] = inverse / inverse.mean()

    logger.info(f"Class counts: {arr.astype(int).tolist()}")
    logger.info(f"Class weights (power={power}): {np.round(weights, 4).tolist()}")
    return weights.tolist()
