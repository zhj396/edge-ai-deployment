"""Read YOLO annotations and check CopyPaste label compatibility."""

import warnings
from collections import Counter
from contextlib import closing
from pathlib import Path


def _label_rows(label_dir):
    label_dir = Path(label_dir)
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")
    for path in label_dir.rglob("*.txt"):
        with path.open(encoding="utf-8") as labels:
            for line_number, line in enumerate(labels, 1):
                fields = line.split()
                if fields:
                    yield path, line_number, fields


def count_instances(label_dir, num_classes=None):
    """Count labeled objects, with file and line information for invalid class IDs."""
    counts = Counter()
    for path, line_number, fields in _label_rows(label_dir):
        try:
            class_id = int(fields[0])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid class ID {fields[0]!r}") from error
        if class_id < 0 or (num_classes is not None and class_id >= num_classes):
            raise ValueError(f"{path}:{line_number}: class ID {class_id} is out of range")
        counts[class_id] += 1
    if not counts:
        raise ValueError(f"No labeled objects found in {label_dir}")
    return counts


def effective_copy_paste(probability, label_dir):
    """Enable CopyPaste only when the training labels provide polygons."""
    if probability is None or not 0 < probability <= 1:
        return probability

    has_polygons = False
    with closing(_label_rows(label_dir)) as rows:
        for _, _, fields in rows:
            # A polygon label has a class ID followed by at least three coordinate pairs.
            if len(fields) < 7 or len(fields) % 2 == 0:
                break
            has_polygons = True
        else:
            if has_polygons:
                return probability

    warnings.warn(f"CopyPaste requires polygon labels throughout {label_dir}. Using copy_paste=0.",
                  stacklevel=2)
    return 0.0
