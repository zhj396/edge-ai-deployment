"""Copy-Paste augmentation for bounding-box detection labels."""

import random
from copy import deepcopy

import numpy as np


def _overlaps(box, boxes):
    return ((box[:2] < boxes[:, 2:]) & (box[2:] > boxes[:, :2])).all(axis=1)


def paste_flipped_boxes(image, boxes, probability):
    """Paste flipped object crops and return the new boxes and source indices."""
    h, w = image.shape[:2]
    clipped = np.clip(boxes, 0, (w, h, w, h))
    crops = np.concatenate((np.floor(clipped[:, :2]), np.ceil(clipped[:, 2:])), axis=1).astype(int)
    pasted = []
    selected = []
    result = image

    for index, (x1, y1, x2, y2) in enumerate(crops):
        if (clipped[index, :2] >= clipped[index, 2:]).any() or random.random() >= probability:
            continue
        source_overlaps = _overlaps(crops[index], clipped)
        source_overlaps[index] = False
        destination = np.array((w - x2, y1, w - x1, y2))
        if source_overlaps.any() or _overlaps(destination, clipped).any():
            continue
        if pasted and _overlaps(destination, np.asarray(pasted)).any():
            continue

        if result is image:
            result = image.copy()
        result[y1:y2, w - x2:w - x1] = image[y1:y2, x1:x2][:, ::-1]
        pasted.append(destination)
        selected.append(index)

    return result, np.asarray(pasted, dtype=np.float32).reshape(-1, 4), selected


class BBoxCopyPaste:
    """Use object crops for bbox labels and native Copy-Paste for polygons."""

    def __init__(self, native):
        self.native = native

    def __call__(self, labels):
        instances = labels["instances"]
        if len(instances.segments):
            return self.native(labels)
        if not self.native.p or not len(instances):
            return labels

        image = labels["img"]
        h, w = image.shape[:2]
        absolute = deepcopy(instances)
        absolute.convert_bbox("xyxy")
        absolute.denormalize(w, h)
        result, boxes, selected = paste_flipped_boxes(image, absolute.bboxes, self.native.p)
        if selected:
            added = type(instances)(boxes, segments=absolute.segments, bbox_format="xyxy",
                                    normalized=False)
            labels["img"] = result
            labels["instances"] = type(instances).concatenate([absolute, added])
            labels["cls"] = np.concatenate((labels["cls"], labels["cls"][selected]), axis=0)
        return labels
