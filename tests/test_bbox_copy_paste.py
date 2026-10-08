import importlib.util
from pathlib import Path

import numpy as np


def load_copy_paste():
    path = Path(__file__).resolve().parents[1] / "train" / "bbox_copy_paste.py"
    spec = importlib.util.spec_from_file_location("bbox_copy_paste", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.paste_flipped_boxes


paste_flipped_boxes = load_copy_paste()


def test_copies_flipped_pixels_and_reports_the_new_box():
    image = np.arange(60, dtype=np.uint8).reshape(6, 10)
    original = image.copy()
    boxes = np.asarray([[1, 2, 3, 4]], dtype=np.float32)

    result, pasted, sources = paste_flipped_boxes(image, boxes, 1.0)

    expected = original.copy()
    expected[2:4, 7:9] = original[2:4, 1:3][:, ::-1]
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(pasted, [[7, 2, 9, 4]])
    assert sources == [0]


def test_skips_source_and_destination_overlaps():
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    boxes = np.asarray([[1, 1, 3, 4], [2, 2, 4, 5], [4, 1, 6, 3]], dtype=np.float32)

    result, pasted, sources = paste_flipped_boxes(image, boxes, 1.0)

    assert result is image
    assert pasted.shape == (0, 4)
    assert sources == []


def test_zero_probability_preserves_sample():
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    boxes = np.asarray([[1, 1, 3, 4]], dtype=np.float32)

    result, pasted, sources = paste_flipped_boxes(image, boxes, 0.0)

    assert result is image
    assert pasted.shape == (0, 4)
    assert sources == []
