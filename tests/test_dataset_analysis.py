import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def count_instances():
    path = Path(__file__).resolve().parents[1] / "train" / "dataset" / "analyze_dataset.py"
    spec = importlib.util.spec_from_file_location("analyze_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.count_instances


def test_counts_valid_boundary_boxes_and_polygons(count_instances, tmp_path):

    (tmp_path / "boxes.txt").write_text(
        "0 0.1 0.9 0.2 0.2\n1 0.5 0.5 1 1\n", encoding="utf-8"
    )
    (tmp_path / "polygons.txt").write_text(
        "1 0 0 0 1 1 1 1 0\n0 0.1 0.1 0.8 0.1 0.2 0.8\n", encoding="utf-8"
    )

    assert count_instances(tmp_path, 2) == {0: 2, 1: 2}


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("0 2.0 -1 0 0.2", "normalized"),
        ("0 0.5 0.5 0 0.2", "positive"),
        ("0 0.9 0.5 0.3 0.2", "beyond the image bounds"),
        ("0 0.5 0.1 0.2 0.4", "beyond the image bounds"),
        ("0 0.5 0.5 nan 0.2", "finite"),
        ("0 0.5 0.5 0.2", "coordinate pairs"),
        ("0 0.1 0.1 0.8 0.1 0.2", "coordinate pairs"),
        ("0 0.1 0.1 0.2 0.3 0.3 0.5", "positive area"),
        ("0 0.1 0.1 0.8 0.1 1.1 0.8", "normalized"),
    ],
)
def test_invalid_geometry_reports_the_label_file_and_line(
    count_instances, tmp_path, label, message
):
    path = tmp_path / "invalid.txt"
    path.write_text(f"0 0.5 0.5 0.2 0.2\n{label}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"invalid[.]txt:2: .*{message}"):
        count_instances(tmp_path, 1)
