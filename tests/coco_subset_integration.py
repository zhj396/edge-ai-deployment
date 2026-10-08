"""Dataset-dependency checks. Run with pytest tests/coco_subset_integration.py."""

import ast
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def builder(monkeypatch):
    from train.dataset import build_coco_subset

    pool = Mock()
    pool.map.side_effect = lambda _, paths: [(int(Path(path).stem), None, None) for path in paths]
    monkeypatch.setattr(build_coco_subset, "Pool", lambda *args, **kwargs: pool)
    monkeypatch.setattr(build_coco_subset.random, "shuffle", lambda _: None)
    embedder = Mock()
    embedder.is_similar.return_value = False
    monkeypatch.setattr(build_coco_subset, "Embedder", lambda: embedder)
    return build_coco_subset


@pytest.mark.parametrize("legacy_cache", [False, True], ids=["clean-cache", "path-only-cache"])
def test_sampler_checks_embedding_cache_against_image_bytes(tmp_path, monkeypatch, legacy_cache):
    import numpy as np
    from PIL import Image

    from train.dataset import build_coco_subset as dataset

    image_path = tmp_path / "sample.bmp"
    original = (30, 120, 200)
    replacement = (200, 120, 30)
    Image.new("RGB", (16, 16), original).save(image_path)
    original_stat = image_path.stat()
    cache_path = tmp_path / "embed_cache.npy"
    if legacy_cache:
        np.save(cache_path, {str(image_path): np.asarray(replacement, dtype=np.float32)})

    def encode(source):
        with Image.open(source) as image:
            return np.asarray(image.getpixel((0, 0)), dtype=np.float32)

    embedder = Mock()
    embedder.encode.side_effect = encode
    embedder.is_similar.return_value = False

    def make_pool(_, *, initializer, initargs):
        initializer(*initargs)
        pool = Mock()
        pool.map.side_effect = lambda fn, paths: [fn(path) for path in paths]
        return pool

    monkeypatch.setattr(dataset, "Pool", make_pool)
    monkeypatch.setattr(dataset, "Embedder", lambda: embedder)
    monkeypatch.setattr(dataset, "_WORKER", {})
    monkeypatch.setattr(dataset.torch, "set_num_threads", lambda _: None)
    coco = {
        "categories": [{"id": 1, "name": "person"}],
        "images": [{"id": 1, "file_name": image_path.name}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 8, 8]}],
    }

    def sample():
        cache = dataset.EmbeddingCache(cache_path)
        sampler = dataset.BalancedSampler(["person"], size=12)
        sampler.quotas = {0: 1}
        selected, _, _, _ = sampler.sample(
            coco, tmp_path, "", dataset.FastDedup(6), embedder, cache,
        )
        assert selected == {1}
        return tuple(embedder.add.call_args.args[0])

    assert sample() == original
    assert sample() == original
    assert embedder.encode.call_count == 1

    Image.new("RGB", (16, 16), replacement).save(image_path)
    os.utime(image_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert image_path.stat().st_size == original_stat.st_size
    assert image_path.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert sample() == replacement
    assert sample() == replacement
    assert embedder.encode.call_count == 2


@pytest.mark.parametrize(
    ("is_val", "expected_images", "expected_cars"),
    [(True, {1, 3}, 13), (False, {1, 2, 3}, 16)],
    ids=["validation", "training"],
)
def test_subset_counts_unique_boxes_against_sampling_quotas(
    tmp_path, builder, caplog, is_val, expected_images, expected_cars
):
    classes = ["person", "bicycle", "car"]
    cars_per_image = {1: 11, 2: 3, 3: 2}
    coco = {
        "categories": [{"id": cid, "name": name} for cid, name in enumerate(classes, 1)],
        "images": [{"id": image_id, "file_name": f"{image_id}.jpg"} for image_id in cars_per_image],
        "annotations": [
            {"image_id": image_id, "category_id": cid, "bbox": [offset, 0, 10, 10]}
            for image_id, cars in cars_per_image.items()
            for cid, count in ((2, 1), (3, cars))
            for offset in range(count)
        ],
    }
    first_car = coco["annotations"][1]
    first_car["id"] = 10
    coco["annotations"].append({**first_car, "id": 11})
    sampler = builder.BalancedSampler(classes, size=20)
    sampler.quotas = {1: 20, 2: 10}

    dedup = Mock()
    dedup.is_dup.return_value = False
    cache = builder.EmbeddingCache(tmp_path / "embed_cache.npy")

    with caplog.at_level("INFO", logger=builder.__name__):
        selected, counts, annotations, _ = sampler.sample(
            coco, tmp_path, "images", dedup, builder.Embedder(), cache, is_val=is_val
        )

    assert selected == expected_images
    assert counts == {1: len(expected_images), 2: expected_cars}
    assert [a["id"] for a in annotations[1] if "id" in a] == [10]
    split = "val" if is_val else "train"
    assert f"[{split}] Duplicate box image_id=1 category_id=3" in caplog.text
    assert "kept_id=10 dropped_id=11" in caplog.text
    assert "duplicates removed=1, images affected=1" in caplog.text


@pytest.mark.parametrize(
    ("train_counts", "expected_images", "expected_counts"),
    [({2: 10}, {"2.jpg", "3.jpg"}, {1: 39, 2: 1}), ({}, set(), {})],
    ids=["class-absent-from-train", "empty-training-distribution"],
)
def test_validation_quota_floor_applies_to_classes_absent_from_training(
    tmp_path, builder, train_counts, expected_images, expected_counts,
):
    classes = ["person", "bicycle", "car"]
    boxes_per_image = {1: {3: 1, 2: 40}, 2: {3: 1, 2: 1}, 3: {2: 38}}
    coco = {
        "categories": [{"id": cid, "name": name} for cid, name in enumerate(classes, 1)],
        "images": [
            {"id": image_id, "file_name": f"{image_id}.jpg", "width": 100, "height": 100}
            for image_id in boxes_per_image
        ],
        "annotations": [
            {"image_id": image_id, "category_id": cid, "bbox": [offset, 0, 10, 10]}
            for image_id, per_class in boxes_per_image.items()
            for cid, count in per_class.items()
            for offset in range(count)
        ],
    }
    args = SimpleNamespace(coco_root=tmp_path, out_root=tmp_path / "subset", classes=classes,
                           cache=tmp_path / "embed_cache.npy", phash_th=0)
    dataset = builder.Builder(args)
    val = dataset.build_val(coco, Counter(train_counts), 100, "val2017")

    assert {image["file_name"] for image in val["images"]} == expected_images
    assert Counter(box["category_id"] for box in val["annotations"]) == expected_counts


def test_subset_excludes_crowd_annotations_from_sampling_and_labels(tmp_path, builder):
    classes = [
        "person", "bicycle", "car", "bus", "truck", "motorcycle",
        "dog", "cat", "chair", "bottle", "backpack", "traffic light",
    ]
    coco = {
        "categories": [{"id": cid, "name": name} for cid, name in enumerate(classes, 1)],
        "images": [
            {"id": iid, "file_name": f"{iid}.jpg", "width": 100, "height": 100} for iid in (1, 2)
        ],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100], "iscrowd": 1},
            {"image_id": 1, "category_id": 3, "bbox": [10, 20, 20, 20], "iscrowd": 0},
            {"image_id": 1, "category_id": 3, "bbox": [40, 50, 10, 10]},
            {"image_id": 2, "category_id": 3, "bbox": [0, 0, 100, 100], "iscrowd": 1},
        ],
    }
    args = SimpleNamespace(coco_root=tmp_path, out_root=tmp_path / "subset", classes=classes,
                           cache=tmp_path / "embed_cache.npy", phash_th=0)
    dataset = builder.Builder(args)

    train, counts = dataset.build_dataset(coco, 60, "train2017")
    assert counts == {2: 2}
    val = dataset.build_val(coco, counts, 60, "val2017")

    for split, subset in (("train", train), ("val", val)):
        assert [image["file_name"] for image in subset["images"]] == ["1.jpg"]
        assert len(subset["annotations"]) == 2
        assert all(not annotation.get("iscrowd") for annotation in subset["annotations"])

        # Preselected input can still contain crowd records and duplicate boxes.
        crowd = {**coco["annotations"][0], "image_id": subset["images"][0]["id"], "category_id": 0}
        repeated = {**subset["annotations"][0], "id": 100}
        annotations = [*subset["annotations"], crowd, repeated]
        dataset.convert({**subset, "annotations": annotations}, split)
        labels = dataset.out / "labels" / split
        assert sorted(path.name for path in labels.glob("*.txt")) == ["1.txt"]
        assert (labels / "1.txt").read_text(encoding="utf-8").splitlines() == [
            "2 0.2 0.3 0.2 0.2",
            "2 0.45 0.55 0.1 0.1",
        ]


def test_person_pollution_control_counts_person_instances(tmp_path, builder):
    classes = ["person", "car", "bicycle"]
    instances_per_image = {1: {1: 3, 2: 1}, 2: {1: 2, 2: 1}, 3: {1: 3}}
    coco = {
        "categories": [{"id": cid, "name": name} for cid, name in enumerate(classes, 1)],
        "images": [
            {"id": image_id, "file_name": f"{image_id}.jpg", "width": 100, "height": 100}
            for image_id in instances_per_image
        ],
        "annotations": [
            {"image_id": image_id, "category_id": cid, "bbox": [offset, 0, 10, 10]}
            for image_id, per_class in instances_per_image.items()
            for cid, count in per_class.items()
            for offset in range(count)
        ],
    }
    sampler = builder.BalancedSampler(classes, size=20)
    sampler.quotas = {0: 20, 1: 20, 2: 20}
    dedup = Mock()
    dedup.is_dup.return_value = False
    cache = builder.EmbeddingCache(tmp_path / "embed_cache.npy")

    selected, counts, _, _ = sampler.sample(
        coco, tmp_path, "images", dedup, builder.Embedder(), cache
    )

    # Primary car, 3 person instances: skipped. Primary car, 2 person instances and
    # 1 car (3 instances total): accepted. Primary person, 3 person instances: accepted.
    assert selected == {2, 3}
    assert counts == {0: 5, 1: 1}


def test_copy_paste_allows_polygons_and_disables_mixed_labels(tmp_path):
    from train.yolo_labels import effective_copy_paste

    (tmp_path / "polygon.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4\n", encoding="utf-8")
    assert effective_copy_paste(0.5, tmp_path) == 0.5
    (tmp_path / "box.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="CopyPaste requires polygon labels"):
        assert effective_copy_paste(0.5, tmp_path) == 0


def test_analysis_cli_resolves_quoted_class_ids(tmp_path, monkeypatch):
    dataset = tmp_path / "subset"
    for split, class_ids in (("train", (2, 3)), ("val", (10,))):
        labels = dataset / "labels" / split
        labels.mkdir(parents=True)
        rows = "".join(f"{class_id} 0.5 0.5 0.2 0.2\n" for class_id in class_ids)
        (labels / "image.txt").write_text(rows, encoding="utf-8")
    class_names = [f"class {cid}" for cid in range(12)]
    class_names[2], class_names[10] = "car", "backpack"
    names = "\n".join(f'  "{cid}": {name}' for cid, name in enumerate(class_names))
    (dataset / "data.yaml").write_text(f"names:\n{names}\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    script = Path(__file__).resolve().parents[1] / "train/dataset/analyze_dataset.py"
    result = subprocess.run(
        [sys.executable, str(script), "--root", "subset"], cwd=tmp_path, capture_output=True,
        text=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stderr
    output = tmp_path / "data/analysis_results"
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert re.search(r"^\s*2\s+car\s+1\s+", report, re.MULTILINE)
    assert re.search(r"^\s*10\s+backpack\s+1\s+", report, re.MULTILINE)
    for split, total in (("Train", 2), ("Val", 1)):
        summary = report.split(f"[{split} long tail]\n", 1)[1].splitlines()[0]
        assert ast.literal_eval(summary) == {
            "head_sum": total, "tail_sum": 0, "head_ratio": 1.0, "tail_ratio": 0.0,
        }
    assert (output / "results.json").is_file()
    assert len(list(output.glob("*.png"))) == 4


@pytest.mark.parametrize(("count", "head_ratio"), [(7, 1.0), (0, 0.0)])
def test_long_tail_single_class_uses_head_only(count, head_ratio):
    from train.dataset.analyze_dataset import compute_long_tail

    assert compute_long_tail({0: count}) == {
        "head_sum": count, "tail_sum": 0, "head_ratio": head_ratio, "tail_ratio": 0.0,
    }


@pytest.mark.parametrize(
    ("val_label", "message"),
    [(None, "Label directory does not exist"), ("\n", "No labeled objects"),
     ("12 0.5 0.5 0.2 0.2\n", "class ID 12 is out of range")],
    ids=["missing", "empty", "out-of-range"],
)
def test_analysis_rejects_invalid_validation_split(
    tmp_path, monkeypatch, capsys, val_label, message
):
    from train.dataset import analyze_dataset

    monkeypatch.chdir(tmp_path)
    labels = tmp_path / "subset/labels"
    (labels / "train").mkdir(parents=True)
    (labels / "train/image.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    if val_label is not None:
        (labels / "val").mkdir()
        (labels / "val/image.txt").write_text(val_label, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["analyze_dataset.py", "--root", "subset"])

    with pytest.raises(SystemExit) as result:
        analyze_dataset.main()
    assert result.value.code != 0
    assert message in capsys.readouterr().err
    assert not (tmp_path / "data/analysis_results").exists()
