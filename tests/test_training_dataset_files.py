import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture()
def dataset_files():
    path = Path(__file__).resolve().parents[1] / "train" / "dataset_files.py"
    spec = importlib.util.spec_from_file_location("dataset_files", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_subset(path, stem):
    for split in ("train", "val"):
        images = path / "images" / split
        labels = path / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        (images / f"{stem}.jpg").write_bytes(b"image")
        (labels / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1", encoding="utf-8")


def test_staging_reuses_matching_complete_copy_and_refreshes_other_sources(dataset_files, tmp_path):
    first, second, destination = (tmp_path / name for name in ("first", "second", "staged"))
    make_subset(first, "first")
    make_subset(second, "second")
    dataset_files.stage_dataset(first, destination)

    labels = destination / "labels"
    cache = labels / "train.cache"
    cache.touch()
    dataset_files.stage_dataset(first, destination)
    assert cache.is_file()

    (labels / "train" / "first.txt").unlink()
    dataset_files.stage_dataset(first, destination)
    assert (labels / "train" / "first.txt").is_file()
    assert not cache.exists()

    dataset_files.stage_dataset(second, destination)
    assert {path.name for path in (labels / "train").iterdir()} == {"second.txt"}


def change_label_preserving_metadata(path):
    original = path.stat()
    path.write_bytes(b"1 0.5 0.5 0.1 0.1")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    updated = path.stat()
    assert (updated.st_size, updated.st_mtime_ns) == (original.st_size, original.st_mtime_ns)


@pytest.mark.parametrize("modified_side", ["source", "destination"])
def test_staging_refreshes_changed_bytes_with_matching_metadata(
    dataset_files, tmp_path, modified_side
):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    make_subset(source, "example")
    dataset_files.stage_dataset(source, destination)

    label = Path("labels/train/example.txt")
    change_label_preserving_metadata(tmp_path / modified_side / label)
    assert (destination / label).read_bytes() != (source / label).read_bytes()

    dataset_files.stage_dataset(source, destination)

    assert (destination / label).read_bytes() == (source / label).read_bytes()


def test_publish_rejects_corrupted_copy_with_matching_metadata(
    dataset_files, tmp_path, monkeypatch
):
    first, second, destination = (tmp_path / name for name in ("first", "second", "staged"))
    make_subset(first, "first")
    make_subset(second, "second")
    dataset_files.stage_dataset(first, destination)
    copytree = dataset_files.shutil.copytree

    def copy_then_corrupt(src, staged, *args, **kwargs):
        result = copytree(src, staged, *args, **kwargs)
        if src == second.resolve():
            change_label_preserving_metadata(Path(staged) / "labels/train/second.txt")
        return result

    monkeypatch.setattr(dataset_files.shutil, "copytree", copy_then_corrupt)
    with pytest.raises(RuntimeError, match="Dataset changed while copying"):
        dataset_files.stage_dataset(second, destination)

    assert (destination / "labels" / "train" / "first.txt").is_file()


def test_copy_failure_leaves_existing_dataset_available(dataset_files, tmp_path, monkeypatch):
    first, second, destination = (tmp_path / name for name in ("first", "second", "staged"))
    make_subset(first, "first")
    make_subset(second, "second")
    dataset_files.stage_dataset(first, destination)

    def fail_copy(src, staged, **kwargs):
        (staged / "images" / "train").mkdir(parents=True)
        raise OSError("interrupted")

    monkeypatch.setattr(dataset_files.shutil, "copytree", fail_copy)
    with pytest.raises(OSError, match="interrupted"):
        dataset_files.stage_dataset(second, destination)
    assert (destination / "images" / "train" / "first.jpg").is_file()


def test_unmanaged_destination_with_images_is_preserved(dataset_files, tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    make_subset(source, "source")
    (destination / "images").mkdir(parents=True)
    other = destination / "notes.txt"
    other.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot verify ownership"):
        dataset_files.stage_dataset(source, destination)

    assert other.read_text(encoding="utf-8") == "keep"


def test_unmanaged_file_inside_staged_copy_is_preserved(dataset_files, tmp_path):
    first, second, destination = (tmp_path / name for name in ("first", "second", "staged"))
    make_subset(first, "first")
    make_subset(second, "second")
    dataset_files.stage_dataset(first, destination)
    other = destination / "labels" / "train" / "notes.txt"
    other.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="unmanaged dataset entries"):
        dataset_files.stage_dataset(second, destination)

    assert other.read_text(encoding="utf-8") == "keep"
    assert (destination / "images" / "train" / "first.jpg").is_file()


def test_legacy_staging_record_supports_verified_refresh(dataset_files, tmp_path):
    first, second, destination = (tmp_path / name for name in ("first", "second", "staged"))
    make_subset(first, "first")
    make_subset(second, "second")
    dataset_files.stage_dataset(first, destination)
    marker = destination / ".dataset-source.json"
    marker.write_text(json.dumps(str(first.resolve())), encoding="utf-8")

    dataset_files.stage_dataset(second, destination)

    assert (destination / "images" / "train" / "second.jpg").is_file()
    assert json.loads(marker.read_text(encoding="utf-8"))["source"] == str(second.resolve())


def test_failed_publish_restores_previous_dataset(dataset_files, tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    destination = tmp_path / "dataset"
    make_subset(staged, "new")
    make_subset(destination, "old")
    rename = Path.rename

    def fail_publish(path, target):
        if path == staged:
            raise OSError("publish failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        dataset_files.publish_dataset(staged, destination)
    assert (destination / "images" / "train" / "old.jpg").is_file()


def test_build_does_not_replace_a_legacy_output(dataset_files, tmp_path):
    output = tmp_path / "output"
    staged = tmp_path / "staged"
    make_subset(output, "old")
    make_subset(staged, "new")
    notes = output / "images" / "train" / "notes.txt"
    notes.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot verify ownership of dataset output"):
        dataset_files.publish_built_dataset(staged, output)

    assert notes.read_text(encoding="utf-8") == "keep"
    assert (output / "images" / "train" / "old.jpg").is_file()


def test_rebuild_checks_for_unmanaged_nested_entries_before_publishing(dataset_files, tmp_path):
    first, second, output = (tmp_path / name for name in ("first", "second", "output"))
    make_subset(first, "old")
    make_subset(second, "new")
    dataset_files.publish_built_dataset(first, output)
    dataset_files.check_built_dataset(output)

    notes = output / "images" / "train" / "notes.txt"
    notes.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="images/train/notes.txt"):
        dataset_files.publish_built_dataset(second, output)

    assert notes.read_text(encoding="utf-8") == "keep"
    assert (output / "images" / "train" / "old.jpg").is_file()

    notes.unlink()
    dataset_files.publish_built_dataset(second, output)
    assert {path.name for path in (output / "images" / "train").iterdir()} == {"new.jpg"}

    working_copy = tmp_path / "copy"
    dataset_files.stage_dataset(output, working_copy)
    assert (working_copy / "images" / "train" / "new.jpg").is_file()
    assert not (working_copy / dataset_files.BUILD_MARKER).exists()
