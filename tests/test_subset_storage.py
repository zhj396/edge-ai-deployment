import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from train import subset_storage as storage


def write_subset(root, name, label):
    for split in ("train", "val"):
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        (images / f"{name}.jpg").write_bytes(b"sample")
        (labels / f"{name}.txt").write_text(label)


def test_rebuild_publishes_only_the_selected_samples(tmp_path):
    dst = tmp_path / "subset"
    with storage.build_subset_at(dst) as new:
        write_subset(new, "first", "first")
    (dst / "embed_cache.npy").write_bytes(b"cached")
    with storage.build_subset_at(dst) as new:
        write_subset(new, "second", "second")
    assert list((dst / "images/train").iterdir()) == [dst / "images/train/second.jpg"]
    assert list((dst / "labels/val").iterdir()) == [dst / "labels/val/second.txt"]
    assert (dst / "embed_cache.npy").read_bytes() == b"cached"


@pytest.mark.parametrize("empty_directory", storage.SPLIT_DIRS)
def test_empty_split_preserves_published_subset(tmp_path, empty_directory):
    dst = tmp_path / "subset"
    write_subset(dst, "old", "old")
    (dst / "data.yaml").write_bytes(b"path: old\n")
    original = {
        path.relative_to(dst): path.read_bytes() for path in dst.rglob("*") if path.is_file()
    }

    with pytest.raises(ValueError, match=f"Dataset split {empty_directory} contains no samples"):
        with storage.build_subset_at(dst) as new:
            write_subset(new, "new", "new")
            (new / "data.yaml").write_bytes(b"path: new\n")
            for path in (new / empty_directory).iterdir():
                path.unlink()

    published = {
        path.relative_to(dst): path.read_bytes() for path in dst.rglob("*") if path.is_file()
    }
    assert published == original
    assert not storage._pending(dst).exists()


def test_stage_repairs_partial_copy_and_changed_same_size_labels(tmp_path, monkeypatch):
    src, dst = tmp_path / "input", tmp_path / "working"
    write_subset(src, "sample", "1")
    (dst / "images/train").mkdir(parents=True)
    storage.stage_subset(src, dst)
    label = Path("labels/train/sample.txt")
    assert (dst / label).read_text() == "1"

    other = tmp_path / "other"
    write_subset(other, "sample", "2")
    (dst / "images/val/obsolete.jpg").touch()
    (dst / "labels/train.cache").touch()
    storage.stage_subset(other, dst)
    assert (dst / label).read_text() == "2"
    assert not (dst / "images/val/obsolete.jpg").exists()
    assert not (dst / "labels/train.cache").exists()

    (other / label).write_text("3")
    storage.stage_subset(other, dst)
    assert (dst / label).read_text() == "3"
    monkeypatch.setattr(storage.shutil, "copytree", lambda *a, **kw: pytest.fail("redundant copy"))
    storage.stage_subset(other, dst)


@pytest.mark.parametrize("refresh", [False, True], ids=["reuse", "refresh"])
def test_stage_removes_top_level_entries_deleted_from_source(tmp_path, monkeypatch, refresh):
    src, dst = tmp_path / "input", tmp_path / "working"
    write_subset(src, "sample", "1")
    manifest = Path("split_manifest.txt")
    (src / manifest).write_bytes(b"source split")
    metadata = src / "metadata"
    metadata.mkdir()
    (metadata / "note.txt").write_bytes(b"source metadata")
    storage.stage_subset(src, dst)
    assert (dst / manifest).is_file()
    assert (dst / "metadata/note.txt").is_file()

    (dst / "local-note.txt").write_bytes(b"local")
    (src / manifest).unlink()
    (metadata / "note.txt").unlink()
    metadata.rmdir()
    label = Path("labels/train/sample.txt")
    if refresh:
        (src / label).write_text("2")
    else:
        monkeypatch.setattr(
            storage.shutil, "copytree", lambda *args, **kwargs: pytest.fail("redundant copy"),
        )

    storage.stage_subset(src, dst)

    assert not (dst / manifest).exists()
    assert not (dst / "metadata").exists()
    assert (dst / "local-note.txt").read_bytes() == b"local"
    assert (dst / label).read_text() == ("2" if refresh else "1")


def test_staging_a_legacy_copy_tracks_matching_source_entries(tmp_path, monkeypatch):
    src, dst = tmp_path / "input", tmp_path / "working"
    for root in (src, dst):
        write_subset(root, "sample", "1")
        (root / "split_manifest.txt").write_bytes(b"source split")
    (dst / "local-note.txt").write_bytes(b"local")
    monkeypatch.setattr(
        storage.shutil, "copytree", lambda *args, **kwargs: pytest.fail("redundant copy"),
    )

    storage.stage_subset(src, dst)
    (src / "split_manifest.txt").unlink()
    storage.stage_subset(src, dst)

    assert not (dst / "split_manifest.txt").exists()
    assert (dst / "local-note.txt").read_bytes() == b"local"


def test_failed_removal_restores_copied_entry_and_tracking(tmp_path, monkeypatch):
    src, dst = tmp_path / "input", tmp_path / "working"
    write_subset(src, "sample", "1")
    name = "split_manifest.txt"
    (src / name).write_bytes(b"source split")
    storage.stage_subset(src, dst)
    (src / name).unlink()
    rename = Path.rename

    def fail_after_retiring(path, target):
        moved = rename(path, target)
        if path == dst / name and target.parent.name == "old":
            raise OSError("injected removal failure")
        return moved

    with monkeypatch.context() as injected:
        injected.setattr(Path, "rename", fail_after_retiring)
        with pytest.raises(OSError, match="removal failure"):
            storage.stage_subset(src, dst)

    assert (dst / name).read_bytes() == b"source split"
    assert not storage._pending(dst).exists()
    storage.stage_subset(src, dst)
    assert not (dst / name).exists()


def test_failed_publication_restores_previous_subset(tmp_path, monkeypatch):
    dst = tmp_path / "subset"
    write_subset(dst, "old", "old")
    rename = Path.rename

    def fail_on_new_labels(path, target):
        if path.name == "labels" and path.parent.name == "new":
            raise OSError("injected publish failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_on_new_labels)
    with pytest.raises(OSError, match="publish failure"), storage.build_subset_at(dst) as new:
        write_subset(new, "new", "new")
    assert (dst / "images/train/old.jpg").is_file()
    assert (dst / "labels/val/old.txt").read_text() == "old"
    assert not (dst / "images/train/new.jpg").exists()


def test_stopped_publisher_recovers_before_another_copy_reads_it(tmp_path):
    dst, working = tmp_path / "subset", tmp_path / "working"
    write_subset(dst, "old", "old")
    script = """
import os, sys
from pathlib import Path
from train.subset_storage import SPLIT_DIRS, build_subset_at

rename = Path.rename
def interrupt(path, target):
    result = rename(path, target)
    if path.parent.name == 'new' and path.name == 'images':
        os._exit(19)
    return result

Path.rename = interrupt
with build_subset_at(sys.argv[1]) as new:
    for split in SPLIT_DIRS:
        directory = new / split
        directory.mkdir(parents=True)
        filename = 'new.jpg' if split.startswith('images/') else 'new.txt'
        (directory / filename).write_bytes(b'new')
"""
    repo = Path(__file__).resolve().parents[1]
    assert subprocess.run([sys.executable, "-c", script, str(dst)], cwd=repo).returncode == 19
    storage.stage_subset(dst, working)
    assert (working / "images/train/old.jpg").is_file()
    assert (working / "labels/train/old.txt").read_text() == "old"


def test_running_training_keeps_its_copy_until_it_finishes(tmp_path):
    first, second, dst = tmp_path / "one", tmp_path / "two", tmp_path / "working"
    write_subset(first, "a", "1")
    write_subset(second, "b", "2")
    started = Event()

    def replace_copy():
        started.set()
        storage.stage_subset(second, dst)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with storage.training_subset(first, dst):
            future = pool.submit(replace_copy)
            assert started.wait(5)
            assert not future.done()
            assert (dst / "labels/train/a.txt").read_text() == "1"
        future.result(timeout=5)
    assert (dst / "labels/train/b.txt").read_text() == "2"
