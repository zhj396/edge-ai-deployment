"""Publish COCO subsets and verify writable training copies."""

import hashlib
import json
import logging
import os
import shutil
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic

import yaml
from filelock import FileLock, Timeout


logger = logging.getLogger(__name__)
SPLIT_DIRS = ("images/train", "images/val", "labels/train", "labels/val")
# The cache filter keeps this record local to each working copy.
_COPY_ENTRIES = ".subset-copy-entries.cache"


def _check_layout(root):
    for name in SPLIT_DIRS:
        if not (root / name).is_dir():
            raise FileNotFoundError(f"Dataset split directory missing: {root / name}")


def _manifest(root, names):
    _check_layout(root)
    files = {}
    next_report = monotonic() + 10
    for name in names:
        entry = root / name
        paths = entry.rglob("*") if entry.is_dir() else (entry,)
        for path in paths:
            if path.is_file() and not path.name.endswith(".cache"):
                with path.open("rb") as stream:
                    files[path.relative_to(root)] = hashlib.file_digest(stream, "sha256").digest()
                now = monotonic()
                if now >= next_report:
                    logger.info("Hashed %d dataset files under %s", len(files), root)
                    next_report = now + 10
    return files


def _pending(destination):
    return destination.parent / f".{destination.name}.subset-publish"


def _is_top_level_name(name):
    return (
        isinstance(name, str) and name not in {"", ".", ".."}
        and "\0" not in name and Path(name).name == name
    )


def _restore(destination):
    """Restore the old entries after an exception or a stopped publisher."""
    pending = _pending(destination)
    if not pending.exists():
        return
    if not (pending / "subset-publication-v1").is_file():
        raise FileExistsError(f"Unrecognized dataset staging directory: {pending}")
    logger.info("Recovering interrupted dataset publication: %s", destination)
    entries = pending / "entries.json"
    plan = json.loads(entries.read_text(encoding="utf-8")) if entries.exists() else {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        discard = Path(tmp) / "discard"
        discard.mkdir()
        for name, existed in plan.items():
            if not _is_top_level_name(name):
                raise ValueError(f"Invalid subset publication entry: {name!r}")
            previous = pending / "old" / name
            target = destination / name
            if os.path.lexists(previous) or not existed:
                if os.path.lexists(target):
                    target.rename(discard / name)
                if existed:
                    previous.rename(target)
        pending.rename(Path(tmp) / "recovered")


@contextmanager
def _publish_to(destination, *, remove=()):
    """Prepare a snapshot on the destination filesystem and roll back a failed publication."""
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        journal = Path(tmp) / "journal"
        (journal / "new").mkdir(parents=True)
        (journal / "old").mkdir(parents=True)
        (journal / "subset-publication-v1").touch()
        pending = _pending(destination)
        journal.rename(pending)
        try:
            new = pending / "new"
            yield new
            names = {os.path.normcase(name): name for name in remove}
            names.update((os.path.normcase(path.name), path.name) for path in new.iterdir())
            plan = {name: os.path.lexists(destination / name) for name in sorted(names.values())}
            draft = Path(tmp) / "entries.json"
            draft.write_text(json.dumps(plan), encoding="utf-8")
            draft.rename(pending / "entries.json")
            for name, existed in plan.items():
                target = destination / name
                if existed:
                    target.rename(pending / "old" / name)
                fresh = new / name
                if os.path.lexists(fresh):
                    fresh.rename(target)
            pending.rename(journal)
        except BaseException:
            _restore(destination)
            raise


def _lock(path):
    # Both readers of read-only inputs and publishers can acquire the same host-local lock.
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return FileLock(Path(gettempdir()) / f"coco-subset-{key}.lock")


@contextmanager
def build_subset_at(destination):
    """Publish a built subset with image and label files in both splits."""
    destination = Path(destination).resolve()
    with _lock(destination):
        _restore(destination)
        with _publish_to(destination, remove={"data.yaml"}) as new:
            yield new
            _check_layout(new)
            for name in SPLIT_DIRS:
                if not any(path.is_file() and path.stat().st_size > 0
                           for path in (new / name).rglob("*")):
                    raise ValueError(f"Dataset split {name} contains no samples")


def _copied_entries(destination):
    manifest = destination / _COPY_ENTRIES
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    if not isinstance(entries, list) or any(not _is_top_level_name(name) for name in entries):
        raise ValueError(f"Invalid dataset copy entries at {manifest}")
    return set(entries)


def _stage_copy(source, destination):
    logger.info("Hashing source dataset: %s", source)
    ignore_caches = shutil.ignore_patterns("*.cache")
    source_entries = {path.name for path in source.iterdir()}
    source_entries -= ignore_caches(source, source_entries)
    names = source_entries | {"data.yaml"}
    expected = _manifest(source, names)
    copied_entries = _copied_entries(destination)
    source_keys = {os.path.normcase(name) for name in source_entries}
    removed = {name for name in copied_entries if os.path.normcase(name) not in source_keys}

    reuse = all((destination / name).is_dir() for name in SPLIT_DIRS)
    if reuse:
        logger.info("Checking existing dataset copy: %s", destination)
        reuse = (all((destination / name).exists() for name in source_entries)
                 and _manifest(destination, names) == expected)
    if reuse:
        logger.info("Reusing verified dataset copy: %s", destination)
        if copied_entries == source_entries:
            return
    else:
        logger.info("Copying %d dataset files to %s", len(expected), destination)
        removed.add("data.yaml")

    with _publish_to(destination, remove=removed) as new:
        if not reuse:
            shutil.copytree(source, new, dirs_exist_ok=True, ignore=ignore_caches)
            # Kaggle inputs may carry read-only directory modes.
            for directory, _, _ in os.walk(new):
                path = Path(directory)
                path.chmod(path.stat().st_mode | stat.S_IRWXU)
            logger.info("Verifying the dataset copy for %s", destination)
            new_entries = {path.name for path in new.iterdir()}
            if new_entries != source_entries or _manifest(new, names) != expected:
                raise OSError(f"Copied subset differs from the source at {source}")
        (new / _COPY_ENTRIES).write_text(json.dumps(sorted(source_entries)), encoding="utf-8")
    logger.info("Dataset copy ready: %s", destination)


@contextmanager
def training_subset(source, destination, yaml_path=None):
    """Keep the selected working copy and its descriptor stable for the duration of a run."""
    logger.info("Preparing training dataset from %s", source)
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source in destination.parents or destination in source.parents:
        raise ValueError("Dataset source and destination must be separate directories")
    outputs = {destination}
    if yaml_path is not None:
        outputs.add(Path(yaml_path).resolve())
    with ExitStack() as training, ExitStack() as reading:
        for path in sorted({source} | outputs):
            locks = training if path in outputs else reading
            lock = _lock(path)
            try:
                locks.enter_context(lock.acquire(timeout=0))
            except Timeout:
                logger.info("Waiting for dataset lock: %s", path)
                locks.enter_context(lock)
        _restore(source)
        if source == destination:
            _check_layout(source)
            logger.info("Using dataset in place: %s", source)
        else:
            _restore(destination)
            _stage_copy(source, destination)
        reading.close()
        yield destination


def stage_subset(source, destination):
    """Prepare a verified writable copy for callers that only need to stage data."""
    with training_subset(source, destination):
        pass


def write_training_yaml(root, yaml_path):
    names = ["person", "bicycle", "car", "bus", "truck", "motorcycle",
             "dog", "cat", "chair", "bottle", "backpack", "traffic light"]
    config = {"path": str(Path(root).resolve()), "train": "images/train", "val": "images/val",
              "names": dict(enumerate(names))}
    target = Path(yaml_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        fresh = Path(tmp) / "data.yaml"
        with fresh.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        fresh.replace(target)
