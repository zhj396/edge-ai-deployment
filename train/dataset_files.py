"""Stage complete dataset directories before publishing them."""

import json
import shutil
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock


_SOURCE_MARKER = ".dataset-source.json"
BUILD_MARKER = ".dataset-build.json"
_LABEL_CACHES = {"labels/train.cache", "labels/val.cache"}
_STAGING_METADATA = _LABEL_CACHES | {_SOURCE_MARKER, BUILD_MARKER}
_BUILD_METADATA = _LABEL_CACHES | {BUILD_MARKER}


@contextmanager
def dataset_workspace(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f".{destination.name}.lock")
    with FileLock(str(lock)):
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
            yield Path(tmp) / "dataset"


def publish_dataset(staged, destination):
    """Replace a dataset directory, restoring the previous version on failure."""
    previous = None
    try:
        if destination.exists():
            if not destination.is_dir():
                raise NotADirectoryError(destination)
            previous = destination.with_name(f".{destination.name}.previous-{uuid4().hex}")
            destination.rename(previous)
        staged.rename(destination)
    except BaseException:
        if previous is not None and previous.exists() and not destination.exists():
            previous.rename(destination)
        raise
    if previous is not None:
        shutil.rmtree(previous)


def _inventory(root, *, require_splits=True, follow_file_links=False, hash_files=True,
               ignored_files=_STAGING_METADATA):
    if require_splits:
        for folder in ("images", "labels"):
            for split in ("train", "val"):
                split_dir = root / folder / split
                if not split_dir.is_dir():
                    raise FileNotFoundError(f"Missing dataset directory: {split_dir}")
    entries = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() and not (follow_file_links and path.is_file()):
            raise ValueError(f"Unexpected symbolic link in dataset: {path}")
        if path.is_dir():
            entries[name] = None
        elif path.is_file():
            if name not in ignored_files:
                stat = path.stat()
                digest = None
                if hash_files:
                    checksum = sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            checksum.update(chunk)
                    digest = checksum.digest()
                entries[name] = (stat.st_size, stat.st_mtime_ns, digest)
        else:
            raise ValueError(f"Unexpected dataset entry: {path}")
    return entries


def _entry_types(inventory):
    return {name: "directory" if info is None else "file" for name, info in inventory.items()}


def _check_owned_entries(destination, owned, *, ignored_files):
    current = _inventory(destination, require_splits=False, hash_files=False,
                         ignored_files=ignored_files)
    unexpected = [
        name for name, kind in _entry_types(current).items()
        if owned.get(name) != kind
    ]
    if unexpected:
        raise ValueError(f"Destination contains unmanaged dataset entries: {sorted(unexpected)}")


def check_built_dataset(destination):
    """Require a build inventory before replacing a populated output directory."""
    if not destination.exists():
        return
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    if not any(destination.iterdir()):
        return

    try:
        owned = json.loads((destination / BUILD_MARKER).read_text(encoding="utf-8"))
        if not isinstance(owned, dict) or not owned:
            raise ValueError("Invalid build inventory")
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot verify ownership of dataset output: {destination}. "
                         "Choose a new or empty output directory.") from error

    _check_owned_entries(destination, owned, ignored_files=_BUILD_METADATA)


def publish_built_dataset(staged, destination):
    """Record the completed build inventory and replace the verified output."""
    entries = _inventory(staged, hash_files=False, ignored_files=_BUILD_METADATA)
    (staged / BUILD_MARKER).write_text(json.dumps(_entry_types(entries)), encoding="utf-8")
    check_built_dataset(destination)
    publish_dataset(staged, destination)


def _check_managed_destination(destination, source, source_files):
    if not destination.exists():
        return None
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    if not any(destination.iterdir()):
        return None

    try:
        marker = json.loads((destination / _SOURCE_MARKER).read_text(encoding="utf-8"))
        if isinstance(marker, str):
            # Older copies recorded only the source. Derive their inventory from that source.
            recorded_source = marker
            original = source_files
            if marker != str(source):
                original = _inventory(Path(marker), follow_file_links=True, hash_files=False)
            owned = _entry_types(original)
        else:
            recorded_source, owned = marker["source"], marker["entries"]
            if not isinstance(recorded_source, str) or not isinstance(owned, dict):
                raise ValueError("Invalid dataset ownership record")
    except (OSError, ValueError, TypeError, KeyError) as error:
        message = f"Cannot verify ownership of dataset destination: {destination}"
        raise ValueError(message) from error

    _check_owned_entries(destination, owned, ignored_files=_STAGING_METADATA)
    return recorded_source


def stage_dataset(source, destination):
    """Reuse a complete copy of the same source, or publish a fresh one."""
    source = Path(source).resolve(strict=True)
    target = Path(destination)
    destination = target.resolve()
    if source == destination:
        _inventory(source, follow_file_links=True, hash_files=False)
        return
    if target.is_symlink():
        raise ValueError(f"Dataset destination is a symbolic link: {target}")
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Dataset source and destination must be separate directories")

    with dataset_workspace(destination) as staged:
        source_files = _inventory(source, follow_file_links=True)
        recorded_source = _check_managed_destination(destination, source, source_files)
        if recorded_source == str(source) and _inventory(
            destination, require_splits=False
        ) == source_files:
            return

        def ignore_generated(directory, names):
            directory = Path(directory)
            prefix = directory.relative_to(source)
            return [
                name for name in names
                if (prefix / name).as_posix() in _STAGING_METADATA and (directory / name).is_file()
            ]

        shutil.copytree(source, staged, ignore=ignore_generated)
        copied_files = _inventory(staged)
        current_source = _inventory(source, follow_file_links=True)
        if copied_files != source_files or current_source != source_files:
            raise RuntimeError(f"Dataset changed while copying: {source}")
        marker = {"source": str(source), "entries": _entry_types(source_files)}
        (staged / _SOURCE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
        _check_managed_destination(destination, source, source_files)
        publish_dataset(staged, destination)
