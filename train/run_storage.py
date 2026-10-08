"""Reserve Ultralytics training directories across processes."""

from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

from filelock import FileLock, Timeout


def training_run_dir(project, name, model=None):
    from ultralytics.cfg import get_cfg, get_save_dir

    args = get_cfg(overrides={
        "project": project, "name": name, "model": model,
        "task": "detect", "mode": "train", "exist_ok": True,
    })
    return get_save_dir(args)


def training_run_lock(directory):
    directory = Path(directory).resolve()
    # The DDP launcher removes the run directory before its workers start.
    return FileLock(directory.with_name(f".{directory.name}.run.lock"), timeout=0)


@contextmanager
def reserve_training_run(directory, *, exist_ok=False):
    """Reserve an idle run name until training releases it."""
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    for number in count(1):
        candidate = directory if number == 1 else directory.with_name(f"{directory.name}-{number}")
        lock = training_run_lock(candidate)
        try:
            lock.acquire()
        except Timeout:
            continue
        try:
            try:
                candidate.mkdir(exist_ok=exist_ok and number == 1)
            except FileExistsError:
                continue
            yield candidate
            return
        finally:
            lock.release()


class TrainingRuns:
    """Keep a job's run directories locked across stages and retries."""

    def __init__(self):
        self._locks = ExitStack()
        self._directories = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            return self._locks.__exit__(*exc)
        finally:
            self._directories.clear()

    def reserve(self, directory, *, exist_ok=False):
        directory = self._locks.enter_context(reserve_training_run(directory, exist_ok=exist_ok))
        self._directories.add(directory)
        return directory

    def lock_existing(self, directory):
        directory = Path(directory).resolve()
        if directory not in self._directories:
            self._locks.enter_context(training_run_lock(directory))
            self._directories.add(directory)
        return directory
