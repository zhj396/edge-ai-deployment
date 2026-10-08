import os
import random
import stat
import time
from pathlib import Path

import numpy as np
import torch
import logging
import yaml


def setup_logging(log_dir="logs"):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/train.log", encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


def set_seed(seed=42):
    """Seed the RNGs and configure cuDNN for CUDA training.

    On CUDA, enable cuDNN benchmarking and set its deterministic flag to False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device():
    """All GPUs when available (DDP across every card), else CPU.

    Used as the fallback when config.yaml leaves ``train.device`` unset
    (None / "" / []); any other value in the config — including int 0 —
    takes precedence over this.
    """
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return ",".join(str(i) for i in range(count))
    return "cpu"


def safe_run(fn, name="operation", retries=3, on_retry=None):
    """Run ``fn`` with exponential-backoff retries.

    When another attempt is available, call the optional ``on_retry`` with the
    1-based number of the failed attempt. ``checkpoint_retry_runner`` uses this
    callback to track when to resume from a saved checkpoint.
    """
    for i in range(retries):
        try:
            return fn()
        except Exception as e:
            # exc_info=True writes the failing attempt's full traceback into
            # train.log, keeping the intermediate failures diagnosable.
            logger.error(f"[{name}] attempt {i + 1}/{retries} failed: {e}",
                         exc_info=True)
            if i == retries - 1:
                raise
            if on_retry is not None:
                on_retry(i + 1)
            time.sleep(2 ** i)


class RetryCheckpoint:
    """Track the last.pt chosen by the trainer before it starts writing."""

    def __init__(self, path=None):
        self.path = None
        self.original = None
        if path is not None:
            self.watch(path)

    def watch(self, path):
        path = Path(path)
        if self.path != path:
            self.path = path
            self.original = self._signature()

    def _signature(self):
        if self.path is None:
            return None
        try:
            entry = self.path.stat()
        except FileNotFoundError:
            return None
        if stat.S_ISREG(entry.st_mode) and entry.st_size:
            return entry.st_mtime_ns, entry.st_size, entry.st_ino
        return None

    def updated(self):
        current = self._signature()
        return current is not None and current != self.original


def checkpoint_retry_runner(run_fn, checkpoint, name="operation"):
    """Build the ``(run, on_retry)`` pair that makes ``safe_run`` retries resume.

    Accepts a fixed path or a RetryCheckpoint bound when the trainer selects
    its run directory. A retry requests resume when the corresponding file
    is nonempty and its signature has changed since ``watch()`` recorded the
    baseline (at trainer creation).
    """
    if not isinstance(checkpoint, RetryCheckpoint):
        checkpoint = RetryCheckpoint(checkpoint)
    failed = False

    def run():
        resume = failed and checkpoint.updated()
        if failed and not resume:
            logger.warning(f"[{name}] retry: starting a fresh attempt")
        return run_fn(resume)

    def on_retry(attempt):
        nonlocal failed
        failed = True
        logger.info(f"[{name}] attempt {attempt} failed. Checking {checkpoint.path} on retry")

    return run, on_retry


def log_environment():
    """Log runtime versions and warn when the installed ultralytics version
    differs from the ``ultralytics==X`` pin in train/requirements.txt.
    """
    import ultralytics  # heavy dep — function-level import keeps module light

    logger.info(f"Runtime: ultralytics={ultralytics.__version__} "
                f"torch={torch.__version__} numpy={np.__version__} "
                f"cuda_available={torch.cuda.is_available()}")
    req = Path(__file__).resolve().parent.parent / "requirements.txt"
    pinned = None
    try:
        for line in req.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line.startswith("ultralytics=="):
                pinned = line.split("==", 1)[1].strip()
                break
    except OSError:
        return
    if pinned and ultralytics.__version__ != pinned:
        logger.warning(f"ultralytics {ultralytics.__version__} != pinned {pinned} "
                       f"({req}) — provision with `pip install -r {req}`; "
                       f"results from a drifted environment are not reproducible")


def override_config(cfg, args):
    """Override config.yaml values from command-line arguments.

    Three forms, in rising precedence:

    - Named flags (``--box``, ``--cls``, …): applied to ALL three stages.
    - Dotted ``opts`` (``stages.B.cls=1.5``): set any nested cfg key — use
      ``stages.<X>.<key>`` to scope a single stage.
    - A bare ``key=value`` opt with no dot (e.g. ``box=1.5``) writes a
      TOP-LEVEL cfg key. trainer.py reads the per-stage params from
      ``cfg["stages"][stage]``, so a bare key does NOT reach them — use the
      flag form or the ``stages.<X>.<key>`` form instead.
    """
    if args.lr0 is not None:
        cfg["optimizer"]["lr0"] = args.lr0
    if args.batch is not None:
        cfg["train"]["batch"] = args.batch
    if args.imgsz is not None:
        cfg["model"]["imgsz"] = args.imgsz
    if args.patience is not None:
        cfg["train"]["patience"] = args.patience
    if args.seed is not None:
        cfg["seed"] = args.seed

    # Per-stage epochs
    if args.epochsA is not None:
        cfg["train"]["epochs"]["A"] = args.epochsA
    if args.epochsB is not None:
        cfg["train"]["epochs"]["B"] = args.epochsB
    if args.epochsC is not None:
        cfg["train"]["epochs"]["C"] = args.epochsC

    # Direct overrides of the key stage parameters — each is applied to ALL
    # three stages (scope a single stage via the dotted ``stages.<X>.<key>``
    # form instead). The dotted ``opts`` block below is applied afterwards
    # and outranks these flags.
    if args.box is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["box"] = args.box
    if args.cls is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["cls"] = args.cls
    if args.dfl is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["dfl"] = args.dfl
    if args.mosaic is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["mosaic"] = args.mosaic
    if args.copy_paste is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["copy_paste"] = args.copy_paste
    if args.mixup is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["mixup"] = args.mixup
    if args.degrees is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["degrees"] = args.degrees
    if args.scale is not None:
        for s in ["A", "B", "C"]:
            cfg["stages"][s]["scale"] = args.scale

    # Dotted key=value overrides (most flexible form)
    if args.opts:
        for opt in args.opts:
            if '=' in opt:
                key, value = opt.split('=', 1)
                try:
                    # Coerce to bool/int/float/list when possible.
                    value = yaml.safe_load(value)
                except Exception:
                    pass
                # Set the (possibly nested) value in cfg
                keys = key.split('.')
                d = cfg
                for k in keys[:-1]:
                    d = d.setdefault(k, {})
                d[keys[-1]] = value
                logger.info(f"CLI override: {key} = {value}")
            else:
                # Non key=value arguments cannot be applied as config
                # overrides; log a warning and skip them.
                logger.warning(f"Ignoring argument without '=': {opt!r} "
                               f"(dotted overrides use key=value; "
                               f"flags must precede the first dotted override)")

    return cfg
