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
    """Seed the Python, NumPy, and PyTorch random number generators.

    With CUDA available, also seed the CUDA devices and set cuDNN's
    deterministic flag to False and benchmark flag to True.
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
    """Run ``fn`` with exponential-backoff retries (Kaggle session flakiness).

    ``on_retry(attempt)`` fires after a failed attempt and before the next one
    (``attempt`` is the 1-based number of the attempt that just failed), so the
    caller can switch to a cheaper recovery strategy — e.g. resume a training
    stage from the crashed attempt's last checkpoint
    (see ``checkpoint_retry_runner``).

    All exception types are retried, including deterministic config errors.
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


def checkpoint_retry_runner(run_fn, name="operation"):
    """Pass a new checkpoint to retries after the trainer reports its actual path."""
    checkpoint = None
    baseline = None
    failed = False

    def signature(path):
        try:
            info = path.stat()
        except OSError:
            return None
        if stat.S_ISREG(info.st_mode):
            return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def track_checkpoint(path):
        nonlocal checkpoint, baseline
        checkpoint = Path(path)
        baseline = signature(checkpoint)

    def run():
        current = signature(checkpoint) if checkpoint is not None else None
        resume = checkpoint if failed and current is not None and current != baseline else None
        return run_fn(resume, track_checkpoint)

    def on_retry(attempt):
        nonlocal failed
        failed = True
        logger.info(f"[{name}] attempt {attempt} failed — checking for a resumable checkpoint")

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

    Stage flags such as ``--box`` and ``--cls`` apply to all three stages.
    The positional overrides run after named flags. A dotted key such as
    ``stages.B.cls=1.5`` updates a nested value. A bare key such as
    ``box=1.5`` updates the top-level config.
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

    # Apply the named stage flags to all three stages.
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

    # Apply positional key=value overrides after named flags.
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
