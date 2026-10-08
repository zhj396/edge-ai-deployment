"""Prepare model paths for Ultralytics DDP launchers."""

import os


def normalize_ddp_model_path(trainer):
    """Use forward slashes for Windows paths embedded in the worker script."""
    if trainer.ddp and os.name == "nt":
        trainer.args.model = os.fspath(trainer.args.model).replace("\\", "/")
