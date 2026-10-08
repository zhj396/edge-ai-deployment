"""Training-dependency checks. Run with pytest tests/staged_training_integration.py."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


@pytest.mark.parametrize(
    "loss_reads_weights", [True, False], ids=["weighted-loss", "incompatible-loss"]
)
def test_generated_ddp_worker_applies_weights_to_detection_loss(
    tmp_path, monkeypatch, loss_reads_weights
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")

    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import dist
    from train.train_staged.trainer import WeightedDetectionTrainer

    parent = True

    def setup(trainer, cfg, overrides, _callbacks=None):
        trainer.args = get_cfg(cfg, overrides)
        trainer.data = {"nc": 2, "names": {0: "a", 1: "b"}}
        trainer.ddp = parent
        trainer.hub_session = None
        trainer.device = torch.device("cpu")

    def setup_train(trainer):
        model = DetectionModel("yolov8n.yaml", nc=2, verbose=False)
        trainer.model = model
        # Model initialization still runs when the framework skips set_class_weights().
        trainer.set_model_attributes()
        if not loss_reads_weights:
            model.criterion = model.init_criterion()
            model.criterion.class_weights = None
        trainer.model = torch.nn.DataParallel(model)

    def check_loss(trainer):
        trainer._setup_train()
        assert trainer.model.module.criterion.class_weights.flatten().tolist() == [0.5, 1.5]

    monkeypatch.setattr(DetectionTrainer, "__init__", setup)
    monkeypatch.setattr(DetectionTrainer, "_setup_train", setup_train)
    monkeypatch.setattr(DetectionTrainer, "train", check_loss)
    monkeypatch.setattr(dist, "USER_CONFIG_DIR", tmp_path)
    monkeypatch.setenv("PYTHONPATH", "")
    trainer = WeightedDetectionTrainer(overrides={"model": "yolov8n.yaml"},
                                       class_weights=[0.5, 1.5])
    worker = dist.generate_ddp_file(trainer)
    parent = False
    if loss_reads_weights:
        runpy.run_path(worker, run_name="__main__")
    else:
        with pytest.raises(RuntimeError, match="configured stage class weights"):
            runpy.run_path(worker, run_name="__main__")


@pytest.mark.parametrize("save_best", [True, False], ids=["best", "last-only"])
def test_stage_retries_the_checkpoint_named_by_its_trainer(tmp_path, monkeypatch, save_best):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("PYTHONPATH", "")
    from ultralytics.utils import dist
    from train.run_storage import TrainingRuns, reserve_training_run
    from train.train_staged import trainer as staged
    from train.train_staged.utils import RetryCheckpoint, checkpoint_retry_runner

    config_file = Path(staged.__file__).with_name("config.yaml")
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    cfg["project"] = str(tmp_path / "runs")
    named_run = Path(cfg["project"]) / f"{cfg['experiment']}_B"
    named_run.mkdir(parents=True)
    last = named_run.with_name(f"{named_run.name}-2") / "weights" / "last.pt"
    models = []

    def setup(trainer, overrides, **kwargs):
        trainer.ddp = True
        trainer.args = SimpleNamespace(model=str(last), save_dir=overrides["save_dir"])
        trainer.hub_session = None
        trainer.last = Path(overrides["save_dir"]) / "weights" / "last.pt"
        trainer.last.parent.mkdir(parents=True, exist_ok=True)
        trainer.best = trainer.last.with_name("best.pt")

    class Model:
        def __init__(self, path):
            models.append(path)
            self.ckpt = {"epoch": 4, "optimizer": {}, "train_args": {
                "epochs": cfg["train"]["epochs"]["B"], "optimizer": cfg["optimizer"]["name"],
            }}

        def train(self, trainer, **overrides):
            self.trainer = trainer(overrides=overrides)
            assert isinstance(self.trainer, staged.WeightedDetectionTrainer)
            assert self.trainer.stage_weights == [0.5, 1.5]
            worker = Path(dist.generate_ddp_file(self.trainer))
            compile(worker.read_text(encoding="utf-8"), str(worker), "exec")
            assert Path(runpy.run_path(worker)["overrides"]["save_dir"]) == last.parent.parent
            assert self.trainer.args.model == last.as_posix()
            if overrides.get("resume"):
                assert Path(overrides["resume"]) == last
                assert Path(overrides["save_dir"]) == last.parent.parent
                if save_best:
                    self.trainer.best.write_bytes(b"best checkpoint")
                return
            self.trainer.last.write_bytes(b"checkpoint")
            raise RuntimeError("interrupted")

    monkeypatch.setattr(staged.DetectionTrainer, "__init__", setup)
    monkeypatch.setattr(staged, "YOLO", Model)
    monkeypatch.setattr(dist, "USER_CONFIG_DIR", tmp_path)
    checkpoint = RetryCheckpoint()

    with TrainingRuns() as runs:
        def attempt(resume):
            return staged.train_stage(
                cfg, "B", "base.pt", [0.5, 1.5], resume, checkpoint, runs=runs,
            )

        run, retry = checkpoint_retry_runner(attempt, checkpoint)
        with pytest.raises(RuntimeError, match="interrupted"):
            run()
        with reserve_training_run(last.parent.parent, exist_ok=True) as other:
            assert other != last.parent.parent
        retry(1)
        completed = Path(run())
        assert completed == (last.with_name("best.pt") if save_best else last)
        assert completed.is_file()
    with reserve_training_run(last.parent.parent, exist_ok=True) as idle:
        assert idle == last.parent.parent
    assert models == ["base.pt", str(last)]


@pytest.mark.parametrize("kind", ["stripped", "finished", "corrupt"])
def test_unusable_checkpoint_retries_with_stage_configuration(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")

    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_save_dir
    from ultralytics.utils import checks
    from train.train_staged import trainer as staged
    from train.train_staged.utils import RetryCheckpoint

    monkeypatch.setattr(checks, "check_pip_update_available", lambda: None)
    cfg = yaml.safe_load(Path(staged.__file__).with_name("config.yaml").read_text(encoding="utf-8"))
    cfg["project"] = str(tmp_path / "project")
    cfg["train"]["epochs"]["B"] = 7
    old_run = Path(cfg["project"]) / f"{cfg['experiment']}_B"
    last = old_run / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    best = last.with_name("best.pt")
    best.write_bytes(b"original best weights")
    base = "yolov8n.yaml"
    if kind == "corrupt":
        last.write_bytes(b"truncated checkpoint")
    else:
        model = YOLO(base, verbose=False).model
        state = {
            "model": model,
            "epoch": -1 if kind == "stripped" else 6,
            "optimizer": (
                None if kind == "stripped" else torch.optim.AdamW(model.parameters()).state_dict()
            ),
            "train_args": {"epochs": 7, "optimizer": "AdamW"},
        }
        torch.save(state, last)
    original = last.read_bytes()

    class TrainerStarted(Exception):
        pass

    captured = {}

    def capture(trainer, cfg, overrides, _callbacks=None):
        assert trainer.stage_weights == [0.5, 1.5]
        captured.update(overrides)
        raise TrainerStarted

    monkeypatch.setattr(staged.DetectionTrainer, "__init__", capture)
    with pytest.raises(TrainerStarted):
        staged.train_stage(cfg, "B", base, [0.5, 1.5], resume=True,
                           checkpoint=RetryCheckpoint(last))

    assert captured["resume"] is False
    assert captured["model"] == base
    assert captured["optimizer"] == "AdamW"
    assert captured["epochs"] == 7
    assert captured["cls"] == cfg["stages"]["B"]["cls"]
    assert captured["data"] == cfg["data"]["yaml"]
    assert get_save_dir(SimpleNamespace(**captured)) != old_run
    assert last.read_bytes() == original
    assert best.read_bytes() == b"original best weights"
