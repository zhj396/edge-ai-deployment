"""Training entry-point checks. Run with pytest tests/training_cli_integration.py."""

import os
import runpy
import sys
import tarfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "yolo"))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    for split in ("train", "val"):
        images = tmp_path / "input subset" / "images" / split
        labels = tmp_path / "input subset" / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        (images / "sample.jpg").write_bytes(b"fixture image")
        (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("archive_failure", [False, True], ids=["success", "archive-failure"])
def test_baseline_cli_uses_relative_paths_and_seed(local_run, monkeypatch, archive_failure, capsys):
    from ultralytics.data import utils as data_utils
    from train import train_baseline as baseline

    run_dir = local_run / "outputs" / "trial"
    best = run_dir / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.touch()
    model = Mock(trainer=SimpleNamespace(save_dir=run_dir, best=best))
    final_model = Mock(ckpt={})
    final_model.predict.side_effect = OSError("preview unavailable")
    monkeypatch.setattr(baseline, "YOLO", Mock(side_effect=[model, final_model]))
    monkeypatch.setattr(baseline, "get_device", lambda: "cpu")
    monkeypatch.setattr(data_utils, "check_font", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "train_baseline.py", "--src-data", "input subset", "--dst-data", "working subset",
        "--data-yaml", "config/data.yaml", "--seed", "77", "--copy_paste", "0.5",
        "--pack-name", "outputs/trial/baseline",
        "--project", str(run_dir.parent), "--name", run_dir.name, "--exist_ok",
    ])
    archive_path = run_dir / "baseline.tar.gz"
    archive_path.write_bytes(b"previous archive")
    with monkeypatch.context() as inject:
        if archive_failure:
            def fail_after_start(path, mode):
                Path(path).write_bytes(b"partial archive")
                raise OSError("archive write failed")

            inject.setattr(baseline.tarfile, "open", fail_after_start)

        with pytest.warns(UserWarning, match="CopyPaste requires polygon labels"):
            if archive_failure:
                with pytest.raises(OSError, match="archive write failed"):
                    baseline.main()
            else:
                baseline.main()

    train_args = model.train.call_args.kwargs
    assert train_args["seed"] == 77
    assert train_args["copy_paste"] == 0
    assert Path(train_args["save_dir"]) == run_dir
    data_yaml = local_run / "config" / "data.yaml"
    assert Path(train_args["data"]) == data_yaml
    assert Path(final_model.val.call_args.kwargs["data"]) == data_yaml
    data = data_utils.check_det_dataset(str(data_yaml), autodownload=False)
    for split in ("train", "val"):
        assert Path(data[split]) == local_run / "working subset" / "images" / split
    final_model.predict.assert_called_once()

    output = capsys.readouterr()
    assert "preview unavailable" in output.err
    if archive_failure:
        assert "validation, and packaging complete" not in output.out
        assert archive_path.read_bytes() == b"previous archive"
        assert sorted(path.name for path in run_dir.iterdir()) == ["baseline.tar.gz", "weights"]
    else:
        with tarfile.open(archive_path) as archive:
            members = set(archive.getnames())
        assert {"baseline/data.yaml", "baseline/runs/weights/best.pt"} <= members
        assert "baseline/runs/baseline.tar.gz" not in members
        assert not any(Path(member).name.startswith(".baseline-") for member in members)
        assert "validation, and packaging complete" in output.out


def test_baseline_cli_keeps_each_default_archive(local_run, monkeypatch):
    from train import train_baseline as baseline

    project = local_run / "outputs"
    cli = [
        "train_baseline.py", "--src-data", "input subset", "--dst-data", "working subset",
        "--data-yaml", "config/data.yaml", "--project", str(project), "--name", "trial",
    ]
    monkeypatch.setattr(baseline, "get_device", lambda: "cpu")

    def train(**overrides):
        save_dir = Path(overrides["save_dir"])
        best = save_dir / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(payload)
        model.trainer = SimpleNamespace(save_dir=save_dir, best=best)

    for payload, flags in ((b"first", []), (b"second", []), (b"reused", ["--exist_ok"])):
        model = Mock()
        model.train.side_effect = train
        final_model = Mock(ckpt={})
        final_model.predict.return_value = [SimpleNamespace(save_dir=local_run / "predictions")]
        monkeypatch.setattr(baseline, "YOLO", Mock(side_effect=[model, final_model]))
        monkeypatch.setattr(sys, "argv", [*cli, *flags])
        baseline.main()

    expected = {
        "trial.tar.gz": b"first", "trial-2.tar.gz": b"second", "trial-3.tar.gz": b"reused",
    }
    assert {path.name for path in project.glob("*.tar.gz")} == set(expected)
    for name, payload in expected.items():
        with tarfile.open(project / name) as archive:
            assert "yolov8s_12cls_baseline/data.yaml" in archive.getnames()
            with archive.extractfile("yolov8s_12cls_baseline/runs/weights/best.pt") as checkpoint:
                assert checkpoint.read() == payload


@pytest.mark.parametrize(
    ("requested_batch", "saved_batch", "validation_batch"),
    [
        pytest.param(1, 16, 1, id="explicit"),
        pytest.param(8, 2, 2, id="reduced-during-training"),
        pytest.param(-1, 4, 4, id="autobatch"),
        pytest.param(5, None, 5, id="explicit-missing-metadata"),
        pytest.param(-1, None, 1, id="autobatch-missing-metadata"),
        pytest.param(-1, -1, 1, id="autobatch-unresolved-metadata"),
    ],
)
def test_baseline_cli_resolves_final_validation_batch(
    local_run, monkeypatch, requested_batch, saved_batch, validation_batch,
):
    from train import train_baseline as baseline

    run_dir = local_run / "outputs" / "trial"
    best = run_dir / "weights" / "best.pt"
    training = Mock(trainer=SimpleNamespace(save_dir=run_dir, best=best))
    checkpoint = {"train_args": {"batch": saved_batch}} if saved_batch is not None else {}
    final_model = Mock(ckpt=checkpoint)
    final_model.predict.return_value = [SimpleNamespace(save_dir=local_run / "predictions")]
    load_model = Mock(side_effect=[training, final_model])
    monkeypatch.setattr(baseline, "YOLO", load_model)
    monkeypatch.setattr(baseline, "get_device", lambda: "cpu")
    monkeypatch.setattr(baseline, "package_results", Mock())
    monkeypatch.setattr(sys, "argv", [
        "train_baseline.py", "--src-data", "input subset", "--dst-data", "working subset",
        "--data-yaml", "config/data.yaml", "--batch", str(requested_batch),
        "--project", str(run_dir.parent), "--name", run_dir.name,
    ])

    baseline.main()

    assert training.train.call_args.kwargs["batch"] == requested_batch
    assert load_model.call_args.args == (best,)
    assert final_model.val.call_args.kwargs["batch"] == validation_batch


def test_ddp_launches_use_separate_training_directories(local_run, monkeypatch):
    from ultralytics.cfg import get_save_dir
    from train import train_baseline as baseline
    from train.train_staged import trainer as staged

    cfg = yaml.safe_load(Path(staged.__file__).with_name("config.yaml").read_text(encoding="utf-8"))
    project = local_run / "project"
    cfg.update(project=str(project), experiment="parallel", exist_ok=True)
    cfg["train"]["device"] = [0, 1]
    output_dirs = {}

    class Model:
        def __init__(self, weights):
            self.weights = weights
            self.ckpt = None

        def train(self, **overrides):
            assert overrides["device"] == [0, 1]
            directory = get_save_dir(SimpleNamespace(task="detect", mode="train", **overrides))
            assert directory.parent == project
            directory.mkdir(parents=True, exist_ok=True)
            # The DDP launcher clears its run directory before starting workers.
            directory.rmdir()
            if self.weights == "baseline.pt":
                staged.train_stage(cfg, "A", "staged.pt")
            best = directory / "weights" / "best.pt"
            best.parent.mkdir(parents=True, exist_ok=True)
            best.write_text(self.weights, encoding="utf-8")
            self.trainer = SimpleNamespace(save_dir=directory, best=best)
            output_dirs[self.weights] = directory

        def val(self, **kwargs):
            return {}

    monkeypatch.setattr(baseline, "YOLO", Model)
    monkeypatch.setattr(baseline, "get_device", lambda: [0, 1])
    monkeypatch.setattr(baseline, "package_results", Mock())
    monkeypatch.setattr(staged, "YOLO", Model)
    args = SimpleNamespace(seed=42, pretrained="baseline.pt", data_yaml=local_run / "data.yaml",
                           dst_data=local_run / "unused", pack_name="bundle", exist_ok=True,
                           project=str(project), name="parallel_A")
    baseline.train_baseline(args)

    assert len(set(output_dirs.values())) == 2
    for weights, directory in output_dirs.items():
        assert (directory / "weights" / "best.pt").read_text(encoding="utf-8") == weights


def test_baseline_ddp_launcher_preserves_windows_checkpoint_path(local_run, monkeypatch):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import dist
    from train import ddp, train_baseline as baseline

    pretrained = r"C:\Users\Example User\new\best.pt"
    worker_models = []

    class WorkerStarted(Exception):
        pass

    def setup(trainer, cfg=None, overrides=None, _callbacks=None):
        trainer.args = SimpleNamespace(**overrides)
        trainer.ddp = True
        trainer.hub_session = None

    def capture_worker(trainer):
        worker_models.append(trainer.args.model)

    class Model:
        task = "detect"
        task_map = {"detect": {"trainer": DetectionTrainer}}

        def __init__(self, weights):
            assert weights == pretrained

        def train(self, trainer=DetectionTrainer, **overrides):
            parent = trainer(overrides={**overrides, "model": pretrained})
            worker = dist.generate_ddp_file(parent)
            runpy.run_path(worker, run_name="__main__")
            raise WorkerStarted

    monkeypatch.setattr(DetectionTrainer, "__init__", setup)
    monkeypatch.setattr(DetectionTrainer, "train", capture_worker)
    monkeypatch.setattr(ddp, "os", SimpleNamespace(name="nt", fspath=os.fspath))
    monkeypatch.setattr(dist, "USER_CONFIG_DIR", local_run)
    monkeypatch.setattr(baseline, "YOLO", Model)
    monkeypatch.setattr(baseline, "get_device", lambda: [0, 1])
    monkeypatch.setattr(sys, "argv", [
        "train_baseline.py", "--src-data", "input subset", "--dst-data", "working subset",
        "--data-yaml", "config/data.yaml", "--project", str(local_run / "runs"),
        "--pretrained", pretrained,
    ])

    with pytest.raises(WorkerStarted):
        baseline.main()

    assert worker_models == [PureWindowsPath(pretrained).as_posix()]


def test_staged_cli_propagates_final_validation_failure(local_run, monkeypatch):
    import ultralytics
    from train.train_staged import train as staged

    config_path = Path(staged.__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["data"] = {"src": "input subset", "dst": "working subset", "yaml": "config/data.yaml"}
    config["train"]["device"] = "cpu"
    cfg = local_run / "staged.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg), "--stage", "A"])
    monkeypatch.setattr(staged, "train_stage", Mock(return_value="best.pt"))
    model = Mock()
    model.val.side_effect = RuntimeError("validation failed")
    monkeypatch.setattr(ultralytics, "YOLO", Mock(return_value=model))

    with pytest.raises(RuntimeError, match="validation failed"):
        staged.main()
    model.predict.assert_not_called()


@pytest.mark.parametrize(
    ("batch_options", "training_batch", "saved_batch", "validation_batch"),
    [
        pytest.param(["--batch", "5"], 5, 8, 5, id="explicit"),
        pytest.param(["--batch", "-1"], -1, 8, 8, id="autobatch"),
        pytest.param(["train.batch=0.5"], 0.5, 4, 4, id="memory-fraction"),
        pytest.param(["--batch", "-1"], -1, None, 1, id="missing-metadata"),
        pytest.param(["--batch", "-1"], -1, -1, 1, id="unresolved-metadata"),
    ],
)
def test_staged_cli_resolves_final_validation_batch(
    local_run, monkeypatch, batch_options, training_batch, saved_batch, validation_batch,
):
    import ultralytics
    from train.train_staged import train as staged

    config_path = Path(staged.__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["data"] = {"src": "input subset", "dst": "working subset", "yaml": "config/data.yaml"}
    config["train"]["device"] = "cpu"
    cfg = local_run / "staged.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg), *batch_options])

    train_stage = Mock(side_effect=["a.pt", "b.pt", "c.pt"])
    monkeypatch.setattr(staged, "train_stage", train_stage)
    checkpoint = {"train_args": {"batch": saved_batch}} if saved_batch is not None else {}
    metrics = SimpleNamespace(box=SimpleNamespace(map=0.3, map50=0.5, mp=0.5, mr=0.5))
    model = Mock(ckpt=checkpoint)
    model.val.return_value = metrics
    model.predict.return_value = [SimpleNamespace(save_dir=local_run / "predictions")]
    load_model = Mock(return_value=model)
    monkeypatch.setattr(ultralytics, "YOLO", load_model)

    staged.main()

    configured_batches = [call.args[0]["train"]["batch"] for call in train_stage.call_args_list]
    assert configured_batches == [training_batch] * 3
    load_model.assert_called_once_with("c.pt")
    assert model.val.call_args.kwargs["batch"] == validation_batch


def test_missing_class_keeps_unit_weight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from train.train_staged.dataset import compute_class_weights

    (tmp_path / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n" * 4 + "1 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    frequent, rare, absent = compute_class_weights(tmp_path, num_classes=3)
    assert frequent < 1.0 < rare
    assert (frequent + rare) / 2 == pytest.approx(1.0)
    assert absent == 1.0
