"""Detection trainer shared by the baseline and staged recipes."""

import os
import sys
from pathlib import Path
from tempfile import mkdtemp

from ultralytics.cfg import get_save_dir
from ultralytics.data.augment import CopyPaste
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import parse_device

if __package__:
    from .bbox_copy_paste import BBoxCopyPaste
else:
    from bbox_copy_paste import BBoxCopyPaste


class CopyPasteDetectionTrainer(DetectionTrainer):
    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume or "LOCAL_RANK" in os.environ:
            return

        self.args.device = parse_device(self.args.device)
        if "," in self.args.device:
            # The DDP launcher clears the save directory when starting a fresh run.
            run = get_save_dir(self.args)
            run.parent.mkdir(parents=True, exist_ok=True)
            self.args.save_dir = mkdtemp(prefix=f"{run.name}-", dir=run.parent)

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train" and self.args.copy_paste:
            # The main, MixUp and CutMix pipelines share this spatial transform.
            spatial = dataset.transforms.transforms[0].transforms
            for index, transform in enumerate(spatial):
                if isinstance(transform, CopyPaste):
                    spatial[index] = BBoxCopyPaste(transform)
                    break
            else:
                raise RuntimeError("Ultralytics CopyPaste transform was not found")
        return dataset

    def train(self):
        if not self.ddp:
            return super().train()

        # Ultralytics imports the trainer class in its generated DDP script.
        module_name = type(self).__module__
        module_file = Path(sys.modules[module_name].__file__).resolve()
        import_root = module_file.parents[module_name.count(".")]
        trainer_dir = Path(__file__).resolve().parent
        original = os.environ.get("PYTHONPATH")
        paths = (str(import_root), str(trainer_dir), original)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        try:
            return super().train()
        finally:
            if original is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = original
