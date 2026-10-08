import sys
import yaml
from pathlib import Path
from utils import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_files import stage_dataset  # noqa: E402


def prepare_dataset(src, dst):
    """Stage the source subset in the writable dataset directory."""
    stage_dataset(src, dst)


def create_yaml(dst, yaml_path):
    data_config = {
        'path': str(Path(dst).resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'bus', 4: 'truck',
            5: 'motorcycle', 6: 'dog', 7: 'cat', 8: 'chair',
            9: 'bottle', 10: 'backpack', 11: 'traffic light'
        }
    }
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, sort_keys=False, allow_unicode=True)
    logger.info(f"Dataset config written: {yaml_path}")
