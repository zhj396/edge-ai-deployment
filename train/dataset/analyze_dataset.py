"""Instance-distribution analysis for the COCO 12-class subset.

Reads the YOLO label files produced by build_coco_subset.py, reports per-class
instance counts, imbalance ratio, long-tail head/tail split, train-vs-val KL
divergence, and writes distribution plots + results.json to data/analysis_results/.
Its output is the diagnostic that motivated the staged long-tail training
schedule (docs/TRAINING.md §3).
"""

import json
import sys
import argparse
from contextlib import redirect_stdout
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple


def load_class_names(dataset_root: Path, fallback: List[str]) -> List[str]:
    """Class names from the subset's ``data.yaml``.

    Supports both list-style and ``{id: name}``-mapping ``names`` fields. Falls
    back to the hardcoded 12-class list when the yaml is absent or unreadable.
    """
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.exists():
        return fallback
    try:
        with open(yaml_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        names = cfg.get("names")
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        if isinstance(names, list) and names:
            print(f"[INFO] class names loaded from {yaml_path}")
            return [str(n) for n in names]
        print(f"[WARNING] no usable 'names' in {yaml_path} — using fallback list")
    except Exception as e:
        print(f"[WARNING] failed to read {yaml_path}: {e} — using fallback list")
    return fallback


def _validate_geometry(fields):
    if len(fields) != 4 and (len(fields) < 6 or len(fields) % 2):
        raise ValueError("expected four box coordinates or at least three polygon coordinate pairs")
    coordinates = [float(field) for field in fields]
    if not all(0 <= coordinate <= 1 for coordinate in coordinates):
        raise ValueError("coordinates must be finite and normalized to [0, 1]")

    if len(coordinates) == 4:
        cx, cy, width, height = coordinates
        if width <= 0 or height <= 0:
            raise ValueError("box width and height must be positive")
        # Allow roundoff when converting a normalized box to its corners.
        if width / 2 > min(cx, 1 - cx) + 1e-12 or height / 2 > min(cy, 1 - cy) + 1e-12:
            raise ValueError("box extends beyond the image bounds")
        return

    vertices = np.asarray(coordinates).reshape(-1, 2)
    x, y = (vertices - vertices[0]).T
    twice_area = np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])
    if abs(twice_area) <= 1e-12 * np.ptp(x) * np.ptp(y):
        raise ValueError("polygon must enclose a positive area")


def count_instances(label_dir: Path, num_classes: int) -> Counter:
    counts = Counter()
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing label directory: {label_dir}")

    for txt_file in label_dir.glob("*.txt"):
        with txt_file.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                fields = line.split()
                if not fields:
                    continue
                try:
                    cls = int(fields[0])
                    if not 0 <= cls < num_classes:
                        raise ValueError(f"class ID {cls} is outside 0..{num_classes - 1}")
                    _validate_geometry(fields[1:])
                except ValueError as error:
                    raise ValueError(f"{txt_file}:{number}: {error}") from error
                counts[cls] += 1
    if not counts:
        raise ValueError(f"No labeled instances in {label_dir}")
    return counts


def compute_stats(counts: Counter, num_classes: int) -> Tuple[Dict[int, Dict], int]:
    total = sum(counts.values())
    stats = {}

    for i in range(num_classes):
        count = counts.get(i, 0)
        pct = (count / total * 100) if total > 0 else 0
        stats[i] = {
            "count": count,
            "percentage": pct
        }

    return stats, total


def print_stats(title: str, stats: Dict, class_names: List[str], total: int):
    print(f"\n=== {title} (total instances: {total}) ===")
    print(f"{'ID':>3} {'Class':<15} {'Count':>10} {'Percent':>10}")
    print("-" * 45)

    for i, name in enumerate(class_names):
        count = stats[i]["count"]
        pct = stats[i]["percentage"]
        print(f"{i:>3} {name:<15} {count:>10} {pct:>9.2f}%")

    print("-" * 45)


def compute_imbalance(counts: dict) -> float:
    values = [v for v in counts.values() if v > 0]
    if not values:
        return 0
    return max(values) / min(values)


def compute_long_tail(counts: dict):
    sorted_counts = sorted(counts.values(), reverse=True)
    n = len(sorted_counts)

    head = sorted_counts[: max(1, int(0.2 * n))]
    tail = sorted_counts[int(0.5 * n):]

    return {
        "head_sum": sum(head),
        "tail_sum": sum(tail),
        "head_ratio": sum(head) / sum(sorted_counts) if sorted_counts else 0,
        "tail_ratio": sum(tail) / sum(sorted_counts) if sorted_counts else 0,
    }


def compute_kl_divergence(p_counts: dict, q_counts: dict, num_classes: int):
    p = np.array([p_counts.get(i, 0) for i in range(num_classes)], dtype=float)
    q = np.array([q_counts.get(i, 0) for i in range(num_classes)], dtype=float)

    p = p / (p.sum() + 1e-9)
    q = q / (q.sum() + 1e-9)

    kl = np.sum(p * np.log((p + 1e-9) / (q + 1e-9)))
    return float(kl)


# Class-distribution bar chart
def plot_distribution(stats, class_names, title, save_path=None):
    counts = [stats[i]["count"] for i in range(len(class_names))]

    plt.figure()
    plt.bar(range(len(class_names)), counts)
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


# Train vs Val
def plot_train_val_compare(train_stats, val_stats, class_names, save_path=None):
    x = np.arange(len(class_names))
    train_counts = [train_stats[i]["count"] for i in range(len(class_names))]
    val_counts = [val_stats[i]["count"] for i in range(len(class_names))]

    width = 0.35

    plt.figure()
    plt.bar(x - width / 2, train_counts, width, label="train")
    plt.bar(x + width / 2, val_counts, width, label="val")

    plt.xticks(x, class_names, rotation=45)
    plt.legend()
    plt.title("Train vs Val Distribution")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


# Long-tail curve
def plot_long_tail(counts, title, save_path=None):
    sorted_counts = sorted(counts.values(), reverse=True)

    plt.figure()
    plt.plot(sorted_counts)
    plt.title(title)
    plt.xlabel("Class Rank")
    plt.ylabel("Instance Count")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


# Fallback class names, used when <dataset_root>/data.yaml is absent or
# unreadable.
FALLBACK_CLASS_NAMES = ["person", "bicycle", "car", "bus", "truck", "motorcycle",
                        "dog", "cat", "chair", "bottle", "backpack", "traffic light"]


class _Tee:
    """Duplicate stdout writes into the text report file.

    Every print from the analysis (per-class tables, diagnostics, long-tail
    dicts) is captured verbatim into the text report next to the plots and
    results.json.
    """

    def __init__(self, console, report):
        self.console = console
        self.report = report

    def write(self, s):
        self.console.write(s)
        self.report.write(s)

    def flush(self):
        self.console.flush()
        self.report.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Instance-distribution analysis for the COCO subset"
    )

    parser.add_argument("--root", type=str, default="data/coco_subset_12cls", help="Dataset root")

    args = parser.parse_args()
    dataset_root = Path(args.root)
    class_names = load_class_names(dataset_root, FALLBACK_CLASS_NAMES)
    try:
        train_counts = count_instances(dataset_root / "labels/train", len(class_names))
        val_counts = count_instances(dataset_root / "labels/val", len(class_names))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    ana_results = Path("data/analysis_results")
    ana_results.mkdir(parents=True, exist_ok=True)
    with (ana_results / "report.txt").open("w", encoding="utf-8") as report:
        with redirect_stdout(_Tee(sys.stdout, report)):
            write_analysis(train_counts, val_counts, class_names, ana_results)


def write_analysis(train_counts, val_counts, class_names, ana_results):
    num_classes = len(class_names)
    train_stats, train_total = compute_stats(train_counts, num_classes)
    val_stats, val_total = compute_stats(val_counts, num_classes)

    print_stats("Train set", train_stats, class_names, train_total)
    print_stats("Val set", val_stats, class_names, val_total)

    # ===== Diagnostics =====
    train_imbalance = compute_imbalance(train_counts)
    val_imbalance = compute_imbalance(val_counts)

    train_long_tail = compute_long_tail(train_counts)
    val_long_tail = compute_long_tail(val_counts)

    kl_div = compute_kl_divergence(train_counts, val_counts, num_classes)

    print("\n=== Diagnostics ===")
    print(f"Train imbalance ratio (max/min): {train_imbalance:.2f}")
    print(f"Val imbalance ratio (max/min):   {val_imbalance:.2f}")
    print(f"KL divergence (train || val):    {kl_div:.4f}")

    print("\n[Train long tail]")
    print(train_long_tail)

    print("\n[Val long tail]")
    print(val_long_tail)

    plot_distribution(
        train_stats, class_names, "Train Distribution", ana_results / "train_dist.png"
    )
    plot_distribution(val_stats, class_names, "Val Distribution", ana_results / "val_dist.png")
    plot_train_val_compare(train_stats, val_stats, class_names, ana_results / "compare.png")
    plot_long_tail(train_counts, "Train Long Tail", ana_results / "train_long_tail.png")

    # JSON output
    output = {
        "train": train_stats,
        "val": val_stats
    }
    with open(ana_results / "results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[INFO] JSON written: {ana_results / 'results.json'}")


if __name__ == "__main__":
    main()
