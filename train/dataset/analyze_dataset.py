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
import yaml
import numpy as np
import matplotlib.pyplot as plt
from contextlib import redirect_stdout
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

if __package__:
    from ..yolo_labels import count_instances
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from yolo_labels import count_instances


def load_class_names(dataset_root: Path, fallback: List[str]) -> List[str]:
    """Read names in numeric class ID order, with a fallback for subsets without YAML."""
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.exists():
        return fallback
    with yaml_path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    names = cfg.get("names") if isinstance(cfg, dict) else None
    if isinstance(names, dict):
        by_id = {}
        for key, name in names.items():
            digits = str(key).strip()
            if not digits.isdecimal():
                raise ValueError(f"{yaml_path}: invalid class ID {key!r}")
            class_id = int(digits)
            if class_id in by_id:
                raise ValueError(f"{yaml_path}: duplicate class ID {class_id}")
            by_id[class_id] = name
        if by_id.keys() != set(range(len(by_id))):
            raise ValueError(f"{yaml_path}: class IDs must be consecutive starting at zero")
        names = [by_id[class_id] for class_id in range(len(by_id))]
    if not isinstance(names, list) or not names:
        raise ValueError(f"{yaml_path}: expected a nonempty 'names' list or mapping")
    if any(name is None or not str(name).strip() for name in names):
        raise ValueError(f"{yaml_path}: every class needs a name")
    return [str(name) for name in names]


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
    """Summarize disjoint head and tail groups from per-class counts."""
    sorted_counts = sorted(counts.values(), reverse=True)
    num_classes = len(sorted_counts)
    head_size = max(1, num_classes // 5)
    tail_start = max(head_size, num_classes // 2)
    head_sum = sum(sorted_counts[:head_size])
    tail_sum = sum(sorted_counts[tail_start:])
    total = sum(sorted_counts)

    return {
        "head_sum": head_sum,
        "tail_sum": tail_sum,
        "head_ratio": head_sum / total if total else 0,
        "tail_ratio": tail_sum / total if total else 0,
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
        plt.close()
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
        plt.close()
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
        plt.close()
    else:
        plt.show()


# Fallback class names for subsets without data.yaml.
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
        return self.report.write(s)

    def flush(self):
        self.console.flush()
        self.report.flush()


def write_report(ana_results, class_names, train_counts, val_counts):
    num_classes = len(class_names)
    train_stats, train_total = compute_stats(train_counts, num_classes)
    val_stats, val_total = compute_stats(val_counts, num_classes)

    print_stats("Train set", train_stats, class_names, train_total)
    print_stats("Val set", val_stats, class_names, val_total)

    # ===== Diagnostics =====
    train_imbalance = compute_imbalance(train_counts)
    val_imbalance = compute_imbalance(val_counts)

    train_all_counts = {class_id: stats["count"] for class_id, stats in train_stats.items()}
    val_all_counts = {class_id: stats["count"] for class_id, stats in val_stats.items()}
    train_long_tail = compute_long_tail(train_all_counts)
    val_long_tail = compute_long_tail(val_all_counts)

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
    plot_long_tail(train_all_counts, "Train Long Tail", ana_results / "train_long_tail.png")

    # JSON output
    output = {
        "train": train_stats,
        "val": val_stats
    }
    with (ana_results / "results.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n[INFO] JSON written: {ana_results / 'results.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="Instance-distribution analysis for the COCO subset"
    )
    parser.add_argument("--root", type=Path, default=Path("data/coco_subset_12cls"),
                        help="Dataset root")
    dataset_root = parser.parse_args().root

    try:
        class_names = load_class_names(dataset_root, FALLBACK_CLASS_NAMES)
        train_counts = count_instances(dataset_root / "labels/train", len(class_names))
        val_counts = count_instances(dataset_root / "labels/val", len(class_names))
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Dataset analysis failed: {error}\n")

    ana_results = Path("data/analysis_results")
    ana_results.mkdir(parents=True, exist_ok=True)
    with (ana_results / "report.txt").open("w", encoding="utf-8") as report:
        with redirect_stdout(_Tee(sys.stdout, report)):
            write_report(ana_results, class_names, train_counts, val_counts)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
