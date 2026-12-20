"""按「GT 变化面积占比」分桶统计检测性能，用于方向 2 的小目标变化分析。

用法：
    python visualization/analyze_small_objects.py                     # 默认对比 v13 与 v17
    python visualization/analyze_small_objects.py --tags improved_v13 improved_v17 baseline_strong
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"

# (桶名, 下界, 上界)；gt_change_ratio 为 GT 变化像素占全图比例
BUCKETS = [
    ("极小 <0.2%", 0.0, 0.002),
    ("小 0.2~1%", 0.002, 0.01),
    ("中 1~5%", 0.01, 0.05),
    ("大 5~15%", 0.05, 0.15),
    ("特大 >15%", 0.15, 1.01),
]


def load(tag):
    path = RESULTS / f"predictions_{tag}.json"
    if not path.exists():
        return None
    return json.load(open(path, encoding="utf-8"))


def bucket_of(ratio):
    for name, lo, hi in BUCKETS:
        if lo <= ratio < hi:
            return name
    return BUCKETS[-1][0]


def summarize(rows):
    """返回 {桶名: 统计}，只统计有变化的样本（GT 变化像素 > 0）。"""
    changed = [r for r in rows if r["gt_change_ratio"] > 0]
    stats = {}
    for name, _, _ in BUCKETS:
        group = [r for r in changed if bucket_of(r["gt_change_ratio"]) == name]
        if not group:
            stats[name] = None
            continue
        tp = sum(r["tp"] for r in group)
        fn = sum(r["fn"] for r in group)
        fp = sum(r["fp"] for r in group)
        stats[name] = {
            "n": len(group),
            "iou": sum(r["iou"] for r in group) / len(group),
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "hit50": sum(1 for r in group if r["iou"] > 0.5) / len(group),
            "hit70": sum(1 for r in group if r["iou"] > 0.7) / len(group),
        }
    return stats, len(changed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", default=["improved_v13", "improved_v17"])
    args = parser.parse_args()

    print(f"分桶口径：GT 变化像素占比（共 {len(BUCKETS)} 桶），仅统计有变化的 test 样本\n")
    all_stats = {}
    for tag in args.tags:
        rows = load(tag)
        if rows is None:
            print(f"[跳过] {tag} 无 predictions 文件")
            continue
        stats, n_changed = summarize(rows)
        all_stats[tag] = stats
        print(f"== {tag}  (有变化样本 {n_changed} / 全部 {len(rows)}) ==")
        print(f"{'桶':<14}{'n':>5}{'IoU':>9}{'Recall':>9}{'Prec':>8}{'IoU>.5':>9}{'IoU>.7':>9}")
        for name, _, _ in BUCKETS:
            s = stats[name]
            if s is None:
                continue
            print(
                f"{name:<14}{s['n']:>5}{s['iou']:>9.4f}{s['recall']:>9.4f}"
                f"{s['precision']:>8.4f}{s['hit50']*100:>8.1f}%{s['hit70']*100:>8.1f}%"
            )
        print()

    # 两模型差值（同桶对比）
    tags = [t for t in args.tags if t in all_stats]
    if len(tags) >= 2:
        a, b = tags[0], tags[1]
        print(f"== 差值 {b} − {a}（负值表示前者 {a} 更好）==")
        print(f"{'桶':<14}{'ΔIoU':>9}{'ΔRecall':>9}")
        for name, _, _ in BUCKETS:
            sa, sb = all_stats[a][name], all_stats[b][name]
            if sa is None or sb is None:
                continue
            print(f"{name:<14}{sb['iou']-sa['iou']:>+9.4f}{sb['recall']-sa['recall']:>+9.4f}")


if __name__ == "__main__":
    main()
