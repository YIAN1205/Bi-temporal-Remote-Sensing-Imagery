"""逐样本配对检验：bootstrap 置信区间、胜负计数、变化面积分桶。

把此前只在终端打印的统计量落盘成 results/stats_paired.json，供报告直接引用与复核。
运行：python visualization/paired_stats.py
"""
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
SEED = 42
N_BOOTSTRAP = 5000
BUCKETS = [
    ("极小 <0.2%", 0.0, 0.002),
    ("小 0.2~1%", 0.002, 0.01),
    ("中 1~5%", 0.01, 0.05),
    ("大 5~15%", 0.05, 0.15),
    ("特大 >15%", 0.15, 1.01),
]
COMPARISONS = [
    ("baseline_strong", "B1 公平基线", "v13 − B1"),
    ("improved_v17", "v17（FPN）", "v13 − v17"),
    ("ablation_no_direction_t50", "w/o 方向感知融合", "v13 − w/o 方向"),
    ("ablation_no_attention_t50", "w/o 空间注意力", "v13 − w/o 注意力"),
    ("ablation_no_guidance_film_t50", "w/o FiLM", "v13 − w/o FiLM"),
    ("ablation_no_deepsup_t50", "w/o 深监督", "v13 − w/o 深监督"),
]


def load(tag):
    path = RESULTS / f"predictions_{tag}.json"
    return {row["sample_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def bootstrap(diff, rng, n=N_BOOTSTRAP):
    index = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[index].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]), means


def compare_pair(base, other, rng):
    keys = sorted(set(base) & set(other))
    out = {"samples": len(keys), "metrics": {}}
    for metric in ("iou", "f1", "bleu4", "bleu1"):
        x = np.array([base[k][metric] for k in keys])
        y = np.array([other[k][metric] for k in keys])
        diff = x - y
        (lo, hi), means = bootstrap(diff, rng)
        win = int((diff > 1e-9).sum())
        loss = int((diff < -1e-9).sum())
        out["metrics"][metric] = {
            "mean_base": round(float(x.mean()), 4),
            "mean_other": round(float(y.mean()), 4),
            "delta": round(float(diff.mean()), 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "p_le_zero": round(float((means <= 0).mean()), 4),
            "wins": win,
            "losses": loss,
            "ties": len(keys) - win - loss,
            "win_rate": round(win / max(1, win + loss) * 100, 1),
            "significant": bool(lo > 0 or hi < 0),
        }
    changed = [k for k in keys if base[k]["gt_change_ratio"] > 1e-6]
    x = np.array([base[k]["iou"] for k in changed])
    y = np.array([other[k]["iou"] for k in changed])
    (lo, hi), _ = bootstrap(x - y, rng)
    out["changed_subset"] = {
        "samples": len(changed),
        "iou_base": round(float(x.mean()), 4),
        "iou_other": round(float(y.mean()), 4),
        "delta": round(float((x - y).mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }
    return out


def bucket_table(base, other):
    keys = [k for k in sorted(set(base) & set(other)) if base[k]["gt_change_ratio"] > 1e-6]
    rows = []
    for label, low, high in BUCKETS:
        ids = [k for k in keys if low <= base[k]["gt_change_ratio"] < high]
        if not ids:
            continue
        a = np.array([base[k]["iou"] for k in ids])
        b = np.array([other[k]["iou"] for k in ids])
        rows.append(
            {
                "bucket": label,
                "samples": len(ids),
                "iou_base": round(float(a.mean()), 4),
                "iou_other": round(float(b.mean()), 4),
                "delta_iou": round(float((a - b).mean()), 4),
                "recall_base": round(
                    float(
                        sum(base[k]["tp"] for k in ids)
                        / max(1, sum(base[k]["tp"] + base[k]["fn"] for k in ids))
                    ),
                    4,
                ),
                "recall_other": round(
                    float(
                        sum(other[k]["tp"] for k in ids)
                        / max(1, sum(other[k]["tp"] + other[k]["fn"] for k in ids))
                    ),
                    4,
                ),
            }
        )
    return rows


def main():
    rng = np.random.default_rng(SEED)
    base = load("improved_v13")
    result = {
        "baseline_tag": "improved_v13",
        "bootstrap": {"n": N_BOOTSTRAP, "seed": SEED, "ci": "percentile 2.5/97.5"},
        "note": "Δ 定义为「v13 − 对照模型」的逐样本均值；与像素级累计 IoU 是两种口径，不能混用。",
        "comparisons": {},
    }
    for tag, label, delta_label in COMPARISONS:
        try:
            other = load(tag)
        except FileNotFoundError:
            continue
        result["comparisons"][tag] = {
            "label": label,
            "delta_label": delta_label,
            **compare_pair(base, other, rng),
        }
        print(
            f"{label:22s} n={result['comparisons'][tag]['samples']:5d}  "
            f"ΔIoU={result['comparisons'][tag]['metrics']['iou']['delta']:+.4f} "
            f"CI=[{result['comparisons'][tag]['metrics']['iou']['ci_low']:+.4f},"
            f"{result['comparisons'][tag]['metrics']['iou']['ci_high']:+.4f}]  "
            f"{'显著' if result['comparisons'][tag]['metrics']['iou']['significant'] else '不显著'}"
        )

    v17 = load("improved_v17")
    result["area_buckets_v13_vs_v17"] = bucket_table(base, v17)
    result["area_buckets_note"] = "IoU 为逐样本均值；Recall 为桶内像素累计 TP/(TP+FN)（微平均）。"

    out = RESULTS / "stats_paired.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ok] {out}")


if __name__ == "__main__":
    main()
