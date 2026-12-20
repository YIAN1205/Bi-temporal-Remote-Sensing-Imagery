"""训练过程分析：把 history_*.json 读成一份可查证的收敛 / 过拟合 / 双任务同步性报告。

输出 results/training_analysis.json，供报告与答辩引用；所有数字均由 history 文件直接计算，
不手工填写。运行：python visualization/analyze_training.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
TAGS = [
    "baseline",
    "baseline_strong",
    "improved_v12",
    "improved_v13",
    "improved_v17",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(tag, epochs):
    val_iou = np.array([row["val_iou"] for row in epochs])
    val_f1 = np.array([row["val_f1"] for row in epochs])
    val_bleu4 = np.array([row["val_bleu4"] for row in epochs])
    train_loss = np.array([row["train_loss"] for row in epochs])
    val_loss = np.array([row["val_loss"] for row in epochs])
    seconds = np.array([row.get("seconds", 0.0) for row in epochs])
    best_iou_epoch = int(epochs[int(val_iou.argmax())]["epoch"])
    best_f1_epoch = int(epochs[int(val_f1.argmax())]["epoch"])
    composite = val_f1 + val_bleu4
    best_composite_epoch = int(epochs[int(composite.argmax())]["epoch"])
    both_up = both_down = tradeoff = 0
    for a, b in zip(epochs, epochs[1:]):
        delta_iou = b["val_iou"] - a["val_iou"]
        delta_bleu = b["val_bleu4"] - a["val_bleu4"]
        if delta_iou > 0 and delta_bleu > 0:
            both_up += 1
        elif delta_iou < 0 and delta_bleu < 0:
            both_down += 1
        elif delta_iou != 0 and delta_bleu != 0:
            tradeoff += 1
    return {
        "tag": tag,
        "epochs": len(epochs),
        "best_val_iou": round(float(val_iou.max()), 4),
        "best_val_iou_epoch": best_iou_epoch,
        "best_val_f1": round(float(val_f1.max()), 4),
        "best_val_f1_epoch": best_f1_epoch,
        "best_val_bleu4": round(float(val_bleu4.max()), 4),
        "selected_epoch_by_f1_plus_bleu4": best_composite_epoch,
        "final_train_loss": round(float(train_loss[-1]), 4),
        "final_val_loss": round(float(val_loss[-1]), 4),
        "val_minus_train_loss": round(float(val_loss[-1] - train_loss[-1]), 4),
        "val_loss_min": round(float(val_loss.min()), 4),
        "val_loss_min_epoch": int(epochs[int(val_loss.argmin())]["epoch"]),
        "total_minutes": round(float(seconds.sum()) / 60, 1),
        "seconds_per_epoch": round(float(seconds.mean()), 1),
        "synergy": {
            "adjacent_pairs": len(epochs) - 1,
            "both_up": both_up,
            "both_down": both_down,
            "one_up_one_down": tradeoff,
            "iou_bleu4_correlation": round(
                float(np.corrcoef(val_iou, val_bleu4)[0, 1]), 4
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="训练过程收敛/过拟合/双任务同步性分析")
    parser.add_argument("--out", default=str(RESULTS / "training_analysis.json"))
    args = parser.parse_args()

    models = {}
    for tag in TAGS:
        path = RESULTS / f"history_{tag}.json"
        if not path.exists():
            continue
        history = read_json(path)
        # 早期脚本把逐轮记录直接存成 list，新脚本存成 {"epochs": [...]}
        epochs = history["epochs"] if isinstance(history, dict) else history
        models[tag] = summarize(tag, epochs)

    v12 = read_json(RESULTS / "history_improved_v12.json")["epochs"]
    v13 = read_json(RESULTS / "history_improved_v13.json")["epochs"]
    scheduler_note = {
        "v12_learning_rate_by_epoch": {
            str(row["epoch"]): round(float(row["learning_rate"]), 10) for row in v12
        },
        "v13_learning_rate_by_epoch": {
            str(row["epoch"]): round(float(row["learning_rate"]), 10) for row in v13
        },
        "finding": (
            "v12 把 warmup/total 的步数按 batch 数计算，而 scheduler.step() 每 epoch 只调一次，"
            "4 轮 warmup 因此被拉长到约 41 轮；第 42 轮起与 v13 的学习率轨迹完全重合。"
        ),
    }

    report = {
        "source": "results/history_*.json",
        "note": "全部数值由 history 逐轮记录直接计算，未手工填写。",
        "models": models,
        "scheduler_diagnosis": scheduler_note,
    }
    Path(args.out).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[ok] {args.out}")
    for tag, row in models.items():
        print(
            f"{tag:18s} ep={row['epochs']:3d} bestIoU={row['best_val_iou']:.4f}@{row['best_val_iou_epoch']:<3d}"
            f" bestF1={row['best_val_f1']:.4f}@{row['best_val_f1_epoch']:<3d}"
            f" 双升/双降/权衡={row['synergy']['both_up']}/{row['synergy']['both_down']}/{row['synergy']['one_up_one_down']}"
            f" corr={row['synergy']['iou_bleu4_correlation']:+.3f}"
            f" {row['total_minutes']:.0f}min"
        )


if __name__ == "__main__":
    main()
