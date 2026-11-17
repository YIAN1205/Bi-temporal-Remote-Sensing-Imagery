import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"


def configure_font():
    path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

VARIANTS = [
    ("Baseline", "baseline", "绝对差分 |F1-F2|"),
    ("Improved (Full)", "improved", "方向 + 注意力 + 软 Mask 引导"),
    ("w/o Direction", "improved_no_direction", "去掉方向特征"),
    ("w/o Attention", "improved_no_attention", "去掉空间注意力"),
    ("w/o Guidance", "improved_no_guidance", "去掉软 Mask 引导"),
]
METRICS = ("precision", "recall", "f1", "iou", "bleu1", "bleu4")


def load_variants():
    rows = []
    for name, tag, description in VARIANTS:
        metrics_path = RESULTS / f"metrics_{tag}.json"
        history_path = RESULTS / f"history_{tag}.json"
        if not metrics_path.exists() or not history_path.exists():
            raise FileNotFoundError(f"缺少消融结果：{metrics_path.name} 或 {history_path.name}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "name": name,
                "tag": tag,
                "description": description,
                "epochs": len(history["epochs"]),
                "best_epoch": metrics["epoch"],
                "parameters": metrics["parameters"],
                "train_seconds": sum(row["seconds"] for row in history["epochs"]),
                **{key: metrics[key] for key in METRICS},
                "metrics": metrics,
                "history": history,
            }
        )
    return rows


def plot_comparison(rows, output_path):
    labels = [row["name"] for row in rows]
    colors = ["#94a3b8", "#1d4ed8", "#e07a5f", "#e0a13f", "#4b8b3b"]
    metric_labels = [("f1", "F1"), ("iou", "IoU"), ("bleu4", "BLEU-4")]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for axis, (key, label) in zip(axes, metric_labels):
        values = [row[key] for row in rows]
        bars = axis.bar(labels, values, color=colors)
        axis.set(title=f"消融对比：{label}", ylabel=label, ylim=(0, max(values) * 1.22 + 0.05))
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=18)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.4f}",
                ha="center",
                fontsize=9,
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def plot_curves(rows, output_path):
    variants = [row for row in rows if row["tag"].startswith("improved")]
    figure, axes = plt.subplots(len(variants), 3, figsize=(14, 10), squeeze=False)
    for index, row in enumerate(variants):
        history = row["history"]["epochs"]
        epochs = [item["epoch"] for item in history]
        axes[index, 0].plot(epochs, [item["train_loss"] for item in history], label="Train")
        axes[index, 0].plot(epochs, [item["val_loss"] for item in history], label="Val")
        axes[index, 1].plot(epochs, [item["val_iou"] for item in history], marker="o", label="IoU")
        axes[index, 1].plot(epochs, [item["val_f1"] for item in history], marker="o", label="F1")
        axes[index, 2].plot(epochs, [item["val_bleu1"] for item in history], marker="o", label="BLEU-1")
        axes[index, 2].plot(epochs, [item["val_bleu4"] for item in history], marker="o", label="BLEU-4")
        for column, title in enumerate(("Loss", "Detection", "Caption")):
            axes[index, column].set(
                title=f"{row['name']}：{title}", xlabel="Epoch", ylim=(0, 1) if column else None
            )
            axes[index, column].grid(alpha=0.25)
            axes[index, column].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="汇总消融实验结果并绘图")
    parser.parse_args()
    configure_font()
    output_dir = RESULTS / "ablation"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_variants()
    full = next(row for row in rows if row["tag"] == "improved")
    delta = {
        row["name"]: {key: row[key] - full[key] for key in ("f1", "iou", "bleu1", "bleu4")}
        for row in rows
        if row["tag"] != "improved"
    }
    document = {
        "protocol": {
            "train_samples": full["history"]["train_samples"],
            "val_samples": full["history"]["val_samples"],
            "test_samples": full["metrics"]["samples"],
            "epochs": full["epochs"],
            "batch_size": full["history"]["config"]["training"]["batch_size"],
            "learning_rate": full["history"]["config"]["training"]["learning_rate"],
            "loss_lambda": full["history"]["config"]["training"]["loss_lambda"],
            "seed": full["history"]["config"]["seed"],
            "note": "每组仅改变一个结构开关，其余数据划分、词表、输入尺寸、优化器与训练轮数完全一致。",
        },
        "variants": [
            {
                "name": row["name"],
                "tag": row["tag"],
                "description": row["description"],
                "parameters": row["parameters"],
                "best_epoch": row["best_epoch"],
                "train_seconds": row["train_seconds"],
                **{key: row[key] for key in METRICS},
            }
            for row in rows
        ],
        "delta_vs_full": delta,
    }
    (output_dir / "ablation.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    header = "method," + ",".join(METRICS)
    lines = [header]
    for row in rows:
        lines.append(row["name"] + "," + ",".join(f"{row[key]:.10f}" for key in METRICS))
    (output_dir / "ablation.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_comparison(rows, output_dir / "ablation_comparison.png")
    plot_curves(rows, output_dir / "ablation_curves.png")
    for row in rows:
        print(
            f"{row['name']:<18} F1={row['f1']:.4f} IoU={row['iou']:.4f} "
            f"BLEU-1={row['bleu1']:.4f} BLEU-4={row['bleu4']:.4f} "
            f"params={row['parameters']} best_epoch={row['best_epoch']}"
        )
    print(f"Saved {output_dir / 'ablation.json'}")


if __name__ == "__main__":
    main()
