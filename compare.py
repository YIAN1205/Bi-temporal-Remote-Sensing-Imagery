import argparse
import csv
import json
import random
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

from dataset import ChangeDataset
from visualization.visualization_utils import error_map, overlay_mask


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_font():
    path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def tensor_image(tensor):
    return tensor.permute(1, 2, 0).numpy()


def load_prediction(path):
    return {row["sample_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def predicted_mask(result_dir, model_name, sample_id):
    return np.asarray(Image.open(result_dir / "masks" / model_name / sample_id).convert("L")) > 127


def detection_reason(row):
    if row["fp"] > 2 * max(1, row["fn"]):
        return "多检/伪变化：阴影、季节色差或配准边缘被误判为变化。"
    if row["gt_change_ratio"] < 0.01 and row["fn"] > 0:
        return "小目标漏检：变化区域不足整图 1%，深层特征下采样后响应较弱。"
    if row["fn"] > 2 * max(1, row["fp"]):
        return "漏检：目标对比度低、边界模糊或方向变化响应不足。"
    return "定位/边界错误：预测变化与 GT 空间错位，建筑轮廓和配准误差导致 FP、FN。"


def caption_reason(row):
    prediction = row["caption"].lower()
    references = " ".join(row["references"]).lower()
    gt_changed = not any(phrase in references for phrase in ["no change", "nothing has changed", "almost nothing"])
    pred_no_change = any(phrase in prediction for phrase in ["no change", "nothing", "same"])
    if not prediction.strip():
        return "Caption 漏描述：Greedy Search 过早输出 <END>。"
    if gt_changed and pred_no_change:
        return "变化方向判断错误：检测或视觉表征未能向 Decoder 提供足够变化证据。"
    if row["f1"] >= 0.6 and row["bleu4"] < 0.2:
        return "Detection 较好但 Caption 错误：空间定位与语言语义对齐不足。"
    if len(prediction.split()) <= 3 and gt_changed:
        return "Caption 漏描述：句子过短，缺少目标或变化动作。"
    return "Caption 幻觉/语义偏差：生成目标、数量或变化类型与参考描述不一致。"


def draw_case_grid(
    items, dataset, indices, predictions, result_dir, output_path, title,
    reasons=None, row_labels=None,
):
    model_name = "improved"
    fig, axes = plt.subplots(len(items), 6, figsize=(19, 4.3 * len(items)))
    if len(items) == 1:
        axes = axes[None, :]
    for row_index, row in enumerate(items):
        sample_id = row["sample_id"]
        item = dataset[indices[sample_id]]
        image1 = tensor_image(item["image1"])
        image2 = tensor_image(item["image2"])
        gt = item["mask"][0].numpy() > 0.5
        pred = predicted_mask(result_dir, model_name, sample_id)
        overlay = overlay_mask(image2, pred)
        errors, _ = error_map(image2, gt, pred)
        visuals = [image1, image2, gt, pred, overlay, errors]
        row_label = row_labels[row_index] if row_labels else sample_id
        titles = [f"{row_label}\nImage T1", "Image T2", "GT Mask", "Improved Mask", "Change Overlay", "TP/FP/FN"]
        for col, (visual, label) in enumerate(zip(visuals, titles)):
            axis = axes[row_index, col]
            axis.imshow(visual, cmap="gray" if col in (2, 3) else None, vmin=0, vmax=1, aspect="auto")
            axis.set_title(label, fontsize=9)
            axis.axis("off")
        explanation = (
            f"F1={row['f1']:.3f}, IoU={row['iou']:.3f}, BLEU-4={row['bleu4']:.3f}\n"
            f"GT: {row['references'][0]}\nPred: {row['caption']}"
        )
        if reasons:
            explanation += "\nAnalysis: " + reasons(row)
        axes[row_index, -1].text(
            0.0, -0.10, "\n".join(textwrap.wrap(explanation, 48)),
            transform=axes[row_index, -1].transAxes, fontsize=9,
            color="#334155", va="top", ha="left",
        )
    fig.suptitle(title, fontsize=16)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.91, bottom=0.20, wspace=0.1, hspace=1.15)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare(data_root, max_test_samples=None, qualitative_count=20):
    configure_font()
    result_dir = PROJECT_ROOT / "results"
    baseline = load_prediction(result_dir / "predictions_baseline.json")
    improved = load_prediction(result_dir / "predictions_improved.json")
    common_ids = sorted(set(baseline) & set(improved))
    if len(common_ids) < qualitative_count:
        raise RuntimeError(f"共同测试样本只有 {len(common_ids)}，无法生成 {qualitative_count} 组定性结果")
    baseline_metrics = json.loads((result_dir / "metrics_baseline.json").read_text(encoding="utf-8"))
    improved_metrics = json.loads((result_dir / "metrics_improved.json").read_text(encoding="utf-8"))
    keys = ["precision", "recall", "f1", "iou", "bleu1", "bleu4"]
    comparison = {
        "Baseline": {key: baseline_metrics[key] for key in keys},
        "Improved": {key: improved_metrics[key] for key in keys},
        "Delta": {key: improved_metrics[key] - baseline_metrics[key] for key in keys},
        "test_samples": len(common_ids),
        "control_variables": "相同数据划分、词表、输入尺寸、Encoder 宽度、Decoder、损失权重和训练轮数；仅模型融合/注意力/Caption 引导结构不同。",
    }
    (result_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (result_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", "Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"])
        for name, metrics in (("Baseline", baseline_metrics), ("Improved", improved_metrics)):
            writer.writerow([name] + [f"{metrics[key]:.6f}" for key in keys])

    fig, axis = plt.subplots(figsize=(11, 5))
    x = np.arange(len(keys))
    width = 0.36
    axis.bar(x - width / 2, [baseline_metrics[k] for k in keys], width, label="Baseline")
    axis.bar(x + width / 2, [improved_metrics[k] for k in keys], width, label="Improved")
    axis.set_xticks(x, ["Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"])
    axis.set(ylim=(0, 1), ylabel="Score", title="任务5：Baseline 与 Improved Model 对比")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(result_dir / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    dataset = ChangeDataset(data_root, split="test", image_size=256)
    indices = {record["filename"]: i for i, record in enumerate(dataset.records)}
    rng = random.Random(42)
    selected = sorted(rng.sample(common_ids, qualitative_count))
    qualitative_dir = result_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for number, sample_id in enumerate(selected, 1):
        base = baseline[sample_id]
        imp = improved[sample_id]
        item = dataset[indices[sample_id]]
        image1 = tensor_image(item["image1"])
        image2 = tensor_image(item["image2"])
        gt = item["mask"][0].numpy() > 0.5
        fig, axes = plt.subplots(2, 6, figsize=(19, 7.4))
        for row_index, (model_name, row) in enumerate((("baseline", base), ("improved", imp))):
            pred = predicted_mask(result_dir, model_name, sample_id)
            overlay = overlay_mask(image2, pred)
            errors, _ = error_map(image2, gt, pred)
            visuals = [image1, image2, gt, pred, overlay, errors]
            titles = [f"{model_name.capitalize()}\nImage T1", "Image T2", "GT Mask", "Pred Mask", "Change Overlay", "TP/FP/FN"]
            for col, (visual, label) in enumerate(zip(visuals, titles)):
                axis = axes[row_index, col]
                axis.imshow(visual, cmap="gray" if col in (2, 3) else None, vmin=0, vmax=1, aspect="auto")
                axis.set_title(label, fontsize=9)
                axis.axis("off")
            caption_text = (
                f"GT Caption: {row['references'][0]}\nPred Caption: {row['caption']}\n"
                f"F1={row['f1']:.3f}, IoU={row['iou']:.3f}, BLEU-1={row['bleu1']:.3f}, BLEU-4={row['bleu4']:.3f}"
            )
            axes[row_index, -1].text(
                0.0, -0.10, "\n".join(textwrap.wrap(caption_text, 52)),
                transform=axes[row_index, -1].transAxes, fontsize=8.5, va="top", ha="left",
            )
        fig.suptitle(f"定性结果 {number:02d}/20 — {sample_id}", fontsize=16)
        fig.subplots_adjust(left=0.04, right=0.995, top=0.90, bottom=0.15, wspace=0.1, hspace=1.0)
        filename = f"qualitative_{number:02d}.png"
        fig.savefig(qualitative_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        manifest.append({"index": number, "sample_id": sample_id, "file": filename})
    (qualitative_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    improved_rows = [improved[sample_id] for sample_id in common_ids]
    detection_candidates = [
        row for row in improved_rows
        if row["gt_change_ratio"] > 0 or row["fp"] > 0 or row["fn"] > 0
    ]
    detection_failures = sorted(
        detection_candidates,
        key=lambda r: (r["f1"], r["iou"], -(r["fp"] + r["fn"])),
    )[:3]
    caption_failures = sorted(improved_rows, key=lambda r: (r["bleu4"], r["bleu1"], r["f1"]))[:3]
    failure_dir = result_dir / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    draw_case_grid(
        detection_failures, dataset, indices, improved, result_dir,
        failure_dir / "detection_failures.png", "任务7：3 个 Detection 失败样本", detection_reason
    )
    draw_case_grid(
        caption_failures, dataset, indices, improved, result_dir,
        failure_dir / "caption_failures.png", "任务7：3 个 Caption 失败样本", caption_reason
    )
    failure_document = {
        "detection_failures": [{**row, "reason": detection_reason(row)} for row in detection_failures],
        "caption_failures": [{**row, "reason": caption_reason(row)} for row in caption_failures],
    }
    (failure_dir / "failure_analysis.json").write_text(
        json.dumps(failure_document, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    score = lambda row: row["f1"] + row["bleu4"]
    success = max(
        (
            r for r in improved_rows
            if r["gt_change_ratio"] > 0 and r["f1"] >= 0.7 and r["bleu4"] >= 0.4
            and not any(
                phrase in " ".join(r["references"]).lower()
                for phrase in ("no difference", "no change", "nothing has changed", "almost nothing", "seem identical", "same as before")
            )
        ),
        key=score,
    )
    hard = min((r for r in improved_rows if r["gt_change_ratio"] > 0), key=score)
    ordinary_pool = [
        r for r in improved_rows
        if r["sample_id"] not in {success["sample_id"], hard["sample_id"]}
        and ((r["gt_change_ratio"] > 0 and r["f1"] < 0.8) or r["fp"] > 0 or r["bleu4"] < 0.6)
    ]
    median_score = np.median([score(r) for r in ordinary_pool])
    ordinary = min(ordinary_pool, key=lambda r: abs(score(r) - median_score))
    draw_case_grid(
        [success, ordinary, hard], dataset, indices, improved, result_dir,
        failure_dir / "success_ordinary_hard.png", "错误分析：成功样本 / 普通失败样本 / 困难样本",
        row_labels=[
            f"Success\n{success['sample_id']}",
            f"Ordinary failure\n{ordinary['sample_id']}",
            f"Hard sample\n{hard['sample_id']}",
        ],
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="任务5与任务7：对比实验、20组定性结果和失败分析")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--qualitative-count", type=int, default=20)
    args = parser.parse_args()
    compare(args.data_root, args.max_test_samples, args.qualitative_count)


if __name__ == "__main__":
    main()
