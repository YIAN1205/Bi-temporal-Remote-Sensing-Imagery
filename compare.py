import argparse
import csv
import json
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
METRIC_KEYS = ["precision", "recall", "f1", "iou", "bleu1", "bleu4"]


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


def predicted_mask(result_dir, tag, sample_id):
    return np.asarray(Image.open(result_dir / "masks" / tag / sample_id).convert("L")) > 127


def detection_reason(row):
    """按样本实际数值生成归因，避免多条失败案例共用同一句模板。"""
    change = row["gt_change_ratio"] * 100
    fp, fn = row["fp"], row["fn"]
    if row["gt_change_ratio"] == 0:
        return (
            f"无变化样本误报：GT 变化像素为 0，模型仍预测 {row['pred_change_ratio']*100:.1f}% 面积"
            f"（FP={fp} px）。两时相光照/季节色差与配准错位被当成真实变化。"
        )
    if fp > 3 * max(1, fn):
        return (
            f"过检主导：FP={fp} px 是 FN={fn} px 的 {fp/max(1,fn):.1f} 倍，变化面积仅 {change:.2f}%。"
            f"阴影、屋顶材质变化与道路边缘被放大成变化区域。"
        )
    if fn > 3 * max(1, fp):
        return (
            f"漏检主导：FN={fn} px 远大于 FP={fp} px，变化面积 {change:.2f}%。"
            f"目标在深层特征下采样后响应被背景平均，或 T1→T2 为「消失」方向、方向特征响应不足。"
        )
    return (
        f"定位/边界错位：FP={fp} px、FN={fn} px 量级相当（IoU={row['iou']:.3f}），"
        f"主要误差来自建筑轮廓错位与双时相配准偏移，而非整块漏检。"
    )


def caption_reason(row):
    prediction = row["caption"].lower()
    references = " ".join(row["references"]).lower()
    gt_changed = not any(
        phrase in references
        for phrase in ("no change", "no difference", "nothing has changed", "almost nothing", "seem identical", "same as before")
    )
    pred_no_change = any(
        phrase in prediction
        for phrase in ("no change", "nothing", "same", "identical")
    )
    length = len(prediction.split())
    if not prediction.strip():
        return "空描述：<END> 在第一个解码步就被生成，需要检查词表与解码终止条件。"
    if gt_changed and pred_no_change:
        return (
            f"变化方向判断错误：参考描述给出了具体变化，模型却输出「无变化」（句长 {length} 词，"
            f"BLEU-4={row['bleu4']:.3f}）。检测分支 F1={row['f1']:.3f}，说明视觉表征没有把变化证据送进解码器。"
        )
    if row["f1"] >= 0.6 and row["bleu4"] < 0.2:
        return (
            f"检测正确但描述错误：F1={row['f1']:.3f} 而 BLEU-4 仅 {row['bleu4']:.3f}，"
            f"定位与语言语义之间缺少对齐，属于「看得见、说不准」。"
        )
    if gt_changed and length <= 4:
        return f"漏描述：句长仅 {length} 词，缺少变化目标或动作（BLEU-4={row['bleu4']:.3f}）。"
    return (
        f"语义偏差/幻觉：生成「{row['caption'][:48]}」，与参考描述的对象、数量或变化类型不符"
        f"（BLEU-1={row['bleu1']:.3f}，BLEU-4={row['bleu4']:.3f}）。"
    )


def draw_case_grid(
    items, dataset, indices, result_dir, output_path, title,
    reasons=None, row_labels=None, tag="improved_v13",
):
    fig, axes = plt.subplots(len(items), 6, figsize=(19, 4.3 * len(items)))
    if len(items) == 1:
        axes = axes[None, :]
    for row_index, row in enumerate(items):
        sample_id = row["sample_id"]
        item = dataset[indices[sample_id]]
        image1 = tensor_image(item["image1"])
        image2 = tensor_image(item["image2"])
        gt = item["mask"][0].numpy() > 0.5
        pred = predicted_mask(result_dir, tag, sample_id)
        overlay = overlay_mask(image2, pred)
        errors, _ = error_map(image2, gt, pred)
        visuals = [image1, image2, gt, pred, overlay, errors]
        row_label = row_labels[row_index] if row_labels else sample_id
        titles = [f"{row_label}\nImage T1", "Image T2", "GT Mask", "Pred Mask", "Change Overlay", "TP/FP/FN"]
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


def pick_failure_cases(rows):
    """三类失败按「误差形态」各取一个，避免三个案例其实是同一种错。"""
    changed = [r for r in rows if r["gt_change_ratio"] > 0]
    missed = max(changed, key=lambda r: (r["fn"], -r["fp"]))
    over_detected = max(
        (r for r in rows if r["gt_change_ratio"] < 0.01),
        key=lambda r: (r["fp"], -r["fn"]),
    )
    total_error = max(rows, key=lambda r: (r["fp"] + r["fn"], -r["iou"]))
    picks, seen = [], set()
    for row in (missed, over_detected, total_error):
        if row["sample_id"] not in seen:
            seen.add(row["sample_id"])
            picks.append(row)
    return picks


def pick_caption_cases(rows, exclude_ids=()):
    """变化方向错、检测对但描述错、语义偏差各取一个。"""
    exclude_ids = set(exclude_ids)
    changed = [r for r in rows if r["gt_change_ratio"] > 0 and r["sample_id"] not in exclude_ids]
    no_change_phrases = ("no change", "nothing", "same", "identical")
    wrong_direction = [
        r for r in changed
        if any(p in r["caption"].lower() for p in no_change_phrases) and r["bleu4"] < 0.25
    ]
    semantic = [r for r in changed if r not in wrong_direction]
    picks, seen = [], set()

    def push(row):
        if row["sample_id"] not in seen:
            seen.add(row["sample_id"])
            picks.append(row)

    if wrong_direction:
        push(max(wrong_direction, key=lambda r: (r["gt_change_ratio"], -r["bleu4"])))
    if semantic:
        push(max(semantic, key=lambda r: (r["f1"], -r["bleu4"])))
    for row in sorted(changed, key=lambda r: (r["bleu4"], r["bleu1"])):
        if len(picks) >= 3:
            break
        push(row)
    return picks[:3]


def stratified_selection(rows, count=20, exclude_ids=()):
    """按「难度分层 + 覆盖有/无变化」挑样本：不是纯随机，也不是只挑最好的。

    20 组 = 5 优秀 + 4 中位 + 3 边界 + 2 漏检/误检 + 2 弱变化 + 2 无变化 + 2 补充。
    全部按 IoU 排序后取确定位置，结果可复现（无随机数）；已用于失败案例分析的样本会被排除。
    """
    rows = [r for r in rows if r["sample_id"] not in set(exclude_ids)]
    changed = [r for r in rows if r["gt_change_ratio"] > 0]
    unchanged = [r for r in rows if r["gt_change_ratio"] == 0]
    changed.sort(key=lambda r: (r["iou"], r["sample_id"]))
    unchanged.sort(key=lambda r: (r["fp"], r["sample_id"]))
    total = len(changed)
    picks = []

    def take(pool, position, bucket):
        if not pool:
            return
        position = min(position, len(pool) - 1)
        row = pool[position]
        if all(row["sample_id"] != p["sample_id"] for p in picks):
            picks.append({**row, "bucket": bucket})

    for i, position in enumerate((total - 1, total - 2, total - 3, total - 4, total - 5)):
        take(changed, position, f"优秀案例{i+1}")
    for i, rank in enumerate((0.45, 0.35, 0.25, 0.15)):
        take(changed, int(total * rank), f"中位案例{i+1}")
    boundary = [r for r in changed if 0.25 <= r["iou"] <= 0.55]
    boundary.sort(key=lambda r: (r["iou"], r["sample_id"]))
    for i, position in enumerate((len(boundary) // 4, len(boundary) // 2, 3 * len(boundary) // 4)):
        take(boundary, position, f"边界案例{i+1}")
    for i, position in enumerate((0, 1)):
        take(changed, position, f"整块漏检{i+1}")
    over = [r for r in changed if r["fp"] > r["fn"]]
    over.sort(key=lambda r: (-(r["fp"] - r["fn"]), r["sample_id"]))
    for i, position in enumerate((0, 1)):
        take(over, position, f"大面积误检{i+1}")
    weak = [r for r in changed if r["gt_change_ratio"] < 0.02 and r["iou"] > 0.5]
    weak.sort(key=lambda r: (r["gt_change_ratio"], r["sample_id"]))
    for i, position in enumerate((0, len(weak) - 1)):
        take(weak, position, f"弱变化案例{i+1}")
    take(unchanged, 0, "无变化-判对")
    false_alarm = [r for r in unchanged if r["fp"] > 0]
    false_alarm.sort(key=lambda r: (-r["fp"], r["sample_id"]))
    take(false_alarm, 0, "无变化-误报")
    if len(picks) < count:
        for row in changed:
            if len(picks) >= count:
                break
            if all(row["sample_id"] != p["sample_id"] for p in picks):
                picks.append({**row, "bucket": "补充"})
    return picks[:count]


def compare(
    data_root,
    max_test_samples=None,
    qualitative_count=20,
    improved_tag="improved_v13",
    baseline_tag="baseline_strong",
    weak_tag="baseline",
):
    configure_font()
    result_dir = PROJECT_ROOT / "results"
    improved = load_prediction(result_dir / f"predictions_{improved_tag}.json")
    baseline = load_prediction(result_dir / f"predictions_{baseline_tag}.json")
    common_ids = sorted(set(baseline) & set(improved))
    if len(common_ids) < qualitative_count:
        raise RuntimeError(f"共同测试样本只有 {len(common_ids)}，无法生成 {qualitative_count} 组定性结果")

    metrics = {}
    for tag in (weak_tag, baseline_tag, improved_tag):
        path = result_dir / f"metrics_{tag}.json"
        if path.exists():
            metrics[tag] = json.loads(path.read_text(encoding="utf-8"))

    comparison = {
        "models": {tag: {key: value[key] for key in METRIC_KEYS} for tag, value in metrics.items()},
        "test_samples": len(common_ids),
        "decoding": {
            "threshold": 0.5,
            "beam": 3,
            "length_alpha": 1.0,
            "tta": "hv",
        },
        "control_variables": (
            "baseline_strong 与 improved_v13 共享 ResNet34 预训练主干、256×256 输入、"
            "同一套增强、同一损失（3 类 CE + Dice）、同一 60 轮余弦调度与同一解码配置；"
            "仅融合方式、注意力、深监督、FiLM 与描述头结构不同。"
        ),
    }
    (result_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (result_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", "Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"])
        for tag, value in metrics.items():
            writer.writerow([tag] + [f"{value[key]:.6f}" for key in METRIC_KEYS])

    series = [tag for tag in (weak_tag, baseline_tag, improved_tag) if tag in metrics]
    labels = {"baseline": "B0 弱基线", "baseline_strong": "B1 公平基线", "improved_v13": "v13（Ours）"}
    fig, axis = plt.subplots(figsize=(12, 5))
    x = np.arange(len(METRIC_KEYS))
    width = 0.8 / max(1, len(series))
    for index, tag in enumerate(series):
        values = [metrics[tag][key] for key in METRIC_KEYS]
        offset = (index - (len(series) - 1) / 2) * width
        axis.bar(x + offset, values, width, label=labels.get(tag, tag))
    axis.set_xticks(x, ["Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"])
    axis.set(ylim=(0, 1), ylabel="Score", title="任务5：B0 / B1 / v13 对比（同一解码：beam3 + α1 + TTA hv）")
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(result_dir / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    improved_rows = [improved[sample_id] for sample_id in common_ids]
    detection_failures = pick_failure_cases(improved_rows)

    score = lambda row: row["f1"] + row["bleu4"]
    no_change_phrases = (
        "no difference", "no change", "nothing has changed", "almost nothing",
        "seem identical", "same as before",
    )
    success = max(
        (
            r for r in improved_rows
            if r["gt_change_ratio"] > 0 and r["f1"] >= 0.7 and r["bleu4"] >= 0.4
            and not any(phrase in " ".join(r["references"]).lower() for phrase in no_change_phrases)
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

    caption_failures = pick_caption_cases(
        improved_rows,
        exclude_ids={
            row["sample_id"] for row in (*detection_failures, success, ordinary, hard)
        },
    )

    already_analyzed = {
        row["sample_id"]
        for row in (*detection_failures, *caption_failures, success, ordinary, hard)
    }

    dataset = ChangeDataset(data_root, split="test", image_size=256)
    indices = {record["filename"]: i for i, record in enumerate(dataset.records)}
    qualitative_dir = result_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    selected = stratified_selection(improved_rows, qualitative_count, already_analyzed)
    manifest = []
    for number, row in enumerate(selected, 1):
        sample_id = row["sample_id"]
        item = dataset[indices[sample_id]]
        image1 = tensor_image(item["image1"])
        image2 = tensor_image(item["image2"])
        gt = item["mask"][0].numpy() > 0.5
        fig, axes = plt.subplots(2, 6, figsize=(19, 7.4))
        for row_index, (tag, name) in enumerate(((baseline_tag, "B1"), (improved_tag, "v13"))):
            prediction = improved[sample_id] if tag == improved_tag else baseline[sample_id]
            pred = predicted_mask(result_dir, tag, sample_id)
            overlay = overlay_mask(image2, pred)
            errors, _ = error_map(image2, gt, pred)
            visuals = [image1, image2, gt, pred, overlay, errors]
            titles = [f"{name}\nImage T1", "Image T2", "GT Mask", "Pred Mask", "Change Overlay", "TP/FP/FN"]
            for col, (visual, label) in enumerate(zip(visuals, titles)):
                axis = axes[row_index, col]
                axis.imshow(visual, cmap="gray" if col in (2, 3) else None, vmin=0, vmax=1, aspect="auto")
                axis.set_title(label, fontsize=9)
                axis.axis("off")
            caption_text = (
                f"GT Caption: {prediction['references'][0]}\n"
                f"Pred Caption: {prediction['caption']}\n"
                f"F1={prediction['f1']:.3f}, IoU={prediction['iou']:.3f}, "
                f"BLEU-1={prediction['bleu1']:.3f}, BLEU-4={prediction['bleu4']:.3f}"
            )
            axes[row_index, -1].text(
                0.0, -0.10, "\n".join(textwrap.wrap(caption_text, 52)),
                transform=axes[row_index, -1].transAxes, fontsize=8.5, va="top", ha="left",
            )
        fig.suptitle(
            f"定性结果 {number:02d}/{qualitative_count} — {sample_id}"
            f"（{row['bucket']}，GT 变化 {row['gt_change_ratio']*100:.1f}%）",
            fontsize=15,
        )
        fig.subplots_adjust(left=0.04, right=0.995, top=0.90, bottom=0.15, wspace=0.1, hspace=1.0)
        filename = f"qualitative_{number:02d}.png"
        fig.savefig(qualitative_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        manifest.append(
            {
                "index": number,
                "sample_id": sample_id,
                "file": filename,
                "bucket": row["bucket"],
                "gt_change_ratio": round(row["gt_change_ratio"], 6),
                "iou_b1": round(baseline[sample_id]["iou"], 4),
                "iou_v13": round(improved[sample_id]["iou"], 4),
            }
        )
    (qualitative_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    improved_rows = [improved[sample_id] for sample_id in common_ids]
    failure_dir = result_dir / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    draw_case_grid(
        detection_failures, dataset, indices, result_dir,
        failure_dir / "detection_failures.png",
        f"任务7：3 个 Detection 失败样本（{improved_tag}）", detection_reason,
        tag=improved_tag,
    )
    draw_case_grid(
        caption_failures, dataset, indices, result_dir,
        failure_dir / "caption_failures.png",
        f"任务7：3 个 Caption 失败样本（{improved_tag}）", caption_reason,
        tag=improved_tag,
    )

    draw_case_grid(
        [success, ordinary, hard], dataset, indices, result_dir,
        failure_dir / "success_ordinary_hard.png",
        f"错误分析：成功样本 / 普通失败样本 / 困难样本（{improved_tag}）", None,
        row_labels=[
            f"Success\n{success['sample_id']}",
            f"Ordinary failure\n{ordinary['sample_id']}",
            f"Hard sample\n{hard['sample_id']}",
        ],
        tag=improved_tag,
    )
    failure_document = {
        "model": improved_tag,
        "decoding": {"threshold": 0.5, "beam": 3, "length_alpha": 1.0, "tta": "hv"},
        "detection_failures": [{**row, "reason": detection_reason(row)} for row in detection_failures],
        "caption_failures": [{**row, "reason": caption_reason(row)} for row in caption_failures],
        "success_case": {**success, "reason": "IoU 与 BLEU-4 均高：变化区域完整召回，描述与参考句语义一致。"},
        "ordinary_failure": {**ordinary, "reason": detection_reason(ordinary)},
        "hard_case": {**hard, "reason": detection_reason(hard)},
    }
    (failure_dir / "failure_analysis.json").write_text(
        json.dumps(failure_document, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "improved_tag": improved_tag,
        "baseline_tag": baseline_tag,
        "qualitative_groups": len(manifest),
        "detection_failures": [row["sample_id"] for row in detection_failures],
        "caption_failures": [row["sample_id"] for row in caption_failures],
        "success": success["sample_id"],
        "ordinary": ordinary["sample_id"],
        "hard": hard["sample_id"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="任务5与任务7：对比实验、20组定性结果和失败分析")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--qualitative-count", type=int, default=20)
    parser.add_argument("--improved-tag", default="improved_v13")
    parser.add_argument("--baseline-tag", default="baseline_strong")
    parser.add_argument("--weak-tag", default="baseline")
    args = parser.parse_args()
    compare(
        args.data_root,
        args.max_test_samples,
        args.qualitative_count,
        args.improved_tag,
        args.baseline_tag,
        args.weak_tag,
    )


if __name__ == "__main__":
    main()
