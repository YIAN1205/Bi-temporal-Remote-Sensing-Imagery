"""核查 Spatial Attention Heatmap：原始值域、旧归一化失真、各尺度定位能力。

用法：python tests/_probe_attention.py [--samples 60]
输出：results/attention_audit/summary.json 与 attention_fix_preview.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import ChangeDataset, Vocabulary
from visualization.inference import load_trained_model
from visualization.visualization_utils import as_rgb, as_mask, overlay_mask

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def auc_rank(scores, labels):
    """Mann-Whitney AUC: P(score_pos > score_neg)，labels 为 bool。"""
    flat_s = scores.ravel()
    flat_l = labels.ravel().astype(bool)
    n_pos = int(flat_l.sum())
    n_neg = flat_l.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(flat_s, kind="mergesort")
    ranks = np.empty(flat_s.size, dtype=np.float64)
    ranks[order] = np.arange(1, flat_s.size + 1, dtype=np.float64)
    # 平均秩处理并列
    sorted_s = flat_s[order]
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    rank_sum_pos = ranks[flat_l].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def old_normalize(att):
    """复现旧实现：attention -= attention.min(initial=0); /= max(initial=0)+1e-8。"""
    array = np.asarray(att).squeeze().astype(np.float32).copy()
    array -= array.min(initial=0)
    array /= array.max(initial=0) + 1e-8
    return array


def pct_normalize(att, low=2, high=98):
    array = np.asarray(att).squeeze().astype(np.float32)
    lo, hi = np.percentile(array, [low, high])
    return np.clip((array - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "improved_v13_best.pth"))
    args = parser.parse_args()

    model, vocab, config, device = load_trained_model(args.ckpt)
    print("device:", device, "image_size:", config["dataset"]["image_size"])

    dataset = ChangeDataset(
        ROOT / "LEVIR-MCI-dataset",
        split="test",
        vocab=vocab,
        image_size=config["dataset"]["image_size"],
        max_length=config["dataset"]["max_length"],
        mask_mode=config["dataset"].get("mask_mode", "multiclass"),
    )

    # 若 config 的 split 不是 test，手动筛选 test 记录
    records = dataset.records
    idx_by_name = {r["filename"].replace(".png", ""): i for i, r in enumerate(records)}
    focus = [
        "test_002131", "test_000004", "test_001110",
        "test_000371", "test_000654", "test_001500",
    ]
    rng = np.random.RandomState(0)
    rest = [i for i in range(len(records)) if records[i]["filename"].replace(".png", "") not in focus]
    picked = [idx_by_name[name] for name in focus if name in idx_by_name]
    if args.samples > len(picked):
        extra = rng.choice(rest, size=min(args.samples - len(picked), len(rest)), replace=False)
        picked += [int(i) for i in extra]

    # 抓取四级 fusion 的 attention（Sequential Conv+Sigmoid 的输出）
    captured = {}
    handles = []
    for level, fusion in enumerate(model.fusions):
        module = getattr(fusion, "attention", None)
        if module is None:
            continue

        def hook(_module, _inp, out, level=level):
            captured[level] = out.detach()

        handles.append(module.register_forward_hook(hook))

    level_names = {0: "1/4", 1: "1/8", 2: "1/16", 3: "1/32"}
    stats = {lvl: {"ratio": [], "auc": [], "raw_min": [], "raw_max": [], "raw_mean": []} for lvl in range(4)}
    per_sample = {}

    for count, index in enumerate(picked):
        item = dataset[index]
        image1 = item["image1"].unsqueeze(0).to(device)
        image2 = item["image2"].unsqueeze(0).to(device)
        gt = (item["mask"][0].numpy() > 0)
        name = item["sample_id"].replace(".png", "")
        task = dataset.records[index]
        with torch.no_grad():
            captured.clear()
            model(image1, image2, greedy=True)
            maps = {lvl: tensor[0, 0].float().cpu().numpy() for lvl, tensor in captured.items()}
        entry = {"name": name, "gt_fraction": float(gt.mean()), "levels": {}}
        n_pos = int(gt.sum())
        for lvl, att in maps.items():
            up = F.interpolate(
                torch.from_numpy(att)[None, None], size=gt.shape, mode="bilinear", align_corners=False
            )[0, 0].numpy()
            ratio = None
            auc = None
            if 0 < n_pos < gt.size:
                inside = float(up[gt].mean())
                outside = float(up[~gt].mean())
                ratio = inside / (outside + 1e-8)
                auc = auc_rank(up, gt)
            entry["levels"][level_names[lvl]] = {
                "raw_min": float(att.min()),
                "raw_max": float(att.max()),
                "raw_mean": float(att.mean()),
                "raw_std": float(att.std()),
                "old_display_min": float((att / (att.max() + 1e-8)).min()),
                "old_display_max": float((att / (att.max() + 1e-8)).max()),
                "ratio": ratio,
                "auc": auc,
            }
            if ratio is not None:
                stats[lvl]["ratio"].append(ratio)
                stats[lvl]["auc"].append(auc)
            stats[lvl]["raw_min"].append(float(att.min()))
            stats[lvl]["raw_max"].append(float(att.max()))
            stats[lvl]["raw_mean"].append(float(att.mean()))
        per_sample[name] = entry
        if (count + 1) % 10 == 0 or count == len(picked) - 1:
            print(f"processed {count + 1}/{len(picked)}")

    summary = {"engine": str(device), "num_samples": len(picked), "levels": {}}
    for lvl in range(4):
        s = stats[lvl]
        if not s["ratio"]:
            continue
        ratio = np.asarray(s["ratio"])
        auc = np.asarray(s["auc"])
        summary["levels"][level_names[lvl]] = {
            "grid": {0: 64, 1: 32, 2: 16, 3: 8}[lvl],
            "raw_min": float(np.mean(s["raw_min"])),
            "raw_max": float(np.mean(s["raw_max"])),
            "raw_mean": float(np.mean(s["raw_mean"])),
            "ratio_mean": float(ratio.mean()),
            "ratio_median": float(np.median(ratio)),
            "ratio_gt_1.5_frac": float((ratio > 1.5).mean()),
            "auc_mean": float(np.nanmean(auc)),
            "auc_median": float(np.nanmedian(auc)),
            "n_with_change": int(len(ratio)),
        }
        print(level_names[lvl], summary["levels"][level_names[lvl]])

    out_dir = ROOT / "results" / "attention_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "samples": per_sample}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 可视化：旧 vs 修复后；1/32 vs 1/8
    # 需要重新跑 focus 样本并抓四级图
    from matplotlib import colormaps

    rows = [name for name in focus if name in idx_by_name]
    fig, axes = plt.subplots(len(rows), 6, figsize=(15, 2.6 * len(rows)), dpi=110)
    titles = [
        "T1", "T2", "GT overlay",
        "old norm (1/32)", "pct norm (1/32)", "pct norm (1/8)",
    ]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    for r, name in enumerate(rows):
        index = idx_by_name[name]
        item = dataset[index]
        image1 = item["image1"].unsqueeze(0).to(device)
        image2 = item["image2"].unsqueeze(0).to(device)
        gt = item["mask"][0].numpy() > 0
        with torch.no_grad():
            captured.clear()
            model(image1, image2, greedy=True)
            maps = {lvl: tensor[0, 0].float().cpu().numpy() for lvl, tensor in captured.items()}
        t1 = np.asarray(item["image1"].permute(1, 2, 0).numpy())
        t2 = np.asarray(item["image2"].permute(1, 2, 0).numpy())
        gt_rgb = overlay_mask(t2, gt, alpha=0.45)

        def render(att, percentile):
            if percentile:
                normed = pct_normalize(att)
            else:
                normed = old_normalize(att)
            heat = colormaps["jet"](normed)[..., :3]
            if heat.shape[:2] != t2.shape[:2]:
                heat = np.asarray(
                    Image.fromarray((heat * 255).astype(np.uint8)).resize(
                        (t2.shape[1], t2.shape[0]), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                ) / 255.0
            return np.clip(0.5 * t2 + 0.5 * heat, 0, 1)

        panels = [
            t1, t2, gt_rgb,
            render(maps[3], False), render(maps[3], True), render(maps[1], True),
        ]
        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel)
            axes[r, c].axis("off")
        axes[r, 0].set_title(f"{name} · T1", fontsize=9)
    for handle in handles:
        handle.remove()
    fig.tight_layout()
    fig.savefig(out_dir / "attention_fix_preview.png", bbox_inches="tight")
    print("saved:", out_dir / "summary.json", out_dir / "attention_fix_preview.png")


if __name__ == "__main__":
    main()
