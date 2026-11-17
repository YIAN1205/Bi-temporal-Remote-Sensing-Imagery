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

from dataset import ChangeDataset


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_chinese_font():
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def to_numpy(tensor):
    return tensor.permute(1, 2, 0).numpy()


def analyze(data_root, split="test", sample_count=12, seed=42):
    configure_chinese_font()
    output_dir = PROJECT_ROOT / "results" / "data_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = ChangeDataset(data_root, split=split, image_size=256)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(dataset)), min(sample_count, len(dataset))))
    rows = []
    all_changed = []
    all_background = []
    for page, start in enumerate(range(0, len(indices), 6), 1):
        page_indices = indices[start : start + 6]
        fig, axes = plt.subplots(len(page_indices), 5, figsize=(17, 3.25 * len(page_indices)))
        if len(page_indices) == 1:
            axes = axes[None, :]
        for row, index in enumerate(page_indices):
            item = dataset[index]
            image1 = to_numpy(item["image1"])
            image2 = to_numpy(item["image2"])
            mask = item["mask"][0].numpy()
            difference = np.abs(image1 - image2).mean(axis=2)
            changed = mask > 0.5
            background = ~changed
            changed_values = difference[changed]
            background_values = difference[background]
            all_changed.append(changed_values)
            all_background.append(background_values)
            stats = {
                "sample_id": item["sample_id"],
                "caption": item["caption"],
                "change_ratio": float(changed.mean()),
                "mean_absolute_difference": float(difference.mean()),
                "changed_region_difference": float(changed_values.mean()) if changed_values.size else 0.0,
                "background_difference": float(background_values.mean()) if background_values.size else 0.0,
                "brightness_shift_B_minus_A": float(image2.mean() - image1.mean()),
                "background_high_difference_ratio": float(((difference > 0.15) & background).sum() / max(1, background.sum())),
            }
            rows.append(stats)
            images = [image1, image2, mask, difference, np.repeat(mask[..., None], 3, axis=2)]
            titles = ["Image T1", "Image T2", "Ground Truth Mask", "D = |I1 - I2|", "变化区域核对"]
            for column, (image, title) in enumerate(zip(images, titles)):
                axis = axes[row, column]
                if column in (2, 4):
                    axis.imshow(image, cmap="gray", vmin=0, vmax=1, aspect="auto")
                elif column == 3:
                    axis.imshow(image, cmap="magma", vmin=0, vmax=0.6, aspect="auto")
                else:
                    axis.imshow(image, aspect="auto")
                axis.set_title(title, fontsize=10)
                axis.axis("off")
            caption = "\n".join(textwrap.wrap(f"GT Caption: {item['caption']}", width=105))
            axes[row, 0].set_ylabel(item["sample_id"], rotation=0, labelpad=55, fontsize=9)
            axes[row, 0].text(
                0, -0.22, caption, transform=axes[row, 0].transAxes, fontsize=9, va="top", color="#334155"
            )
        fig.suptitle(f"任务1：随机双时相样本与差分分析（第 {page} 页，seed={seed}）", fontsize=16, y=0.998)
        fig.subplots_adjust(left=0.08, right=0.995, top=0.965, bottom=0.04, wspace=0.12, hspace=0.75)
        fig.savefig(output_dir / f"random_samples_{page}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    with (output_dir / "difference_statistics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    changed = np.concatenate([x for x in all_changed if x.size])
    background = np.concatenate([x for x in all_background if x.size])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(background, bins=60, density=True, alpha=0.65, label="非变化区域")
    axes[0].hist(changed, bins=60, density=True, alpha=0.65, label="真实变化区域")
    axes[0].set(xlabel="像素差分 D", ylabel="密度", title="变化/非变化区域差分分布", xlim=(0, 0.7))
    axes[0].legend()
    axes[1].bar(
        ["变化区域", "非变化区域"],
        [float(changed.mean()), float(background.mean())],
        color=["#ef4444", "#3b82f6"],
    )
    axes[1].set(ylabel="平均 D", title="区域平均差分对比")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "difference_analysis.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "split": split,
        "random_seed": seed,
        "sample_count": len(rows),
        "changed_region_mean_difference": float(changed.mean()),
        "background_mean_difference": float(background.mean()),
        "mean_absolute_brightness_shift": float(np.mean([abs(r["brightness_shift_B_minus_A"]) for r in rows])),
        "mean_background_high_difference_ratio": float(np.mean([r["background_high_difference_ratio"] for r in rows])),
        "factor_analysis": {
            "光照": "整体增益或色温变化会使非变化区域也产生较大的 D；亮度平移指标用于量化这一现象。",
            "阴影": "云影和建筑阴影形成局部暗化，边缘与非变化区域高差分易造成 FP。",
            "季节": "植被颜色和冠层变化在 RGB 差分中显著，但不一定对应建筑变化标注。",
            "图像配准": "双时相边缘错位会产生成对亮暗边，容易在道路和建筑轮廓形成伪变化。",
            "传感器噪声": "成像噪声和压缩伪影造成零散高差分像素，使小目标检测更困难。",
        },
        "conclusion": "D 仅反映表观差异，不能等同于真实语义变化；必须结合标注 Mask、空间结构和 Caption 进行分析。",
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="任务1：随机样本展示与伪变化因素分析")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    analyze(args.data_root, args.split, args.sample_count, args.seed)


if __name__ == "__main__":
    main()
