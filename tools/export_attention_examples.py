"""用 v13 + 修复后的热力图管线重新导出 results/attention/*.png。

可复现：python tools/export_attention_examples.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.inference import load_trained_model, predict_pair
from visualization.visualization_utils import attention_heatmap, overlay_mask

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAMPLES = [
    "test_002131",
    "test_000004",
    "test_001110",
    "test_000371",
    "test_000654",
    "test_001500",
]


def main():
    model, vocab, config, device = load_trained_model(
        ROOT / "checkpoints" / "improved_v13_best.pth"
    )
    data_root = ROOT / "LEVIR-MCI-dataset"
    image_root = data_root / "images" / "test"
    out_dir = ROOT / "results" / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)

    caption_map = {
        r["filename"].replace(".png", ""): r for r in
        json.loads((data_root / "LevirCCcaptions.json").read_text(encoding="utf-8"))["images"]
    }

    rows = []
    for name in SAMPLES:
        filename = f"{name}.png"
        image1 = Image.open(image_root / "A" / filename).convert("RGB")
        image2 = Image.open(image_root / "B" / filename).convert("RGB")
        label = np.asarray(Image.open(image_root / "label" / filename).convert("L"))
        gt = label >= 64  # multiclass：0 未变化 / 128 道路 / 255 建筑
        result = predict_pair(model, vocab, config, device, image1, image2)
        if result["attention"] is None:
            raise RuntimeError(f"{name}: checkpoint 未输出 attention")
        heat = attention_heatmap(image2, result["attention"])
        Image.fromarray((heat * 255).astype(np.uint8)).save(out_dir / f"attention_{name}.png")
        rows.append((name, image1, image2, heat, gt))
        print(name, "attention grid:", result["attention"].shape, "gt_frac: %.4f" % gt.mean())

    fig, axes = plt.subplots(len(rows), 4, figsize=(13.5, 3.2 * len(rows)), dpi=110)
    titles = ["T1", "T2", "Attention heatmap (1/8, 32×32)", "GT change overlay"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=11)
    for r, (name, image1, image2, heat, gt) in enumerate(rows):
        panels = [
            np.asarray(image1.resize((256, 256)), dtype=np.float32) / 255.0,
            np.asarray(image2.resize((256, 256)), dtype=np.float32) / 255.0,
            heat,
            overlay_mask(image2, gt, alpha=0.45),
        ]
        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel)
            axes[r, c].axis("off")
        axes[r, 0].set_title(f"{name} · T1", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_examples.png", bbox_inches="tight")
    print("saved:", out_dir / "attention_examples.png")


if __name__ == "__main__":
    main()
