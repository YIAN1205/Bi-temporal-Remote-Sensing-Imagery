"""v13 与四组单模块消融的逐样本配对检验（bootstrap 置信区间 + 胜负计数）。"""
import json

import numpy as np

rng = np.random.default_rng(2026)

VARIANTS = [
    ("ablation_no_direction_t50", "w/o 方向感知融合"),
    ("ablation_no_attention_t50", "w/o 空间注意力"),
    ("ablation_no_guidance_film_t50", "w/o 变化引导+FiLM"),
    ("ablation_no_deepsup_t50", "w/o 深监督"),
    ("baseline_strong", "B1 全模块基线"),
]


def load(tag):
    return {r["sample_id"]: r for r in json.load(open(f"results/predictions_{tag}.json", encoding="utf-8"))}


base = load("improved_v13")


def bootstrap(diff, n=5000):
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]), means


v13_iou = np.array([base[k]["iou"] for k in sorted(base)])
print("v13 全部样本 IoU 均值 %.4f" % v13_iou.mean())
print()
header = f"{'变体':<20}{'n':>6}{'IoU':>9}{'ΔIoU':>9}{'95% CI':>22}{'胜/负':>12}{'ΔB4':>9}{'ΔB1':>9}"
print(header)
print("-" * len(header))

for tag, label in VARIANTS:
    try:
        cur = load(tag)
    except FileNotFoundError:
        print(f"{label:<20}  (缺少 {tag})")
        continue
    keys = sorted(set(base) & set(cur))
    a = np.array([base[k]["iou"] for k in keys])
    b = np.array([cur[k]["iou"] for k in keys])
    b4a = np.array([base[k]["bleu4"] for k in keys])
    b4b = np.array([cur[k]["bleu4"] for k in keys])
    b1a = np.array([base[k]["bleu1"] for k in keys])
    b1b = np.array([cur[k]["bleu1"] for k in keys])

    diff = a - b
    (lo, hi), _ = bootstrap(diff)
    win = int((diff > 1e-9).sum())
    loss = int((diff < -1e-9).sum())
    sig = "是" if lo > 0 or hi < 0 else "否"
    print(
        f"{label:<20}{len(keys):>6}{b.mean():>9.4f}{diff.mean():>+9.4f}"
        f"{'[' + format(lo, '+.4f') + ', ' + format(hi, '+.4f') + ']':>22}"
        f"{f'{win}/{loss}':>12}{b4a.mean() - b4b.mean():>+9.4f}{b1a.mean() - b1b.mean():>+9.4f}"
        f"   显著:{sig}"
    )

# 有变化子集：差异不被 953 个无变化样本稀释
print()
print("[仅统计有变化样本 IoU]")
changed = [k for k in base if base[k]["gt_change_ratio"] > 1e-6]
print(f"有变化样本 {len(changed)} 例")
for tag, label in VARIANTS:
    try:
        cur = load(tag)
    except FileNotFoundError:
        continue
    keys = [k for k in changed if k in cur]
    a = np.array([base[k]["iou"] for k in keys])
    b = np.array([cur[k]["iou"] for k in keys])
    diff = a - b
    (lo, hi), _ = bootstrap(diff)
    print(f"  {label:<20} v13 {a.mean():.4f}  该变体 {b.mean():.4f}  Δ {diff.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")
