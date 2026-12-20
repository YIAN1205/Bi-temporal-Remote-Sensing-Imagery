"""比较 v13 与 B1 的逐样本差异：配对 bootstrap + 胜负计数，判断 +1.3 IoU 是否真实。"""
import json
import numpy as np

rng = np.random.default_rng(42)


def load(tag):
    rows = json.load(open(f"results/predictions_{tag}.json", encoding="utf-8"))
    return {r["sample_id"]: r for r in rows}


a = load("improved_v13")
b = load("baseline_strong")
keys = sorted(set(a) & set(b))
print("配对样本数", len(keys))

iou_a = np.array([a[k]["iou"] for k in keys])
iou_b = np.array([b[k]["iou"] for k in keys])
f1_a = np.array([a[k]["f1"] for k in keys])
f1_b = np.array([b[k]["f1"] for k in keys])
b4_a = np.array([a[k]["bleu4"] for k in keys])
b4_b = np.array([b[k]["bleu4"] for k in keys])

print("\n[逐样本均值]")
print("  IoU  v13 %.4f  B1 %.4f  Δ %+.4f" % (iou_a.mean(), iou_b.mean(), iou_a.mean() - iou_b.mean()))
print("  F1   v13 %.4f  B1 %.4f  Δ %+.4f" % (f1_a.mean(), f1_b.mean(), f1_a.mean() - f1_b.mean()))
print("  B4   v13 %.4f  B1 %.4f  Δ %+.4f" % (b4_a.mean(), b4_b.mean(), b4_a.mean() - b4_b.mean()))

print("\n[胜负计数]")
for name, x, y in [("IoU", iou_a, iou_b), ("F1", f1_a, f1_b), ("BLEU-4", b4_a, b4_b)]:
    win = int((x > y + 1e-9).sum())
    loss = int((x < y - 1e-9).sum())
    tie = len(x) - win - loss
    print(f"  {name:7s} v13 胜 {win:4d} / 负 {loss:4d} / 平 {tie:4d}   胜率 {win/(win+loss)*100:.1f}%")


def bootstrap(diff, n=5000):
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]), means


print("\n[配对 bootstrap 95% CI]")
for name, x, y in [("IoU", iou_a, iou_b), ("F1", f1_a, f1_b), ("BLEU-4", b4_a, b4_b)]:
    diff = x - y
    (lo, hi), means = bootstrap(diff)
    p = float((means <= 0).mean())
    print(f"  {name:7s} Δ均值 {diff.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  P(Δ<=0)={p:.4f}")

# 只看有变化样本（无变化样本会稀释差异：两边都接近 1）
changed = [k for k in keys if a[k]["gt_change_ratio"] > 1e-6]
empty = [k for k in keys if a[k]["gt_change_ratio"] <= 1e-6]
print(f"\n[子集] 有变化 {len(changed)} / 无变化 {len(empty)}")
for name, subset in [("有变化样本", changed), ("无变化样本", empty)]:
    x = np.array([a[k]["iou"] for k in subset])
    y = np.array([b[k]["iou"] for k in subset])
    diff = x - y
    (lo, hi), means = bootstrap(diff)
    print(f"  {name} IoU  v13 {x.mean():.4f}  B1 {y.mean():.4f}  Δ {diff.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")

# 差异最大的样本：看提升集中在什么情况
delta = iou_a - iou_b
order = np.argsort(-delta)
print("\n[v13 提升最大的 5 例]")
for i in order[:5]:
    k = keys[i]
    print(f"  {k}  ΔIoU {delta[i]:+.3f}  变化占比 {a[k]['gt_change_ratio']:.3f}  面积差 {a[k]['pred_change_ratio']-b[k]['pred_change_ratio']:+.3f}")
print("[v13 落后最多的 3 例]")
for i in order[-3:]:
    k = keys[i]
    print(f"  {k}  ΔIoU {delta[i]:+.3f}  变化占比 {a[k]['gt_change_ratio']:.3f}")
