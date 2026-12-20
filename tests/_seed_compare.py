"""种子方差检验：同一套配置、不同 seed 的两次独立训练，逐样本配对 bootstrap。

用途：给出「同架构同数据、只换随机种子」时的真实波动范围，
用于判断消融表中各项增益是否显著大于种子噪声。
"""
import json
import sys

import numpy as np

TAGS = sys.argv[1:3] if len(sys.argv) > 2 else ["improved_v13", "improved_v13_s123_s123"]
BASE_TAG, OTHER_TAG = TAGS[0], TAGS[1]
rng = np.random.default_rng(42)


def load(tag):
    rows = json.load(open(f"results/predictions_{tag}.json", encoding="utf-8"))
    return {r["sample_id"]: r for r in rows}


a, b = load(BASE_TAG), load(OTHER_TAG)
keys = sorted(set(a) & set(b))
print(f"配对样本数 {len(keys)}  ({BASE_TAG} vs {OTHER_TAG})")


def bootstrap(diff, n=5000):
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


out = {
    "base": BASE_TAG,
    "other": OTHER_TAG,
    "samples": len(keys),
    "bootstrap": {"n": 5000, "seed": 42, "ci": "percentile 2.5/97.5"},
    "note": "Δ 定义为「base − other」的逐样本均值；用于估计仅更换随机种子带来的波动范围。",
    "metrics": {},
}

print(f"\n{'指标':8s}{'base':>9s}{'other':>9s}{'Δ':>9s}  95% CI")
for key in ["iou", "f1", "precision", "recall", "bleu1", "bleu4"]:
    x = np.array([a[k][key] for k in keys], dtype=float)
    y = np.array([b[k][key] for k in keys], dtype=float)
    d = x - y
    lo, hi = bootstrap(d)
    win = int((x > y + 1e-9).sum())
    loss = int((x < y - 1e-9).sum())
    sig = (lo > 0) or (hi < 0)
    out["metrics"][key] = {
        "mean_base": float(x.mean()),
        "mean_other": float(y.mean()),
        "delta": float(d.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "wins": win,
        "losses": loss,
        "win_rate": round(win / (win + loss) * 100, 1) if win + loss else 0.0,
        "significant": bool(sig),
    }
    print(
        f"{key:8s}{x.mean():9.4f}{y.mean():9.4f}{d.mean():+9.4f}  "
        f"[{lo:+.4f}, {hi:+.4f}]  {'显著' if sig else '不显著'}  胜 {win} / 负 {loss}"
    )

for name in ["improved_v13", "improved_v13_s123_s123"]:
    m = json.load(open(f"results/metrics_{name}.json", encoding="utf-8"))
    print(
        f"\n{name:26s} IoU {m['iou']:.4f}  F1 {m['f1']:.4f}  "
        f"B4 {m['bleu4']:.4f}  CIDEr {m.get('cider', float('nan')):.4f}  ep{m['epoch']}"
    )

json.dump(out, open("results/stats_seed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n已写入 results/stats_seed.json")
