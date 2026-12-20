import json
import statistics as st

s = json.load(open("results/stats_seed.json", encoding="utf-8"))
for key, value in s["metrics"].items():
    print(
        f"{key:9s} delta={value['delta']:+.4f} "
        f"CI[{value['ci_low']:+.4f},{value['ci_high']:+.4f}] sig={value['significant']} "
        f"win/loss={value['wins']}/{value['losses']}"
    )
print("changed subset:", s.get("changed_subset"))
print()

for tag in ("improved_v13", "improved_v13_s123_s123"):
    rows = json.load(open(f"results/predictions_{tag}.json", encoding="utf-8"))
    lens = [len(r["caption"].split()) for r in rows]
    no_change = sum(
        1
        for r in rows
        if "no change" in r["caption"].lower() or "same as before" in r["caption"].lower()
    )
    print(
        f"{tag:26s} len_mean={st.mean(lens):.2f} len_median={st.median(lens)} "
        f"no_change_template={no_change} ({no_change / len(rows) * 100:.1f}%)"
    )

for tag in ("improved_v13", "improved_v13_s123"):
    path = f"results/history_{tag}.json"
    try:
        h = json.load(open(path, encoding="utf-8"))["epochs"]
    except FileNotFoundError:
        continue
    best = max(h, key=lambda r: r["val_iou"])
    print(
        f"{tag:20s} epochs={len(h)} best_val_iou={best['val_iou']:.4f}@{best['epoch']} "
        f"final_train={h[-1]['train_loss']:.3f} final_val={h[-1]['val_loss']:.3f} "
        f"val_bleu4_end={h[-1]['val_bleu4']:.4f}"
    )

sweep = json.load(open("results/threshold_sweep_improved_v13_s123.json", encoding="utf-8"))
rows = sweep if isinstance(sweep, list) else sweep.get("sweep", [])
rows = sorted(rows, key=lambda r: -r["iou"])[:3]
print("s123 阈值扫描前 3:", [(round(r["threshold"], 2), round(r["iou"], 4)) for r in rows])
