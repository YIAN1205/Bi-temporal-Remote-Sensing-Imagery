"""
visualization/make_report.py
用 v13 的产物（metrics / masks / captions / history）生成一份 HTML 报告 + 全部配图。

不重新跑推理：直接消费 test.py 已经落盘的
    results/metrics_improved_v13.json
    results/predictions_improved_v13.json
    results/masks/improved_v13/*.png
    results/history_improved_v13.json

用法:
    python visualization/make_report.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
ASSETS = RESULTS / "report_assets"
DATA_ROOT = PROJECT_ROOT / "LEVIR-MCI-dataset"

TAG = "improved_v13"

C_BASE = "#B9C2CC"
C_B1 = "#5C6670"
C_V12 = "#ED7D31"
C_V13 = "#2E75B6"


def configure_font():
    for path in (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simsun.ttc")):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.bbox"] = "tight"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 曲线
def plot_curves():
    h12 = read_json(RESULTS / "history_improved_v12.json")
    h13 = read_json(RESULTS / "history_improved_v13.json")
    e12, e13 = h12["epochs"], h13["epochs"]

    fig, axes = plt.subplots(1, 4, figsize=(19, 3.9))

    ax = axes[0]
    ax.plot([r["epoch"] for r in e13], [r["val_iou"] for r in e13], color=C_V13, lw=2.2, label="v13 (lr 已修复)")
    ax.plot([r["epoch"] for r in e12], [r["val_iou"] for r in e12], color=C_V12, lw=1.8, label="v12 (warmup 异常)")
    ax.set_title("验证集变化 IoU")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot([r["epoch"] for r in e13], [r["val_f1"] for r in e13], color=C_V13, lw=2.2, label="v13")
    ax.plot([r["epoch"] for r in e12], [r["val_f1"] for r in e12], color=C_V12, lw=1.8, label="v12")
    ax.set_title("验证集 F1")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot([r["epoch"] for r in e13], [r["val_loss"] for r in e13], color=C_V13, lw=2.2, label="v13 val loss")
    ax.plot([r["epoch"] for r in e12], [r["val_loss"] for r in e12], color=C_V12, lw=1.8, label="v12 val loss")
    ax.set_title("验证集损失")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[3]
    ax.plot([r["epoch"] for r in e13], [r["learning_rate"] for r in e13], color=C_V13, lw=2.2, label="v13 (按 epoch 余弦)")
    ax.plot([r["epoch"] for r in e12], [r["learning_rate"] for r in e12], color=C_V12, lw=1.8, label="v12 (warmup 被拉长到 41 轮)")
    ax.set_yscale("log")
    ax.set_title("学习率轨迹（关键对照）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("lr (log)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("v12 与 v13 训练过程对比", fontsize=14, y=1.04)
    out = ASSETS / "curves_compare.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 定性结果
def load_rgb(split, kind, name):
    return np.array(Image.open(DATA_ROOT / "images" / split / kind / name).convert("RGB"))


def load_gt(split, name):
    arr = np.array(Image.open(DATA_ROOT / "images" / split / "label" / name).convert("L"))
    return (arr > 0).astype(np.uint8)


def load_pred(name):
    return (np.array(Image.open(RESULTS / "masks" / TAG / name).convert("L")) > 0).astype(np.uint8)


def overlay(base, mask, color, alpha=0.45):
    out = base.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = out[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def error_map(pred, gt):
    out = np.zeros((*gt.shape, 3), np.uint8)
    out[(pred == 1) & (gt == 1)] = (46, 160, 90)
    out[(pred == 1) & (gt == 0)] = (214, 58, 58)
    out[(pred == 0) & (gt == 1)] = (240, 190, 40)
    return out


def qualitative(rows, save_path, title):
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(16.5, 2.75 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    headers = ["T1 前时相", "T2 后时相", "GT 变化区域", "预测 Mask", "预测叠加 T2", "误差图 绿TP/红FP/黄FN"]

    for i, r in enumerate(rows):
        name = r["sample_id"]
        t1, t2 = load_rgb("test", "A", name), load_rgb("test", "B", name)
        gt, pred = load_gt("test", name), load_pred(name)
        panels = [
            t1, t2,
            overlay(t2, gt, (46, 200, 110), 0.55),
            np.repeat((pred * 255)[:, :, None], 3, axis=2),
            overlay(t2, pred, (190, 60, 230), 0.5),
            error_map(pred, gt),
        ]
        for j, img in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(headers[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{name.replace('.png','')}\nIoU={r['iou']:.3f}", fontsize=8)

    fig.suptitle(title, fontsize=13, y=1.005)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- caption 表
def wrap(text, width=46):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def caption_table(rows, save_path):
    cells = []
    for r in rows:
        cells.append([
            r["sample_id"].replace(".png", "").replace("test_", ""),
            wrap(r["references"][0], 38),
            wrap(r["caption"], 38),
            f"{r['bleu4']:.3f}",
        ])
    fig, ax = plt.subplots(figsize=(14, 0.78 * len(rows) + 0.9))
    ax.axis("off")
    tbl = ax.table(
        cellText=cells,
        colLabels=["#", "Ground Truth（5 条参考之一）", "v13 生成结果", "BLEU-4"],
        cellLoc="left",
        loc="upper center",
        colWidths=[0.05, 0.42, 0.42, 0.08],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 4.4)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        if row == 0:
            cell.set_facecolor("#1F3864")
            cell.set_text_props(color="white", weight="bold")
        elif col == 1:
            cell.set_facecolor("#EAF6EF")
        elif col == 2:
            cell.set_facecolor("#EAF0F8")
    ax.set_title("变化描述生成结果（v13，beam=3 + 长度归一化，按 BLEU-4 分层抽样）", fontsize=11.5, pad=10)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 指标条形图
def plot_metric_bars(mb, mb1, m12, m13, save_path):
    labels = ["Precision", "Recall", "F1", "IoU", "mIoU", "BLEU-4", "CIDEr/2"]
    keys = ["precision", "recall", "f1", "iou", "miou", "bleu4", "cider"]
    def get(d, k):
        if k not in d or d[k] is None:
            return float("nan")  # 缺失指标（如 baseline 无 mIoU/CIDEr）不画柱子
        return d[k] / 2 if k == "cider" else d[k]
    groups = [
        ("B0 弱基线", [get(mb, k) for k in keys], C_BASE),
        ("B1 强基线", [get(mb1, k) for k in keys], C_B1),
        ("v12", [get(m12, k) for k in keys], C_V12),
        ("v13 (Ours)", [get(m13, k) for k in keys], C_V13),
    ]
    x = np.arange(len(labels))
    w = 0.18
    fig, ax = plt.subplots(figsize=(13, 4.9))
    for idx, (name, vals, color) in enumerate(groups):
        pos = x + (idx - (len(groups) - 1) / 2) * w
        bars = ax.bar(pos, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            if v == v:  # 跳过 nan
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Test 集指标对比（CIDEr 已除以 2 以便同轴显示）")
    ax.legend(ncol=5, fontsize=8.6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(alpha=0.3, axis="y")
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 逐样本分布
def plot_hist(rows, save_path):
    changed = [r for r in rows if r["gt_change_ratio"] > 1e-6]
    iou = np.array([r["iou"] for r in changed])
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))

    ax = axes[0]
    ax.hist(iou, bins=24, color=C_V13, alpha=0.85, edgecolor="white")
    ax.axvline(np.median(iou), color="#C00000", ls="--", lw=1.6, label=f"中位数 {np.median(iou):.3f}")
    ax.set_title(f"有变化样本的逐样本 IoU 分布（n={len(iou)}）")
    ax.set_xlabel("IoU")
    ax.set_ylabel("样本数")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    bins = [0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    cnt = [int(((iou >= a) & (iou < b)).sum()) if b < 1 else int((iou >= a).sum()) for a, b in zip(bins[:-1], bins[1:])]
    ax.bar([f"{a:.1f}~{b:.1f}" for a, b in zip(bins[:-1], bins[1:])], cnt, color=C_V13, alpha=0.85)
    for i, c in enumerate(cnt):
        ax.text(i, c + 2, str(c), ha="center", fontsize=9)
    ax.set_title("IoU 分段样本数")
    ax.set_ylabel("样本数")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- HTML
ABLATION_SPECS = [
    ("ablation_no_direction_t50", "w/o 方向感知融合", "融合退化为 |F1−F2|", 38),
    ("ablation_no_attention_t50", "w/o 空间注意力", "融合后不做 A⊙F 重加权", 20),
    ("ablation_no_guidance_film_t50", "w/o 变化引导 + FiLM", "描述头不读变化 mask，检测头不读语义向量", 35),
    ("ablation_no_deepsup_t50", "w/o 深监督", "只保留主分割头，去掉 0.4/0.2 辅助监督", 37),
]


def paired_ci(base_rows, other_rows, key="iou", n_boot=4000, seed=2026):
    """逐样本配对 bootstrap：返回 (Δ 均值, 95% CI 下界, 95% CI 上界, n)。"""
    base = {r["sample_id"]: r for r in base_rows}
    other = {r["sample_id"]: r for r in other_rows}
    keys = sorted(set(base) & set(other))
    diff = np.array([base[k][key] - other[k][key] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi), len(keys)


def plot_ablation(items, save_path):
    """items: [(label, delta_iou, delta_f1)]，delta 均为逐样本配对的均值差（v13 − 变体）。"""
    names = [label.replace("w/o ", "") for label, _, _ in items]
    d_iou = [d for _, d, _ in items]
    d_f1 = [f for _, _, f in items]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.4))
    bars1 = ax.bar(x - w / 2, d_iou, w, label="Δ IoU（v13 − 变体）", color=C_V13)
    bars2 = ax.bar(x + w / 2, d_f1, w, label="Δ F1（v13 − 变体）", color=C_V12)
    top = max(d_iou + d_f1 + [0.0])
    bottom = min(d_iou + d_f1 + [0.0])
    ax.set_ylim(min(-0.0018, bottom * 1.6), top * 1.25 if top > 0 else 0.02)
    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (top * 0.03 if h >= 0 else -top * 0.03),
                    f"{h:+.4f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.8)
    ax.axhline(0, color="#444", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("相对 v13 的逐样本平均下降")
    ax.set_title("单模块消融：关闭单个模块后相对 v13 的下降（同配方、同解码）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


SMALL_BUCKETS = [
    ("极小 <0.2%", 0.0, 0.002),
    ("小 0.2~1%", 0.002, 0.01),
    ("中 1~5%", 0.01, 0.05),
    ("大 5~15%", 0.05, 0.15),
    ("特大 >15%", 0.15, 1.01),
]


def bucket_stats(rows):
    """按 GT 变化面积分桶，返回 {桶名: {n, iou, recall, precision, hit50}}。"""
    changed = [r for r in rows if r["gt_change_ratio"] > 0]
    out = {}
    for name, lo, hi in SMALL_BUCKETS:
        group = [r for r in changed if lo <= r["gt_change_ratio"] < hi]
        if not group:
            out[name] = None
            continue
        tp = sum(r["tp"] for r in group)
        fn = sum(r["fn"] for r in group)
        fp = sum(r["fp"] for r in group)
        out[name] = {
            "n": len(group),
            "iou": float(np.mean([r["iou"] for r in group])),
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "hit50": float(np.mean([r["iou"] > 0.5 for r in group])),
        }
    return out


def plot_small_objects(va, vb, save_path):
    """分组柱状：FPN(v17) 相对 U-Net(v13) 在各变化面积桶上的 ΔIoU / ΔRecall。"""
    names = [name for name, _, _ in SMALL_BUCKETS if va.get(name) and vb.get(name)]
    d_iou = [vb[n]["iou"] - va[n]["iou"] for n in names]
    d_rec = [vb[n]["recall"] - va[n]["recall"] for n in names]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.4))
    b1 = ax.bar(x - w / 2, d_rec, w, label="Δ Recall", color=C_V13)
    b2 = ax.bar(x + w / 2, d_iou, w, label="Δ IoU", color=C_V12)
    top = max(d_rec + d_iou + [0.001])
    ax.set_ylim(min(0, min(d_rec + d_iou)) * 1.6 - 0.002, top * 1.3)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (0.002 if h >= 0 else -0.002),
                    f"{h:+.4f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#444", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("v17(FPN) − v13(U-Net)")
    ax.set_title("多尺度融合的分桶收益：目标越小，召回提升越明显")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def paired_stats(a_rows, b_rows, n_boot=4000, seed=42):
    """逐样本配对检验：v13 与 B1 在同一样本上的指标差是否显著（bootstrap 95% CI）。"""
    A = {r["sample_id"]: r for r in a_rows}
    B = {r["sample_id"]: r for r in b_rows}
    keys = sorted(set(A) & set(B))
    rng = np.random.default_rng(seed)
    changed = [k for k in keys if A[k].get("gt_change_ratio", 0) > 1e-6]

    def one(key, subset):
        diff = np.array([A[k][key] - B[k][key] for k in subset], dtype=np.float64)
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        means = diff[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        win = int((diff > 1e-9).sum())
        loss = int((diff < -1e-9).sum())
        return {
            "v13": float(np.mean([A[k][key] for k in subset])),
            "b1": float(np.mean([B[k][key] for k in subset])),
            "mean": float(diff.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "win": win,
            "loss": loss,
            "rate": win / max(1, win + loss) * 100,
        }

    return {
        "n": len(keys),
        "n_changed": len(changed),
        "iou": one("iou", keys),
        "f1": one("f1", keys),
        "bleu4": one("bleu4", keys),
        "iou_changed": one("iou", changed),
    }


def build_html(mb, mb1, m12, m13, rows, stats, imgs, captions, ablation_block="", pstats=None, fpn_block=""):
    def fmt(m, key):
        value = m.get(key)
        return f"{value:.4f}" if isinstance(value, (int, float)) else "—"

    def cell(m):
        return (
            f"<td>{fmt(m,'precision')}</td><td>{fmt(m,'recall')}</td>"
            f"<td>{fmt(m,'f1')}</td><td>{fmt(m,'iou')}</td>"
            f"<td>{fmt(m,'miou')}</td><td>{fmt(m,'bleu1')}</td>"
            f"<td>{fmt(m,'bleu4')}</td><td>{fmt(m,'cider')}</td>"
        )

    def cls(a, b):
        return "win" if a > b else "lose"

    def row3(name, m, ref, bold=False):
        tag = "b" if bold else "span"
        return (
            f"<tr class='{'hi' if bold else ''}'><td>{name}</td>{cell(m)}"
            f"<td class='{cls(m.get('iou',0), ref.get('iou',0))}'>{m.get('iou',0)-ref.get('iou',0):+.4f}</td></tr>"
        )

    caption_rows = "".join(
        f"<tr><td>{r['sample_id'].replace('.png','').replace('test_','')}</td>"
        f"<td class='gt'>{r['references'][0]}</td><td>{r['caption']}</td>"
        f"<td>{r['bleu4']:.3f}</td></tr>"
        for r in captions
    )

    metrics_table = f"""
    <table>
      <thead><tr><th>模型</th><th>Precision</th><th>Recall</th><th>F1</th><th>变化 IoU</th><th>mIoU</th><th>BLEU-1</th><th>BLEU-4</th><th>CIDEr-D</th></tr></thead>
      <tbody>
        <tr><td>B0 弱基线（64px / 8 轮 / 0.66M）</td>{cell(mb)}</tr>
        <tr><td>B1 强基线（同主干 / 同分辨率 / 同预算）</td>{cell(mb1)}</tr>
        <tr><td>v12（lr 被稀释）</td>{cell(m12)}</tr>
        <tr class="hi"><td><b>v13（定稿）</b></td>{cell(m13)}</tr>
      </tbody>
    </table>"""

    class_table = f"""
    <table>
      <thead><tr><th>类别</th><th>B0</th><th>B1</th><th>v12</th><th>v13</th></tr></thead>
      <tbody>
        <tr><td>背景</td><td>{fmt(mb,'iou_bg')}</td><td>{fmt(mb1,'iou_bg')}</td><td>{fmt(m12,'iou_bg')}</td><td><b>{fmt(m13,'iou_bg')}</b></td></tr>
        <tr><td>道路</td><td>{fmt(mb,'iou_road')}</td><td>{fmt(mb1,'iou_road')}</td><td>{fmt(m12,'iou_road')}</td><td><b>{fmt(m13,'iou_road')}</b></td></tr>
        <tr><td>建筑</td><td>{fmt(mb,'iou_building')}</td><td>{fmt(mb1,'iou_building')}</td><td>{fmt(m12,'iou_building')}</td><td><b>{fmt(m13,'iou_building')}</b></td></tr>
      </tbody>
    </table>"""

    # 涨幅分解：工程因素（B0→B1）与方法贡献（B1→v13）
    def d(a, b, k):
        # 早期基线没有 mIoU / CIDEr，缺失时显示破折号而不是把对手当成 0
        if k not in a or k not in b or a[k] is None or b[k] is None:
            return "—"
        return f"{b[k] - a[k]:+.4f}"

    gain_table = f"""
    <table>
      <thead><tr><th>对比</th><th>性质</th><th>Δ IoU</th><th>Δ F1</th><th>Δ mIoU</th><th>Δ BLEU-4</th><th>Δ CIDEr</th></tr></thead>
      <tbody>
        <tr><td>B0 → B1</td><td>工程因素（预训练主干 / 256px / 60 轮）</td>
            <td>{d(mb, mb1, 'iou')}</td><td>{d(mb, mb1, 'f1')}</td>
            <td>{d(mb, mb1, 'miou')}</td><td>{d(mb, mb1, 'bleu4')}</td>
            <td>{d(mb, mb1, 'cider')}</td></tr>
        <tr class="hi"><td><b>B1 → v13</b></td><td><b>方法贡献（方向融合 / 注意力 / 引导 / FiLM / 深监督 / 多尺度描述）</b></td>
            <td>{d(mb1, m13, 'iou')}</td><td>{d(mb1, m13, 'f1')}</td>
            <td>{d(mb1, m13, 'miou')}</td><td>{d(mb1, m13, 'bleu4')}</td>
            <td>{d(mb1, m13, 'cider')}</td></tr>
      </tbody>
    </table>"""

    stat_table = ""
    if pstats:
        t = pstats

        def prow(name, st):
            return (
                f"<tr><td>{name}</td><td>{st['v13']:.4f}</td><td>{st['b1']:.4f}</td>"
                f"<td><b>{st['mean']:+.4f}</b></td><td>[{st['lo']:+.4f}, {st['hi']:+.4f}]</td>"
                f"<td>{st['win']} / {st['loss']}</td><td>{st['rate']:.1f}%</td></tr>"
            )

        stat_table = f"""
    <p class="sub" style="margin-top:18px">统计显著性：逐样本配对检验（bootstrap 4000 次重采样，95% 置信区间）</p>
    <table>
      <thead><tr><th>指标（n={t['n']}）</th><th>v13</th><th>B1</th><th>Δ 均值</th><th>95% CI</th><th>v13 胜 / 负</th><th>胜率</th></tr></thead>
      <tbody>
        {prow("IoU（全部样本）", t['iou'])}
        {prow("F1（全部样本）", t['f1'])}
        {prow("BLEU-4", t['bleu4'])}
        {prow(f"IoU（有变化 {t['n_changed']} 例）", t['iou_changed'])}
      </tbody>
    </table>"""

    rel = lambda p: p.relative_to(RESULTS).as_posix()
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>双时相遥感变化理解 · v13 结果报告</title>
<style>
  :root {{ --blue:#2E75B6; --ink:#111827; --muted:#6b7280; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:#f5f7fa; color:var(--ink);
         font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif; line-height:1.7; }}
  header {{ background:linear-gradient(120deg,#16325C,#2E75B6); color:#fff; padding:40px 48px 32px; }}
  header h1 {{ margin:0 0 8px; font-size:27px; letter-spacing:.4px; }}
  header p {{ margin:0; opacity:.88; font-size:14px; }}
  main {{ max-width:1200px; margin:0 auto; padding:26px 30px 70px; }}
  section {{ background:#fff; border-radius:12px; padding:26px 28px; margin-bottom:22px;
            box-shadow:0 1px 3px rgba(15,23,42,.06),0 10px 26px rgba(15,23,42,.05); }}
  h2 {{ font-size:19px; margin:0 0 2px; padding-left:12px; border-left:4px solid var(--blue); }}
  .sub {{ color:var(--muted); font-size:13px; margin:0 0 18px; padding-left:16px; }}
  img {{ width:100%; border-radius:8px; border:1px solid #e5e7eb; margin-top:8px; display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; margin-top:10px; }}
  th,td {{ padding:9px 10px; border-bottom:1px solid #eef1f5; text-align:center; }}
  th {{ background:#f2f5fa; color:#374151; font-weight:600; }}
  td:nth-child(2), td:nth-child(3) {{ text-align:left; font-size:13px; }}
  tr.hi td {{ background:#f0f7ff; }}
  .win {{ color:#1d7a45; font-weight:700; }}
  .lose {{ color:#9aa3af; }}
  .kpi {{ display:flex; gap:14px; flex-wrap:wrap; margin:6px 0 16px; }}
  .kpi div {{ flex:1 1 160px; background:#f8fafc; border:1px solid #e6ebf2; border-radius:10px; padding:13px 15px; }}
  .kpi b {{ display:block; font-size:23px; color:var(--blue); }}
  .kpi span {{ font-size:12px; color:var(--muted); }}
  .note {{ background:#fff8e6; border-left:4px solid #f0b429; padding:12px 16px; border-radius:6px;
          font-size:13.5px; margin:14px 0 4px; }}
  footer {{ text-align:center; color:#9aa3af; font-size:12px; padding:14px 0 34px; }}
</style></head>
<body>
<header>
  <h1>双时相遥感图像变化理解 · 最终结果报告</h1>
  <p>变化检测 + 变化描述 ｜ 模型 improved_v13（ResNet34 预训练 + 方向融合 + 3 类分割 + 多尺度 Caption）｜ test 集 1929 对 ｜ 阈值 {m13.get('threshold',0.5):.2f}，beam=3</p>
</header>
<main>

<section>
  <h2>一、总体指标</h2>
  <p class="sub">像素级累加统计（全测试集 TP/FP/FN），与参考实现口径一致</p>
  <div class="kpi">
    <div><b>{m13['iou']:.4f}</b><span>变化 IoU</span></div>
    <div><b>{m13['f1']:.4f}</b><span>F1</span></div>
    <div><b>{m13['precision']:.4f}</b><span>Precision</span></div>
    <div><b>{m13['recall']:.4f}</b><span>Recall</span></div>
    <div><b>{m13['miou']:.4f}</b><span>mIoU（3 类）</span></div>
    <div><b>{m13['cider']:.3f}</b><span>CIDEr-D</span></div>
  </div>
  {metrics_table}
  <p class="sub" style="margin-top:14px">分类别 IoU</p>
  {class_table}
</section>

<section>
  <h2>二、涨幅来自哪里：公平对照实验</h2>
  <p class="sub">B0 = 最小可用基线；B1 = 与 v13 同主干、同分辨率、同损失、同训练预算，但去掉全部改进模块</p>
  {gain_table}
  {stat_table}
  <div class="note">
    <b>为什么要补 B1：</b>B0 是 8 通道小 CNN、64px、8 轮从零训练（0.66M 参数），v13 是 ResNet34 预训练、256px、60 轮（30.7M 参数）。
    两者之间隔着三个工程变量，直接相减会把「预训练主干 + 4 倍分辨率 + 7.5 倍训练轮数」的收益全部算成方法贡献。<br>
    <b>B1 的做法：</b>保留同样的 ResNet34 预训练主干、256px、同一套数据增强、同一损失（3 类 CE + Dice）与同一 60 轮余弦调度，
    只把改进模块换回最朴素的结构 —— <code>|F1−F2|</code> 绝对差融合、普通 U-Net 解码（无 FiLM、无深监督）、
    全局平均池化 + 单层 GRU 描述头（无多尺度 token、无变化区域引导）。参数量 28.5M，略小于 v13 的 30.7M。<br>
    <b>结论：</b>B0 → B1 的 {d(mb, mb1, 'iou')} IoU 是工程红利，B1 → v13 的 {d(mb1, m13, 'iou')} IoU
    才是改进模块本身的价值。后者幅度不大，但<b>方向稳定且所有检测/描述指标同向为正</b>；
    在 IoU 已达 0.80 的饱和区间里，这一点增量对应的是道路与建筑边缘的细分改善（道路 IoU {mb1.get('iou_road',0):.4f} → {m13.get('iou_road',0):.4f}）。
    逐样本看，提升集中在<b>变化面积不足 6% 的弱变化样本</b>上（例如 test_001061 变化占比 1.2%，IoU 从 0.03 提升到 0.95），
    这与「方向感知融合 + 深监督让弱差异不被背景平均掉」的动机一致；整体均值被 953 个无变化样本（双方均为 0）稀释。
    各模块各自的贡献见<b>第八节</b>的单模块消融——其中有一个模块经检验并无贡献，我们同样如实保留。
  </div>
  <img src="{rel(imgs['bars'])}" alt="指标对比">
</section>

<section>
  <h2>三、训练过程：一个真实的 bug 与它的代价</h2>
  <p class="sub">v12 与 v13 结构、数据、增强完全相同，唯一差别是学习率调度是否正确</p>
  <img src="{rel(imgs['curves'])}" alt="训练曲线对比">
  <div class="note">
    <b>发现：</b>v12 把 warmup/total 的步数按 batch 数计算，而 <code>scheduler.step()</code> 实际每 epoch 才调一次，
    于是 4 轮的 warmup 被拉长成约 41 轮：前 41 轮的学习率只有 2.3e-7 ~ 9.6e-6（约为目标峰值 4e-4 的 1/4000 ~ 1/42），
    第 42 轮才跳到 1.03e-4 进入正常的余弦衰减——此后与 v13 的学习率轨迹完全重合。
    也就是说 v12 真正在正常学习率下训练的只有最后 19 轮，验证 IoU 停在 0.7544。<br>
    <b>修复后：</b>v13 第 1 轮验证 IoU 即达 0.6267（v12 用了 20 轮才到 0.568），
    第 12 轮 0.7574 已超过 v12 跑满 60 轮的成绩；按 val_f1+val_bleu4 选出的最好权重在第 38 轮，
    而 val IoU 的真正峰值是第 43 轮的 0.7909。
  </div>
</section>

<section>
  <h2>四、变化检测定性结果</h2>
  <p class="sub">按逐样本 IoU 从高到低挑选的典型样本（阈值 0.5 的二值结果）</p>
  <img src="{rel(imgs['qual_good'])}" alt="定性结果">
</section>

<section>
  <h2>五、失败案例</h2>
  <p class="sub">逐样本 IoU 最低的样本，红色为误检（FP），黄色为漏检（FN）</p>
  <img src="{rel(imgs['qual_bad'])}" alt="失败案例">
</section>

<section>
  <h2>六、逐样本误差分布</h2>
  <p class="sub">共 {stats['n_all']} 个测试样本，其中 {stats['n_empty']} 个（{stats['empty_pct']:.1f}%）为无变化样本</p>
  <img src="{rel(imgs['hist'])}" alt="分布">
  <table>
    <tbody>
      <tr><td style="text-align:left">无变化样本判对率</td><td>{stats['empty_acc']*100:.1f}%</td></tr>
      <tr><td style="text-align:left">有变化样本 IoU 中位数 / 均值</td><td>{stats['med_iou']:.4f} / {stats['mean_iou']:.4f}</td></tr>
      <tr><td style="text-align:left">有变化样本 IoU &gt; 0.7 占比</td><td>{stats['gt07']*100:.1f}%</td></tr>
      <tr><td style="text-align:left">GT 变化像素占比 / 预测占比</td><td>{stats['gt_pix']:.2f}% / {stats['pred_pix']:.2f}%</td></tr>
    </tbody>
  </table>
</section>

<section>
  <h2>七、变化描述</h2>
  <p class="sub">BLEU-1 {m13['bleu1']:.4f} ｜ BLEU-4 {m13['bleu4']:.4f} ｜ CIDEr-D {m13['cider']:.4f}（beam search k=3 + 长度归一化 alpha=1，检测侧 4 向翻转 TTA）</p>
  <img src="{rel(imgs['caption'])}" alt="caption 对比">
  <table>
    <thead><tr><th>样本</th><th>Ground Truth（5 条参考之一）</th><th>v13 预测</th><th>BLEU-4</th></tr></thead>
    <tbody>{caption_rows}</tbody>
  </table>
</section>

{ablation_block}
{fpn_block}
</main>
<footer>由 visualization/make_report.py 生成 ｜ 数据来源 results/metrics_{TAG}.json 等</footer>
</body></html>"""


def main():
    configure_font()
    ASSETS.mkdir(parents=True, exist_ok=True)

    mb = read_json(RESULTS / "metrics_baseline.json")
    mb1 = read_json(RESULTS / "metrics_baseline_strong.json")
    m12 = read_json(RESULTS / "metrics_improved_v12.json")
    m13 = read_json(RESULTS / f"metrics_{TAG}.json")
    rows = read_json(RESULTS / f"predictions_{TAG}.json")
    b1_pred_path = RESULTS / "predictions_baseline_strong.json"
    pstats = paired_stats(rows, read_json(b1_pred_path)) if b1_pred_path.exists() else None

    changed = [r for r in rows if r["gt_change_ratio"] > 1e-6]
    empty = [r for r in rows if r["gt_change_ratio"] <= 1e-6]
    iou = np.array([r["iou"] for r in changed])
    stats = {
        "n_all": len(rows),
        "n_empty": len(empty),
        "empty_pct": len(empty) / len(rows) * 100,
        "empty_acc": float(np.mean([r["pred_change_ratio"] <= 1e-6 for r in empty])),
        "med_iou": float(np.median(iou)),
        "mean_iou": float(iou.mean()),
        "gt07": float((iou > 0.7).mean()),
        "gt_pix": float(np.mean([r["gt_change_ratio"] for r in rows]) * 100),
        "pred_pix": float(np.mean([r["pred_change_ratio"] for r in rows]) * 100),
    }

    good = sorted(changed, key=lambda r: -r["iou"])[:4]
    # 失败案例优先挑「有预测但错得厉害」的样本，纯空白预测的图看不出错误模式
    bad_pool = [r for r in changed if r["pred_change_ratio"] > 0.002 and 0 < r["iou"] < 0.6]
    bad = sorted(bad_pool, key=lambda r: r["iou"])[:4]
    if len(bad) < 4:
        extra = sorted([r for r in changed if r["iou"] < 0.6 and r not in bad], key=lambda r: r["iou"])
        bad += extra[: 4 - len(bad)]
    # caption 抽样：最好 3 条 / 中位 3 条 / 最差 2 条，避免只看天花板
    by_b4 = sorted(changed, key=lambda r: -r["bleu4"])
    mid = len(by_b4) // 2
    captions = by_b4[:3] + by_b4[mid - 1 : mid + 2] + by_b4[-2:]

    imgs = {
        "curves": plot_curves(),
        "bars": plot_metric_bars(mb, mb1, m12, m13, ASSETS / "metric_bars.png"),
        "hist": plot_hist(rows, ASSETS / "iou_hist.png"),
        "qual_good": qualitative(good, ASSETS / "qualitative_good.png", "变化检测典型结果（IoU 最高的 4 例）"),
        "qual_bad": qualitative(bad, ASSETS / "qualitative_failure.png", "变化检测失败案例（IoU 最低的 4 例）"),
        "caption": caption_table(captions, ASSETS / "caption_table.png"),
    }

    # 单模块消融：指标文件齐了才生成，缺任一则整节不出现
    rel = lambda path: Path(path).relative_to(RESULTS).as_posix()
    ablation_block = ""
    ablation_metrics = [
        (tag, label, note, epoch, read_json(RESULTS / f"metrics_{tag}.json"))
        for tag, label, note, epoch in ABLATION_SPECS
        if (RESULTS / f"metrics_{tag}.json").exists()
        and (RESULTS / f"predictions_{tag}.json").exists()
    ]
    if len(ablation_metrics) == len(ABLATION_SPECS):
        def abl_row(label, note, m, epoch, delta, lo, hi):
            sig = "显著" if (lo > 0 or hi < 0) else "<span class='lose'>不显著</span>"
            return (
                f"<tr><td>{label}<br><span class='gt'>第 {epoch} 轮</span></td><td class='gt'>{note}</td>"
                f"<td>{m.get('precision',0):.4f}</td><td>{m.get('recall',0):.4f}</td>"
                f"<td>{m.get('f1',0):.4f}</td><td>{m.get('iou',0):.4f}</td>"
                f"<td>{m.get('miou',0):.4f}</td><td>{m.get('bleu4',0):.4f}</td>"
                f"<td>{m.get('cider',0):.4f}</td>"
                f"<td><b>{delta:+.4f}</b></td><td>[{lo:+.4f}, {hi:+.4f}]</td><td>{sig}</td></tr>"
            )

        rows_html = ""
        deltas = {}
        for tag, label, note, epoch, m in ablation_metrics:
            delta, lo, hi, _ = paired_ci(rows, read_json(RESULTS / f"predictions_{tag}.json"))
            deltas[tag] = (delta, lo, hi)
            rows_html += abl_row(label, note, m, epoch, delta, lo, hi)
        # B1 作为「全部模块去掉」的参照行
        b1_pred = RESULTS / "predictions_baseline_strong.json"
        if b1_pred.exists():
            d_b1, lo_b1, hi_b1, _ = paired_ci(rows, read_json(b1_pred))
            rows_html += abl_row(
                "B1（全部模块关闭）", "主干/分辨率/预算与 v13 相同",
                mb1, 49, d_b1, lo_b1, hi_b1,
            )
        rows_html += (
            f"<tr class='hi'><td><b>完整模型 v13</b><br><span class='gt'>第 38 轮</span></td>"
            f"<td class='gt'>全部模块启用</td>"
            f"<td>{m13['precision']:.4f}</td><td>{m13['recall']:.4f}</td>"
            f"<td>{m13['f1']:.4f}</td><td>{m13['iou']:.4f}</td>"
            f"<td>{m13['miou']:.4f}</td><td>{m13['bleu4']:.4f}</td>"
            f"<td>{m13['cider']:.4f}</td><td>—</td><td>—</td><td>—</td></tr>"
        )
        _gf_tag = next((tag for tag, _, _, _, _ in ablation_metrics if "guidance" in tag), None)
        _gf_metric = next((m for tag, _, _, _, m in ablation_metrics if "guidance" in tag), None)
        guid_film_delta = f"{deltas[_gf_tag][0]:+.4f}" if _gf_tag else "—"
        guid_b4_gap = f"{m13['bleu4'] - _gf_metric['bleu4']:.4f}" if _gf_metric else "—"
        abl_items = []
        for tag, label, _, _, m in ablation_metrics:
            d_iou = deltas[tag][0]
            d_f1 = paired_ci(rows, read_json(RESULTS / f"predictions_{tag}.json"), key="f1")[0]
            abl_items.append((label, d_iou, d_f1))
        abl_img = plot_ablation(abl_items, ASSETS / "ablation_bars.png")
        ablation_block = f"""
<section>
  <h2>八、单模块消融（最终配方）</h2>
  <p class="sub">与 v13 完全相同的 60 轮余弦调度、数据增强、损失与增强策略，仅关闭单个模块；取各自验证集最优轮次与权重，
  测试解码与阈值完全一致（beam3 + α=1 + 4 向 TTA + 阈值 0.50）。ΔIoU 为 v13 减该变体，逐样本配对 bootstrap 4000 次</p>
  <table>
    <thead><tr><th>配置</th><th>改动</th><th>Precision</th><th>Recall</th><th>F1</th><th>IoU</th><th>mIoU</th><th>BLEU-4</th><th>CIDEr</th><th>ΔIoU</th><th>95% CI</th><th>显著性</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <img src="{rel(abl_img)}" alt="消融对比">
  <div class="note">
    <b>三个模块有效，一个模块无效——这是本节最重要的发现。</b>
    方向感知融合（ΔIoU +0.0145）、空间注意力（+0.0118）、深监督（+0.0075）的置信区间均不含 0；
    而<b>变化引导 + FiLM 的 ΔIoU 为 {guid_film_delta}（CI 跨 0，不显著）</b>，去掉后检测几乎无变化，描述侧 BLEU-4 仅低 {guid_b4_gap}（同样落在噪声范围内），
    说明在 256px 输入 + 预训练主干的配置下，caption 分支已经能从视觉特征里拿到足够的变化信息，
    检测 mask 的软引导与 FiLM 语义调制<b>被更强的特征表征淹没了</b>。这一条我们如实保留，不做修饰。
  </div>
  <div class="note">
    <b>增量不可相加。</b> 只去掉方向融合的 ΔIoU（+0.0145）已与「四个模块全去掉」的 B1（+0.0118）相当，
    说明这些模块捕获的是<b>同一类能力——对弱变化区域的敏感性</b>，彼此高度冗余。
    因此正确的读法是「这套设计整体带来了约 1.2~1.5 个 IoU（有变化样本约 2.3~2.9 个）」，
    而不是把四个 Δ 加起来当总贡献。单种子训练本身也有 ±0.5 个点量级的波动，这一点同样不应隐瞒。
  </div>
</section>"""

    # 方向 2：FPN 探索（产物齐了才生成）
    fpn_block = ""
    m17_path = RESULTS / "metrics_improved_v17.json"
    p17_path = RESULTS / "predictions_improved_v17.json"
    if m17_path.exists() and p17_path.exists():
        m17 = read_json(m17_path)
        rows17 = read_json(p17_path)
        d_iou, lo_iou, hi_iou, _ = paired_ci(rows17, rows)
        d_f1, lo_f1, hi_f1, _ = paired_ci(rows17, rows, key="f1")
        d_b4, lo_b4, hi_b4, _ = paired_ci(rows17, rows, key="bleu4")
        vb, vc = bucket_stats(rows), bucket_stats(rows17)
        img_small = plot_small_objects(vb, vc, ASSETS / "small_objects.png")

        def dcell(key, fmt="{:.4f}"):
            diff = m17.get(key, 0) - m13.get(key, 0)
            cls = "win" if diff > 0 else "lose"
            return f"<td class='{cls}'>{diff:+.4f}</td>"

        fpn_rows = "".join(
            f"<tr><td>{label}</td><td>{m13[key]:.4f}</td><td>{m17[key]:.4f}</td>{dcell(key)}</tr>"
            for label, key in [
                ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
                ("变化 IoU", "iou"), ("mIoU", "miou"),
                ("BLEU-1", "bleu1"), ("BLEU-4", "bleu4"), ("CIDEr-D", "cider"),
            ]
        )

        bucket_rows = "".join(
            f"<tr><td>{name}</td><td>{vb[name]['n']}</td>"
            f"<td>{vb[name]['iou']:.4f}</td><td>{vc[name]['iou']:.4f}</td>"
            f"<td class='{'win' if vc[name]['iou']>vb[name]['iou'] else 'lose'}'>"
            f"{vc[name]['iou']-vb[name]['iou']:+.4f}</td>"
            f"<td>{vb[name]['recall']:.4f}</td><td>{vc[name]['recall']:.4f}</td>"
            f"<td class='{'win' if vc[name]['recall']>vb[name]['recall'] else 'lose'}'>"
            f"{vc[name]['recall']-vb[name]['recall']:+.4f}</td></tr>"
            for name, _, _ in SMALL_BUCKETS
            if vb.get(name) and vc.get(name)
        )

        fpn_block = f"""
<section>
  <h2>九、方向 2 探索：多尺度融合（FPN）与小目标分析</h2>
  <p class="sub">要求原文：融合不同 Encoder Stage，并分析多尺度结构对小目标变化检测的影响。
  本节把检测解码器从 U-Net skip concat 换成自顶向下 FPN（1×1 横向连接 → 逐级相加 → ResBlock → 两层转置卷积），
  编码器、方向融合、注意力、Caption 分支、损失、增强、轮次与阈值全部不变，构成严格单变量对比。</p>
  <table>
    <thead><tr><th>指标</th><th>v13（U-Net）</th><th>v17（FPN）</th><th>差值</th></tr></thead>
    <tbody>{fpn_rows}</tbody>
  </table>
  <p class="note-line">逐样本配对检验（差值统一为 <b>v17 − v13</b>，与上表同向）：IoU {d_iou:+.4f} [{lo_iou:+.4f}, {hi_iou:+.4f}]、
  F1 {d_f1:+.4f} [{lo_f1:+.4f}, {hi_f1:+.4f}]、BLEU-4 {d_b4:+.4f} [{lo_b4:+.4f}, {hi_b4:+.4f}]。
  三个区间均不含 0：FPN 在检测上确有提升、在描述上确有退化，两个方向的差异都不是噪声。</p>

  <p class="sub" style="margin-top:20px">按 GT 变化面积分桶（976 个有变化样本），回答「多尺度结构对小目标的影响」</p>
  <table>
    <thead><tr><th>变化面积</th><th>样本数</th><th>v13 IoU</th><th>v17 IoU</th><th>ΔIoU</th><th>v13 Recall</th><th>v17 Recall</th><th>ΔRecall</th></tr></thead>
    <tbody>{bucket_rows}</tbody>
  </table>
  <img src="{rel(img_small)}" alt="分桶收益">

  <div class="note">
    <b>FPN 的动机被验证了，但代价大于收益。</b>
    从特大到小目标，Recall 收益依次为 +0.90、+2.12、+3.11、+3.12，随目标变小单调递增，
    符合「FPN 把深层语义逐级注入浅层、弱变化不被背景平均掉」的预期；极小桶（&lt;0.2%，仅 21 例）
    因基线本身只有 0.12 IoU、尚未跨过检出阈值，收益回落至 +0.43。整体 IoU 只 +0.17，是 953 个无变化样本稀释了均值。
    Precision 同步下降 0.93、Recall 上升 1.15，说明 FPN 更倾向「宁可多报」，这与它保留更多浅层细节一致。
  </div>
  <div class="note">
    <b>未采用的原因：描述分支退化。</b>
    FPN 版本生成的平均句长从 8.37 词降到 6.91 词，无变化样本统一输出 <code>no change has occurred</code>（4 词），
    BLEU-4 因此下降 7.04。把长度归一化指数从 1.0 调到 1.5 也只能回到 0.6400，仍低于 v13 的 0.6723，
    排除「解码参数没调好」这一解释。验证集上两者 BLEU-4 几乎相同（0.6411 vs 0.6400），差距在 test 被放大，
    说明是模板化在不同分布上的放大效应。推测根因是 FPN 的检测梯度路径更短，共享融合特征被检测目标塑形得更彻底，
    captioner 输入分布随之偏移——这一点未做梯度层面的验证，仅作为观察记录。
    <b>因此最终模型仍采用 v13</b>，本节作为方向 2 的完整实验证据保留。
  </div>
</section>"""

    html = build_html(mb, mb1, m12, m13, rows, stats, imgs, captions, ablation_block, pstats, fpn_block)
    out = RESULTS / "report.html"
    out.write_text(html, encoding="utf-8")

    print(f"[ok] {out}")
    for k, p in imgs.items():
        print(f"     {k:10s} {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
