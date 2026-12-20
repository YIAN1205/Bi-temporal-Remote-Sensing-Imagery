# -*- coding: utf-8 -*-
"""生成 Editorial 风格的 8 页课程汇报 SVG（1280×720），字号沿用 v2 汇报的尺度。

字号体系（与 v2 一致）：标题 36 / 栏目标题 24 / 主表 22 / 正文 20 / 次级 18 / 注释 16 / 标签 15；
展示型数字单独一档（116 / 62 / 44），封面标题 56、引语 30/28。
"""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent.parent
PROJ = ROOT / "projects" / "levir_mci_editorial_ppt169_20261217"
OUT = PROJ / "svg_output"

# ------------------------------------------------------------------ design tokens
PAPER = "#F7F4EE"
INK = "#14161A"
BODY = "#3A3F44"
MUTED = "#75787C"
HAIR = "#D8D2C7"
ACCENT = "#C2402B"
DARK_PAPER = "#F7F4EE"
DARK_MUTED = "#A39E95"
DARK_HAIR = "#33373D"

SANS = "Microsoft YaHei"
SERIF = "Noto Serif SC"

# ------------------------------------------------------------------ type scale (v2)
T_LABEL = 15   # kickers / footer / table column headers
T_FINE = 16    # captions / footnotes / small notes
T_SMALL = 18   # checklists / dense table rows / secondary lines
T_BODY = 20    # ledger body / spec values
T_LEAD = 22    # header lede / main table rows
T_HEAD = 24    # row & section headings
T_TITLE = 36   # page title
T_COVER = 56   # cover title


def esc(s):
    return escape(s, {'"': "&quot;"})


def T(x, y, s, size, fill, font="sans", weight=None, anchor=None, ls=None, raw=False):
    attrs = [f'x="{x}"', f'y="{y}"', f'font-size="{size}"', f'fill="{fill}"']
    if font == "serif":
        attrs.insert(0, f'font-family="{SERIF}"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if anchor:
        attrs.append(f'text-anchor="{anchor}"')
    if ls is not None:
        attrs.append(f'letter-spacing="{ls}"')
    body = s if raw else esc(s)
    return f'<text {" ".join(attrs)}>{body}</text>'


def P(x, y, lines, size, fill, lh, font="sans", weight=None, ls=None, raw=False):
    """同一段落的多行文字：合并为一个 <text> + 若干 <tspan dy>，行距 lh。"""
    attrs = [f'x="{x}"', f'y="{y}"', f'font-size="{size}"', f'fill="{fill}"']
    if font == "serif":
        attrs.insert(0, f'font-family="{SERIF}"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if ls is not None:
        attrs.append(f'letter-spacing="{ls}"')
    conv = (lambda s: s) if raw else esc
    first, rest = lines[0], lines[1:]
    tsp = "".join(f'<tspan x="{x}" dy="{lh}">{conv(s)}</tspan>' for s in rest)
    return f'<text {" ".join(attrs)}>{conv(first)}{tsp}</text>'


def G(gid, x, y, w, h, body, indent="  "):
    inner = "\n".join(indent + "  " + line for line in body.strip().splitlines())
    return f'{indent}<g id="{gid}" data-pptx-bounds="{x} {y} {w} {h}">\n{inner}\n{indent}</g>'


def LINE(x1, y1, x2, y2, color=HAIR, width=1, gid=None, role=None):
    extra = ""
    if gid:
        extra += f' id="{gid}"'
    if role:
        extra += f' data-pptx-role="{role}"'
    return f'<line{extra} x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'


def page(role, bg, parts):
    body = "\n".join("  " + p.replace("\n", "\n  ") for p in parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720" '
        f'lang="zh-CN" font-family="{SANS}" data-pptx-page-role="{role}">\n'
        f'  <rect id="bg" data-pptx-role="background" x="0" y="0" width="1280" height="720" fill="{bg}"/>\n'
        f"{body}\n</svg>\n"
    )


def header(kicker, title, lede):
    return G(
        "header", 64, 34, 1152, 108,
        "\n".join([
            T(64, 56, kicker, T_LABEL, MUTED, ls=2),
            T(64, 98, title, T_TITLE, INK, font="serif", weight="bold"),
            T(64, 132, lede, T_LEAD, BODY),
        ]),
    )


def footer(left, num):
    return G(
        "footer", 64, 676, 1152, 26,
        "\n".join([
            T(64, 694, left, T_LABEL, MUTED),
            T(1216, 694, num, T_LABEL, MUTED, anchor="end"),
        ]),
    )


# =========================================================================== 01 cover
def p01():
    parts = []
    parts.append(G(
        "cover-kicker", 64, 40, 1152, 34,
        "\n".join([
            T(64, 64, "计算机视觉课程汇报　／　LEVIR-MCI 双时相遥感变化理解", T_FINE, DARK_MUTED, ls=1.5),
            T(1216, 64, "2026.12", T_FINE, "#7E7A73", anchor="end", ls=1.5),
        ]),
    ))
    title = T(
        64, 190,
        "同一片地，两次成像"
        '<tspan x="64" dy="74">变了哪里，变成了什么</tspan>',
        T_COVER, DARK_PAPER, font="serif", weight="bold", raw=True,
    )
    parts.append(G("cover-title", 64, 122, 780, 170, title))
    lede = (
        '<text x="64" y="340" font-size="24" fill="#C9C3B9">平均仅 '
        '<tspan fill="#C2402B" font-weight="bold">6.0%</tspan>'
        " 的像素在变化，却决定了整句描述的语义</text>"
    )
    parts.append(G("cover-lede", 64, 318, 800, 36, lede))
    parts.append(G(
        "cover-question", 64, 496, 760, 130,
        "\n".join([
            T(64, 522, "核心研究问题", T_LABEL, "#8E8A84", ls=2.5),
            P(64, 566, ["不使用官方完整模型作基线：自建模型能否以 1/3 参数、", "60 轮预算，逼近官方 88M / 150 轮的结果？"], T_BODY, "#E4DFD6", 34),
        ]),
    ))
    parts.append(G(
        "cover-stat", 864, 84, 352, 160,
        "\n".join([
            T(864, 196, "6.0%", 116, ACCENT, font="serif", weight="bold"),
            T(868, 230, "变化像素占比 · 样本 test_000063", T_FINE, DARK_MUTED),
        ]),
    ))
    parts.append(G(
        "cover-diptych", 864, 276, 352, 236,
        "\n".join([
            '<image href="../images/t1_000063.png" x="864" y="280" width="164" height="164" preserveAspectRatio="xMidYMid meet"/>',
            '<image href="../images/t2_000063.png" x="1048" y="280" width="164" height="164" preserveAspectRatio="xMidYMid meet"/>',
            T(864, 470, "T1 · 早期", T_FINE, DARK_MUTED),
            T(1048, 470, "T2 · 后期", T_FINE, DARK_MUTED),
            T(864, 502, "新增 3 栋建筑与周边绿化", T_SMALL, "#C9C3B9"),
        ]),
    ))
    parts.append(G(
        "cover-meta", 64, 650, 1152, 34,
        "\n".join([
            T(64, 674, "姓名 · 学号　／　2026 年 12 月", T_LABEL, "#7E7A73"),
            T(1216, 674, "01 / 08", T_LABEL, "#7E7A73", anchor="end"),
        ]),
    ))
    return page("cover", INK, parts)


# =========================================================================== 02 baseline
def p02():
    parts = [header(
        "02 / BASELINE",
        "B1：对齐工程条件的公平基线",
        "与 v13 共用 ResNet34、256px 输入、60 轮预算与同一份数据，使差距只归因于方法模块",
    )]
    parts.append(LINE(64, 148, 1216, 148, gid="header-rule", role="decoration"))

    rows = [
        ("01", "双时相影像输入",
         "256 × 256 × 3 RGB；LEVIR-MCI 测试集 1,929 对；",
         "T1 与 T2 共享同一空间坐标。"),
        ("02", "共享权重 Siamese 编码器",
         "ResNet34 × 2（ImageNet 预训练），输出 1/4 – 1/32",
         "四级特征，两时相不交换、不拼接。"),
        ("03", "绝对差分融合",
         "每个尺度只计算 |F1 − F2| 再经 3×3 卷积；",
         "不保留增减方向，也不做空间注意力重加权。"),
        ("04", "双任务解码",
         "U-Net Skip 解码输出 3 类掩码；最深层 GAP →",
         "单层 GRU，beam 3 生成描述。"),
    ]
    lines = []
    for i, (idx, name, d1, d2) in enumerate(rows):
        t = 172 + 120 * i
        lines.append(T(64, t + 48, idx, 34, ACCENT, font="serif", weight="bold"))
        lines.append(T(140, t + 42, name, T_HEAD, INK, weight="bold"))
        lines.append(P(140, t + 76, [d1, d2], T_BODY, BODY, 28))
        if i < 3:
            lines.append(LINE(64, t + 118, 724, t + 118))
    parts.append(G("stages", 64, 164, 660, 484, "\n".join(lines)))

    facts = []
    facts.append(T(780, 236, "28.5M", 62, INK, font="serif", weight="bold"))
    facts.append(T(782, 266, "参数量 · 双分支合计", T_FINE, MUTED))
    facts.append(LINE(780, 288, 1216, 288))
    specs = [
        ("主干", "ResNet34 · ImageNet 预训练"),
        ("输入", "256 × 256 · 3 通道 RGB"),
        ("预算", "60 轮余弦 · 最佳轮次 49"),
        ("损失", "3 类 CE [1,2,2] + Dice；描述 CE"),
    ]
    for j, (k, v) in enumerate(specs):
        y = 328 + 46 * j
        facts.append(T(780, y, k, T_FINE, MUTED, ls=1))
        facts.append(T(892, y, v, T_BODY, INK))
        facts.append(LINE(780, y + 16, 1216, y + 16))
    facts.append(P(
        780, 540,
        ['B1 已经拿到 <tspan fill="#C2402B" font-weight="bold">0.8046</tspan> IoU——它不是弱模型。',
         "改进要回答：到 0.8177 的 1.31 点从哪来。"],
        T_BODY, BODY, 30, raw=True,
    ))
    parts.append(G("baseline-facts", 780, 166, 436, 472, "\n".join(facts)))

    parts.append(LINE(752, 172, 752, 640, gid="col-rule-2", role="decoration"))
    parts.append(footer(
        "StrongBaseline · models/baseline_strong.py ／ configs/baseline_strong.yaml", "02 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 03 limitation
def p03():
    parts = [header(
        "03 / LIMITATION",
        "B1 已经很强，瓶颈在这三处设计",
        "对齐主干、分辨率与训练预算后，剩余的 1.31 个 IoU 只能来自结构本身",
    )]
    parts.append(LINE(64, 148, 1216, 148, gid="header-rule", role="decoration"))

    items = [
        ("01", "|F1 − F2| 丢掉了方向",
         "增建与拆除在绝对差中同号。网络能感知「有差异」，",
         "却难分辨是「变成了什么」。"),
        ("02", "全局平均池化抹平 6% 的变化",
         "94% 的背景压过变化区域，描述头容易退化成",
         "「the scene is the same」这类模板句。"),
        ("03", "缺少中间尺度的深监督",
         "1/8 与 1/16 的弱变化在深层下采样中先被丢掉，",
         "只靠主输出头回传的梯度补不回来。"),
    ]
    lines = []
    for i, (idx, name, d1, d2) in enumerate(items):
        t = 170 + 156 * i
        lines.append(T(64, t + 48, idx, 40, ACCENT, font="serif", weight="bold"))
        lines.append(T(140, t + 38, name, T_HEAD, INK, weight="bold"))
        lines.append(P(140, t + 74, [d1, d2], T_BODY, BODY, 28))
        if i < 2:
            lines.append(LINE(64, t + 146, 710, t + 146))
    parts.append(G("limitations-list", 64, 166, 646, 474, "\n".join(lines)))

    stack = []
    stack.append(T(768, 192, "同一解码口径 · 变化 IoU", T_LABEL, MUTED, ls=1.5))
    stack.append(T(768, 264, "0.8046", 62, INK, font="serif", weight="bold"))
    stack.append(T(770, 292, "B1 · 公平基线", T_SMALL, MUTED))
    stack.append(T(768, 360, "+0.0131", 44, ACCENT, font="serif", weight="bold"))
    stack.append(T(1000, 356, "v13 − B1 · 全集 IoU", T_SMALL, MUTED))
    stack.append(T(768, 456, "0.8177", 62, INK, font="serif", weight="bold"))
    stack.append(T(770, 486, "Ours · v13 · 四项模块", T_SMALL, MUTED))
    stack.append(LINE(768, 514, 1216, 514))
    stack.append(P(
        768, 548,
        ['逐样本配对 ΔIoU <tspan fill="#C2402B" font-weight="bold">+0.0118</tspan>',
         "95% CI [+0.0079, +0.0159] · 胜率 69.6%",
         '<tspan fill="#75787C">有变化 976 例 ΔIoU +0.0233</tspan>'],
        T_SMALL, BODY, 26, raw=True,
    ))
    parts.append(G("iou-stack", 768, 166, 448, 450, "\n".join(stack)))

    parts.append(LINE(740, 172, 740, 640, gid="col-rule-3", role="decoration"))
    parts.append(footer(
        "IoU 为 test 全集 1,929 对累计 TP / FP / FN，阈值 0.50；B1 与 v13 同解码（beam 3 · α 1.0 · TTA）",
        "03 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 04 improvement
def p04():
    parts = [header(
        "04 / OUR IMPROVEMENT",
        "四处改动：保留方向、聚焦弱变化、补上监督",
        "v13 以 B1 为底只改四处。配对消融里三处有效，一处（引导 + FiLM）对检测没有显著增益",
    )]
    parts.append(LINE(64, 148, 1216, 148, gid="header-rule", role="decoration"))

    mods = [
        ("01", "方向感知融合",
         "拼接 F1、F2、有向差与绝对差，1×1 降维后 3×3 卷积；",
         "增建与拆除不再同号，融合特征显式保留方向。",
         "F = Conv₃ₓ₃([F1, F2, F2 − F1, |F2 − F1|])"),
        ("02", "残差空间注意力",
         "3×3 卷积生成单通道空间权重，残差直通放大变化区；",
         "避免纯乘性门控把弱特征一并压暗。",
         "F′ = F + A ⊙ F,   A = σ(Conv₃ₓ₃(F))"),
        ("03", "多尺度 Token + FiLM",
         "多尺度池化出 24 个 token 组成语义向量，",
         "FiLM 已接入检测头；引导未接通（mask_logits=None）。",
         "F_det′ = (1 + γ(s)) ⊙ F_det + β(s),  s = mean(tokens)"),
        ("04", "1/8 与 1/16 双路深监督",
         "训练期在 1/8 与 1/16 尺度加辅助分割头（0.4 / 0.2）；",
         "梯度更早回传浅层，推理时零额外开销。",
         "L = L_det + λ·L_cap + 0.4·L_1/8 + 0.2·L_1/16"),
    ]
    lines = []
    for i, (idx, name, d1, d2, formula) in enumerate(mods):
        t = 168 + 116 * i
        lines.append(T(64, t + 50, idx, 36, ACCENT, font="serif", weight="bold"))
        lines.append(T(140, t + 40, name, T_HEAD, INK, weight="bold"))
        lines.append(P(140, t + 72, [d1, d2], T_BODY, BODY, 26))
        lines.append(T(660, t + 66, formula, T_BODY, INK))
        if i < 3:
            lines.append(LINE(64, t + 114, 1216, t + 114))
    lines.append(LINE(64, 636, 1216, 636))
    parts.append(G("modules-ledger", 64, 166, 1152, 474, "\n".join(lines)))
    parts.append(LINE(648, 172, 648, 630, gid="col-rule-4", role="decoration"))
    parts.append(footer(
        "实现：models/fusion.py · captioner.py · detector.py · improved_v11.py ／ v13 30.7M 参数",
        "04 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 05 setup
def p05():
    parts = [header(
        "05 / EXPERIMENTAL SETUP",
        "除模块之外，一切条件都对齐",
        "B1、v13 与四组单模块消融共用同一份数据划分、损失、优化调度与解码配置",
    )]
    parts.append(LINE(64, 148, 1216, 148, gid="header-rule", role="decoration"))

    rows = [
        ("DATASET", "LEVIR-MCI · train 6,815 / val 1,333 / test 1,929",
         "256×256 输入 · 3 类掩码 · 词表 853 · 最大长度 30"),
        ("BACKBONE", "ResNet34（ImageNet 预训练，Siamese 共享）",
         "主干学习率缩放 0.3×，输出 1/4 – 1/32 四级特征"),
        ("LOSS", "检测 3 类 CE [1,2,2] + Dice；描述 CE",
         "忽略 PAD；多任务权重 λ = 1.0；v13 另加 0.4 / 0.2 深监督"),
        ("TRAINING", "60 轮余弦 · warmup 4 · bs 16 · AdamW 4e-4",
         "AMP；按验证集 F1 + BLEU-4 选最佳：B1@49 · v13@38"),
        ("EVALUATION", "阈值 0.50 · beam 3 · α 1.0 · 4 向翻转 TTA",
         "指标：P / R / F1 / IoU / mIoU · BLEU-1/4 · CIDEr-D"),
    ]
    lines = []
    for i, (k, v, sub) in enumerate(rows):
        t = 168 + 92 * i
        lines.append(T(64, t + 30, k, T_LABEL, MUTED, ls=1.5))
        lines.append(T(196, t + 30, v, T_LEAD, INK))
        lines.append(T(196, t + 62, sub, T_FINE, MUTED))
        if i < 4:
            lines.append(LINE(64, t + 84, 784, t + 84))
    parts.append(G("setup-ledger", 64, 166, 720, 474, "\n".join(lines)))

    right = []
    right.append(P(832, 216, ["唯一的变量，", "是被关掉的那一个模块。"], 30, INK, 42, font="serif", weight="bold"))
    right.append(P(832, 304, ["四组消融各自关闭：方向感知融合、", "空间注意力、FiLM、双路深监督；", "其余配置与 v13 逐项一致。"], T_SMALL, BODY, 26))
    right.append(LINE(832, 384, 1216, 384))
    checks = [
        "—　同一数据划分与种子 42 / 123",
        "—　同一数据增强与归一化",
        "—　同一 3 类掩码编码",
        "—　固定阈值 0.50，不用各自 val 最优",
        "—　配对 bootstrap 5,000 次",
    ]
    for j, c in enumerate(checks):
        right.append(T(832, 418 + 34 * j, c, T_SMALL, BODY))
    parts.append(G("controls", 832, 166, 384, 474, "\n".join(right)))

    parts.append(LINE(808, 172, 808, 640, gid="col-rule-5", role="decoration"))
    parts.append(footer(
        "配置：configs/baseline_strong.yaml · improved_v13.yaml · ablation_final_*.yaml", "05 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 06 results
def p06():
    parts = [header(
        "06 / RESULTS",
        "7 项指标 6 项领先，消融锁定三个有效模块",
        "Precision 让位是 Recall 换来的：同种子配对显著，换种子重训后检测侧优势仍成立",
    )]
    parts.append(LINE(64, 148, 1216, 148, gid="header-rule", role="decoration"))

    # ---------------- A  main table
    main = []
    main.append(T(
        64, 174,
        '<tspan fill="#C2402B" font-weight="bold">A</tspan> ／ 主结果 · test 1,929 对 · 同一解码 beam 3 + α 1.0 + 4 向翻转 TTA + 阈值 0.50',
        T_LABEL, MUTED, ls=0.5, raw=True,
    ))
    cols = [(64, "模型", None), (196, "配置", None), (520, "参数", "end"), (604, "P", "end"),
            (688, "R", "end"), (772, "F1", "end"), (864, "IoU", "end"), (956, "mIoU", "end"),
            (1068, "BLEU-4", "end"), (1204, "CIDEr", "end")]
    for x, label, anc in cols:
        main.append(T(x, 200, label, T_LABEL, MUTED, anchor=anc))
    main.append(LINE(64, 208, 1216, 208, INK))

    b1_vals = ["28.5M", ".9080", ".8760", ".8917", ".8046", ".8592", ".6587", "1.2558"]
    main.append(T(64, 236, "B1 公平基线", T_LEAD, INK))
    main.append(T(196, 236, "R34 · 256 · 60 轮", T_LEAD, BODY))
    for (x, _, anc), val in zip(cols[2:], b1_vals):
        main.append(T(x, 236, val, T_LEAD, BODY, anchor=anc))

    v13_vals = ["30.7M", ".9017", ".8977", ".8997", ".8177", ".8685", ".6723", "1.2970"]
    v13_bold = [False, True, True, True, True, True, True, True]
    main.append(T(64, 266, "Ours · v13", T_LEAD, INK, weight="bold"))
    main.append(T(196, 266, "+ 四模块", T_LEAD, ACCENT))
    for (x, _, anc), val, b in zip(cols[2:], v13_vals, v13_bold):
        main.append(T(x, 266, val, T_LEAD, INK, weight="bold" if b else None, anchor=anc))
    main.append(LINE(64, 278, 1216, 278, INK))
    main.append(T(
        64, 300,
        "全集 IoU +0.0131 ｜ 逐样本配对 ΔIoU +0.0118 [+0.0079, +0.0159]，胜率 69.6% ｜ 有变化 976 例 ΔIoU +0.0233",
        T_FINE, MUTED,
    ))
    parts.append(G("results-main", 64, 158, 1152, 150, "\n".join(main)))

    # ---------------- B  ablation
    abl = []
    abl.append(T(
        64, 328,
        '<tspan fill="#C2402B" font-weight="bold">B</tspan> ／ 消融 · 从 v13 逐一关闭单个模块（同预算 · 同阈值 0.50 · 同解码）',
        T_LABEL, MUTED, ls=0.5, raw=True,
    ))
    abl_head = [(64, "配置", None), (350, "IoU", "end"), (426, "BLEU-4", "end"),
                (520, "ΔIoU", "end"), (538, "95% CI", None), (716, "判定", None)]
    for x, label, anc in abl_head:
        abl.append(T(x, 356, label, T_LABEL, MUTED, anchor=anc))
    abl.append(LINE(64, 364, 768, 364, INK))

    abl_rows = [
        ("v13（参考）", ".8177", ".6723", "—", "—", "参考", "ref"),
        ("w/o 方向感知融合", ".8011", ".6726", "+0.0145", "[+0.0108, +0.0183]", "显著", "sig"),
        ("w/o 空间注意力", ".8036", ".6597", "+0.0118", "[+0.0084, +0.0153]", "显著", "sig"),
        ("w/o 深监督", ".8085", ".6706", "+0.0075", "[+0.0048, +0.0104]", "显著", "sig"),
        ("w/o FiLM（引导未接通）", ".8134", ".6636", "−0.0002", "[−0.0029, +0.0024]", "跨 0", "ns"),
    ]
    for k, (name, iou, b4, d, ci, verdict, kind) in enumerate(abl_rows):
        y = 392 + 28 * k
        if kind == "ref":
            c_main, c_sec, c_d, c_v = MUTED, MUTED, MUTED, MUTED
            w_d, w_v = None, None
        elif kind == "sig":
            c_main, c_sec, c_d, c_v = INK, BODY, ACCENT, ACCENT
            w_d, w_v = "bold", "bold"
        else:
            c_main, c_sec, c_d, c_v = MUTED, MUTED, MUTED, MUTED
            w_d, w_v = None, None
        abl.append(T(64, y, name, T_SMALL, c_main))
        abl.append(T(350, y, iou, T_SMALL, c_sec, anchor="end"))
        abl.append(T(426, y, b4, T_SMALL, c_sec, anchor="end"))
        abl.append(T(520, y, d, T_SMALL, c_d, weight=w_d, anchor="end"))
        abl.append(T(538, y, ci, T_SMALL, c_sec))
        abl.append(T(716, y, verdict, T_SMALL, c_v, weight=w_v))
    abl.append(P(64, 532, ["ΔIoU = v13 − 变体 的逐样本配对均值；95% CI 由 5,000 次 bootstrap 得到。",
                           "三处有效模块的 ΔIoU 约为 v13 自身跨种子 IoU 波动的 9–18 倍。"], T_FINE, MUTED, 22))
    parts.append(G("results-ablation", 64, 312, 704, 258, "\n".join(abl)))

    # ---------------- C  seed repeat
    seed = []
    seed.append(T(
        800, 328,
        '<tspan fill="#C2402B" font-weight="bold">C</tspan> ／ 重复训练 · seed 42 与 123（仅改随机种子）',
        T_LABEL, MUTED, ls=0.5, raw=True,
    ))
    seed.append(T(800, 356, "运行", T_LABEL, MUTED))
    seed.append(T(1086, 356, "IoU", T_LABEL, MUTED, anchor="end"))
    seed.append(T(1204, 356, "BLEU-4", T_LABEL, MUTED, anchor="end"))
    seed.append(LINE(800, 364, 1216, 364, INK))
    seed_rows = [
        ("v13 · seed 42", ".8177", ".6723", True),
        ("v13 · seed 123", ".8169", ".6608", False),
        ("B1 · seed 42", ".8046", ".6587", False),
        ("B1 · seed 123", ".8064", ".6603", False),
    ]
    for k, (name, iou, b4, strong) in enumerate(seed_rows):
        y = 392 + 28 * k
        c = INK if strong else BODY
        seed.append(T(800, y, name, T_SMALL, c, weight="bold" if strong else None))
        seed.append(T(1086, y, iou, T_SMALL, c, weight="bold" if strong else None, anchor="end"))
        seed.append(T(1204, y, b4, T_SMALL, c, weight="bold" if strong else None, anchor="end"))
    seed.append(LINE(800, 496, 1216, 496))
    seed.append(T(800, 524, "检测领先可复现，BLEU-4 与噪声同量级", T_SMALL, ACCENT, weight="bold"))
    seed.append(P(800, 552, ["跨种子差：IoU 0.08–0.18 点 · BLEU-4 1.15 点",
                             "同种子 ΔIoU s42 +0.0118 · s123 +0.0096",
                             "ΔBLEU-4 s42 +0.0136 · s123 +0.0006（跨 0）"], T_FINE, MUTED, 22))
    parts.append(G("results-seed", 800, 312, 416, 292, "\n".join(seed)))

    # ---------------- D  external ref
    ext = T(
        64, 628,
        "外部对照 CoDeRNet 官方（88M · 150 轮，未用其权重）：mIoU 达官方 98.9% ｜ "
        "BLEU-4 持平（差 0.39）｜ CIDEr 低 12.09",
        T_FINE, MUTED,
    )
    parts.append(G("results-external", 64, 610, 1152, 28, ext))

    parts.append(footer(
        "数据：results/metrics_baseline_strong.json · metrics_improved_v13.json · stats_paired.json · stats_seed_*.json",
        "06 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 07 system
def p07():
    parts = []
    copy = []
    copy.append(T(64, 62, "07 / VISUALIZATION SYSTEM", T_LABEL, MUTED, ls=1.5))
    copy.append(P(64, 108, ["权重直连的", "交互式推理系统"], T_TITLE, INK, 44, font="serif", weight="bold"))
    copy.append(P(64, 198, ["Streamlit 现场推理：切样本、", "传影像、改阈值，掩码、指标与", "热力图实时重算。"], T_SMALL, BODY, 26))
    copy.append(LINE(64, 274, 444, 274))
    copy.append(T(64, 302, "界面覆盖", T_LABEL, MUTED, ls=1.5))
    feats = [
        "①　T1 / T2 双时相影像",
        "②　GT 变化掩码",
        "③　预测掩码（阈值 0.50 可调）",
        "④　变化叠加与透明度",
        "⑤⑥　GT 描述 ／ 预测描述",
        "⑦　B1 与 v13 并排对比",
        "⑧　空间注意力热力图",
        "⑨　TP / FP / FN 误差图",
    ]
    copy.append(P(64, 334, feats, T_SMALL, INK, 30))
    copy.append(T(64, 576, "启动", T_LABEL, MUTED, ls=1.5))
    copy.append(T(64, 602, "python -m streamlit run visualization/app.py", T_FINE, INK))
    copy.append(T(64, 626, "支持 Previous / Next 与 Only failed 筛选", T_FINE, MUTED))
    parts.append(G("system-copy", 64, 40, 380, 598, "\n".join(copy)))

    plate = []
    plate.append('<image href="../images/system_output.png" x="448" y="152" width="768" height="471.5" preserveAspectRatio="xMidYMid meet"/>')
    plate.append(T(
        448, 650,
        "实际推理输出（局部）：Predicted Mask · Overlay · TP/FP/FN · Spatial Attention ｜ 权重直载",
        T_FINE, MUTED,
    ))
    parts.append(G("system-plate", 448, 150, 768, 512, "\n".join(plate)))

    parts.append(footer(
        "权重：checkpoints/improved_v13_best.pth · checkpoints/baseline_strong_best.pth", "07 / 08",
    ))
    return page("content", PAPER, parts)


# =========================================================================== 08 findings (dark)
def p08():
    parts = []
    thesis = []
    thesis.append(T(64, 62, "08 / FINDINGS", T_LABEL, DARK_MUTED, ls=2))
    thesis.append(T(64, 186, "有效的不是", 46, DARK_PAPER, font="serif", weight="bold"))
    thesis.append(T(64, 242, "四个模块之和", 46, DARK_PAPER, font="serif", weight="bold"))
    thesis.append(P(64, 296, ["方向融合、空间注意力与深监督各自显著；", "引导 + FiLM 对检测无增益，如实保留。", "消融的真正价值，是画清能力边界。"], T_SMALL, "#C9C3B9", 26))
    thesis.append(LINE(64, 400, 432, 400, DARK_HAIR))
    thesis.append(T(64, 434, "一句话", T_LABEL, DARK_MUTED, ls=2.5))
    thesis.append(P(64, 482, ['可归因的 <tspan fill="#C2402B" font-weight="bold">1.31 点</tspan>', "比堆叠模块更值钱。"], 28, DARK_PAPER, 40, font="serif", weight="bold", raw=True))
    parts.append(G("findings-thesis", 64, 44, 392, 530, "\n".join(thesis)))

    ledger = []
    items = [
        ("01", "什么有效",
         ["方向 +1.45、注意力 +1.18、深监督 +0.75，CI 均不含 0；",
          "去掉方向几乎丢掉全部净增益；长度归一 +7.29，TTA +0.85。"]),
        ("02", "什么没有达到预期",
         ["引导 + FiLM：ΔIoU −0.02，CI 跨 0（仅 BLEU-4 +0.88 有益）。",
          "FPN：IoU +0.17 但 BLEU-4 −7.04；单尺度 GRU 0.6487 < 0.6723。"]),
        ("03", "为什么",
         ["三个有效模块都在放大弱变化响应，功能重叠，增量不可相加。",
          "引导失效有实现原因：v13 建 token 时 mask_logits=None；",
          "FPN 掉 BLEU 仍只是观察推测，未做梯度层面的验证。"]),
        ("04", "能力边界",
         ["仅两个种子：IoU 差 0.08 点，BLEU-4 差 1.15 点，描述侧同噪声量级。",
          "CIDEr 仍落后官方 12.09；30.7M 参数仅官方 1/3，容量差距难补。"]),
    ]
    for k, (num, head, bodies) in enumerate(items):
        top = 120 + 130 * k
        ledger.append(LINE(496, top, 1216, top, DARK_HAIR))
        ledger.append(T(496, top + 36, num, 20, ACCENT, font="serif", weight="bold"))
        ledger.append(T(552, top + 34, head, T_HEAD, DARK_PAPER, weight="bold"))
        ledger.append(P(552, top + 64, bodies, T_SMALL, "#B9B4AC", 26))
    ledger.append(LINE(496, 640, 1216, 640, DARK_HAIR))
    parts.append(G("findings-ledger", 496, 118, 720, 524, "\n".join(ledger)))

    parts.append(G(
        "footer", 64, 676, 1152, 26,
        "\n".join([
            T(64, 694, "统计来源：results/stats_paired.json · stats_seed_*.json · metrics_improved_v13.json", T_LABEL, "#7E7A73"),
            T(1216, 694, "08 / 08", T_LABEL, "#7E7A73", anchor="end"),
        ]),
    ))
    return page("ending", INK, parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "01_cover.svg": p01(),
        "02_baseline.svg": p02(),
        "03_limitation.svg": p03(),
        "04_improvement.svg": p04(),
        "05_setup.svg": p05(),
        "06_results.svg": p06(),
        "07_system.svg": p07(),
        "08_findings.svg": p08(),
    }
    for name, content in files.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
