# -*- coding: utf-8 -*-
"""更新课程汇报 PPT：去除 B0，改为 B1 vs v13；结果页加入消融与第二种子的重复训练。"""
import copy
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "projects/levir_change_understanding_ppt169_20261203/exports/levir_change_understanding_20261203_200939.pptx"
DST = ROOT / "projects/levir_change_understanding_ppt169_20261203/exports/levir_change_understanding_20261217_103000.pptx"

INK = "12161A"
BODY = "3A4046"
GREY = "6E7377"
ACCENT = "C2402B"
HAIR = "D5D3CD"

RIGHT = PP_ALIGN.RIGHT
LEFT = PP_ALIGN.LEFT


# --------------------------------------------------------------------------- utils
def iter_shapes(shapes):
    for sh in shapes:
        yield sh
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from iter_shapes(sh.shapes)


def by_name(slide, name):
    hits = [sh for sh in iter_shapes(slide.shapes) if sh.name == name]
    if len(hits) != 1:
        raise KeyError(f"{name}: {len(hits)} hits")
    return hits[0]


def remove(slide, name):
    sh = by_name(slide, name)
    el = sh._element
    el.getparent().remove(el)


def set_text(shape, text):
    """替换整段文本，保留首个 run 的格式。"""
    tf = shape.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    if not runs:
        raise ValueError(f"{shape.name} has no run")
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def style_run(run, size, color, bold=False, spc=None):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = RGBColor.from_string(color)
    f.name = "+mn-lt"
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "zh-CN")
    rPr.set("dirty", "0")
    if spc is not None:
        rPr.set("spc", str(spc))
    for tag, face in (("a:ea", "+mn-ea"), ("a:cs", "+mn-cs")):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", face)


def add_text(slide, x, y, runs, align=LEFT, line_spacing=None, name=None):
    """runs: (text, size, color, bold) 或 [(text,size,color,bold), ...]"""
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(200000), Emu(200000))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing is not None:
        p.line_spacing = Pt(line_spacing)
    if isinstance(runs, tuple):
        runs = [runs]
    for i, item in enumerate(runs):
        text, size, color, bold = item
        if i > 0 and text == "\n":
            p.add_line_break()
            continue
        r = p.add_run()
        r.text = text
        style_run(r, size, color, bold)
    return tb


def add_hline(slide, x1, x2, y, color, width=9525):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(x1), Emu(y), Emu(x2), Emu(y))
    ln.line.color.rgb = RGBColor.from_string(color)
    ln.line.width = Emu(width)
    return ln


def add_vline(slide, x, y1, y2, color, width=9525):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(x), Emu(y1), Emu(x), Emu(y2))
    ln.line.color.rgb = RGBColor.from_string(color)
    ln.line.width = Emu(width)
    return ln


def add_dot(slide, x, y, size, color):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Emu(x), Emu(y), Emu(size), Emu(size))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(color)
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def main():
    prs = Presentation(str(SRC))

    # =========================================================== slide 2  baseline
    s2 = prs.slides[1]
    remove(s2, "TextBox 45")  # B0 弱基线说明行
    set_text(by_name(s2, "TextBox 37"), "60 轮余弦 · best@49")

    # =========================================================== slide 3  limitation
    s3 = prs.slides[2]
    set_text(by_name(s3, "TextBox 3"), "B1 已经很强，瓶颈在这三处设计")
    set_text(
        by_name(s3, "TextBox 4"),
        "对齐主干、分辨率与训练预算后，剩下的 1.31 个点才是模块该负责的部分",
    )
    remove(s3, "progression")

    # 两个节点：B1 → Ours v13
    add_vline(s3, 914400, 2690000, 4620000, INK)
    add_dot(s3, 866775, 2642375, 95250, INK)
    add_dot(s3, 866775, 4572375, 95250, INK)

    add_text(s3, 1210437, 2540000, ("B1 · 公平基线", 17.2, INK, True))
    add_text(s3, 1212723, 2850000, ("R34 · 256px · 60 轮 · 28.5M", 12.8, GREY, False))
    add_text(s3, 5177576, 2473000, ("0.8046", 33, INK, True), align=RIGHT)

    add_text(s3, 1209294, 3500000, ("+0.0131", 19.5, ACCENT, True))
    add_text(s3, 2279523, 3555000, ("v13 − B1 · 全集 IoU", 12.8, ACCENT, False))

    add_text(s3, 1210437, 4470000, ("Ours · v13", 17.2, INK, True))
    add_text(s3, 1212723, 4780000, ("+ 方向融合 / 注意力 / 深监督 / 多尺度描述", 12.8, GREY, False))
    add_text(s3, 5177576, 4403000, ("0.8177", 33, INK, True), align=RIGHT)

    add_text(s3, 1210437, 5300000, ("同主干 · 同数据 · 同 60 轮 · 同解码；逐样本配对检验：", 10.5, GREY, False))
    add_text(s3, 1210437, 5530000, ("ΔIoU +0.0118，95% CI [+0.0079, +0.0159]，胜率 69.6%", 10.5, GREY, False))

    # =========================================================== slide 4  improvement
    s4 = prs.slides[3]
    set_text(by_name(s4, "TextBox 22"), "F′ = F + A ⊙ F，A = σ(Conv(F))")

    # =========================================================== slide 5  setup
    s5 = prs.slides[4]
    set_text(by_name(s5, "TextBox 30"), "配对 bootstrap 5000 次")

    # =========================================================== slide 6  results
    s6 = prs.slides[5]
    set_text(by_name(s6, "TextBox 3"), "检测 7 项指标 6 项领先，消融定位到三个有效模块")
    set_text(
        by_name(s6, "TextBox 4"),
        "Precision 让位是 Recall 换来的；换种子重训后检测优势可复现，描述差异与噪声同量级",
    )

    # 保留高亮矩形样式后重建结果区
    hl_xml = copy.deepcopy(by_name(s6, "Rectangle 38")._element)
    for nm in ("results-table", "paired-test", "codernet"):
        remove(s6, nm)

    # ---------- A. 主结果表 B1 vs v13
    add_text(s6, 680466, 2050000, ("主结果 · 公平对照 B1 vs Ours v13 · test 1,929 对 · 同解码 beam3 + α1 + TTA + 阈值 0.50", 10.5, GREY, False))
    add_hline(s6, 685800, 11506200, 2260000, INK)

    x_model = 679323
    x_cfg = 2374773
    R_PARAM, R_P, R_R, R_F1, R_IOU, R_MIOU, R_BLEU4, R_CIDER = (
        4959477, 5721477, 6578727, 7435977, 8293227, 9293352, 10388727, 11512677,
    )
    col_w = 700000

    def num(slide, right_edge, y, text, color=BODY, bold=False, size=12.8):
        add_text(slide, right_edge - col_w, y, (text, size, color, bold), align=RIGHT)

    # header
    yh = 2320000
    add_text(s6, x_model, yh, ("模型", 12.8, GREY, False))
    add_text(s6, x_cfg, yh, ("配置", 12.8, GREY, False))
    num(s6, R_PARAM, yh, "参数", GREY)
    num(s6, R_P, yh, "P", GREY)
    num(s6, R_R, yh, "R", GREY)
    num(s6, R_F1, yh, "F1", GREY)
    num(s6, R_IOU, yh, "IoU", GREY)
    num(s6, R_MIOU, yh, "mIoU", GREY)
    num(s6, R_BLEU4, yh, "BLEU-4", GREY)
    num(s6, R_CIDER, yh, "CIDEr", GREY)

    # B1 row
    y1 = 2690000
    add_text(s6, x_model, y1, ("B1 公平基线", 12.8, GREY, False))
    add_text(s6, x_cfg, y1, ("R34 · 256 · 60 轮", 12.8, BODY, False))
    for re, t in zip(
        (R_PARAM, R_P, R_R, R_F1, R_IOU, R_MIOU, R_BLEU4, R_CIDER),
        ("28.5M", ".9080", ".8760", ".8917", ".8046", ".8592", ".6587", "1.2558"),
    ):
        num(s6, re, y1, t)

    # highlight rect (v13 row)
    rect = copy.deepcopy(hl_xml)
    off = rect.find(".//" + qn("a:off"))
    off.set("y", str(2973000))
    s6.shapes._spTree.append(rect)

    # v13 row
    y2 = 3083000
    add_text(s6, x_model, y2, ("Ours · v13", 12.8, INK, True))
    add_text(s6, x_cfg, y2, ("+ 四模块", 12.8, ACCENT, False))
    num(s6, R_PARAM, y2, "30.7M", INK)
    num(s6, R_P, y2, ".9017", INK)
    num(s6, R_R, y2, ".8977", INK)
    num(s6, R_F1, y2, ".8997", INK, bold=True)
    num(s6, R_IOU, y2, ".8177", INK, bold=True)
    num(s6, R_MIOU, y2, ".8685", INK, bold=True)
    num(s6, R_BLEU4, y2, ".6723", INK, bold=True)
    num(s6, R_CIDER, y2, "1.2970", INK, bold=True)

    add_hline(s6, 685800, 11506200, 3425000, INK)
    add_text(
        s6, 680466, 3490000,
        ("B1 → v13：全集 IoU +0.0131 ｜ 逐样本配对 ΔIoU +0.0118，95% CI [+0.0079, +0.0159]，胜率 69.6% ｜ 有变化 976 例 ΔIoU +0.0233", 10.5, GREY, False),
    )

    # ---------- B. 消融实验（左栏）
    add_text(s6, 680466, 3780000, ("消融实验 · 从 v13 逐一关闭单个模块（同预算 · 同阈值 0.50 · 同解码）｜ 参考 v13：IoU .8177 / BLEU-4 .6723", 10.5, GREY, False))
    add_hline(s6, 685800, 7300000, 3990000, INK)

    R_AB_IOU, R_AB_B4, R_AB_D = 3400000, 4150000, 5000000
    x_ab_ci, x_ab_sig = 5150000, 6820000
    yh2 = 4050000
    add_text(s6, x_model, yh2, ("配置", 10.5, GREY, False))
    add_text(s6, R_AB_IOU - col_w, yh2, ("IoU", 10.5, GREY, False), align=RIGHT)
    add_text(s6, R_AB_B4 - col_w, yh2, ("BLEU-4", 10.5, GREY, False), align=RIGHT)
    add_text(s6, R_AB_D - col_w, yh2, ("ΔIoU", 10.5, GREY, False), align=RIGHT)
    add_text(s6, x_ab_ci, yh2, ("95% CI", 10.5, GREY, False))
    add_text(s6, x_ab_sig, yh2, ("判定", 10.5, GREY, False))

    ablations = [
        ("w/o 方向感知融合", ".8011", ".6726", "+0.0145", "[+0.0108, +0.0183]", "显著", True),
        ("w/o 空间注意力", ".8036", ".6597", "+0.0118", "[+0.0084, +0.0153]", "显著", True),
        ("w/o 深监督", ".8085", ".6706", "+0.0075", "[+0.0048, +0.0104]", "显著", True),
        ("w/o FiLM（引导未接通）", ".8134", ".6636", "−0.0002", "[−0.0029, +0.0024]", "跨 0", False),
    ]
    ys = [4350000, 4665000, 4980000, 5295000]
    for (label, iou, b4, d, ci, verdict, sig), y in zip(ablations, ys):
        add_text(s6, x_model, y, (label, 11, INK if sig else GREY, False))
        add_text(s6, R_AB_IOU - col_w, y, (iou, 11, BODY, False), align=RIGHT)
        add_text(s6, R_AB_B4 - col_w, y, (b4, 11, BODY, False), align=RIGHT)
        add_text(s6, R_AB_D - col_w, y, (d, 11, INK if sig else GREY, sig), align=RIGHT)
        add_text(s6, x_ab_ci, y, (ci, 11, BODY if sig else GREY, False))
        add_text(s6, x_ab_sig, y, (verdict, 11, ACCENT if sig else GREY, sig))

    # ---------- C. 第二种子的重复训练（右栏）
    x_run = 7650000
    R_SD_IOU, R_SD_B4 = 10300000, 11450000
    add_text(s6, x_run, 3780000, ("重复训练 · seed 42 vs 123（仅改种子，其余配置不变）", 10.5, GREY, False))
    add_hline(s6, x_run, R_SD_B4, 3990000, INK)

    add_text(s6, x_run, yh2, ("运行", 10.5, GREY, False))
    add_text(s6, R_SD_IOU - col_w, yh2, ("IoU", 10.5, GREY, False), align=RIGHT)
    add_text(s6, R_SD_B4 - col_w, yh2, ("BLEU-4", 10.5, GREY, False), align=RIGHT)

    seed_rows = [
        ("v13 · seed 42", ".8177", ".6723", True),
        ("v13 · seed 123", ".8169", ".6608", False),
        ("B1 · seed 42", ".8046", ".6587", False),
        ("B1 · seed 123", ".8064", ".6603", False),
    ]
    ys2 = [4350000, 4635000, 4920000, 5205000]
    for (label, iou, b4, strong), y in zip(seed_rows, ys2):
        col = INK if strong else BODY
        add_text(s6, x_run, y, (label, 11, col, strong))
        add_text(s6, R_SD_IOU - col_w, y, (iou, 11, col, strong), align=RIGHT)
        add_text(s6, R_SD_B4 - col_w, y, (b4, 11, col, strong), align=RIGHT)
    add_hline(s6, x_run, R_SD_B4, 5475000, GREY, width=6350)

    add_text(s6, x_run, 5560000, ("检测领先可复现，BLEU-4 与种子噪声同量级", 12, ACCENT, True))
    add_text(s6, x_run, 5820000, ("同种子 ΔIoU：s42 +0.0118 / s123 +0.0096（均显著）", 10.5, GREY, False))
    add_text(s6, x_run, 6050000, ("ΔBLEU-4：s42 +0.0136 / s123 +0.0006（s123 跨 0）", 10.5, GREY, False))

    # ---------- D. 外部对照（两行，控制在左栏内）
    add_text(
        s6, 680466, 5880000,
        ("外部对照 CoDeRNet 官方（88M · 150 轮，未用其权重）：mIoU 86.85 vs 87.79 → 98.9%", 10.5, GREY, False),
    )
    add_text(
        s6, 680466, 6100000,
        ("BLEU-4 67.23 vs 66.27 → 差 0.39 点，持平 ｜ CIDEr 129.70 vs 141.79 → −12.09", 10.5, GREY, False),
    )

    # ---------- footer
    set_text(
        by_name(s6, "TextBox 58"),
        "B1 与 v13 全程同主干 / 同数据 / 同预算；不使用官方 CoDeRNet 权重",
    )

    DST.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(DST))
    print("saved", DST)


if __name__ == "__main__":
    main()
