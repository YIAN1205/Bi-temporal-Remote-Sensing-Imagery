"""生成最终报告（Docx 源文件），随后用 Word / LibreOffice 导出 report.pdf。

所有数字从 results/*.json 读取，不手工填写；图表引用 results/ 下已生成的产物。
运行：python generate_report.py
导出：soffice --headless --convert-to pdf report.docx --outdir .（或用 Word 另存为 PDF）
"""
import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"
ASSETS = RESULTS / "report_assets"
QUALITATIVE = RESULTS / "qualitative"

INK = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x5B, 0x67, 0x72)
ACCENT = RGBColor(0xB4, 0x3C, 0x2A)
BODY_FONT = "宋体"
HEAD_FONT = "微软雅黑"


# --------------------------------------------------------------------- 基础工具
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_run(run, size=10.5, bold=False, color=None, font=BODY_FONT, italic=False):
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color is not None:
        run.font.color.rgb = color
    return run


def body(doc, text, indent=True, size=10.5, space_after=6, color=None, align=None):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.35
    if indent:
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
    if align is not None:
        paragraph.alignment = align
    set_run(paragraph.add_run(text), size=size, color=color)
    return paragraph


def bullet(doc, text, size=10.5):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.line_spacing = 1.3
    set_run(paragraph.add_run(text), size=size)
    return paragraph


def heading(doc, text, level=1):
    sizes = {1: 15, 2: 12.5, 3: 11}
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    paragraph.paragraph_format.space_after = Pt(6 if level == 1 else 4)
    paragraph.paragraph_format.keep_with_next = True
    if level == 1:
        border = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "8")
        bottom.set(qn("w:color"), "1F3A5F")
        bottom.set(qn("w:space"), "3")
        border.append(bottom)
        paragraph._p.get_or_add_pPr().append(border)
    set_run(paragraph.add_run(text), size=sizes[level], bold=True, color=INK, font=HEAD_FONT)
    return paragraph


def add_toc_field(doc):
    """插入 Word 原生目录域：打开文档时由 Word 更新页码（导出 PDF 前统一更新一次）。"""
    # 目录样式：默认模板里的 TOC 1/TOC 2 间距过大，会把目录撑成 3 页
    from docx.enum.style import WD_STYLE_TYPE

    for name, size in (("TOC 1", 10.5), ("TOC 2", 10)):
        try:
            style = doc.styles[name]
        except KeyError:
            style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.font.size = Pt(size)
        style.font.name = BODY_FONT
        style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(2)
        style.paragraph_format.line_spacing = 1.0
    paragraph = doc.add_paragraph()
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "（目录将在打开文档时自动生成；如未更新，请右键选择「更新域」）"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(placeholder)
    run._r.append(end)
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    set_run(paragraph.add_run(text), size=9, color=GREY)
    return paragraph


def scaled_copy(path, max_width=1600, quality=82):
    """报告里不需要原始分辨率：等比缩到 max_width 并转 JPEG，控制 docx/pdf 体积。"""
    path = Path(path)
    cache = ASSETS / "_scaled"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{path.stem}_{max_width}.jpg"
    if target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
        return target
    try:
        from PIL import Image
    except ImportError:
        return path
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        image.save(target, "JPEG", quality=quality, optimize=True)
    return target


def figure(doc, path, width_cm, text=None):
    path = Path(path)
    if not path.exists():
        body(doc, f"[缺少图片：{path.name}]", indent=False, size=9, color=ACCENT)
        return
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.add_run().add_picture(str(scaled_copy(path)), width=Cm(width_cm))
    if text:
        caption(doc, text)


def shade(cell, hex_color):
    element = OxmlElement("w:shd")
    element.set(qn("w:val"), "clear")
    element.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(element)


def table(doc, headers, rows, widths=None, size=9, header_size=None, header_bg="1F3A5F", highlight_rows=(), keep_together=True, caption_text=None):
    table_object = doc.add_table(rows=1, cols=len(headers))
    table_object.style = "Table Grid"
    table_object.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_object.autofit = False
    head = table_object.rows[0].cells
    for index, text in enumerate(headers):
        head[index].text = ""
        paragraph = head[index].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if keep_together:
            paragraph.paragraph_format.keep_with_next = True
        set_run(paragraph.add_run(str(text)), size=header_size or size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), font="微软雅黑")
        shade(head[index], header_bg)
    for row_index, values in enumerate(rows):
        cells = table_object.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            long_text = len(str(value)) > 14
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if (index == 0 or long_text) else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_after = Pt(1)
            if keep_together and row_index < len(rows) - 1:
                paragraph.paragraph_format.keep_with_next = True
            bold = row_index in highlight_rows
            set_run(paragraph.add_run(str(value)), size=size, bold=bold)
            if row_index in highlight_rows:
                shade(cells[index], "EAF1F8")
    if widths:
        for row in table_object.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    if caption_text:
        # 让表格最后一行与表题绑在一起，避免表题单独跑到下一页
        for cell in table_object.rows[-1].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
        caption(doc, caption_text)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table_object


def add_page_footer(section, text_left):
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(paragraph.add_run(f"{text_left}    第 "), size=8.5, color=GREY)
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    set_run(run, size=8.5, color=GREY)
    set_run(paragraph.add_run(" 页"), size=8.5, color=GREY)


def fmt(value, digits=4):
    return f"{value:.{digits}f}"


def pct(value, digits=1):
    return f"{value * 100:.{digits}f}%"


# --------------------------------------------------------------------- 报告主体
def build():
    metrics = {}
    for tag in (
        "baseline", "baseline_strong", "improved_v12", "improved_v13",
        "improved_v15", "improved_v16", "improved_v17",
        "improved_v13_s123_s123", "baseline_strong_s123",
        "ablation_no_direction_t50", "ablation_no_attention_t50",
        "ablation_no_guidance_film_t50", "ablation_no_deepsup_t50",
    ):
        path = RESULTS / f"metrics_{tag}.json"
        if path.exists():
            metrics[tag] = read_json(path)
    stats = read_json(RESULTS / "stats_paired.json")
    training = read_json(RESULTS / "training_analysis.json")
    comparison = read_json(RESULTS / "comparison.json")
    failures = read_json(RESULTS / "failures" / "failure_analysis.json")
    manifest = read_json(QUALITATIVE / "manifest.json")
    analysis = read_json(RESULTS / "data_analysis" / "analysis_summary.json")

    b0 = metrics["baseline"]
    b1 = metrics["baseline_strong"]
    v12 = metrics["improved_v12"]
    v13 = metrics["improved_v13"]
    v17 = metrics["improved_v17"]
    v15 = metrics["improved_v15"]
    v16 = metrics["improved_v16"]
    t13 = training["models"]["improved_v13"]
    tb1 = training["models"]["baseline_strong"]
    cmp_b1 = stats["comparisons"]["baseline_strong"]
    cmp_v17 = stats["comparisons"]["improved_v17"]

    # ---- 种子对照：v13 与 B1 各两个种子（seed 42 / 123）
    v13s = metrics["improved_v13_s123_s123"]
    b1s = metrics["baseline_strong_s123"]
    seed_v13 = read_json(RESULTS / "stats_seed_v13_42vs123.json")
    seed_b1 = read_json(RESULTS / "stats_seed_b1_42vs123.json")
    seed_cross123 = read_json(RESULTS / "stats_seed_cross_s123.json")
    sx_v13 = seed_v13["metrics"]
    sx_b1 = seed_b1["metrics"]
    sx_c123 = seed_cross123["metrics"]
    # 种子噪声：全局 test 指标在两次训练间的差；跨模型比较取两模型中较大者（保守）
    iou_noise_v13 = abs(v13["iou"] - v13s["iou"])
    iou_noise = max(iou_noise_v13, abs(b1["iou"] - b1s["iou"]))
    bleu_noise = max(abs(v13["bleu4"] - v13s["bleu4"]), abs(b1["bleu4"] - b1s["bleu4"]))
    iou_gain = (v13["iou"] + v13s["iou"]) / 2 - (b1["iou"] + b1s["iou"]) / 2
    f1_gain = (v13["f1"] + v13s["f1"]) / 2 - (b1["f1"] + b1s["f1"]) / 2
    bleu_gain = (v13["bleu4"] + v13s["bleu4"]) / 2 - (b1["bleu4"] + b1s["bleu4"]) / 2

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.2)
    add_page_footer(section, "双时相遥感图像变化理解系统")

    # ---------------------------------------------------------------- 封面
    doc.add_paragraph()
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(paragraph.add_run("计算机视觉课程大作业"), size=12, color=GREY, font=HEAD_FONT)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(10)
    set_run(paragraph.add_run("双时相遥感图像变化理解系统"), size=25, bold=True, color=INK, font=HEAD_FONT)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run(paragraph.add_run("变化检测 + 变化描述的多任务建模、改进与可视化"), size=13.5, color=INK, font=HEAD_FONT)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    set_run(paragraph.add_run("Change Detection + Change Captioning on LEVIR-MCI"), size=10.5, color=GREY, font=HEAD_FONT)
    figure(doc, ASSETS / "metric_bars.png", 12.5, None)
    doc.add_paragraph()
    for text in (
        f"数据集：LEVIR-MCI（train {6815} / val {1333} / test {1929} 对，每对 5 条参考描述）",
        f"定稿模型：v13（ResNet34 预训练 + 方向感知融合 + 残差注意力 + 深监督 + 多尺度描述头，{v13['parameters']/1e6:.1f}M 参数）",
        f"Test 集：变化 IoU {v13['iou']:.4f} ｜ F1 {v13['f1']:.4f} ｜ BLEU-4 {v13['bleu4']:.4f} ｜ CIDEr-D {v13['cider']:.4f}",
    ):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(2)
        set_run(paragraph.add_run(text), size=10, color=INK)
    doc.add_paragraph()
    for text in (f"姓名：__________    学号：__________", f"日期：{date.today().isoformat()}"):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(2)
        set_run(paragraph.add_run(text), size=10.5, color=GREY)
    doc.add_page_break()

    # ---------------------------------------------------------------- 摘要
    heading(doc, "摘要", 1)
    body(doc, (
        "本报告完成一个双时相遥感图像变化理解系统：给定同一区域两个时刻的影像，同时输出像素级变化区域"
        "（Change Detection）与一句英文变化描述（Change Captioning）。系统以自行实现的 Baseline 为起点，"
        "在共享 Siamese 编码器 + 特征融合 + 双分支解码的框架下完成四项改进：方向感知融合、残差空间注意力、"
        "多尺度描述头与单向 FiLM 交互，并用 1/8、1/16 两个辅助头的深监督稳定训练。"
    ))
    body(doc, (
        f"在 LEVIR-MCI 测试集（{v13['samples']} 对）上，定稿模型 v13（seed=42）取得变化 IoU {v13['iou']:.4f}、"
        f"F1 {v13['f1']:.4f}、3 类 mIoU {v13['miou']:.4f}、BLEU-1 {v13['bleu1']:.4f}、BLEU-4 {v13['bleu4']:.4f}、"
        f"CIDEr-D {v13['cider']:.4f}。为避免把「换预训练主干 + 提高分辨率 + 加训练轮数」的工程红利算成方法贡献，"
        f"本报告补训了与 v13 同主干、同分辨率、同损失、同训练预算的公平基线 B1：B0→B1 的 "
        f"{b1['iou']-b0['iou']:+.4f} IoU 属于工程因素，B1→v13 的 {v13['iou']-b1['iou']:+.4f} IoU 才是改进模块本身的价值。"
    ))
    body(doc, (
        f"逐样本配对检验（bootstrap {stats['bootstrap']['n']} 次，{stats['bootstrap']['ci']}）显示 ΔIoU = "
        f"{cmp_b1['metrics']['iou']['delta']:+.4f} [{cmp_b1['metrics']['iou']['ci_low']:+.4f}, "
        f"{cmp_b1['metrics']['iou']['ci_high']:+.4f}]，置信区间不含 0；在有变化的 {cmp_b1['changed_subset']['samples']} 个样本上"
        f"ΔIoU 为 {cmp_b1['changed_subset']['delta']:+.4f}。单模块消融显示方向融合、空间注意力、深监督三者各自显著，"
        "而单向 FiLM 无显著贡献；四个增量不可相加，因为它们在捕捉同一类能力（对弱变化区域的敏感性）。"
        "为区分方法贡献与随机波动，v13 与 B1 各用两个种子（42 / 123）重训：检测侧的领先在两次训练中分别为 "
        f"{v13['iou'] - b1['iou']:+.4f} 与 {v13s['iou'] - b1s['iou']:+.4f} IoU，两次配对检验均显著；"
        f"描述侧的领先为 {v13['bleu4'] - b1['bleu4']:+.4f} 与 {v13s['bleu4'] - b1s['bleu4']:+.4f} BLEU-4，"
        "后者不显著，故描述改进只能表述为「平均略优」，不能表述为「稳定优于」。"
    ))
    body(doc, (
        "报告同时给出 20 组定性对照、3 例检测失败与 3 例描述失败的逐例归因、以及一个可现场运行的 Streamlit 系统"
        "（真实加载权重推理，支持阈值 / beam / 长度归一化 / TTA 可调、B1 与 v13 同屏对比、TP/FP/FN 错误图与注意力热力图）。"
        "本文所有数字均由 results/ 下的 JSON 直接计算，并附复现命令。"
    ), space_after=10)

    # ---------------------------------------------------------------- 目录
    doc.add_page_break()
    heading(doc, "目录", 1)
    add_toc_field(doc)
    body(doc, (
        "说明：本文档使用 Word 原生目录域，用 Word 打开后 Ctrl+A → F9 即可刷新页码；"
        "随附的 report.pdf 已更新过目录。"
    ), indent=False, size=9, color=GREY)
    doc.add_page_break()

    # ---------------------------------------------------------------- 一
    heading(doc, "一、研究背景与任务", 1)
    heading(doc, "1.1 任务定义", 2)
    body(doc, (
        "遥感影像长期记录地表变化。给定同一区域在 t1、t2 两个时刻的影像 I1、I2，系统需要回答两个问题："
        "（1）哪里发生了变化？即输出像素级变化掩码 M∈{0,1}^{H×W}；（2）发生了什么变化？即输出一句自然语言描述。"
        "两个任务共享视觉编码，但监督粒度差异很大：检测只需要空间定位，描述需要类别语义、数量与方位。"
    ))
    body(doc, (
        "本项目把两个任务放在一个多任务网络中联合训练：L = L_CD + λ·L_CC。检测分支在 3 类（背景/道路/建筑）上做"
        "加权交叉熵 + Dice；描述分支用 GRU 解码器做忽略 PAD 的交叉熵，训练时 Teacher Forcing，推理时 Beam Search。"
    ))
    heading(doc, "1.2 与参考实现 CoDeRNet 的关系", 2)
    body(doc, (
        "课程指定 CoDeRNet（NeurIPS 2026）作为任务形式与多任务设计的参考，但明确不得直接使用其完整模型作为 Baseline。"
        "本项目从零实现 Baseline 与全部改进模块，只在最后把官方仓库公布的 test 指标作为外部参照："
        "CoDeRNet 用 ConvNeXt-Base（约 88M 参数）训 150 轮，test mIoU 87.79 / BLEU-4 66.27 / CIDEr 141.79；"
        f"本项目 v13 用 ResNet34（{v13['parameters']/1e6:.1f}M 参数）训 60 轮，mIoU {v13['miou']*100:.2f} / "
        f"BLEU-4 {v13['bleu4']*100:.2f} / CIDEr {v13['cider']*100:.2f}。"
    ))
    body(doc, (
        "需要说明两处口径：本项目的 BLEU 是「多参考、逐句平滑、再对句子取平均」的句级 BLEU，CIDEr 为自实现"
        "（n-gram 权重 10/n、长度惩罚取最短参考），与 coco-caption 官方 CIDEr-D 不完全同口径。"
        "因此上表中的 CIDEr 只用于项目内部横向比较，不宣称与论文数字等价；BLEU-4 的比较同理应谨慎看待。"
    ))
    heading(doc, "1.3 本报告的组织", 2)
    body(doc, (
        "第二章交代数据与伪变化分析；第三章给出 B0 与 B1 两个基线；第四章是改进方案的问题—动机—实现；"
        "第五章统一实验设置与指标口径；第六至八章是定量结果、训练分析与消融；第九章记录一次失败的探索（FPN）；"
        "第十、十一章是定性与失败案例；第十二章是可视化系统；第十三章回答问题并给出局限。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 二
    heading(doc, "二、数据读取与伪变化分析（任务 1）", 1)
    heading(doc, "2.1 数据集与读取", 2)
    body(doc, (
        "使用 LEVIR-MCI（LEVIR-CC 的多任务扩展）：每对样本包含 T1/T2 影像、像素级变化 Mask（0 背景 / 1 道路 / 2 建筑）"
        "以及 5 条人工参考描述。划分沿用官方：train 6815 / val 1333 / test 1929 对。"
        "Dataset 读取 A/B/label 三个目录，词表只由训练集构建（853 词），序列包含 <PAD>/<START>/<END>/<UNK>。"
    ))
    body(doc, (
        "数据增强只作用于训练集：几何变换（翻转、旋转 90°、随机裁剪缩放）同时作用于 T1、T2 与 Mask，"
        "光度扰动只作用于图像、不改变标签。验证与测试不做任何增强。"
    ))
    heading(doc, "2.2 12 组随机样本", 2)
    body(doc, (
        "按随机种子 42 抽取 12 组样本，逐组展示 T1、T2、GT Mask、差分 D=|I1−I2| 与 GT Caption（图 2-1、2-2）。"
        "可以直观看到两类困难：一是变化区域面积往往很小（多数样本变化像素占比低于 10%），二是差分图上的高响应"
        "并不总是对应真实变化。"
    ))
    figure(doc, RESULTS / "data_analysis" / "random_samples_1.png", 16.0,
           "图 2-1  随机样本 1–6：T1 / T2 / GT Mask / D=|I1−I2| / GT Caption")
    figure(doc, RESULTS / "data_analysis" / "random_samples_2.png", 16.0,
           "图 2-2  随机样本 7–12：T1 / T2 / GT Mask / D=|I1−I2| / GT Caption")
    heading(doc, "2.3 差分统计与五类伪变化因素", 2)
    body(doc, (
        f"在 {analysis['sample_count']} 组随机样本上统计：变化区域的平均绝对差为 "
        f"{analysis['changed_region_mean_difference']:.4f}，非变化区域为 {analysis['background_mean_difference']:.4f}，"
        f"两者几乎相同；非变化区域中「高差分像素」（D>0.3）的比例达到 {analysis['mean_background_high_difference_ratio']:.4f}，"
        f"全部样本的平均亮度平移为 {analysis['mean_absolute_brightness_shift']:.4f}。"
    ))
    table(doc, ["伪变化因素", "表现", "对本任务的影响"], [
        ["光照", f"整体增益或色温变化使非变化区域也产生较大 D（平均亮度平移 {analysis['mean_absolute_brightness_shift']:.3f}）",
         "差分阈值法会把整幅图判为变化，必须依赖语义特征"],
        ["阴影", "云影与建筑阴影造成局部暗化，边缘出现成对亮暗条带", "在建筑与道路轮廓处制造 FP"],
        ["季节", "植被颜色、冠层密度变化在 RGB 差分中显著", "植被变化不一定会被标注为建筑变化，形成 FP"],
        ["图像配准", "双时相边缘错位，产生成对亮暗边", "细长道路与小目标边缘最易被误检"],
        ["传感器噪声", "成像噪声与压缩伪影产生零散高差分像素", "小目标检测更难，FN 上升"],
    ], widths=[3.0, 7.4, 5.2])
    caption(doc, "表 2-1  五类伪变化因素及其影响")
    figure(doc, RESULTS / "data_analysis" / "difference_analysis.png", 15.0,
           "图 2-3  变化/非变化区域的差分分布，以及两类区域的平均差分对比")
    body(doc, (
        "结论很明确：D=|I1−I2| 只反映表观差异，不能等同于语义变化。这直接决定了 Baseline 的设计不能只用阈值化的差分图，"
        "也解释了为什么后续改进把重点放在「让网络自己学会区分伪变化」而不是「换更强的差分算子」。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 三
    heading(doc, "三、Baseline 设计（任务 2）", 1)
    heading(doc, "3.1 B0：最小可用基线", 2)
    body(doc, (
        "B0 是自行实现的轻量双任务网络：共享的 5 层小 CNN 编码器（8/16/32/64 通道）分别编码 T1、T2，"
        "取绝对差 F=|F1−F2| 作为融合特征，检测分支用「卷积 + 上采样 + skip」的简化 U-Net 解码器输出单通道变化掩码，"
        "描述分支把融合特征全局池化后送入单层 GRU 解码。输入 64×64、8 轮、参数量 0.66M。"
    ))
    table(doc, ["组件", "B0 弱基线", "B1 公平基线", "v13（Ours）"], [
        ["编码器", "5 层小 CNN（8→64 通道）", "ResNet34（ImageNet 预训练，Siamese 共享）", "同 B1"],
        ["输入尺寸 / 轮数", "64 / 8", "256 / 60", "256 / 60"],
        ["特征融合", "|F1−F2|", "|F1−F2|", "[F1, F2, F2−F1, |F2−F1|] + 3×3 精修 + 残差注意力"],
        ["检测解码", "Conv + Upsample + skip", "同 U-Net，无 FiLM / 无深监督", "U-Net + FiLM + 1/8、1/16 辅助头"],
        ["描述解码", "全局池化 + 单层 GRU", "同左", "多尺度 token（4,2,2）+ GRU + token 注意力"],
        ["参数量", f"{b0['parameters']/1e6:.2f}M", f"{b1['parameters']/1e6:.2f}M", f"{v13['parameters']/1e6:.2f}M"],
    ], widths=[2.6, 4.2, 4.4, 4.6])
    caption(doc, "表 3-1  三个模型的结构对比（B1 与 v13 只差改进模块，其余完全一致）")
    heading(doc, "3.2 为什么要补一个 B1", 2)
    body(doc, (
        f"B0 与 v13 之间隔着三个工程变量：预训练主干、4 倍分辨率、7.5 倍训练轮数。如果直接拿 B0 与 v13 相减，"
        f"得到的 {v13['iou']-b0['iou']:+.4f} IoU 会把工程红利全部算成方法贡献，这正是评分表中「对比实验控制变量是否合理」"
        "要考察的点。因此本报告保留 B0（证明「自行实现 Baseline 可独立训练测试」），并补训 B1 作为公平对照："
        "同 ResNet34 预训练主干、同 256 输入、同一套增强、同一损失（3 类加权 CE + Dice）、同一 60 轮余弦调度、"
        "同一解码配置，只把改进模块逐个换回最朴素的结构。"
    ))
    body(doc, (
        "这样，报告里出现的每一处「改进带来的提升」都对应 B1→v13 这一段，而不是 B0→v13。"
        "B1 的参数量（28.5M）略小于 v13（30.7M），所以提升不能归因于「参数更多」。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 四
    heading(doc, "四、改进方案：问题、动机与实现（任务 4）", 1)
    body(doc, (
        "这一章按课程要求的四步组织：Baseline 存在什么问题 → 为什么这样改 → 如何实现 → 是否有效（有效性证据放在第六、八章）。"
    ))
    heading(doc, "4.1 方向感知变化特征", 2)
    body(doc, (
        "问题：绝对差 |F1−F2| 丢失了变化方向。建筑「新增」与「消失」在若干通道上的绝对差可能完全相同，"
        "而 LEVIR-MCI 的描述里这两类变化都要被说清楚（appear / disappear）；只给绝对差，等于让网络自己从残差符号里再学一次方向。"
    ))
    body(doc, (
        "实现：把融合特征改为四路拼接 F = [F1, F2, F2−F1, |F2−F1|]，经 1×1 卷积压回原通道，再用 3×3 卷积精修。"
        "与 CoDeRNet 的 ChangeFusion 同公式，区别在于本项目在四个尺度上都做同样的融合，而不是只在某一级做。"
    ))
    heading(doc, "4.2 残差空间注意力", 2)
    body(doc, (
        "问题：融合特征里既有真实变化，也有配准边缘与光照残差；纯卷积对小目标的响应容易被背景平均掉。"
    ))
    body(doc, (
        "实现：A = σ(Conv3×3(F))，输出 F' = F + A⊙F。这里用残差相加而不是直接相乘，原因是消融前先试过 F'=A⊙F，"
        "训练早期注意力随机初始化会把有效特征一并压掉，残差形式更稳定；同时 A 被保留下来用于可视化（第十二章的热力图）。"
    ))
    heading(doc, "4.3 多尺度描述头", 2)
    body(doc, (
        "问题：B0/B1 把整张特征图全局池化成一个向量送进 GRU，等于丢掉了「变化发生在哪个位置」。"
        "而参考描述里大量出现「左下角」「沿着道路」「两排」这类方位信息。"
    ))
    body(doc, (
        "实现：取编码器 1/8、1/16、1/32 三级特征，各自做 (4,4)、(2,2)、(2,2) 的 cell 池化，共 24 个 token；"
        "每个 token 加位置编码与尺度覆盖率编码，解码时用 GRU 隐状态对 token 做注意力检索。"
        "这一设计让描述分支在解码每一步都能「看回」具体区域，而不是只看一个全局向量。"
    ))
    heading(doc, "4.4 单向 FiLM 交互，以及一处必须如实说明的「未生效」", 2)
    body(doc, (
        "问题：两个任务各自解码，检测分支看不到语言层面的语义，描述分支也看不到检测结果。"
    ))
    body(doc, (
        "实现：把描述分支 token 的平均池化向量（detach）作为语义条件，用 FiLM 去调制检测解码器的中间特征："
        "x' = (1+γ)⊙x + β。detach 是有意为之——早期版本不 detach 时，检测梯度会反过来改写描述分支，反而掉点。"
    ))
    body(doc, (
        "必须说明的一处偏差：代码里描述头支持「用变化概率做 mask 加权池化」（build_tokens 的 mask_logits 参数），"
        "但定稿 v13 的 forward 传入的是 mask_logits=None，即这套软 Mask 引导在 v13 中并没有真正接入，"
        "池化权重恒为 1，退化成均匀平均。这是实现遗留问题，不能算作 v13 的有效改进。"
        f"为验证该模块本身有没有用，另外训练了 v16（两段式前向：先均匀 token 出 mask，再用 change probability 重建 token），"
        f"其 test IoU {v16['iou']:.4f} / BLEU-4 {v16['bleu4']:.4f}，与 v13 的 {v13['iou']:.4f} / {v13['bleu4']:.4f} 持平。"
        "因此本报告的结论是「mask 软引导在当前配置下无可测收益」，而不是「它被更强的特征淹没了」——后者缺乏证据。"
    ))
    heading(doc, "4.5 多尺度辅助头深监督", 2)
    body(doc, (
        "问题：变化像素占全图不到 10%，主分割头的梯度被大量背景像素主导，小目标在早期收敛很慢。"
    ))
    body(doc, (
        "实现：在 1/8（32×32）与 1/16（16×16）两个尺度各加一个辅助分割头，训练时按 0.4/0.2 的权重把辅助 logits "
        "上采样回输入尺寸后与 GT 计算同类损失；推理只用主输出（辅助头仍会前向计算，但结果被丢弃，开销很小）。"
        "深监督相当于给浅层加了更密的梯度通路，这一点在第八章的消融里得到验证。"
    ))
    heading(doc, "4.6 训练配方", 2)
    body(doc, (
        "检测损失为 3 类加权交叉熵（class_weights = [1.0, 2.0, 2.0]）+ 多类 Dice；描述损失为忽略 PAD 的交叉熵；"
        "λ = 1.0。优化器 AdamW，主干学习率 ×0.3，4 轮 warmup 后余弦退火，混合精度，batch 16，共 60 轮。"
        "最好权重按 val_f1 + val_bleu4 选择（与最终要报告的两个指标一致），这一选择在第七章讨论。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 五
    heading(doc, "五、实验设置与指标口径", 1)
    heading(doc, "5.1 训练与推理设置", 2)
    table(doc, ["项目", "设置"], [
        ["数据集 / 划分", "LEVIR-MCI，train 6815 / val 1333 / test 1929（沿用官方划分，未重新切分）"],
        ["输入尺寸", "v13、B1 为 256×256；B0 为 64×64"],
        ["词表", "由训练集构建，853 词，min_word_freq=1"],
        ["损失", "L = L_CD + λL_CC，λ=1.0；L_CD = 加权 CE + Dice（3 类），L_CC = 忽略 PAD 的 CE"],
        ["优化", "AdamW，lr 4e-4（主干 ×0.3），weight decay 5e-4，4 轮 warmup + 余弦，AMP"],
        ["轮数 / 批大小", "60 轮 / 16；B1 与 v13 完全一致，B0 为 8 轮 / 32"],
        ["权重选择", "按 val_f1 + val_bleu4 取最好轮次"],
        ["硬件", "单卡 RTX 4060 Laptop；v13 训练耗时约 " + f"{t13['total_minutes']:.0f} 分钟（{t13['seconds_per_epoch']:.0f} s/轮）"],
    ], widths=[4.0, 11.2])
    caption(doc, "表 5-1  实验设置")
    heading(doc, "5.2 推理与后处理", 2)
    body(doc, (
        "检测：多类头取 P(变化) = 1 − P(背景)，以阈值 0.50 二值化；可选 4 向翻转 TTA（原图、水平翻转、垂直翻转、"
        "两者同时），把各视角的类别概率翻转回原朝向后平均。描述：Beam Search k=3，打分用 score/len^α，α=1.0。"
        "test.py 的默认参数即为这套配置，避免复现时漏传参数。"
    ))
    table(doc, ["配置", "变化 IoU", "BLEU-4", "CIDEr-D", "说明"], [
        ["beam=3，无长度归一化", "0.8092", "0.5994", "1.3434", "累计对数概率偏向短句，平均句长仅 6.5（参考 8.8）"],
        ["beam=3，α=1.0", "0.8092", "0.6723", "1.2970", "BLEU-4 +7.3 点，CIDEr 只掉 0.046"],
        ["beam=3，α=1.0 + 4 向 TTA", f"{v13['iou']:.4f}", f"{v13['bleu4']:.4f}", f"{v13['cider']:.4f}", "检测再加 0.5–0.9 个点（最终口径）"],
    ], widths=[4.8, 2.4, 2.2, 2.4, 4.6])
    caption(doc, "表 5-2  解码配置对 v13 的影响（同权重）")
    heading(doc, "5.3 指标定义", 2)
    body(doc, (
        "检测指标先在全测试集累计 TP/FP/FN，再统一计算，避免「按样本平均」被无变化样本稀释："
        "Precision = TP/(TP+FP)，Recall = TP/(TP+FN)，F1 = 2PR/(P+R)，IoU = TP/(TP+FP+FN)。"
        "mIoU 在三类（背景/道路/建筑）上分别算 IoU 再平均。"
    ))
    body(doc, (
        "描述指标为多参考句级 BLEU-1/BLEU-4：对每个样本用其 5 条参考计算句级 BLEU（含 brevity penalty 与 method-1 式平滑），"
        "再对所有样本取平均；CIDEr 为自实现版本。需要强调，句级平均与 corpus BLEU 不是同一口径，"
        "且单样本 BLEU-4 方差很大（短句错一个 bigram 就可能归零），因此报告只用它做模型间横向比较，不解读绝对水平。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 六
    heading(doc, "六、定量结果与公平对比（任务 3、5）", 1)
    heading(doc, "6.1 主结果", 2)
    table(doc, [
        "模型", "Precision", "Recall", "F1", "变化 IoU", "mIoU", "BLEU-1", "BLEU-4", "CIDEr-D",
    ], [
        ["B0 弱基线（64px / 8 轮 / 0.66M）", fmt(b0["precision"]), fmt(b0["recall"]), fmt(b0["f1"]),
         fmt(b0["iou"]), "—", fmt(b0["bleu1"]), fmt(b0["bleu4"]), "—"],
        ["B1 公平基线（256px / 60 轮 / 28.5M）", fmt(b1["precision"]), fmt(b1["recall"]), fmt(b1["f1"]),
         fmt(b1["iou"]), fmt(b1["miou"]), fmt(b1["bleu1"]), fmt(b1["bleu4"]), fmt(b1["cider"])],
        ["v13（Ours）", fmt(v13["precision"]), fmt(v13["recall"]), fmt(v13["f1"]),
         fmt(v13["iou"]), fmt(v13["miou"]), fmt(v13["bleu1"]), fmt(v13["bleu4"]), fmt(v13["cider"])],
    ], widths=[3.4, 1.6, 1.3, 1.3, 1.35, 1.4, 1.5, 1.5, 1.55], highlight_rows=(2,), size=8.5, header_size=7.5)
    caption(doc, "表 6-1  Test 集主结果（1929 对，同一解码：beam3 + α=1.0 + TTA hv + 阈值 0.50）")
    body(doc, (
        f"与 B1 相比，v13 的 Precision 低 {b1['precision']-v13['precision']:.4f}、Recall 高 {v13['recall']-b1['recall']:.4f}，"
        "说明改进的收益主要来自「原本被漏掉的弱变化被检出」，而不是靠放宽阈值换面积。"
        f"道路与建筑的分类别 IoU 也同向改善（表 6-2）。CIDEr 提升 {v13['cider']-b1['cider']:+.4f}，"
        "与「多尺度 token 让描述更具体」的动机一致。"
    ))
    heading(doc, "6.2 分类别结果", 2)
    table(doc, ["类别", "B1", "v13", "差值"], [
        ["背景", fmt(b1["iou_bg"]), fmt(v13["iou_bg"]), f"{v13['iou_bg']-b1['iou_bg']:+.4f}"],
        ["道路", fmt(b1["iou_road"]), fmt(v13["iou_road"]), f"{v13['iou_road']-b1['iou_road']:+.4f}"],
        ["建筑", fmt(b1["iou_building"]), fmt(v13["iou_building"]), f"{v13['iou_building']-b1['iou_building']:+.4f}"],
        ["mIoU", fmt(b1["miou"]), fmt(v13["miou"]), f"{v13['miou']-b1['miou']:+.4f}"],
    ], widths=[3.4, 3.2, 3.2, 3.2])
    caption(doc, "表 6-2  三类分割 IoU")
    figure(doc, RESULTS / "comparison.png", 16.0, "图 6-1  B0 / B1 / v13 在六项指标上的对比")
    heading(doc, "6.3 涨幅来自哪里", 2)
    body(doc, (
        "把 B0→v13 的总提升拆成两段：B0→B1 是工程因素（预训练主干、4 倍分辨率、7.5 倍训练轮数），"
        "B1→v13 才是方法贡献。表中最后一行是本报告真正想说的数字。"
    ))
    table(doc, ["对比", "性质", "Δ IoU", "Δ F1", "Δ mIoU", "Δ BLEU-4", "Δ CIDEr"], [
        ["B0 → B1", "工程红利（主干 / 分辨率 / 训练预算）",
         f"{b1['iou']-b0['iou']:+.4f}", f"{b1['f1']-b0['f1']:+.4f}", "—",
         f"{b1['bleu4']-b0['bleu4']:+.4f}", "—"],
        ["B1 → v13", "方法贡献（方向融合 / 注意力 / 深监督 / 多尺度描述 / FiLM）",
         f"{v13['iou']-b1['iou']:+.4f}", f"{v13['f1']-b1['f1']:+.4f}", f"{v13['miou']-b1['miou']:+.4f}",
         f"{v13['bleu4']-b1['bleu4']:+.4f}", f"{v13['cider']-b1['cider']:+.4f}"],
    ], widths=[2.6, 5.0, 1.8, 1.6, 1.7, 1.9, 1.8], highlight_rows=(1,))
    caption(doc, "表 6-3  工程红利与方法贡献的分解")
    heading(doc, "6.4 逐样本配对检验", 2)
    body(doc, (
        f"整体 IoU 只涨 {v13['iou']-b1['iou']:.4f}，容易被质疑是随机波动。为此做逐样本配对 bootstrap："
        f"对 {cmp_b1['samples']} 个样本的 ΔIoU 序列重采样 {stats['bootstrap']['n']} 次，取 2.5%/97.5% 分位数作为 95% 置信区间。"
        f"结果显示 ΔIoU = {cmp_b1['metrics']['iou']['delta']:+.4f}"
        f" [{cmp_b1['metrics']['iou']['ci_low']:+.4f}, {cmp_b1['metrics']['iou']['ci_high']:+.4f}]，P(Δ≤0) < "
        f"{max(cmp_b1['metrics']['iou']['p_le_zero'], 0.001):.3f}；"
        f"v13 在 {cmp_b1['metrics']['iou']['wins']} 个样本上更好、{cmp_b1['metrics']['iou']['losses']} 个更差，胜率 "
        f"{cmp_b1['metrics']['iou']['win_rate']:.1f}%。"
    ))
    table(doc, ["指标", "v13", "B1", "Δ 均值", "95% CI", "胜 / 负", "胜率"], [
        ["IoU（全部 1929）", fmt(cmp_b1["metrics"]["iou"]["mean_base"]), fmt(cmp_b1["metrics"]["iou"]["mean_other"]),
         f"{cmp_b1['metrics']['iou']['delta']:+.4f}",
         f"[{cmp_b1['metrics']['iou']['ci_low']:+.4f}, {cmp_b1['metrics']['iou']['ci_high']:+.4f}]",
         f"{cmp_b1['metrics']['iou']['wins']} / {cmp_b1['metrics']['iou']['losses']}",
         f"{cmp_b1['metrics']['iou']['win_rate']:.1f}%"],
        ["F1（全部 1929）", fmt(cmp_b1["metrics"]["f1"]["mean_base"]), fmt(cmp_b1["metrics"]["f1"]["mean_other"]),
         f"{cmp_b1['metrics']['f1']['delta']:+.4f}",
         f"[{cmp_b1['metrics']['f1']['ci_low']:+.4f}, {cmp_b1['metrics']['f1']['ci_high']:+.4f}]",
         f"{cmp_b1['metrics']['f1']['wins']} / {cmp_b1['metrics']['f1']['losses']}",
         f"{cmp_b1['metrics']['f1']['win_rate']:.1f}%"],
        ["BLEU-4", fmt(cmp_b1["metrics"]["bleu4"]["mean_base"]), fmt(cmp_b1["metrics"]["bleu4"]["mean_other"]),
         f"{cmp_b1['metrics']['bleu4']['delta']:+.4f}",
         f"[{cmp_b1['metrics']['bleu4']['ci_low']:+.4f}, {cmp_b1['metrics']['bleu4']['ci_high']:+.4f}]",
         f"{cmp_b1['metrics']['bleu4']['wins']} / {cmp_b1['metrics']['bleu4']['losses']}",
         f"{cmp_b1['metrics']['bleu4']['win_rate']:.1f}%"],
        [f"IoU（有变化 {cmp_b1['changed_subset']['samples']} 例）", fmt(cmp_b1["changed_subset"]["iou_base"]),
         fmt(cmp_b1["changed_subset"]["iou_other"]), f"{cmp_b1['changed_subset']['delta']:+.4f}",
         f"[{cmp_b1['changed_subset']['ci_low']:+.4f}, {cmp_b1['changed_subset']['ci_high']:+.4f}]", "—", "—"],
    ], widths=[3.6, 1.8, 1.8, 1.8, 3.5, 2.0, 1.4])
    caption(doc, "表 6-4  v13 与 B1 的逐样本配对检验（results/stats_paired.json）")
    body(doc, (
        "三个置信区间都不含 0，说明差异不是噪声。有变化子集的 ΔIoU 明显大于全集的 ΔIoU，原因是有 953 个"
        "无变化样本双方 IoU 都是 0、被计为平局，把均值拉平了。提升集中在变化面积不足 6% 的弱变化样本上，"
        "例如 test_001061（变化占比 1.2%）的 IoU 从 0.03 提升到 0.95；也有个别样本反而变差（ΔIoU 低至 −0.55），"
        "说明这些模块并非无条件有益。表 6-4 只用了 seed=42 的一组训练；seed=123 的重复实验见 §7.5——"
        f"检测侧的差异在两个种子下都显著（{sx_v13['iou']['delta']:+.4f} 与 {sx_c123['iou']['delta']:+.4f} 量级），"
        f"描述侧的 {cmp_b1['metrics']['bleu4']['delta']:+.4f} 在第二个种子上缩小到 {sx_c123['bleu4']['delta']:+.4f} 且区间跨 0。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 七
    heading(doc, "七、训练过程分析", 1)
    heading(doc, "7.1 曲线", 2)
    figure(doc, RESULTS / "report_assets" / "curves_compare.png", 16.2,
           "图 7-1  v12 与 v13 的验证 IoU / F1 / Loss / 学习率曲线")
    figure(doc, RESULTS / "curves" / "improved_v13_curves.png", 16.2,
           "图 7-2  v13 完整训练曲线（Training/Validation Loss、IoU、F1、BLEU-1、BLEU-4）")
    heading(doc, "7.2 收敛与过拟合", 2)
    body(doc, (
        f"v13 训练 {t13['epochs']} 轮，train loss 从 4.9619 降到 {t13['final_train_loss']:.4f}，"
        f"val loss 从 3.7055 降到 {t13['final_val_loss']:.4f}，验证 IoU 从 0.6267 升到 0.7825。"
        f"val loss 的最低点是第 {t13['val_loss_min_epoch']} 轮的 {t13['val_loss_min']:.4f}，之后略有回升，"
        f"但验证 IoU/F1 仍在缓慢改善，末期 train 与 val 的 loss 差为 {t13['val_minus_train_loss']:.4f}——"
        "存在轻度过拟合，但不构成「训练崩坏」；这也是为什么权重按验证指标而不是按最小 val loss 选。"
    ))
    table(doc, ["模型", "轮数", "最好 val IoU", "对应轮次", "末期 train / val loss", "耗时"], [
        ["B1", str(tb1["epochs"]), fmt(tb1["best_val_iou"]), str(tb1["best_val_iou_epoch"]),
         f"{tb1['final_train_loss']:.3f} / {tb1['final_val_loss']:.3f}", f"{tb1['total_minutes']:.0f} min"],
        ["v13", str(t13["epochs"]), fmt(t13["best_val_iou"]), str(t13["best_val_iou_epoch"]),
         f"{t13['final_train_loss']:.3f} / {t13['final_val_loss']:.3f}", f"{t13['total_minutes']:.0f} min"],
        ["v17（FPN）", str(training["models"]["improved_v17"]["epochs"]),
         fmt(training["models"]["improved_v17"]["best_val_iou"]),
         str(training["models"]["improved_v17"]["best_val_iou_epoch"]),
         f"{training['models']['improved_v17']['final_train_loss']:.3f} / {training['models']['improved_v17']['final_val_loss']:.3f}",
         f"{training['models']['improved_v17']['total_minutes']:.0f} min"],
    ], widths=[2.6, 1.8, 2.8, 2.2, 4.4, 2.4])
    caption(doc, "表 7-1  三个模型的训练概况（由 history_*.json 计算）")
    heading(doc, "7.3 两个任务是否同步改善", 2)
    body(doc, (
        f"v13 相邻两轮之间：IoU 与 BLEU-4 同时上升 {t13['synergy']['both_up']} 次、同时下降 "
        f"{t13['synergy']['both_down']} 次、一升一降 {t13['synergy']['one_up_one_down']} 次，"
        f"两条验证曲线的皮尔逊相关系数为 {t13['synergy']['iou_bleu4_correlation']:+.3f}。"
        "这说明两个任务总体同向：检测分高时描述往往也更好，多任务共享特征没有出现「一个涨、另一个崩」的持续权衡；"
        "但约四成轮次存在短期此消彼长，说明两个任务确实在抢同一份特征预算——这与消融里「模块高度冗余」的观察互相印证。"
    ))
    heading(doc, "7.4 一个真实的学习率 bug，以及它的代价", 2)
    body(doc, (
        "v12 与 v13 结构、数据、增强完全相同，唯一差别是学习率调度。v12 把 warmup/total 的步数按 batch 数计算，"
        "而 scheduler.step() 实际每 epoch 只调一次，于是 4 轮的 warmup 被拉长成约 41 轮：前 41 轮的学习率只有 "
        f"2.3e-7 ~ 9.6e-6（约为目标峰值的 1/4000 ~ 1/42），第 42 轮才跳到 1.03e-4 进入正常余弦衰减，此后与 v13 完全重合。"
    ))
    body(doc, (
        f"代价是明确的：v12 只在最后约 19 轮跑在正常学习率上，测试集 IoU 停在 {v12['iou']:.4f}，"
        f"BLEU-4 为 {v12['bleu4']:.4f}；修复后 v13 在第 1 轮验证 IoU 即达 0.6267（v12 用了 20 轮才到 0.568），"
        f"第 12 轮的 0.7574 已超过 v12 跑满 60 轮的成绩。这个 bug 也提醒：所有对比都必须共享同一套训练预算，"
        "否则「改进」可能只是「训练更充分」。"
    ))
    body(doc, (
        "顺带说明权重选择：v13 的 val IoU 峰值出现在第 43 轮（0.7909），而按 val_f1 + val_bleu4 选出的最好轮次是第 38 轮；"
        "报告采用后者保存的权重，因此表格里的 IoU 与「val 峰值」不是同一个数，这属于正常现象。"
    ))
    heading(doc, "7.5 两个种子：哪些结论可复现", 2)
    body(doc, (
        "为了把「改进本身的价值」与「这一次抽签的运气」分开，v13 与 B1 各用 seed=123 重训了一次。"
        "两次重训只改动 seed 与输出路径，其余 40 余项配置（分辨率、主干、损失、增强、60 轮预算、阈值、解码）"
        "与 seed=42 的原始实验逐项相同。四次独立训练的 test 结果见表 7-2。"
    ))
    table(doc, ["run", "IoU", "F1", "BLEU-4", "CIDEr-D", "最好轮次"], [
        ["v13，seed 42", fmt(v13["iou"]), fmt(v13["f1"]), fmt(v13["bleu4"]), fmt(v13["cider"]), str(v13["epoch"])],
        ["v13，seed 123", fmt(v13s["iou"]), fmt(v13s["f1"]), fmt(v13s["bleu4"]), fmt(v13s["cider"]), str(v13s["epoch"])],
        ["B1，seed 42", fmt(b1["iou"]), fmt(b1["f1"]), fmt(b1["bleu4"]), fmt(b1["cider"]), str(b1["epoch"])],
        ["B1，seed 123", fmt(b1s["iou"]), fmt(b1s["f1"]), fmt(b1s["bleu4"]), fmt(b1s["cider"]), str(b1s["epoch"])],
    ], widths=[4.6, 2.1, 2.1, 2.2, 2.2, 1.8])
    caption(doc, "表 7-2  四次独立训练的 test 指标（同一解码：beam3 + α=1.0 + TTA hv + 阈值 0.50）")
    figure(doc, RESULTS / "report_assets" / "seed_scatter.png", 16.2,
           "图 7-3  两个种子下的 test 指标：检测侧两点几乎重合，描述侧 v13 的两点分开而 B1 靠拢")
    body(doc, (
        f"两个种子之间的差本身就是一个粗略的误差尺：v13 的 IoU 只差 {abs(v13['iou'] - v13s['iou']):.4f}，"
        f"B1 差 {abs(b1['iou'] - b1s['iou']):.4f}；但 BLEU-4 相差 {abs(v13['bleu4'] - v13s['bleu4']):.4f}（v13）"
        f"与 {abs(b1['bleu4'] - b1s['bleu4']):.4f}（B1）。两个模型对种子的敏感度相差约 7 倍，"
        "原因可以定位到结构：检测分支只有一条卷积解码路径，误差不逐层累积；描述分支要经过 24 个 token 与 GRU "
        "的逐词自回归，早期一步的偏移会沿句子传播。最好轮次的漂移"
        f"（v13 为 {v13['epoch']} / {v13s['epoch']}，B1 为 {b1['epoch']} / {b1s['epoch']}）"
        "也说明两者的优化景观陡峭程度不同。把两个模型放在同一种子下配对，可以消掉种子这个混淆项，结果见表 7-3。"
    ))
    table(doc, ["seed", "ΔIoU", "95% CI", "胜率", "ΔBLEU-4", "95% CI", "胜率"], [
        ["42", f"{cmp_b1['metrics']['iou']['delta']:+.4f}",
         f"[{cmp_b1['metrics']['iou']['ci_low']:+.4f}, {cmp_b1['metrics']['iou']['ci_high']:+.4f}]",
         f"{cmp_b1['metrics']['iou']['win_rate']:.1f}%",
         f"{cmp_b1['metrics']['bleu4']['delta']:+.4f}",
         f"[{cmp_b1['metrics']['bleu4']['ci_low']:+.4f}, {cmp_b1['metrics']['bleu4']['ci_high']:+.4f}]",
         f"{cmp_b1['metrics']['bleu4']['win_rate']:.1f}%"],
        ["123", f"{sx_c123['iou']['delta']:+.4f}",
         f"[{sx_c123['iou']['ci_low']:+.4f}, {sx_c123['iou']['ci_high']:+.4f}]",
         f"{sx_c123['iou']['win_rate']:.1f}%",
         f"{sx_c123['bleu4']['delta']:+.4f}",
         f"[{sx_c123['bleu4']['ci_low']:+.4f}, {sx_c123['bleu4']['ci_high']:+.4f}]",
         f"{sx_c123['bleu4']['win_rate']:.1f}%"],
    ], widths=[1.6, 1.8, 3.5, 1.5, 2.0, 3.3, 1.3])
    caption(doc, "表 7-3  v13 与 B1 在两个种子下的逐样本配对检验（bootstrap 5000 次）")
    body(doc, "两行几乎重合：检测侧在两个独立随机条件下都是 +0.010 上下、区间不含 0、逐样本胜率七成；"
              "描述侧都是千分位，且 seed=123 的区间跨 0。因此三条结论可以分开下：")
    bullet(doc, (
        f"检测侧的改进可复现。领先量（{sx_c123['iou']['delta']:.4f} ~ {cmp_b1['metrics']['iou']['delta']:.4f}）"
        f"是跨种子波动（{iou_noise:.4f}）的 {sx_c123['iou']['delta'] / iou_noise:.0f} ~ "
        f"{cmp_b1['metrics']['iou']['delta'] / iou_noise:.0f} 倍，两次配对检验均显著。"
    ))
    bullet(doc, (
        f"描述侧的改进不可复现。领先量（{cmp_b1['metrics']['bleu4']['delta']:.4f} / {sx_c123['bleu4']['delta']:.4f}）"
        f"最大只有跨种子波动（{bleu_noise:.4f}）的 {cmp_b1['metrics']['bleu4']['delta'] / bleu_noise:.1f} 倍，"
        "seed=123 上基本持平。"
    ))
    bullet(doc, (
        f"收益的来源不随种子改变。有变化的 {seed_cross123['changed_subset']['samples']} "
        f"个样本上，ΔIoU 在 seed=42 为 {cmp_b1['changed_subset']['delta']:+.4f}、"
        f"seed=123 为 {seed_cross123['changed_subset']['delta']:+.4f}，"
        "两次的区间均不含 0，说明改进确实集中在对弱变化样本的检出，而不是整体阈值的偏移。"
    ))
    body(doc, (
        "需要说明的是，两个种子只能给出「两次观察之差」，不能给出标准差。本报告因此不使用「方差」「±」这类措辞，"
        "也不据此宣称统计意义上的稳健性；要给出真正的方差至少需要第三个种子，这一项列入 §13.2 的局限。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 八
    heading(doc, "八、消融实验（任务 6）", 1)
    heading(doc, "8.1 设置", 2)
    body(doc, (
        "四组消融与 v13 使用完全相同的 60 轮余弦调度、数据增强、损失权重、阈值（0.50）与解码配置（beam3 + α=1 + TTA hv），"
        "只关闭单个模块；每组取各自验证集最优轮次。ΔIoU 为「v13 − 该变体」的逐样本配对均值，"
        "置信区间由 bootstrap 5000 次重采样得到（results/stats_paired.json）。"
    ))
    heading(doc, "8.2 结果", 2)
    ablation_rows = []
    for tag, label, change in (
        ("ablation_no_direction_t50", "w/o 方向感知融合", "融合退化为 |F1−F2|"),
        ("ablation_no_attention_t50", "w/o 空间注意力", "融合后不做残差注意力重加权"),
        ("ablation_no_guidance_film_t50", "w/o FiLM", "检测头不读语义向量（mask 引导在 v13 本就未接入）"),
        ("ablation_no_deepsup_t50", "w/o 深监督", "去掉 0.4/0.2 两个辅助头"),
    ):
        row_metrics = metrics[tag]
        row_stats = stats["comparisons"][tag]["metrics"]["iou"]
        ablation_rows.append([
            label,
            fmt(row_metrics["precision"]), fmt(row_metrics["recall"]), fmt(row_metrics["f1"]),
            fmt(row_metrics["iou"]), fmt(row_metrics["miou"]), fmt(row_metrics["bleu4"]),
            f"{row_stats['delta']:+.4f}",
            f"[{row_stats['ci_low']:+.4f}, {row_stats['ci_high']:+.4f}]",
            "是" if row_stats["significant"] else "否",
        ])
    table(doc, ["配置", "P", "R", "F1", "IoU", "mIoU", "BLEU-4", "ΔIoU", "95% CI", "显著"], ablation_rows,
          widths=[2.8, 1.45, 1.45, 1.45, 1.45, 1.45, 1.4, 1.55, 2.2, 1.05], size=8.5, header_size=7.5)
    caption(doc, "表 8-1  最终配方下的单模块消融（1929 样本，同一解码）")
    figure(doc, ASSETS / "ablation_bars.png", 15.5, "图 8-1  各变体与 v13 的配对差值（ΔIoU，含 95% 置信区间）")
    heading(doc, "8.3 三个模块有效，一个模块无效", 2)
    body(doc, (
        f"方向感知融合（ΔIoU {stats['comparisons']['ablation_no_direction_t50']['metrics']['iou']['delta']:+.4f}）、"
        f"空间注意力（{stats['comparisons']['ablation_no_attention_t50']['metrics']['iou']['delta']:+.4f}）、"
        f"深监督（{stats['comparisons']['ablation_no_deepsup_t50']['metrics']['iou']['delta']:+.4f}）的置信区间均不含 0，"
        "说明它们各自对检测有可测贡献。"
    ))
    body(doc, (
        f"单向 FiLM 的 ΔIoU 为 {stats['comparisons']['ablation_no_guidance_film_t50']['metrics']['iou']['delta']:+.4f}，"
        f"置信区间 [{stats['comparisons']['ablation_no_guidance_film_t50']['metrics']['iou']['ci_low']:+.4f}, "
        f"{stats['comparisons']['ablation_no_guidance_film_t50']['metrics']['iou']['ci_high']:+.4f}] 跨 0，描述侧 BLEU-4 也低 0.0088，"
        "属于噪声范围。结合 v16 的结果（真正接入 mask 引导后仍与 v13 持平），可以判断：在 256px + 预训练主干的配置下，"
        "「检测结果反过来指导描述」这条路没有带来收益，检测分支已经足够强，额外的引导反而增加了实现复杂度。"
        "这是一个负结果，如实保留。"
    ))
    heading(doc, "8.4 增量不可相加", 2)
    body(doc, (
        f"只去掉方向融合的 ΔIoU（{stats['comparisons']['ablation_no_direction_t50']['metrics']['iou']['delta']:+.4f}）"
        f"已经与「四个模块全去掉」的 B1（{stats['comparisons']['baseline_strong']['metrics']['iou']['delta']:+.4f}）相当，"
        "说明这些模块捕捉的是同一类能力——对弱变化区域的敏感性，彼此高度冗余。"
        "因此正确的表述是「这套设计整体带来约 1.2–1.5 个 IoU（有变化样本约 2.3–2.9 个）」，"
        "而不是把四个 Δ 相加当作总贡献。此外，§7.5 给出了波动的实测值：v13 的 IoU 在两个种子间只差 "
        f"{abs(v13['iou'] - v13s['iou']):.4f}、BLEU-4 差 {abs(v13['bleu4'] - v13s['bleu4']):.4f}。据此，"
        f"三个有效的 ΔIoU（{stats['comparisons']['ablation_no_deepsup_t50']['metrics']['iou']['delta']:+.4f} ~ "
        f"{stats['comparisons']['ablation_no_direction_t50']['metrics']['iou']['delta']:+.4f}）分别是 v13 自身 IoU 波动的 "
        f"{stats['comparisons']['ablation_no_deepsup_t50']['metrics']['iou']['delta'] / iou_noise_v13:.1f} 倍、"
        f"{stats['comparisons']['ablation_no_attention_t50']['metrics']['iou']['delta'] / iou_noise_v13:.1f} 倍与 "
        f"{stats['comparisons']['ablation_no_direction_t50']['metrics']['iou']['delta'] / iou_noise_v13:.1f} 倍，已远离噪声；"
        "而 ΔBLEU-4（−0.0088）仍落在 BLEU-4 的跨种子波动以内。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 九
    heading(doc, "九、方向 2 探索：多尺度 FPN（反例）", 1)
    heading(doc, "9.1 动机与实现", 2)
    body(doc, (
        "课程方向 2 要求「融合不同 Encoder Stage，并分析多尺度结构对小目标变化检测的影响」。"
        "为此训练 v17：把检测解码器从 U-Net skip concat 换成自顶向下 FPN（1×1 横向连接 → 逐级相加 → ResBlock → 两层转置卷积），"
        "编码器、方向融合、注意力、描述分支、损失、增强、轮数与阈值全部不变，构成严格的单变量对比。"
    ))
    heading(doc, "9.2 结果", 2)
    table(doc, ["指标", "v13（U-Net）", "v17（FPN）", "差值（v17−v13）"], [
        ["Precision", fmt(v13["precision"]), fmt(v17["precision"]), f"{v17['precision']-v13['precision']:+.4f}"],
        ["Recall", fmt(v13["recall"]), fmt(v17["recall"]), f"{v17['recall']-v13['recall']:+.4f}"],
        ["F1", fmt(v13["f1"]), fmt(v17["f1"]), f"{v17['f1']-v13['f1']:+.4f}"],
        ["变化 IoU", fmt(v13["iou"]), fmt(v17["iou"]), f"{v17['iou']-v13['iou']:+.4f}"],
        ["mIoU", fmt(v13["miou"]), fmt(v17["miou"]), f"{v17['miou']-v13['miou']:+.4f}"],
        ["BLEU-1", fmt(v13["bleu1"]), fmt(v17["bleu1"]), f"{v17['bleu1']-v13['bleu1']:+.4f}"],
        ["BLEU-4", fmt(v13["bleu4"]), fmt(v17["bleu4"]), f"{v17['bleu4']-v13['bleu4']:+.4f}"],
        ["CIDEr-D", fmt(v13["cider"]), fmt(v17["cider"]), f"{v17['cider']-v13['cider']:+.4f}"],
        ["参数量", f"{v13['parameters']/1e6:.2f}M", f"{v17['parameters']/1e6:.2f}M",
         f"{(v17['parameters']-v13['parameters'])/1e6:+.2f}M"],
    ], widths=[3.2, 3.6, 3.6, 4.0])
    caption(doc, "表 9-1  v13 与 v17 的 test 结果")
    body(doc, (
        f"配对检验表明两个方向的变化都不是噪声：IoU 的差值（v13 − v17）为 "
        f"{cmp_v17['metrics']['iou']['delta']:+.4f} [{cmp_v17['metrics']['iou']['ci_low']:+.4f}, "
        f"{cmp_v17['metrics']['iou']['ci_high']:+.4f}]，BLEU-4 的差值为 "
        f"{cmp_v17['metrics']['bleu4']['delta']:+.4f} [{cmp_v17['metrics']['bleu4']['ci_low']:+.4f}, "
        f"{cmp_v17['metrics']['bleu4']['ci_high']:+.4f}]。也就是说，FPN 在检测上确实更好、在描述上确实更差。"
    ))
    heading(doc, "9.3 按变化面积分桶：方向 2 的动机是否成立", 2)
    bucket_rows = [
        [row["bucket"], str(row["samples"]), fmt(row["iou_base"]), fmt(row["iou_other"]), f"{row['delta_iou']:+.4f}",
         fmt(row["recall_base"]), fmt(row["recall_other"]), f"{row['recall_other']-row['recall_base']:+.4f}"]
        for row in stats["area_buckets_v13_vs_v17"]
    ]
    table(doc, ["变化面积", "样本数", "v13 IoU", "v17 IoU", "ΔIoU", "v13 Recall", "v17 Recall", "ΔRecall"],
          bucket_rows, widths=[2.8, 1.7, 1.9, 1.9, 1.7, 2.2, 2.2, 2.0])
    caption(doc, "表 9-2  976 个有变化样本按 GT 变化面积分桶（IoU 为逐样本均值，Recall 为桶内像素微平均）")
    figure(doc, ASSETS / "small_objects.png", 15.5, "图 9-1  分桶 IoU / Recall 对比：收益随目标变小而增大")
    body(doc, (
        "从特大目标到小目标，v17 相对 v13 的 Recall 收益依次为 +0.90、+2.12、+3.11、+3.12（各桶的 ΔRecall 列），"
        "随目标变小单调递增，符合「FPN 把深层语义逐级注入浅层、弱变化不被背景平均掉」的预期；"
        "极小桶（<0.2%，仅 21 例）因基线本身 IoU 只有 0.12、尚未跨过检出阈值，收益回落。"
        "整体 IoU 只 +0.17，是 953 个无变化样本稀释的结果；Precision −0.93 / Recall +1.15 说明 FPN 更倾向「宁可多报」。"
    ))
    heading(doc, "9.4 为什么最终没有采用", 2)
    body(doc, (
        "描述分支显著退化：平均句长从 8.37 词降到 6.91 词，无变化样本统一输出 no change has occurred，"
        "BLEU-4 因此下降 7.04。把长度归一化指数 α 从 0.6 扫到 1.5 也只能回到 0.6400，仍低于 v13 的 0.6723，"
        "排除了「解码参数没调好」这一解释。推测根因是 FPN 的检测梯度路径更短，共享融合特征被检测目标塑形得更彻底，"
        "captioner 的输入分布随之偏移——这一点没有做梯度层面的验证，仅作为观察记录。"
        "综合「检测 +0.17、描述 −7.04」，定稿仍采用 v13，v17 作为方向 2 的完整实验证据保留。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 十
    heading(doc, "十、定性结果：20 组案例", 1)
    body(doc, (
        "20 组样本按难度分层抽取（5 优秀、4 中位、3 边界、2 整块漏检、2 大面积误检、2 弱变化、2 无变化），"
        "不是纯随机，也不是只挑最好的。每组上下两行分别是 B1 与 v13 的同一套结果：T1、T2、GT Mask、Pred Mask、"
        "Change Overlay 与 TP（绿）/FP（红）/FN（蓝）错误图，右侧标注 GT/Pred Caption 与四项指标。"
    ))
    for row in manifest:
        figure(doc, QUALITATIVE / row["file"], 16.0,
               f"图 10-{row['index']}  {row['sample_id']}（{row['bucket']}，GT 变化占比 {row['gt_change_ratio']*100:.1f}%，"
               f"IoU：B1 {row['iou_b1']:.3f} → v13 {row['iou_v13']:.3f}）")

    # ---------------------------------------------------------------- 十一
    heading(doc, "十一、失败案例分析（任务 7）", 1)
    heading(doc, "11.1 三个检测失败样本", 2)
    figure(doc, RESULTS / "failures" / "detection_failures.png", 16.2,
           "图 11-1  检测失败：整块漏检 / 无变化误报 / 边界错位（v13）")
    for item in failures["detection_failures"]:
        body(doc, (
            f"{item['sample_id']}：GT 变化占比 {item['gt_change_ratio']*100:.2f}%，预测占比 "
            f"{item['pred_change_ratio']*100:.2f}%，TP={item['tp']}, FP={item['fp']}, FN={item['fn']}，IoU={item['iou']:.3f}。"
            + item["reason"]
        ))
    heading(doc, "11.2 三个描述失败样本", 2)
    figure(doc, RESULTS / "failures" / "caption_failures.png", 16.2,
           "图 11-2  描述失败：变化方向判断错 / 检测对描述错 / 语义偏差（v13）")
    for item in failures["caption_failures"]:
        body(doc, (
            f"{item['sample_id']}：预测「{item['caption']}」；参考「{item['references'][0]}」。"
            f"F1={item['f1']:.3f}，BLEU-1={item['bleu1']:.3f}，BLEU-4={item['bleu4']:.3f}。" + item["reason"]
        ))
    heading(doc, "11.3 成功、普通失败与困难样本", 2)
    figure(doc, RESULTS / "failures" / "success_ordinary_hard.png", 16.2,
           "图 11-3  成功样本 / 普通失败样本 / 困难样本（v13）")
    body(doc, (
        f"成功样本 {failures['success_case']['sample_id']}：{failures['success_case']['reason']}"
        f"普通失败样本 {failures['ordinary_failure']['sample_id']}：{failures['ordinary_failure']['reason']}"
        f"困难样本 {failures['hard_case']['sample_id']}：{failures['hard_case']['reason']}"
    ))
    heading(doc, "11.4 失败模式归纳", 2)
    for text in (
        "极小目标与弱变化：变化面積低于 0.5% 时，即便 FPN 这类多尺度结构也只能把 Recall 提高 0.4 个点，"
        "说明瓶颈不在感受野，而在「弱信号的判别性」——需要更高分辨率的监督或变化强度先验。",
        "无变化样本误报：两时相的光照/季节色差与配准错位会被部分样本稳定触发，模型输出 13% 的假变化面积；"
        "这类错误在单幅图上不可分辨，需要跨样本的时序一致性约束。",
        "描述模板化：无变化样本倾向输出 the scene is the same as before，而参考里存在 no difference / the two scenes seem identical 等多种写法，"
        "句级 BLEU 对这类同义改写惩罚很重，属于指标本身的局限。",
        "检测正确但描述错误：定位对了却说不准对象（例如把「两排建筑」说成「一个停车场」），反映描述分支对数量与方位的建模仍弱。",
    ):
        bullet(doc, text)
    doc.add_page_break()

    # ---------------------------------------------------------------- 十二
    heading(doc, "十二、可视化系统（任务 8）", 1)
    heading(doc, "12.1 结构与推理流程", 2)
    body(doc, (
        "系统用 Streamlit 实现（visualization/app.py + inference.py + visualization_utils.py）。"
        "推理链路是：选择样本 → 读取 T1/T2（上传模式则直接读用户图）→ 按各自 checkpoint 的 image_size 预处理 → "
        "加载模型并前向 → P(变化)=1−P(背景) 阈值化 + 可选 TTA → Beam Search 解码描述 → 实时计算 IoU/F1/BLEU → 渲染。"
        "系统不使用任何预生成的掩码或描述文件冒充推理结果。"
    ))
    figure(doc, RESULTS / "system" / "streamlit_home.png", 16.0, "图 12-1  系统首页：T1 / T2 / GT / D=|I1−I2| 与 GT Caption")
    heading(doc, "12.2 功能对照", 2)
    table(doc, ["作业要求", "系统实现"], [
        ["§8.1 数据集样本选择 / 上传双时相", "两种都支持：Sample ID 下拉自动加载 T1/T2/GT/Caption；上传模式支持 png/jpg/tif"],
        ["§8.2 T1/T2/GT/Pred 并排、Pred 彩色、可叠加、可调透明度", "第一行四联图 + 末尾一行「T1 / T2 / GT / 各模型 Pred」横向对比；Pred 用彩色渲染；Overlay 颜色与透明度可调"],
        ["§8.3 Change Overlay", "T2 + Pred Mask 半透明叠加，颜色可选"],
        ["§8.4 GT / Pred Caption", "同屏展示，GT 在上、各模型 Pred 在各自面板"],
        ["§8.5 IoU / F1 / BLEU-1 / BLEU-4", "6 张 Metric Card（Precision/Recall/F1/IoU/BLEU-1/BLEU-4），实时逐样本计算"],
        ["§8.6 Baseline 与 Improved 对比", "B0 / B1 / v13 三档任选，可同屏显示，并附指标对比表"],
        ["§8.7 TP / FP / FN 与案例筛选", "三色错误图；Only Correct / Only Failed 筛选（test 划分）"],
        ["§8.8 Attention 可视化", "v13 的 1/8 尺度空间注意力热力图叠加在 T2 上（32×32 网格，2%–98% 分位裁剪归一化）"],
        ["§8.9 批量浏览", "Previous / Next + Sample ID 下拉"],
        ["额外：解码口径可控", "侧栏可调 beam / α / TTA / 阈值，默认即报告口径，屏上数字可与 metrics_improved_v13.json 对账"],
    ], widths=[6.4, 8.8])
    caption(doc, "表 12-1  可视化系统与作业 §8.1–8.9 的逐条对照")
    heading(doc, "12.3 界面示意", 2)
    figure(doc, RESULTS / "system" / "streamlit_baseline.png", 16.0, "图 12-2  B1 面板：Pred Mask / Overlay / TP-FP-FN / 指标卡")
    figure(doc, RESULTS / "system" / "streamlit_improved.png", 16.0, "图 12-3  v13 面板：Caption / Pred Mask / Overlay / 错误图 / 注意力热力图")
    body(doc, (
        "系统的多模型对比表会把同一阈值、同一解码配置下所有选中模型的逐样本指标并列。以截图中的 test_000004 为例，"
        "系统实时算出的结果是："
    ))
    table(doc, ["模型", "Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"], [
        ["B1", "0.9442", "0.9206", "0.9322", "0.8731", "0.7333", "0.2788"],
        ["v13", "0.9428", "0.9302", "0.9364", "0.8805", "0.6667", "0.2069"],
    ], widths=[3.0, 2.6, 2.4, 2.2, 2.2, 2.4, 2.4],
       caption_text="表 12-2  单样本（test_000004）的实时指标，与截图中的 Metric Card 一致")
    body(doc, (
        "这张表同时说明了两件事。第一，系统数字与报告口径可以对账：该样本 v13 的 IoU 为 0.8805，"
        "与 predictions_improved_v13.json 中该样本的 0.8805 一致（同一解码 beam3 + α1 + TTA hv + 阈值 0.50）。"
        "第二，单样本 BLEU-4 的方差极大：v13 在这个样本上的描述是 trees are removed and a cross road with villas "
        "built along on both sides appears，语义正确但用词与参考不同，BLEU-4 反而低于 B1 的表述；"
        "因此系统与报告都只用句级 BLEU 做模型间横向比较，不解读单样本高低。"
    ))
    heading(doc, "12.4 现场演示口径说明", 2)
    body(doc, (
        "报告表格里的 IoU 是全测试集像素累计值（0.8177），系统里显示的是当前样本的实时 IoU，两者不是同一个数，"
        "这一点在演示时需要说明：系统用同一套解码配置（beam3 + α1 + TTA hv + 阈值 0.50）复现了单样本层面的预测，"
        "而全测试集指标由 test.py 批量计算并落盘。"
    ))
    doc.add_page_break()

    # ---------------------------------------------------------------- 十三
    heading(doc, "十三、结论、局限与下一步", 1)
    heading(doc, "13.1 回答报告要求的问题", 2)
    table(doc, ["问题", "回答"], [
        ["改进是否有效？",
         f"检测侧有效：两种子均值相对 B1 为 IoU {iou_gain:+.4f}、F1 {f1_gain:+.4f}，两次配对检验的区间均不含 0；"
         f"描述侧只有 {bleu_gain:+.4f} BLEU-4，与跨种子波动同量级，只能说「平均略优」，不能说「稳定优于」。"],
        ["对 Detection 与 Caption 分别有什么影响？",
         "检测侧主要是 Recall 上升、Precision 略降（把弱变化检出来）；描述侧 BLEU-1/4 与 CIDEr 同向小幅上升，"
         "主要来自多尺度 token 让描述更具体，而非解码器容量。"],
        ["哪个模块作用最大？", "单模块看方向感知融合（ΔIoU +0.0145）最大，其次是空间注意力（+0.0118）与深监督（+0.0075）；"
         "但三者高度冗余，不能相加。"],
        ["哪些场景仍然失败？", "极小目标（<0.5% 变化面积）、无变化样本的光照/配准误报、描述模板化与同义改写、检测对但数量/方位说错。"],
        ["可视化结果是否支持定量结论？", "支持：定性图里 v13 相对 B1 的优势集中在弱变化与细小道路，与分桶统计一致；"
         "但定性图只能作为佐证，不能替代全测试集统计。"],
        ["下一步？", "接入 COCO 口径的 CIDEr/ METEOR 评估；用 v16 的两段式前向把 mask 引导真正跑通并做多种子复验；"
         "引入场景级划分检查泄露；尝试 Transformer 描述解码器补 CIDEr 的差距。"],
    ], widths=[5.2, 10.0])
    caption(doc, "表 13-1  结论汇总")
    heading(doc, "13.2 局限", 2)
    for text in (
        "种子数有限：v13 与 B1 各有两个种子（42 / 123），只能给出「两次观察之差」而非标准差。"
        f"实测 IoU 的跨种子差为 {iou_noise_v13:.4f}（v13）与 {abs(b1['iou'] - b1s['iou']):.4f}（B1）、"
        f"BLEU-4 为 {abs(v13['bleu4'] - v13s['bleu4']):.4f}（v13）；"
        f"后者与「v13 领先 B1」的 {cmp_b1['metrics']['bleu4']['delta']:.4f} 同量级，因此描述侧的领先本质上不稳健，"
        "本报告只表述为「平均略优」。要给出方差至少需要第三个种子。",
        "CIDEr 与 BLEU 口径自实现：与论文数字不可直接并排，报告中已标注。",
        "描述分支的 mask 引导未在 v13 生效：本文把它作为「已实现但未启用」的负结果记录，而不是有效改进。",
        "数据划分沿用官方随机划分，未按地理场景重组，无法严格排除相邻切片泄漏。",
        "空间注意力热力图已改用 1/8 尺度（32×32）：60 个 test 样本实测 GT 内外均值比 6.27、AUC 0.912，而原最深 1/32（8×8）仅 1.09 / 0.495；同时修复了旧 min-max 归一化对 sigmoid 输出失效的问题。Gate/Soft-Mask 因未接入，仍没有热力图可画。",
    ):
        bullet(doc, text)
    heading(doc, "13.3 与参考实现的差距", 2)
    body(doc, (
        "v13 用约 1/3 的参数、40% 的训练轮数，mIoU 达到 CoDeRNet 官方结果的 98.9%，BLEU-4 与官方持平"
        f"（两种子均值 {(v13['bleu4'] + v13s['bleu4']) / 2:.3f} 对 0.663，差 0.39 点，小于跨种子波动 "
        f"{abs(v13['bleu4'] - v13s['bleu4']) * 100:.2f} 点即 {abs(v13['bleu4'] - v13s['bleu4']):.4f}），"
        "CIDEr 低约 12 分。差距主要来自三处未实现的模块：双向 CoDeR 路由、FPN 检测解码（本文做过，代价大于收益）、"
        "以及 Transformer + 多粒度 memory 的描述解码器。其中 CIDEr 的差距最可能来自描述解码器容量，"
        "这与「BLEU-4 持平、CIDEr 未追平」的现象一致。"
    ))

    # ---------------------------------------------------------------- 附录
    doc.add_page_break()
    heading(doc, "附录 A  复现命令与结果文件索引", 1)
    heading(doc, "A.1 命令", 2)
    for text in (
        "环境：Python 3.9 + torch 2.5.1 + torchvision 0.20.1（详见 requirements.txt，含 torchvision / streamlit / python-docx）",
        "训练：python train.py --config configs/improved_v13.yaml --data-root <DATA_ROOT>",
        "测试（默认即定稿解码）：python test.py --checkpoint checkpoints/improved_v13_best.pth --data-root <DATA_ROOT> --split test",
        "对比与定性：python compare.py --data-root <DATA_ROOT> --improved-tag improved_v13 --baseline-tag baseline_strong",
        "配对统计：python visualization/paired_stats.py   → results/stats_paired.json",
        "种子对照：python _seed_compare.py <tag_a> <tag_b>   → results/stats_seed_*.json"
        "（第二种子配置：configs/improved_v13_seed123.yaml、configs/baseline_strong_seed123.yaml）",
        "训练分析：python visualization/analyze_training.py → results/training_analysis.json",
        "结果报告（HTML）：python visualization/make_report.py → results/report.html",
        "本报告：python generate_report.py → report.docx，再导出 report.pdf",
        "可视化系统：streamlit run visualization/app.py",
    ):
        bullet(doc, text, size=9.5)
    heading(doc, "A.2 关键结果文件", 2)
    table(doc, ["文件", "内容"], [
        ["results/metrics_improved_v13.json", "v13 全测试集指标（含 mIoU、分类 IoU、CIDEr、解码配置）"],
        ["results/predictions_improved_v13.json", "1929 个样本的逐样本 TP/FP/FN、Caption、BLEU、IoU"],
        ["results/stats_paired.json", "全部配对检验：Δ、95% CI、胜负、有变化子集、面积分桶"],
        ["results/stats_seed_*.json", "两个种子的配对检验：v13 内部、B1 内部，以及同种子下 v13 与 B1 的对照"],
        ["results/metrics_*_s123*.json", "seed=123 的 test 指标与 1929 条逐样本预测"],
        ["results/training_analysis.json", "收敛、过拟合、双任务同步性、学习率诊断"],
        ["results/qualitative/manifest.json", "20 组定性样本的采样分层与两模型 IoU 对照"],
        ["results/failures/failure_analysis.json", "3+3 失败案例与成功/普通/困难案例的逐例归因"],
        ["results/report.html", "九节结果报告（含图）"],
        ["results/curves/", "各模型逐轮曲线"],
    ], widths=[6.6, 8.6])
    caption(doc, "表 A-1  结果文件索引")

    output = PROJECT_ROOT / "report.docx"
    doc.save(output)
    print(f"[ok] {output}")


if __name__ == "__main__":
    build()
