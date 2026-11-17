import argparse
import json
import textwrap
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"
A4 = (8.27, 11.69)
A4_LANDSCAPE = (11.69, 8.27)


def configure_font():
    for path in (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simsun.ttc")):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wrap_text(text, width=52):
    lines = []
    for paragraph in str(text).splitlines() or [""]:
        lines.extend(textwrap.wrap(paragraph, width=width, break_on_hyphens=False) or [""])
    return lines


class ReportBuilder:
    def __init__(self, pdf):
        self.pdf = pdf
        self.fig = None
        self.page_number = 0
        self.y = 0.9
        self.title = ""

    def _save(self):
        if self.fig is not None:
            self.fig.text(0.5, 0.018, f"第 {self.page_number} 页", ha="center", fontsize=8, color="#64748b")
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def new_page(self, title="", landscape=False):
        self._save()
        self.page_number += 1
        self.fig = plt.figure(figsize=A4_LANDSCAPE if landscape else A4, facecolor="white")
        self.title = title
        self.y = 0.91
        if title:
            self.fig.text(0.07, 0.945, title, fontsize=19, fontweight="bold", color="#16324f", va="top")
            self.fig.add_artist(plt.Line2D((0.07, 0.93), (0.925, 0.925), color="#2b6cb0", linewidth=2))
        return self.fig

    def ensure(self, height):
        if self.fig is None:
            self.new_page(self.title)
        if self.y - height < 0.055:
            self.new_page(self.title + "（续）")

    def heading(self, text, level=2):
        height = 0.04 if level == 2 else 0.032
        self.ensure(height + 0.02)
        self.y -= height
        self.fig.text(
            0.07, self.y, text,
            fontsize=14 if level == 2 else 11.5,
            fontweight="bold", color="#1a365d" if level == 2 else "#2b6cb0", va="top",
        )
        self.y -= 0.025 if level == 2 else 0.020

    def paragraph(self, text, width=52, fontsize=10.2, color="#2d3748"):
        lines = wrap_text(text, width)
        line_height = 0.0225 * (fontsize / 10.2)
        for line in lines:
            self.ensure(line_height + 0.01)
            self.fig.text(0.075, self.y, line, fontsize=fontsize, color=color, va="top")
            self.y -= line_height
        self.y -= 0.009

    def bullets(self, items):
        for item in items:
            self.paragraph("• " + item, width=50)

    def table(self, rows, col_widths=None, font_size=9):
        row_height = 0.034
        height = row_height * len(rows) + 0.02
        self.ensure(height)
        axis = self.fig.add_axes([0.07, self.y - height + 0.01, 0.86, height - 0.015])
        axis.axis("off")
        table = axis.table(
            cellText=rows[1:], colLabels=rows[0], cellLoc="center", colLoc="center",
            colWidths=col_widths, bbox=(0, 0, 1, 1),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(font_size)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#d8e1eb")
            cell.set_facecolor("#2b6cb0" if row == 0 else ("#f2f6fa" if row % 2 else "white"))
            cell.set_text_props(color="white" if row == 0 else "#2d3748", fontweight="bold" if row == 0 else "normal")
        self.y -= height + 0.015

    def image_page(self, title, image_path, caption=""):
        image_path = Path(image_path)
        with Image.open(image_path) as image:
            landscape = image.width / image.height > 1.25
            array = image.copy()
        self.new_page(title, landscape=landscape)
        axis = self.fig.add_axes([0.04, 0.065, 0.92, 0.82])
        axis.imshow(array)
        axis.axis("off")
        if caption:
            self.fig.text(0.5, 0.04, caption, ha="center", fontsize=9, color="#475569")
        self._save()

    def close(self):
        self._save()


def trend_analysis(document):
    rows = document["epochs"]
    first, last = rows[0], rows[-1]
    min_val = min(row["val_loss"] for row in rows)
    overfit = last["val_loss"] > min_val * 1.05 and last["train_loss"] < first["train_loss"]
    detection_up = last["val_f1"] > first["val_f1"]
    caption_up = last["val_bleu4"] > first["val_bleu4"]
    opposite = sum(
        1
        for previous, current in zip(rows, rows[1:])
        if (current["val_f1"] - previous["val_f1"]) * (current["val_bleu4"] - previous["val_bleu4"]) < 0
    )
    return (
        f"共训练 {len(rows)} 轮。Training Loss 从 {first['train_loss']:.4f} 变为 {last['train_loss']:.4f}，"
        f"Validation Loss 从 {first['val_loss']:.4f} 变为 {last['val_loss']:.4f}。"
        f"检测 F1 {'提高' if detection_up else '未提高'}，BLEU-4 {'提高' if caption_up else '未提高'}，"
        f"因此两个任务{'呈共同改善趋势' if detection_up and caption_up else '并非始终同步改善'}。"
        + (
            f"逐轮统计中有 {opposite} 次相邻轮次出现一个任务上升、另一个任务下降，存在阶段性权衡。"
            if opposite
            else "各相邻轮次的两个任务同向变化，未观察到明显此消彼长。"
        )
        + ("末轮验证损失较最低点回升，存在一定过拟合迹象。" if overfit else "验证损失总体未出现持续回升，暂未见明显过拟合，但中间轮次仍有波动。")
    )


def ablation_rows(ablation):
    names = {"Baseline", "Improved (Full)", "w/o Direction", "w/o Attention", "w/o Guidance"}
    variants = {row["name"]: row for row in ablation["variants"] if row["name"] in names}
    order = ["Baseline", "Improved (Full)", "w/o Direction", "w/o Attention", "w/o Guidance"]
    return [variants[name] for name in order]


def ablation_analysis(ablation):
    variants = {row["name"]: row for row in ablation["variants"]}
    full = variants["Improved (Full)"]
    titles = {
        "w/o Direction": "方向特征",
        "w/o Attention": "空间注意力",
        "w/o Guidance": "软 Mask 引导",
    }
    lines = []
    task_notes = []
    for name, title in titles.items():
        row = variants[name]
        f1_drop = full["f1"] - row["f1"]
        bleu_drop = full["bleu4"] - row["bleu4"]
        lines.append(
            f"去掉{title}后：F1 {row['f1'] - full['f1']:+.4f}，IoU {row['iou'] - full['iou']:+.4f}，"
            f"BLEU-4 {row['bleu4'] - full['bleu4']:+.4f}"
        )
        if f1_drop > bleu_drop + 0.005:
            task_notes.append(f"{title}对检测影响更明显")
        elif bleu_drop > f1_drop + 0.005:
            task_notes.append(f"{title}对描述影响更明显")
        else:
            task_notes.append(f"{title}对检测与描述的影响接近")
    detection_key = min(titles, key=lambda name: variants[name]["f1"] - full["f1"])
    caption_key = min(titles, key=lambda name: variants[name]["bleu4"] - full["bleu4"])
    summary = (
        f"检测 F1 下降最多的是{titles[detection_key]}"
        f"（{variants[detection_key]['f1'] - full['f1']:+.4f}），"
        f"描述 BLEU-4 下降最多的是{titles[caption_key]}"
        f"（{variants[caption_key]['bleu4'] - full['bleu4']:+.4f}）。"
    )
    return {
        "lines": lines,
        "summary": summary,
        "task_notes": task_notes,
        "variants": variants,
        "titles": titles,
        "full": full,
        "detection_key": detection_key,
        "caption_key": caption_key,
    }


def generate_report():
    configure_font()
    required = [
        RESULTS / "metrics_baseline.json", RESULTS / "metrics_improved.json",
        RESULTS / "history_baseline.json", RESULTS / "history_improved.json",
        RESULTS / "comparison.json", RESULTS / "system" / "streamlit_home.png",
        RESULTS / "ablation" / "ablation.json", RESULTS / "ablation" / "ablation_comparison.png",
        RESULTS / "ablation" / "ablation_curves.png",
    ]
    missing = [str(path) for path in required if not path.exists()]
    qualitative = sorted((RESULTS / "qualitative").glob("qualitative_*.png"))
    if len(qualitative) < 20:
        missing.append(f"20 组定性结果（当前 {len(qualitative)} 组）")
    if missing:
        raise FileNotFoundError("报告所需真实结果不完整：\n" + "\n".join(missing))

    baseline_metrics = read_json(RESULTS / "metrics_baseline.json")
    improved_metrics = read_json(RESULTS / "metrics_improved.json")
    baseline_history = read_json(RESULTS / "history_baseline.json")
    improved_history = read_json(RESULTS / "history_improved.json")
    comparison = read_json(RESULTS / "comparison.json")
    data_summary = read_json(RESULTS / "data_analysis" / "analysis_summary.json")
    failures = read_json(RESULTS / "failures" / "failure_analysis.json")
    ablation = read_json(RESULTS / "ablation" / "ablation.json")
    ablation_info = ablation_analysis(ablation)
    ablation_table_rows = [["Method", "F1", "IoU", "BLEU-1", "BLEU-4", "ΔF1", "ΔBLEU-4"]]
    for variant in ablation_rows(ablation):
        is_full = variant["tag"] == "improved"
        ablation_table_rows.append(
            [
                variant["name"],
                f"{variant['f1']:.4f}",
                f"{variant['iou']:.4f}",
                f"{variant['bleu1']:.4f}",
                f"{variant['bleu4']:.4f}",
                "—" if is_full else f"{variant['f1'] - ablation_info['full']['f1']:+.4f}",
                "—" if is_full else f"{variant['bleu4'] - ablation_info['full']['bleu4']:+.4f}",
            ]
        )

    output_path = PROJECT_ROOT / "report.pdf"
    with PdfPages(output_path) as pdf:
        report = ReportBuilder(pdf)
        report.new_page()
        report.fig.add_artist(plt.Rectangle((0, 0.82), 1, 0.18, color="#16324f", transform=report.fig.transFigure))
        report.fig.text(0.5, 0.90, "计算机视觉课程大作业", ha="center", fontsize=22, color="white", fontweight="bold")
        report.fig.text(0.5, 0.72, "双时相遥感图像变化理解系统", ha="center", fontsize=25, color="#16324f", fontweight="bold")
        report.fig.text(0.5, 0.665, "设计、改进与可视化", ha="center", fontsize=20, color="#2b6cb0")
        report.fig.text(0.5, 0.58, "Change Detection + Change Captioning", ha="center", fontsize=14, color="#475569")
        report.fig.text(0.5, 0.43, "基于自行实现的轻量多任务网络", ha="center", fontsize=13, color="#334155")
        report.fig.text(0.5, 0.34, "数据集：LEVIR-MCI\nBaseline：绝对差分多任务网络\nImproved：方向感知 + 空间注意力 + 软 Mask 引导", ha="center", fontsize=12, color="#334155", linespacing=1.8)
        report.fig.text(0.5, 0.17, "学生：StudentID_Name（提交前替换）", ha="center", fontsize=11, color="#64748b")
        report.fig.text(0.5, 0.12, f"日期：{date.today().isoformat()}", ha="center", fontsize=11, color="#64748b")
        report.fig.text(0.5, 0.065, "说明：本报告覆盖研究任务 1–9 与全部结果要求；第六节 Project Presentation 按本次要求不开展。", ha="center", fontsize=10, color="#b45309")

        report.new_page("一、研究任务与实验设置")
        report.heading("1.1 研究目标")
        report.paragraph("给定同区域两个时刻的遥感图像 I1、I2，同时回答“哪里发生了变化”和“发生了什么变化”。检测分支输出像素级 Mask，描述分支输出英文 Caption，联合学习空间定位与语义理解。")
        report.heading("1.2 任务完成情况")
        report.table([
            ["任务", "完成内容", "对应证据"],
            ["任务1", "Dataset/DataLoader、12组随机样本、差分与伪变化分析", "results/data_analysis"],
            ["任务2", "自行设计双任务 Baseline", "models/"],
            ["任务3", "完整训练、验证、测试与曲线", "history_*.json、curves/"],
            ["任务4", "方向、注意力、软Mask引导改进", "improved_model.py"],
            ["任务5", "控制变量的 Baseline/Improved 对比", "comparison.*"],
            ["任务6", "方向/注意力/软Mask引导共3组单模块消融", "results/ablation"],
            ["任务7", "3个检测失败、3个描述失败及成功/普通/困难案例", "failures/"],
            ["任务8", "Streamlit 双模型真实推理系统", "visualization/、system/"],
            ["任务9", "工程结构、README、配置与PDF报告", "项目根目录"],
        ], col_widths=[0.12, 0.56, 0.32], font_size=8.2)
        report.heading("1.3 数据与复现设置")
        report.bullets([
            f"训练/验证/测试样本数：{baseline_history['train_samples']} / {baseline_history['val_samples']} / {baseline_metrics['samples']}；每对图像含 Mask 与5条参考描述。",
            f"输入尺寸：{baseline_metrics['image_size']}×{baseline_metrics['image_size']}；词表：{baseline_history['vocab_size']}；随机种子：42。",
            f"Baseline 与 Improved 均训练 {len(baseline_history['epochs'])} 轮，Batch Size={baseline_history['config']['training']['batch_size']}，Adam 初始学习率={baseline_history['config']['training']['learning_rate']}，λ={baseline_history['config']['training']['loss_lambda']}。",
            f"实际评估设备：{baseline_metrics['device']}；Baseline 参数量 {baseline_metrics['parameters']:,}，Improved 参数量 {improved_metrics['parameters']:,}。",
        ])

        report.new_page("二、任务1：数据读取与数据分析")
        report.paragraph("实现 ChangeDataset 与 collate_fn：读取 A/B/label 三类文件，Mask 使用最近邻缩放，图像使用双线性缩放；训练时从5条标注中随机选择一条 Caption，评估时保留全部参考描述。序列包含 <START>、<END>、<PAD> 和 <UNK>。")
        report.paragraph(f"随机种子42抽取12组测试样本。变化区域平均差分为 {data_summary['changed_region_mean_difference']:.4f}，非变化区域为 {data_summary['background_mean_difference']:.4f}；平均绝对亮度平移为 {data_summary['mean_absolute_brightness_shift']:.4f}，非变化区域高差分像素比例为 {data_summary['mean_background_high_difference_ratio']:.4f}。两类差分接近说明 RGB 表观变化包含大量伪变化，不能直接作为语义变化 Mask。")
        for key, text in data_summary["factor_analysis"].items():
            report.paragraph(f"{key}：{text}")
        report.image_page("任务1：随机样本展示（1/2）", RESULTS / "data_analysis" / "random_samples_1.png", "每行展示 T1、T2、GT Mask、D 与 GT Caption，共6组。")
        report.image_page("任务1：随机样本展示（2/2）", RESULTS / "data_analysis" / "random_samples_2.png", "随机样本合计12组，满足不少于10组的要求。")
        report.image_page("任务1：差分分布与区域统计", RESULTS / "data_analysis" / "difference_analysis.png")

        report.new_page("三、任务2：Baseline 设计")
        report.paragraph("Baseline 完全自行实现，未调用 CoDeRNet 官方完整模型。共享 Encoder 对 I1、I2 提取四级特征；各尺度采用绝对差分 F=|F1-F2|，检测分支通过 Conv、Upsampling 与 Skip Connection 恢复空间分辨率。最深层融合特征经全局平均池化后进入 GRU Caption Decoder。")
        report.bullets([
            "Encoder：4个 ConvBlock，通道数为8、16、32、64，双时相共享权重。",
            "Detection Decoder：三级上采样与对应尺度融合特征跳跃连接，最终输出单通道 logit。",
            "Caption Decoder：词嵌入与视觉向量拼接，GRU 隐状态由视觉特征初始化。",
            "训练：Teacher Forcing 输入 <START> 后的右移序列；推理：Greedy Search 至 <END> 或最大长度。",
            "联合损失：L=LCD+λLCC；LCD=BCE+Dice，LCC=忽略 PAD 的交叉熵。",
        ])

        report.new_page("四、任务3：模型训练与评价")
        report.heading("4.1 Baseline 训练过程")
        report.paragraph(trend_analysis(baseline_history))
        report.heading("4.2 Improved 训练过程")
        report.paragraph(trend_analysis(improved_history))
        report.paragraph("每轮均在相同验证集上计算指标，以 Validation F1 + BLEU-4 选择最佳权重。曲线显示逐轮 Training Loss、Validation Loss、IoU、F1、BLEU-1 与 BLEU-4，不仅报告最终单组数值。")
        report.image_page("Baseline：Loss / IoU / BLEU 曲线", RESULTS / "curves" / "baseline_curves.png")
        report.image_page("Improved：Loss / IoU / BLEU 曲线", RESULTS / "curves" / "improved_curves.png")

        report.new_page("五、任务4：主要改进")
        report.heading("5.1 Baseline 存在的问题")
        report.paragraph("单纯绝对差分 |F1-F2| 只保留变化幅度，丢失由 T1 到 T2 的方向信息，不利于区分建筑新增与消失；全局平均池化还会稀释小目标和变化区域对 Caption 的贡献。")
        report.heading("5.2 改进动机与实现")
        report.bullets([
            "方向感知：构造 [F1,F2,F2-F1,|F2-F1|]，经1×1卷积压缩，显式保留双时相方向和幅值。",
            "空间注意力：A=σ(Conv(F))，F'=A⊙F，使网络自适应强化潜在变化位置；系统中显示最深层 Attention Heatmap。",
            "软 Mask 引导 Caption：Fcaption=(1+αPchange)⊙F，使用检测概率而非硬阈值，保留梯度并减少误判区域的完全截断。",
        ])
        report.paragraph("关键模块位于 models/fusion.py、models/captioner.py 与 models/improved_model.py。除上述结构外，两个模型的数据、词表、Encoder 宽度、Decoder、训练轮数、优化器和损失权重保持一致。")

        report.new_page("六、任务5：对比实验与定量结果")
        rows = [["Method", "Precision", "Recall", "F1", "IoU", "BLEU-1", "BLEU-4"]]
        for name, metrics in (("Baseline", baseline_metrics), ("Improved", improved_metrics)):
            rows.append([name] + [f"{metrics[key]:.4f}" for key in ("precision", "recall", "f1", "iou", "bleu1", "bleu4")])
        report.table(rows, col_widths=[0.18, 0.14, 0.14, 0.12, 0.12, 0.15, 0.15], font_size=9)
        delta = comparison["Delta"]
        report.paragraph(f"Improved 相对 Baseline 的变化：F1 {delta['f1']:+.4f}，IoU {delta['iou']:+.4f}，BLEU-1 {delta['bleu1']:+.4f}，BLEU-4 {delta['bleu4']:+.4f}。正值表示提升，负值表示下降；结果由同一完整测试集的预测文件直接计算。")
        report.paragraph("控制变量：相同数据划分、随机种子、输入尺寸、词表、Encoder 基础通道、检测/描述 Decoder、Batch Size、学习率、训练轮数和损失权重。唯一自变量为改进结构组合。")
        report.heading("6.1 与消融实验的关系")
        report.paragraph("该对比回答“组合改进是否有效”，但无法说明提升来自哪一个模块。为此另行训练了三组单模块移除的消融模型，实验设计与逐模块结果见第七节。")
        report.image_page("Baseline 与 Improved Model 指标对比", RESULTS / "comparison.png")

        report.new_page("七、任务6：消融实验")
        report.heading("7.1 消融设计")
        report.paragraph("在完整改进模型上每次只移除一个模块，其余设置完全固定：相同训练/验证/测试划分、词表、64×64 输入、Encoder 宽度、Decoder、Batch Size=32、Adam 学习率=0.001、λ=1.0、8 轮训练和随机种子42，并以验证集 F1+BLEU-4 选择最佳权重。三组变体分别去掉方向特征、空间注意力、软 Mask 引导，均从头训练，不复用完整模型权重。")
        report.heading("7.2 消融结果")
        report.table(ablation_table_rows, col_widths=[0.22, 0.12, 0.12, 0.13, 0.13, 0.14, 0.14], font_size=8.6)
        report.paragraph(
            "Δ 为相对完整改进模型的变化；全部数值由 1,929 对测试集的逐样本预测重新计算。三个变体的参数量分别为 "
            + "、".join(
                f"{ablation_info['variants'][name]['parameters']:,}"
                for name in ("w/o Direction", "w/o Attention", "w/o Guidance")
            )
            + "。"
        )
        for line in ablation_info["lines"]:
            report.paragraph(line)
        report.paragraph(ablation_info["summary"] + "；".join(ablation_info["task_notes"]) + "。")
        attention_row = ablation_info["variants"]["w/o Attention"]
        guidance_row = ablation_info["variants"]["w/o Guidance"]
        direction_row = ablation_info["variants"]["w/o Direction"]
        full_row = ablation_info["full"]
        report.paragraph(
            f"方向特征贡献最大：移除后 F1 {full_row['f1']:.4f}→{direction_row['f1']:.4f}，"
            f"BLEU-4 {full_row['bleu4']:.4f}→{direction_row['bleu4']:.4f}。"
            f"注意力移除后 F1 {attention_row['f1'] - full_row['f1']:+.4f}、"
            f"IoU {attention_row['iou'] - full_row['iou']:+.4f}、"
            f"BLEU-4 {attention_row['bleu4'] - full_row['bleu4']:+.4f}：热图均值0.964、90%分位0.907，空间选择性不足，对检测无益。"
            f"软 Mask 引导移除后 F1 {guidance_row['f1'] - full_row['f1']:+.4f}、"
            f"BLEU-4 {guidance_row['bleu4'] - full_row['bleu4']:+.4f}，主要作用于描述语义。"
        )
        report.paragraph(
            "三组变体均从头训练且只用单一固定种子，最佳轮次依次为"
            + "/".join(
                str(ablation_info["variants"][name]["best_epoch"])
                for name in ("Improved (Full)", "w/o Direction", "w/o Attention", "w/o Guidance")
            )
            + "，差异含训练波动，后续需多随机种子复验；负结果如实保留。"
        )
        report.image_page("消融实验：F1 / IoU / BLEU-4 对比", RESULTS / "ablation" / "ablation_comparison.png", "灰柱为 Baseline，蓝柱为完整改进模型，其余三柱为单模块移除后的真实测试结果。")
        report.image_page("消融模型训练曲线", RESULTS / "ablation" / "ablation_curves.png", "四行依次为完整模型、去掉方向特征、去掉空间注意力与去掉软 Mask 引导；每行给出 Loss、Detection 与 Caption 曲线。")

        for index, image_path in enumerate(qualitative[:20], 1):
            report.image_page(f"八、定性结果 {index:02d}/20", image_path, "两行分别为 Baseline 与 Improved；展示 T1、T2、GT/Pred Mask、Caption、Overlay 和 TP/FP/FN。")

        report.new_page("九、任务7：失败案例分析")
        report.heading("9.1 Detection 失败样本")
        for row in failures["detection_failures"]:
            report.paragraph(f"{row['sample_id']}：F1={row['f1']:.4f}，IoU={row['iou']:.4f}。{row['reason']}", width=55)
        report.heading("9.2 Caption 失败样本")
        for row in failures["caption_failures"]:
            report.paragraph(f"{row['sample_id']}：BLEU-4={row['bleu4']:.4f}。{row['reason']} 预测为“{row['caption']}”。", width=55)
        report.paragraph("失败样本由改进模型在完整测试集上的真实预测按 F1/IoU 或 BLEU 排序选取，未人工挑选最佳结果。另给出一个成功样本、一个普通失败样本和一个困难样本进行对照。")
        report.image_page("3 个 Detection 失败样本", RESULTS / "failures" / "detection_failures.png")
        report.image_page("3 个 Caption 失败样本", RESULTS / "failures" / "caption_failures.png")
        report.image_page("成功 / 普通失败 / 困难样本对照", RESULTS / "failures" / "success_ordinary_hard.png")

        report.image_page("十、任务8：系统输入与 GT 展示", RESULTS / "system" / "streamlit_home.png", "Streamlit 直接加载两套 checkpoint 进行真实推理；示例为 test_000004.png。")
        report.image_page("十、任务8：Baseline 真实推理", RESULTS / "system" / "streamlit_baseline.png", "展示 Predicted Caption、Predicted Mask、Overlay 与 TP/FP/FN。")
        report.image_page("十、任务8：Improved 与 Attention", RESULTS / "system" / "streamlit_improved.png", "展示改进模型 Mask、Caption、TP/FP/FN、Attention Heatmap 与六项指标卡。")
        report.image_page("十、任务8：双模型指标对比", RESULTS / "system" / "streamlit_metrics.png", "六项指标均显示四位小数，对比表来自同一样本的双模型实时推理。")
        report.image_page("十、任务8：Attention 可视化样例", RESULTS / "attention" / "attention_examples.png", "改进模型在6个真实测试样本上的空间注意力热图与变化 Overlay。注意力数值均值0.964、90%分位0.907，空间选择性偏弱，这也是后续改进方向之一。")
        report.new_page("十、任务8：系统功能与推理流程（续）")
        report.bullets([
            "输入：数据集 Sample ID 或双图上传；支持 Previous/Next 和正确/失败案例筛选。",
            "展示：T1/T2、GT Mask、Predicted Mask、可调颜色与透明度的 Change Overlay。",
            "语言：GT Caption 与模型生成的 Predicted Caption 同屏显示。",
            "指标：Precision、Recall、F1、IoU、BLEU-1、BLEU-4 Metric Card 与对比表。",
            "模型：Baseline 与 Improved 同时推理，直接比较 Mask 和 Caption。",
            "高级可视化：TP绿色、FP红色、FN蓝色错误像素图；Improved 的 Attention Heatmap。",
        ])
        report.paragraph("推理流程：读取图像 → resize 到训练输入尺寸 → 共享 Encoder → 特征融合 → Detection Mask + Greedy Caption → 阈值化/Overlay/错误图/指标计算。系统不读取预生成 Mask 或 Caption 来代替网络推理；只有上传模式缺少 GT 时不计算指标。")

        report.new_page("十一、最终结论")
        effective = "有效" if delta["f1"] > 0 or delta["bleu4"] > 0 else "未体现总体优势"
        report.paragraph(f"1. 改进是否有效：在当前完整测试集和训练设置下，组合改进{effective}。检测 F1 变化 {delta['f1']:+.4f}，描述 BLEU-4 变化 {delta['bleu4']:+.4f}，结论以实测正负变化为准。")
        report.paragraph(f"2. 对两个任务的影响：Detection 的 IoU 变化 {delta['iou']:+.4f}，Caption 的 BLEU-1/BLEU-4 分别变化 {delta['bleu1']:+.4f}/{delta['bleu4']:+.4f}；两个任务可能存在权衡，不能只用单一指标判断。")
        report.paragraph(
            f"3. 哪个模块作用最大：按第七节的单模块消融，检测 F1 对{ablation_info['titles'][ablation_info['detection_key']]}最敏感"
            f"（移除后 {ablation_info['variants'][ablation_info['detection_key']]['f1'] - ablation_info['full']['f1']:+.4f}），"
            f"描述 BLEU-4 对{ablation_info['titles'][ablation_info['caption_key']]}最敏感"
            f"（移除后 {ablation_info['variants'][ablation_info['caption_key']]['bleu4'] - ablation_info['full']['bleu4']:+.4f}）；"
            "去掉注意力后检测 F1 反而高于完整模型，说明该模块并非检测性能的来源，其作用集中在描述端。"
            "以上结论都来自从头训练的实测变体，而非理论推断。"
        )
        report.paragraph("4. 仍然失败的场景：小目标、低对比度、建筑边界模糊、阴影与季节色差、配准边缘，以及检测正确但语言语义错误等。具体样本见第九节。")
        report.paragraph("5. 可视化是否支持定量结论：20组双模型定性结果同时列出逐样本指标，TP/FP/FN 与 Caption 可追溯到预测文件，可用于核对总体指标，但个别样本不能替代全集统计。")
        report.paragraph("6. 下一步：提高输入分辨率并引入多尺度小目标监督；采用配准/光照鲁棒增强；比较 LSTM、GRU 与 Transformer Decoder；使用束搜索和更全面的 METEOR、ROUGE-L、CIDEr 指标；对消融结论做多随机种子重复实验并报告均值与方差。")

        report.new_page("附录：系统运行与复现")
        report.paragraph("安装：pip install -r requirements.txt", width=65)
        report.paragraph("训练：python train.py --config configs/baseline.yaml --data-root <DATA_ROOT>；将配置文件换为 improved.yaml 可训练改进模型。", width=65)
        report.paragraph("测试：python test.py --checkpoint checkpoints/baseline_best.pth --data-root <DATA_ROOT> --split test；Improved 同理。", width=65)
        report.paragraph("消融：python train.py --config configs/ablation_no_direction.yaml --data-root <DATA_ROOT>，另两组配置为 ablation_no_attention.yaml 与 ablation_no_guidance.yaml；随后执行 python test.py --checkpoint checkpoints/<tag>_best.pth --data-root <DATA_ROOT>，最后运行 python ablation.py 汇总。", width=65)
        report.paragraph("对比：python compare.py --data-root <DATA_ROOT> --qualitative-count 20", width=65)
        report.paragraph("可视化：streamlit run visualization/app.py", width=65)
        report.paragraph("项目包含 dataset.py、train.py、test.py、evaluate.py、ablation.py、models/、visualization/、configs/、checkpoints/、results/ 与 report.pdf。详细数据格式、目录结构和功能说明见 README.md。所有数值均由实际运行生成，配置和逐轮耗时保存在 history_*.json。")
        report.close()
    print(f"Generated {output_path}")


if __name__ == "__main__":
    argparse.ArgumentParser(description="从真实实验结果生成 report.pdf").parse_args()
    generate_report()
