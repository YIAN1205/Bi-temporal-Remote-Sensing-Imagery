import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LOCAL_DATA_ROOT = PROJECT_ROOT / "LEVIR-MCI-dataset"
BUNDLED_DATA_ROOT = PROJECT_ROOT / "web_demo"


def default_data_root():
    """本地完整数据可用时用完整数据；部署到 Streamlit Cloud 等环境时退回内置子集。"""
    configured = os.environ.get("LEVIR_MCI_ROOT")
    if configured:
        return configured
    if (LOCAL_DATA_ROOT / "LevirCCcaptions.json").exists():
        return str(LOCAL_DATA_ROOT)
    return str(BUNDLED_DATA_ROOT)


def default_checkpoint(filename, deploy_filename):
    """优先使用本地完整 fp32 权重；仓库/云端环境改用 deploy 下的 fp16 精简权重。"""
    local = PROJECT_ROOT / "checkpoints" / filename
    if local.exists():
        return str(local)
    return str(PROJECT_ROOT / "checkpoints" / "deploy" / deploy_filename)

from evaluate import detection_metrics, sentence_bleu
from visualization.inference import load_trained_model, predict_pair
from visualization.visualization_utils import (
    attention_heatmap,
    colored_mask,
    error_map,
    overlay_mask,
)


st.set_page_config(page_title="双时相遥感图像变化理解系统", page_icon=None, layout="wide")
st.markdown(
    """
    <style>
    .main {background: #f6f8fb;}
    h1, h2, h3 {color: #16324f;}
    [data-testid="stMetric"] {background: white; padding: 12px; border-radius: 10px;
        border: 1px solid #dbe4ee; box-shadow: 0 2px 8px rgba(22,50,79,.05);}
    .caption-box {background: white; border-left: 4px solid #2b6cb0; padding: 12px 16px;
        border-radius: 6px; margin: 6px 0 12px 0; color: #243b53;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("双时相遥感图像变化理解系统")
st.caption("Change Detection + Change Captioning | Baseline 与 Improved Model 真实推理对比")


@st.cache_resource
def cached_model(checkpoint_path):
    return load_trained_model(checkpoint_path)


@st.cache_data
def cached_records(data_root, split):
    root = Path(data_root)
    data = json.loads((root / "LevirCCcaptions.json").read_text(encoding="utf-8"))
    records = [r for r in data["images"] if r["filename"].split("_")[0] == split]
    return sorted(records, key=lambda r: r["filename"])


def hex_color(value):
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


with st.sidebar:
    st.header("模型与输入设置")
    data_root = st.text_input("LEVIR-MCI 数据目录", default_data_root())
    try:
        bundled_mode = Path(data_root).expanduser().resolve() == BUNDLED_DATA_ROOT.resolve()
    except OSError:
        bundled_mode = False
    if bundled_mode:
        st.info(
            "当前使用仓库内置的在线演示子集 web_demo/（24 个 test 样本：12 个正确 + 12 个失败），"
            "完整 1,929 个 test 样本请把数据目录指向本地 LEVIR-MCI-dataset。"
        )
    baseline_path = st.text_input(
        "Baseline 权重（B0 弱基线）",
        default_checkpoint("baseline_best.pth", "baseline_fp16.pth"),
    )
    strong_path = st.text_input(
        "Strong Baseline 权重（B1 公平基线）",
        default_checkpoint("baseline_strong_best.pth", "baseline_strong_fp16.pth"),
    )
    improved_path = st.text_input(
        "Improved 权重（v13）",
        default_checkpoint("improved_v13_best.pth", "improved_v13_fp16.pth"),
    )
    if not (PROJECT_ROOT / "checkpoints" / "improved_v13_best.pth").exists():
        st.caption("当前使用 checkpoints/deploy 下的 fp16 精简权重（与本地完整权重推理结果一致）。")
    selected_models = st.multiselect(
        "同时显示的模型",
        ["baseline", "strong_baseline", "improved"],
        default=["strong_baseline", "improved"],
    )
    threshold = st.slider("Mask 二值化阈值", 0.05, 0.95, 0.5, 0.05)
    alpha = st.slider("Overlay 透明度", 0.0, 1.0, 0.45, 0.05)
    color = hex_color(st.color_picker("变化区域颜色", "#EF4444"))
    with st.expander("解码设置（与报告口径一致）", expanded=False):
        beam = st.slider("Beam Search 宽度", 1, 5, 3, 1, help="1 表示 Greedy Search；报告用 3")
        length_alpha = st.slider(
            "长度归一化 alpha", 0.0, 1.5, 1.0, 0.1, help="score / len**alpha，报告用 1.0"
        )
        tta = st.selectbox(
            "检测 TTA", ["hv", "h", "none"], index=0,
            help="hv = 水平+垂直共 4 向翻转平均；报告最终结果使用 hv",
        )
    tta_mode = "" if tta == "none" else tta
    input_mode = st.radio("输入方式", ["数据集样本选择", "上传双时相图像"])

records = None
record = None
image1 = image2 = ground_truth = None
gt_caption = None
sample_id = "Uploaded pair"

if input_mode == "数据集样本选择":
    try:
        split = st.sidebar.selectbox("数据划分", ["test", "val", "train"])
        records = cached_records(data_root, split)
        filter_name = st.sidebar.selectbox(
            "案例筛选", ["All Samples", "Only Correct Samples", "Only Failed Samples"]
        )
        prediction_file = PROJECT_ROOT / "results" / "predictions_improved_v13.json"
        if filter_name != "All Samples" and split != "test":
            st.sidebar.info("逐样本筛选基于 test 集的预计算指标，切换到 test 划分可用。")
        elif filter_name != "All Samples" and prediction_file.exists():
            predictions = {
                row["sample_id"]: row
                for row in json.loads(prediction_file.read_text(encoding="utf-8"))
            }
            def is_correct(item):
                row = predictions.get(item["filename"])
                detection_correct = row is not None and (
                    row["f1"] >= 0.5 or (row["gt_change_ratio"] == 0 and row["fp"] == 0)
                )
                return detection_correct and row["bleu1"] >= 0.5
            records = [r for r in records if is_correct(r) == (filter_name == "Only Correct Samples")]
        if not records:
            if bundled_mode and split != "test":
                st.warning("在线演示子集只包含 test 划分的 24 个样本，请把侧栏「数据划分」切回 test。")
            else:
                st.warning("当前筛选条件下没有样本，可切换「案例筛选」查看其他示例。")
            st.stop()
        if "sample_position" not in st.session_state:
            st.session_state.sample_position = next(
                (i for i, item in enumerate(records) if item.get("changeflag", 1) == 1), 0
            )
        st.session_state.sample_position %= len(records)
        ids = [r["filename"] for r in records]
        selected_id = st.sidebar.selectbox(
            "Sample ID", ids, index=st.session_state.sample_position
        )
        st.session_state.sample_position = ids.index(selected_id)
        previous, next_column = st.sidebar.columns(2)
        if previous.button("Previous", use_container_width=True):
            st.session_state.sample_position = (st.session_state.sample_position - 1) % len(records)
            st.rerun()
        if next_column.button("Next", use_container_width=True):
            st.session_state.sample_position = (st.session_state.sample_position + 1) % len(records)
            st.rerun()
        record = records[st.session_state.sample_position]
        sample_id = record["filename"]
        image_root = Path(data_root) / "images" / split
        image1 = Image.open(image_root / "A" / sample_id).convert("RGB")
        image2 = Image.open(image_root / "B" / sample_id).convert("RGB")
        ground_truth = Image.open(image_root / "label" / sample_id).convert("L")
        gt_caption = record["sentences"][0]["raw"]
    except (FileNotFoundError, json.JSONDecodeError) as error:
        st.error(f"数据加载失败：{error}")
        st.stop()
else:
    upload1 = st.sidebar.file_uploader("Upload Image T1", type=["png", "jpg", "jpeg", "tif", "tiff"])
    upload2 = st.sidebar.file_uploader("Upload Image T2", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if upload1 is None or upload2 is None:
        st.info("请在左侧上传同一区域的 T1、T2 图像。")
        st.stop()
    image1 = Image.open(upload1).convert("RGB")
    image2 = Image.open(upload2).convert("RGB")

if not selected_models:
    st.warning("请至少选择一个模型。")
    st.stop()

st.subheader(f"输入样本：{sample_id}")
columns = st.columns(4)
columns[0].image(image1, caption="Image T1", use_container_width=True)
columns[1].image(image2, caption="Image T2", use_container_width=True)
if ground_truth is not None:
    columns[2].image(ground_truth, caption="Ground Truth Mask", use_container_width=True)
    columns[3].image(
        np.abs(np.asarray(image1, dtype=np.float32) - np.asarray(image2, dtype=np.float32)).mean(axis=2) / 255.0,
        caption="D = |I1 - I2|", use_container_width=True,
    )
    st.markdown(f'<div class="caption-box"><b>Ground Truth Caption</b><br>{gt_caption}</div>', unsafe_allow_html=True)
else:
    columns[2].info("上传模式无 GT Mask")
    columns[3].info("指标需 GT 才能计算")

MODEL_LABELS = {
    "baseline": "Baseline（B0 弱基线，64px）",
    "strong_baseline": "Strong Baseline（B1，同主干/同分辨率/同预算）",
    "improved": "Improved Model（v13）",
}
MODEL_PATHS = {
    "baseline": baseline_path,
    "strong_baseline": strong_path,
    "improved": improved_path,
}

results = {}
for model_name in selected_models:
    checkpoint_path = MODEL_PATHS[model_name]
    if not Path(checkpoint_path).exists():
        st.error(f"权重不存在：{checkpoint_path}")
        continue
    try:
        with st.spinner(f"正在运行 {model_name} 模型推理..."):
            model, vocab, config, device = cached_model(checkpoint_path)
            results[model_name] = predict_pair(
                model, vocab, config, device, image1, image2,
                threshold=threshold, beam=beam, length_alpha=length_alpha, tta=tta_mode,
            )
    except Exception as error:
        st.error(f"{model_name} 推理失败：{error}")

for model_name, result in results.items():
    st.divider()
    st.subheader(MODEL_LABELS[model_name])
    st.markdown(
        f'<div class="caption-box"><b>Predicted Caption</b><br>{result["caption"] or "[空描述]"}</div>',
        unsafe_allow_html=True,
    )
    display_columns = st.columns(4)
    display_columns[0].image(
        colored_mask(result["mask"], color), caption="Predicted Mask（变化=彩色）", use_container_width=True
    )
    display_columns[1].image(
        overlay_mask(image2, result["mask"], color=color, alpha=alpha),
        caption="Change Overlay", use_container_width=True,
    )
    metric_values = None
    if ground_truth is not None:
        errors, counts = error_map(image2, ground_truth, result["mask"])
        display_columns[2].image(errors, caption="TP 绿 / FP 红 / FN 蓝", use_container_width=True)
        metric_values = detection_metrics(counts["tp"], counts["fp"], counts["fn"])
        metric_values["bleu1"] = sentence_bleu([s["raw"] for s in record["sentences"]], result["caption"], 1)
        metric_values["bleu4"] = sentence_bleu([s["raw"] for s in record["sentences"]], result["caption"], 4)
        result["metrics"] = metric_values
    else:
        display_columns[2].info("无 GT，无法生成错误像素图")
    if result["attention"] is not None:
        display_columns[3].image(
            attention_heatmap(image2, result["attention"]),
            caption="Spatial Attention Heatmap（1/8 尺度）", use_container_width=True,
        )
    else:
        display_columns[3].info("该模型无 Attention 模块")
    if metric_values is not None:
        labels = ["Precision", "Recall", "F1", "IoU", "BLEU-1（句级）", "BLEU-4（句级）"]
        keys = ["precision", "recall", "f1", "iou", "bleu1", "bleu4"]
        for start in (0, 3):
            metric_columns = st.columns(3)
            for column, label, key in zip(
                metric_columns, labels[start : start + 3], keys[start : start + 3]
            ):
                column.metric(label, f"{metric_values[key]:.4f}")

# §8.2 / §8.6：把 T1、T2、GT 与各模型 Pred Mask 排在同一行，便于横向对比
if results:
    st.divider()
    st.subheader("检测结果并排对比（T1 / T2 / GT / 各模型 Pred）")
    panels = [("Image T1", image1), ("Image T2", image2)]
    if ground_truth is not None:
        panels.append(("Ground Truth Mask", ground_truth))
    compare_columns = st.columns(len(panels) + len(results))
    for column, (label, visual) in zip(compare_columns, panels):
        column.image(visual, caption=label, use_container_width=True)
    for column, (model_name, result) in zip(compare_columns[len(panels):], results.items()):
        column.image(
            colored_mask(result["mask"], color),
            caption=f"{MODEL_LABELS[model_name].split('（')[0]} Pred Mask",
            use_container_width=True,
        )

if len(results) > 1:
    st.divider()
    st.subheader("多模型指标对比（同一阈值、同一解码配置）")
    if all("metrics" in result for result in results.values()):
        table = []
        for model_name, result in results.items():
            table.append({"Model": MODEL_LABELS[model_name], **result["metrics"], "Caption": result["caption"]})
        st.dataframe(pd.DataFrame(table).set_index("Model"), use_container_width=True)
    else:
        st.info("上传模式没有 GT，无法计算指标；切换到「数据集样本选择」可看到对比表。")

st.caption(
    "系统直接调用 checkpoints 中的模型完成推理；没有使用预生成的演示 Mask 或 Caption。"
    f"当前解码：beam={beam}，length_alpha={length_alpha}，TTA={tta}，阈值={threshold:.2f}。"
)
