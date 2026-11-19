# 双时相遥感图像变化理解系统

本项目自行实现变化检测（Change Detection）与变化描述（Change Captioning）多任务学习，不使用 CoDeRNet 官方完整模型作为 Baseline。包含 LEVIR-MCI 数据读取、Baseline、方向感知/空间注意力/软 Mask 引导改进、完整训练测试、单模块消融实验、20 组定性对比、失败案例分析和 Streamlit 真实推理系统。研究任务 1–9 均有对应代码和结果；第六节 Project Presentation 按要求不开展。提交前请将 `StudentID_Name_CVProject` 改为本人学号与姓名。

## 1. 数据准备

使用 LEVIR-MCI（LEVIR-CC 的多任务扩展），每对样本具有 T1/T2 图像、像素级变化 Mask 和 5 条参考 Caption。数据目录：

```text
LEVIR-MCI-dataset/
├── LevirCCcaptions.json
└── images/
    ├── train/{A,B,label}/
    ├── val/{A,B,label}/
    └── test/{A,B,label}/
```

数据下载地址：https://huggingface.co/datasets/lcybuaa/LEVIR-MCI

下文以 `<DATA_ROOT>` 代表该目录的绝对路径。所有命令均在项目根目录执行。

## 2. 安装环境

```bash
pip install -r requirements.txt
```

## 3. 任务 1：数据读取与差分分析

```bash
python dataset.py --data-root <DATA_ROOT> --split train --batch-size 4
python analyze_data.py --data-root <DATA_ROOT> --split test --sample-count 12 --seed 42
```

输出位于 `results/data_analysis/`：12 组随机 T1/T2/GT Mask/GT Caption、`D=|I1-I2|`、逐样本统计 CSV、差分分布图，以及光照、阴影、季节、配准误差和传感器噪声分析。

## 4. 任务 2–4：训练 Baseline 与 Improved Model

```bash
python train.py --config configs/baseline.yaml --data-root <DATA_ROOT>
python train.py --config configs/improved.yaml --data-root <DATA_ROOT>
```

Baseline 使用共享 CNN Encoder、`F=|F1-F2|`、带 Skip Connection 的检测 Decoder 和视觉条件 GRU。Improved Model 使用：

- 方向特征：`[F1, F2, F2-F1, |F2-F1|]`；
- 空间注意力：`F'=A⊙F`；
- 软 Mask 引导 Caption：`Fcaption=(1+αPchange)⊙F`。

两个任务联合优化：`L = LCD + λLCC`，其中检测损失为 BCE + Dice，描述损失为忽略 PAD 的交叉熵。训练采用 Teacher Forcing，生成采用 Greedy Search。每轮记录 Training/Validation Loss、IoU、F1、BLEU-1 和 BLEU-4，保存最佳/最后权重与曲线。

### 多版本改进（v2 + 多尺度辅助 Mask 深监督）

在 v2（方向特征 + 软 Mask 引导，无注意力、无多尺度 Caption）基础上，Decoder 增加 32×32 与 16×16 两个辅助 Mask Head，训练时按 0.4/0.2 加权做 BCE+Dice 深监督；辅助头只在训练期使用，推理仍只用主输出，不增加推理开销。

```bash
# 辅助监督：GT 下采样到辅助尺度
python train.py --config configs/improved_v2_ds.yaml --data-root <DATA_ROOT>
# 辅助监督：辅助预测上采样回 64×64，避免小目标在低分辨率 GT 中被抹掉（推荐）
python train.py --config configs/improved_v2_ds_up.yaml --data-root <DATA_ROOT>
python test.py --checkpoint checkpoints/improved_v2_ds_up_best.pth --data-root <DATA_ROOT> --split test
```

完整测试集（1,929 对）结果：

| 版本 | 关键配置 | F1 | IoU | BLEU-1 | BLEU-4 |
|---|---|---:|---:|---:|---:|
| v2 | 方向 + 引导，无注意力 | 0.7498 | 0.5998 | 0.7504 | 0.5816 |
| v2_ds | v2 + 深监督（GT 下采样） | 0.7482 | 0.5977 | 0.7550 | 0.5930 |
| v2_ds_up | v2 + 深监督（预测上采样） | 0.7560 | 0.6077 | 0.7645 | 0.6201 |
| v9 | 注意力 + 多尺度 Caption | 0.7610 | 0.6142 | 0.7857 | 0.6128 |

深监督把 v2 的 F1/IoU 提升约 0.006/0.008，并取得四者中最高的 BLEU-4；但检测仍略低于 v9。

断点续训：

```bash
python train.py --config configs/baseline.yaml --data-root <DATA_ROOT> --resume checkpoints/baseline_last.pth
```

## 5. 任务 3、5、7：测试、对比与失败分析

```bash
python test.py --checkpoint checkpoints/baseline_best.pth --data-root <DATA_ROOT> --split test
python test.py --checkpoint checkpoints/improved_best.pth --data-root <DATA_ROOT> --split test
python compare.py --data-root <DATA_ROOT> --qualitative-count 20
```

输出包括：

- `results/metrics_*.json`：Precision、Recall、F1、IoU、BLEU-1、BLEU-4；
- `results/predictions_*.json`：逐样本 Caption、TP/FP/FN 与指标；
- `results/masks/`：真实模型预测 Mask；
- `results/comparison.*`：控制变量一致的 Baseline/Improved 对比；
- `results/qualitative/`：20 组 T1、T2、GT Mask、Pred Mask、GT/Pred Caption、Overlay 与错误图；
- `results/failures/`：至少 3 个 Detection 失败样本、3 个 Caption 失败样本，以及成功/普通/困难案例。

BLEU 为多参考、逐句平滑 BLEU；检测结果先在全测试集累计 TP/FP/FN，再计算总体 Precision、Recall、F1 和 IoU。

## 6. 任务 6：消融实验

```bash
python train.py --config configs/ablation_no_direction.yaml --data-root <DATA_ROOT>
python train.py --config configs/ablation_no_attention.yaml --data-root <DATA_ROOT>
python train.py --config configs/ablation_no_guidance.yaml --data-root <DATA_ROOT>
python test.py --checkpoint checkpoints/improved_no_direction_best.pth --data-root <DATA_ROOT> --split test
python test.py --checkpoint checkpoints/improved_no_attention_best.pth --data-root <DATA_ROOT> --split test
python test.py --checkpoint checkpoints/improved_no_guidance_best.pth --data-root <DATA_ROOT> --split test
python ablation.py
```

三组变体分别去掉方向特征、空间注意力和软 Mask 引导，其余数据划分、词表、输入尺寸、优化器、学习率、损失权重、训练轮数和随机种子与完整改进模型一致。`ablation.py` 汇总测试集指标并绘制对比图与训练曲线，输出 `results/ablation/ablation.json`、`ablation.csv`、`ablation_comparison.png` 和 `ablation_curves.png`。

## 7. 任务 8：启动可视化系统

```bash
streamlit run visualization/app.py
```

数据目录默认取项目内目录 `LEVIR-MCI-dataset`，也可设置环境变量 `LEVIR_MCI_ROOT` 或在左侧直接修改。权重默认使用项目内 `checkpoints/`。

在左侧填写数据目录与两个 checkpoint 路径。系统支持：

1. 数据集 Sample ID 选择或上传 T1/T2；
2. T1、T2、GT Mask、Predicted Mask 同屏显示；
3. 可调颜色与透明度的 Change Overlay；
4. GT/Pred Caption；
5. IoU、F1、BLEU-1、BLEU-4 等 Metric Card；
6. Baseline 与 Improved 同屏对比；
7. TP（绿）、FP（红）、FN（蓝）错误像素图；
8. Improved Model 的 Attention Heatmap；
9. Previous/Next、Only Correct/Only Failed 案例浏览。

系统直接加载权重并运行网络，不使用预生成 Mask 或 Caption 替代推理。上传模式没有 GT 时不计算指标。

## 8. 项目结构

```text
StudentID_Name_CVProject/
├── README.md
├── requirements.txt
├── dataset.py
├── analyze_data.py
├── train.py
├── test.py
├── evaluate.py
├── compare.py
├── ablation.py
├── generate_report.py
├── models/
│   ├── encoder.py
│   ├── fusion.py
│   ├── detector.py
│   ├── captioner.py
│   ├── baseline.py
│   └── improved_model.py
├── visualization/
│   ├── app.py
│   ├── inference.py
│   └── visualization_utils.py
├── configs/{baseline.yaml,improved.yaml,improved_v*.yaml,ablation_*.yaml}
├── checkpoints/
├── results/
│   ├── curves/
│   ├── masks/
│   ├── captions/
│   ├── attention/
│   ├── ablation/
│   ├── data_analysis/
│   ├── qualitative/
│   ├── failures/
│   └── system/
└── report.pdf
```

所有实验使用固定随机种子 42。`history_*.json` 记录实际样本数、完整配置和逐轮耗时，便于复现与核查。
