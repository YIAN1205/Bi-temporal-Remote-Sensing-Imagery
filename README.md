# 双时相遥感图像变化理解系统

本项目自行实现变化检测（Change Detection）与变化描述（Change Captioning）多任务学习，不使用 CoDeRNet 官方完整模型作为 Baseline。包含 LEVIR-MCI 数据读取与伪变化分析、B0/B1 两个 Baseline、方向感知融合 + 残差空间注意力 + 多尺度描述头 + 单向 FiLM + 深监督的改进模型 v13、完整训练测试、最终配方下的单模块消融、20 组分层定性对比、3+3 失败案例分析和 Streamlit 真实推理系统。研究任务 1–9 均有对应代码和结果。

交付物一致性：`report.pdf`（36 页）与 `results/` 下的图表、`README` 中的表格全部来自同一个 v13 权重与同一套解码配置（beam3 + α=1.0 + TTA hv + 阈值 0.50），所有数字可由 `results/*.json` 复核。8 页汇报 PPT 见 `projects/levir_change_understanding_ppt169_20261203/exports/`（是否现场汇报按课程安排）。提交前请将目录名 `lab4` 改为本人学号与姓名，并在报告封面填入姓名学号。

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

Baseline 使用共享 CNN Encoder、`F=|F1-F2|`、带 Skip Connection 的检测 Decoder 和视觉条件 GRU。Improved Model（定稿 v13，实现类为 `models/improved_v11.py` 的 `ImprovedV11`）使用：

- 方向特征：`[F1, F2, F2-F1, |F2-F1|]`；
- 残差空间注意力：`F'=F+A⊙F`，`A=σ(Conv3×3(F))`；
- 多尺度 token 描述头：1/8、1/16、1/32 三级特征做 (4,2,2) cell 池化，共 24 个 token + 位置编码，GRU 解码时对 token 做注意力；
- 单向 FiLM 交互：Caption 分支池化出的语义向量（detach）调制检测解码器；
- 多尺度辅助 Mask 深监督：1/8、1/16 两个辅助头，按 0.4/0.2 加权，推理只用主输出。

> **关于「变化区域引导 Caption」需要如实说明**：代码里 `MultiScaleGRUCaptioner.build_tokens` 支持用变化概率做 mask 加权池化，但定稿 v13 的 `forward` 传的是 `mask_logits=None`，即**该路引导在 v13 中没有真正接入**，池化权重恒为 1。v16 修好了这个问题（两段式前向：先均匀 token 出 mask，再用 `change_prob` 重建 token），测出 IoU 0.8188 / BLEU-4 0.6710，与 v13 的 0.8177 / 0.6723 持平——所以结论仍是「在当前 256px + 预训练主干的配置下，mask 软引导没有可测收益」，但依据是 v16 而不是 v13。第 6 节消融表中对应的一行因此改名为「w/o FiLM」。

两个任务联合优化：`L = LCD + λLCC`，其中检测损失为 3 类加权 CE + Dice，描述损失为忽略 PAD 的交叉熵。训练采用 Teacher Forcing，生成采用 Beam Search（k=3，带长度归一化 α=1），检测侧可开启翻转 TTA；`test.py` 的默认解码已设为定稿口径（beam=3、α=1.0、TTA=hv）。每轮记录 Training/Validation Loss、IoU、F1、BLEU-1 和 BLEU-4，保存最佳/最后权重与曲线。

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

### 4.1 最终版本 v13（256×256 + 预训练 Siamese ResNet34 + 多类别分割）

| 配置 | Precision | Recall | F1 | IoU | mIoU | BLEU-1 | BLEU-4 | CIDEr-D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v13，beam=3（无长度归一） | 0.8967 | 0.8925 | 0.8946 | 0.8092 | 0.8625 | 0.7492 | 0.5994 | 1.3434 |
| v13，beam=3 + 长度归一 α=1 | 0.8967 | 0.8925 | 0.8946 | 0.8092 | 0.8625 | 0.8431 | 0.6723 | 1.2970 |
| **v13，beam=3 + α=1 + 4 向翻转 TTA（最终）** | **0.9017** | **0.8977** | **0.8997** | **0.8177** | **0.8685** | **0.8431** | **0.6723** | **1.2970** |

```bash
python test.py --checkpoint checkpoints/improved_v13_best.pth --data-root <DATA_ROOT> \
    --split test --beam 3 --length-alpha 1.0 --tta hv
```

关键结论：BEAM 不做长度归一化时累计对数概率会系统性偏向短句，句长只有 6.5（参考 8.8），
BREVITY PENALTY 把 BLEU-4 压低 7 个点；换成 score/len^α 后 BLEU-4 0.5994 → 0.6723，
CIDEr 只掉 0.046。推理端 4 向翻转 TTA 在检测上再加 0.5~0.9 个点（IoU 0.809 → 0.818）。

单尺度 Caption 消融（`improved_v15`，冻结检测分支只训单尺度 GRU）：
BLEU-4 0.6487 / CIDEr 1.2121，**低于**多尺度的 0.6723 / 1.2970，说明 v9 早期 BLEU-4 略高
并非「单尺度更优」，而是当时联合训练把多尺度分支的梯度稀释了。

### 4.2 公平基线 B1：把工程红利与方法贡献分开

原始 Baseline（下称 B0）是 8 通道小 CNN、64px、8 轮、0.66M 参数；v13 是预训练 ResNet34、256px、60 轮、30.7M 参数。
两者之间隔着三个工程变量，直接相减会把「预训练主干 + 4 倍分辨率 + 7.5 倍轮数」的收益全算成方法贡献。
因此补训 **B1**：与 v13 相同的 ResNet34 预训练主干、256px、同一套增强、同一损失（3 类 CE + Dice）、
同一 60 轮余弦调度与同一解码配置，只把改进模块换回最朴素的结构 ——
`|F1-F2|` 绝对差融合、普通 U-Net 解码（无 FiLM、无深监督）、全局平均池化 + 单层 GRU 描述头（无多尺度、无变化引导）。

```bash
python train.py --config configs/baseline_strong.yaml --data-root <DATA_ROOT>
python test.py --checkpoint checkpoints/baseline_strong_best.pth --data-root <DATA_ROOT> \
    --split test --beam 3 --length-alpha 1.0 --tta hv
```

test 集（1,929 对，同解码：beam3 + α=1 + 4 向 TTA）：

| 模型 | 主干 / 输入 / 轮数 | 参数 | Precision | Recall | F1 | IoU | mIoU | BLEU-4 | CIDEr-D |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 弱基线 | 8ch CNN / 64 / 8 | 0.66M | 0.7545 | 0.4429 | 0.5581 | 0.3871 | — | 0.5446 | — |
| B1 强基线 | R34 / 256 / 60 | 28.5M | **0.9080** | 0.8760 | 0.8917 | 0.8046 | 0.8592 | 0.6587 | 1.2558 |
| **v13（Ours）** | R34 / 256 / 60 | 30.7M | 0.9017 | **0.8977** | **0.8997** | **0.8177** | **0.8685** | **0.6723** | **1.2970** |

涨幅分解：**B0 → B1 的 +0.4175 IoU 是工程红利**（主干、分辨率、训练预算），
**B1 → v13 的 +0.0131 IoU / +0.0080 F1 / +0.0094 mIoU / +0.0136 BLEU-4 / +0.0412 CIDEr 才是改进模块本身的价值**。
注意 B1 的 Precision 反而更高（0.9080 vs 0.9017），Recall 低 2.2 个点——说明改进主要收益来自
「弱变化区域被检出」（漏检减少），而不是靠放宽阈值换面积。这个增量幅度不大，但方向一致、可归因。

**差距小是否等于没区别？** 做了逐样本配对检验（bootstrap 4000 次重采样）：

| 指标（n=1929） | v13 | B1 | Δ 均值 | 95% CI | v13 胜 / 负 | 胜率 |
|---|---:|---:|---:|---|---:|---:|
| IoU（全部） | 0.3762 | 0.3644 | **+0.0118** | [+0.0079, +0.0159] | 642 / 280 | 69.6% |
| F1（全部） | 0.4141 | 0.4019 | **+0.0121** | [+0.0079, +0.0163] | 642 / 280 | 69.6% |
| BLEU-4 | 0.6723 | 0.6587 | **+0.0136** | [+0.0057, +0.0220] | 402 / 364 | 52.5% |
| IoU（有变化 976 例） | 0.7435 | 0.7202 | **+0.0233** | [+0.0158, +0.0309] | 642 / 280 | 69.6% |

三个置信区间都不含 0（P(Δ≤0) < 0.001），说明差异不是随机波动；在有变化的 976 个样本上 ΔIoU 为 **+0.0233**，
整体 +0.0118 被 953 个无变化样本（双方 IoU 均为 0，计为平局）稀释。
提升集中在**变化面积不足 6% 的弱变化样本**（如 test_001061 变化占比 1.2%，IoU 0.03 → 0.95），
与「方向感知融合 + 深监督让弱差异不被背景平均掉」的动机一致；个别样本反而变差（ΔIoU -0.55 ~ -0.67），说明模块并非无条件有益。

断点续训：

```bash
python train.py --config configs/baseline.yaml --data-root <DATA_ROOT> --resume checkpoints/baseline_last.pth
```

### 4.3 与参考实现 CoDeRNet 的对照

课程要求以 CoDeRNet（NeurIPS 2026）为参考，但不得直接使用其完整模型作为 Baseline。为判断本项目的实现水平，
把官方仓库公布的 LEVIR-MCI test 结果与 v13 并列（官方数字取自仓库 README 的 released checkpoint）：

| | CoDeRNet 官方 | 本项目 v13 | 差 |
|---|---:|---:|---:|
| 主干 | ConvNeXt-Base (~88M) | ResNet34 (21.3M) | 约 1/4 |
| 总参数 | ~88M+ | 30.7M | 约 1/3 |
| 训练轮数 | 150 | 60（best@38，按 60 轮余弦调度） | 约 40% |
| 输入尺寸 | 未公开（默认 256） | 256 | — |
| mIoU | 87.79 | 86.85 | −0.94 |
| BLEU-1 | 87.25 | 84.31 | −2.94 |
| BLEU-4 | 66.27 | **67.23** | **+0.96** |
| CIDEr-D | 141.79 | 129.70 | −12.09 |

用约 1/3 的参数量、40% 的训练轮数，mIoU 达到官方结果的 98.9%，BLEU-4 反超 0.96。
差距主要来自三处本项目未实现的模块（可对照官方 `model/` 目录）：

| 模块 | CoDeRNet | 本项目 |
|---|---|---|
| 特征融合 | `ChangeFusion`：4 尺度 `[A, B, \|Δ\|, Δ]` → Conv1×1 | 同公式，额外加 3×3 与残差空间注意力 |
| 任务交互 | `CoDeR`：`M=(1−C_t)·C_s` 双向路由（seg←cap@1/8、cap←seg@1/16） | 仅单向 FiLM（cap→seg），消融显示无显著贡献 |
| 检测解码 | FPN（横向 1×1 + 自顶向下 + ResBlock） | U-Net skip concat（FPN 见 4.4 节的对照实验） |
| 描述解码 | 1 层 Transformer + 多粒度 memory（global/meso/local） | 多尺度 GRU + attention |
| 深监督 | 无 | 有（1/8、1/16 两个辅助头） |

CIDEr 的 12 分差距最可能来自描述解码器的容量差异（Transformer + 全展开 local token vs 轻量 GRU），
这与项目只做到 BLEU-4 反超、CIDEr 未追平的现象一致。

### 4.4 方向 2 探索：多尺度融合（FPN）与小目标分析

课程方向 2 要求「融合不同 Encoder Stage，并分析多尺度结构对小目标变化检测的影响」。
为此训练 v17：把检测解码器从 U-Net skip 换成自顶向下 FPN，其余全部不变。

```bash
python train.py --config configs/improved_v17.yaml --data-root <DATA_ROOT> --stop-epoch 38
python test.py --checkpoint checkpoints/improved_v17_best.pth --data-root <DATA_ROOT> \
    --split test --beam 3 --length-alpha 1.0 --tta hv --threshold 0.5
python visualization/analyze_small_objects.py --tags improved_v13 improved_v17
```

| 指标 | v13（U-Net） | v17（FPN） | 差值 |
|---|---:|---:|---:|
| Precision | 0.9017 | 0.8924 | −0.0093 |
| Recall | 0.8977 | **0.9092** | +0.0115 |
| F1 | 0.8997 | 0.9008 | +0.0010 |
| 变化 IoU | 0.8177 | 0.8194 | +0.0017 |
| mIoU | 0.8685 | 0.8693 | +0.0008 |
| BLEU-4 | **0.6723** | 0.6020 | −0.0704 |
| CIDEr-D | 1.2970 | 1.3008 | +0.0038 |

逐样本配对（差值统一为 **v17 − v13**）：IoU +0.0037 [+0.0012, +0.0064]、F1 +0.0042 [+0.0015, +0.0070]、
BLEU-4 −0.0704 [−0.0793, −0.0613]，三个区间均不含 0 —— 检测的涨和描述的跌都不是噪声。

按 GT 变化面积分桶（976 个有变化样本）：

| 变化面积 | 样本数 | v13 IoU | v17 IoU | ΔIoU | v13 Recall | v17 Recall | ΔRecall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 极小 <0.2% | 21 | 0.1205 | 0.1153 | −0.0052 | 0.2162 | 0.2205 | +0.0043 |
| 小 0.2~1% | 60 | 0.4705 | 0.4809 | +0.0104 | 0.6437 | 0.6749 | **+0.0312** |
| 中 1~5% | 174 | 0.6577 | 0.6654 | +0.0078 | 0.7686 | 0.7997 | +0.0311 |
| 大 5~15% | 271 | 0.7519 | 0.7616 | +0.0098 | 0.8302 | 0.8514 | +0.0212 |
| 特大 >15% | 450 | 0.8371 | 0.8431 | +0.0060 | 0.9155 | 0.9245 | +0.0090 |

**结论：方向 2 的动机被验证（Recall 收益随目标变小单调递增，小目标 +3.12），但代价大于收益，最终未采用。**

- 检测侧：整体 IoU 仅 +0.17，是 953 个无变化样本稀释的结果；Precision −0.93 / Recall +1.15 说明 FPN 更倾向「宁可多报」。
- 描述侧：平均句长 8.37 → 6.91 词，无变化样本统一输出 `no change has occurred`（参考为 `the scene is the same as before`），
  BLEU-4 因此下降 7.04。扫长度归一化指数 α=0.6~1.5 也只能回到 0.6400，仍低于 0.6723，排除「解码没调好」。
- 推测根因：FPN 的检测梯度路径更短，共享融合特征被检测目标塑形得更彻底，captioner 输入分布偏移导致模板化。
  该推测未做梯度层面验证，如实标注为观察。

因此定稿模型仍为 v13，v17 作为方向 2 的完整实验证据保留（`configs/improved_v17.yaml`、`results/metrics_improved_v17.json`）。

## 5. 任务 3、5、7：测试、对比与失败分析

```bash
# 定稿口径：test.py 默认就是 beam=3 / α=1.0 / TTA=hv，无需额外传参
python test.py --checkpoint checkpoints/baseline_strong_best.pth --data-root <DATA_ROOT> --split test
python test.py --checkpoint checkpoints/improved_v13_best.pth   --data-root <DATA_ROOT> --split test
python compare.py --data-root <DATA_ROOT> --qualitative-count 20
```

输出包括：

- `results/metrics_*.json`：Precision、Recall、F1、IoU、BLEU-1、BLEU-4；
- `results/predictions_*.json`：逐样本 Caption、TP/FP/FN 与指标；
- `results/masks/`：真实模型预测 Mask；
- `results/comparison.*`：B0 / B1 / v13 三方对比（`--baseline-tag`、`--weak-tag` 可换模型）；
- `results/qualitative/`：20 组 T1、T2、GT Mask、Pred Mask、GT/Pred Caption、Overlay 与错误图，B1 与 v13 上下对照；
- `results/failures/`：3 个 Detection 失败样本（漏检 / 误检 / 边界错位各一）、3 个 Caption 失败样本（变化方向错 / 检测对描述错 / 语义偏差各一），以及成功/普通/困难案例。

`compare.py` 默认读 `predictions_improved_v13.json` 与 `predictions_baseline_strong.json`，20 组样本按「5 优秀 + 4 中位 + 3 边界 + 2 整块漏检 + 2 大面积误检 + 2 弱变化 + 2 无变化」分层抽取（不是纯随机，也不是只挑最好的），失败案例与定性案例互不重复：

```bash
python compare.py --data-root <DATA_ROOT> --improved-tag improved_v13 --baseline-tag baseline_strong
```

指标口径：BLEU 为多参考、逐句平滑的**句级** BLEU 再取平均（不是 corpus BLEU）；CIDEr 为本项目自实现（n-gram 权重 10/n、长度惩罚用最短参考），与 coco-caption 官方 CIDEr-D 不完全同口径，故只用于项目内部比较，不与论文数字直接并排。检测结果先在全测试集累计 TP/FP/FN，再计算总体 Precision、Recall、F1、IoU 与 3 类 mIoU。

## 6. 任务 6：消融实验

最终配方下的单模块消融，与 v13 使用完全相同的 60 轮余弦调度、数据增强、损失权重与阈值/解码配置，仅关闭单个模块：

```bash
python train.py --config configs/ablation_final_no_direction.yaml     --data-root <DATA_ROOT> --stop-epoch 38
python train.py --config configs/ablation_final_no_attention.yaml     --data-root <DATA_ROOT> --stop-epoch 38
python train.py --config configs/ablation_final_no_guidance_film.yaml --data-root <DATA_ROOT> --stop-epoch 38
python train.py --config configs/ablation_final_no_deepsup.yaml       --data-root <DATA_ROOT> --stop-epoch 38

python test.py --checkpoint checkpoints/ablation_no_direction_best.pth \
    --data-root <DATA_ROOT> --split test --beam 3 --length-alpha 1.0 --tta hv --threshold 0.5 --suffix _t50
# 其余三组同理，仅替换 checkpoint 名
python visualization/make_report.py
```

测试集结果（1929 样本，同一解码：beam3 + α=1 + 4 向 TTA + 阈值 0.50；Δ 为逐样本配对均值）：

| 配置 | 改动 | Precision | Recall | F1 | IoU | mIoU | BLEU-4 | ΔIoU | 95% CI | 显著 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| w/o 方向感知融合 | 融合退化为 abs(F1-F2) | .9030 | .8765 | .8896 | .8011 | .8577 | .6726 | +.0145 | [+.0108, +.0184] | 是 |
| w/o 空间注意力 | 融合后不做 A⊙F 重加权 | .8884 | .8937 | .8911 | .8036 | .8581 | .6597 | +.0118 | [+.0084, +.0153] | 是 |
| w/o FiLM | 检测头不读语义向量（mask 引导在 v13 本就没有接入） | .8954 | .8988 | .8971 | .8134 | .8647 | .6636 | -.0002 | [-.0028, +.0024] | **否** |
| w/o 深监督 | 去掉 0.4/0.2 辅助头 | .8910 | .8972 | .8941 | .8085 | .8620 | .6706 | +.0075 | [+.0048, +.0105] | 是 |
| B1（全部关闭） | 主干/分辨率/预算同 v13 | .9080 | .8760 | .8917 | .8046 | .8592 | .6587 | +.0118 | [+.0079, +.0158] | 是 |
| **v13（完整）** | 全部模块启用 | .9017 | .8977 | **.8997** | **.8177** | **.8685** | **.6723** | — | — | — |

两点结论需要如实记录：

1. **单向 FiLM 未带来收益**（ΔIoU −0.0002，CI 跨 0；描述侧 BLEU-4 也低 0.0088）。在 256×256 输入 + ImageNet 预训练主干下，
   caption 分支已能从视觉特征获得足够的变化信息，检测头读语义向量的调制被更强的特征表征掩盖。
   需要说明的是：这一行的 `use_guidance=false` 实际是空操作（v13 的 `build_tokens(mask_logits=None)` 让 mask 引导本来就没生效），
   所以它测的是「去掉 FiLM」；mask 引导本身的效果由 v16 单独验证，结论同样是无可测增益。这是一个负结果，不做修饰。
2. **增量不可相加**。只去掉方向融合的 ΔIoU（+0.0145）已与「四模块全关」的 B1（+0.0118）相当，说明这些模块捕获的是同一类能力
   （对弱变化区域的敏感性），彼此高度冗余。正确表述是「该设计整体带来约 1.5 个 IoU（有变化样本约 2.9 个）」，
   而不是把四个 Δ 相加。单种子训练本身有 ±0.5 个点量级的波动。

`configs/ablation_no_*.yaml` 与 `results/ablation/` 保留的是早期 64×64、8 轮的小规模消融，仅用于模块可用性排查，
轮次未与 v13 对齐，不可与上表混用。


## 7. 任务 8：启动可视化系统

```bash
streamlit run visualization/app.py
```

数据目录默认取项目内目录 `LEVIR-MCI-dataset`，也可设置环境变量 `LEVIR_MCI_ROOT` 或在左侧直接修改。权重默认使用项目内 `checkpoints/`。

在左侧填写数据目录与三个 checkpoint 路径。系统支持：

1. 数据集 Sample ID 选择（自动加载 T1/T2/GT Mask/GT Caption）或上传 T1/T2；
2. T1、T2、GT Mask、Predicted Mask 并排显示（末尾另有一行 T1 / T2 / GT / 各模型 Pred 的横向对比）；
3. Predicted Mask 用彩色渲染，Change Overlay 的颜色与透明度可调；
4. GT/Pred Caption；
5. IoU、F1、BLEU-1（句级）、BLEU-4（句级）等 Metric Card；
6. B0 / B1 / v13 三档模型可任选并同屏对比，附指标对比表；
7. TP（绿）、FP（红）、FN（蓝）错误像素图；
8. v13 的 1/8 尺度空间注意力热力图（32×32 网格，叠加在 T2 上；分位裁剪归一化拉开色阶）；
9. Previous/Next、Only Correct/Only Failed 案例浏览；
10. 解码设置面板：beam、长度归一化 α、检测 TTA 可调，默认即报告口径（beam=3 / α=1.0 / TTA=hv / 阈值 0.50），屏上数字与 `results/metrics_improved_v13.json` 可直接对账。

系统直接加载权重并运行网络，不使用预生成 Mask 或 Caption 替代推理；B0 是 64px 模型，面板会按各自 checkpoint 的 `image_size` 预处理。上传模式没有 GT 时不计算指标。

> 热力图口径（2026-12-22 修正）：注意力来自 `DirectionalAttentionFusion` 的残差空间门控 `A=σ(Conv3×3(F))`，可视化取 **1/8 尺度**（`attentions[1]`，256px 输入下 32×32 格）；`attention_heatmap` 使用 2%–98% 分位裁剪归一化并先上采样标量再来上色。60 个 test 样本实测（31 个含变化）：1/8 尺度 GT 内/外均值比 6.27、AUC 0.912；最深 1/32 尺度仅 1.09 / 0.495（等同随机）。核查脚本 `tests/_probe_attention.py`，示例图重导出 `tools/export_attention_examples.py`，证据在 `results/attention_audit/`。此前 `results/attention/` 下图片由旧版 64px `improved_best.pth` 生成且受旧归一化压缩成整片红，已用 v13 重新生成。

> 复现提示：`streamlit` 需单独安装（`pip install "streamlit>=1.32"`）；推理加载权重时关闭了 `pretrained` 初始化，不再联网下载 ImageNet 主干（权重完全来自 checkpoint）。

> 在线演示（Streamlit Cloud 等）：仓库内置 `web_demo/`（24 个 test 样本：12 正确 + 12 失败）与 `checkpoints/deploy/`（B0/B1/v13 的 fp16 精简权重，约 115MB）。当本地 `LEVIR-MCI-dataset/` 或完整权重不存在时，app 自动回退到这两份资源；本地存在时仍优先使用全量数据与 fp32 完整权重。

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
├── generate_report.py       # 生成 report.docx（数据全部读自 results/*.json）
├── models/
│   ├── encoder.py
│   ├── fusion.py
│   ├── detector.py
│   ├── captioner.py
│   ├── baseline.py          # B0 弱基线
│   ├── baseline_strong.py   # B1 公平基线（同主干/同分辨率/同预算）
│   ├── improved_model.py    # 早期 64px 路径（不是 v13）
│   ├── improved_v11.py      # v13 的实现类 ImprovedV11
│   ├── improved_v15.py      # 单尺度 GRU 消融
│   ├── improved_v16.py      # 多尺度 + Change Guide 真正接入
│   └── improved_v17.py      # v13 + FPN 解码器（方向 2 实验）
├── visualization/
│   ├── app.py
│   ├── inference.py
│   ├── make_report.py
│   ├── analyze_training.py     # 收敛/过拟合/双任务同步性 → results/training_analysis.json
│   ├── paired_stats.py         # 配对 bootstrap/CI/分桶 → results/stats_paired.json
│   ├── analyze_small_objects.py
│   └── visualization_utils.py
├── tools/
│   ├── export_pdf.ps1          # 用本机 Word 更新目录并导出 report.pdf
│   └── take_screenshots.py     # Playwright 给系统截图（可选）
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
│   ├── report_assets/
│   ├── system/
│   ├── stats_paired.json       # 全部配对检验的落盘结果
│   └── training_analysis.json  # 训练过程分析
├── report.docx                 # 报告源文件（Word 可编辑）
└── report.pdf                  # 最终提交的报告
```

> GitHub 仓库不包含以下本地文件（已写入 `.gitignore`）：`LEVIR-MCI-dataset/`、`checkpoints/*.pth`（仅保留 `vocab.json`）、`results/masks/`、`portable_demo/`、`logs/`、`report_v1_*.pdf`，以及 `.workbuddy/`、`.idea/` 等本地目录。权重、预测掩码与便携演示包请保留在本地或另行备份。

## 9. 报告生成

```bash
python visualization/paired_stats.py      # → results/stats_paired.json
python visualization/analyze_training.py  # → results/training_analysis.json
python generate_report.py                 # → report.docx
pwsh -NoProfile -File tools/export_pdf.ps1  # → report.pdf（Word 更新目录域后导出）
```

`report.pdf` 共 36 页：摘要、Word 原生目录、13 个章节与附录，含 20 组定性图、3+3 失败案例、消融与 FPN 分桶表、系统截图。
报告中的所有数字均由脚本从 `results/*.json` 读取，不手工填写；导出 PDF 前会刷新目录页码。

所有实验使用固定随机种子 42。`history_*.json` 记录实际样本数、完整配置和逐轮耗时，便于复现与核查。
