"""B1 强基线：与改进模型同主干、同分辨率、同损失、同训练预算的公平对照。

设计动机（写进报告用）：
原始 B0 是 base_channels=8、64px、从零训练的小 CNN，IoU 只有 0.387。
若直接把它和 ResNet34 + 256px + 60 轮的改进模型相比，涨幅里绝大部分来自
「预训练主干 + 分辨率 + 训练轮数」这些工程因素，无法证明改进模块本身有效。
因此这里构造 B1：把上述工程因素全部对齐，只保留最朴素的双任务结构：

    编码器      ResNet34（ImageNet 预训练，双时相共享权重）
    特征融合    |F1 - F2| 绝对差 + 3x3 卷积（无方向、无注意力）
    检测头      普通 U-Net 解码（无 FiLM、无深监督、多类输出以对齐 mIoU）
    描述头      全局平均池化 -> 单层 GRU（无多尺度 token、无 Mask 引导）

B1 与 Ours 之间只剩「改进模块」一个变量，差值才能归因到方法本身。
"""

from torch import nn

from .captioner import GRUCaptioner
from .detector import SegDecoder
from .encoder import build_encoder
from .fusion import AbsoluteDifferenceFusion


class StrongBaseline(nn.Module):
    def __init__(
        self,
        vocab_size,
        encoder_type="resnet34",
        pretrained=True,
        base_channels=8,
        embed_dim=128,
        hidden_dim=256,
        max_length=30,
        num_classes=3,
    ):
        super().__init__()
        self.max_length = max_length
        self.num_classes = num_classes
        self.encoder = build_encoder(encoder_type, base_channels, pretrained)
        channels = self.encoder.channels
        self.fusions = nn.ModuleList([AbsoluteDifferenceFusion(c) for c in channels])
        self.detector = SegDecoder(
            channels, num_classes=num_classes, use_film=False, deep_supervision=False
        )
        self.captioner = GRUCaptioner(
            channels[-1], vocab_size, embed_dim, hidden_dim, mask_guided=False
        )

    def forward(self, image1, image2, caption_ids=None, greedy=False, beam=0, length_alpha=0.0):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, _ = fusion(feature1, feature2)
            fused.append(feature)

        mask_logits = self.detector(fused, out_size=image1.shape[-2:])
        if isinstance(mask_logits, tuple):
            mask_logits = mask_logits[0]
        # 单尺度：整张最深层特征图直接全局池化，不做多尺度 token 与变化区域加权
        visual = self.captioner.pool_visual(fused[-1])

        outputs = {
            "mask_logits": mask_logits,
            "aux_logits": [],
            "visual": visual,
            "attention": None,
        }
        if caption_ids is not None:
            outputs["caption_logits"] = self.captioner(visual, caption_ids)
        if beam and beam > 1:
            outputs["generated_ids"] = self.captioner.beam_search(
                visual, start_id=1, end_id=2, max_length=self.max_length,
                beam=beam, length_alpha=length_alpha,
            )
        elif greedy:
            outputs["generated_ids"] = self.captioner.greedy_search(
                visual, start_id=1, end_id=2, max_length=self.max_length
            )
        return outputs
