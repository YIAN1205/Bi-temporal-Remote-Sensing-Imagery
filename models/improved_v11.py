from torch import nn

from .captioner import MultiScaleGRUCaptioner
from .detector import SegDecoder
from .encoder import build_encoder
from .fusion import DirectionalAttentionFusion


class ImprovedV11(nn.Module):
    """v11：预训练主干 + 全分辨率 + 多类别变化分割 + 多尺度 Caption 的改进模型。

    相对 v2~v10 的核心差异（也是性能提升的主要来源）：
    1. encoder_type 换成 ImageNet 预训练的 ResNet18/34（共享权重 Siamese），
       替代原来 base_channels=8、最深只有 64 通道、从零训练的小 CNN；
    2. 训练分辨率从 64 提到 128，细长道路与小型建筑不再在降采样中消失；
    3. 检测头输出 num_classes 类（0 未变化 / 1 道路 / 2 建筑），
       既可用 argmax 得到多类分割图算 mIoU，也可用 P(变化) 阈值化算二类变化 IoU；
    4. 保留方向特征、残差空间注意力、多尺度 Caption、软 Mask 引导与 FiLM 双向交互。
    """

    def __init__(
        self,
        vocab_size,
        encoder_type="resnet34",
        pretrained=True,
        base_channels=8,
        embed_dim=128,
        hidden_dim=256,
        max_length=30,
        guidance_strength=1.0,
        use_direction=True,
        use_attention=True,
        use_guidance=True,
        use_multiscale=True,
        use_film=True,
        use_deep_supervision=True,
        num_classes=3,
        scale_grids=(4, 2, 2),
    ):
        super().__init__()
        self.max_length = max_length
        self.num_classes = num_classes
        self.use_multiscale = use_multiscale
        self.use_film = use_film
        self.use_guidance = use_guidance
        self.encoder = build_encoder(encoder_type, base_channels, pretrained)
        channels = self.encoder.channels
        self.fusions = nn.ModuleList(
            [
                DirectionalAttentionFusion(
                    c, use_direction=use_direction, use_attention=use_attention
                )
                for c in channels
            ]
        )
        if not use_multiscale:
            raise ValueError("ImprovedV11 目前只实现多尺度 Caption 分支")
        self.captioner = MultiScaleGRUCaptioner(
            channels,
            vocab_size,
            embed_dim,
            hidden_dim,
            mask_guided=use_guidance,
            scale_grids=scale_grids,
        )
        self.detector = SegDecoder(
            channels,
            num_classes=num_classes,
            use_film=use_film,
            semantic_dim=hidden_dim if use_film else None,
            deep_supervision=use_deep_supervision,
        )

    def forward(self, image1, image2, caption_ids=None, greedy=False, beam=0, length_alpha=0.0):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        attentions = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, attention = fusion(feature1, feature2)
            fused.append(feature)
            attentions.append(attention)

        visual = self.captioner.build_tokens(fused, mask_logits=None)
        semantic = self.captioner.semantic_vector(visual) if self.use_film else None

        detection = self.detector(fused, semantic=semantic, out_size=image1.shape[-2:])
        if isinstance(detection, tuple):
            mask_logits, aux_logits = detection
        else:
            mask_logits, aux_logits = detection, []

        outputs = {
            "mask_logits": mask_logits,
            "aux_logits": aux_logits,
            "visual": visual,
            # 取 1/8 尺度融合注意力（32×32）：定位变化区域的 AUC 0.91，远优于最深 1/32 的 0.50
            "attention": attentions[1],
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
