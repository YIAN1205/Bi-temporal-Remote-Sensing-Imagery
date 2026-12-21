from torch import nn

from .captioner import MultiScaleGRUCaptioner
from .detector import FPNDecoder
from .encoder import build_encoder
from .fusion import DirectionalAttentionFusion


class ImprovedV17(nn.Module):
    """v17：v13 + FPN 解码器（实验方向 2「多尺度特征融合」）。

    与 v13 的唯一差别是检测解码器：
    - v13 使用 U-Net skip concat（SegDecoder）；
    - v17 使用自顶向下 FPN（横向 1×1 + 逐级相加 + ResBlock + 转置卷积头）。
    编码器、融合、注意力、Caption 分支、损失、数据增强全部保持一致，
    因此 v13 → v17 的差值可以直接归因到「检测侧的多尺度融合方式」。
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
        fpn_dim=128,
        fpn_refine_blocks=2,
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
            raise ValueError("ImprovedV17 目前只实现多尺度 Caption 分支")
        self.captioner = MultiScaleGRUCaptioner(
            channels,
            vocab_size,
            embed_dim,
            hidden_dim,
            mask_guided=use_guidance,
            scale_grids=scale_grids,
        )
        self.detector = FPNDecoder(
            channels,
            num_classes=num_classes,
            use_film=use_film,
            semantic_dim=hidden_dim if use_film else None,
            deep_supervision=use_deep_supervision,
            fpn_dim=fpn_dim,
            refine_blocks=fpn_refine_blocks,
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
            # 与 v13 同口径：可视化取 1/8 尺度注意力（32×32）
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
