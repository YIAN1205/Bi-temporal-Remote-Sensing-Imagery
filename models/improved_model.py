from torch import nn

from .captioner import GRUCaptioner, MultiScaleGRUCaptioner
from .detector import DetectionDecoder
from .encoder import SharedEncoder
from .fusion import DirectionalAttentionFusion


class ImprovedMultiTaskModel(nn.Module):
    """方向感知 + 空间注意力 + 软变化 Mask 引导 Caption 的改进模型。"""

    def __init__(
        self,
        vocab_size,
        base_channels=8,
        embed_dim=96,
        hidden_dim=192,
        max_length=30,
        guidance_strength=1.0,
        use_direction=True,
        use_attention=True,
        use_guidance=True,
        use_multiscale=False,
        use_deep_supervision=False,
    ):
        super().__init__()
        self.max_length = max_length
        self.use_multiscale = use_multiscale
        self.use_deep_supervision = use_deep_supervision
        self.encoder = SharedEncoder(base_channels=base_channels)
        channels = self.encoder.channels
        self.fusions = nn.ModuleList(
            [
                DirectionalAttentionFusion(c, use_direction=use_direction, use_attention=use_attention)
                for c in channels
            ]
        )
        self.detector = DetectionDecoder(channels, deep_supervision=use_deep_supervision)
        if use_multiscale:
            self.captioner = MultiScaleGRUCaptioner(
                channels,
                vocab_size,
                embed_dim,
                hidden_dim,
                mask_guided=use_guidance,
            )
        else:
            self.captioner = GRUCaptioner(
                channels[-1],
                vocab_size,
                embed_dim,
                hidden_dim,
                mask_guided=use_guidance,
                guidance_strength=guidance_strength,
            )

    def forward(self, image1, image2, caption_ids=None, greedy=False):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        attentions = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, attention = fusion(feature1, feature2)
            fused.append(feature)
            attentions.append(attention)
        detection = self.detector(fused)
        if isinstance(detection, tuple):
            mask_logits, aux_logits = detection
        else:
            mask_logits, aux_logits = detection, []
        if self.use_multiscale:
            visual = self.captioner.build_tokens(fused, mask_logits)
        else:
            visual = self.captioner.pool_visual(fused[-1], mask_logits)
        outputs = {
            "mask_logits": mask_logits,
            "aux_logits": aux_logits,
            "visual": visual,
            "attention": attentions[-1],
        }
        if caption_ids is not None:
            outputs["caption_logits"] = self.captioner(visual, caption_ids)
        if greedy:
            outputs["generated_ids"] = self.captioner.greedy_search(
                visual, start_id=1, end_id=2, max_length=self.max_length
            )
        return outputs
