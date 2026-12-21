import torch
from torch import nn

from .captioner import MultiScaleGRUCaptioner
from .detector import SegDecoder
from .encoder import build_encoder
from .fusion import DirectionalAttentionFusion


class ImprovedV16(nn.Module):
    """v16：v13 的多尺度 Caption 分支 + 真正接入检测结果的 Change Guide。

    v11/v13 里 build_tokens(mask_logits=None) 一直把软掩码关掉——多尺度 token 池化虽然
    写了「变化区域加权」，实际退化成均匀池化。这里改成两段式前向：

        1) 均匀 token → 语义向量 → 检测（保证检测走和 v13 一样的路径）
        2) 用检测得到的变化概率重新构建 token → Caption 解码

    这样 Caption 真正聚焦变化区域，且因为语义向量仍是第 1 步的产物、检测路径完全不变，
    不会出现「Caption 反馈污染检测」的问题。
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
        self.captioner = MultiScaleGRUCaptioner(
            channels, vocab_size, embed_dim, hidden_dim,
            mask_guided=use_guidance, scale_grids=scale_grids,
        )
        self.detector = SegDecoder(
            channels,
            num_classes=num_classes,
            use_film=use_film,
            semantic_dim=hidden_dim if use_film else None,
            deep_supervision=use_deep_supervision,
        )

    def forward(self, image1, image2, caption_ids=None, greedy=False, beam=0):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        attentions = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, attention = fusion(feature1, feature2)
            fused.append(feature)
            attentions.append(attention)

        # 1) 均匀 token → 语义 → 检测（与 v13 路径一致）
        tokens_plain = self.captioner.build_tokens(fused)
        semantic = self.captioner.semantic_vector(tokens_plain) if self.use_film else None
        detection = self.detector(fused, semantic=semantic, out_size=image1.shape[-2:])
        if isinstance(detection, tuple):
            mask_logits, aux_logits = detection
        else:
            mask_logits, aux_logits = detection, []

        # 2) 用变化概率重建 token，作为 Caption 的视觉表示
        if self.use_guidance:
            change_prob = 1.0 - torch.softmax(mask_logits.float(), dim=1)[:, :1]
            tokens = self.captioner.build_tokens(fused, change_prob=change_prob)
        else:
            tokens = tokens_plain

        outputs = {
            "mask_logits": mask_logits,
            "aux_logits": aux_logits,
            "visual": tokens,
            # 与 v13 同口径：可视化取 1/8 尺度注意力（32×32）
            "attention": attentions[1],
        }
        if caption_ids is not None:
            outputs["caption_logits"] = self.captioner(tokens, caption_ids)
        if beam and beam > 1:
            outputs["generated_ids"] = self.captioner.beam_search(
                tokens, start_id=1, end_id=2, max_length=self.max_length, beam=beam
            )
        elif greedy:
            outputs["generated_ids"] = self.captioner.greedy_search(
                tokens, start_id=1, end_id=2, max_length=self.max_length
            )
        return outputs
