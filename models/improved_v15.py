import torch
import torch.nn.functional as F
from torch import nn

from .captioner import GRUCaptioner
from .detector import SegDecoder
from .encoder import build_encoder
from .fusion import DirectionalAttentionFusion


class ImprovedV15(nn.Module):
    """v15：检测分支沿用 v13（预训练 Siamese ResNet + 方向融合 + U-Net），
    Caption 分支换回 v9 的单尺度 GRU。

    动机：v13 用多尺度 token + 注意力解码，参数量大、训练信号又被检测损失稀释，
    test BLEU-4 只有 0.5994（v9 为 0.6128）。本版本把 Caption 退化为
    「整张最深特征图池化成一个向量 → GRU 解码」，并在池化时用检测分支预测的
    变化概率做加权（Change Guide），保持单尺度的同时不丢变化区域信息。

    与 v11 的两点额外设计：
    1. FiLM 语义向量单独投影到 256 维，使 GRU 隐层可以放大（512）而不影响 detector；
    2. 语义向量与池化权重都 detach，检测与 Caption 的梯度互不污染。
    """

    def __init__(
        self,
        vocab_size,
        encoder_type="resnet34",
        pretrained=True,
        base_channels=8,
        embed_dim=128,
        hidden_dim=512,
        semantic_dim=256,
        max_length=30,
        guidance_strength=1.0,
        use_direction=True,
        use_attention=True,
        use_guidance=True,
        use_film=True,
        use_deep_supervision=True,
        num_classes=3,
        change_pool=True,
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
        self.captioner = GRUCaptioner(
            channels[-1],
            vocab_size,
            embed_dim,
            hidden_dim,
            mask_guided=use_guidance,
            guidance_strength=guidance_strength,
            change_pool=change_pool,
            semantic_dim=semantic_dim,
        )
        self.detector = SegDecoder(
            channels,
            num_classes=num_classes,
            use_film=use_film,
            semantic_dim=semantic_dim if use_film else None,
            deep_supervision=use_deep_supervision,
        )

    def forward(self, image1, image2, caption_ids=None, greedy=False, beam=0, length_alpha=1.0):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        attentions = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, attention = fusion(feature1, feature2)
            fused.append(feature)
            attentions.append(attention)

        # 1) 全局池化 → FiLM 语义条件 → 检测
        visual_global = self.captioner.pool_visual(fused[-1])
        semantic = self.captioner.semantic_vector(visual_global) if self.use_film else None
        detection = self.detector(fused, semantic=semantic, out_size=image1.shape[-2:])
        if isinstance(detection, tuple):
            mask_logits, aux_logits = detection
        else:
            mask_logits, aux_logits = detection, []

        # 2) 用检测出的变化概率做变化加权池化，作为 Caption 的视觉向量
        if self.use_guidance:
            change_prob = 1.0 - torch.softmax(mask_logits.float(), dim=1)[:, :1]
            visual = self.captioner.pool_visual(fused[-1], change_prob=change_prob)
        else:
            visual = visual_global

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
