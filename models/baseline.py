from torch import nn

from .captioner import GRUCaptioner
from .detector import DetectionDecoder
from .encoder import SharedEncoder
from .fusion import AbsoluteDifferenceFusion


class MultiTaskBaseline(nn.Module):
    """自行实现的轻量双任务 Baseline，不包含 CoDeRNet 官方模型代码。"""

    def __init__(
        self,
        vocab_size,
        base_channels=8,
        embed_dim=96,
        hidden_dim=192,
        max_length=30,
    ):
        super().__init__()
        self.max_length = max_length
        self.encoder = SharedEncoder(base_channels=base_channels)
        channels = self.encoder.channels
        self.fusions = nn.ModuleList([AbsoluteDifferenceFusion(c) for c in channels])
        self.detector = DetectionDecoder(channels)
        self.captioner = GRUCaptioner(
            channels[-1], vocab_size, embed_dim, hidden_dim, mask_guided=False
        )

    def forward(self, image1, image2, caption_ids=None, greedy=False):
        features1 = self.encoder(image1)
        features2 = self.encoder(image2)
        fused = []
        for fusion, feature1, feature2 in zip(self.fusions, features1, features2):
            feature, _ = fusion(feature1, feature2)
            fused.append(feature)
        mask_logits = self.detector(fused)
        visual = self.captioner.pool_visual(fused[-1])
        outputs = {"mask_logits": mask_logits, "visual": visual, "attention": None}
        if caption_ids is not None:
            outputs["caption_logits"] = self.captioner(visual, caption_ids)
        if greedy:
            outputs["generated_ids"] = self.captioner.greedy_search(
                visual, start_id=1, end_id=2, max_length=self.max_length
            )
        return outputs
