import torch
from torch import nn


class AbsoluteDifferenceFusion(nn.Module):
    """Baseline：F = |F1 - F2|。"""

    def __init__(self, channels):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feature1, feature2):
        difference = torch.abs(feature1 - feature2)
        return self.refine(difference), None


class DirectionalAttentionFusion(nn.Module):
    """方向特征 [F1,F2,F2-F1,|F2-F1|] 与残差空间注意力 F + A⊙F。

    注意力采用残差形式，保留原始特征直通路径，避免纯乘性门控压暗特征。
    use_direction / use_attention 仅用于消融实验，默认同时启用即完整改进模型。
    """

    def __init__(self, channels, use_direction=True, use_attention=True):
        super().__init__()
        self.use_direction = use_direction
        self.use_attention = use_attention
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 4 if use_direction else channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.attention = (
            nn.Sequential(
                nn.Conv2d(channels, 1, 3, padding=1),
                nn.Sigmoid(),
            )
            if use_attention
            else None
        )

    def forward(self, feature1, feature2):
        if self.use_direction:
            directional = torch.cat(
                [feature1, feature2, feature2 - feature1, torch.abs(feature2 - feature1)],
                dim=1,
            )
        else:
            directional = torch.abs(feature2 - feature1)
        feature = self.refine(directional)
        if not self.use_attention:
            return feature, None
        attention = self.attention(feature)
        # 残差注意力：F' = F + A⊙F，恒等直通 + 注意力增强
        return feature + attention * feature, attention
