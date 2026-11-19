import torch
import torch.nn.functional as F
from torch import nn


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class DetectionDecoder(nn.Module):
    """Conv + Upsampling + Skip Connection 的简化 U-Net Decoder。

    deep_supervision=True 时额外输出 32×32 与 16×16 两个辅助 Mask 预测，
    仅用于训练期的多尺度监督，推理仍只使用主输出，不增加推理开销。
    """

    def __init__(self, channels, deep_supervision=False):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.up3 = DecoderBlock(channels[3], channels[2], channels[2])
        self.up2 = DecoderBlock(channels[2], channels[1], channels[1])
        self.up1 = DecoderBlock(channels[1], channels[0], channels[0])
        self.head = nn.Conv2d(channels[0], 1, 1)
        if deep_supervision:
            self.aux_head_fine = nn.Conv2d(channels[1], 1, 1)
            self.aux_head_coarse = nn.Conv2d(channels[2], 1, 1)

    def forward(self, fused_features):
        x = self.up3(fused_features[3], fused_features[2])
        auxiliary = []
        if self.deep_supervision:
            auxiliary.append(self.aux_head_coarse(x))
        x = self.up2(x, fused_features[1])
        if self.deep_supervision:
            auxiliary.insert(0, self.aux_head_fine(x))
        x = self.up1(x, fused_features[0])
        logits = self.head(x)
        if self.deep_supervision:
            return logits, auxiliary
        return logits
