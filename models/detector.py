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
    """Conv + Upsampling + Skip Connection 的简化 U-Net Decoder。"""

    def __init__(self, channels):
        super().__init__()
        self.up3 = DecoderBlock(channels[3], channels[2], channels[2])
        self.up2 = DecoderBlock(channels[2], channels[1], channels[1])
        self.up1 = DecoderBlock(channels[1], channels[0], channels[0])
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, fused_features):
        x = self.up3(fused_features[3], fused_features[2])
        x = self.up2(x, fused_features[1])
        x = self.up1(x, fused_features[0])
        return self.head(x)
