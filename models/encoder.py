import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SharedEncoder(nn.Module):
    """四个尺度的轻量共享权重 Encoder。"""

    def __init__(self, in_channels=3, base_channels=8):
        super().__init__()
        c = base_channels
        self.channels = [c, c * 2, c * 4, c * 8]
        self.stages = nn.ModuleList(
            [
                ConvBlock(in_channels, c),
                ConvBlock(c, c * 2, stride=2),
                ConvBlock(c * 2, c * 4, stride=2),
                ConvBlock(c * 4, c * 8, stride=2),
            ]
        )

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    model = SharedEncoder()
    outputs = model(torch.zeros(1, 3, 64, 64))
    print([tuple(x.shape) for x in outputs], count_parameters(model))
