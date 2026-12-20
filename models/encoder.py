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


class ResNetEncoder(nn.Module):
    """ImageNet 预训练 ResNet 共享权重（Siamese）编码器。

    与 SharedEncoder 的区别：
    1. 主干来自 torchvision，带有 ImageNet 预训练权重，小数据集上收敛快很多；
    2. 输入为 [0,1] 的 RGB，归一化在 forward 内部完成（数据集无需改动）；
    3. 输出四级特征，stride 分别为 4/8/16/32，最深一级分辨率比 SharedEncoder 低，
       因此解码器需要额外做一次上采样才能回到输入尺寸。
    """

    def __init__(self, arch="resnet34", pretrained=True, freeze_stem=False):
        super().__init__()
        import torchvision

        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = getattr(torchvision.models, arch)(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        if arch in ("resnet18", "resnet34"):
            self.channels = [64, 128, 256, 512]
        else:
            self.channels = [256, 512, 1024, 2048]
        self.strides = [4, 8, 16, 32]
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        if freeze_stem:
            for parameter in self.stem.parameters():
                parameter.requires_grad_(False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.stem(x)
        features = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            features.append(x)
        return features


def build_encoder(encoder_type="cnn", base_channels=8, pretrained=True):
    """按名称构建编码器；cnn 保持原有轻量主干，resnet* 使用预训练主干。"""
    if encoder_type in ("cnn", "light", None):
        return SharedEncoder(base_channels=base_channels)
    if str(encoder_type).startswith("resnet"):
        return ResNetEncoder(arch=encoder_type, pretrained=pretrained)
    raise ValueError(f"未知 encoder_type：{encoder_type}")


if __name__ == "__main__":
    model = SharedEncoder()
    outputs = model(torch.zeros(1, 3, 64, 64))
    print([tuple(x.shape) for x in outputs], count_parameters(model))
