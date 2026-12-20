import torch
import torch.nn.functional as F
from torch import nn


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation：语义向量生成缩放 γ 与平移 β，调制特征 F'=(1+γ)⊙F+β。"""

    def __init__(self, channels, semantic_dim=None):
        super().__init__()
        semantic_dim = semantic_dim or channels
        self.gamma = nn.Linear(semantic_dim, channels)
        self.beta = nn.Linear(semantic_dim, channels)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, semantic=None):
        if semantic is None:
            return x
        batch, channels, height, width = x.shape
        gamma = self.gamma(semantic).view(batch, channels, 1, 1)
        beta = self.beta(semantic).view(batch, channels, 1, 1)
        return (1.0 + gamma) * x + beta


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_film=False, semantic_dim=None):
        super().__init__()
        self.film = FiLMLayer(in_channels, semantic_dim) if use_film else None
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip, semantic=None):
        if self.film is not None:
            x = self.film(x, semantic)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class DetectionDecoder(nn.Module):
    """Conv + Upsampling + Skip Connection 的简化 U-Net Decoder。

    支持两类可选增强：
    - use_film: 方向5 双向交互，接收 Caption 语义向量调制特征；
    - deep_supervision: 方向2 深监督，额外输出 32×32 与 16×16 两个辅助 Mask 预测，
      仅用于训练期的多尺度监督，推理仍只使用主输出，不增加推理开销。
    两者相互独立，可同时启用。
    """

    def __init__(self, channels, use_film=False, semantic_dim=None, deep_supervision=False):
        super().__init__()
        self.use_film = use_film
        self.deep_supervision = deep_supervision
        self.up3 = DecoderBlock(channels[3], channels[2], channels[2], use_film, semantic_dim)
        self.up2 = DecoderBlock(channels[2], channels[1], channels[1], use_film, semantic_dim)
        self.up1 = DecoderBlock(channels[1], channels[0], channels[0], use_film, semantic_dim)
        self.head = nn.Conv2d(channels[0], 1, 1)
        if deep_supervision:
            self.aux_head_fine = nn.Conv2d(channels[1], 1, 1)
            self.aux_head_coarse = nn.Conv2d(channels[2], 1, 1)

    def forward(self, fused_features, semantic=None):
        x = self.up3(fused_features[3], fused_features[2], semantic)
        auxiliary = []
        if self.deep_supervision:
            auxiliary.append(self.aux_head_coarse(x))
        x = self.up2(x, fused_features[1], semantic)
        if self.deep_supervision:
            auxiliary.insert(0, self.aux_head_fine(x))
        x = self.up1(x, fused_features[0], semantic)
        logits = self.head(x)
        if self.deep_supervision:
            return logits, auxiliary
        return logits


class SegDecoder(nn.Module):
    """面向预训练主干的 U-Net 解码器（支持多类别变化分割）。

    ResNet 最浅一级特征就是 1/4 分辨率，因此解码到 1/4 后还要再上采样 4 倍回到输入尺寸；
    这里的最后一步用双线性上采样 + 3×3 卷积补充细节，比直接输出低分辨率 logits 的边缘更准。
    """

    def __init__(
        self,
        channels,
        num_classes=3,
        use_film=False,
        semantic_dim=None,
        deep_supervision=False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.up4 = DecoderBlock(channels[3], channels[2], channels[2], use_film, semantic_dim)
        self.up3 = DecoderBlock(channels[2], channels[1], channels[1], use_film, semantic_dim)
        self.up2 = DecoderBlock(channels[1], channels[0], channels[0], use_film, semantic_dim)
        self.refine = nn.Sequential(
            nn.Conv2d(channels[0], channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(channels[0], num_classes, 1)
        if deep_supervision:
            self.aux_head_coarse = nn.Conv2d(channels[2], num_classes, 1)
            self.aux_head_fine = nn.Conv2d(channels[1], num_classes, 1)

    def forward(self, fused_features, semantic=None, out_size=None):
        x = self.up4(fused_features[3], fused_features[2], semantic)
        auxiliary = []
        if self.deep_supervision:
            auxiliary.append(self.aux_head_coarse(x))
        x = self.up3(x, fused_features[1], semantic)
        if self.deep_supervision:
            auxiliary.insert(0, self.aux_head_fine(x))
        x = self.up2(x, fused_features[0], semantic)
        x = self.refine(x)
        logits = self.head(x)
        if out_size is not None and logits.shape[-2:] != tuple(out_size):
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
            if self.deep_supervision:
                auxiliary = [
                    F.interpolate(a, size=out_size, mode="bilinear", align_corners=False)
                    for a in auxiliary
                ]
        if self.deep_supervision:
            return logits, auxiliary
        return logits


class ResBlock(nn.Module):
    """FPN 融合后的精化单元：两层 3×3 卷积 + 残差。"""

    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class FPNDecoder(nn.Module):
    """自顶向下 FPN 解码器，对应实验方向 2「多尺度特征融合」。

    与 SegDecoder（U-Net skip concat）的区别：
    - SegDecoder 每级把「上采样后的深层特征」与「同尺度浅层特征」拼接后卷积，
      浅层信息只在该级使用一次；
    - FPN 先用 1×1 横向连接把四级特征统一到 fpn_dim，再自顶向下逐级相加并过 ResBlock，
      使深层语义逐级注入浅层，最后只从 1/4 分辨率输出。
    两者都利用多尺度信息，但 FPN 的跨尺度聚合更显式，对小目标的定位更有利。

    接口与 SegDecoder 保持一致（含 FiLM 语义调制与深监督），便于做单变量替换。
    """

    def __init__(
        self,
        channels,
        num_classes=3,
        use_film=False,
        semantic_dim=None,
        deep_supervision=False,
        fpn_dim=128,
        refine_blocks=2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.fpn_dim = fpn_dim
        self.lateral = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, fpn_dim, 1, bias=False),
                    nn.BatchNorm2d(fpn_dim),
                    nn.ReLU(inplace=True),
                )
                for c in channels
            ]
        )
        # 三次自顶向下融合：1/32→1/16、1/16→1/8、1/8→1/4
        self.fpn_blocks = nn.ModuleList([ResBlock(fpn_dim) for _ in range(3)])
        self.film = FiLMLayer(fpn_dim, semantic_dim) if use_film else None
        self.refine = nn.Sequential(*[ResBlock(fpn_dim) for _ in range(refine_blocks)])
        self.head = nn.Sequential(
            nn.ConvTranspose2d(fpn_dim, fpn_dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(fpn_dim // 2, fpn_dim // 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(fpn_dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim // 4, num_classes, 1),
        )
        if deep_supervision:
            # 与 SegDecoder 保持同样的输出顺序：aux[0] 对应 1/8，aux[1] 对应 1/16
            self.aux_head_fine = nn.Conv2d(fpn_dim, num_classes, 1)
            self.aux_head_coarse = nn.Conv2d(fpn_dim, num_classes, 1)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, fused_features, semantic=None, out_size=None):
        lateral = [self.lateral[i](feature) for i, feature in enumerate(fused_features)]
        for idx, coarse_idx in enumerate((3, 2, 1)):
            # idx=0: 1/32→1/16 写回 lateral[2]；依此类推
            fine = lateral[coarse_idx - 1]
            coarse = F.interpolate(
                lateral[coarse_idx], size=fine.shape[-2:], mode="bilinear", align_corners=False
            )
            lateral[coarse_idx - 1] = self.fpn_blocks[idx](fine + coarse)

        auxiliary = []
        if self.deep_supervision:
            auxiliary.append(self.aux_head_fine(lateral[1]))  # 1/8
            auxiliary.append(self.aux_head_coarse(lateral[2]))  # 1/16

        x = lateral[0]
        if self.film is not None:
            x = self.film(x, semantic)
        x = self.refine(x)
        logits = self.head(x)
        if out_size is not None:
            if logits.shape[-2:] != tuple(out_size):
                logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
            if self.deep_supervision:
                # aux_target=input 的配置直接用原尺寸 GT，因此辅助头也必须上采样到原尺寸
                auxiliary = [
                    F.interpolate(a, size=out_size, mode="bilinear", align_corners=False)
                    for a in auxiliary
                ]
        if self.deep_supervision:
            return logits, auxiliary
        return logits
