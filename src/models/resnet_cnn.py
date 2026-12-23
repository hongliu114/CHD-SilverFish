"""轻量级残差卷积评估网络 ResNet-CNN（支持可选轻量 SE-Block 通道注意力）。

核心设计针对 8x8 国际象棋棋盘的二维空间归纳偏置：
  - 3x3 残差卷积堆叠逐步扩展感受野，捕获局部战术形态与直线/斜线控制权
  - 可选 SE-Block（Squeeze-and-Excitation）通过全局池化聚合全局子力与王安全上下文
  - 1x1 卷积评估头压缩特征并通过全连接 + Tanh 输出 (-1, 1) 估值
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import NUM_PLANES


class SEBlock(nn.Module):
    """轻量通道注意力模块（Squeeze-and-Excitation）。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ResidualBlock(nn.Module):
    """标准 3x3 残差块（可选 SE-Block 通道注意力）。"""

    def __init__(self, channels: int, use_se: bool = True, se_reduction: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, reduction=se_reduction) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.relu(out + x)


class ResNetChessEval(nn.Module):
    """面向 Stockfish 评估蒸馏的轻量 ResNet-CNN 网络。"""

    def __init__(
        self,
        in_planes: int = NUM_PLANES,
        channels: int = 64,
        num_blocks: int = 6,
        use_se: bool = True,
        head_channels: int = 8,
        head_hidden: int = 128,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.config = {
            "in_planes": in_planes,
            "channels": channels,
            "num_blocks": num_blocks,
            "use_se": use_se,
            "head_channels": head_channels,
            "head_hidden": head_hidden,
            "dropout": dropout,
        }

        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels=channels, use_se=use_se) for _ in range(num_blocks)]
        )
        self.eval_head = nn.Sequential(
            nn.Conv2d(channels, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(head_channels * 64, head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        out = self.eval_head(h)
        return torch.tanh(out).squeeze(-1)
