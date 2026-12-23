"""简化版 NNUE 风格全连接评估网络（支持 SCReLU / ReLU / LeakyReLU / GELU）。

核心设计参考 Stockfish NNUE：
  - 将 18x8x8 稀疏二值棋盘状态展平为 1152 维输入
  - 宽特征变换层（如 1152 -> 512）配 SCReLU（Squared Clipped ReLU: clamp(x, 0, 1)^2）
  - 轻量多层全连接压缩至标量估值并经 Tanh 输出至 (-1, 1)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import FLAT_DIM


class SCReLU(nn.Module):
    """Squared Clipped ReLU: clamp(x, 0, 1)^2，现代 NNUE 引擎常用稀疏高阶激活函数。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0).pow(2)


def build_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "screlu":
        return SCReLU()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"不支持的激活函数类型: {name}")


class NNUEMLP(nn.Module):
    """简化版 NNUE 风格 MLP 局面评估网络。"""

    def __init__(
        self,
        input_dim: int = FLAT_DIM,
        hidden_dims: tuple[int, ...] = (512, 128, 32),
        activation: str = "screlu",
        dropout: float = 0.05,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "hidden_dims": list(hidden_dims),
            "activation": activation,
            "dropout": dropout,
            "use_layernorm": use_layernorm,
        }

        layers: list[nn.Module] = []
        in_d = input_dim
        for i, out_d in enumerate(hidden_dims):
            layers.append(nn.Linear(in_d, out_d))
            if use_layernorm:
                layers.append(nn.LayerNorm(out_d))
            layers.append(build_activation(activation))
            if dropout > 0.0 and i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(p=dropout))
            in_d = out_d

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.reshape(x.size(0), -1)
        feat = self.backbone(x)
        return torch.tanh(self.head(feat)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
