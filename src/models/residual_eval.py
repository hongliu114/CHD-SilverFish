"""方案 A：神经-符号残差蒸馏模型（PeSTO 传统物理先验 + 深度残差修正网络）。

核心公式：
  - 先验 logit: p(s) = clip(PeSTO_cp(s) / 400, -6, 6)
  - 神经残差:   δ(s) = α · f_θ(s) ∈ (-α, +α)   (α = 2.5，最大修正 ±1000 cp)
  - 离线估值:   y_hat(s) = tanh(p(s) + δ(s)) ∈ (-1, 1)
  - 搜索估值:   score_cp(s) = PeSTO_cp(s) + 400 · δ(s)（无饱和，利于残局将杀转化）
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import TANH_SCALE
from src.models.mlp_nnue import NNUEMLP
from src.models.resnet_cnn import ResNetChessEval


class ResidualChessEval(nn.Module):
    """神经-符号残差蒸馏封装器，支持挂载 ResNet-CNN 或 NNUE-MLP 骨干网络。"""

    def __init__(
        self,
        backbone_type: str,
        backbone_config: dict,
        alpha: float = 2.5,
        tanh_scale: float = TANH_SCALE,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.backbone_config = dict(backbone_config)
        self.alpha = float(alpha)
        self.tanh_scale = float(tanh_scale)
        self.config = {
            "backbone_type": backbone_type,
            "backbone_config": dict(backbone_config),
            "alpha": self.alpha,
            "tanh_scale": self.tanh_scale,
        }

        if backbone_type == "resnet_cnn":
            self.backbone = ResNetChessEval(**backbone_config)
            self.flatten = False
        elif backbone_type == "nnue_mlp":
            self.backbone = NNUEMLP(**backbone_config)
            self.flatten = True
        else:
            raise ValueError(f"不支持的残差骨干类型: {backbone_type}")

    def forward_with_residual(
        self, x: torch.Tensor, pst_cp: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (最终归一化估值 y_hat ∈ (-1,1), 神经残差 delta ∈ (-alpha, alpha))。"""
        raw_res = self.backbone(x)  # 已过 tanh ∈ (-1, 1)
        delta = self.alpha * raw_res
        pst_logit = torch.clamp(pst_cp / self.tanh_scale, -6.0, 6.0)
        y_hat = torch.tanh(pst_logit + delta)
        return y_hat, delta

    def forward(self, x: torch.Tensor, pst_cp: torch.Tensor) -> torch.Tensor:
        y_hat, _ = self.forward_with_residual(x, pst_cp)
        return y_hat

    def predict_cp(self, x: torch.Tensor, pst_cp: torch.Tensor) -> torch.Tensor:
        """面向 Alpha-Beta 搜索的无饱和等效 centipawn 估值。"""
        raw_res = self.backbone(x)
        delta = self.alpha * raw_res
        return pst_cp + self.tanh_scale * delta
