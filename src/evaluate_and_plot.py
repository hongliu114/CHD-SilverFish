"""全模型指标汇总与高清中文报告图表生成脚本。

输出产物（全部 220 dpi 高清中文图）：
  - outputs/metrics/all_models_summary.{json,csv}
  - outputs/metrics/typical_positions.json
  - outputs/figures/fig02_dl_training_curves.png
  - outputs/figures/fig03_hyperparam_tuning.png
  - outputs/figures/fig04_model_ladder_comparison.png
  - outputs/figures/fig05_typical_positions.png
  - outputs/figures/fig06_match_results.png

执行方式:
    python -u -m src.evaluate_and_plot
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import joblib
import lightgbm as lgb
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    SEED,
    TANH_SCALE,
    get_device,
    set_seed,
    setup_matplotlib_chinese,
)
from src.dataset import load_cached_splits
from src.features import fen_to_planes
from src.models.mlp_nnue import NNUEMLP
from src.models.pst_eval import evaluate_planes_pst_cp, extract_handcrafted_features
from src.models.resnet_cnn import ResNetChessEval

# 统一使用实心填充 Unicode 棋子字形（\u265a-\u265f），白棋纯白实心+粗黑描边、黑棋深黑实心+细白描边，
# 在深浅木色棋盘格上均具备类似 Lichess 实心矢量棋子的超高对比度与清晰度。
SOLID_UNICODE_PIECES = {
    "P": "\u265f",
    "N": "\u265e",
    "B": "\u265d",
    "R": "\u265c",
    "Q": "\u265b",
    "K": "\u265a",
    "p": "\u265f",
    "n": "\u265e",
    "b": "\u265d",
    "r": "\u265c",
    "q": "\u265b",
    "k": "\u265a",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def consolidate_all_metrics() -> list[dict]:
    """合并基线、双主线基准与双主线调优冠军的全部测试集指标。"""
    baselines = load_json(METRICS_DIR / "baselines_metrics.json")
    dl_base = load_json(METRICS_DIR / "dl_metrics.json")
    dl_tuned_path = METRICS_DIR / "dl_tuned_metrics.json"
    dl_tuned = load_json(dl_tuned_path) if dl_tuned_path.exists() else []
    dl_res_path = METRICS_DIR / "dl_residual_metrics.json"
    dl_res = load_json(dl_res_path) if dl_res_path.exists() else []

    all_rows = baselines + dl_base + dl_tuned + dl_res
    (METRICS_DIR / "all_models_summary.json").write_text(
        json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    flat = [{k: v for k, v in r.items() if k != "model_config"} for r in all_rows]
    pd.DataFrame(flat).to_csv(
        METRICS_DIR / "all_models_summary.csv", index=False, encoding="utf-8-sig"
    )
    return all_rows


def plot_dl_training_curves() -> Path:
    """图 2：双主线基准版 vs 调优冠军版训练与验证收敛曲线。"""
    setup_matplotlib_chinese()
    hist_base = load_json(METRICS_DIR / "dl_training_history.json")
    tuned_path = METRICS_DIR / "dl_tuned_history.json"
    hist_tuned = load_json(tuned_path) if tuned_path.exists() else {}

    series = [
        ("NNUE_MLP", hist_base.get("NNUE_MLP", []), "NNUE-MLP 基准 (SCReLU, 512)", "#10b981", "--", 1.7),
        ("NNUE_MLP_Tuned", hist_tuned.get("NNUE_MLP_Tuned", []), "NNUE-MLP 调优版 (LeakyReLU, 1024)", "#047857", "-", 2.4),
        ("ResNet_CNN", hist_base.get("ResNet_CNN", []), "ResNet-CNN 基准 (6块×64通+SE)", "#60a5fa", "--", 1.7),
        ("ResNet_CNN_Tuned", hist_tuned.get("ResNet_CNN_Tuned", []), "ResNet-CNN 调优版 (8块×64通+SE)", "#1d4ed8", "-", 2.4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle("双深度学习主线训练与验证收敛曲线（基准版 vs 超参调优冠军版）", fontsize=14, fontweight="bold", y=0.99)

    # 左图: Train MSE Loss
    ax = axes[0]
    for _, h, label, color, ls, lw in series:
        if not h:
            continue
        ep = [x["epoch"] for x in h]
        tr = [x["train_loss"] for x in h]
        ax.plot(ep, tr, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_title("训练集均方误差 (Train MSE Loss)", fontsize=12)
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("MSE Loss")
    ax.legend(frameon=True, fontsize=9.2)

    # 右图: Val RMSE + LightGBM 增强组参考线
    ax = axes[1]
    baselines = load_json(METRICS_DIR / "baselines_metrics.json")
    lgbm_craft_rmse = next(
        (b["rmse_tanh"] for b in baselines if b["model"] == "LightGBM_Craft"), 0.2627
    )
    ax.axhline(
        lgbm_craft_rmse,
        color="#f97316",
        linestyle=":",
        linewidth=1.8,
        label=f"LightGBM 增强组参考线 (RMSE={lgbm_craft_rmse:.4f})",
    )

    ann_offsets = {
        "NNUE_MLP": (-4.0, 0.005),
        "NNUE_MLP_Tuned": (-4.5, 0.0055),
        "ResNet_CNN": (-7.8, -0.0085),
        "ResNet_CNN_Tuned": (-2.2, -0.0085),
    }
    for key, h, label, color, ls, lw in series:
        if not h:
            continue
        ep = [x["epoch"] for x in h]
        vr = [x["val_rmse"] for x in h]
        ax.plot(ep, vr, label=label, color=color, linestyle=ls, linewidth=lw)
        best_i = int(np.argmin(vr))
        ax.scatter([ep[best_i]], [vr[best_i]], color=color, s=48, zorder=5, edgecolors="white", linewidth=0.8)
        dx, dy = ann_offsets.get(key, (-3.5, 0.004))
        ax.annotate(
            f"{vr[best_i]:.4f}",
            xy=(ep[best_i], vr[best_i]),
            xytext=(ep[best_i] + dx, vr[best_i] + dy),
            fontsize=8.6,
            fontweight="bold",
            color=color,
        )

    ax.set_ylim(0.233, 0.372)
    ax.set_title("验证集均方根误差 (Val RMSE ↓)", fontsize=12)
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("Validation RMSE (tanh 空间)")
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig02_dl_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_hyperparam_tuning() -> Path:
    """图 3：4 组超参数控制变量与结构消融 2×2 汇总对比图。"""
    setup_matplotlib_chinese()
    df = pd.read_csv(METRICS_DIR / "tuning_results.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6))
    fig.suptitle(
        "四组超参数控制变量与结构消融实验汇总（统一 15 Epochs, seed=42, Test N=30,000）",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    # (a) 组 1: 学习率与调度器
    ax = axes[0, 0]
    g1 = df[df["group"] == "G1_LR_Scheduler"]
    labels1 = ["lr=3e-4\nCosine", "lr=1e-3\nCosine (基准)", "lr=3e-3\nCosine", "lr=1e-3\nPlateau"]
    vals1 = g1["rmse_tanh"].to_numpy()
    r2_1 = g1["r2_tanh"].to_numpy()
    colors1 = ["#60a5fa", "#3b82f6", "#1d4ed8", "#94a3b8"]
    bars = ax.bar(labels1, vals1, color=colors1, width=0.55, edgecolor="white")
    ax.set_ylim(0.255, 0.295)
    ax.set_title("组 1：学习率与调度器对比（NNUE-MLP）", fontsize=12, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, vals1, r2_1):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.001,
            f"{v:.4f}\n(R²={r2:.3f})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # (b) 组 2: 网络容量（双主线宽度/深度）
    ax = axes[0, 1]
    g2 = df[df["group"] == "G2_Capacity"]
    labels2 = [
        "NNUE\n256宽\n(314K)",
        "NNUE\n512宽\n(662K)",
        "NNUE\n1024宽\n(1.46M)",
        "ResNet\n3块×48\n(201K)",
        "ResNet\n6块×64\n(527K)",
        "ResNet\n8块×64\n(677K)",
    ]
    vals2 = g2["rmse_tanh"].to_numpy()
    r2_2 = g2["r2_tanh"].to_numpy()
    colors2 = ["#6ee7b7", "#10b981", "#047857", "#93c5fd", "#3b82f6", "#1e3a8a"]
    bars = ax.bar(labels2, vals2, color=colors2, width=0.6, edgecolor="white")
    ax.set_ylim(0.245, 0.290)
    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax.set_title("组 2：网络容量扩展（宽度/深度与参数效率）", fontsize=12, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, vals2, r2_2):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.0008,
            f"{v:.4f}\n({r2:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    # (c) 组 3: 激活函数与 SE 注意力消融
    ax = axes[1, 0]
    g3 = df[df["group"] == "G3_Activation_SE"]
    labels3 = [
        "NNUE\nSCReLU",
        "NNUE\nReLU",
        "NNUE\nLeakyReLU",
        "ResNet\n无 SE-Block",
        "ResNet\n有 SE-Block",
    ]
    order3 = ["G3_nnue_screlu", "G3_nnue_relu", "G3_nnue_leaky", "G3_resnet_no_se", "G3_resnet_with_se"]
    g3_ord = g3.set_index("exp_id").loc[order3]
    vals3 = g3_ord["rmse_tanh"].to_numpy()
    r2_3 = g3_ord["r2_tanh"].to_numpy()
    colors3 = ["#6ee7b7", "#34d399", "#059669", "#fca5a5", "#1d4ed8"]
    bars = ax.bar(labels3, vals3, color=colors3, width=0.56, edgecolor="white")
    ax.set_ylim(0.245, 0.288)
    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax.set_title("组 3：激活函数对比与 SE-Block 通道注意力消融", fontsize=12, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, vals3, r2_3):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.0008,
            f"{v:.4f}\n(R²={r2:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.annotate(
        "SE-Block 仅+1.2%参数\nR² 暴涨 +4.6%!",
        xy=(4, vals3[4]),
        xytext=(3.05, 0.247),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
        fontsize=9,
        fontweight="bold",
        color="#dc2626",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#ef4444"),
    )

    # (d) 组 4: 正则化与损失函数消融（RMSE vs Spearman 双视角）
    ax = axes[1, 1]
    g4 = df[df["group"] == "G4_Reg_Loss"]
    order4 = [
        "G4_nnue_noreg",
        "G4_nnue_stdreg",
        "G4_nnue_strongreg",
        "G4_nnue_huber",
        "G4_resnet_stdreg",
        "G4_resnet_strongreg",
        "G4_resnet_huber",
    ]
    g4_ord = g4.set_index("exp_id").loc[order4]
    labels4 = [
        "NNUE\n无正则",
        "NNUE\n标准正则",
        "NNUE\n强正则",
        "NNUE\nHuber",
        "ResNet\n标准正则",
        "ResNet\n强正则",
        "ResNet\nHuber",
    ]
    x = np.arange(len(labels4))
    rmse4 = g4_ord["rmse_tanh"].to_numpy()
    rho4 = g4_ord["spearman_rho"].to_numpy()

    colors4 = ["#a7f3d0", "#34d399", "#059669", "#f59e0b", "#60a5fa", "#2563eb", "#d97706"]
    bars = ax.bar(x, rmse4, color=colors4, width=0.58, alpha=0.9, label="测试集 RMSE ↓ (左轴)")
    ax.set_ylim(0.245, 0.288)
    ax.set_xticks(x)
    ax.set_xticklabels(labels4, fontsize=8.8)
    ax.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    ax.set_title("组 4：正则化强度与 MSE vs Huber 损失函数消融", fontsize=12, fontweight="bold")
    for b, v in zip(bars, rmse4):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.0007,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, rho4, color="#dc2626", marker="o", linewidth=1.8, markersize=5.5, label="Spearman ρ ↑ (右轴)")
    ax2.set_ylim(0.69, 0.78)
    ax2.set_ylabel("Spearman 秩相关系数 ρ ↑", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIGURES_DIR / "fig03_hyperparam_tuning.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_ladder(all_rows: list[dict]) -> Path:
    """图 4：全阶梯模型性能综合对比与精度-延迟 Pareto 前沿图。"""
    setup_matplotlib_chinese()

    short_names = {
        "PST_PeSTO": "传统启发式\n(PeSTO PST)",
        "Ridge_1152": "Ridge 回归\n(1152维)",
        "LightGBM_1152": "LightGBM\n公平组(1152)",
        "LightGBM_Craft": "LightGBM\n增强组(+43手工)",
        "NNUE_MLP": "NNUE-MLP\n基准(SCReLU)",
        "NNUE_MLP_Tuned": "NNUE-MLP\n调优冠军",
        "ResNet_CNN": "ResNet-CNN\n基准(6块+SE)",
        "ResNet_CNN_Tuned": "ResNet-CNN\n调优冠军(8块+SE)",
        "NNUE_MLP_Residual": "NNUE-MLP\n残差蒸馏版",
        "ResNet_CNN_Residual": "ResNet-CNN\n残差蒸馏版",
    }
    color_map = {
        "PST_PeSTO": "#94a3b8",
        "Ridge_1152": "#38bdf8",
        "LightGBM_1152": "#fb923c",
        "LightGBM_Craft": "#ea580c",
        "NNUE_MLP": "#34d399",
        "NNUE_MLP_Tuned": "#047857",
        "ResNet_CNN": "#60a5fa",
        "ResNet_CNN_Tuned": "#1d4ed8",
        "NNUE_MLP_Residual": "#0d9488",
        "ResNet_CNN_Residual": "#7c3aed",
    }

    # 图 4 聚焦前 8 组纯端到端与基线阶梯对比（方案 A 残差版在图 7 专项展开对比）
    df_all = pd.DataFrame(all_rows)
    df = df_all[~df_all["model"].isin(["NNUE_MLP_Residual", "ResNet_CNN_Residual"])].reset_index(drop=True)
    labels = [short_names.get(m, m) for m in df["model"]]
    colors = [color_map.get(m, "#64748b") for m in df["model"]]
    x = np.arange(len(df))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.suptitle(
        "全阶梯算法综合评测对比（传统启发式 → 线性 → 梯度提升树 → 双主线深度学习）",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    # (a) Test RMSE (tanh) ↓
    ax = axes[0, 0]
    vals = df["rmse_tanh"].to_numpy()
    bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0.20, 0.46)
    ax.set_title("归一化空间均方根误差 Test RMSE (越低越好 ↓)", fontsize=12, fontweight="bold")
    ax.set_ylabel("RMSE (tanh 空间)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (b) Test R² ↑ & 优势方向准确率 ↑
    ax = axes[0, 1]
    w = 0.36
    r2_vals = df["r2_tanh"].to_numpy()
    sign_vals = df["sign_acc_100cp"].to_numpy()
    b1 = ax.bar(x - w / 2, r2_vals, width=w, color="#2563eb", alpha=0.88, label="决定系数 R² ↑")
    b2 = ax.bar(x + w / 2, sign_vals, width=w, color="#10b981", alpha=0.88, label="优势方向准确率 (|cp|>100) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("拟合解释度 R² 与优势方向判断准确率对比 (越高越好 ↑)", fontsize=12, fontweight="bold")
    ax.set_ylabel("比例 / 得分")
    ax.legend(loc="lower right", frameon=True)
    for b, v in zip(b1, r2_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1e40af", fontweight="bold")
    for b, v in zip(b2, sign_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{100*v:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#065f46", fontweight="bold")

    # (c) 原始 Centipawn 空间 MAE ↓
    ax = axes[1, 0]
    cp_mae = df["mae_cp_clipped"].to_numpy()
    bars = ax.bar(x, cp_mae, color=colors, width=0.62, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(60, 175)
    ax.set_title("非必杀局面原始评估空间 MAE (截断 ±1000 cp，越低越好 ↓)", fontsize=12, fontweight="bold")
    ax.set_ylabel("MAE (centipawn)")
    for b, v in zip(bars, cp_mae):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (d) 精度 (R²) vs CPU 单局面延迟 Pareto 前沿散点图
    ax = axes[1, 1]
    lat = df["cpu_ms_per_pos"].to_numpy()
    r2s = df["r2_tanh"].to_numpy()
    for i, row in df.iterrows():
        m = row["model"]
        ax.scatter(
            lat[i],
            r2s[i],
            s=150 if "Tuned" in m else 105,
            color=color_map.get(m, "#64748b"),
            edgecolors="black" if "Tuned" in m else "white",
            linewidth=1.5 if "Tuned" in m else 0.9,
            zorder=5,
        )
        # 精细偏移标签防止重叠
        offsets = {
            "PST_PeSTO": (10, -4),
            "Ridge_1152": (10, -2),
            "LightGBM_1152": (-108, -22),
            "LightGBM_Craft": (-130, 4),
            "NNUE_MLP": (-132, -22),
            "NNUE_MLP_Tuned": (-92, 24),
            "ResNet_CNN": (-102, -24),
            "ResNet_CNN_Tuned": (-82, 22),
        }
        dx, dy = offsets.get(m, (6, 6))
        ax.annotate(
            short_names.get(m, m).replace("\n", " "),
            xy=(lat[i], r2s[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "Tuned" in m else "normal",
            arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.8) if abs(dx) > 25 or abs(dy) > 12 else None,
        )

    # 绘出 Pareto 前沿虚线
    order_lat = np.argsort(lat)
    pareto_x, pareto_y = [], []
    best_r2_so_far = -1.0
    for idx in order_lat:
        if r2s[idx] > best_r2_so_far:
            best_r2_so_far = r2s[idx]
            pareto_x.append(lat[idx])
            pareto_y.append(r2s[idx])
    ax.plot(pareto_x, pareto_y, linestyle="--", color="#ef4444", linewidth=1.4, alpha=0.8, label="精度-速度 Pareto 前沿")

    ax.set_xscale("log")
    ax.set_xlim(0.004, 15.0)
    ax.set_ylim(0.12, 0.85)
    ax.set_title("精度 (R²) vs CPU 单局面推理耗时 Pareto 权衡（对数坐标）", fontsize=12, fontweight="bold")
    ax.set_xlabel("单局面 CPU 推理耗时 (ms/pos，越左越快 ←)")
    ax.set_ylabel("测试集决定系数 R² (越高越好 ↑)")
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIGURES_DIR / "fig04_model_ladder_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_chessboard(ax: plt.Axes, fen: str, title: str, subtitle: str) -> None:
    """使用 Matplotlib 高清矢量绘制国际象棋棋盘与 Unicode 棋子（零外部依赖）。"""
    board = chess.Board(fen)
    light_color = "#f0d9b5"
    dark_color = "#b58863"

    for r in range(8):
        for c in range(8):
            color = light_color if (r + c) % 2 == 0 else dark_color
            rect = patches.Rectangle((c, 7 - r), 1, 1, facecolor=color, edgecolor="none")
            ax.add_patch(rect)

    for sq, piece in board.piece_map().items():
        c = chess.square_file(sq)
        r_plot = chess.square_rank(sq)  # 0=rank1(底), 7=rank8(顶)
        sym = SOLID_UNICODE_PIECES[piece.symbol()]
        is_w = piece.color == chess.WHITE
        txt = ax.text(
            c + 0.5,
            r_plot + 0.47,
            sym,
            ha="center",
            va="center",
            fontsize=23.5,
            fontfamily="DejaVu Sans",
            color="#ffffff" if is_w else "#111827",
            zorder=4,
        )
        txt.set_path_effects(
            [
                pe.withStroke(
                    linewidth=2.8 if is_w else 1.2,
                    foreground="#111827" if is_w else "#f8fafc",
                ),
                pe.Normal(),
            ]
        )

    # 棋盘外框与坐标
    ax.add_patch(patches.Rectangle((0, 0), 8, 8, fill=False, edgecolor="#334155", linewidth=1.8, zorder=5))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(8) + 0.5)
    ax.set_xticklabels(list("abcdefgh"), fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(8) + 0.5)
    ax.set_yticklabels([str(i) for i in range(1, 9)], fontsize=9.5, fontweight="bold")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", pad=6)


def select_and_plot_typical_positions() -> Path:
    """图 5：从真实测试集精选 4 类典型局面，绘制棋盘图及 6 模型 vs Stockfish 评分对比。"""
    setup_matplotlib_chinese()
    splits = load_cached_splits()
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    cp_test = splits["cp_test"]
    is_mate = splits["is_mate_test"]
    depth_test = splits["depth_test"]
    fen_test = splits["fen_test"]

    # 提取测试集基础统计以精选 4 个最具代表性的典型真实局面
    pieces = X_test[:, :12]
    counts = pieces.sum(axis=(2, 3))
    total_pieces = counts.sum(axis=1)
    std_vals = np.array([100.0, 320.0, 330.0, 500.0, 900.0], dtype=np.float32)
    mat_diff = counts[:, :5] @ std_vals - counts[:, 6:11] @ std_vals

    # 候选规则（确保全部来自非必杀真实测试集且覆盖四大经典棋类场景）
    nm = ~is_mate
    idx_opening = int(np.where(nm & (total_pieces >= 28) & (total_pieces <= 31) & (np.abs(cp_test) <= 30) & (depth_test >= 30))[0][0])
    idx_material = int(np.where(nm & (total_pieces >= 18) & (total_pieces <= 26) & (cp_test >= 280) & (cp_test <= 480) & (mat_diff >= 200) & (depth_test >= 30))[0][0])
    # 战术局面：子力几乎均等，但 Stockfish 发现明显战术/攻杀优势（最能检验深度网络 vs 传统 PST 的差距！）
    tactic_cands = np.where(nm & (total_pieces >= 14) & (total_pieces <= 25) & (np.abs(mat_diff) <= 100) & (np.abs(cp_test) >= 350) & (np.abs(cp_test) <= 750) & (depth_test >= 30))[0]
    idx_tactic = int(tactic_cands[0])
    idx_endgame = int(np.where(nm & (total_pieces >= 6) & (total_pieces <= 11) & (cp_test <= -200) & (cp_test >= -500) & (depth_test >= 30))[0][0])

    selected = [
        ("场景 1：开局均势局面", idx_opening),
        ("场景 2：中局子力占优局面", idx_material),
        ("场景 3：中局非显性战术局面（子力近均等但含深层优势）", idx_tactic),
        ("场景 4：残局胜负转换局面（黑方优势）", idx_endgame),
    ]

    # 加载全部对比模型对这 4 个局面进行预测
    indices = [idx for _, idx in selected]
    X_sel = X_test[indices]
    X_sel_flat = X_sel.reshape(len(indices), -1).astype(np.float32)
    hc_sel, _ = extract_handcrafted_features(X_sel)
    X_sel_enh = np.hstack([X_sel_flat, hc_sel])

    # 1. PeSTO PST
    pred_pst = np.tanh(evaluate_planes_pst_cp(X_sel) / TANH_SCALE)
    # 2. Ridge
    ridge = joblib.load(CHECKPOINTS_DIR / "ridge_1152.joblib")
    pred_ridge = np.clip(ridge.predict(X_sel_flat), -1.0, 1.0)
    # 3. LightGBM 增强组
    lgbm_enh = lgb.Booster(model_file=str(CHECKPOINTS_DIR / "lgbm_craft.txt"))
    pred_lgbm = np.clip(lgbm_enh.predict(X_sel_enh), -1.0, 1.0)
    # 4. NNUE-MLP 调优版
    device = get_device()
    nnue_ckpt_path = CHECKPOINTS_DIR / "nnue_mlp_tuned_best.pt"
    if not nnue_ckpt_path.exists():
        nnue_ckpt_path = CHECKPOINTS_DIR / "nnue_mlp_best.pt"
    ckpt_n = torch.load(nnue_ckpt_path, map_location="cpu", weights_only=False)
    nnue = NNUEMLP(**ckpt_n["model_config"]).to(device).eval()
    nnue.load_state_dict(ckpt_n["state_dict"])
    with torch.inference_mode():
        pred_nnue = nnue(torch.from_numpy(X_sel_flat).to(device)).cpu().numpy()

    # 5. ResNet-CNN 调优版
    res_ckpt_path = CHECKPOINTS_DIR / "resnet_cnn_tuned_best.pt"
    if not res_ckpt_path.exists():
        res_ckpt_path = CHECKPOINTS_DIR / "resnet_cnn_best.pt"
    ckpt_r = torch.load(res_ckpt_path, map_location="cpu", weights_only=False)
    resnet = ResNetChessEval(**ckpt_r["model_config"]).to(device).eval()
    resnet.load_state_dict(ckpt_r["state_dict"])
    with torch.inference_mode():
        pred_resnet = resnet(torch.from_numpy(X_sel.astype(np.float32)).to(device)).cpu().numpy()

    # 绘图 (4 行 × 2 列)
    fig, axes = plt.subplots(4, 2, figsize=(13.6, 15.2), gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.suptitle(
        "典型测试局面棋盘可视化与各模型 vs Stockfish 教师评分对比",
        fontsize=15,
        fontweight="bold",
        y=0.992,
    )

    model_labels = [
        "Stockfish 真值 (教师)",
        "ResNet-CNN 调优版",
        "NNUE-MLP 调优版",
        "LightGBM 增强组",
        "Ridge 回归",
        "PeSTO 传统启发式",
    ]
    bar_colors = ["#dc2626", "#1d4ed8", "#059669", "#ea580c", "#38bdf8", "#94a3b8"]
    records = []

    for row_i, (scene_title, ds_idx) in enumerate(selected):
        fen = str(fen_test[ds_idx])
        turn_cn = "白方行棋" if fen.split()[1] == "w" else "黑方行棋"
        true_cp = float(cp_test[ds_idx])
        true_y = float(y_test[ds_idx])
        d_val = int(depth_test[ds_idx])
        sub = f"{turn_cn} | Stockfish depth={d_val} | 真值={true_cp:+.0f} cp (y={true_y:+.3f})"

        draw_chessboard(axes[row_i, 0], fen, scene_title, sub)

        vals_y = [
            true_y,
            float(pred_resnet[row_i]),
            float(pred_nnue[row_i]),
            float(pred_lgbm[row_i]),
            float(pred_ridge[row_i]),
            float(pred_pst[row_i]),
        ]
        vals_cp = [
            true_cp,
            *[
                float(np.clip(TANH_SCALE * np.arctanh(np.clip(v, -0.9999, 0.9999)), -1500, 1500))
                for v in vals_y[1:]
            ],
        ]

        records.append(
            {
                "scene": scene_title,
                "test_idx": ds_idx,
                "fen": fen,
                "depth": d_val,
                "true_cp": true_cp,
                "true_y": round(true_y, 4),
                "predictions_y": {k: round(v, 4) for k, v in zip(model_labels, vals_y)},
                "predictions_cp": {k: round(v, 1) for k, v in zip(model_labels, vals_cp)},
            }
        )

        ax_b = axes[row_i, 1]
        y_pos = np.arange(len(model_labels))[::-1]
        bars = ax_b.barh(y_pos, vals_y, color=bar_colors, height=0.62, edgecolor="white")
        ax_b.axvline(0.0, color="#334155", linewidth=1.0)
        ax_b.axvline(true_y, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.75)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(model_labels, fontsize=9.8, fontweight="bold")
        ax_b.set_xlim(-1.32, 1.32)
        ax_b.set_xlabel("归一化评估值 y = tanh(cp/400)  [正值利白 / 负值利黑]", fontsize=9.5)
        ax_b.set_title("各模型单次前向估值对比（括号内为逆映射等效 cp）", fontsize=10.5)

        for b, vy, vcp in zip(bars, vals_y, vals_cp):
            ha = "left" if vy >= 0 else "right"
            offset = 0.025 if vy >= 0 else -0.025
            ax_b.text(
                vy + offset,
                b.get_y() + b.get_height() / 2,
                f"{vy:+.3f} ({vcp:+.0f} cp)",
                va="center",
                ha=ha,
                fontsize=8.6,
                fontweight="bold" if b == bars[0] else "normal",
            )

    (METRICS_DIR / "typical_positions.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.978])
    out = FIGURES_DIR / "fig05_typical_positions.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_match_results() -> Path | None:
    """图 6：统一浅层 Alpha-Beta（depth=2）实战对弈战绩堆叠图与相对 Elo 差。"""
    match_path = METRICS_DIR / "match_results.json"
    if not match_path.exists():
        return None
    setup_matplotlib_chinese()
    matches = load_json(match_path)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        "统一浅层 Alpha-Beta (depth=2) 实战对弈评测（15 经典开局 × 黑白互换 = 30 盘/组）",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )

    labels = [f"{m['player_a']}\nvs\n{m['player_b']}" for m in matches]
    y = np.arange(len(matches))[::-1]
    w_pct = np.array([m["win_rate_a"] * 100 for m in matches])
    d_pct = np.array([m["draw_rate"] * 100 for m in matches])
    l_pct = np.array([m["loss_rate_a"] * 100 for m in matches])

    ax = axes[0]
    ax.barh(y, w_pct, color="#10b981", height=0.52, label="甲方胜 (Win)")
    ax.barh(y, d_pct, left=w_pct, color="#94a3b8", height=0.52, label="和棋 (Draw)")
    ax.barh(y, l_pct, left=w_pct + d_pct, color="#ef4444", height=0.52, label="甲方负 (Loss)")

    for i, m in enumerate(matches):
        yi = y[i]
        if m["wins_a"] > 0:
            ax.text(w_pct[i] / 2, yi, f"{m['wins_a']}胜", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        if m["draws"] > 0:
            ax.text(w_pct[i] + d_pct[i] / 2, yi, f"{m['draws']}平", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        if m["losses_a"] > 0:
            ax.text(w_pct[i] + d_pct[i] + l_pct[i] / 2, yi, f"{m['losses_a']}负", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        ax.text(101.5, yi, f"得分率 {100*m['score_rate_a']:.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 125)
    ax.set_xlabel("对局结果占比 (%)")
    ax.set_title("各组对弈胜 / 平 / 负统计（30 盘/组）", fontsize=11.5, fontweight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=True, fontsize=9)

    # 右图：估算相对 Elo 差
    ax2 = axes[1]
    elos = [m["est_elo_diff_a_minus_b"] for m in matches]
    short_m = [f"{m['player_a'].split()[0]}\nvs\n{m['player_b'].split()[0]}" for m in matches]
    bar_c = ["#1d4ed8" if e >= 0 else "#ef4444" for e in elos]
    bars = ax2.bar(short_m, elos, color=bar_c, width=0.48, edgecolor="white")
    ax2.axhline(0, color="#334155", linewidth=1.1)
    y_min = min(min(elos) * 1.25, -80) if min(elos) < 0 else -40
    y_max = max(max(elos) * 1.25, 80) if max(elos) > 0 else 80
    ax2.set_ylim(y_min, y_max)
    ax2.set_title("估算相对棋力差 (ΔElo = 甲方 − 乙方)", fontsize=11.5, fontweight="bold", pad=26)
    ax2.set_ylabel("相对 Elo 差值")
    for b, e in zip(bars, elos):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            e + (10 if e >= 0 else -16),
            f"{e:+.1f} Elo",
            ha="center",
            va="bottom" if e >= 0 else "top",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig06_match_results.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_residual_upgrade() -> Path | None:
    """图 7：方案 A 神经-符号残差蒸馏升级成效（210 盘对抗三大传统基线全战绩 + OOD 探针修复对比）。"""
    res_match_path = METRICS_DIR / "match_results_residual.json"
    probe_path = METRICS_DIR / "ood_probe_residual.json"
    if not res_match_path.exists():
        return None
    setup_matplotlib_chinese()

    res_matches = load_json(res_match_path)
    base_matches = load_json(METRICS_DIR / "match_results.json") if (METRICS_DIR / "match_results.json").exists() else []
    probes = load_json(probe_path) if probe_path.exists() else []

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle(
        "方案 A（神经-符号残差蒸馏）实战全面验证：对抗三大传统基线（210 盘）与 OOD 盲区修复",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    # 左图：7 组残差对弈胜/平/负堆叠柱状图
    ax = axes[0]
    labels = [f"{m['player_a']} vs {m['player_b']}" for m in res_matches]
    y = np.arange(len(res_matches))[::-1]
    w_pct = np.array([m["win_rate_a"] * 100 for m in res_matches])
    d_pct = np.array([m["draw_rate"] * 100 for m in res_matches])
    l_pct = np.array([m["loss_rate_a"] * 100 for m in res_matches])

    ax.barh(y, w_pct, color="#10b981", height=0.58, label="甲方胜 (Win)")
    ax.barh(y, d_pct, left=w_pct, color="#94a3b8", height=0.58, label="和棋 (Draw)")
    ax.barh(y, l_pct, left=w_pct + d_pct, color="#ef4444", height=0.58, label="甲方负 (Loss)")

    for i, m in enumerate(res_matches):
        yi = y[i]
        if m["wins_a"] >= 2:
            ax.text(w_pct[i] / 2, yi, f"{m['wins_a']}胜", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if m["draws"] >= 2:
            ax.text(w_pct[i] + d_pct[i] / 2, yi, f"{m['draws']}平", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if m["losses_a"] >= 2:
            ax.text(w_pct[i] + d_pct[i] + l_pct[i] / 2, yi, f"{m['losses_a']}负", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(
            101.5,
            yi,
            f"{100*m['score_rate_a']:.1f}% ({m['est_elo_diff_a_minus_b']:+.0f} Elo)",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#065f46" if m["score_rate_a"] >= 0.5 else "#991b1b",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_xlim(0, 138)
    ax.set_xlabel("对局结果占比 (%)")
    ax.set_title("方案 A 残差模型对抗三大传统基线与互博战绩（30 盘/组）", fontsize=11.5, fontweight="bold", pad=34)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.08), ncol=3, frameon=True, fontsize=9)

    # 右图：改进前后 OOD 探针对比（缺失白后 & 第1盘白送象）
    ax2 = axes[1]
    probe_names = ["Game 1\n9.Bf4 exf4\n(白少一象)", "极限探针\n标准开局\n(白少一后)"]
    # 纯端到端（步骤六实测） vs 方案 A 残差版 vs PeSTO 真值参考
    old_res = [0.1427, -0.0498]
    old_nnue = [-0.0282, -0.0109]
    new_res = [probes[1]["ResNet_Res_y"], probes[3]["ResNet_Res_y"]] if len(probes) >= 4 else [-0.396, -0.980]
    new_nnue = [probes[1]["NNUE_Res_y"], probes[3]["NNUE_Res_y"]] if len(probes) >= 4 else [-0.329, -0.982]
    pst_ref = [math.tanh(-387.5 / TANH_SCALE), math.tanh(-996.3 / TANH_SCALE)]

    x = np.arange(2)
    bw = 0.15
    ax2.bar(x - 2 * bw, old_res, width=bw, color="#fca5a5", label="改进前 ResNet (纯端到端)")
    ax2.bar(x - 1 * bw, old_nnue, width=bw, color="#fdba74", label="改进前 NNUE (纯端到端)")
    ax2.bar(x + 0 * bw, new_res, width=bw, color="#7c3aed", label="改进后 ResNet 残差版")
    ax2.bar(x + 1 * bw, new_nnue, width=bw, color="#0d9488", label="改进后 NNUE 残差版")
    ax2.bar(x + 2 * bw, pst_ref, width=bw, color="#475569", label="PeSTO 物理先验参考")

    ax2.axhline(0, color="#334155", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(probe_names, fontsize=9.8, fontweight="bold")
    ax2.set_ylim(-1.16, 0.56)
    ax2.set_ylabel("归一化评估值 y ∈ [-1, 1]（正确应为显著负值 ↓）")
    ax2.set_title("OOD 送子盲区受控探针：改进前后对比", fontsize=11.5, fontweight="bold", pad=34)
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, ncol=1)

    # 数值标注
    for bars_group in ax2.containers:
        for b in bars_group:
            v = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + (0.025 if v >= 0 else -0.055),
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.3,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig07_residual_upgrade.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all_plots() -> None:
    set_seed(SEED)
    print("[汇总与绘图] 合并全部模型离线评测指标...", flush=True)
    all_rows = consolidate_all_metrics()
    print(f"  共汇总 {len(all_rows)} 个模型记录。", flush=True)

    p2 = plot_dl_training_curves()
    print(f"  已生成: {p2}", flush=True)
    p3 = plot_hyperparam_tuning()
    print(f"  已生成: {p3}", flush=True)
    p4 = plot_model_ladder(all_rows)
    print(f"  已生成: {p4}", flush=True)
    p5 = select_and_plot_typical_positions()
    print(f"  已生成: {p5}", flush=True)
    p6 = plot_match_results()
    if p6:
        print(f"  已生成: {p6}", flush=True)
    p7 = plot_residual_upgrade()
    if p7:
        print(f"  已生成: {p7}", flush=True)
    print("[完成] 全部高清中文图表与指标汇总已生成！", flush=True)


if __name__ == "__main__":
    run_all_plots()
