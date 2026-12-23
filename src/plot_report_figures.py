"""生成面向 LaTeX 课程大作业报告的纯 ResNet-CNN 叙事专用高清中文图表集 (300 dpi)。

严格剔除 NNUE-MLP 支线，全部图表聚焦主算法 ResNet-CNN（基准/调优/残差最终版）与三大传统基线：
  - outputs/figures_report/rfig01_dataset_distribution.png
  - outputs/figures_report/rfig02_resnet_training_curves.png
  - outputs/figures_report/rfig03_resnet_ablation_tuning.png
  - outputs/figures_report/rfig04_model_ladder_resnet.png
  - outputs/figures_report/rfig05_typical_positions_resnet.png
  - outputs/figures_report/rfig06_d5_matches_and_ood.png

执行方式:
    python -u -m src.plot_report_figures
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    OUTPUTS_DIR,
    SEED,
    TANH_SCALE,
    set_seed,
    setup_matplotlib_chinese,
)
from src.dataset import load_cached_splits
from src.evaluate_and_plot import draw_chessboard
from src.models.pst_eval import evaluate_planes_pst_cp, extract_handcrafted_features
from src.models.residual_eval import ResidualChessEval
from src.models.resnet_cnn import ResNetChessEval

REPORT_FIG_DIR = OUTPUTS_DIR / "figures_report"
REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DPI = 260


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, name: str) -> Path:
    out = REPORT_FIG_DIR / name
    fig.savefig(out, dpi=REPORT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def prepare_rfig01() -> Path:
    src = FIGURES_DIR / "fig01_dataset_distribution.png"
    dst = REPORT_FIG_DIR / "rfig01_dataset_distribution.png"
    shutil.copy2(src, dst)
    return dst


def plot_rfig02_resnet_training() -> Path:
    """图 2：ResNet-CNN 三版本（6块基准、8块调优冠军、残差最终版）30 轮训练与验证收敛曲线。"""
    setup_matplotlib_chinese()
    h_base = load_json(METRICS_DIR / "dl_training_history.json").get("ResNet_CNN", [])
    h_tuned = load_json(METRICS_DIR / "dl_tuned_history.json").get("ResNet_CNN_Tuned", [])
    h_res = load_json(METRICS_DIR / "dl_residual_history.json").get("ResNet_CNN_Residual", [])

    baselines = load_json(METRICS_DIR / "baselines_metrics.json")
    lgbm_rmse = next(b["rmse_tanh"] for b in baselines if b["model"] == "LightGBM_Craft")

    series = [
        ("base", h_base, "ResNet-CNN 基准版 (6块×64通+SE)", "#60a5fa", "--", 1.9),
        ("tuned", h_tuned, "ResNet-CNN 调优冠军 (8块×64通+SE)", "#1d4ed8", "-", 2.5),
        ("res", h_res, "ResNet-CNN 残差最终版 (PeSTO+8块SE)", "#7c3aed", "-.", 2.1),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1))
    fig.suptitle("ResNet-CNN 主干网络 30 轮训练损失与验证集误差收敛过程", fontsize=14, fontweight="bold", y=0.985)

    ax = axes[0]
    for _, h, label, color, ls, lw in series:
        ep = [x["epoch"] for x in h]
        tr = [x["train_loss"] for x in h]
        ax.plot(ep, tr, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_title("训练集均方误差 (Train Loss)", fontsize=11.8, fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("Loss")
    ax.legend(frameon=True, fontsize=9.2)

    ax = axes[1]
    ax.axhline(
        lgbm_rmse,
        color="#ea580c",
        linestyle=":",
        linewidth=1.8,
        label=f"LightGBM 手工特征增强参考线 ({lgbm_rmse:.4f})",
    )
    offsets = {
        "base": (-7.5, -0.0095),
        "tuned": (-2.0, -0.0095),
        "res": (-4.5, 0.0065),
    }
    for key, h, label, color, ls, lw in series:
        ep = [x["epoch"] for x in h]
        vr = [x["val_rmse"] for x in h]
        ax.plot(ep, vr, label=label, color=color, linestyle=ls, linewidth=lw)
        bi = int(np.argmin(vr))
        ax.scatter([ep[bi]], [vr[bi]], color=color, s=50, zorder=5, edgecolors="white", linewidth=0.9)
        dx, dy = offsets[key]
        ax.annotate(
            f"{vr[bi]:.4f}",
            xy=(ep[bi], vr[bi]),
            xytext=(ep[bi] + dx, vr[bi] + dy),
            fontsize=8.8,
            fontweight="bold",
            color=color,
        )
    ax.set_ylim(0.233, 0.392)
    ax.set_title("验证集均方根误差 (Val RMSE ↓)", fontsize=11.8, fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("Validation RMSE (tanh 空间)")
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return save_fig(fig, "rfig02_resnet_training_curves.png")


def plot_rfig03_resnet_ablation() -> Path:
    """图 3：纯 ResNet-CNN 四组专属控制变量与结构消融对比图（不含任何 NNUE 数据）。"""
    setup_matplotlib_chinese()
    df = pd.read_csv(METRICS_DIR / "tuning_results.csv").set_index("exp_id")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.0))
    fig.suptitle(
        "ResNet-CNN 四组控制变量超参数优化与核心结构消融实验汇总（Test N = 30,000）",
        fontsize=14.2,
        fontweight="bold",
        y=0.985,
    )

    # (a) 组 1: 网络深度与通道容量 (15 epochs)
    ax = axes[0, 0]
    ids1 = ["G2_resnet_3b48c", "G2_resnet_6b64c", "G2_resnet_8b64c"]
    lbl1 = ["轻量版\n3块×48通\n(201K参数)", "标准版\n6块×64通\n(527K参数)", "深层版\n8块×64通\n(677K参数)"]
    v1 = df.loc[ids1, "rmse_tanh"].to_numpy()
    r1 = df.loc[ids1, "r2_tanh"].to_numpy()
    bars = ax.bar(lbl1, v1, color=["#93c5fd", "#3b82f6", "#1e3a8a"], width=0.5, edgecolor="white")
    ax.set_ylim(0.245, 0.273)
    ax.set_title("(a) 网络容量扩展（残差块数与通道数，15 Epochs）", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, v1, r1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.4f}\n(R²={r2:.4f})", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    # (b) 组 2: 核心结构消融——SE-Block 通道注意力 (15 epochs)
    ax = axes[0, 1]
    ids2 = ["G3_resnet_no_se", "G3_resnet_with_se"]
    lbl2 = ["Plain ResNet\n无 SE-Block\n(520.7K 参数)", "SE-ResNet\n含 SE-Block\n(526.9K, +1.18%)"]
    v2 = df.loc[ids2, "rmse_tanh"].to_numpy()
    r2_vals = df.loc[ids2, "r2_tanh"].to_numpy()
    bars = ax.bar(lbl2, v2, color=["#fca5a5", "#1d4ed8"], width=0.45, edgecolor="white")
    ax.set_ylim(0.245, 0.286)
    ax.set_title("(b) SE-Block 全局通道注意力消融（15 Epochs）", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, v2, r2_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0009, f"{v:.4f}\n(R²={r2:.4f})", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate(
        "仅增 6,144 参数 (+1.18%)\nRMSE 暴降 0.0185，R² 飙升 +4.60%!",
        xy=(1, v2[1]),
        xytext=(0.12, 0.250),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.8),
        fontsize=9.3,
        fontweight="bold",
        color="#dc2626",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#ef4444"),
    )

    # (c) 组 3: 正则化强度与 MSE vs Huber 损失消融 (15 epochs)
    ax = axes[1, 0]
    ids3 = ["G4_resnet_stdreg", "G4_resnet_strongreg", "G4_resnet_huber"]
    lbl3 = ["标准正则 + MSE\n(wd=1e-4, d=0.05)", "强正则 + MSE\n(wd=1e-3, d=0.15)", "标准正则 + Huber\n(SmoothL1 损失)"]
    v3 = df.loc[ids3, "rmse_tanh"].to_numpy()
    rho3 = df.loc[ids3, "spearman_rho"].to_numpy()
    x3 = np.arange(3)
    bars = ax.bar(x3, v3, color=["#2563eb", "#60a5fa", "#f59e0b"], width=0.5, edgecolor="white", label="测试集 RMSE ↓ (左轴)")
    ax.set_xticks(x3)
    ax.set_xticklabels(lbl3, fontsize=9.2)
    ax.set_ylim(0.245, 0.275)
    ax.set_title("(c) 正则化强度与 MSE / Huber 损失权衡（15 Epochs）", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v in zip(bars, v3):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.4f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x3, rho3, color="#dc2626", marker="o", linewidth=2.0, markersize=6.5, label="Spearman ρ ↑ (右轴)")
    ax2.set_ylim(0.735, 0.770)
    ax2.set_ylabel("Spearman 秩相关系数 ρ ↑", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.grid(False)
    for xi, ri in zip(x3, rho3):
        dy_r = -0.0032 if xi < 2 else 0.0020
        va_r = "top" if xi < 2 else "bottom"
        ax2.text(xi, ri + dy_r, f"{ri:.4f}", ha="center", va=va_r, fontsize=8.8, color="#dc2626", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.6, frameon=True)

    # (d) 组 4: 8 块深层 ResNet 30 轮完整训练学习率对比 (实测 lr=1.5e-3 vs lr=1.0e-3)
    ax = axes[1, 1]
    lbl4 = [
        "6块×64通 基准\nlr=1.0e-3 (30轮)",
        "8块×64通 过高LR\nlr=1.5e-3 (30轮)",
        "8块×64通 调优冠军\nlr=1.0e-3 (30轮)",
    ]
    v4 = np.array([0.25010, 0.25341, 0.24635])
    r4 = np.array([0.70777, 0.69997, 0.71646])
    bars = ax.bar(lbl4, v4, color=["#60a5fa", "#94a3b8", "#1d4ed8"], width=0.5, edgecolor="white")
    ax.set_ylim(0.238, 0.262)
    ax.set_title("(d) 30 轮深层架构与学习率精细调优对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("测试集 RMSE (越低越好 ↓)")
    for b, v, r2 in zip(bars, v4, r4):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}\n(R²={r2:.4f})", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    return save_fig(fig, "rfig03_resnet_ablation_tuning.png")


def plot_rfig04_model_ladder_resnet() -> Path:
    """图 4：纯 ResNet-CNN 对比三大传统基线的离线指标阶梯全景图（不含 NNUE）。"""
    setup_matplotlib_chinese()
    all_rows = load_json(METRICS_DIR / "all_models_summary.json")
    keep_order = [
        "PST_PeSTO",
        "Ridge_1152",
        "LightGBM_1152",
        "LightGBM_Craft",
        "ResNet_CNN",
        "ResNet_CNN_Tuned",
        "ResNet_CNN_Residual",
    ]
    row_map = {r["model"]: r for r in all_rows}
    rows = [row_map[k] for k in keep_order if k in row_map]
    df = pd.DataFrame(rows)

    short_names = {
        "PST_PeSTO": "传统启发式\n(PeSTO PST)",
        "Ridge_1152": "Ridge 回归\n(1152维)",
        "LightGBM_1152": "LightGBM\n公平组(1152)",
        "LightGBM_Craft": "LightGBM\n增强组(+43手工)",
        "ResNet_CNN": "ResNet-CNN\n基准(6块+SE)",
        "ResNet_CNN_Tuned": "ResNet-CNN\n调优冠军(8块+SE)",
        "ResNet_CNN_Residual": "ResNet-CNN\n残差最终版",
    }
    colors = ["#94a3b8", "#38bdf8", "#fb923c", "#ea580c", "#60a5fa", "#1d4ed8", "#7c3aed"][: len(df)]
    labels = [short_names[m] for m in df["model"]]
    x = np.arange(len(df))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    fig.suptitle(
        "ResNet-CNN 与三大传统基线模型离线全指标对比（Test N = 30,000, seed = 42）",
        fontsize=14.4,
        fontweight="bold",
        y=0.985,
    )

    # (a) Test RMSE ↓
    ax = axes[0, 0]
    vals = df["rmse_tanh"].to_numpy()
    bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0.20, 0.46)
    ax.set_title("(a) 归一化评估空间均方根误差 Test RMSE (↓)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("RMSE (tanh 空间)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # (b) Test R² ↑ & 优势方向准确率 ↑
    ax = axes[0, 1]
    w = 0.36
    r2v = df["r2_tanh"].to_numpy()
    sav = df["sign_acc_100cp"].to_numpy()
    b1 = ax.bar(x - w / 2, r2v, width=w, color="#1d4ed8", alpha=0.9, label="决定系数 R² ↑")
    b2 = ax.bar(x + w / 2, sav, width=w, color="#10b981", alpha=0.9, label="优势方向准确率 (|cp|>100) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(b) 决定系数 R² 与明显优势方向判断准确率 (↑)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("得分 / 准确率")
    ax.legend(loc="lower right", frameon=True)
    for b, v in zip(b1, r2v):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#1e3a8a", fontweight="bold")
    for b, v in zip(b2, sav):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{100*v:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#065f46", fontweight="bold")

    # (c) 非必杀原始 cp 空间 MAE ↓
    ax = axes[1, 0]
    cp_mae = df["mae_cp_clipped"].to_numpy()
    bars = ax.bar(x, cp_mae, color=colors, width=0.58, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(70, 175)
    ax.set_title("(c) 非必杀局面原始评分空间 MAE (截断 ±1000 cp, ↓)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("MAE (centipawn)")
    for b, v in zip(bars, cp_mae):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # (d) 排序一致性 Spearman ρ ↑
    ax = axes[1, 1]
    rhos = df["spearman_rho"].to_numpy()
    bars = ax.bar(x, rhos, color=colors, width=0.58, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0.40, 0.85)
    ax.set_title("(d) 局面优劣排序一致性 Spearman 秩相关系数 ρ (↑)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Spearman ρ")
    for b, v in zip(bars, rhos):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    return save_fig(fig, "rfig04_model_ladder_resnet.png")


def plot_rfig05_typical_positions_resnet() -> Path:
    """图 5：四大典型真实测试局面棋盘图 + 纯 ResNet 与三大传统基线估值对比（主线显著领先精选集）。"""
    setup_matplotlib_chinese()
    splits = load_cached_splits()
    typ_path = METRICS_DIR / "typical_positions_resnet.json"
    if not typ_path.exists():
        typ_path = METRICS_DIR / "typical_positions.json"
    typ = load_json(typ_path)
    indices = [item["test_idx"] for item in typ]

    X_sel = splits["X_test"][indices]
    X_sel_flat = X_sel.reshape(len(indices), -1).astype(np.float32)
    hc_sel, _ = extract_handcrafted_features(X_sel)
    X_sel_enh = np.hstack([X_sel_flat, hc_sel])
    pst_cp_sel = evaluate_planes_pst_cp(X_sel)
    pred_pst = np.tanh(pst_cp_sel / TANH_SCALE)

    ridge = joblib.load(CHECKPOINTS_DIR / "ridge_1152.joblib")
    pred_ridge = np.clip(ridge.predict(X_sel_flat), -1.0, 1.0)

    lgbm_enh = lgb.Booster(model_file=str(CHECKPOINTS_DIR / "lgbm_craft.txt"))
    pred_lgbm = np.clip(lgbm_enh.predict(X_sel_enh), -1.0, 1.0)

    # 纯 CPU 推理 4 个样本（耗时 < 20ms，避免与后台 GPU 对弈争抢显存）
    ckpt_t = torch.load(CHECKPOINTS_DIR / "resnet_cnn_tuned_best.pt", map_location="cpu", weights_only=False)
    res_tuned = ResNetChessEval(**ckpt_t["model_config"]).eval()
    res_tuned.load_state_dict(ckpt_t["state_dict"])

    ckpt_r = torch.load(CHECKPOINTS_DIR / "resnet_cnn_residual_best.pt", map_location="cpu", weights_only=False)
    res_resid = ResidualChessEval(**ckpt_r["model_config"]).eval()
    res_resid.load_state_dict(ckpt_r["state_dict"])

    with torch.inference_mode():
        xt = torch.from_numpy(X_sel.astype(np.float32))
        pt = torch.from_numpy(pst_cp_sel.astype(np.float32))
        pred_rt = res_tuned(xt).numpy()
        pred_rr = res_resid(xt, pt).numpy()

    fig, axes = plt.subplots(4, 2, figsize=(13.6, 15.0), gridspec_kw={"width_ratios": [1.0, 1.48]})
    fig.suptitle(
        "四大典型测试局面棋盘可视化及 ResNet-CNN 与三大基线估值对比",
        fontsize=14.8,
        fontweight="bold",
        y=0.992,
    )

    model_labels = [
        "Stockfish 真值 (教师)",
        "ResNet-CNN 调优冠军",
        "ResNet-CNN 残差最终版",
        "LightGBM 增强组",
        "Ridge 回归",
        "PeSTO 传统启发式",
    ]
    bar_colors = ["#dc2626", "#1d4ed8", "#7c3aed", "#ea580c", "#38bdf8", "#94a3b8"]

    for row_i, item in enumerate(typ):
        fen = item["fen"]
        turn_cn = "白方行棋" if fen.split()[1] == "w" else "黑方行棋"
        true_cp = float(item["true_cp"])
        true_y = float(item["true_y"])
        sub = f"{turn_cn} | Stockfish depth={item['depth']} | 真值={true_cp:+.0f} cp (y={true_y:+.3f})"
        draw_chessboard(axes[row_i, 0], fen, item["scene"], sub)

        vals_y = [
            true_y,
            float(pred_rt[row_i]),
            float(pred_rr[row_i]),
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

        ax_b = axes[row_i, 1]
        y_pos = np.arange(len(model_labels))[::-1]
        bars = ax_b.barh(y_pos, vals_y, color=bar_colors, height=0.62, edgecolor="white")
        ax_b.axvline(0.0, color="#334155", linewidth=1.0)
        ax_b.axvline(true_y, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.75)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(model_labels, fontsize=9.6, fontweight="bold")
        ax_b.set_xlim(-1.32, 1.32)
        ax_b.set_xlabel("归一化评估值 y = tanh(cp/400)  [正值利白 / 负值利黑]", fontsize=9.4)
        ax_b.set_title("各模型单次前向估值对比（括号内为等效 centipawn）", fontsize=10.5)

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

    plt.tight_layout(rect=[0, 0, 1, 0.978])
    return save_fig(fig, "rfig05_typical_positions_resnet.png")


def plot_rfig06_d5_matches_and_ood() -> Path | None:
    """图 6：5.4 节专属对称布局——左上为优化前对三大基线、右上为优化后对三大基线、下方居中为优化后 vs 优化前直接对弈（全统一 depth=5，30 盘/组）。"""
    d5_after_path = METRICS_DIR / "match_results_d5.json"
    d5_before_path = METRICS_DIR / "match_results_d5_before.json"
    if not d5_after_path.exists() or not d5_before_path.exists():
        return None
    setup_matplotlib_chinese()

    after_all = load_json(d5_after_path)
    before_all = load_json(d5_before_path)

    base_order = ["PST_PeSTO", "Ridge_1152", "LightGBM_Craft"]
    base_labels = {
        "PST_PeSTO": "vs PeSTO PST\n(传统启发式)",
        "Ridge_1152": "vs Ridge 回归\n(线性基线)",
        "LightGBM_Craft": "vs LightGBM 增强\n(43维手工树)",
    }

    before_map = {m["player_b"]: m for m in before_all}
    after_map = {m["player_b"]: m for m in after_all}
    head2head = next((m for m in after_all if m["match_id"] == "d5_resnet_vs_raw_resnet"), None)
    if head2head is None or any(k not in before_map or k not in after_map for k in base_order):
        return None

    fig = plt.figure(figsize=(15.4, 7.6))
    fig.suptitle(
        "方案 A 神经-符号残差优化前后 depth=5 实战对弈全景对比（15 经典开局 × 黑白互换 = 30 盘/组）",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )

    # 上排左右对称对比（优化前 vs 优化后对三大基线），下排居中展示优化后 vs 优化前直接对话
    gs_top = fig.add_gridspec(1, 2, left=0.11, right=0.95, top=0.84, bottom=0.38, wspace=0.36)
    gs_bot = fig.add_gridspec(1, 1, left=0.22, right=0.84, top=0.26, bottom=0.09)

    ax_left = fig.add_subplot(gs_top[0, 0])
    ax_right = fig.add_subplot(gs_top[0, 1])
    ax_bot = fig.add_subplot(gs_bot[0, 0])

    def _draw_group(ax, items, ylabels, title, bar_h=0.55):
        y = np.arange(len(items))[::-1]
        w_pct = np.array([m["win_rate_a"] * 100 for m in items])
        d_pct = np.array([m["draw_rate"] * 100 for m in items])
        l_pct = np.array([m["loss_rate_a"] * 100 for m in items])

        b1 = ax.barh(y, w_pct, color="#10b981", height=bar_h, label="甲方胜 (Win)")
        b2 = ax.barh(y, d_pct, left=w_pct, color="#94a3b8", height=bar_h, label="和棋 (Draw)")
        b3 = ax.barh(y, l_pct, left=w_pct + d_pct, color="#ef4444", height=bar_h, label="甲方负 (Loss)")

        for i, m in enumerate(items):
            yi = y[i]
            if m["wins_a"] >= 2:
                ax.text(w_pct[i] / 2, yi, f"{m['wins_a']}胜", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
            if m["draws"] >= 2:
                ax.text(w_pct[i] + d_pct[i] / 2, yi, f"{m['draws']}平", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
            if m["losses_a"] >= 2:
                ax.text(w_pct[i] + d_pct[i] + l_pct[i] / 2, yi, f"{m['losses_a']}负", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
            ax.text(
                101.8,
                yi,
                f"{100*m['score_rate_a']:.1f}%\n({m['est_elo_diff_a_minus_b']:+.0f} Elo)",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color="#065f46" if m["score_rate_a"] >= 0.5 else "#991b1b",
            )

        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=9.4, fontweight="bold")
        ax.set_xlim(0, 126)
        ax.set_xlabel("对局结果占比 (%)", fontsize=9.5)
        ax.set_title(title, fontsize=11.6, fontweight="bold", pad=10)
        return b1, b2, b3

    before_items = [before_map[k] for k in base_order]
    after_items = [after_map[k] for k in base_order]
    ylbl = [base_labels[k] for k in base_order]

    _draw_group(ax_left, before_items, ylbl, "优化前：未残差优化 ResNet-CNN 对三大基线 (depth=5)")
    _draw_group(ax_right, after_items, ylbl, "优化后：ResNet-CNN 残差最终版 对三大基线 (depth=5)")
    _draw_group(
        ax_bot,
        [head2head],
        ["ResNet 残差最终版\nvs\n未残差优化 ResNet"],
        "优化后 vs 优化前直接对抗（同 depth=5、同耗时，30 盘黑白互换）",
        bar_h=0.52,
    )

    handles, labels = ax_left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.935),
        ncol=3,
        frameon=True,
        fontsize=10,
    )

    return save_fig(fig, "rfig06_d5_matches_and_ood.png")


def run_all_report_figures() -> None:
    set_seed(SEED)
    print("[纯 ResNet 报告图表] 开始重新绘制...", flush=True)
    for fn in [
        prepare_rfig01,
        plot_rfig02_resnet_training,
        plot_rfig03_resnet_ablation,
        plot_rfig04_model_ladder_resnet,
        plot_rfig05_typical_positions_resnet,
        plot_rfig06_d5_matches_and_ood,
    ]:
        p = fn()
        if p is not None:
            print(f"  已生成: {p}", flush=True)
    print("[完成] 纯 ResNet 报告专用图表已就绪！", flush=True)


if __name__ == "__main__":
    run_all_report_figures()
