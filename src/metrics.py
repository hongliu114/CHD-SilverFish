"""统一离线评估指标与推理延迟基准测试工具。"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import CP_CLIP_FOR_METRICS, SIGN_ACC_THRESHOLD_CP, TANH_SCALE


def tanh_to_cp(y: np.ndarray, scale: float = TANH_SCALE, clip_cp: float = CP_CLIP_FOR_METRICS) -> np.ndarray:
    """将 tanh 归一化预测值安全逆映射回 centipawn 空间并截断到合理区间。"""
    y_safe = np.clip(y.astype(np.float64), -0.999999, 0.999999)
    cp = scale * np.arctanh(y_safe)
    return np.clip(cp, -clip_cp, clip_cp)


def compute_eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cp_true: np.ndarray,
    is_mate: np.ndarray,
    tanh_scale: float = TANH_SCALE,
    cp_clip: float = CP_CLIP_FOR_METRICS,
    sign_threshold_cp: float = SIGN_ACC_THRESHOLD_CP,
) -> dict[str, float]:
    """计算完整的离线回归、排序与优势方向准确率指标。"""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), -1.0, 1.0)
    cp_true = np.asarray(cp_true, dtype=np.float64)
    is_mate = np.asarray(is_mate, dtype=np.bool_)

    # 1. 归一化 tanh 空间全测试集指标
    mae_tanh = float(mean_absolute_error(y_true, y_pred))
    rmse_tanh = float(root_mean_squared_error(y_true, y_pred))
    r2_tanh = float(r2_score(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic)

    # 2. 非必杀局面原始 centipawn 空间指标（截断到 ±1000 cp 以防极值主导）
    non_mate_mask = ~is_mate
    cp_true_nm = np.clip(cp_true[non_mate_mask], -cp_clip, cp_clip)
    cp_pred_nm = tanh_to_cp(y_pred[non_mate_mask], scale=tanh_scale, clip_cp=cp_clip)
    mae_cp = float(mean_absolute_error(cp_true_nm, cp_pred_nm))
    rmse_cp = float(root_mean_squared_error(cp_true_nm, cp_pred_nm))

    # 3. 明显优势局面（|cp| > 100）方向准确率（含全部测试集与仅非必杀子集）
    adv_mask = np.abs(cp_true) > sign_threshold_cp
    sign_acc_all = float(np.mean(np.sign(y_pred[adv_mask]) == np.sign(cp_true[adv_mask])))

    adv_nm_mask = non_mate_mask & adv_mask
    sign_acc_non_mate = float(
        np.mean(np.sign(y_pred[adv_nm_mask]) == np.sign(cp_true[adv_nm_mask]))
    )

    return {
        "mae_tanh": round(mae_tanh, 5),
        "rmse_tanh": round(rmse_tanh, 5),
        "r2_tanh": round(r2_tanh, 5),
        "spearman_rho": round(rho, 5),
        "mae_cp_clipped": round(mae_cp, 2),
        "rmse_cp_clipped": round(rmse_cp, 2),
        "sign_acc_100cp": round(sign_acc_all, 5),
        "sign_acc_100cp_non_mate": round(sign_acc_non_mate, 5),
    }
