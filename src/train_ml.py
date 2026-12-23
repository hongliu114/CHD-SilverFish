"""非深度学习基线模型训练与评测脚本：
  1. 传统棋类启发式基线：PeSTO 子力 + 中残局插值 PST
  2. 线性模型基线：Ridge 回归（严格同 1152 维棋盘编码）
  3. 梯度提升树公平对比组：LightGBM（严格同 1152 维棋盘编码）
  4. 梯度提升树领域增强组：LightGBM（1152 维 + 43 维手工棋类特征）

执行方式:
    python -m src.train_ml
"""

from __future__ import annotations

import json
import time

import chess
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import CHECKPOINTS_DIR, METRICS_DIR, SEED, TANH_SCALE, set_seed
from src.dataset import load_cached_splits
from src.metrics import compute_eval_metrics
from src.models.pst_eval import (
    evaluate_board_pst_cp,
    evaluate_planes_pst_cp,
    extract_handcrafted_features,
)


def benchmark_single_pos_cpu(fn, sample_items: list, n_runs: int = 500) -> float:
    """测量单局面 CPU 推理平均耗时（毫秒/局面）。"""
    items = sample_items[:n_runs]
    # 预热
    for item in items[:20]:
        fn(item)
    t0 = time.perf_counter()
    for item in items:
        fn(item)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / len(items), 4)


def run_baselines() -> None:
    set_seed(SEED)
    print("[基线评测] 加载统一数据集缓存...")
    splits = load_cached_splits()

    X_train_3d, y_train = splits["X_train"], splits["y_train"]
    X_val_3d, y_val = splits["X_val"], splits["y_val"]
    X_test_3d, y_test = splits["X_test"], splits["y_test"]
    cp_test = splits["cp_test"]
    is_mate_test = splits["is_mate_test"]
    fen_test = splits["fen_test"]

    # 校验向量化 PST 与单局面 chess.Board PST 一致性
    print("[基线评测] 校验 PeSTO 向量化实现与单局面 Board 实现一致性...")
    sample_boards = [chess.Board(str(f)) for f in fen_test[:500]]
    pst_vec = evaluate_planes_pst_cp(X_test_3d[:500])
    pst_brd = np.array([evaluate_board_pst_cp(b) for b in sample_boards], dtype=np.float32)
    max_diff = float(np.max(np.abs(pst_vec - pst_brd)))
    assert max_diff < 1e-4, f"PeSTO 向量化与 Board 实现偏差过大: {max_diff}"
    print(f"[基线评测] PeSTO 一致性校验通过（最大浮点误差 {max_diff:.2e} cp）。")

    results: list[dict] = []

    # ==================== 1. 传统棋类启发式：PeSTO PST ====================
    print("\n--- [1/4] 评测传统启发式基线：PeSTO 子力 + PST ---")
    t0 = time.perf_counter()
    pst_cp_test = evaluate_planes_pst_cp(X_test_3d)
    pst_y_pred = np.tanh(pst_cp_test / TANH_SCALE)
    pst_metrics = compute_eval_metrics(y_test, pst_y_pred, cp_test, is_mate_test)
    pst_latency_ms = benchmark_single_pos_cpu(evaluate_board_pst_cp, sample_boards, n_runs=500)
    pst_row = {
        "model": "PST_PeSTO",
        "display_name": "传统启发式 (PeSTO PST)",
        "category": "传统启发式",
        "feature_desc": "子力+中残局PST查表",
        "train_time_s": 0.0,
        "cpu_ms_per_pos": pst_latency_ms,
        **pst_metrics,
    }
    results.append(pst_row)
    print(json.dumps(pst_row, indent=2, ensure_ascii=False))

    # 展平为 float32 供 Ridge 与 LightGBM 使用
    print("\n[基线评测] 准备展平 1152 维特征矩阵...")
    X_train_flat = X_train_3d.reshape(len(X_train_3d), -1).astype(np.float32)
    X_val_flat = X_val_3d.reshape(len(X_val_3d), -1).astype(np.float32)
    X_test_flat = X_test_3d.reshape(len(X_test_3d), -1).astype(np.float32)
    sample_flat_list = [X_test_flat[i : i + 1] for i in range(500)]

    # ==================== 2. 线性模型：Ridge 回归 (1152维) ====================
    print("\n--- [2/4] 训练与评测线性基线：Ridge 回归 (1152维) ---")
    t0 = time.perf_counter()
    best_alpha = None
    best_val_rmse = float("inf")
    best_ridge = None
    for alpha in [1.0, 10.0, 100.0, 500.0]:
        model = Ridge(alpha=alpha, random_state=SEED)
        model.fit(X_train_flat, y_train)
        val_pred = np.clip(model.predict(X_val_flat), -1.0, 1.0)
        val_rmse = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))
        print(f"  Ridge alpha={alpha:<6} -> Val RMSE={val_rmse:.5f}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_alpha = alpha
            best_ridge = model
    ridge_train_s = round(time.perf_counter() - t0, 2)
    joblib.dump(best_ridge, CHECKPOINTS_DIR / "ridge_1152.joblib")

    ridge_test_pred = np.clip(best_ridge.predict(X_test_flat), -1.0, 1.0)
    ridge_metrics = compute_eval_metrics(y_test, ridge_test_pred, cp_test, is_mate_test)
    # 线性点积测速（单局面真实推理）
    w_r = best_ridge.coef_.astype(np.float32)
    b_r = float(best_ridge.intercept_)
    ridge_latency_ms = benchmark_single_pos_cpu(
        lambda x: float(x[0] @ w_r + b_r), sample_flat_list, n_runs=500
    )
    ridge_row = {
        "model": "Ridge_1152",
        "display_name": f"Ridge 回归 (1152维, α={best_alpha})",
        "category": "线性模型",
        "feature_desc": "1152维棋盘编码（同DL）",
        "best_alpha": best_alpha,
        "train_time_s": ridge_train_s,
        "cpu_ms_per_pos": ridge_latency_ms,
        **ridge_metrics,
    }
    results.append(ridge_row)
    print(json.dumps(ridge_row, indent=2, ensure_ascii=False))

    # ==================== 3. 树模型公平对比组：LightGBM (1152维) ====================
    print("\n--- [3/4] 训练与评测树模型公平组：LightGBM (1152维) ---")
    t0 = time.perf_counter()
    lgbm_fair = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.06,
        num_leaves=63,
        subsample_for_bin=100000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_fair.fit(
        X_train_flat,
        y_train,
        eval_set=[(X_val_flat, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(300)],
    )
    lgbm_fair_train_s = round(time.perf_counter() - t0, 2)
    lgbm_fair.booster_.save_model(str(CHECKPOINTS_DIR / "lgbm_1152.txt"))

    lgbm_fair_pred = np.clip(lgbm_fair.predict(X_test_flat), -1.0, 1.0)
    lgbm_fair_metrics = compute_eval_metrics(y_test, lgbm_fair_pred, cp_test, is_mate_test)
    booster_fair = lgbm_fair.booster_
    lgbm_fair_latency_ms = benchmark_single_pos_cpu(
        lambda x: float(booster_fair.predict(x, num_threads=1)[0]),
        sample_flat_list,
        n_runs=200,
    )
    lgbm_fair_row = {
        "model": "LightGBM_1152",
        "display_name": "LightGBM 公平组 (1152维)",
        "category": "树模型",
        "feature_desc": "1152维棋盘编码（同DL）",
        "best_iteration": int(lgbm_fair.best_iteration_),
        "train_time_s": lgbm_fair_train_s,
        "cpu_ms_per_pos": lgbm_fair_latency_ms,
        **lgbm_fair_metrics,
    }
    results.append(lgbm_fair_row)
    print(json.dumps(lgbm_fair_row, indent=2, ensure_ascii=False))

    # ==================== 4. 树模型领域增强组：LightGBM (1152维 + 手工特征) ====================
    print("\n--- [4/4] 训练与评测树模型增强组：LightGBM (1152维 + 43维手工棋类特征) ---")
    t_fe = time.perf_counter()
    hc_train, hc_names = extract_handcrafted_features(X_train_3d)
    hc_val, _ = extract_handcrafted_features(X_val_3d)
    hc_test, _ = extract_handcrafted_features(X_test_3d)
    print(f"  提取 {len(hc_names)} 维手工棋类特征耗时 {time.perf_counter() - t_fe:.2f}s")

    X_train_enh = np.hstack([X_train_flat, hc_train])
    X_val_enh = np.hstack([X_val_flat, hc_val])
    X_test_enh = np.hstack([X_test_flat, hc_test])

    t0 = time.perf_counter()
    lgbm_enh = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.06,
        num_leaves=63,
        subsample_for_bin=100000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_enh.fit(
        X_train_enh,
        y_train,
        eval_set=[(X_val_enh, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(300)],
    )
    lgbm_enh_train_s = round(time.perf_counter() - t0, 2)
    lgbm_enh.booster_.save_model(str(CHECKPOINTS_DIR / "lgbm_craft.txt"))

    lgbm_enh_pred = np.clip(lgbm_enh.predict(X_test_enh), -1.0, 1.0)
    lgbm_enh_metrics = compute_eval_metrics(y_test, lgbm_enh_pred, cp_test, is_mate_test)
    booster_enh = lgbm_enh.booster_
    sample_enh_list = [X_test_enh[i : i + 1] for i in range(200)]
    lgbm_enh_latency_ms = benchmark_single_pos_cpu(
        lambda x: float(booster_enh.predict(x, num_threads=1)[0]),
        sample_enh_list,
        n_runs=200,
    )
    lgbm_enh_row = {
        "model": "LightGBM_Craft",
        "display_name": f"LightGBM 增强组 (1152+{len(hc_names)}维)",
        "category": "树模型+特征工程",
        "feature_desc": f"1152维编码+{len(hc_names)}维手工棋类特征",
        "best_iteration": int(lgbm_enh.best_iteration_),
        "train_time_s": lgbm_enh_train_s,
        "cpu_ms_per_pos": lgbm_enh_latency_ms,
        **lgbm_enh_metrics,
    }
    results.append(lgbm_enh_row)
    print(json.dumps(lgbm_enh_row, indent=2, ensure_ascii=False))

    # 保存汇总结果
    json_path = METRICS_DIR / "baselines_metrics.json"
    csv_path = METRICS_DIR / "baselines_metrics.csv"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(results).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 全部 4 组非深度学习基线指标已保存至:\n  - {json_path}\n  - {csv_path}")


if __name__ == "__main__":
    run_baselines()
