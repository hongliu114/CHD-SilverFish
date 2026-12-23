"""Lichess Stockfish 局面评估数据流式拉取、清洗、编码、划分与缓存脚本。

执行方式:
    python -m src.preprocess
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm import tqdm

from src.config import (
    DATASET_CACHE_PATH,
    FIGURES_DIR,
    HF_DATASET_NAME,
    MAX_MATE_RATIO,
    METRICS_DIR,
    MIN_DEPTH,
    NUM_PLANES,
    RAW_SAMPLE_PATH,
    SEED,
    TANH_SCALE,
    TEST_RATIO,
    TOTAL_SAMPLES,
    TRAIN_RATIO,
    VAL_RATIO,
    set_seed,
    setup_matplotlib_chinese,
)
from src.features import batch_fens_to_planes, verify_encoder_consistency


def mate_to_cp(mate_val: float) -> float:
    """将必杀步数 mate 映射为保留正负号与步数顺序的极端 centipawn 值。"""
    sign = 1.0 if mate_val > 0 else -1.0
    steps = min(abs(float(mate_val)), 20.0)
    return sign * (10000.0 - 100.0 * steps)


def stream_and_clean_lichess(
    total_samples: int = TOTAL_SAMPLES,
    min_depth: int = MIN_DEPTH,
    max_mate_ratio: float = MAX_MATE_RATIO,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict]:
    """按 Parquet Row Group 流式拉取 Lichess/chess-position-evaluations 并清洗去重。

    仅读取 ['fen', 'depth', 'cp', 'mate'] 四列（跳过大体积 'line' 列），
    对同 FEN 多 MultiPV 记录取最大搜索深度下对当前行棋方最优的主变评估。
    """
    max_mates = int(total_samples * max_mate_ratio)
    max_non_mates = total_samples - max_mates

    fs = HfFileSystem()
    shard_paths = sorted(fs.glob(f"datasets/{HF_DATASET_NAME}/data/*.parquet"))
    if not shard_paths:
        raise RuntimeError(
            f"未在 HuggingFace 仓库 {HF_DATASET_NAME} 找到 parquet 数据分片，请检查网络连通性。"
        )

    print(f"[数据拉取] 检测到 {len(shard_paths)} 个远端 Parquet 分片，按需流式读取（不下载全量）。")
    print(
        f"[清洗策略] 目标总样本={total_samples:,} (非必杀≥{max_non_mates:,}, 必杀≤{max_mates:,}), "
        f"最小深度 depth>={min_depth}, MultiPV 去重保留最优主变。"
    )

    seen_fens: set[str] = set()
    collected_chunks: list[pd.DataFrame] = []
    n_mates = 0
    n_non_mates = 0
    raw_rows_scanned = 0
    filtered_low_depth = 0
    filtered_invalid_eval = 0
    skipped_excess_mate = 0
    duplicate_fens_dropped = 0
    shards_touched = 0

    pbar = tqdm(total=total_samples, desc="流式采集去重局面", unit="pos")

    for shard_path in shard_paths:
        if n_non_mates + n_mates >= total_samples:
            break
        shards_touched += 1

        pf = None
        for attempt in range(5):
            try:
                f_obj = fs.open(shard_path, "rb")
                pf = pq.ParquetFile(f_obj)
                break
            except Exception as exc:
                wait_s = 2 ** attempt
                print(f"[警告] 打开 {shard_path} 失败 (第{attempt+1}次): {exc}，{wait_s}s 后重试...")
                time.sleep(wait_s)
        if pf is None:
            raise RuntimeError(f"连续 5 次无法打开远端分片: {shard_path}")

        num_rgs = pf.num_row_groups
        for rg_idx in range(num_rgs):
            if n_non_mates + n_mates >= total_samples:
                break

            table = None
            for attempt in range(5):
                try:
                    table = pf.read_row_group(rg_idx, columns=["fen", "depth", "cp", "mate"])
                    break
                except Exception as exc:
                    wait_s = 2 ** attempt
                    print(
                        f"[警告] 读取 {Path(shard_path).name} row_group={rg_idx} 失败 "
                        f"(第{attempt+1}次): {exc}，{wait_s}s 后重试..."
                    )
                    time.sleep(wait_s)
                    # 重新打开句柄
                    f_obj = fs.open(shard_path, "rb")
                    pf = pq.ParquetFile(f_obj)
            if table is None:
                raise RuntimeError(f"无法读取 row_group={rg_idx}")

            df = table.to_pandas()
            raw_rows_scanned += len(df)

            # 1. 深度过滤
            depth_arr = df["depth"].to_numpy(dtype=np.float64, na_value=np.nan)
            valid_depth = np.isfinite(depth_arr) & (depth_arr >= min_depth)
            filtered_low_depth += int((~valid_depth).sum())
            df = df.loc[valid_depth].copy()
            if df.empty:
                continue

            # 2. 解析 cp / mate 并剔除无效值与 mate == 0（已将死终局）
            cp_arr = df["cp"].to_numpy(dtype=np.float64, na_value=np.nan)
            mate_arr = df["mate"].to_numpy(dtype=np.float64, na_value=np.nan)
            has_mate = np.isfinite(mate_arr) & (mate_arr != 0)
            has_cp = (~np.isfinite(mate_arr)) & np.isfinite(cp_arr)
            valid_eval = has_mate | has_cp
            filtered_invalid_eval += int((~valid_eval).sum())

            df = df.loc[valid_eval].copy()
            if df.empty:
                continue
            cp_arr = cp_arr[valid_eval]
            mate_arr = mate_arr[valid_eval]
            has_mate = has_mate[valid_eval]

            eff_cp = np.where(
                has_mate,
                np.sign(mate_arr) * (10000.0 - 100.0 * np.minimum(np.abs(mate_arr), 20.0)),
                cp_arr,
            )
            df["eff_cp"] = eff_cp.astype(np.float32)
            df["is_mate"] = has_mate

            # 3. 规范 4 字段 FEN 并为 MultiPV 去重计算对当前行棋方的优势值
            raw_fens = df["fen"].tolist()
            fens_4 = []
            turns_w = np.empty(len(raw_fens), dtype=np.bool_)
            for idx_f, f_str in enumerate(raw_fens):
                parts = f_str.split()
                fens_4.append(f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}")
                turns_w[idx_f] = parts[1] == "w"
            df["fen"] = fens_4
            df["side_score"] = np.where(turns_w, df["eff_cp"].to_numpy(), -df["eff_cp"].to_numpy())

            before_dedup = len(df)
            df = df.sort_values(
                by=["fen", "depth", "side_score"], ascending=[True, False, False]
            ).drop_duplicates(subset=["fen"], keep="first")
            duplicate_fens_dropped += before_dedup - len(df)

            # 4. 跨 Row Group 去重
            is_new = ~df["fen"].isin(seen_fens)
            duplicate_fens_dropped += int((~is_new).sum())
            df = df.loc[is_new]
            if df.empty:
                continue

            # 5. 按必杀占比上限分别接纳非必杀与必杀样本
            df_non_mate = df.loc[~df["is_mate"]]
            df_mate = df.loc[df["is_mate"]]

            need_non_mate = max(0, max_non_mates - n_non_mates)
            need_mate = max(0, max_mates - n_mates)

            parts_to_add = []
            if need_non_mate > 0 and not df_non_mate.empty:
                take_nm = df_non_mate.iloc[:need_non_mate]
                parts_to_add.append(take_nm)
                n_non_mates += len(take_nm)

            if need_mate > 0 and not df_mate.empty:
                take_m = df_mate.iloc[:need_mate]
                parts_to_add.append(take_m)
                n_mates += len(take_m)
                skipped_excess_mate += len(df_mate) - len(take_m)
            else:
                skipped_excess_mate += len(df_mate)

            if parts_to_add:
                added = pd.concat(parts_to_add, ignore_index=True)
                seen_fens.update(added["fen"].tolist())
                collected_chunks.append(
                    added[["fen", "depth", "cp", "mate", "eff_cp", "is_mate"]]
                )
                pbar.update(len(added))

            # 若非必杀已满但必杀未满，允许继续用非必杀补足总样本量
            if n_non_mates >= max_non_mates and (n_non_mates + n_mates) < total_samples:
                extra_need = total_samples - (n_non_mates + n_mates)
                leftover_nm = df_non_mate.iloc[need_non_mate : need_non_mate + extra_need]
                if not leftover_nm.empty:
                    seen_fens.update(leftover_nm["fen"].tolist())
                    collected_chunks.append(
                        leftover_nm[["fen", "depth", "cp", "mate", "eff_cp", "is_mate"]]
                    )
                    n_non_mates += len(leftover_nm)
                    pbar.update(len(leftover_nm))

    pbar.close()

    full_df = pd.concat(collected_chunks, ignore_index=True)
    # 固定随机种子彻底打乱
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(full_df))
    full_df = full_df.iloc[perm].reset_index(drop=True)

    full_df["target"] = np.tanh(full_df["eff_cp"].to_numpy(dtype=np.float64) / TANH_SCALE).astype(
        np.float32
    )
    full_df["depth"] = full_df["depth"].astype(np.int16)

    # 8:1:1 固定划分
    n = len(full_df)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    splits = np.empty(n, dtype=object)
    splits[:n_train] = "train"
    splits[n_train : n_train + n_val] = "val"
    splits[n_train + n_val :] = "test"
    full_df["split"] = splits

    stats = {
        "source": HF_DATASET_NAME,
        "shards_touched": shards_touched,
        "raw_rows_scanned": raw_rows_scanned,
        "filtered_low_depth": filtered_low_depth,
        "filtered_invalid_eval": filtered_invalid_eval,
        "duplicate_fens_dropped": duplicate_fens_dropped,
        "skipped_excess_mate": skipped_excess_mate,
        "total_samples": n,
        "train_samples": n_train,
        "val_samples": n_val,
        "test_samples": n - n_train - n_val,
        "non_mate_samples": int((~full_df["is_mate"]).sum()),
        "mate_samples": int(full_df["is_mate"].sum()),
        "mate_ratio": round(float(full_df["is_mate"].mean()), 4),
        "min_depth": min_depth,
        "depth_median": float(np.median(full_df["depth"])),
        "depth_mean": round(float(np.mean(full_df["depth"])), 2),
        "tanh_scale": TANH_SCALE,
        "num_planes": NUM_PLANES,
        "seed": seed,
        "non_mate_cp_percentiles": {
            str(q): round(
                float(np.percentile(full_df.loc[~full_df["is_mate"], "eff_cp"], q)), 2
            )
            for q in [1, 5, 25, 50, 75, 95, 99]
        },
        "target_mean": round(float(full_df["target"].mean()), 5),
        "target_std": round(float(full_df["target"].std()), 5),
        "white_to_move_ratio": round(
            float(full_df["fen"].str.split().str[1].eq("w").mean()), 4
        ),
    }
    return full_df, stats


def plot_dataset_distribution(df: pd.DataFrame, stats: dict) -> Path:
    """绘制高清中文 2x2 数据集统计分布图。"""
    setup_matplotlib_chinese()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        f"Lichess Stockfish 局面评估数据集统计分布（总样本量 N = {len(df):,}）",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # (1) 原始 Centipawn 分布（非必杀局面截断到 [-1500, 1500] 展示）
    ax = axes[0, 0]
    non_mate_cp = df.loc[~df["is_mate"], "eff_cp"].to_numpy()
    clipped_cp = np.clip(non_mate_cp, -1500, 1500)
    ax.hist(clipped_cp, bins=75, color="#3b82f6", alpha=0.82, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#ef4444", linestyle="--", linewidth=1.3, label="均势线 (0 cp)")
    ax.set_title("非必杀局面原始 Centipawn 分布（展示截断 ±1500 cp）", fontsize=11.5)
    ax.set_xlabel("Stockfish 评估分值 (centipawn)")
    ax.set_ylabel("局面数量")
    ax.legend(frameon=True)

    # (2) Tanh 归一化目标值分布
    ax = axes[0, 1]
    targets = df["target"].to_numpy()
    ax.hist(targets, bins=60, color="#10b981", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#ef4444", linestyle="--", linewidth=1.3, label="均势 (y = 0)")
    ax.set_title(f"归一化标签 y = tanh(cp / {int(TANH_SCALE)}) 分布", fontsize=11.5)
    ax.set_xlabel("归一化评估值 y ∈ [-1, 1]")
    ax.set_ylabel("局面数量")
    ax.legend(frameon=True)

    # (3) Stockfish 搜索深度分布
    ax = axes[1, 0]
    depths = np.clip(df["depth"].to_numpy(), 0, 80)
    ax.hist(depths, bins=40, color="#8b5cf6", alpha=0.85, edgecolor="white", linewidth=0.3)
    med_d = stats["depth_median"]
    ax.axvline(
        min(med_d, 80),
        color="#f59e0b",
        linestyle="--",
        linewidth=1.5,
        label=f"中位深度 = {med_d:.0f} ply",
    )
    ax.set_title("Stockfish 教师评估搜索深度分布（≥80 ply 合并展示）", fontsize=11.5)
    ax.set_xlabel("搜索深度 (ply)")
    ax.set_ylabel("局面数量")
    ax.legend(frameon=True)

    # (4) 棋盘剩余棋子总数分布（开局/中局/残局覆盖度）
    ax = axes[1, 1]
    piece_counts = df["fen"].str.split().str[0].apply(lambda s: sum(c.isalpha() for c in s))
    ax.hist(
        piece_counts,
        bins=np.arange(2, 34) - 0.5,
        color="#f97316",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_title("棋盘剩余棋子总数分布（残局 → 中局 → 开局全覆盖）", fontsize=11.5)
    ax.set_xlabel("场上棋子总数（含双王）")
    ax.set_ylabel("局面数量")
    info_text = (
        f"非必杀样本: {stats['non_mate_samples']:,} ({100*(1-stats['mate_ratio']):.1f}%)\n"
        f"必杀样本: {stats['mate_samples']:,} ({100*stats['mate_ratio']:.1f}%)\n"
        f"白方行棋占比: {100*stats['white_to_move_ratio']:.1f}%\n"
        f"划分: 240k / 30k / 30k (8:1:1)"
    )
    ax.text(
        0.04,
        0.95,
        info_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.92),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = FIGURES_DIR / "fig01_dataset_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_preprocess(force_redownload: bool = False) -> None:
    set_seed(SEED)
    t0 = time.perf_counter()

    if RAW_SAMPLE_PATH.exists() and not force_redownload:
        print(f"[数据准备] 发现本地原始采样缓存 {RAW_SAMPLE_PATH}，直接加载...")
        df = pd.read_parquet(RAW_SAMPLE_PATH)
        stats_path = METRICS_DIR / "dataset_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    else:
        df, stats = stream_and_clean_lichess()
        df.to_parquet(RAW_SAMPLE_PATH, index=False)
        (METRICS_DIR / "dataset_stats.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[数据准备] 清洗后原始数据已保存至 {RAW_SAMPLE_PATH}")

    # 若仅加载了本地缓存而缺少完整 stats，则自动补全基础统计
    if not stats or "depth_median" not in stats:
        stats = {
            "source": HF_DATASET_NAME,
            "total_samples": len(df),
            "train_samples": int(len(df) * TRAIN_RATIO),
            "val_samples": int(len(df) * VAL_RATIO),
            "test_samples": len(df) - int(len(df) * TRAIN_RATIO) - int(len(df) * VAL_RATIO),
            "non_mate_samples": int((~df["is_mate"]).sum()),
            "mate_samples": int(df["is_mate"].sum()),
            "mate_ratio": round(float(df["is_mate"].mean()), 4),
            "min_depth": MIN_DEPTH,
            "depth_median": float(np.median(df["depth"])),
            "depth_mean": round(float(np.mean(df["depth"])), 2),
            "tanh_scale": TANH_SCALE,
            "num_planes": NUM_PLANES,
            "seed": SEED,
            "non_mate_cp_percentiles": {
                str(q): round(
                    float(np.percentile(df.loc[~df["is_mate"], "eff_cp"], q)), 2
                )
                for q in [1, 5, 25, 50, 75, 95, 99]
            },
            "target_mean": round(float(df["target"].mean()), 5),
            "target_std": round(float(df["target"].std()), 5),
            "white_to_move_ratio": round(
                float(df["fen"].str.split().str[1].eq("w").mean()), 4
            ),
        }

    # 校验编码器一致性
    print("[特征编码] 校验 fen_to_planes 与 python-chess board_to_planes 逐比特一致性...")
    verify_encoder_consistency(df["fen"].iloc[:1000].tolist(), n_check=1000)
    print("[特征编码] 1,000 个真实局面一致性校验全部通过！")

    print(f"[特征编码] 开始编码 {len(df):,} 个局面为 ({NUM_PLANES}, 8, 8) uint8 张量...")
    t_enc = time.perf_counter()
    X_all = batch_fens_to_planes(df["fen"].tolist())
    y_all = df["target"].to_numpy(dtype=np.float32)
    cp_all = df["eff_cp"].to_numpy(dtype=np.float32)
    is_mate_all = df["is_mate"].to_numpy(dtype=np.bool_)
    depth_all = df["depth"].to_numpy(dtype=np.int16)
    fens_all = np.asarray(df["fen"].tolist(), dtype="<U96")
    print(f"[特征编码] 完成！耗时 {time.perf_counter() - t_enc:.2f}s，张量形状 {X_all.shape} ({X_all.nbytes / 1024**2:.1f} MB)")

    n = len(df)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    sl_tr = slice(0, n_train)
    sl_va = slice(n_train, n_train + n_val)
    sl_te = slice(n_train + n_val, n)

    print(f"[写入缓存] 保存统一数据集缓存至 {DATASET_CACHE_PATH}...")
    np.savez(
        DATASET_CACHE_PATH,
        X_train=X_all[sl_tr],
        y_train=y_all[sl_tr],
        cp_train=cp_all[sl_tr],
        is_mate_train=is_mate_all[sl_tr],
        depth_train=depth_all[sl_tr],
        X_val=X_all[sl_va],
        y_val=y_all[sl_va],
        cp_val=cp_all[sl_va],
        is_mate_val=is_mate_all[sl_va],
        depth_val=depth_all[sl_va],
        X_test=X_all[sl_te],
        y_test=y_all[sl_te],
        cp_test=cp_all[sl_te],
        is_mate_test=is_mate_all[sl_te],
        depth_test=depth_all[sl_te],
        fen_test=fens_all[sl_te],
        tanh_scale=np.array([TANH_SCALE], dtype=np.float32),
        seed=np.array([SEED], dtype=np.int32),
    )

    stats["cache_file_mb"] = round(DATASET_CACHE_PATH.stat().st_size / (1024**2), 2)
    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    stats_path = METRICS_DIR / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_path = plot_dataset_distribution(df, stats)
    print(f"[可视化] 数据集分布统计图已保存至 {fig_path}")
    print(f"[完成] 预处理全部结束，总耗时 {stats['elapsed_seconds']:.2f}s")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_preprocess()
