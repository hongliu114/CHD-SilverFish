"""方案 A（神经-符号残差蒸馏）实战对弈评测脚本：
让两个残差升级模型分别与全部三个传统基线（PeSTO PST、Ridge 回归、LightGBM 增强组）
以及彼此之间开展统一 depth=2 Alpha-Beta 对弈（15 经典开局 × 黑白互换 = 30 盘/组，共 7 组 210 盘）。

对阵矩阵（7 组 × 30 盘 = 210 盘）：
  1. ResNet-CNN 残差版 vs PST_PeSTO (传统启发式)
  2. ResNet-CNN 残差版 vs Ridge_1152 (线性模型)
  3. ResNet-CNN 残差版 vs LightGBM_Craft (树模型增强组)
  4. NNUE-MLP 残差版   vs PST_PeSTO (传统启发式)
  5. NNUE-MLP 残差版   vs Ridge_1152 (线性模型)
  6. NNUE-MLP 残差版   vs LightGBM_Craft (树模型增强组)
  7. ResNet-CNN 残差版 vs NNUE-MLP 残差版 (双残差主线巅峰对决)

执行方式:
    python -u -m src.match_eval_residual
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch

from src.config import CHECKPOINTS_DIR, METRICS_DIR, SEED, get_device, set_seed
from src.match_eval import CLASSIC_OPENINGS, run_match_series
from src.models.residual_eval import ResidualChessEval
from src.search_engine import (
    LightGBMEvaluator,
    PSTEvaluator,
    ResidualTorchEvaluator,
    RidgeEvaluator,
)


def load_residual_evaluator(
    ckpt_path: Path, display_name: str, device: torch.device
) -> ResidualTorchEvaluator:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ResidualChessEval(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return ResidualTorchEvaluator(model=model, name=display_name, device=device)


def run_residual_matches() -> None:
    set_seed(SEED)
    t_all = time.perf_counter()
    device = get_device()
    print(f"[方案 A 残差对弈评测] 推理设备={device}，批量叶节点加速 Alpha-Beta depth=2", flush=True)

    # 1. 加载三个传统基线评估器
    pst_eval = PSTEvaluator(name="PST_PeSTO", use_tanh=False)
    ridge_eval = RidgeEvaluator(CHECKPOINTS_DIR / "ridge_1152.joblib", name="Ridge_1152")
    lgbm_eval = LightGBMEvaluator(
        CHECKPOINTS_DIR / "lgbm_craft.txt",
        name="LightGBM_Craft",
        use_handcrafted=True,
        num_threads=4,
    )

    # 2. 加载两个方案 A 残差蒸馏升级模型
    resnet_res_eval = load_residual_evaluator(
        CHECKPOINTS_DIR / "resnet_cnn_residual_best.pt",
        "ResNet-CNN 残差版",
        device=device,
    )
    nnue_res_eval = load_residual_evaluator(
        CHECKPOINTS_DIR / "nnue_mlp_residual_best.pt",
        "NNUE-MLP 残差版",
        device=device,
    )

    pairings = [
        (resnet_res_eval, pst_eval, "res_resnet_vs_pst"),
        (resnet_res_eval, ridge_eval, "res_resnet_vs_ridge"),
        (resnet_res_eval, lgbm_eval, "res_resnet_vs_lgbm"),
        (nnue_res_eval, pst_eval, "res_nnue_vs_pst"),
        (nnue_res_eval, ridge_eval, "res_nnue_vs_ridge"),
        (nnue_res_eval, lgbm_eval, "res_nnue_vs_lgbm"),
        (resnet_res_eval, nnue_res_eval, "res_resnet_vs_nnue"),
    ]

    all_matches = []
    out_json = METRICS_DIR / "match_results_residual.json"
    out_csv = METRICS_DIR / "match_results_residual.csv"

    for eval_a, eval_b, match_id in pairings:
        res = run_match_series(eval_a, eval_b, match_id, depth=2, openings=CLASSIC_OPENINGS)
        all_matches.append(res)
        # 增量落盘
        out_json.write_text(json.dumps(all_matches, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(
            [{k: v for k, v in m.items() if k != "game_logs"} for m in all_matches]
        ).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(
        f"\n[完成] 方案 A 全部 7 组共 210 盘实战对弈已完成（总耗时 {time.perf_counter() - t_all:.1f}s）！\n"
        f"  - {out_json}\n  - {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    run_residual_matches()
