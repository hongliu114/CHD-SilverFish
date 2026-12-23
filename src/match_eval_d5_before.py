"""补跑“优化前（未残差优化 ResNet-CNN 调优版）”在统一 depth=5 下对抗全部三个传统基线的实战评测，
使 5.4 节“优化前 vs 优化后”对抗三大基线实现 100% 同深度（depth=5）、同开局（30 盘/组）的严格左右对称对比。

对阵矩阵（3 组 × 30 盘 = 90 盘）：
  1. ResNet-CNN 未残差优化版 vs PST_PeSTO
  2. ResNet-CNN 未残差优化版 vs Ridge_1152
  3. ResNet-CNN 未残差优化版 vs LightGBM_Craft

执行方式:
    python -u -m src.match_eval_d5_before
"""

from __future__ import annotations

import json
import time

import pandas as pd

from src.config import METRICS_DIR, SEED, set_seed
from src.match_eval_d5 import DEPTH, MAX_WORKERS, run_parallel_match


def run_d5_before_matches() -> None:
    set_seed(SEED)
    t_all = time.perf_counter()

    pairings = [
        ("ResNet_CNN_Tuned", "ResNet-CNN 未残差优化版", "PST_PeSTO", "PST_PeSTO", "d5_raw_vs_pst"),
        ("ResNet_CNN_Tuned", "ResNet-CNN 未残差优化版", "Ridge_1152", "Ridge_1152", "d5_raw_vs_ridge"),
        ("ResNet_CNN_Tuned", "ResNet-CNN 未残差优化版", "LightGBM_Craft", "LightGBM_Craft", "d5_raw_vs_lgbm"),
    ]

    all_matches = []
    out_json = METRICS_DIR / "match_results_d5_before.json"
    out_csv = METRICS_DIR / "match_results_d5_before.csv"

    for sa, na, sb, nb, mid in pairings:
        res = run_parallel_match(sa, na, sb, nb, mid, depth=DEPTH, n_workers=MAX_WORKERS)
        all_matches.append(res)
        out_json.write_text(json.dumps(all_matches, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(
            [{k: v for k, v in m.items() if k != "game_logs"} for m in all_matches]
        ).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(
        f"\n[完成] 优化前 ResNet 全部 3 组共 90 盘 depth={DEPTH} 实战对弈已完成（总耗时 {time.perf_counter()-t_all:.1f}s）！\n"
        f"  - {out_json}\n  - {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    run_d5_before_matches()
