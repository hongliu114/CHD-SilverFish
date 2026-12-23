"""depth=5 多进程并行实战对弈评测脚本（纯 ResNet-CNN 主线，4 组 × 30 盘 = 120 盘）。

对阵矩阵（统一 depth=5 全套加速引擎，15 个经典开局 × 黑白互换 = 30 盘/组）：
  1. ResNet-CNN 残差最终版 vs PST_PeSTO         (传统启发式基线)
  2. ResNet-CNN 残差最终版 vs Ridge_1152        (线性模型基线)
  3. ResNet-CNN 残差最终版 vs LightGBM_Craft    (树模型增强基线)
  4. ResNet-CNN 残差最终版 vs ResNet-CNN 未残差优化版 (残差升级前后直接对比)

充分利用本机 16 线程 CPU + RTX 4060 (8GB VRAM, CUDA Graph FP16)：
默认启动 4 个并行工作进程同时对弈不同开局，单进程显存仅 ~350MB。

执行方式:
    python -u -m src.match_eval_d5
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time

import chess
import chess.pgn
import pandas as pd
import torch

from src.config import MATCHES_DIR, METRICS_DIR, SEED, set_seed
from src.match_eval import CLASSIC_OPENINGS, estimate_elo_diff
from src.search_engine_d5 import AcceleratedAlphaBetaEngine, load_evaluator_by_spec

MAX_WORKERS = 6
DEPTH = 5
MAX_PLIES = 160


def _worker_play_chunk(
    spec_a: str,
    spec_b: str,
    tasks: list[tuple[int, str, list[str], bool]],
    depth: int = DEPTH,
) -> list[tuple[str, dict]]:
    """子进程入口：加载各自 FP16 CUDA Graph 评估器并顺序完成分配到的若干盘对局。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_a = load_evaluator_by_spec(spec_a, device=device, lgbm_threads=2)
    eval_b = load_evaluator_by_spec(spec_b, device=device, lgbm_threads=2)
    eng_a = AcceleratedAlphaBetaEngine(eval_a, depth=depth)
    eng_b = AcceleratedAlphaBetaEngine(eval_b, depth=depth)

    outputs: list[tuple[str, dict]] = []
    for round_idx, op_name, op_ucis, a_is_white in tasks:
        eng_a.reset_for_new_game()
        eng_b.reset_for_new_game()
        w_eng, b_eng = (eng_a, eng_b) if a_is_white else (eng_b, eng_a)

        board = chess.Board()
        game = chess.pgn.Game()
        game.headers["Event"] = f"SilverFish Accelerated Alpha-Beta (depth={depth})"
        game.headers["Round"] = str(round_idx)
        game.headers["Opening"] = op_name
        game.headers["White"] = w_eng.evaluator.name
        game.headers["Black"] = b_eng.evaluator.name

        node = game
        for uci in op_ucis:
            mv = chess.Move.from_uci(uci)
            board.push(mv)
            node = node.add_variation(mv)

        w_nodes = b_nodes = w_moves = b_moves = 0
        w_time = b_time = 0.0
        reason = "max_plies_draw"

        while len(board.move_stack) < MAX_PLIES:
            if board.is_game_over(claim_draw=True):
                break
            if board.can_claim_threefold_repetition() or board.halfmove_clock >= 100:
                break

            is_w = board.turn == chess.WHITE
            eng = w_eng if is_w else b_eng
            t0 = time.perf_counter()
            mv, _, nodes = eng.select_move(board)
            dt = time.perf_counter() - t0

            board.push(mv)
            node = node.add_variation(mv)
            if is_w:
                w_nodes += nodes
                w_moves += 1
                w_time += dt
            else:
                b_nodes += nodes
                b_moves += 1
                b_time += dt

        if board.is_checkmate():
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            reason = "checkmate"
        elif board.is_stalemate():
            result = "1/2-1/2"
            reason = "stalemate"
        elif board.is_insufficient_material():
            result = "1/2-1/2"
            reason = "insufficient_material"
        elif board.can_claim_threefold_repetition() or board.is_repetition(3):
            result = "1/2-1/2"
            reason = "threefold_repetition"
        elif board.halfmove_clock >= 100:
            result = "1/2-1/2"
            reason = "fifty_moves"
        else:
            result = "1/2-1/2"
            reason = "max_plies_draw"

        game.headers["Result"] = result
        game.headers["Termination"] = reason
        info = {
            "round": round_idx,
            "opening": op_name,
            "white": w_eng.evaluator.name,
            "black": b_eng.evaluator.name,
            "a_is_white": a_is_white,
            "result": result,
            "reason": reason,
            "plies": len(board.move_stack),
            "white_avg_ms": round(w_time * 1000.0 / max(w_moves, 1), 1),
            "black_avg_ms": round(b_time * 1000.0 / max(b_moves, 1), 1),
            "white_avg_nodes": round(w_nodes / max(w_moves, 1), 1),
            "black_avg_nodes": round(b_nodes / max(b_moves, 1), 1),
        }
        outputs.append((str(game), info))

    return outputs


def run_parallel_match(
    spec_a: str,
    name_a: str,
    spec_b: str,
    name_b: str,
    match_id: str,
    depth: int = DEPTH,
    n_workers: int = MAX_WORKERS,
) -> dict:
    """使用多进程并行完成 15 开局 × 黑白互换 = 30 盘 depth=5 对弈。"""
    all_tasks: list[tuple[int, str, list[str], bool]] = []
    r_idx = 0
    for op_name, op_ucis in CLASSIC_OPENINGS:
        r_idx += 1
        all_tasks.append((r_idx, op_name, op_ucis, True))
        r_idx += 1
        all_tasks.append((r_idx, op_name, op_ucis, False))

    # 轮询切分给各个并行进程，保证负载高度均衡
    chunks: list[list[tuple[int, str, list[str], bool]]] = [[] for _ in range(n_workers)]
    for i, t in enumerate(all_tasks):
        chunks[i % n_workers].append(t)

    print(
        f"\n=== [depth={depth} 并行对抗] {name_a} vs {name_b} "
        f"(30 盘黑白互换 | {n_workers} 进程并发 + CUDA Graph FP16) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    results_collected: list[tuple[str, dict]] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_worker_play_chunk, spec_a, spec_b, ch, depth) for ch in chunks if ch]
        done_chunks = 0
        for fut in as_completed(futs):
            part = fut.result()
            results_collected.extend(part)
            done_chunks += 1
            print(
                f"  已完成工作块 {done_chunks}/{len(futs)} ({len(results_collected)}/30 盘) "
                f"| 已耗时 {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # 按原始轮次排序，保证 PGN 顺序严格可复现
    results_collected.sort(key=lambda x: x[1]["round"])
    pgn_texts = [x[0] for x in results_collected]
    game_logs = [x[1] for x in results_collected]

    wins_a = draws = losses_a = 0
    for g in game_logs:
        res = g["result"]
        if res == "1/2-1/2":
            draws += 1
        elif (res == "1-0" and g["a_is_white"]) or (res == "0-1" and not g["a_is_white"]):
            wins_a += 1
        else:
            losses_a += 1

    n_games = len(game_logs)
    score_a = (wins_a + 0.5 * draws) / max(n_games, 1)
    elo_diff = estimate_elo_diff(score_a)
    elapsed_s = round(time.perf_counter() - t0, 1)

    pgn_path = MATCHES_DIR / f"{match_id}.pgn"
    pgn_path.write_text("\n\n".join(pgn_texts) + "\n", encoding="utf-8")

    avg_plies = round(sum(x["plies"] for x in game_logs) / max(n_games, 1), 1)
    avg_a_ms = round(
        sum(x["white_avg_ms"] if x["a_is_white"] else x["black_avg_ms"] for x in game_logs) / max(n_games, 1),
        1,
    )
    avg_b_ms = round(
        sum(x["black_avg_ms"] if x["a_is_white"] else x["white_avg_ms"] for x in game_logs) / max(n_games, 1),
        1,
    )
    avg_a_nodes = round(
        sum(x["white_avg_nodes"] if x["a_is_white"] else x["black_avg_nodes"] for x in game_logs) / max(n_games, 1),
        1,
    )

    summary = {
        "match_id": match_id,
        "player_a": name_a,
        "player_b": name_b,
        "depth": depth,
        "games": n_games,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "win_rate_a": round(wins_a / n_games, 4),
        "draw_rate": round(draws / n_games, 4),
        "loss_rate_a": round(losses_a / n_games, 4),
        "score_rate_a": round(score_a, 4),
        "est_elo_diff_a_minus_b": elo_diff,
        "avg_plies": avg_plies,
        "avg_a_ms_per_move": avg_a_ms,
        "avg_b_ms_per_move": avg_b_ms,
        "avg_a_nodes_per_move": avg_a_nodes,
        "elapsed_s": elapsed_s,
        "pgn_path": str(pgn_path),
        "game_logs": game_logs,
    }
    print(
        f"  [depth={depth} 赛果] {name_a} vs {name_b}: "
        f"{wins_a}胜 {draws}平 {losses_a}负 | 得分率={100*score_a:.1f}% | "
        f"估算ΔElo={elo_diff:+.1f} | 均步时(A/B)={avg_a_ms:.0f}/{avg_b_ms:.0f}ms | 总耗时={elapsed_s}s",
        flush=True,
    )
    return summary


def run_all_d5_matches() -> None:
    set_seed(SEED)
    t_all = time.perf_counter()

    pairings = [
        ("ResNet_CNN_Residual", "ResNet-CNN 残差最终版", "PST_PeSTO", "PST_PeSTO", "d5_resnet_vs_pst"),
        ("ResNet_CNN_Residual", "ResNet-CNN 残差最终版", "Ridge_1152", "Ridge_1152", "d5_resnet_vs_ridge"),
        ("ResNet_CNN_Residual", "ResNet-CNN 残差最终版", "LightGBM_Craft", "LightGBM_Craft", "d5_resnet_vs_lgbm"),
        ("ResNet_CNN_Residual", "ResNet-CNN 残差最终版", "ResNet_CNN_Tuned", "ResNet-CNN 未残差优化版", "d5_resnet_vs_raw_resnet"),
    ]

    all_matches = []
    out_json = METRICS_DIR / "match_results_d5.json"
    out_csv = METRICS_DIR / "match_results_d5.csv"

    for sa, na, sb, nb, mid in pairings:
        res = run_parallel_match(sa, na, sb, nb, mid, depth=DEPTH, n_workers=MAX_WORKERS)
        all_matches.append(res)
        out_json.write_text(json.dumps(all_matches, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(
            [{k: v for k, v in m.items() if k != "game_logs"} for m in all_matches]
        ).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(
        f"\n[完成] 全部 4 组共 120 盘 depth={DEPTH} 实战对弈已完成（总耗时 {time.perf_counter()-t_all:.1f}s）！\n"
        f"  - {out_json}\n  - {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    run_all_d5_matches()
