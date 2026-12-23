"""统一浅层 Alpha-Beta 实战对弈评测脚本（15 个经典开局 × 黑白互换 = 每组 30 盘）。

对阵组合（统一 depth=2 + MVV-LVA 吃子排序）：
  1. ResNet-CNN 调优版 vs PeSTO 传统启发式（30 盘）
  2. NNUE-MLP 调优版   vs PeSTO 传统启发式（30 盘）
  3. ResNet-CNN 调优版 vs NNUE-MLP 调优版  （30 盘）

执行方式:
    python -u -m src.match_eval
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import chess
import chess.pgn
import pandas as pd
import torch

from src.config import CHECKPOINTS_DIR, MATCHES_DIR, METRICS_DIR, SEED, get_device, set_seed
from src.models.mlp_nnue import NNUEMLP
from src.models.resnet_cnn import ResNetChessEval
from src.search_engine import AlphaBetaEngine, BaseEvaluator, PSTEvaluator, TorchEvaluator

# 15 个真实经典国际象棋开局（4~6 半回合），保证均衡多样性，每组黑白互换共 30 盘
CLASSIC_OPENINGS: list[tuple[str, list[str]]] = [
    ("意大利开局 (Italian)", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("西班牙开局 (Ruy Lopez)", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    ("西西里防御 (Sicilian)", ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"]),
    ("法兰西防御 (French)", ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"]),
    ("卡罗-康防御 (Caro-Kann)", ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"]),
    ("后翼弃兵拒受 (QGD)", ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("斯拉夫防御 (Slav)", ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"]),
    ("古印度防御 (King's Indian)", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"]),
    ("尼姆佐-印度防御 (Nimzo)", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("英国式开局 (English)", ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"]),
    ("苏格兰开局 (Scotch)", ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"]),
    ("斯堪的纳维亚防御 (Scand)", ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"]),
    ("皮尔茨防御 (Pirc)", ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"]),
    ("维也纳开局 (Vienna)", ["e2e4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"]),
    ("伦敦体系 (London)", ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5"]),
]


def load_torch_evaluator(ckpt_path: Path, display_name: str, device: torch.device) -> TorchEvaluator:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mtype = ckpt["model_type"]
    cfg = ckpt["model_config"]
    if mtype == "nnue_mlp":
        model = NNUEMLP(**cfg)
        flatten = True
    elif mtype == "resnet_cnn":
        model = ResNetChessEval(**cfg)
        flatten = False
    else:
        raise ValueError(f"未知模型类型: {mtype}")
    model.load_state_dict(ckpt["state_dict"])
    return TorchEvaluator(model=model, name=display_name, flatten=flatten, device=device)


def play_single_game(
    white_engine: AlphaBetaEngine,
    black_engine: AlphaBetaEngine,
    opening_name: str,
    opening_ucis: list[str],
    round_idx: int,
    max_plies: int = 160,
) -> tuple[str, str, chess.pgn.Game, dict]:
    """进行一盘对局，返回 (结果字符串, 结束原因, PGN对象, 统计信息)。"""
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = f"SilverFish Alpha-Beta (depth={white_engine.depth})"
    game.headers["Round"] = str(round_idx)
    game.headers["Opening"] = opening_name
    game.headers["White"] = white_engine.evaluator.name
    game.headers["Black"] = black_engine.evaluator.name

    node = game
    for uci in opening_ucis:
        mv = chess.Move.from_uci(uci)
        board.push(mv)
        node = node.add_variation(mv)

    w_nodes = 0
    b_nodes = 0
    w_moves = 0
    b_moves = 0
    w_time = 0.0
    b_time = 0.0
    reason = "max_plies_draw"

    while len(board.move_stack) < max_plies:
        if board.is_game_over(claim_draw=True):
            break
        if board.can_claim_threefold_repetition() or board.halfmove_clock >= 100:
            break

        is_white = board.turn == chess.WHITE
        eng = white_engine if is_white else black_engine
        t0 = time.perf_counter()
        mv, _, nodes = eng.select_move(board)
        dt = time.perf_counter() - t0

        board.push(mv)
        node = node.add_variation(mv)
        if is_white:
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
        "opening": opening_name,
        "white": white_engine.evaluator.name,
        "black": black_engine.evaluator.name,
        "result": result,
        "reason": reason,
        "plies": len(board.move_stack),
        "white_avg_ms": round(w_time * 1000.0 / max(w_moves, 1), 2),
        "black_avg_ms": round(b_time * 1000.0 / max(b_moves, 1), 2),
        "white_avg_nodes": round(w_nodes / max(w_moves, 1), 1),
        "black_avg_nodes": round(b_nodes / max(b_moves, 1), 1),
    }
    return result, reason, game, info


def estimate_elo_diff(score_rate: float) -> float:
    """根据得分率估算相对 Elo 分差（安全截断在 [0.01, 0.99] 区间）。"""
    p = min(max(score_rate, 0.01), 0.99)
    return round(-400.0 * math.log10(1.0 / p - 1.0), 1)


def run_match_series(
    eval_a: BaseEvaluator,
    eval_b: BaseEvaluator,
    match_id: str,
    depth: int = 2,
    openings: list[tuple[str, list[str]]] = CLASSIC_OPENINGS,
) -> dict:
    """执行 15 开局 × 黑白互换 = 30 盘对抗赛并保存全部 PGN。"""
    eng_a = AlphaBetaEngine(eval_a, depth=depth)
    eng_b = AlphaBetaEngine(eval_b, depth=depth)

    wins_a = 0
    draws = 0
    losses_a = 0
    pgn_games: list[chess.pgn.Game] = []
    game_logs: list[dict] = []

    print(
        f"\n=== 对抗赛 [{match_id}]：{eval_a.name} vs {eval_b.name} "
        f"(depth={depth}, 共 {len(openings)*2} 盘黑白互换) ===",
        flush=True,
    )
    t0 = time.perf_counter()

    round_idx = 0
    for op_name, op_ucis in openings:
        # 局 1: A 执白, B 执黑
        round_idx += 1
        res1, _, g1, info1 = play_single_game(eng_a, eng_b, op_name, op_ucis, round_idx)
        pgn_games.append(g1)
        game_logs.append(info1)
        if res1 == "1-0":
            wins_a += 1
        elif res1 == "0-1":
            losses_a += 1
        else:
            draws += 1

        # 局 2: B 执白, A 执黑
        round_idx += 1
        res2, _, g2, info2 = play_single_game(eng_b, eng_a, op_name, op_ucis, round_idx)
        pgn_games.append(g2)
        game_logs.append(info2)
        if res2 == "0-1":
            wins_a += 1
        elif res2 == "1-0":
            losses_a += 1
        else:
            draws += 1

        if round_idx % 10 == 0 or round_idx == len(openings) * 2:
            print(
                f"  进度 {round_idx:02d}/{len(openings)*2} | "
                f"{eval_a.name} 战绩: {wins_a}胜 {draws}平 {losses_a}负 "
                f"(已耗时 {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    n_games = wins_a + draws + losses_a
    score_a = (wins_a + 0.5 * draws) / max(n_games, 1)
    elo_diff = estimate_elo_diff(score_a)
    elapsed_s = round(time.perf_counter() - t0, 1)

    pgn_path = MATCHES_DIR / f"{match_id}.pgn"
    with pgn_path.open("w", encoding="utf-8") as f:
        for g in pgn_games:
            print(g, file=f, end="\n\n")

    avg_plies = round(sum(x["plies"] for x in game_logs) / max(len(game_logs), 1), 1)
    summary = {
        "match_id": match_id,
        "player_a": eval_a.name,
        "player_b": eval_b.name,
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
        "elapsed_s": elapsed_s,
        "pgn_path": str(pgn_path),
        "game_logs": game_logs,
    }
    print(
        f"  [赛果] {eval_a.name} vs {eval_b.name}: "
        f"{wins_a}胜 {draws}平 {losses_a}负 | 得分率={100*score_a:.1f}% | 估算Elo差={elo_diff:+.1f} | 耗时={elapsed_s}s",
        flush=True,
    )
    return summary


def run_all_matches() -> None:
    set_seed(SEED)
    device = get_device()
    print(f"[实战对弈评测] 推理设备={device}，统一浅层 Alpha-Beta depth=2", flush=True)

    pst_eval = PSTEvaluator(name="PST_PeSTO", use_tanh=False)

    resnet_ckpt = CHECKPOINTS_DIR / "resnet_cnn_tuned_best.pt"
    if not resnet_ckpt.exists():
        resnet_ckpt = CHECKPOINTS_DIR / "resnet_cnn_best.pt"
    nnue_ckpt = CHECKPOINTS_DIR / "nnue_mlp_tuned_best.pt"
    if not nnue_ckpt.exists():
        nnue_ckpt = CHECKPOINTS_DIR / "nnue_mlp_best.pt"

    resnet_eval = load_torch_evaluator(resnet_ckpt, "ResNet-CNN (调优版)", device=device)
    nnue_eval = load_torch_evaluator(nnue_ckpt, "NNUE-MLP (调优版)", device=device)

    all_matches = [
        run_match_series(resnet_eval, pst_eval, "match_resnet_vs_pst", depth=2),
        run_match_series(nnue_eval, pst_eval, "match_nnue_vs_pst", depth=2),
        run_match_series(resnet_eval, nnue_eval, "match_resnet_vs_nnue", depth=2),
    ]

    out_json = METRICS_DIR / "match_results.json"
    out_csv = METRICS_DIR / "match_results.csv"
    out_json.write_text(json.dumps(all_matches, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in m.items() if k != "game_logs"} for m in all_matches]
    ).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 全部 3 组共 90 盘实战对弈结果已保存至:\n  - {out_json}\n  - {out_csv}", flush=True)


if __name__ == "__main__":
    run_all_matches()
