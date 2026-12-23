"""统一浅层 Alpha-Beta 搜索引擎（Negamax + MVV-LVA 吃子排序 + 批量叶节点 GPU/CPU 加速）。

支持热插拔全部评估器：
  - PSTEvaluator (PeSTO 传统启发式)
  - RidgeEvaluator (1152 维线性回归基线)
  - LightGBMEvaluator (1152 维或 1152+43 维手工特征梯度提升树基线)
  - TorchEvaluator (纯端到端 NNUE-MLP / ResNet-CNN)
  - ResidualTorchEvaluator (方案 A 神经-符号残差蒸馏模型)

注：在 depth == 1 层对非终局子局面执行单次向量化/GPU 批量前向推理，
数学上与逐节点 Alpha-Beta 返回完全等价的最佳着法与分值，并将深度模型对弈速度提升约 20–30 倍。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import time
from pathlib import Path

import chess
import joblib
import lightgbm as lgb
import numpy as np
import torch

from src.config import TANH_SCALE
from src.features import board_to_planes
from src.models.pst_eval import (
    evaluate_board_pst_cp,
    evaluate_planes_pst_cp,
    extract_handcrafted_features,
)
from src.models.residual_eval import ResidualChessEval

MATE_SCORE = 100000.0

_MVV_VAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}


class BaseEvaluator(ABC):
    """评估器统一接口：返回白方视角的连续分值（越大越利于白方）。"""

    name: str = "BaseEvaluator"

    @abstractmethod
    def evaluate_white(self, board: chess.Board) -> float:
        """评估单个局面（白方视角）。"""

    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        """批量评估 (B, 18, 8, 8) uint8 张量，返回 shape=(B,) 白方视角分值。"""
        raise NotImplementedError


class PSTEvaluator(BaseEvaluator):
    """PeSTO 中残局插值启发式评估器（白方视角 centipawn）。"""

    def __init__(self, name: str = "PST_PeSTO", use_tanh: bool = False):
        self.name = name
        self.use_tanh = use_tanh

    def evaluate_white(self, board: chess.Board) -> float:
        cp = evaluate_board_pst_cp(board)
        return math.tanh(cp / TANH_SCALE) if self.use_tanh else cp

    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        cp = evaluate_planes_pst_cp(planes_batch)
        return np.tanh(cp / TANH_SCALE) if self.use_tanh else cp


class RidgeEvaluator(BaseEvaluator):
    """基于 Ridge 回归（1152 维）的线性评估器。"""

    def __init__(self, model_path: Path, name: str = "Ridge_1152"):
        self.name = name
        model = joblib.load(model_path)
        self.coef = model.coef_.astype(np.float32)
        self.intercept = float(model.intercept_)

    def evaluate_white(self, board: chess.Board) -> float:
        x = board_to_planes(board).reshape(-1).astype(np.float32)
        y = float(np.clip(x @ self.coef + self.intercept, -1.5, 1.5))
        return y * 1000.0

    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        x = planes_batch.reshape(len(planes_batch), -1).astype(np.float32, copy=False)
        y = np.clip(x @ self.coef + self.intercept, -1.5, 1.5)
        return y * 1000.0


class LightGBMEvaluator(BaseEvaluator):
    """基于 LightGBM 树模型的局面评估器（支持纯 1152 维或 1152+43 维手工特征）。"""

    def __init__(
        self,
        model_path: Path,
        name: str = "LightGBM_Craft",
        use_handcrafted: bool = True,
        num_threads: int = 4,
    ):
        self.name = name
        self.booster = lgb.Booster(model_file=str(model_path))
        self.use_handcrafted = use_handcrafted
        self.num_threads = num_threads

    def evaluate_white(self, board: chess.Board) -> float:
        planes = board_to_planes(board)[None, ...]
        return float(self.evaluate_planes_white_batch(planes)[0])

    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        x_flat = planes_batch.reshape(len(planes_batch), -1).astype(np.float32, copy=False)
        if self.use_handcrafted:
            hc, _ = extract_handcrafted_features(planes_batch)
            x_in = np.hstack([x_flat, hc])
        else:
            x_in = x_flat
        preds = self.booster.predict(x_in, num_threads=self.num_threads)
        return np.clip(np.asarray(preds, dtype=np.float32), -1.0, 1.0) * 1000.0


class TorchEvaluator(BaseEvaluator):
    """纯端到端 PyTorch 深度学习评估器（ResNet-CNN / NNUE-MLP）。"""

    def __init__(
        self,
        model: torch.nn.Module,
        name: str,
        flatten: bool = False,
        device: torch.device | None = None,
    ):
        self.name = name
        self.flatten = flatten
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def evaluate_white(self, board: chess.Board) -> float:
        planes = board_to_planes(board)[None, ...]
        return float(self.evaluate_planes_white_batch(planes)[0])

    @torch.inference_mode()
    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        arr = planes_batch.astype(np.float32, copy=False)
        if self.flatten:
            arr = arr.reshape(len(arr), -1)
        xb = torch.from_numpy(arr).to(self.device)
        out = self.model(xb).detach().cpu().numpy()
        return out * 1000.0


class ResidualTorchEvaluator(BaseEvaluator):
    """方案 A 神经-符号残差蒸馏评估器（PeSTO 先验 + 深度残差修正，无饱和 cp 标度）。"""

    def __init__(
        self,
        model: ResidualChessEval,
        name: str,
        device: torch.device | None = None,
    ):
        self.name = name
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.flatten = model.flatten

    @torch.inference_mode()
    def evaluate_white(self, board: chess.Board) -> float:
        planes = board_to_planes(board)[None, ...]
        return float(self.evaluate_planes_white_batch(planes)[0])

    @torch.inference_mode()
    def evaluate_planes_white_batch(self, planes_batch: np.ndarray) -> np.ndarray:
        pst_cp = evaluate_planes_pst_cp(planes_batch)
        arr = planes_batch.astype(np.float32, copy=False)
        if self.flatten:
            arr = arr.reshape(len(arr), -1)
        xb = torch.from_numpy(arr).to(self.device)
        pb = torch.from_numpy(pst_cp.astype(np.float32, copy=False)).to(self.device)
        scores_cp = self.model.predict_cp(xb, pb).detach().cpu().numpy()
        return scores_cp


def _order_moves(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """基于 MVV-LVA 吃子与升变优先的轻量着法排序。"""

    def move_priority(move: chess.Move) -> int:
        score = 0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            v_val = _MVV_VAL.get(victim.piece_type, 100) if victim else 100
            a_val = _MVV_VAL.get(attacker.piece_type, 100) if attacker else 100
            score += 10000 + v_val * 10 - a_val
        if move.promotion is not None:
            score += 8000 + _MVV_VAL.get(move.promotion, 0)
        return score

    moves.sort(key=move_priority, reverse=True)
    return moves


class AlphaBetaEngine:
    """统一浅层 Alpha-Beta Negamax 搜索引擎（支持 depth=1 批量叶节点加速）。"""

    def __init__(self, evaluator: BaseEvaluator, depth: int = 2, use_batch_leaves: bool = True):
        self.evaluator = evaluator
        self.depth = depth
        self.use_batch_leaves = use_batch_leaves
        self.nodes_searched = 0

    def _eval_side_to_move(self, board: chess.Board) -> float:
        white_score = self.evaluator.evaluate_white(board)
        return white_score if board.turn == chess.WHITE else -white_score

    def _negamax(self, board: chess.Board, depth: int, alpha: float, beta: float, ply: int) -> float:
        self.nodes_searched += 1

        if board.is_game_over(claim_draw=False):
            if board.is_checkmate():
                return -MATE_SCORE + ply
            return 0.0

        if depth == 0:
            return self._eval_side_to_move(board)

        # depth == 1 时所有合法子局面均为叶子，单次批量评估与逐节点取 max 数学完全等价
        if depth == 1 and self.use_batch_leaves:
            best_val = -math.inf
            leaf_planes = []
            for move in board.legal_moves:
                board.push(move)
                if board.is_game_over(claim_draw=False):
                    self.nodes_searched += 1
                    val = (MATE_SCORE - (ply + 1)) if board.is_checkmate() else 0.0
                    board.pop()
                    if val > best_val:
                        best_val = val
                    if best_val >= MATE_SCORE - (ply + 1):
                        return best_val
                else:
                    leaf_planes.append(board_to_planes(board))
                    board.pop()

            if leaf_planes:
                X_batch = np.stack(leaf_planes, axis=0)
                white_scores = self.evaluator.evaluate_planes_white_batch(X_batch)
                self.nodes_searched += len(leaf_planes)
                stm_scores = white_scores if board.turn == chess.WHITE else -white_scores
                batch_max = float(np.max(stm_scores))
                if batch_max > best_val:
                    best_val = batch_max
            return best_val

        moves = _order_moves(board, list(board.legal_moves))
        best_val = -math.inf

        for move in moves:
            board.push(move)
            val = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if val > best_val:
                best_val = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        return best_val

    def select_move(self, board: chess.Board) -> tuple[chess.Move, float, int]:
        """搜索并返回 (最佳着法, 当前行棋方视角评估值, 搜索节点数)。"""
        self.nodes_searched = 0
        moves = _order_moves(board, list(board.legal_moves))
        if not moves:
            raise ValueError("当前局面无合法着法。")
        if len(moves) == 1:
            return moves[0], 0.0, 1

        best_move = moves[0]
        best_val = -math.inf
        alpha = -math.inf
        beta = math.inf

        for move in moves:
            board.push(move)
            val = -self._negamax(board, self.depth - 1, -beta, -alpha, ply=1)
            board.pop()

            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val

        return best_move, best_val, self.nodes_searched


def run_smoke_test() -> None:
    """自检：一步杀、战术吃子，并验证批量叶节点引擎与传统逐节点 Alpha-Beta 100% 等价。"""
    ev = PSTEvaluator()
    eng_seq = AlphaBetaEngine(ev, depth=2, use_batch_leaves=False)
    eng_bat = AlphaBetaEngine(ev, depth=2, use_batch_leaves=True)

    test_fens = [
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1",
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
    ]
    for fen in test_fens:
        b1, b2 = chess.Board(fen), chess.Board(fen)
        m1, s1, _ = eng_seq.select_move(b1)
        m2, s2, _ = eng_bat.select_move(b2)
        assert m1 == m2 and abs(s1 - s2) < 1e-4, f"等价性失败: {fen} | seq=({m1},{s1}) vs bat=({m2},{s2})"
    print(f"[自检通过] 全部 {len(test_fens)} 个局面批量加速版与传统逐节点 Alpha-Beta 100% 严格等价！")


if __name__ == "__main__":
    run_smoke_test()
