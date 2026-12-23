"""国际象棋局面特征编码模块（统一 18x8x8 状态张量与手工领域特征）。

平面定义 (shape = (18, 8, 8), dtype = uint8, row=0 为第 8 行, col=0 为 a 列):
  0..5  : 白方 P, N, B, R, Q, K
  6..11 : 黑方 p, n, b, r, q, k
  12    : 行棋方（白方行棋全 1，黑方行棋全 0）
  13    : 白方短易位权限 (K)
  14    : 白方长易位权限 (Q)
  15    : 黑方短易位权限 (k)
  16    : 黑方长易位权限 (q)
  17    : 吃过路兵 (En Passant) 目标格
"""

from __future__ import annotations

import chess
import numpy as np

from src.config import NUM_PLANES

PIECE_TO_PLANE = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 6,
    "n": 7,
    "b": 8,
    "r": 9,
    "q": 10,
    "k": 11,
}

CHESS_PIECE_TO_PLANE = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


def fen_to_planes(fen: str) -> np.ndarray:
    """将标准或 4 字段 FEN 字符串快速编码为 (18, 8, 8) uint8 张量。"""
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.uint8)
    parts = fen.split()
    board_str = parts[0]
    turn = parts[1]
    castling = parts[2]
    ep = parts[3]

    row = 0
    col = 0
    for ch in board_str:
        if ch == "/":
            row += 1
            col = 0
        elif "1" <= ch <= "8":
            col += ord(ch) - 48
        else:
            p_idx = PIECE_TO_PLANE.get(ch)
            if p_idx is not None:
                planes[p_idx, row, col] = 1
            col += 1

    if turn == "w":
        planes[12, :, :] = 1
    # 与 python-chess has_*_castling_rights 保持严格一致：标准国际象棋需王车位于初始格
    if "K" in castling and planes[5, 7, 4] == 1 and planes[3, 7, 7] == 1:
        planes[13, :, :] = 1
    if "Q" in castling and planes[5, 7, 4] == 1 and planes[3, 7, 0] == 1:
        planes[14, :, :] = 1
    if "k" in castling and planes[11, 0, 4] == 1 and planes[9, 0, 7] == 1:
        planes[15, :, :] = 1
    if "q" in castling and planes[11, 0, 4] == 1 and planes[9, 0, 0] == 1:
        planes[16, :, :] = 1

    if ep != "-" and len(ep) == 2:
        ep_col = ord(ep[0]) - ord("a")
        ep_row = 8 - int(ep[1])
        if 0 <= ep_row < 8 and 0 <= ep_col < 8:
            planes[17, ep_row, ep_col] = 1

    return planes


def board_to_planes(board: chess.Board) -> np.ndarray:
    """将 python-chess Board 对象编码为与 fen_to_planes 完全一致的 (18, 8, 8) uint8 张量。"""
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.uint8)

    for sq, piece in board.piece_map().items():
        p_idx = CHESS_PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        row = 7 - chess.square_rank(sq)
        col = chess.square_file(sq)
        planes[p_idx, row, col] = 1

    if board.turn == chess.WHITE:
        planes[12, :, :] = 1
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1

    if board.ep_square is not None:
        ep_row = 7 - chess.square_rank(board.ep_square)
        ep_col = chess.square_file(board.ep_square)
        planes[17, ep_row, ep_col] = 1

    return planes


def batch_fens_to_planes(fens: list[str] | np.ndarray) -> np.ndarray:
    """批量将 FEN 列表编码为 (N, 18, 8, 8) uint8 张量。"""
    n = len(fens)
    out = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.uint8)
    for i, fen in enumerate(fens):
        out[i] = fen_to_planes(fen)
    return out


def verify_encoder_consistency(fens: list[str], n_check: int = 500) -> None:
    """校验 fen_to_planes 与 board_to_planes 的逐比特一致性。"""
    for fen in fens[:n_check]:
        p1 = fen_to_planes(fen)
        b = chess.Board(fen)
        p2 = board_to_planes(b)
        if not np.array_equal(p1, p2):
            raise AssertionError(f"特征编码不一致: FEN={fen}")
