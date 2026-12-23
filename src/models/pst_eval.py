"""传统国际象棋启发式评估器（PeSTO 子力价值 + 中残局插值 Piece-Square Tables）
及面向传统机器学习的手工棋类领域特征提取器。

PeSTO 表来源于经典公开引擎 Rofchade / ChessProgramming Wiki (Ronald Friederich)，
表索引按视觉棋盘顺序给出：index 0 = a8 (row=0, col=0) ... index 63 = h1 (row=7, col=7)，
正好与本项目的 (row=7-rank, col=file) 平面坐标系完全一致。
"""

from __future__ import annotations

import chess
import numpy as np

# ===================== PeSTO 中局 / 残局基础子力分值 (centipawn) =====================
# 顺序: P, N, B, R, Q, K
MG_VALUE = np.array([82, 337, 365, 477, 1025, 0], dtype=np.float32)
EG_VALUE = np.array([94, 281, 297, 512, 936, 0], dtype=np.float32)
PHASE_INC = np.array([0, 1, 1, 2, 4, 0], dtype=np.float32)  # 满子力阶段总和 = 24

# ===================== PeSTO Piece-Square Tables (白方视角, a8..h1) =====================
MG_PAWN_TABLE = [
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
]

EG_PAWN_TABLE = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
]

MG_KNIGHT_TABLE = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
]

EG_KNIGHT_TABLE = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
]

MG_BISHOP_TABLE = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
]

EG_BISHOP_TABLE = [
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
]

MG_ROOK_TABLE = [
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
]

EG_ROOK_TABLE = [
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
]

MG_QUEEN_TABLE = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
]

EG_QUEEN_TABLE = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
]

MG_KING_TABLE = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
]

EG_KING_TABLE = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
]

_WHITE_MG_TABLES = np.stack(
    [
        np.array(t, dtype=np.float32).reshape(8, 8) + MG_VALUE[i]
        for i, t in enumerate(
            [
                MG_PAWN_TABLE,
                MG_KNIGHT_TABLE,
                MG_BISHOP_TABLE,
                MG_ROOK_TABLE,
                MG_QUEEN_TABLE,
                MG_KING_TABLE,
            ]
        )
    ],
    axis=0,
)  # (6, 8, 8)

_WHITE_EG_TABLES = np.stack(
    [
        np.array(t, dtype=np.float32).reshape(8, 8) + EG_VALUE[i]
        for i, t in enumerate(
            [
                EG_PAWN_TABLE,
                EG_KNIGHT_TABLE,
                EG_BISHOP_TABLE,
                EG_ROOK_TABLE,
                EG_QUEEN_TABLE,
                EG_KING_TABLE,
            ]
        )
    ],
    axis=0,
)  # (6, 8, 8)

# 黑方 PST 为白方沿行（上下）镜像翻转，且符号取负（统一保持白方视角正负定义）
_BLACK_MG_TABLES = -_WHITE_MG_TABLES[:, ::-1, :].copy()
_BLACK_EG_TABLES = -_WHITE_EG_TABLES[:, ::-1, :].copy()

# 合并为 12 个棋子平面的权重张量 (12, 8, 8)，方便单次向量化点积
MG_WEIGHTS_12 = np.concatenate([_WHITE_MG_TABLES, _BLACK_MG_TABLES], axis=0).reshape(12 * 64)
EG_WEIGHTS_12 = np.concatenate([_WHITE_EG_TABLES, _BLACK_EG_TABLES], axis=0).reshape(12 * 64)
PHASE_WEIGHTS_12 = np.repeat(np.concatenate([PHASE_INC, PHASE_INC]), 64).astype(np.float32)

# python-chess piece_type (1..6) 映射到 0..5 的快速查找表（供单局面高速搜索）
_PT_TO_IDX = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}
_PHASE_BY_PT = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
    chess.KING: 0,
}

# 预展平为按 python-chess square (0=a1..63=h8) 索引的一维查表，实现极速单局面评估
_W_MG_BY_SQ = [[0.0] * 64 for _ in range(6)]
_W_EG_BY_SQ = [[0.0] * 64 for _ in range(6)]
_B_MG_BY_SQ = [[0.0] * 64 for _ in range(6)]
_B_EG_BY_SQ = [[0.0] * 64 for _ in range(6)]
for _p in range(6):
    for _sq in range(64):
        _r = 7 - chess.square_rank(_sq)
        _c = chess.square_file(_sq)
        _W_MG_BY_SQ[_p][_sq] = float(_WHITE_MG_TABLES[_p, _r, _c])
        _W_EG_BY_SQ[_p][_sq] = float(_WHITE_EG_TABLES[_p, _r, _c])
        _B_MG_BY_SQ[_p][_sq] = float(_BLACK_MG_TABLES[_p, _r, _c])
        _B_EG_BY_SQ[_p][_sq] = float(_BLACK_EG_TABLES[_p, _r, _c])

TEMPO_BONUS_CP = 15.0  # 行棋方先行权微调（白方行棋 +15 cp，黑方 -15 cp）


def evaluate_board_pst_cp(board: chess.Board, use_tempo: bool = True) -> float:
    """对单个 python-chess Board 进行 PeSTO 中残局插值静态评估（白方视角 centipawn）。"""
    mg = 0.0
    eg = 0.0
    phase = 0
    for sq, piece in board.piece_map().items():
        p_idx = _PT_TO_IDX[piece.piece_type]
        phase += _PHASE_BY_PT[piece.piece_type]
        if piece.color == chess.WHITE:
            mg += _W_MG_BY_SQ[p_idx][sq]
            eg += _W_EG_BY_SQ[p_idx][sq]
        else:
            mg += _B_MG_BY_SQ[p_idx][sq]
            eg += _B_EG_BY_SQ[p_idx][sq]

    mg_phase = 24 if phase > 24 else phase
    eg_phase = 24 - mg_phase
    score = (mg * mg_phase + eg * eg_phase) / 24.0
    if use_tempo:
        score += TEMPO_BONUS_CP if board.turn == chess.WHITE else -TEMPO_BONUS_CP
    return score


def evaluate_planes_pst_cp(X: np.ndarray, use_tempo: bool = True) -> np.ndarray:
    """向量化计算 (N, 18, 8, 8) 张量的 PeSTO 评估（与 evaluate_board_pst_cp 严格等价）。"""
    n = X.shape[0]
    pieces_flat = X[:, :12, :, :].reshape(n, -1).astype(np.float32, copy=False)
    mg = pieces_flat @ MG_WEIGHTS_12
    eg = pieces_flat @ EG_WEIGHTS_12
    phase = np.minimum(pieces_flat @ PHASE_WEIGHTS_12, 24.0)
    score = (mg * phase + eg * (24.0 - phase)) / 24.0
    if use_tempo:
        turn_w = X[:, 12, 0, 0].astype(np.float32)  # 1=白方行棋, 0=黑方行棋
        score = score + (2.0 * turn_w - 1.0) * TEMPO_BONUS_CP
    return score


def extract_handcrafted_features(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """从 (N, 18, 8, 8) 棋盘张量向量化提取 41 维国际象棋领域手工特征（供 LightGBM 增强组使用）。"""
    n = X.shape[0]
    pieces = X[:, :12, :, :]  # (N, 12, 8, 8)
    counts = pieces.sum(axis=(2, 3)).astype(np.float32)  # (N, 12)

    # 1. 各子力差 (P, N, B, R, Q)
    mat_diff_by_type = counts[:, :5] - counts[:, 6:11]  # (N, 5)

    # 2. 经典子力总价值 (100, 320, 330, 500, 900)
    std_vals = np.array([100.0, 320.0, 330.0, 500.0, 900.0], dtype=np.float32)
    w_mat = counts[:, :5] @ std_vals
    b_mat = counts[:, 6:11] @ std_vals
    mat_diff = w_mat - b_mat
    total_pieces = counts.sum(axis=1)

    # 3. 双象优势
    w_bishop_pair = (counts[:, 2] >= 2).astype(np.float32)
    b_bishop_pair = (counts[:, 8] >= 2).astype(np.float32)

    # 4. PeSTO 中局、残局、插值与游戏阶段
    pieces_flat = pieces.reshape(n, -1).astype(np.float32, copy=False)
    pesto_mg = pieces_flat @ MG_WEIGHTS_12
    pesto_eg = pieces_flat @ EG_WEIGHTS_12
    phase = np.minimum(pieces_flat @ PHASE_WEIGHTS_12, 24.0)
    pesto_tapered = (pesto_mg * phase + pesto_eg * (24.0 - phase)) / 24.0

    # 5. 行棋方、易位总数、吃过路兵
    turn_w = X[:, 12, 0, 0].astype(np.float32)
    w_castle = (X[:, 13, 0, 0] + X[:, 14, 0, 0]).astype(np.float32)
    b_castle = (X[:, 15, 0, 0] + X[:, 16, 0, 0]).astype(np.float32)
    has_ep = X[:, 17].any(axis=(1, 2)).astype(np.float32)

    # 6. 中心格控制（中心 2x2 和扩展 4x4 区域双方棋子数）
    w_all = pieces[:, :6].sum(axis=1)  # (N, 8, 8)
    b_all = pieces[:, 6:12].sum(axis=1)
    w_center4 = w_all[:, 3:5, 3:5].sum(axis=(1, 2)).astype(np.float32)
    b_center4 = b_all[:, 3:5, 3:5].sum(axis=(1, 2)).astype(np.float32)
    w_center16 = w_all[:, 2:6, 2:6].sum(axis=(1, 2)).astype(np.float32)
    b_center16 = b_all[:, 2:6, 2:6].sum(axis=(1, 2)).astype(np.float32)

    # 7. 双王坐标（行、列）
    w_king_flat = pieces[:, 5].reshape(n, 64).argmax(axis=1)
    b_king_flat = pieces[:, 11].reshape(n, 64).argmax(axis=1)
    wk_r, wk_c = (w_king_flat // 8).astype(np.float32), (w_king_flat % 8).astype(np.float32)
    bk_r, bk_c = (b_king_flat // 8).astype(np.float32), (b_king_flat % 8).astype(np.float32)

    # 8. 兵结构特征：叠兵（同列 >=2 兵）、推进兵（过半场）
    w_pawns_by_file = pieces[:, 0].sum(axis=1)  # (N, 8)
    b_pawns_by_file = pieces[:, 6].sum(axis=1)
    w_doubled = np.maximum(w_pawns_by_file - 1, 0).sum(axis=1).astype(np.float32)
    b_doubled = np.maximum(b_pawns_by_file - 1, 0).sum(axis=1).astype(np.float32)
    # row 0..3 为黑方半场（白方推进兵），row 4..7 为白方半场（黑方推进兵）
    w_adv_pawns = pieces[:, 0, :4, :].sum(axis=(1, 2)).astype(np.float32)
    b_adv_pawns = pieces[:, 6, 4:, :].sum(axis=(1, 2)).astype(np.float32)

    feats = np.column_stack(
        [
            counts,  # 12
            mat_diff_by_type,  # 5
            w_mat,
            b_mat,
            mat_diff,
            total_pieces,
            w_bishop_pair,
            b_bishop_pair,
            pesto_mg,
            pesto_eg,
            phase,
            pesto_tapered,
            turn_w,
            w_castle,
            b_castle,
            has_ep,
            w_center4,
            b_center4,
            w_center16,
            b_center16,
            wk_r,
            wk_c,
            bk_r,
            bk_c,
            w_doubled,
            b_doubled,
            w_adv_pawns,
            b_adv_pawns,
        ]
    ).astype(np.float32)

    names = (
        [f"cnt_{p}" for p in ["WP", "WN", "WB", "WR", "WQ", "WK", "BP", "BN", "BB", "BR", "BQ", "BK"]]
        + [f"diff_{p}" for p in ["P", "N", "B", "R", "Q"]]
        + [
            "w_mat",
            "b_mat",
            "mat_diff",
            "total_pieces",
            "w_bishop_pair",
            "b_bishop_pair",
            "pesto_mg",
            "pesto_eg",
            "phase",
            "pesto_tapered",
            "turn_w",
            "w_castle",
            "b_castle",
            "has_ep",
            "w_center4",
            "b_center4",
            "w_center16",
            "b_center16",
            "wk_r",
            "wk_c",
            "bk_r",
            "bk_c",
            "w_doubled",
            "b_doubled",
            "w_adv_pawns",
            "b_adv_pawns",
        ]
    )
    return feats, names
