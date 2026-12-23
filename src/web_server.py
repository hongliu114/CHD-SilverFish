"""SilverFish 本地浏览器人机对弈后端服务（仅挂载主线 ResNet-CNN 残差最终版，默认 depth=5）。

提供零第三方 Web 框架依赖的高稳定 ThreadingHTTPServer + REST JSON API：
  - GET  /                 : 仿 Lichess 浅色日间交互前端 (web/index.html)
  - GET  /api/info         : 引擎信息、设备与默认深度
  - POST /api/evaluate     : 校验局面、计算实时静态估值与全部合法着法
  - POST /api/validate_fen : 校验自定义 FEN / 摆棋编辑器局面合法性
  - POST /api/ai_move      : 调用 CUDA Graph FP16 加速 depth=5 引擎返回最佳着法与搜索统计
"""

from __future__ import annotations

import json
import math
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

import chess
import torch

from src.config import ROOT_DIR, TANH_SCALE
from src.search_engine_d5 import (
    AcceleratedAlphaBetaEngine,
    MATE_SCORE,
    load_evaluator_by_spec,
)

WEB_DIR = ROOT_DIR / "web"
DEFAULT_PORT = 8765
DEFAULT_DEPTH = 5


def cp_to_win_pct(cp: float) -> float:
    """将白方视角 centipawn 平滑映射为 Lichess 风格白方胜率条百分比 [2, 98]。"""
    y = math.tanh(cp / TANH_SCALE)
    pct = 50.0 + 48.0 * y
    return round(min(max(pct, 2.0), 98.0), 1)


def board_status_payload(board: chess.Board, eval_cp: float) -> dict:
    """汇总前端渲染棋盘、合法着法、将军高亮、胜负状态与评估条所需的全部字段。"""
    legal_moves = []
    for mv in board.legal_moves:
        legal_moves.append(
            {
                "uci": mv.uci(),
                "san": board.san(mv),
                "from": chess.square_name(mv.from_square),
                "to": chess.square_name(mv.to_square),
                "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
                "is_capture": board.is_capture(mv),
            }
        )

    status = "playing"
    winner = None
    status_text = "白方行棋" if board.turn == chess.WHITE else "黑方行棋"
    if board.is_checkmate():
        status = "checkmate"
        winner = "black" if board.turn == chess.WHITE else "white"
        status_text = "将杀！黑方获胜" if winner == "black" else "将杀！白方获胜"
    elif board.is_stalemate():
        status = "stalemate"
        status_text = "逼和（无子可动）"
    elif board.is_insufficient_material():
        status = "draw"
        status_text = "和棋（双方子力不足）"
    elif board.halfmove_clock >= 100:
        status = "draw"
        status_text = "和棋（五十步规则）"

    in_check = board.is_check()
    king_sq = board.king(board.turn)
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": in_check,
        "king_sq": chess.square_name(king_sq) if king_sq is not None else None,
        "status": status,
        "winner": winner,
        "status_text": status_text,
        "eval_cp": round(float(eval_cp), 1),
        "win_pct": cp_to_win_pct(eval_cp),
        "legal_moves": legal_moves,
    }


class SilverFishEngineService:
    """线程安全的单实例 ResNet-CNN 残差最终版推理与 depth=5 搜索服务。"""

    def __init__(self, default_depth: int = DEFAULT_DEPTH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_label = (
            f"CUDA ({torch.cuda.get_device_name(0)}, FP16 CUDA Graph)"
            if self.device.type == "cuda"
            else "CPU"
        )
        self.default_depth = default_depth
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        print(f"[SilverFish Web] 正在加载主线模型 ResNet-CNN 残差最终版 ({self.device_label})...", flush=True)
        self.evaluator = load_evaluator_by_spec("ResNet_CNN_Residual", device=self.device)
        self.engine = AcceleratedAlphaBetaEngine(self.evaluator, depth=default_depth)
        # 预热一次静态图，确保首步零卡顿
        _ = self.evaluator.evaluate_white(chess.Board())
        print(f"[SilverFish Web] 模型与 CUDA Graph 初始化完成（耗时 {time.perf_counter() - t0:.2f}s）！", flush=True)

    def evaluate_fen(self, fen: str) -> dict:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("局面不合法（请确保双方各有且仅有 1 个王，且非行棋方未被将军）。")
        with self.lock:
            cp = self.evaluator.evaluate_white(board)
        return board_status_payload(board, cp)

    def apply_player_move(self, fen: str, uci: str) -> dict:
        board = chess.Board(fen)
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"非法着法: {uci}")
        san = board.san(mv)
        from_sq = chess.square_name(mv.from_square)
        to_sq = chess.square_name(mv.to_square)
        board.push(mv)
        with self.lock:
            cp = self.evaluator.evaluate_white(board)
        payload = board_status_payload(board, cp)
        payload["applied_move"] = {"uci": uci, "san": san, "from": from_sq, "to": to_sq}
        return payload

    def make_ai_move(self, fen: str, depth: int = DEFAULT_DEPTH) -> dict:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("当前局面不合法，无法搜索。")
        if board.is_game_over(claim_draw=False):
            with self.lock:
                cp = self.evaluator.evaluate_white(board)
            return {**board_status_payload(board, cp), "ai_move": None}

        search_depth = max(1, min(int(depth), 5))
        with self.lock:
            self.engine.depth = search_depth
            self.engine.reset_for_new_game()
            t0 = time.perf_counter()
            best_move, search_score, nodes = self.engine.select_move(board)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            san = board.san(best_move)
            uci = best_move.uci()
            from_sq = chess.square_name(best_move.from_square)
            to_sq = chess.square_name(best_move.to_square)
            # 搜索分值转回白方视角（select_move 返回的是当前行棋方视角）
            white_search_cp = search_score if board.turn == chess.WHITE else -search_score
            if abs(white_search_cp) > MATE_SCORE - 1000:
                eval_display_cp = 10000.0 if white_search_cp > 0 else -10000.0
            else:
                eval_display_cp = white_search_cp

            board.push(best_move)
            static_after_cp = self.evaluator.evaluate_white(board)

        # 若非将杀，用搜索分值驱动评估条（比纯静态更能反映 depth=5 深度视野）
        bar_cp = eval_display_cp if abs(eval_display_cp) >= 1.0 else static_after_cp
        payload = board_status_payload(board, bar_cp)
        payload["ai_move"] = {
            "uci": uci,
            "san": san,
            "from": from_sq,
            "to": to_sq,
            "depth": search_depth,
            "nodes": nodes,
            "time_ms": elapsed_ms,
            "search_cp_white": round(float(white_search_cp), 1),
            "static_cp_white": round(float(static_after_cp), 1),
            "tt_hits": self.engine.tt_hits,
            "batch_calls": self.engine.batch_calls,
        }
        return payload


def make_handler(service: SilverFishEngineService):
    index_path = WEB_DIR / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # 保持控制台清爽，仅打印 API 关键耗时
            pass

        def _send_json(self, data: dict, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html_bytes = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/info":
                self._send_json(
                    {
                        "engine_name": "ResNet-CNN 残差最终版 (PeSTO + 8块×64通+SE)",
                        "default_depth": service.default_depth,
                        "device": service.device_label,
                        "ready": True,
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path in ("/api/evaluate", "/api/validate_fen"):
                    fen = body.get("fen", chess.STARTING_FEN)
                    res = service.evaluate_fen(fen)
                    self._send_json(res)
                    return

                if self.path == "/api/apply_move":
                    fen = body.get("fen", chess.STARTING_FEN)
                    uci = body.get("uci", "")
                    res = service.apply_player_move(fen, uci)
                    self._send_json(res)
                    return

                if self.path == "/api/ai_move":
                    fen = body.get("fen", chess.STARTING_FEN)
                    depth = int(body.get("depth", service.default_depth))
                    res = service.make_ai_move(fen, depth=depth)
                    mv_info = res.get("ai_move")
                    if mv_info:
                        print(
                            f"  [AI depth={mv_info['depth']}] {mv_info['san']} ({mv_info['uci']}) | "
                            f"score={mv_info['search_cp_white']:+.1f} cp | "
                            f"nodes={mv_info['nodes']:,} | {mv_info['time_ms']:.0f} ms",
                            flush=True,
                        )
                    self._send_json(res)
                    return

                self._send_json({"error": "Unknown API endpoint"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def start_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    service = SilverFishEngineService(default_depth=DEFAULT_DEPTH)
    server = ThreadingHTTPServer((host, port), make_handler(service))
    url = f"http://{host}:{port}"
    print(f"\n============================================================", flush=True)
    print(f"  SilverFish 本地国际象棋人机对弈服务已启动！", flush=True)
    print(f"  访问地址: {url}", flush=True)
    print(f"  挂载模型: ResNet-CNN 残差最终版 (默认 depth={DEFAULT_DEPTH})", flush=True)
    print(f"  按 Ctrl+C 停止服务", flush=True)
    print(f"============================================================\n", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SilverFish Web] 正在关闭服务...", flush=True)
    finally:
        server.server_close()
