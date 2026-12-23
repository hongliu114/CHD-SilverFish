"""SilverFish 一键启动脚本：在本地浏览器中与主线模型 ResNet-CNN 残差最终版人机对弈。

使用方式：
    .\.venv\Scripts\python.exe play_silverfish.py
    或直接双击 start_play.bat
"""

from __future__ import annotations

import argparse

from src.web_server import DEFAULT_PORT, start_server


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 SilverFish 本地浏览器国际象棋人机对弈程序")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"监听端口（默认 {DEFAULT_PORT}）")
    parser.add_argument("--no-browser", action="store_true", help="启动服务但不自动打开浏览器")
    args = parser.parse_args()
    start_server(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
