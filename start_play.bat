@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 SilverFish 本地浏览器人机对弈程序 (ResNet-CNN 残差最终版, depth=5)...
".venv\Scripts\python.exe" -u play_silverfish.py
pause
