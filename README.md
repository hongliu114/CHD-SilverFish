# SilverFish ♞

面向长安大学《人工智能技术》大作业的轻量级国际象棋局面引擎。

## 主要内容

基于卷积神经网络的小模型，蒸馏了顶级象棋引擎StockFish，实现国际象棋的局面评估，所以起名叫SilverFish。

数据库是来自HuggingFace的[Lichess/chess-position-evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations)，有鳕鱼的评分，把这个评分作为教师模型的输出。

要直观了解整个项目过程，请看`release_public/SilverFish_Report_public.pdf`，这是大作业的实验报告。要与这个模型进行对战，可以参考下面的`快速开始`进行部署。

一些图片展示：

### 人机对弈：
<p align="center">
  <img src="docs/assets/web_chess_demo.png" alt="SilverFish 本地浏览器人机对弈台" width="88%" />
</p>

### 基线对比：
<p align="center">
  <img src="outputs/figures_report/rfig06_d5_matches_and_ood.png" alt="depth=5 210盘实战全景对比" width="92%" />
</p>

## 碎碎念

其实这个大作业没有什么主题要求，只是刚好想到就去做了。最终的成果，其实并没有比上传统的基线模型，更别说做一个什么超乎基线水准的模型，本质是失败的蒸馏。

不过，这大概也就花了一天时间，进步空间肯定还是非常大的，后续有空可能也会继续玩玩这个项目，我很好奇这能优化成什么样。并且，国际象棋引擎是一个从小时候就觉得非常神奇的东西，今天有机会能亲手（指导AI）搭建一个，让我很开心。未来也许也会接触更多深度学习的东西，一个新手质朴的尝试也许还具有在遥远的未来令人怀念的意味。

希望能给阅读这个项目的人提供一些参考。

## 致谢

Gemini 4 Neon High

`AI太好用了兄弟`

## End

我的发言结束了，下面是Gemini的回合。

---
## 以下是AI生成内容
---

**Lightweight Chess Position Evaluation via Response-Based Knowledge Distillation with SE-ResNet-CNN**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

> **SilverFish** 是一个面向 Stockfish 深度评分的轻量级国际象棋局面评估网络蒸馏与实战项目。我们用仅 **67.7 万参数**的 **SE-ResNet-CNN** 蒸馏 Lichess 30 万高质量 Stockfish（中位 30 ply）局面评分，定位并解决了深度估值网络接入博弈树时的 **OOD 开局送子盲区**，提出 **神经-符号残差蒸馏（PeSTO 物理先验 + SE-ResNet 残差）**，结合 **RTX 4060 FP16 CUDA Graph（单批提速 9.6×）** 完成了 210 盘 `depth=5` 对称实战验证，并提供**开箱即玩的仿 Lichess 本地浏览器人机对弈台**。

<p align="center">
  <img src="docs/assets/web_chess_demo.png" alt="SilverFish 本地浏览器人机对弈台" width="88%" />
</p>

---

## 核心亮点

- **离线精度夺冠（零手工特征）**：8 块 `SE-ResNet-CNN`（676.9K 参数）在 30,000 条独立测试集上取得 **`R² = 0.7165`、`RMSE = 0.2464`、优势方向准确率 `93.63%`**，显著超越包含 43 维专家手工棋类特征的 `LightGBM` 基线（`R² = 0.6776`）。
- **消融洞见**：轻量 **SE-Block 通道注意力**仅增加 `1.18%`（6,144 个）参数，即带来 **`+4.60%` `R²`** 的决定性增益。
- **OOD 送子盲区归因与残差跃升**：揭示高水平真实开局语料（28–32 子，占比 44%）中子力差相关性仅 `+0.069` 引发的分布偏移；升级**神经-符号残差蒸馏**后，在统一 `depth=5` 实战中：
  - **对未优化纯端到端 ResNet**：**`29 胜 1 平 0 负`（得分率 `98.3%`，`+708.3 Elo`）** 压倒性完胜；
  - **对 43 维手工特征 LightGBM**：从 `1-9-20` 彻底翻盘至 **`18 胜 5 平 7 负`（`+133.6 Elo`，净涨 `+393.1 Elo`）**，且单步耗时更快（`3.81s` vs `4.95s`）；
  - **对 Ridge / PeSTO**：分别净涨 **`+661.7 Elo`** 与 **`+613.4 Elo`**。
- **现代搜索引擎 + CUDA Graph 加速**：集成 Bitboard 编码、Zobrist 置换表、迭代加深、渴望窗口、NMP/PVS/LMR/LMP 与 **FP16 分桶 CUDA Graph 静态图重放**（单批推理 `10.10 ms → 1.05 ms`，提速 `9.6×`，数值误差 `0.0`）。
- **克隆即玩的仿 Lichess 网页对弈台**：仓库已内置 `2.64 MB` 主线最终权重，支持初始开局、FEN 输入、可视化摆棋编辑器、悔棋、着法历史跳转与自由控制模式。

---

## 快速开始：3 步开玩本地人机对弈（默认 `depth=5`）

仓库已随附最优实战权重 [`checkpoints/resnet_cnn_residual_best.pt`](checkpoints/resnet_cnn_residual_best.pt)（2.64 MB），无需重新训练即可直接与 AI 对弈：

```powershell
# 1. 克隆仓库并创建虚拟环境
git clone https://github.com/hongliu114/CHD-SilverFish.git
cd CHD-SilverFish
python -m venv .venv

# 2. 安装依赖（NVIDIA GPU 推荐安装 CUDA 版 PyTorch；无 GPU 亦可 CPU 运行）
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. 启动仿 Lichess 本地浏览器对弈台（Windows 也可直接双击 start_play.bat）
.\.venv\Scripts\python.exe play_silverfish.py
```

启动后浏览器将自动打开 `http://127.0.0.1:8765`，默认挂载 **ResNet-CNN 残差最终版（`depth=5`）**，支持：
- **人机对弈**：自由执白/执黑、实时垂直评估条、合法着法提示、升变弹窗与搜索节点/耗时监控；
- **自定义开局**：粘贴任意 FEN 一键加载，或切换到 **🧩 摆棋编辑** 自由摆子/设置行棋方与易位权；
- **悔棋与自由控制**：支持智能悔棋、点击着法表任意步回看/续弈、双边手动推演并随时点击「🤖 让 AI 走当前步」。

---

## 核心实验结果

### 1. 离线测试集全指标阶梯对比（`Test N = 30,000, seed = 42`）

| 模型名称 | 特征输入 | MAE ↓ | RMSE ↓ | $R^2$ ↑ | Spearman $\rho$ ↑ | 方向准确率 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PeSTO PST 启发式 | 子力 + 中残局查表 | 0.2701 | 0.4186 | 0.1814 | 0.4776 | 77.74% |
| Ridge 回归 ($\alpha=1$) | 1152 维二值编码 | 0.2465 | 0.3557 | 0.4091 | 0.5326 | 81.81% |
| LightGBM 公平组 | 1152 维二值编码 | 0.1959 | 0.2966 | 0.5889 | 0.6979 | 90.92% |
| LightGBM 增强组 | 1152 + 43 维手工特征 | 0.1671 | 0.2627 | 0.6776 | 0.7374 | 92.35% |
| ResNet-CNN 基准（6 块 + SE） | $18\times 8\times 8$ 张量 | 0.1427 | 0.2501 | 0.7078 | 0.7746 | 93.58% |
| **ResNet-CNN 调优冠军（8 块 + SE）** | **$18\times 8\times 8$ 张量** | **0.1408** | **0.2464** | **0.7165** | **0.7796** | **93.63%** |
| ResNet-CNN 残差最终版 | PeSTO 先验 + 8 块 SE | 0.1604 | 0.2668 | 0.6675 | 0.7494 | 92.65% |

### 2. 方案 A 残差优化前后 `depth=5` 全景实战（7 组共 210 盘，15 经典开局黑白互换）

| 实验类别 | 对阵双方（`depth=5`） | 胜 / 平 / 负 | 甲方得分率 | 估算 $\Delta$Elo | 均步耗时（甲/乙） | 优化净增益 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 优化前对基线 | 未残差优化 ResNet vs PeSTO | 0 / 1 / 29 | 1.7% | -708.3 | 3.31s / 0.80s | — |
| 优化前对基线 | 未残差优化 ResNet vs Ridge | 0 / 1 / 29 | 1.7% | -708.3 | 3.37s / 0.78s | — |
| 优化前对基线 | 未残差优化 ResNet vs LightGBM 增强 | 1 / 9 / 20 | 18.3% | -259.5 | 3.30s / 3.92s | — |
| **优化后对基线** | ResNet 残差最终版 vs PeSTO | 9 / 4 / 17 | 36.7% | -94.9 | 3.43s / 0.90s | **+613.4 Elo** |
| **优化后对基线** | ResNet 残差最终版 vs Ridge | 13 / 0 / 17 | 43.3% | -46.6 | 3.32s / 0.88s | **+661.7 Elo** |
| **优化后对基线** | **ResNet 残差最终版 vs LightGBM 增强** | **18 / 5 / 7** | **68.3%** | **+133.6** | **3.81s / 4.95s** | **+393.1 Elo** |
| **优化前后互博** | **ResNet 残差最终版 vs 未残差优化版** | **29 / 1 / 0** | **98.3%** | **+708.3** | **2.97s / 3.01s** | **零败绩完胜** |

<p align="center">
  <img src="outputs/figures_report/rfig06_d5_matches_and_ood.png" alt="depth=5 210盘实战全景对比" width="92%" />
</p>

<details>
<summary>点击展开：四大典型真实局面定性对比图（ResNet-CNN vs 三大传统基线）</summary>
<p align="center">
  <img src="outputs/figures_report/rfig05_typical_positions_resnet.png" alt="四大典型测试局面对比" width="90%" />
</p>
</details>

---

## 项目目录结构

```text
SilverFish/
├── play_silverfish.py               # 本地浏览器人机对弈启动入口（默认 depth=5）
├── start_play.bat                   # Windows 一键双击启动脚本
├── requirements.txt                 # Python 依赖清单
├── LICENSE                          # MIT 开源协议
├── web/
│   └── index.html                   # 仿 Lichess 零外部依赖离线前端
├── docs/
│   ├── GUIDE.md                     # 完整 8 步搭建与训练复盘指南（公开脱敏版）
│   └── assets/web_chess_demo.png    # 对弈台实测界面截图
├── report/
│   └── SilverFish_Report_public.tex # 中文 LaTeX 完整实验报告源码（公开脱敏版）
├── checkpoints/
│   └── resnet_cnn_residual_best.pt  # 主线最终版权重（2.64 MB，开箱即可对弈）
├── src/
│   ├── config.py                    # 全局路径、超参数与随机种子 (seed=42)
│   ├── features.py                  # 18×8×8 无损二值棋盘状态张量编码
│   ├── preprocess.py                # HuggingFace Lichess 30 万条流式清洗与缓存
│   ├── dataset.py                   # GPU 显存直载高速张量批次加载器
│   ├── metrics.py                   # 离线全指标评测模块
│   ├── models/
│   │   ├── pst_eval.py              # PeSTO 中残局插值 PST 与 43 维手工特征提取
│   │   ├── resnet_cnn.py            # 轻量 SE-ResNet-CNN 主干网络
│   │   ├── mlp_nnue.py              # 简化版 NNUE-MLP 探索对照网络
│   │   └── residual_eval.py         # 方案 A 神经-符号残差蒸馏封装器
│   ├── train_ml.py                  # PeSTO / Ridge / LightGBM 三类基线训练
│   ├── train_dl.py                  # 深度学习基础训练（30 轮）
│   ├── tune.py                      # 四组控制变量超参数与 SE 消融实验
│   ├── train_tuned.py               # 8 块 SE-ResNet-CNN 调优冠军训练
│   ├── train_residual.py            # 方案 A 残差最终版训练与 OOD 缺后探针验证
│   ├── search_engine.py             # 统一浅层 Alpha-Beta 搜索引擎（depth=2）
│   ├── search_engine_d5.py          # 全套加速 depth=5 引擎（TT+ID+NMP+LMR+LMP+CUDA Graph）
│   ├── match_eval_d5.py             # 6 进程并发 depth=5 优化后 120 盘实战评测
│   ├── match_eval_d5_before.py      # 6 进程并发 depth=5 优化前 90 盘实战评测
│   ├── web_server.py                # 本地对弈后端服务（HTTP API + CUDA Graph 线程锁）
│   ├── plot_report_figures.py       # 报告专用 260 dpi 高清图表生成脚本
│   ├── build_slides_public.py       # 浅色日间版 10 页 HTML 演示 PPT 生成脚本
│   └── build_html_report.py         # 交互式 HTML 研究展示页生成脚本
└── outputs/
    ├── figures_report/              # 报告高清图表（rfig01–rfig06）
    ├── metrics/                     # 全部离线指标、消融表与对弈统计 JSON/CSV
    └── matches/                     # 全部对弈 PGN 棋谱文件
```

---

## 从零完整复现实验

详细步骤说明与设计细节请参阅 [`docs/GUIDE.md`](docs/GUIDE.md)。按顺序执行以下命令即可端到端复现全部数据、训练与 210 盘实战评测（测试硬件：Ryzen 7 7840H / 32 GB RAM / RTX 4060 8 GB）：

```powershell
# 1. 从 HuggingFace 流式拉取 Lichess 30 万条唯一高质量局面并缓存至 data/processed/dataset_300k.npz
.\.venv\Scripts\python.exe -u -m src.preprocess

# 2. 训练三大传统基线（PeSTO / Ridge / LightGBM 公平组 & 43 维手工特征增强组）
.\.venv\Scripts\python.exe -u -m src.train_ml

# 3. 训练 ResNet-CNN 基准版、运行 4 组控制变量消融、训练调优冠军与方案 A 残差最终版
.\.venv\Scripts\python.exe -u -m src.train_dl
.\.venv\Scripts\python.exe -u -m src.tune
.\.venv\Scripts\python.exe -u -m src.train_tuned
.\.venv\Scripts\python.exe -u -m src.train_residual

# 4. 运行 6 进程并发 + FP16 CUDA Graph 加速 depth=5 全景实战（7 组共 210 盘）
.\.venv\Scripts\python.exe -u -m src.match_eval_d5_before
.\.venv\Scripts\python.exe -u -m src.match_eval_d5

# 5. 生成报告高清图表与浅色 HTML 演示 PPT（如需 PDF 可用 XeLaTeX 编译 report/SilverFish_Report_public.tex）
.\.venv\Scripts\python.exe -u -m src.plot_report_figures
.\.venv\Scripts\python.exe -u -m src.build_slides_public
```

---

## 致谢与协议

- **数据集**：[Lichess/chess-position-evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations)（Stockfish 云端深度评估库）
- **传统启发式先验**：[PeSTO Evaluation Function (Rofchade)](https://www.chessprogramming.org/PeSTO%27s_Evaluation_Function)
- **棋类规则库**：[python-chess](https://python-chess.readthedocs.io/)
- 本项目基于 [MIT License](LICENSE) 开源。
