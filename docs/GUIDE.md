# SilverFish 项目实际搭建与训练执行指南（完整复盘版）

> 项目名称：**SilverFish —— 面向 Stockfish 深度评分的轻量级国际象棋局面评估网络蒸馏与实战研究**  
> 开源作者：hongliu114（SilverFish）  
> 学术定位：**面向输出结果的离线黑盒知识蒸馏（Response-based Black-box Knowledge Distillation / Surrogate Modeling）**  
> 最终报告叙事主线：**SE-ResNet-CNN**（从纯端到端蒸馏 → 四组消融调优 → 在线 OOD 送子盲区诊断 → 方案 A 神经-符号残差蒸馏 → `depth=5` 加速 210 盘全景实战 → 仿 Lichess 本地人机对弈台）

---

## 一、软硬件环境与项目初始化

1. **实际运行环境**：
   - CPU：AMD Ryzen 7 7840H（8 核 16 线程）
   - 内存：31.2 GB RAM
   - GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM）
   - Python 环境：`.venv`（Python 3.11.9）
   - 核心依赖：PyTorch `2.6.0+cu124`、LightGBM `4.7.0`、scikit-learn `1.9.1`、python-chess `1.11.2`、datasets `5.2.0`、matplotlib `3.11.2`
   - LaTeX 编译器：TeX Live 2024（`xelatex`）
2. **环境初始化命令**：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

---

## 二、实际搭建与训练全流程（按执行顺序）

### 步骤 1：流式数据清洗、特征编码与统一缓存（`src/preprocess.py`、`src/features.py`）
- **数据源**：HuggingFace 公开数据集 `Lichess/chess-position-evaluations`（20 个 Parquet 分片、总计约 42 GB）。采用列式流式读取，跳过庞大的走法文本列 `line`，仅拉取 `fen`、`depth`、`cp`、`mate` 四列。
- **清洗与去重策略**：
  - 将 FEN 规范为前 4 字段（布局/行棋方/易位权/过路兵），针对 MultiPV 多主变重复样本，按“搜索深度最大、当前行棋方得分最优”原则严格保留唯一第一主变（PV1），杜绝数据泄露。
  - 剔除 `depth < 20` 的浅层噪声样本与已将死终局（`mate == 0`），将必杀样本占比上限控制在 `8.0%`（`24,000 / 300,000`），必杀步数映射为保序极端值 `cp_eff = sign(m) * (10000 - 100 * min(|m|, 20))`。
  - 最终落盘 `300,000` 条唯一高质量局面（中位深度 `30 ply`、白方行棋 `52.07%`），全局固定 `seed = 42` 并按 `8:1:1` 划分为训练集（240k）/ 验证集（30k）/ 测试集（30k）。
- **输入编码与标签归一化**：
  - 棋盘编码：`18 × 8 × 8` `uint8` 无损二值张量（12 层棋子 + 1 层行棋方 + 4 层易位权 + 1 层过路兵）。工程校验中修复了 Lichess 原始 FEN 王已移动但易位字符残留的边界噪声（加入王/车初始格校验，通过 `1,000` 样本与 `python-chess` 逐比特 100% 一致性测试）。
  - 标签映射：`y = tanh(cp / 400) ∈ (-1, 1)`，在 `[-600, +600] cp` 关键胜负区保持近似线性高分辨率，同时平滑压缩极端必杀值。
  - 缓存输出：`data/processed/dataset_300k.npz`（343.73 MB），所有传统与深度学习模型严格共用同一份数据划分。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.preprocess
  ```

---

### 步骤 2：三大传统基线阶梯训练与离线评测（`src/models/pst_eval.py`、`src/train_ml.py`）
在同一 30,000 条测试集上依次构建三类递进的非深度学习基线：
1. **传统启发式（`PST_PeSTO`）**：PeSTO 子力价值 + 中/残局两套 `6 × 64` 位置价值表按剩余子力阶段（0–24）线性插值，零训练开销。结果：`RMSE = 0.4186`，`R² = 0.1814`，方向准确率 `77.74%`。
2. **线性回归（`Ridge_1152`）**：展平 1152 维输入，验证集网格搜索最优正则 `alpha = 1.0`。结果：`RMSE = 0.3557`，`R² = 0.4091`，方向准确率 `81.81%`。
3. **梯度提升树（`LightGBM`）**：基于直方图分桶与 Leaf-wise 生长（`num_leaves=63`，`learning_rate=0.06`，最大 `1500` 棵树 + 早停，样本/列子采样 `0.8/0.5`）：
   - **同维公平组（`LightGBM_1152`）**：纯 1152 维输入，`RMSE = 0.2966`，`R² = 0.5889`，方向准确率 `90.92%`。
   - **领域特征增强组（`LightGBM_Craft`）**：额外注入 43 维专家手工象棋特征（各子力差、双象、PeSTO 静态分、中心格控制、双王坐标、叠兵/推进兵等），`RMSE = 0.2627`，`R² = 0.6776`，方向准确率 `92.35%`。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.train_ml
  ```

---

### 步骤 3：深度学习主干搭建与 30 轮基础训练（`src/dataset.py`、`src/models/resnet_cnn.py`、`src/train_dl.py`）
- **显存直载加速（`src/dataset.py`）**：针对 Windows 下 PyTorch `DataLoader` 逐样本拷贝瓶颈，将约 276 MB 的 `uint8` 训练集整块预驻留 GPU 显存，每个 batch 原地转为 `float32`，30 轮训练仅需数分钟。
- **主线架构 `SE-ResNet-CNN`（`src/models/resnet_cnn.py`）**：
  - `3×3 Stem Conv (18 → 64) + BN + ReLU`
  - `L` 个残差卷积块（每块含两层 `3×3 Conv + BN` 与轻量 **SE-Block 通道注意力** `r=8`，为每层提供“全盘全局状态汇聚雷达”）
  - 评估头：`1×1 Conv (64 → 8)` → 展平 512 维 → Dropout → `FC 512 → 128 → 1` → `tanh`
  - 训练配置：`AdamW`、`batch_size=512`、梯度范数裁剪 `max_norm=2.0`、`CosineAnnealingLR` + 验证集早停。
- **前期探索对照**：同步实验了简化版 `NNUE-MLP`（`SCReLU`，`R²=0.6695`）；综合离线精度与棋盘二维空间归纳偏置，最终确立 **`ResNet-CNN` 作为唯一报告叙事主线**（6 块基准版 30 轮 `R² = 0.7078`，`RMSE = 0.2501`，方向准确率 `93.58%`）。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.train_dl
  ```

---

### 步骤 4：四组控制变量超参数优化与结构消融（`src/tune.py`、`src/train_tuned.py`）
围绕 `ResNet-CNN` 开展 4 组严格控制变量实验（结果落盘 `outputs/metrics/tuning_results.csv`）：
1. **组 1（网络容量，15 轮）**：`3块×48通`（201K, `R²=0.6772`）→ `6块×64通`（527K, `R²=0.6916`）→ **`8块×64通`（677K, `R²=0.6955`）**，稳健单调提升。
2. **组 2（SE-Block 消融，15 轮）**：移除 SE-Block 后参数量仅减少 `1.18%`（6,144 参数），但测试集 `R²` 骤降 **`4.60` 个百分点**（`0.6916 → 0.6456`），证明全局通道注意力是核心增益组件。
3. **组 3（正则化与损失函数，15 轮）**：标准正则（`wd=1e-4, d=0.05`）+ `MSE` 取得最优 `RMSE/R²`（`0.2569 / 0.6916`）；`Huber (SmoothL1)` 略微抬高 `RMSE`（`0.2644`），但将 `Spearman ρ` 提升至 `0.7610`。
4. **组 4（30 轮深层学习率精调，`src/train_tuned.py`）**：
   - `8块×64通` 配合过高学习率 `lr=1.5e-3` 初期震荡（`R²=0.7000`）；
   - 回退至稳健 **`lr=1.0e-3`** 后平滑收敛至全场最高离线精度：**`RMSE = 0.2464`，`R² = 0.7165`，`Spearman ρ = 0.7796`，方向准确率 `93.63%`**（权重保存至 `checkpoints/resnet_cnn_tuned_best.pt`）。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.tune
  .\.venv\Scripts\python.exe -u -m src.train_tuned
  ```

---

### 步骤 5：浅层实战暴露的 OOD 盲区诊断与方案 A 神经-符号残差升级（`src/models/residual_eval.py`、`src/train_residual.py`）
- **反直觉现象与定量归因**：
  - 将纯端到端 `ResNet_CNN_Tuned`（`R²=0.7165`）直接接入 `depth=2` Alpha-Beta 搜索（`src/search_engine.py`、`src/match_eval.py`），竟以 `0 胜 6 平 24 负` 败给 `PeSTO PST`。
  - 通过逐盘 PGN 审计、按剩余子数分层统计与受控“缺后探针”定位了三环因果链：Lichess 数据集中 28–32 子开局占比 `44.0%`，高水平人类开局几乎不白送大子，导致开局阶段子力差与真实评分相关性仅 **`+0.069`**（残局为 `+0.642`）；纯黑盒网络学到“开局一律输出近 0”的捷径，拿掉白方皇后仅输出 `-0.050`，被搜索树的 `arg max` 机制放大成主动送子。
- **方案 A：神经-符号残差蒸馏（`ResNet_CNN_Residual`）**：
  - 结构：`y_hat = tanh(clip(PeSTO_cp / 400, -6, 6) + alpha * f_theta(s))`，其中 `alpha = 2.5`（对应最大 `±1000 cp` 战术残差修正），损失中加入微小残差 L2 正则 `res_l2 = 5e-4`，诱导网络在 OOD 陌生送子局面温和回缩至 PeSTO 物理先验；在线搜索直接输出无饱和等效百分兵 `PeSTO_cp + 400 * delta`。
  - 效果：缺后极限探针从 `-0.050` 修复至 **`-0.980 (-915 cp)`**，`Game 1 9.Bf4 exf4` 从反向误判 `+0.143` 修复至 **`-0.396 (-168 cp)`**，离线保持 `R² = 0.6675`、方向准确率 `92.65%`（权重保存至 `checkpoints/resnet_cnn_residual_best.pt`）。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.train_residual
  ```

---

### 步骤 6：`depth=5` 全套加速引擎构建与 210 盘全景实战对抗（`src/search_engine_d5.py`、`src/match_eval_d5.py`、`src/match_eval_d5_before.py`）
- **六项联合加速手段**：
  1. 64 位 Bitboard + `np.unpackbits` 极速无损编码（与原编码逐比特一致）；
  2. 叶节点跳过非将军局面的全量终局着法生成；
  3. Zobrist 置换表（TT）跨步热表缓存 + 迭代加深（`1→5`）+ `±65 cp` 渴望窗口；
  4. 多级着法排序（TT 最佳着法 > MVV-LVA 吃子/升变 > 杀手启发 > 历史启发）；
  5. 空着裁剪（NMP, `R=2/3`）、主变搜索（PVS）、晚着缩减（LMR）与静默晚着剪枝（LMP）；
  6. **FP16 分桶 CUDA Graph 静态图重放**（消除 Windows WDDM 零散核发射开销，单批推理从 `10.10 ms` 降至 **`1.05 ms`，提速 `9.6×`，数值误差 `0.0`**），冷表 `depth=5` 单步从 `33.2s` 降至 `2.86s`（提速 `11.6×`），结合 6 进程并发运行。
- **7 组共 210 盘对称实战结果（15 经典开局 × 黑白互换 = 30 盘/组，`depth=5`）**：
  - **优化前对三大基线**：vs `PeSTO` `0-1-29 (-708.3 Elo)`、vs `Ridge` `0-1-29 (-708.3 Elo)`、vs `LightGBM_Craft` `1-9-20 (-259.5 Elo)`。
  - **优化后（残差最终版）对三大基线**：
    - vs `PeSTO`：`9-4-17 (-94.9 Elo)`，**净涨 `+613.4 Elo`**；
    - vs `Ridge`：`13-0-17 (-46.6 Elo)`，**净涨 `+661.7 Elo`**；
    - vs `LightGBM_Craft`：**`18-5-7 (+133.6 Elo)`，净涨 `+393.1 Elo`**，且均步耗时 `3.81s` 快于树模型 `4.95s`；
  - **优化后 vs 优化前直接对抗**：**`29-1-0`（得分率 `98.3%`，`+708.3 Elo`）**，零败绩完胜。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.match_eval_d5_before
  .\.venv\Scripts\python.exe -u -m src.match_eval_d5
  ```

---

### 步骤 7：高清图表重绘、纯黑 LaTeX PDF 报告、浅色 PPT 与交互 HTML 报告
1. **实心棋子典型局面与纯 ResNet 报告图表**（`src/evaluate_and_plot.py`、`src/plot_report_figures.py`）：
   - 精选 4 个 ResNet-CNN 显著优于三大基线的典型测试局面（开局微优、中局攻防、非显性战术、残局转换），使用高对比度实心填色棋子绘制 `outputs/figures_report/rfig05_typical_positions_resnet.png`；
   - 绘制左（优化前）右（优化后）下中（前后直接对抗）三面板 `depth=5` 实战全景图 `outputs/figures_report/rfig06_d5_matches_and_ood.png`。
2. **全黑文字版中文 LaTeX 实验报告 PDF**（`report/SilverFish_Report_public.tex` → PDF，21 页）：
   - 全文文字、标题、页眉页脚、目录、超链接与结论框严格纯黑，结构完整可直接 XeLaTeX 编译。
3. **浅色日间版 10 页讲解演示 PPT**（`src/build_slides_public.py` → `release_public/SilverFish_Slides_public.html`）：
   - 明亮浅色日间主题，仅保留极简翻页控制（无提词与全屏按钮），单文件离线可用。
4. **交互式研究展示页**（`src/build_html_report.py` → `SilverFish_Research_Report.html`）：含全部探索数据图表与零基础深度学习术语模块。
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m src.evaluate_and_plot
  .\.venv\Scripts\python.exe -u -m src.plot_report_figures
  .\.venv\Scripts\python.exe -u -m src.build_slides_public
  .\.venv\Scripts\python.exe -u -m src.build_html_report
  Push-Location report
  xelatex -interaction=nonstopmode SilverFish_Report_public.tex
  xelatex -interaction=nonstopmode SilverFish_Report_public.tex
  Pop-Location
  ```

---

### 步骤 8：仿 Lichess 本地浏览器人机对弈应用搭建与闭环测试（`play_silverfish.py`、`src/web_server.py`、`web/index.html`、`start_play.bat`）
- **架构与功能**：
  - 后端（`src/web_server.py`）：基于 Python 标准库 `ThreadingHTTPServer`，挂载唯一主线模型 **`ResNet-CNN 残差最终版`**（默认 `depth=5`，RTX 4060 FP16 CUDA Graph 加速，初始化 `~1.3s`，单步思考约 `0.6–2.5s`），提供 `/api/info`、`/api/evaluate`、`/api/validate_fen`、`/api/apply_move`、`/api/ai_move` 接口，并以线程锁确保 CUDA Graph 安全并发。
  - 前端（`web/index.html`）：零外部依赖离线 SPA，仿 Lichess 浅色日间交互，支持：
    - 初始局面开局（执白/执黑、实时评估条、合法着法圆点与吃子圆环、升变选择弹窗、着法表点击任意步回看/分叉）；
    - 自定义局面开局（直接输入/复制 FEN + 可视化 **摆棋编辑器**：棋子调色板、仅留双王/清空预设、行棋方与易位权）；
    - 悔棋（人机模式智能回退 2 步，自由控制回退 1 步）与自由控制模式（双边手动走棋 + 随时点击「让 AI 走当前步」）。
- **启动方式**：双击 `start_play.bat` 或运行 `.\.venv\Scripts\python.exe play_silverfish.py`，自动在浏览器打开 `http://127.0.0.1:8765`。

---

## 三、原始课程要求备忘
> 大作业要求是选择一个深度学习算法，完成一个具体实现案例。大作业不限制具体选题内容和选用的数据集，可自行选取一个深度学习算法实现，要求最终提交大作业报告和对应的讲解视频（5-10分钟即可，对着代码运行环境逐步介绍或制作ppt介绍均可）。大作业可分组完成，每组不超过3人，每组仅需提交一份报告+视频即可。大作业报告及讲解视频内容包括：实验内容及目标，数据集介绍，选用深度学习算法介绍，实验结果及分析，共五部分基本内容。大作业评分根据算法实现难度、内容充实性与完整性、视频质量与实验报告质量综合决定。如能够进行超参数优化并比较多种算法效力（可与非深度学习的机器学习算法比较，但主算法需要是深度学习算法）则可获得额外加分。
