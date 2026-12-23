"""生成 5–10 分钟课程讲解视频专用极简 16:9 HTML PPT 演示文件（纯 ResNet-CNN 叙事主线）。

特性：
  - 10 页精炼结构（约 7–8 分钟节奏），严格对应课程五部分要求，无文字堆砌
  - 单文件自包含（Base64 内嵌全部纯 ResNet 报告高清图表），离线双击即播
  - 键盘 ← / → / Space 切页，F 键全屏，N 键开关演讲者口播提词条（默认隐藏，录屏极简纯净），点击图表放大

输出路径:
    d:/Desktop/SilverFish/SilverFish_Slides.html

执行方式:
    python -u -m src.build_slides
"""

from __future__ import annotations

import base64
from pathlib import Path

from src.config import OUTPUTS_DIR, ROOT_DIR


def img_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_slides() -> Path:
    fdir = OUTPUTS_DIR / "figures_report"
    figs = {
        "rfig01": img_uri(fdir / "rfig01_dataset_distribution.png"),
        "rfig02": img_uri(fdir / "rfig02_resnet_training_curves.png"),
        "rfig03": img_uri(fdir / "rfig03_resnet_ablation_tuning.png"),
        "rfig04": img_uri(fdir / "rfig04_model_ladder_resnet.png"),
        "rfig05": img_uri(fdir / "rfig05_typical_positions_resnet.png"),
        "rfig06": img_uri(fdir / "rfig06_d5_matches_and_ood.png"),
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SilverFish 课程答辩演示 PPT（ResNet-CNN 国际象棋局面评估蒸馏）</title>
<style>
  :root {{
    --navy: #0f172a;
    --blue: #1d4ed8;
    --blue-soft: #eff6ff;
    --purple: #6d28d9;
    --purple-soft: #f5f3ff;
    --green: #047857;
    --green-soft: #ecfdf5;
    --red: #dc2626;
    --red-soft: #fef2f2;
    --slate: #475569;
    --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%;
    overflow: hidden;
    background: #e8eef5;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--navy);
  }}
  .stage {{
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
    position: relative;
  }}
  /* 16:9 响应式居中画布（清爽浅色日间主题） */
  .deck {{
    width: min(100vw, calc(100vh * 16 / 9));
    height: min(100vh, calc(100vw * 9 / 16));
    position: relative;
    background: #ffffff;
    box-shadow: 0 18px 50px rgba(15, 23, 42, 0.14);
    border: 1px solid #cbd5e1;
    overflow: hidden;
  }}
  .slide {{
    position: absolute; inset: 0;
    padding: 3.4% 4.5% 4.2%;
    display: none;
    flex-direction: column;
    background: #ffffff;
  }}
  .slide.active {{ display: flex; animation: fadeIn 0.22s ease; }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}

  /* 清爽浅色日间封面与致谢页 */
  .slide-hero {{
    background: linear-gradient(135deg, #ffffff 0%, #f0f7ff 55%, #eef2ff 100%);
    color: var(--navy);
    justify-content: center;
  }}

  /* 顶部栏 */
  .slide-header {{
    display: flex; align-items: baseline; justify-content: space-between;
    border-bottom: 2px solid var(--border);
    padding-bottom: 0.9%;
    margin-bottom: 2%;
  }}
  .slide-tag {{
    font-size: clamp(11px, 1.05vw, 15px);
    font-weight: 700;
    color: var(--blue);
    letter-spacing: 0.5px;
    background: var(--blue-soft);
    padding: 3px 12px;
    border-radius: 999px;
  }}
  .slide-title {{
    font-size: clamp(20px, 2.25vw, 34px);
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.3px;
  }}

  /* 内容网格 */
  .body {{ flex: 1; display: flex; flex-direction: column; justify-content: center; min-height: 0; }}
  .cols-2 {{ display: grid; grid-template-columns: 1fr 1.38fr; gap: 2.8%; height: 100%; align-items: center; min-height: 0; }}
  .cols-equal {{ display: grid; grid-template-columns: 1fr 1fr; gap: 2.6%; align-items: stretch; }}
  .cols-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.8%; }}
  .cols-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.5%; }}

  /* 精简卡片 */
  .card {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .card-blue {{ background: var(--blue-soft); border-color: #bfdbfe; }}
  .card-green {{ background: var(--green-soft); border-color: #a7f3d0; }}
  .card-purple {{ background: var(--purple-soft); border-color: #ddd6fe; }}
  .card-red {{ background: var(--red-soft); border-color: #fecaca; }}
  .card h3 {{
    font-size: clamp(14px, 1.3vw, 20px);
    margin-bottom: 8px;
    color: var(--navy);
  }}
  .card p, .card li {{
    font-size: clamp(12.5px, 1.08vw, 16.5px);
    line-height: 1.55;
    color: #334155;
  }}

  /* 要点列表 */
  ul.clean {{ list-style: none; display: flex; flex-direction: column; gap: 12px; }}
  ul.clean li {{
    font-size: clamp(13px, 1.15vw, 17.5px);
    line-height: 1.55;
    color: #1e293b;
    padding-left: 16px;
    position: relative;
  }}
  ul.clean li::before {{
    content: "";
    position: absolute; left: 0; top: 0.56em;
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--blue);
  }}
  .kpi-num {{
    font-size: clamp(24px, 2.7vw, 42px);
    font-weight: 900;
    line-height: 1.15;
    color: var(--blue);
  }}
  .kpi-lbl {{
    font-size: clamp(11.5px, 0.98vw, 14.5px);
    color: var(--slate);
    margin-top: 4px;
  }}

  /* 图表框 */
  .fig-wrap {{
    height: 100%;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 0;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 8px;
    border: 1px solid var(--border);
    cursor: zoom-in;
    background: #ffffff;
  }}
  .fig-switch {{
    margin-top: 8px;
    display: flex; gap: 8px;
  }}
  .pill-btn {{
    font-size: 12px; font-weight: 700;
    padding: 4px 12px; border-radius: 999px;
    border: 1px solid var(--border);
    background: #f8fafc; color: var(--slate);
    cursor: pointer;
  }}
  .pill-btn.active {{ background: var(--blue); color: #ffffff; border-color: var(--blue); }}

  /* 精简表格 */
  table.mini {{
    width: 100%; border-collapse: collapse;
    font-size: clamp(11.5px, 1.0vw, 15px);
  }}
  table.mini th, table.mini td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }}
  table.mini th {{ background: #f1f5f9; color: #334155; font-weight: 700; }}
  table.mini td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .hl-good {{ color: var(--green); font-weight: 800; }}
  .hl-bad {{ color: var(--red); font-weight: 800; }}

  /* 底部极简状态条 */
  .progress-bar {{
    position: absolute; left: 0; bottom: 0; height: 4px;
    background: var(--blue); transition: width 0.25s ease;
    z-index: 20;
  }}
  .footer-ctrl {{
    position: absolute; right: 18px; bottom: 10px;
    display: flex; align-items: center; gap: 10px;
    font-size: 12px; color: #94a3b8;
    z-index: 20; user-select: none;
  }}
  .slide-dark ~ .footer-ctrl {{ color: rgba(255,255,255,0.65); }}
  .ctrl-btn {{
    background: rgba(15, 23, 42, 0.08);
    border: none; border-radius: 6px;
    padding: 3px 9px; font-size: 12px;
    color: inherit; cursor: pointer;
  }}
  .ctrl-btn:hover {{ background: rgba(29, 78, 216, 0.18); color: var(--blue); }}

  /* 演讲者口播提词条（浅色日间样式，按 N 键开关，默认隐藏，录屏画面极简纯净） */
  .notes-bar {{
    display: none;
    position: absolute; left: 3%; right: 3%; bottom: 38px;
    background: rgba(248, 250, 252, 0.96);
    color: #0f172a;
    padding: 11px 18px;
    border-radius: 10px;
    font-size: 13.5px; line-height: 1.55;
    z-index: 30;
    border: 1px solid #cbd5e1;
    border-left: 4px solid var(--blue);
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.10);
  }}
  .notes-bar.show {{ display: block; }}

  /* 灯箱放大 */
  .lightbox {{
    display: none; position: fixed; inset: 0;
    background: rgba(241, 245, 249, 0.94);
    z-index: 999; align-items: center; justify-content: center;
    padding: 24px; cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 94vh; border-radius: 8px; background: #fff; box-shadow: 0 12px 40px rgba(15,23,42,0.18); }}
</style>
</head>
<body>
<div class="stage">
  <div class="deck" id="deck">

    <!-- Slide 1: 浅色日间封面 -->
    <section class="slide slide-hero active" data-note="【0:00–0:30】开场问好：大家好，今天汇报的项目是 SilverFish——用轻量级残差卷积神经网络 ResNet-CNN 蒸馏顶级国际象棋引擎 Stockfish 的局面评分，并打通到 depth=5 深度实战对弈的完整闭环。">
      <div style="max-width:88%;border-left:6px solid var(--blue);padding-left:32px;">
        <div style="display:inline-block;background:#dbeafe;color:#1d4ed8;padding:6px 16px;border-radius:999px;font-size:14px;font-weight:700;margin-bottom:20px;">
          人工智能技术课程大作业 · 讲解演示
        </div>
        <h1 style="font-size:clamp(30px,3.5vw,52px);line-height:1.24;font-weight:900;color:#0f172a;margin-bottom:16px;">
          面向 Stockfish 深度评分的轻量级<br />国际象棋局面评估网络蒸馏与实战
        </h1>
        <p style="font-size:clamp(15px,1.4vw,21px);color:#475569;margin-bottom:38px;">
          SE-ResNet-CNN 离线知识蒸馏 · 控制变量消融 · OOD 归因 · 神经-符号残差升级
        </p>
        <div style="display:flex;flex-wrap:wrap;gap:32px;font-size:15.5px;color:#1e293b;border-top:1px solid #cbd5e1;padding-top:20px;">
          <div><strong>项目：</strong>SilverFish</div>
          <div><strong>作者：</strong>hongliu114</div>
          <div><strong>环境：</strong>PyTorch 2.6 + RTX 4060</div>
          <div><strong>日期：</strong>2026 年 12 月</div>
        </div>
      </div>
    </section>

    <!-- Slide 2: 一、实验内容与目标 -->
    <section class="slide" data-note="【0:30–1:15】先讲为什么要做这件事：传统静态启发式虽然快但看不懂复杂战术，而 Stockfish 深算又极耗算力。所以我们用离线黑盒知识蒸馏，让 Stockfish 当老师、轻量 ResNet-CNN 当学生，看一眼棋盘直接预测深度评分。">
      <div class="slide-header">
        <div class="slide-title">一、实验内容及目标</div>
        <div class="slide-tag">1 / 5 · 研究背景与技术路线</div>
      </div>
      <div class="body" style="gap:20px;">
        <div class="cols-equal">
          <div class="card card-red">
            <h3>核心痛点：静态启发式 vs 深度搜索</h3>
            <p>• <strong>传统启发式（PeSTO PST）</strong>：极快，但仅靠人工子力与位置查表，难以理解复杂战术协同。</p>
            <p style="margin-top:8px;">• <strong>顶级引擎（Stockfish）</strong>：深度搜索评估精准，但单局面动辄耗时数百毫秒至数秒。</p>
          </div>
          <div class="card card-blue">
            <h3>学术定位：离线黑盒知识蒸馏</h3>
            <p>• <strong>教师（Teacher）</strong>：Stockfish 深度搜索（中位 30 ply）给出的连续 centipawn 软标签。</p>
            <p style="margin-top:8px;">• <strong>学生（Student）</strong>：轻量级 <strong>SE-ResNet-CNN</strong>，在<strong>单次前向推理</strong>中逼近教师棋感。</p>
          </div>
        </div>
        <div class="cols-4" style="margin-top:6px;">
          <div class="card" style="text-align:center;">
            <div style="font-weight:800;color:var(--blue);font-size:15px;margin-bottom:6px;">① 数据与编码</div>
            <p style="font-size:13px;">30 万高质量唯一局面<br />18×8×8 空间张量</p>
          </div>
          <div class="card" style="text-align:center;">
            <div style="font-weight:800;color:var(--blue);font-size:15px;margin-bottom:6px;">② 建模与消融</div>
            <p style="font-size:13px;">SE-ResNet-CNN 主干<br />4 组严格控制变量调优</p>
          </div>
          <div class="card" style="text-align:center;">
            <div style="font-weight:800;color:var(--blue);font-size:15px;margin-bottom:6px;">③ 阶梯对比</div>
            <p style="font-size:13px;">对比 PeSTO / Ridge<br />与 43 维特征 LightGBM</p>
          </div>
          <div class="card card-purple" style="text-align:center;">
            <div style="font-weight:800;color:var(--purple);font-size:15px;margin-bottom:6px;">④ 实战闭环</div>
            <p style="font-size:13px;">OOD 归因 → 残差升级<br />depth=5 加速 210 盘验证</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 3: 二、数据集介绍 -->
    <section class="slide" data-note="【1:15–2:15】数据来自 HuggingFace 的 Lichess 云分析库。重点强调两点：一是 MultiPV 去重防泄露并严控深度≥20、必杀≤8%；二是用 tanh(cp/400) 把极端分值平滑压缩到 (-1,1)，并用 18×8×8 二值平面无损编码棋盘。">
      <div class="slide-header">
        <div class="slide-title">二、数据集构建与 18×8×8 空间编码</div>
        <div class="slide-tag">2 / 5 · 数据工程</div>
      </div>
      <div class="body">
        <div class="cols-2">
          <div style="display:flex;flex-direction:column;gap:14px;">
            <ul class="clean">
              <li><strong>高质量流式清洗</strong>：采集 <code>Lichess</code> 云分析库 <strong>300,000</strong> 条唯一局面，按最大深度最优主变（PV1）严格去重，固定 <code>seed=42</code> 按 <strong>8:1:1</strong> 划分（240k / 30k / 30k）。</li>
              <li><strong>高可信度与均衡性</strong>：最低深度 <code>20 ply</code>（中位 <strong>30 ply</strong>）；必杀占比控为 <strong>8.0%</strong>；白方行棋 <code>52.1%</code>，全覆盖残/中/开局。</li>
              <li><strong>平滑标签归一化</strong>：采用 <code>y = tanh(cp / 400) ∈ (-1, 1)</code>，聚焦 ±600 cp 胜负关键区，避免极端值梯度爆炸。</li>
              <li><strong>18×8×8 二值张量</strong>：12 棋子平面 + 1 行棋方 + 4 易位权 + 1 过路兵，通过 1,000 样本逐比特一致性校验。</li>
            </ul>
          </div>
          <div class="fig-wrap">
            <img src="{figs['rfig01']}" alt="数据集统计分布" onclick="zoom(this.src)" />
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 4: 三、选用深度学习算法 -->
    <section class="slide" data-note="【2:15–3:15】这是本项目的核心深度学习架构。国际象棋是天然的 8×8 二维网格，所以主干选用 8 块残差卷积；但纯 3×3 卷积缺乏全盘统计视野，因此在每块嵌入轻量 SE-Block 全局通道注意力。下方虚线是我们针对实战盲区升级的神经-符号残差先验分支。">
      <div class="slide-header">
        <div class="slide-title">三、核心算法：SE-ResNet-CNN 与神经-符号残差蒸馏</div>
        <div class="slide-tag">3 / 5 · 算法架构</div>
      </div>
      <div class="body" style="gap:18px;">
        <!-- 简洁矢量 SVG 架构图 -->
        <div class="card" style="padding:18px 20px;background:#ffffff;">
          <svg viewBox="0 0 1080 235" style="width:100%;height:auto;display:block;">
            <defs>
              <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f172a" />
              </marker>
              <marker id="arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857" />
              </marker>
            </defs>
            <!-- 节点 -->
            <rect x="12" y="34" width="136" height="72" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2.2"/>
            <text x="80" y="64" text-anchor="middle" font-size="16" font-weight="800" fill="#0f172a">棋盘张量</text>
            <text x="80" y="88" text-anchor="middle" font-size="13" fill="#475569">(18, 8, 8)</text>

            <rect x="190" y="34" width="152" height="72" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2.2"/>
            <text x="266" y="62" text-anchor="middle" font-size="16" font-weight="800" fill="#0f172a">Stem 卷积</text>
            <text x="266" y="86" text-anchor="middle" font-size="12.5" fill="#475569">3×3, 64ch + BN + ReLU</text>

            <rect x="384" y="24" width="224" height="92" rx="10" fill="#f5f3ff" stroke="#6d28d9" stroke-width="2.5"/>
            <text x="496" y="54" text-anchor="middle" font-size="16.5" font-weight="800" fill="#5b21b6">× 8 SE-ResBlock</text>
            <text x="496" y="78" text-anchor="middle" font-size="12.5" fill="#475569">2×(Conv3×3 + BN) + Shortcut</text>
            <text x="496" y="99" text-anchor="middle" font-size="12.5" font-weight="700" fill="#6d28d9">+ 全局通道注意力 SE (r=8)</text>

            <rect x="650" y="34" width="166" height="72" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2.2"/>
            <text x="733" y="62" text-anchor="middle" font-size="16" font-weight="800" fill="#0f172a">评估头 Head</text>
            <text x="733" y="86" text-anchor="middle" font-size="12.5" fill="#475569">1×1→8ch, FC 512→128→1</text>

            <circle cx="888" cy="70" r="20" fill="#ffffff" stroke="#0f172a" stroke-width="2.4"/>
            <text x="888" y="77" text-anchor="middle" font-size="22" font-weight="900" fill="#0f172a">+</text>

            <rect x="944" y="34" width="124" height="72" rx="10" fill="#fef2f2" stroke="#dc2626" stroke-width="2.2"/>
            <text x="1006" y="64" text-anchor="middle" font-size="16" font-weight="800" fill="#991b1b">最终输出</text>
            <text x="1006" y="88" text-anchor="middle" font-size="13" fill="#475569">ŷ = tanh(·)</text>

            <!-- 底部先验支路 -->
            <rect x="275" y="154" width="445" height="64" rx="10" fill="#ecfdf5" stroke="#047857" stroke-width="2.2" stroke-dasharray="6,4"/>
            <text x="497" y="182" text-anchor="middle" font-size="15.5" font-weight="800" fill="#065f46">方案 A 物理先验支路：PeSTO 中残局插值 PST</text>
            <text x="497" y="204" text-anchor="middle" font-size="12.5" fill="#047857">p(s) = clip(PeSTO_cp / 400, -6, 6) · 兜底 OOD 子力安全下限</text>

            <!-- 箭头 -->
            <line x1="148" y1="70" x2="188" y2="70" stroke="#0f172a" stroke-width="2.2" marker-end="url(#arr)"/>
            <line x1="342" y1="70" x2="382" y2="70" stroke="#0f172a" stroke-width="2.2" marker-end="url(#arr)"/>
            <line x1="608" y1="70" x2="648" y2="70" stroke="#0f172a" stroke-width="2.2" marker-end="url(#arr)"/>
            <line x1="816" y1="70" x2="866" y2="70" stroke="#0f172a" stroke-width="2.2" marker-end="url(#arr)"/>
            <text x="841" y="58" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">α·f_θ(s)</text>
            <line x1="908" y1="70" x2="942" y2="70" stroke="#0f172a" stroke-width="2.2" marker-end="url(#arr)"/>

            <path d="M 80 106 L 80 186 L 273 186" fill="none" stroke="#047857" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrg)"/>
            <path d="M 720 186 L 888 186 L 888 92" fill="none" stroke="#047857" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrg)"/>
            <text x="908" y="142" font-size="12.5" font-weight="700" fill="#047857">p(s)</text>
          </svg>
        </div>

        <div class="cols-3">
          <div class="card card-blue">
            <h3>空间归纳偏置（67.7 万参数）</h3>
            <p>8 个 3×3 残差块使感受野完整覆盖 8×8 全盘，残差跳跃连接防止深层梯度退化。</p>
          </div>
          <div class="card card-purple">
            <h3>SE-Block 全局通道雷达</h3>
            <p>全局平均池化实时汇聚全盘子力与攻守态势，每块仅增 ~1K 参数即大幅提效。</p>
          </div>
          <div class="card card-green">
            <h3>神经-符号残差蒸馏（方案 A）</h3>
            <p><code>score = PeSTO + 400·α·f_θ(s)</code>，配温和残差 L2 约束，兼具高棋感与零送子底线。</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 5: 四、超参数优化与消融 -->
    <section class="slide" data-note="【3:15–4:15】我们围绕 ResNet-CNN 做了四组严格控制变量实验。全场最亮眼的发现是图 b：SE-Block 只增加 1.18% 参数，就让决定系数 R² 暴涨 4.6 个百分点！此外 8 块容量优于 3/6 块，学习率 1e-3 比 1.5e-3 更稳健，MSE 优 RMSE 而 Huber 优排序。">
      <div class="slide-header">
        <div class="slide-title">四、ResNet-CNN 四组控制变量调优与结构消融</div>
        <div class="slide-tag">4 / 5 · 超参数优化</div>
      </div>
      <div class="body">
        <div class="cols-2">
          <div style="display:flex;flex-direction:column;gap:14px;">
            <div class="card card-red">
              <div class="kpi-num" style="color:var(--red);">+4.60% R²</div>
              <div class="kpi-lbl"><strong>SE-Block 决定性消融收益</strong>：仅增 6,144 参数 (+1.18%)，Test RMSE 骤降 0.0185（0.2754 → 0.2569）</div>
            </div>
            <ul class="clean">
              <li><strong>容量扩展</strong>：3块×48通 → 6块×64通 → <strong>8块×64通</strong>，RMSE 单调下降；201K 极轻量版已追平 43 维手工特征 LightGBM。</li>
              <li><strong>正则与损失权衡</strong>：MSE 获得更优 RMSE/R²；Huber (SmoothL1) 压低 MAE 并提升 Spearman 排序至 <code>0.7610</code>。</li>
              <li><strong>30 轮学习率精调</strong>：8 块深层网络在 <code>lr=1.5e-3</code> 前期震荡（R²=0.700），回调至 <strong><code>lr=1.0e-3 + Cosine</code></strong> 刷新全场最佳 <strong>R²=0.7165</strong>。</li>
            </ul>
          </div>
          <div class="fig-wrap">
            <img src="{figs['rfig03']}" alt="ResNet四组控制变量实验" onclick="zoom(this.src)" />
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 6: 五、离线评测（1）全阶梯对比 -->
    <section class="slide" data-note="【4:15–5:00】看离线 3 万测试集的最终成绩单：从 PeSTO 启发式的 R² 0.181，到 Ridge 0.409，到 LightGBM 公平组 0.589、手工特征增强组 0.678，我们的 ResNet-CNN 调优冠军不用任何手工特征直接突破 0.7165，方向准确率高达 93.63%。">
      <div class="slide-header">
        <div class="slide-title">五、实验结果（1）：离线全阶梯对比全面夺冠</div>
        <div class="slide-tag">5 / 5 · 离线定量评测</div>
      </div>
      <div class="body">
        <div class="cols-2">
          <div style="display:flex;flex-direction:column;gap:14px;">
            <div class="cols-equal" style="gap:12px;">
              <div class="card card-blue">
                <div class="kpi-num">0.7165</div>
                <div class="kpi-lbl">全场最高决定系数 R²<br />(超越 43 维手工 LightGBM +3.9%)</div>
              </div>
              <div class="card card-green">
                <div class="kpi-num" style="color:var(--green);">93.63%</div>
                <div class="kpi-lbl">明显优势方向准确率<br />(|cp|&gt;100，RMSE=0.2464)</div>
              </div>
            </div>
            <table class="mini">
              <thead><tr><th>模型阶梯</th><th class="num">RMSE ↓</th><th class="num">R² ↑</th><th class="num">方向率 ↑</th></tr></thead>
              <tbody>
                <tr><td>PeSTO 传统启发式</td><td class="num">0.4186</td><td class="num">0.1814</td><td class="num">77.7%</td></tr>
                <tr><td>Ridge 回归 (1152维)</td><td class="num">0.3557</td><td class="num">0.4091</td><td class="num">81.8%</td></tr>
                <tr><td>LightGBM 公平组 (1152维)</td><td class="num">0.2966</td><td class="num">0.5889</td><td class="num">90.9%</td></tr>
                <tr><td>LightGBM 增强 (+43手工)</td><td class="num">0.2627</td><td class="num">0.6776</td><td class="num">92.4%</td></tr>
                <tr style="background:#eff6ff;"><td><strong>ResNet-CNN 调优冠军</strong></td><td class="num hl-good">0.2464</td><td class="num hl-good">0.7165</td><td class="num hl-good">93.6%</td></tr>
                <tr><td>ResNet-CNN 残差最终版</td><td class="num">0.2668</td><td class="num">0.6675</td><td class="num">92.7%</td></tr>
              </tbody>
            </table>
          </div>
          <div class="fig-wrap">
            <img id="slide6-img" src="{figs['rfig04']}" alt="全模型阶梯对比" onclick="zoom(this.src)" />
            <div class="fig-switch">
              <button class="pill-btn active" onclick="switchS6('ladder', this)">全模型阶梯对比</button>
              <button class="pill-btn" onclick="switchS6('curve', this)">30 轮收敛曲线</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 7: 五、离线评测（2）典型局面剖析 -->
    <section class="slide" data-note="【5:00–5:45】看四个真实测试局面的直观对比：从开局、中局攻防、非显性战术到残局转换，三大传统基线在复杂战术下频频看反方向，而我们的 ResNet-CNN 调优与残差版全部精准贴近 Stockfish 真值，场景 2 误差甚至只有 0.020！">
      <div class="slide-header">
        <div class="slide-title">五、实验结果（2）：四大典型真实局面定性剖析</div>
        <div class="slide-tag">5 / 5 · 主线显著胜出案例</div>
      </div>
      <div class="body">
        <div class="cols-2">
          <div style="display:flex;flex-direction:column;gap:14px;">
            <ul class="clean">
              <li><strong>场景 1（开局微优，真值 -0.369）</strong>：三大传统基线全部误判白优（+0.18 ~ +0.23），唯独 <strong>ResNet 调优（-0.247）与残差版（-0.114）</strong> 判对黑方先手。</li>
              <li><strong>场景 2（中局攻防，真值 +0.794）</strong>：PeSTO (-0.583) 与 Ridge (-0.219) 被表面兵数误导看反，<strong>ResNet 调优（+0.814，误差仅 0.020）</strong> 与残差版（+0.861）精准命中。</li>
              <li><strong>场景 3（非显性战术，真值 +0.830）</strong>：子力近均等但黑后受困，基线全失明；<strong>ResNet 调优（+0.907）与残差版（+0.750）</strong> 敏锐识破空间杀机。</li>
              <li><strong>场景 4（残局转换，真值 +0.886）</strong>：PeSTO (-0.666) 与 LightGBM (-0.049) 失效，<strong>ResNet 残差版（+0.834，误差 0.052）</strong> 准确锚定胜势。</li>
            </ul>
          </div>
          <div class="fig-wrap">
            <img src="{figs['rfig05']}" alt="四大典型测试局面对比" onclick="zoom(this.src)" />
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 8: 五、在线实战（1）OOD 发现与归因 -->
    <section class="slide" data-note="【5:45–6:45】接下来是整个研究最精彩的转折点！离线第一的纯端到端 ResNet 装进 depth=2 引擎跟 PeSTO 下 30 盘，竟然 0 胜 6 平 24 负！查棋谱发现它开局连续白送双象。我们一做探针立刻水落石出：Lichess 开局数据里没人白送大子，子力相关性只有 0.069，把白后删掉网络竟还判均势！">
      <div class="slide-header">
        <div class="slide-title">五、实验结果（3）：实战遇挫与 OOD 分布偏移深度归因</div>
        <div class="slide-tag">5 / 5 · 问题发现与诊断</div>
      </div>
      <div class="body" style="gap:18px;">
        <div class="cols-equal">
          <div class="card card-red">
            <h3>反直觉现象：离线第一却实战 0 胜 6 平 24 负</h3>
            <ul class="clean" style="margin-top:8px;gap:8px;">
              <li><strong>数据盲区</strong>：Lichess 28–32 子开局占 <strong>44%</strong>，极少白送大子，子力差与评分相关性仅 <strong>+0.069</strong>（残局为 +0.642）。</li>
              <li><strong>捷径失明</strong>：纯黑盒网络学到“像 30 子开局就打接近 0”，忽略缺失大子。</li>
              <li><strong>搜索放大</strong>：Alpha-Beta 的 <code>argmax</code> 专门挑出网络误打高分的送子漏洞（如第 1 盘连送双象）。</li>
            </ul>
          </div>
          <div class="card">
            <h3>受控“缺子探针”量化验证（改进前 vs 方案 A 残差版）</h3>
            <table class="mini" style="margin-top:10px;">
              <thead>
                <tr><th>受控探针局面</th><th class="num">PeSTO 先验</th><th class="num">未残差 ResNet</th><th class="num">残差最终版</th></tr>
              </thead>
              <tbody>
                <tr><td>Game 1 均势 (9.Bf4 前)</td><td class="num">-44 cp</td><td class="num">+0.189</td><td class="num">+0.198</td></tr>
                <tr><td>Game 1 正常易位 9.O-O</td><td class="num">-25 cp</td><td class="num">+0.019</td><td class="num">+0.011</td></tr>
                <tr style="background:#fef2f2;"><td><strong>9.Bf4 exf4 (白少一象)</strong></td><td class="num">-388 cp</td><td class="num hl-bad">+0.143 (误判)</td><td class="num hl-good">-0.396 (修复)</td></tr>
                <tr style="background:#ecfdf5;"><td><strong>初始开局拿掉白方皇后</strong></td><td class="num">-996 cp</td><td class="num hl-bad">-0.050 (失明)</td><td class="num hl-good">-0.980 (-915cp)</td></tr>
              </tbody>
            </table>
            <p style="margin-top:12px;font-size:13.5px;color:var(--green);font-weight:700;">
              → 方案 A 神经-符号残差蒸馏一举彻底修复 OOD 子力失明！
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 9: 五、在线实战（2）depth=5 加速与优化前后全景对比 -->
    <section class="slide" data-note="【6:45–7:55】把搜索深化到 depth=5（靠 CUDA Graph FP16 提速 9.6 倍与全套剪枝），看优化前后 210 盘严格对称对比！左上优化前对三大基线满屏红 bar 全败，右上优化后全线飙升 +393 到 +662 Elo、18 胜 5 平 7 负反杀 LightGBM 且更快；最下方优化后对优化前直接 29 胜 1 平 0 负暴涨 708 Elo！">
      <div class="slide-header">
        <div class="slide-title">五、实验结果（4）：depth=5 优化前后全景实战对比（210 盘）</div>
        <div class="slide-tag">5 / 5 · 深度实战闭环</div>
      </div>
      <div class="body" style="gap:10px;">
        <div class="card card-purple" style="padding:8px 14px;font-size:13px;">
          <strong>depth=5 联合加速引擎：</strong> Bitboard 编码 + Zobrist 置换表 + 迭代加深/渴望窗口 + NMP/LMR/LMP + <strong>FP16 CUDA Graph (9.6×)</strong> + 6 进程并发（均步 ~3.3s）
        </div>
        <div class="cols-2" style="flex:1;min-height:0;grid-template-columns:0.86fr 1.52fr;">
          <div style="display:flex;flex-direction:column;gap:10px;">
            <div class="card card-green" style="padding:12px 14px;">
              <div class="kpi-num" style="color:var(--green);font-size:clamp(22px,2.2vw,34px);">29 胜 1 平 0 负</div>
              <div class="kpi-lbl">优化后 vs 优化前直接对弈：<strong>98.3% (+708.3 Elo)</strong></div>
            </div>
            <ul class="clean" style="gap:8px;">
              <li><strong>vs LightGBM 增强 (+393 Elo)</strong>：从 <code>1-9-20</code> 彻底翻盘至 <strong><code>18-5-7 (+134 Elo)</code></strong>，且均步 3.81s 快于树模型 4.95s。</li>
              <li><strong>vs Ridge 回归 (+662 Elo)</strong>：由 <code>0-1-29</code> 跃升至 <strong><code>13-0-17 (-47 Elo)</code></strong>。</li>
              <li><strong>vs PeSTO 启发式 (+613 Elo)</strong>：由 <code>0-1-29</code> 跃升至 <strong><code>9-4-17 (-95 Elo)</code></strong>。</li>
            </ul>
          </div>
          <div class="fig-wrap">
            <img src="{figs['rfig06']}" alt="depth=5 优化前后210盘全景实战对比" onclick="zoom(this.src)" />
          </div>
        </div>
      </div>
    </section>

    <!-- Slide 10: 浅色日间总结与展望 -->
    <section class="slide slide-hero" data-note="【7:55–8:30】最后用四句话总结本项目：端到端 SE-ResNet 离线夺冠、SE 注意力消融极具含金量、实战定位 OOD 分布偏移并靠神经-符号残差蒸馏在 depth=5 实现 +708 Elo 逆转。谢谢老师和同学聆听！">
      <div style="display:flex;flex-direction:column;height:100%;justify-content:center;gap:22px;">
        <div>
          <div style="font-size:13.5px;color:var(--blue);font-weight:800;letter-spacing:1.2px;margin-bottom:6px;">SUMMARY &amp; OUTLOOK</div>
          <h2 style="font-size:clamp(26px,3vw,42px);font-weight:900;color:#0f172a;">总结与未来展望</h2>
        </div>
        <div class="cols-2" style="height:auto;gap:20px;align-items:stretch;">
          <div class="card card-blue" style="padding:20px 24px;">
            <h3 style="color:var(--blue);font-size:18px;margin-bottom:12px;">核心研究贡献</h3>
            <ul style="list-style:none;display:flex;flex-direction:column;gap:10px;font-size:15px;line-height:1.55;color:#1e293b;">
              <li>① <strong>离线夺冠</strong>：8 块 SE-ResNet-CNN 零手工特征达 <strong>R²=0.7165 / 93.63%</strong> 方向准确率。</li>
              <li>② <strong>消融洞见</strong>：SE-Block 仅 +1.18% 参数即带来 <strong>+4.60% R²</strong> 决定性增益。</li>
              <li>③ <strong>实战闭环</strong>：精准定位开局 OOD 盲区，提出残差蒸馏在 depth=5 以 <strong>29-1-0 (+708 Elo)</strong> 完胜未优化版、<strong>18-5-7 (+134 Elo)</strong> 击败 LightGBM。</li>
              <li>④ <strong>工程加速</strong>：CUDA Graph FP16 单批提速 <strong>9.6×</strong>，完成 210 盘 depth=5 高效实测。</li>
            </ul>
          </div>
          <div class="card" style="background:#ffffff;padding:20px 24px;display:flex;flex-direction:column;justify-content:space-between;">
            <div>
              <h3 style="color:var(--green);font-size:18px;margin-bottom:12px;">后续改进方向</h3>
              <ul style="list-style:none;display:flex;flex-direction:column;gap:10px;font-size:15px;line-height:1.55;color:#334155;">
                <li>• 引入<strong>静止搜索（Quiescence Search）</strong>消除吃子水平线效应。</li>
                <li>• 混入 Stockfish 标注的 <strong>OOD 随机扰动样本</strong>从源头增强鲁棒性。</li>
                <li>• C++ / TensorRT 部署，向 <strong>depth ≥ 8</strong> 实时人机对弈演进。</li>
              </ul>
            </div>
            <div style="border-top:1px solid #cbd5e1;padding-top:14px;font-size:19px;font-weight:800;color:#0f172a;">
              感谢聆听 · 敬请各位老师批评指正！
            </div>
          </div>
        </div>
      </div>
    </section>

    <div class="progress-bar" id="progress-bar"></div>
    <div class="footer-ctrl" id="footer-ctrl">
      <button class="ctrl-btn" onclick="prevSlide()" title="上一页 (←)">◀</button>
      <span id="page-ind">1 / 10</span>
      <button class="ctrl-btn" onclick="nextSlide()" title="下一页 (→ / Space)">▶</button>
    </div>
  </div>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt="放大预览" />
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const progress = document.getElementById('progress-bar');
  const pageInd = document.getElementById('page-ind');
  const footerCtrl = document.getElementById('footer-ctrl');
  let cur = 0;

  const s6Imgs = {{
    ladder: "{figs['rfig04']}",
    curve: "{figs['rfig02']}"
  }};

  function switchS6(key, btn) {{
    document.getElementById('slide6-img').src = s6Imgs[key];
    btn.parentElement.querySelectorAll('.pill-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  }}

  function render() {{
    slides.forEach((s, i) => s.classList.toggle('active', i === cur));
    progress.style.width = ((cur + 1) / slides.length * 100) + '%';
    pageInd.textContent = (cur + 1) + ' / ' + slides.length;
    footerCtrl.style.color = '#64748b';
  }}

  function nextSlide() {{ if (cur < slides.length - 1) {{ cur++; render(); }} }}
  function prevSlide() {{ if (cur > 0) {{ cur--; render(); }} }}
  function zoom(src) {{
    document.getElementById('lb-img').src = src;
    document.getElementById('lightbox').classList.add('open');
  }}

  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); nextSlide(); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevSlide(); }}
    else if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
  }});

  render();
</script>
</body>
</html>
"""

    out_path = ROOT_DIR / "release_public" / "SilverFish_Slides_public.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[完成] 极简 16:9 HTML 演示 PPT 已生成: {out_path} ({out_path.stat().st_size / 1024**2:.2f} MB)", flush=True)
    return out_path


if __name__ == "__main__":
    build_slides()
