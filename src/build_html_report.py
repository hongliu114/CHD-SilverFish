"""生成自包含、交互式、包含全部高清图表与全部绘图原始数据的 HTML 研究成果报告。

输出路径:
    d:/Desktop/SilverFish/SilverFish_Research_Report.html

执行方式:
    python -u -m src.build_html_report
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from src.config import FIGURES_DIR, MATCHES_DIR, METRICS_DIR, ROOT_DIR


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def img_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fmt_pct(val: float, digits: int = 2) -> str:
    return f"{val * 100:.{digits}f}%"


def build_html_report() -> Path:
    env_info = load_json(METRICS_DIR / "env_info.json")
    ds_stats = load_json(METRICS_DIR / "dataset_stats.json")
    all_models = load_json(METRICS_DIR / "all_models_summary.json")
    hist_base = load_json(METRICS_DIR / "dl_training_history.json")
    hist_tuned = load_json(METRICS_DIR / "dl_tuned_history.json")
    tuning_rows = load_json(METRICS_DIR / "tuning_results.json")
    typical_pos = load_json(METRICS_DIR / "typical_positions.json")
    matches = load_json(METRICS_DIR / "match_results.json")

    res_metrics_path = METRICS_DIR / "dl_residual_metrics.json"
    res_hist_path = METRICS_DIR / "dl_residual_history.json"
    res_matches_path = METRICS_DIR / "match_results_residual.json"
    res_probe_path = METRICS_DIR / "ood_probe_residual.json"
    d5_matches_path = METRICS_DIR / "match_results_d5.json"
    d5_before_path = METRICS_DIR / "match_results_d5_before.json"

    res_metrics = load_json(res_metrics_path) if res_metrics_path.exists() else []
    res_hist = load_json(res_hist_path) if res_hist_path.exists() else {}
    res_matches = load_json(res_matches_path) if res_matches_path.exists() else []
    res_probes = load_json(res_probe_path) if res_probe_path.exists() else []
    d5_before = load_json(d5_before_path) if d5_before_path.exists() else []
    d5_after = load_json(d5_matches_path) if d5_matches_path.exists() else []
    d5_matches = d5_before + d5_after

    # 整理全部图表 Base64 Data URI（单文件离线可用，零断图风险）
    fig_files = {
        "fig01": FIGURES_DIR / "fig01_dataset_distribution.png",
        "fig02": FIGURES_DIR / "fig02_dl_training_curves.png",
        "fig03": FIGURES_DIR / "fig03_hyperparam_tuning.png",
        "fig04": FIGURES_DIR / "fig04_model_ladder_comparison.png",
        "fig05": FIGURES_DIR / "fig05_typical_positions.png",
        "fig06": FIGURES_DIR / "fig06_match_results.png",
        "fig07": FIGURES_DIR / "fig07_residual_upgrade.png",
        "fig08": ROOT_DIR / "outputs" / "figures_report" / "rfig06_d5_matches_and_ood.png",
    }
    figs_uri = {k: img_to_data_uri(p) for k, p in fig_files.items() if p.exists()}

    # 提取关键冠军指标
    resnet_best = next(r for r in all_models if r["model"] == "ResNet_CNN_Tuned")
    nnue_best = next(r for r in all_models if r["model"] == "NNUE_MLP_Tuned")
    pst_row = next(r for r in all_models if r["model"] == "PST_PeSTO")
    lgbm_craft = next(r for r in all_models if r["model"] == "LightGBM_Craft")

    # 读取第 1 盘代表性 PGN（展示 OOD 案例）
    sample_pgn = ""
    pgn_path = MATCHES_DIR / "match_resnet_vs_pst.pgn"
    if pgn_path.exists():
        sample_pgn = "\n".join(pgn_path.read_text(encoding="utf-8").splitlines()[:18])

    # 1. 全模型指标表格 HTML
    model_rows_html = []
    for r in all_models:
        is_champ = r["model"] in ("ResNet_CNN_Tuned", "NNUE_MLP_Tuned")
        row_cls = ' class="highlight-row"' if is_champ else ""
        params_str = f"{r['params']:,}" if "params" in r and r["params"] else "—"
        gpu_tps = f"{r['gpu_pos_per_sec']:,.0f}" if r.get("gpu_pos_per_sec") else "—"
        model_rows_html.append(
            f"<tr{row_cls}>"
            f"<td><strong>{html.escape(r['display_name'])}</strong></td>"
            f"<td><span class='badge badge-{html.escape(r['category'])}'>{html.escape(r['category'])}</span></td>"
            f"<td>{html.escape(r['feature_desc'])}</td>"
            f"<td class='num'>{params_str}</td>"
            f"<td class='num'>{r['mae_tanh']:.4f}</td>"
            f"<td class='num'><strong>{r['rmse_tanh']:.4f}</strong></td>"
            f"<td class='num'><strong>{r['r2_tanh']:.4f}</strong></td>"
            f"<td class='num'>{r['spearman_rho']:.4f}</td>"
            f"<td class='num'>{r['mae_cp_clipped']:.2f}</td>"
            f"<td class='num'>{r['rmse_cp_clipped']:.2f}</td>"
            f"<td class='num'><strong>{fmt_pct(r['sign_acc_100cp'])}</strong></td>"
            f"<td class='num'>{r['cpu_ms_per_pos']:.4f}</td>"
            f"<td class='num'>{gpu_tps}</td>"
            f"</tr>"
        )

    # 2. 超参调优表格 HTML
    tuning_rows_html = []
    for t in tuning_rows:
        reused_tag = f" <span class='muted'>(复用 {t['reused_from']})</span>" if t.get("reused_from") else ""
        tuning_rows_html.append(
            f"<tr data-group='{html.escape(t['group'])}'>"
            f"<td>{html.escape(t['group_cn'])}</td>"
            f"<td><strong>{html.escape(t['variant_label'])}</strong>{reused_tag}</td>"
            f"<td>{html.escape(t['arch'])}</td>"
            f"<td class='num'>{t['params']:,}</td>"
            f"<td class='num'>{t['lr']}</td>"
            f"<td class='num'>{t['weight_decay']}</td>"
            f"<td>{html.escape(t['scheduler'])} / {html.escape(t['loss'])}</td>"
            f"<td class='num'>{t['best_val_rmse']:.5f}</td>"
            f"<td class='num'><strong>{t['rmse_tanh']:.5f}</strong></td>"
            f"<td class='num'>{t['mae_tanh']:.5f}</td>"
            f"<td class='num'><strong>{t['r2_tanh']:.4f}</strong></td>"
            f"<td class='num'>{t['spearman_rho']:.4f}</td>"
            f"<td class='num'>{fmt_pct(t['sign_acc_100cp'])}</td>"
            f"</tr>"
        )

    # 3. 逐轮训练日志表 HTML（4 个模型）
    all_histories = {
        "NNUE-MLP 基准 (SCReLU, 512)": hist_base.get("NNUE_MLP", []),
        "NNUE-MLP 调优版 (LeakyReLU, 1024)": hist_tuned.get("NNUE_MLP_Tuned", []),
        "ResNet-CNN 基准 (6块×64通+SE)": hist_base.get("ResNet_CNN", []),
        "ResNet-CNN 调优版 (8块×64通+SE)": hist_tuned.get("ResNet_CNN_Tuned", []),
    }
    history_tabs_html = []
    for idx_h, (h_name, h_list) in enumerate(all_histories.items()):
        rows = []
        for ep in h_list:
            rows.append(
                f"<tr>"
                f"<td class='num'>{ep['epoch']}</td>"
                f"<td class='num'>{ep['train_loss']:.5f}</td>"
                f"<td class='num'>{ep['val_mse']:.5f}</td>"
                f"<td class='num'><strong>{ep['val_rmse']:.5f}</strong></td>"
                f"<td class='num'>{ep['val_mae']:.5f}</td>"
                f"<td class='num'>{ep['lr']:.2e}</td>"
                f"<td class='num'>{ep['epoch_time_s']:.2f}s</td>"
                f"</tr>"
            )
        open_attr = " open" if idx_h == 3 else ""
        history_tabs_html.append(
            f"<details class='data-accordion'{open_attr}>"
            f"<summary>展开查看绘图原始数据：{html.escape(h_name)}（共 {len(h_list)} 轮）</summary>"
            f"<div class='table-wrap'><table class='compact-table'>"
            f"<thead><tr><th>Epoch</th><th>Train MSE Loss</th><th>Val MSE</th><th>Val RMSE</th><th>Val MAE</th><th>Learning Rate</th><th>单轮耗时</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
        )

    # 4. 典型局面原始预测数据表 HTML
    typical_rows_html = []
    for tp in typical_pos:
        py = tp["predictions_y"]
        pcp = tp["predictions_cp"]
        typical_rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(tp['scene'])}</strong><br><code class='fen-code'>{html.escape(tp['fen'])}</code></td>"
            f"<td class='num'>{tp['depth']}</td>"
            f"<td class='num'><strong>{tp['true_y']:+.3f}</strong><br><span class='muted'>({tp['true_cp']:+.0f} cp)</span></td>"
            f"<td class='num'><strong>{py['ResNet-CNN 调优版']:+.3f}</strong><br><span class='muted'>({pcp['ResNet-CNN 调优版']:+.0f} cp)</span></td>"
            f"<td class='num'>{py['NNUE-MLP 调优版']:+.3f}<br><span class='muted'>({pcp['NNUE-MLP 调优版']:+.0f} cp)</span></td>"
            f"<td class='num'>{py['LightGBM 增强组']:+.3f}<br><span class='muted'>({pcp['LightGBM 增强组']:+.0f} cp)</span></td>"
            f"<td class='num'>{py['Ridge 回归']:+.3f}<br><span class='muted'>({pcp['Ridge 回归']:+.0f} cp)</span></td>"
            f"<td class='num'>{py['PeSTO 传统启发式']:+.3f}<br><span class='muted'>({pcp['PeSTO 传统启发式']:+.0f} cp)</span></td>"
            f"</tr>"
        )

    # 5. 对弈汇总与 90 盘逐盘明细 HTML
    match_summary_html = []
    match_detail_accordions = []
    for m in matches:
        match_summary_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(m['player_a'])}</strong> vs <strong>{html.escape(m['player_b'])}</strong></td>"
            f"<td class='num'>{m['depth']}</td>"
            f"<td class='num'>{m['games']}</td>"
            f"<td class='num'>{m['wins_a']}</td>"
            f"<td class='num'>{m['draws']}</td>"
            f"<td class='num'>{m['losses_a']}</td>"
            f"<td class='num'><strong>{fmt_pct(m['score_rate_a'], 1)}</strong></td>"
            f"<td class='num'>{m['est_elo_diff_a_minus_b']:+.1f}</td>"
            f"<td class='num'>{m['avg_plies']}</td>"
            f"<td class='num'>{m['elapsed_s']}s</td>"
            f"</tr>"
        )
        g_rows = []
        for g in m.get("game_logs", []):
            g_rows.append(
                f"<tr>"
                f"<td class='num'>{g['round']}</td>"
                f"<td>{html.escape(g['opening'])}</td>"
                f"<td>{html.escape(g['white'])}</td>"
                f"<td>{html.escape(g['black'])}</td>"
                f"<td class='num'><strong>{html.escape(g['result'])}</strong></td>"
                f"<td>{html.escape(g['reason'])}</td>"
                f"<td class='num'>{g['plies']}</td>"
                f"<td class='num'>{g['white_avg_nodes']} / {g['black_avg_nodes']}</td>"
                f"<td class='num'>{g['white_avg_ms']} / {g['black_avg_ms']}</td>"
                f"</tr>"
            )
        match_detail_accordions.append(
            f"<details class='data-accordion'>"
            f"<summary>展开查看 30 盘逐局记录：{html.escape(m['player_a'])} vs {html.escape(m['player_b'])}</summary>"
            f"<div class='table-wrap'><table class='compact-table'>"
            f"<thead><tr><th>轮次</th><th>经典开局</th><th>执白</th><th>执黑</th><th>赛果</th><th>终局原因</th><th>半回合数</th><th>均节点(白/黑)</th><th>均耗时ms(白/黑)</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table></div></details>"
        )

    # 6. 方案 A 残差蒸馏：训练日志、对弈汇总、210 盘逐局明细与 OOD 探针对比 HTML
    res_match_summary_html = []
    res_match_detail_accordions = []
    for m in res_matches:
        score_color = "var(--emerald)" if m["score_rate_a"] >= 0.5 else "var(--rose)"
        res_match_summary_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(m['player_a'])}</strong> vs <strong>{html.escape(m['player_b'])}</strong></td>"
            f"<td class='num'>{m['depth']}</td>"
            f"<td class='num'>{m['games']}</td>"
            f"<td class='num'>{m['wins_a']}</td>"
            f"<td class='num'>{m['draws']}</td>"
            f"<td class='num'>{m['losses_a']}</td>"
            f"<td class='num'><strong style='color:{score_color};'>{fmt_pct(m['score_rate_a'], 1)}</strong></td>"
            f"<td class='num'><strong style='color:{score_color};'>{m['est_elo_diff_a_minus_b']:+.1f}</strong></td>"
            f"<td class='num'>{m['avg_plies']}</td>"
            f"<td class='num'>{m['elapsed_s']}s</td>"
            f"</tr>"
        )
        g_rows = []
        for g in m.get("game_logs", []):
            g_rows.append(
                f"<tr>"
                f"<td class='num'>{g['round']}</td>"
                f"<td>{html.escape(g['opening'])}</td>"
                f"<td>{html.escape(g['white'])}</td>"
                f"<td>{html.escape(g['black'])}</td>"
                f"<td class='num'><strong>{html.escape(g['result'])}</strong></td>"
                f"<td>{html.escape(g['reason'])}</td>"
                f"<td class='num'>{g['plies']}</td>"
                f"<td class='num'>{g['white_avg_nodes']} / {g['black_avg_nodes']}</td>"
                f"<td class='num'>{g['white_avg_ms']} / {g['black_avg_ms']}</td>"
                f"</tr>"
            )
        res_match_detail_accordions.append(
            f"<details class='data-accordion'>"
            f"<summary>展开查看 30 盘逐局记录：{html.escape(m['player_a'])} vs {html.escape(m['player_b'])}</summary>"
            f"<div class='table-wrap'><table class='compact-table'>"
            f"<thead><tr><th>轮次</th><th>经典开局</th><th>执白</th><th>执黑</th><th>赛果</th><th>终局原因</th><th>半回合数</th><th>均节点(白/黑)</th><th>均耗时ms(白/黑)</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table></div></details>"
        )

    res_hist_accordions = []
    for r_key, r_title in [
        ("NNUE_MLP_Residual", "NNUE-MLP 残差蒸馏版 (PeSTO+LeakyReLU)"),
        ("ResNet_CNN_Residual", "ResNet-CNN 残差蒸馏版 (PeSTO+8块SE)"),
    ]:
        h_list = res_hist.get(r_key, [])
        if not h_list:
            continue
        rows = [
            f"<tr><td class='num'>{ep['epoch']}</td><td class='num'>{ep['train_loss']:.5f}</td>"
            f"<td class='num'>{ep['val_mse']:.5f}</td><td class='num'><strong>{ep['val_rmse']:.5f}</strong></td>"
            f"<td class='num'>{ep['val_mae']:.5f}</td><td class='num'>{ep['lr']:.2e}</td>"
            f"<td class='num'>{ep['epoch_time_s']:.2f}s</td></tr>"
            for ep in h_list
        ]
        res_hist_accordions.append(
            f"<details class='data-accordion'>"
            f"<summary>展开查看方案 A 训练曲线原始数据：{html.escape(r_title)}（共 {len(h_list)} 轮）</summary>"
            f"<div class='table-wrap'><table class='compact-table'>"
            f"<thead><tr><th>Epoch</th><th>Train Loss</th><th>Val MSE</th><th>Val RMSE</th><th>Val MAE</th><th>Learning Rate</th><th>单轮耗时</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
        )

    res_probe_rows_html = []
    old_probe_lookup = {
        "Game1 均势局面 (9.Bf4 前)": ("+0.189", "+0.061"),
        "Game1 9.Bf4 exf4 (白净少一象)": ("+0.143 (严重误判)", "-0.028 (失明)"),
        "Game1 9.O-O (正常短易位)": ("+0.019", "+0.015"),
        "极限探针：初始开局少白后": ("-0.050 (失明)", "-0.011 (失明)"),
    }
    for pr in res_probes:
        old_r, old_n = old_probe_lookup.get(pr["case"], ("—", "—"))
        hl = " class='highlight-row'" if ("少一象" in pr["case"] or "少白后" in pr["case"]) else ""
        res_probe_rows_html.append(
            f"<tr{hl}>"
            f"<td><strong>{html.escape(pr['case'])}</strong></td>"
            f"<td class='num'>{pr['pst_cp']:+.1f} cp</td>"
            f"<td class='num' style='color:var(--rose);'>{old_r}</td>"
            f"<td class='num' style='color:var(--emerald);'><strong>{pr['ResNet_Res_y']:+.3f} ({pr['ResNet_Res_cp']:+.0f} cp)</strong></td>"
            f"<td class='num' style='color:var(--rose);'>{old_n}</td>"
            f"<td class='num' style='color:var(--emerald);'><strong>{pr['NNUE_Res_y']:+.3f} ({pr['NNUE_Res_cp']:+.0f} cp)</strong></td>"
            f"</tr>"
        )

    # 6.5 depth=5 全套加速 120 盘实战汇总与逐局明细 HTML
    d5_summary_html = []
    d5_detail_accordions = []
    for m in d5_matches:
        score_color = "var(--emerald)" if m["score_rate_a"] >= 0.5 else "var(--rose)"
        d5_summary_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(m['player_a'])}</strong> vs <strong>{html.escape(m['player_b'])}</strong></td>"
            f"<td class='num'>{m['depth']}</td>"
            f"<td class='num'>{m['games']}</td>"
            f"<td class='num'>{m['wins_a']}</td>"
            f"<td class='num'>{m['draws']}</td>"
            f"<td class='num'>{m['losses_a']}</td>"
            f"<td class='num'><strong style='color:{score_color};'>{fmt_pct(m['score_rate_a'], 1)}</strong></td>"
            f"<td class='num'><strong style='color:{score_color};'>{m['est_elo_diff_a_minus_b']:+.1f}</strong></td>"
            f"<td class='num'>{m['avg_plies']}</td>"
            f"<td class='num'>{m.get('avg_a_ms_per_move', '—')} / {m.get('avg_b_ms_per_move', '—')} ms</td>"
            f"<td class='num'>{m['elapsed_s']}s</td>"
            f"</tr>"
        )
        g_rows = [
            f"<tr><td class='num'>{g['round']}</td><td>{html.escape(g['opening'])}</td>"
            f"<td>{html.escape(g['white'])}</td><td>{html.escape(g['black'])}</td>"
            f"<td class='num'><strong>{html.escape(g['result'])}</strong></td>"
            f"<td>{html.escape(g['reason'])}</td><td class='num'>{g['plies']}</td>"
            f"<td class='num'>{g['white_avg_nodes']} / {g['black_avg_nodes']}</td>"
            f"<td class='num'>{g['white_avg_ms']} / {g['black_avg_ms']}</td></tr>"
            for g in m.get("game_logs", [])
        ]
        d5_detail_accordions.append(
            f"<details class='data-accordion'>"
            f"<summary>展开查看 depth=5 30 盘逐局记录：{html.escape(m['player_a'])} vs {html.escape(m['player_b'])}</summary>"
            f"<div class='table-wrap'><table class='compact-table'>"
            f"<thead><tr><th>轮次</th><th>经典开局</th><th>执白</th><th>执黑</th><th>赛果</th><th>终局原因</th><th>半回合</th><th>均节点(白/黑)</th><th>均耗时ms(白/黑)</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table></div></details>"
        )

    # 7. 打包全部原始绘图 JSON（供页面内查看与一键下载）
    bundled_data = {
        "env_info": {k: v for k, v in env_info.items() if k != "hf_samples"},
        "dataset_stats": ds_stats,
        "all_models_summary": [{k: v for k, v in r.items() if k != "model_config"} for r in all_models],
        "dl_training_histories": all_histories,
        "dl_residual_histories": res_hist,
        "tuning_results": [{k: v for k, v in r.items() if k != "model_config"} for r in tuning_rows],
        "typical_positions": typical_pos,
        "match_results_end2end": matches,
        "match_results_residual_d2": res_matches,
        "match_results_residual_d5": d5_matches,
        "ood_probe_residual": res_probes,
        "ood_probe_diagnostics": {
            "dataset_piece_bucket_stats": [
                {"piece_range": "2-10 子 (残局)", "test_n": 5072, "mean_y": 0.460, "std_y": 0.620, "corr_mat_y": 0.642, "pct_mat_ge_200": 60.4},
                {"piece_range": "11-20 子 (中残局)", "test_n": 4992, "mean_y": 0.122, "std_y": 0.624, "corr_mat_y": 0.401, "pct_mat_ge_200": 34.0},
                {"piece_range": "21-27 子 (中局)", "test_n": 6733, "mean_y": 0.071, "std_y": 0.449, "corr_mat_y": 0.130, "pct_mat_ge_200": 23.5},
                {"piece_range": "28-32 子 (开局/早中局)", "test_n": 13200, "mean_y": 0.057, "std_y": 0.199, "corr_mat_y": 0.069, "pct_mat_ge_200": 6.5},
            ],
            "controlled_probes": [
                {"case": "Game1 均势局面 (9.Bf4 前)", "resnet_y": 0.1890, "nnue_y": 0.0609, "pst_cp": -44.0},
                {"case": "Game1 9.Bf4?? 送象后", "resnet_y": 0.2177, "nnue_y": 0.0272, "pst_cp": -48.0},
                {"case": "Game1 9.Bf4 exf4 白净少一象", "resnet_y": 0.1427, "nnue_y": -0.0282, "pst_cp": -387.5},
                {"case": "Game1 9.O-O 正常短易位", "resnet_y": 0.0190, "nnue_y": 0.0146, "pst_cp": -25.0},
                {"case": "极限探针：标准开局拿掉白方皇后 (净少一后)", "resnet_y": -0.0498, "nnue_y": -0.0109, "pst_cp": -996.3},
            ],
        },
    }
    bundled_json_str = json.dumps(bundled_data, indent=2, ensure_ascii=False)
    # 防止 JSON 字符串在 <script> 标签中意外闭合
    safe_script_json = bundled_json_str.replace("</", "<\\/")

    cp_pcts = ds_stats["non_mate_cp_percentiles"]

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SilverFish 研究成果报告：面向 Stockfish 评分的轻量级国际象棋局面评估网络蒸馏与对比</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --primary: #1d4ed8;
    --primary-light: #eff6ff;
    --emerald: #059669;
    --emerald-light: #ecfdf5;
    --amber: #d97706;
    --amber-light: #fffbeb;
    --rose: #dc2626;
    --rose-light: #fef2f2;
    --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.65;
  }}
  .layout {{
    display: grid;
    grid-template-columns: 260px minmax(0, 1fr);
    min-height: 100vh;
  }}
  /* 侧边目录导航 */
  .sidebar {{
    position: sticky;
    top: 0;
    height: 100vh;
    overflow-y: auto;
    background: #0f172a;
    color: #e2e8f0;
    padding: 24px 18px;
    border-right: 1px solid #1e293b;
  }}
  .brand {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.5px;
    color: #ffffff;
    margin-bottom: 4px;
  }}
  .brand-sub {{
    font-size: 12px;
    color: #94a3b8;
    margin-bottom: 22px;
    line-height: 1.45;
  }}
  .nav-title {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #64748b;
    margin: 16px 0 8px 8px;
  }}
  .nav-list {{
    list-style: none;
    padding: 0;
    margin: 0;
  }}
  .nav-list a {{
    display: block;
    padding: 8px 10px;
    border-radius: 8px;
    color: #cbd5e1;
    text-decoration: none;
    font-size: 13.5px;
    transition: all 0.15s ease;
    margin-bottom: 2px;
  }}
  .nav-list a:hover {{
    background: #1e293b;
    color: #ffffff;
  }}
  .sidebar-meta {{
    margin-top: 24px;
    padding-top: 16px;
    border-top: 1px solid #1e293b;
    font-size: 12px;
    color: #94a3b8;
  }}
  .sidebar-meta div {{ margin-bottom: 6px; }}

  /* 主内容区 */
  .main {{
    padding: 32px 44px 72px;
    max-width: 1340px;
    width: 100%;
    margin: 0 auto;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    border-radius: 18px;
    padding: 36px 40px;
    box-shadow: var(--shadow);
    margin-bottom: 28px;
  }}
  .hero-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    margin-bottom: 12px;
  }}
  .hero h1 {{
    margin: 0 0 10px;
    font-size: 28px;
    line-height: 1.3;
  }}
  .hero p {{
    margin: 0;
    color: #dbeafe;
    font-size: 15px;
    max-width: 920px;
  }}

  /* KPI 卡片 */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 28px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }}
  .kpi-label {{
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  .kpi-value {{
    font-size: 26px;
    font-weight: 800;
    color: var(--primary);
    line-height: 1.2;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: #64748b;
    margin-top: 6px;
  }}

  /* 章节卡片 */
  .section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 26px;
    box-shadow: var(--shadow);
  }}
  .section h2 {{
    margin: 0 0 14px;
    font-size: 21px;
    color: var(--text);
    border-left: 4px solid var(--primary);
    padding-left: 12px;
  }}
  .section h3 {{
    margin: 22px 0 10px;
    font-size: 16px;
    color: #1e293b;
  }}
  .lead {{
    color: var(--muted);
    font-size: 14.5px;
    margin-top: 0;
  }}

  /* 提示与发现框 */
  .callout {{
    border-radius: 12px;
    padding: 16px 20px;
    margin: 16px 0;
    border-left: 4px solid var(--primary);
    background: var(--primary-light);
    font-size: 14px;
  }}
  .callout-emerald {{
    border-left-color: var(--emerald);
    background: var(--emerald-light);
  }}
  .callout-amber {{
    border-left-color: var(--amber);
    background: var(--amber-light);
  }}
  .callout-rose {{
    border-left-color: var(--rose);
    background: var(--rose-light);
  }}

  /* 分模块技术名词通俗导读卡片 */
  .glossary-box {{
    background: #f8fafc;
    border: 1px dashed #94a3b8;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 14px 0 18px;
  }}
  .glossary-box summary {{
    cursor: pointer;
    font-weight: 700;
    font-size: 14px;
    color: #0f766e;
    list-style: none;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .glossary-box summary::before {{
    content: "📘";
    font-size: 15px;
  }}
  .glossary-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px 16px;
    margin-top: 12px;
  }}
  .term-item {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #0d9488;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    line-height: 1.55;
  }}
  .term-item strong {{
    display: block;
    color: #0f172a;
    margin-bottom: 3px;
    font-size: 13.4px;
  }}
  .term-item span {{
    color: #475569;
  }}

  /* 双列网格 */
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin: 14px 0;
  }}
  .mini-card {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .mini-card h4 {{
    margin: 0 0 8px;
    font-size: 15px;
    color: var(--primary);
  }}

  /* 图表容器 */
  .figure-box {{
    margin: 18px 0;
    text-align: center;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
  }}
  .figure-box img {{
    max-width: 100%;
    height: auto;
    border-radius: 8px;
    cursor: zoom-in;
    transition: transform 0.15s ease;
  }}
  .figure-box img:hover {{ transform: scale(1.005); }}
  .figure-caption {{
    font-size: 13px;
    color: var(--muted);
    margin-top: 8px;
  }}

  /* 表格 */
  .table-wrap {{
    overflow-x: auto;
    margin: 14px 0;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.2px;
    background: #ffffff;
  }}
  th, td {{
    padding: 10px 12px;
    border-bottom: 1px solid #eef2f7;
    text-align: left;
    white-space: nowrap;
  }}
  thead th {{
    background: #f1f5f9;
    color: #334155;
    font-weight: 700;
    position: sticky;
    top: 0;
  }}
  th.sortable {{ cursor: pointer; user-select: none; }}
  th.sortable:hover {{ background: #e2e8f0; }}
  tbody tr:hover {{ background: #f8fafc; }}
  tr.highlight-row {{ background: #eff6ff; }}
  tr.highlight-row:hover {{ background: #dbeafe; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .compact-table th, .compact-table td {{ padding: 7px 10px; font-size: 12.5px; }}
  .muted {{ color: #64748b; font-size: 12px; }}
  .fen-code {{
    display: inline-block;
    margin-top: 4px;
    font-family: Consolas, monospace;
    font-size: 11px;
    color: #334155;
    background: #f1f5f9;
    padding: 2px 6px;
    border-radius: 4px;
    white-space: normal;
    word-break: break-all;
    max-width: 310px;
  }}

  /* 标签 */
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .badge-深度学习 {{ background: #dbeafe; color: #1d4ed8; }}
  .badge-神经-符号残差蒸馏 {{ background: #ede9fe; color: #6d28d9; }}
  .badge-树模型, .badge-树模型\+特征工程 {{ background: #ffedd5; color: #c2410c; }}
  .badge-线性模型 {{ background: #e0f2fe; color: #0369a1; }}
  .badge-传统启发式 {{ background: #f1f5f9; color: #475569; }}

  /* 筛选按钮与折叠区 */
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 12px 0;
  }}
  .btn {{
    border: 1px solid var(--border);
    background: #ffffff;
    color: #334155;
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ background: #f1f5f9; }}
  .btn.active {{
    background: var(--primary);
    color: #ffffff;
    border-color: var(--primary);
  }}
  .data-accordion {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin: 10px 0;
    background: #fcfdff;
  }}
  .data-accordion summary {{
    cursor: pointer;
    font-weight: 700;
    font-size: 13.8px;
    color: #1e3a8a;
  }}
  pre.code-block {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 16px;
    border-radius: 10px;
    overflow-x: auto;
    font-size: 12.2px;
    line-height: 1.5;
    max-height: 420px;
  }}

  /* 灯箱放大 */
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.88);
    z-index: 9999;
    align-items: center;
    justify-content: center;
    padding: 28px;
    cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{
    max-width: 96vw;
    max-height: 94vh;
    border-radius: 10px;
    background: #ffffff;
    box-shadow: 0 12px 48px rgba(0,0,0,0.45);
  }}

  @media (max-width: 1080px) {{
    .layout {{ grid-template-columns: 1fr; }}
    .sidebar {{ position: static; height: auto; }}
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .two-col, .glossary-grid {{ grid-template-columns: 1fr; }}
    .main {{ padding: 20px; }}
  }}
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand">SilverFish</div>
    <div class="brand-sub">面向 Stockfish 评分的轻量级国际象棋局面评估网络蒸馏与对比研究</div>
    <div class="nav-title">报告目录</div>
    <ul class="nav-list">
      <li><a href="#overview">0. 研究总览与核心指标</a></li>
      <li><a href="#dataset">1. 数据集构建与分布统计</a></li>
      <li><a href="#dl-models">2. 双主线深网与收敛曲线</a></li>
      <li><a href="#tuning">3. 四组超参数控制变量实验</a></li>
      <li><a href="#ladder">4. 全八级模型阶梯与 Pareto 分析</a></li>
      <li><a href="#positions">5. 典型测试局面可视化对比</a></li>
      <li><a href="#matches">6. 端到端对弈与 OOD 归因</a></li>
      <li><a href="#residual-upgrade">7. 方案 A 残差升级与 210 盘实战</a></li>
      <li><a href="#conclusion">8. 主算法推荐与原始数据下载</a></li>
    </ul>
    <div class="sidebar-meta">
      <div><strong>GPU</strong>: {html.escape(str(env_info.get('gpu_name', 'RTX 4060')))}</div>
      <div><strong>框架</strong>: PyTorch {html.escape(str(env_info.get('torch', '')))}</div>
      <div><strong>样本</strong>: {ds_stats['total_samples']:,} 唯一局面 (8:1:1)</div>
      <div><strong>随机种子</strong>: seed = {ds_stats['seed']}</div>
      <div><strong>图表</strong>: 内嵌 7 张 220dpi 高清图</div>
    </div>
  </aside>

  <main class="main">
    <header class="hero" id="overview">
      <div class="hero-tag">离线黑盒知识蒸馏 (Response-based KD / Surrogate Modeling) · 完整研究成果交互报告</div>
      <h1>SilverFish：面向 Stockfish 深度评估的轻量级国际象棋局面评估网络蒸馏与对比</h1>
      <p>
        以 Lichess 云分析库中 Stockfish 深度搜索（中位深度 {ds_stats['depth_median']:.0f} ply）给出的连续 centipawn 评分为教师软标签，
        在严格同数据划分（240k / 30k / 30k）与同输入维度（18×8×8 = 1152 维）下，系统对比了传统棋类启发式（PeSTO PST）、
        线性模型（Ridge）、梯度提升树（LightGBM 公平组 & 43 维手工特征增强组）与双深度学习主线（ResNet-CNN & NNUE-MLP），
        并完成 4 组超参数控制变量消融与 90 盘浅层 Alpha-Beta 实战对弈诊断。
      </p>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">全模型最高拟合解释度 (Test R²)</div>
        <div class="kpi-value">{resnet_best['r2_tanh']:.4f}</div>
        <div class="kpi-sub">ResNet-CNN 调优版 (8块×64通+SE)，RMSE = {resnet_best['rmse_tanh']:.4f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">优势方向判断准确率 (|cp| &gt; 100)</div>
        <div class="kpi-value" style="color:var(--emerald);">{fmt_pct(resnet_best['sign_acc_100cp'])}</div>
        <div class="kpi-sub">较传统 PeSTO 启发式 ({fmt_pct(pst_row['sign_acc_100cp'])}) 提升 +{(resnet_best['sign_acc_100cp']-pst_row['sign_acc_100cp'])*100:.2f}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">轻量高速 Pareto 冠军 (NNUE-MLP 调优版)</div>
        <div class="kpi-value" style="color:var(--emerald);">{nnue_best['cpu_ms_per_pos']:.3f} ms</div>
        <div class="kpi-sub">R² = {nnue_best['r2_tanh']:.4f} | MAE = {nnue_best['mae_cp_clipped']:.1f} cp | GPU {nnue_best['gpu_pos_per_sec']/1e6:.2f}M pos/s</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">SE-Block 消融增益 / 实战 OOD 诊断</div>
        <div class="kpi-value" style="color:var(--amber);">+4.60% R²</div>
        <div class="kpi-sub">SE-Block 仅 +1.2% 参数带来决定性跃升；90 盘对弈定位 OOD 分布偏移</div>
      </div>
    </section>

    <details class="glossary-box" open style="margin-bottom:26px;">
      <summary>导读：快速理解本项目核心术语（零深度学习基础也能看懂）</summary>
      <div class="glossary-grid">
        <div class="term-item">
          <strong>知识蒸馏 / 代理建模（Knowledge Distillation）</strong>
          <span>把算得极深但很耗时的世界冠军引擎 Stockfish 当作“老师”，让小巧快速的神经网络当“学生”，学习模仿老师的打分，做到“看一眼棋盘就给出近似深算的评估”。</span>
        </div>
        <div class="term-item">
          <strong>Centipawn（百分兵，简称 cp）</strong>
          <span>国际象棋引擎通用打分单位，<code>100 cp</code> 约等于多赢 1 个兵的价值；正数代表白方占优，负数代表黑方占优，<code>0</code> 表示均势。</span>
        </div>
        <div class="term-item">
          <strong>训练集 / 验证集 / 测试集（8:1:1 划分）</strong>
          <span>训练集（24万）像“平时刷题库”；验证集（3万）像“模拟考”，用于调参和挑选最佳轮次；测试集（3万）像“从未见过的正式高考卷”，确保成绩绝对公平客观。</span>
        </div>
        <div class="term-item">
          <strong>离线评测 vs 在线实战对弈</strong>
          <span>离线评测看模型给 3 万个静态棋局打分准不准；在线对弈则把模型装进搜索引擎里真的下 90 盘棋，检验它在实际博弈决策中能不能赢。</span>
        </div>
      </div>
    </details>

    <!-- 1. 数据集 -->
    <section class="section" id="dataset">
      <h2>1. 数据集构建、特征编码与分布统计</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（数据与特征编码）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>FEN 字符串</strong>
            <span>用一行简短编码完整记录棋盘布局、当前轮到谁走、双方能否王车易位以及能否吃过路兵的标准国际象棋局面格式。</span>
          </div>
          <div class="term-item">
            <strong>MultiPV 主变去重</strong>
            <span>云端分析库中同一个局面常记录多条候选招法（第 1 好招、第 2 好招……）；去重后只保留最深搜索下对当前行棋方最优的第一主变（PV1）作为真值。</span>
          </div>
          <div class="term-item">
            <strong>18×8×8 二值张量（Tensor）编码</strong>
            <span>把棋盘拆成 18 张 8×8 的透明“0/1 网格纸”（12 张标 6 种黑白棋子位置，其余标行棋方、易位权与过路兵），有就记 1、无则记 0，叠在一起交给神经网络“看图”。</span>
          </div>
          <div class="term-item">
            <strong>Tanh 归一化（y = tanh(cp / 400)）</strong>
            <span>把跨度极大（-10000 到 +10000 cp）的原始分值平滑压缩到 (-1, +1) 之间，把分辨率聚焦在决定胜负的 ±6 兵关键区，防止极端必杀局面把模型训练“带偏”。</span>
          </div>
        </div>
      </details>
      <p class="lead">
        数据流式采集自 HuggingFace 公开库 <code>{html.escape(ds_stats['source'])}</code>，跳过着法序列按列读取 Parquet，
        对同 FEN 多 MultiPV 候选项保留最大搜索深度下的最优主变（PV1），严格过滤 <code>depth &lt; {ds_stats['min_depth']}</code> 并控制必杀局面占比为 {fmt_pct(ds_stats['mate_ratio'], 1)}。
        输入状态编码为 <strong>18×8×8 = 1152 维二值张量</strong>（12 棋子平面 + 1 行棋方 + 4 易位权限 + 1 过路兵），并通过 1,000 个真实局面的
        <code>fen_to_planes</code> 与 <code>python-chess</code> 逐比特一致性校验。
      </p>

      <div class="figure-box">
        <img src="{figs_uri.get('fig01', '')}" alt="数据集统计分布图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 1：Lichess Stockfish 局面评估数据集（N = 300,000）的原始 Centipawn、Tanh 归一化目标、搜索深度与残/中/开局棋子总数分布（点击可放大）。</div>
      </div>

      <h3>图 1 底层统计与分位数原始数据</h3>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>总样本量</th><th>Train / Val / Test</th><th>非必杀 / 必杀样本</th>
              <th>搜索深度 (中位 / 均值)</th><th>白方行棋占比</th><th>目标 y 均值 / 标准差</th>
              <th>非必杀 CP 分位数 (1% / 5% / 25% / 50% / 75% / 95% / 99%)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="num"><strong>{ds_stats['total_samples']:,}</strong></td>
              <td class="num">{ds_stats['train_samples']:,} / {ds_stats['val_samples']:,} / {ds_stats['test_samples']:,}</td>
              <td class="num">{ds_stats['non_mate_samples']:,} ({fmt_pct(1-ds_stats['mate_ratio'],1)}) / {ds_stats['mate_samples']:,} ({fmt_pct(ds_stats['mate_ratio'],1)})</td>
              <td class="num">{ds_stats['depth_median']:.0f} / {ds_stats['depth_mean']:.2f} ply</td>
              <td class="num">{fmt_pct(ds_stats['white_to_move_ratio'], 2)}</td>
              <td class="num">{ds_stats['target_mean']:+.4f} / {ds_stats['target_std']:.4f}</td>
              <td class="num">{cp_pcts['1']:.0f} / {cp_pcts['5']:.0f} / {cp_pcts['25']:.0f} / {cp_pcts['50']:+.0f} / {cp_pcts['75']:+.0f} / {cp_pcts['95']:+.0f} / {cp_pcts['99']:+.0f}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 2. 双主线深度学习模型与收敛曲线 -->
    <section class="section" id="dl-models">
      <h2>2. 双深度学习主线架构设计与训练收敛过程</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（神经网络架构与训练过程）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>ResNet-CNN（残差卷积神经网络）</strong>
            <span>擅长看二维网格/图像的网络。<code>3×3 卷积</code> 像局部放大镜扫过棋盘捕捉直线与斜线配合；<code>残差连接</code> 像跨层高速路，把输入直接加到输出上，避免网络变深后学不动（梯度消失）。</span>
          </div>
          <div class="term-item">
            <strong>SE-Block（通道注意力模块）</strong>
            <span>在每个残差块末尾加装“全局雷达”：先对全盘 8×8 网格取平均感知全局状态，再自动给不同特征通道分配权重（放大关键信号、抑制噪声）。</span>
          </div>
          <div class="term-item">
            <strong>NNUE-MLP（多层感知机 / 全连接网络）</strong>
            <span>不走图像卷积，而是把 1152 个棋盘格开关拉平后用几层大矩阵乘法直接打分。结构极简、CPU 上算得极快，是现代象棋引擎 Stockfish NNUE 的核心思路。</span>
          </div>
          <div class="term-item">
            <strong>Epoch（轮次）、MSE Loss（均方误差）与早停</strong>
            <span>把 24 万条训练数据完整学一遍叫 1 个 Epoch；MSE Loss 衡量预测与真值误差平方的均值。若训练集误差持续降而验证集误差不再降，就出现“过拟合”，早停会自动保留验证集最优权重。</span>
          </div>
        </div>
      </details>
      <div class="two-col">
        <div class="mini-card">
          <h4>主线 A：ResNet-CNN（2D 空间归纳偏置 + 全局通道注意力）</h4>
          <p style="margin:0;font-size:13.5px;color:var(--muted);">
            直接以 <code>(18, 8, 8)</code> 棋盘张量为输入，经 3×3 Stem + <strong>6 块（基准）/ 8 块（调优冠军）残差卷积块（64 通道）</strong>，
            每块内嵌轻量 <strong>SE-Block（Squeeze-and-Excitation）</strong> 聚合全盘全局状态上下文，最后经 1×1 卷积头与全连接 + Tanh 输出估值。
            调优冠军仅 <strong>676,881</strong> 参数，取得全模型最高 <code>R² = {resnet_best['r2_tanh']:.4f}</code>、<code>Spearman ρ = {resnet_best['spearman_rho']:.4f}</code> 与 <code>{fmt_pct(resnet_best['sign_acc_100cp'])}</code> 方向准确率。
          </p>
        </div>
        <div class="mini-card">
          <h4>主线 B：NNUE-MLP（极速高吞吐全连接路线）</h4>
          <p style="margin:0;font-size:13.5px;color:var(--muted);">
            将 <code>1152</code> 维二值编码直接输入宽全连接特征变换层 + <code>LayerNorm</code>。
            基准版采用 Stockfish NNUE 同款 <strong>SCReLU</strong> (<code>512-128-32</code>, <code>R²=0.6732</code>)；
            结合步骤五消融结论，调优冠军升级为 <strong>LeakyReLU + 1024-256-64 + lr=2e-3 + wd=5e-4</strong>，
            测试集 <code>R²</code> 飙升至 <strong>{nnue_best['r2_tanh']:.4f}</strong>（+3.96%），<code>MAE(cp)</code> 降至全场最低 <strong>{nnue_best['mae_cp_clipped']:.2f} cp</strong>，
            且单局面 CPU 仅 <strong>{nnue_best['cpu_ms_per_pos']:.3f} ms</strong>（GPU 吞吐 <strong>180 万局面/秒</strong>）。
          </p>
        </div>
      </div>

      <div class="figure-box">
        <img src="{figs_uri.get('fig02', '')}" alt="双深度学习主线训练与验证收敛曲线" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 2：NNUE-MLP 与 ResNet-CNN 基准版及 30 轮调优冠军版的训练集 MSE Loss 与验证集 RMSE 收敛对比（含 LightGBM 手工特征增强组参考线）。</div>
      </div>

      <h3>图 2 全部 30 轮逐 Epoch 绘图原始数据</h3>
      {''.join(history_tabs_html)}
    </section>

    <!-- 3. 四组超参数控制变量与消融实验 -->
    <section class="section" id="tuning">
      <h2>3. 四组超参数控制变量与结构消融实验</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（超参数调优与消融实验）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>超参数与消融实验（Ablation Study）</strong>
            <span>超参数是训练前人工设定的“旋钮”（如学习率、层数）；消融实验即“控制变量法”，每次只改动或拆掉一个模块（如去掉 SE-Block），用成绩差证明该模块的真实贡献。</span>
          </div>
          <div class="term-item">
            <strong>学习率（LR）与调度器（Cosine / Plateau）</strong>
            <span>学习率决定每次纠错时参数更新的“步幅”——太大易震荡、太小走太慢。<code>Cosine 余弦退火</code> 让步幅平滑从大变小精调收尾；<code>Plateau</code> 则等成绩卡住不动时才减半。</span>
          </div>
          <div class="term-item">
            <strong>激活函数（ReLU / LeakyReLU / SCReLU）</strong>
            <span>赋予神经网络非线性拟合能力的开关。<code>ReLU</code> 把负值直接归零；<code>LeakyReLU</code> 给负值留微小斜坡防止神经元“死掉”；<code>SCReLU</code> 把值截断在 [0,1] 后平方，常用于整型量化引擎。</span>
          </div>
          <div class="term-item">
            <strong>正则化（Weight Decay / Dropout）与 Huber 损失</strong>
            <span><code>Weight Decay</code> 限制参数过大、<code>Dropout</code> 训练时随机关闭部分神经元，共同防止死记硬背；<code>Huber 损失</code> 对极端大误差改用线性惩罚，比 MSE 更抗离群异常值干扰。</span>
          </div>
        </div>
      </details>
      <p class="lead">
        严格控制训练预算为 <code>15 epochs</code>、<code>seed = 42</code> 与完全相同的数据划分，系统开展 4 组共 22 条记录（17 次独立训练 + 5 次锚点复用）的控制变量对比实验。
      </p>

      <div class="callout callout-emerald">
        <strong>四大核心实证发现：</strong><br />
        1. <strong>学习率与调度器（组 1）</strong>：CosineAnnealingLR 大幅优于 ReduceLROnPlateau（RMSE 降 0.0153，R² 升 +3.97%）；NNUE-MLP 搭配较高初始学习率 <code>3e-3</code> 收敛更快。<br />
        2. <strong>容量扩展与参数效率（组 2）</strong>：双架构均呈单调容量收益；轻量 <code>ResNet 3块×48通</code> 仅用 <strong>201K</strong> 参数即可打平 43 维手工特征 LightGBM 与 1.46M 参数宽 MLP。<br />
        3. <strong>SE-Block 决定性增益 &amp; SCReLU 实证反思（组 3）</strong>：SE-Block 仅增加 <strong>6,144 参数（+1.18%）</strong> 便使 ResNet 的 R² 暴涨 <strong>+4.60%</strong>（RMSE 降 0.0185），因其全局池化弥补了 3×3 卷积缺乏全盘子力汇聚的短板；而在 1152 维 FP32 紧凑 MLP 中，无上界饱和的 <code>LeakyReLU</code> 较 <code>SCReLU</code> 提升 R² +2.90%。<br />
        4. <strong>正则化与损失函数权衡（组 4）</strong>：MLP 受益于强正则化（<code>wd=1e-3, d=0.15</code>）；两类架构上 <code>MSE</code> 均取得更低 RMSE/更高 R²，而 <code>Huber (SmoothL1)</code> 均取得更低 MAE 与更高 Spearman 秩相关系数（ResNet 达 0.7610）。
      </div>

      <div class="figure-box">
        <img src="{figs_uri.get('fig03', '')}" alt="四组超参数控制变量与结构消融实验图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 3：四组控制变量超参数优化与结构消融对比汇总（Test N = 30,000）。</div>
      </div>

      <h3>图 3 全部 22 条超参控制变量绘图原始数据（可按实验组筛选）</h3>
      <div class="filter-bar">
        <button class="btn active" onclick="filterTuning('ALL', this)">全部 (22)</button>
        <button class="btn" onclick="filterTuning('G1_LR_Scheduler', this)">组1：学习率与调度器</button>
        <button class="btn" onclick="filterTuning('G2_Capacity', this)">组2：网络容量</button>
        <button class="btn" onclick="filterTuning('G3_Activation_SE', this)">组3：激活函数与 SE 消融</button>
        <button class="btn" onclick="filterTuning('G4_Reg_Loss', this)">组4：正则化与损失函数</button>
      </div>
      <div class="table-wrap">
        <table id="tuning-table" class="compact-table">
          <thead>
            <tr>
              <th>实验分组</th><th>变体配置</th><th>架构</th><th>参数量</th><th>LR</th><th>WD</th>
              <th>调度/损失</th><th>Val RMSE</th><th>Test RMSE ↓</th><th>Test MAE ↓</th>
              <th>Test R² ↑</th><th>Spearman ρ ↑</th><th>方向准确率 ↑</th>
            </tr>
          </thead>
          <tbody>
            {''.join(tuning_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <!-- 4. 全八级模型阶梯与 Pareto 分析 -->
    <section class="section" id="ladder">
      <h2>4. 全八级算法阶梯综合对比与精度-速度 Pareto 分析</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（基线算法与核心评测指标）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>传统基线：PeSTO PST / Ridge / LightGBM</strong>
            <span><code>PeSTO PST</code> 是人类专家手写的棋子位置静态查表；<code>Ridge 回归</code> 是带防过拟合的线性加权模型；<code>LightGBM</code> 是由上千棵“如果…否则…”决策树接力纠错的经典非深度学习强算法。</span>
          </div>
          <div class="term-item">
            <strong>MAE 与 RMSE（误差类指标，越小越好 ↓）</strong>
            <span><code>MAE</code> 是预测分与真值平均差多少（直观易懂）；<code>RMSE</code> 先把误差平方再开根号，对“错得特别离谱”的局面惩罚更重。</span>
          </div>
          <div class="term-item">
            <strong>R² 决定系数 &amp; Spearman 秩相关系数 ρ（越大越好 ↑）</strong>
            <span><code>R²</code> 表示模型解释了多少比例的评分规律（越接近 1 越准）；<code>Spearman ρ</code> 只看“好坏局面的先后排位是否一致”，直接关系到下棋时能不能把最佳着法排到第一位。</span>
          </div>
          <div class="term-item">
            <strong>优势方向准确率 &amp; Pareto（帕累托）前沿</strong>
            <span>方向准确率检验一方明显占优（&gt;1兵）时模型有没有把胜负方向判反；<code>Pareto 前沿</code> 用来刻画“精度最高”与“速度最快”之间的最优工程折中边界。</span>
          </div>
        </div>
      </details>
      <p class="lead">
        在完全一致的 30,000 测试集上，从传统棋类启发式、线性回归、梯度提升树（公平同维 vs 43 维专家手工特征）演进至双主线深度学习（基准版 &amp; 调优冠军版），
        清晰展现精度阶梯跃升以及端到端表征学习相对传统特征工程的显著优势。
      </p>

      <div class="figure-box">
        <img src="{figs_uri.get('fig04', '')}" alt="全阶梯算法综合评测与Pareto图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 4：全 8 模型离线指标阶梯对比（RMSE、R²、方向准确率、原始 CP 误差）及 CPU 单局面延迟 vs R² 的 Pareto 前沿分析。</div>
      </div>

      <h3>图 4 全部 8 个模型完整离线指标与延迟基准数据（点击表头可排序）</h3>
      <div class="table-wrap">
        <table id="ladder-table">
          <thead>
            <tr>
              <th class="sortable" onclick="sortTable('ladder-table', 0, false)">模型名称</th>
              <th>类别</th>
              <th>输入特征</th>
              <th class="sortable" onclick="sortTable('ladder-table', 3, true)">参数量</th>
              <th class="sortable" onclick="sortTable('ladder-table', 4, true)">MAE (tanh) ↓</th>
              <th class="sortable" onclick="sortTable('ladder-table', 5, true)">RMSE (tanh) ↓</th>
              <th class="sortable" onclick="sortTable('ladder-table', 6, true)">R² ↑</th>
              <th class="sortable" onclick="sortTable('ladder-table', 7, true)">Spearman ρ ↑</th>
              <th class="sortable" onclick="sortTable('ladder-table', 8, true)">MAE (cp) ↓</th>
              <th class="sortable" onclick="sortTable('ladder-table', 9, true)">RMSE (cp) ↓</th>
              <th class="sortable" onclick="sortTable('ladder-table', 10, true)">方向准确率 ↑</th>
              <th class="sortable" onclick="sortTable('ladder-table', 11, true)">CPU ms/pos ↓</th>
              <th class="sortable" onclick="sortTable('ladder-table', 12, true)">GPU pos/s ↑</th>
            </tr>
          </thead>
          <tbody>
            {''.join(model_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <!-- 5. 典型局面棋盘可视化 -->
    <section class="section" id="positions">
      <h2>5. 典型测试局面棋盘可视化与各模型估值剖析</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（单次前向推理与棋局评估难度）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>单次前向推理（Single Forward Pass）</strong>
            <span>不向后推演任何一步走法，仅将当前静态棋盘输入神经网络计算一次就直接给出评估分，考验模型的“棋感”与瞬间局面理解力。</span>
          </div>
          <div class="term-item">
            <strong>非显性战术优势（场景 3 的试金石）</strong>
            <span>双方表面上的棋子数量近乎相等，但暗藏杀王或强力战术威胁——只会数棋子算静态分数的传统启发式极易看走眼，最能体现深度卷积网络对空间格局的洞察力。</span>
          </div>
        </div>
      </details>
      <p class="lead">
        从 30,000 真实测试集中按客观规则精选 4 类典型对局场景（开局均势、中局子力占优、中局非显性战术大优、残局胜负转换），
        直观对比各模型单次前向推理估值与深度 Stockfish 教师真值的逼近程度。
      </p>

      <div class="figure-box">
        <img src="{figs_uri.get('fig05', '')}" alt="典型测试局面棋盘与估值对比图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 5：四大典型真实测试局面的棋盘布局与 6 组模型单次前向估值对比（红色虚线为 Stockfish 教师真值）。</div>
      </div>

      <h3>图 5 四大典型局面 FEN 与各模型原始预测数据</h3>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>典型场景与 FEN</th><th>教师深度</th><th>Stockfish 真值</th>
              <th>ResNet-CNN 调优</th><th>NNUE-MLP 调优</th><th>LightGBM 增强</th>
              <th>Ridge 回归</th><th>PeSTO 启发式</th>
            </tr>
          </thead>
          <tbody>
            {''.join(typical_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <!-- 6. 浅层 Alpha-Beta 实战对弈与 OOD 分布偏移深度归因 -->
    <section class="section" id="matches">
      <h2>6. 统一浅层 Alpha-Beta 实战对弈与“离线-在线分布偏移”深度诊断</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（博弈搜索树、Elo 与 OOD 分布偏移）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>Alpha-Beta 剪枝搜索与 depth = 2</strong>
            <span>程序向后推演“己方走一步、对手应一步（共 2 层半回合）”的博弈树，提前剪掉明显不划算的分支省算力；<code>MVV-LVA</code> 优先试算“小子吃大子”进一步加快剪枝。</span>
          </div>
          <div class="term-item">
            <strong>相对 Elo 分差（ΔElo）</strong>
            <span>国际象棋衡量棋力强弱的通用积分标尺：高出 <code>100 Elo</code> 约对应 64% 预期得分率，高出 <code>200 Elo</code> 约对应 76% 预期得分率，<code>0 Elo</code> 表示势均力敌。</span>
          </div>
          <div class="term-item">
            <strong>分布偏移（Distribution Shift）与 OOD 样本</strong>
            <span>模型在常见训练题型里考了高分，但在真实对弈搜索中遇到了训练集里几乎从未出现过的“分布外（Out-of-Distribution）怪异局面”（如开局白白送掉大子），模型会在盲区给出离谱打分。</span>
          </div>
          <div class="term-item">
            <strong>静止搜索（Quiescence）与残差蒸馏（Residual KD）</strong>
            <span>静止搜索会在到达搜索深度后把连续吃子算完再评分；残差蒸馏则让神经网络只学习“传统子力表之上的修正残差”，既守住子力底线又保留深度学习高棋感。</span>
          </div>
        </div>
      </details>
      <p class="lead">
        使用统一浅层 Alpha-Beta Negamax 引擎（<code>depth = 2</code> + MVV-LVA 吃子排序），在 15 个经典国际象棋开局上实行黑白互换（每组 30 盘，共 90 盘），
        检验离线蒸馏评估网络直接接入在线博弈搜索树时的实战表现。
      </p>

      <div class="figure-box">
        <img src="{figs_uri.get('fig06', '')}" alt="Alpha-Beta 实战对弈结果图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 6：统一 Alpha-Beta (depth=2) 三组共 90 盘黑白互换对抗赛战绩与估算相对 Elo 差。</div>
      </div>

      <h3>图 6 三组实战对弈汇总数据</h3>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>对阵双方（甲方 vs 乙方）</th><th>深度</th><th>总盘数</th><th>甲方胜</th><th>和棋</th><th>甲方负</th>
              <th>甲方得分率</th><th>估算 ΔElo</th><th>平均半回合</th><th>总耗时</th>
            </tr>
          </thead>
          <tbody>
            {''.join(match_summary_html)}
          </tbody>
        </table>
      </div>

      <div class="callout callout-rose">
        <strong>核心深度发现：离线高精度（R² = 0.716）≠ 在线无先验搜索高棋力 —— 离线-在线分布偏移（OOD Distribution Shift）量化归因</strong><br />
        实验出现极具启发性的反直觉现象：离线测试集上全面碾压 PeSTO 启发式（R² 0.716 vs 0.181）的两大纯端到端网络，在 <code>depth=2</code> 实战对抗中均负于 PeSTO。
        通过对 PGN 棋谱审查、数据集分层统计与受控探针测试，我们精确定位到确切根因：
        <ul style="margin:8px 0 0 18px;padding:0;">
          <li><strong>数据集分布结构性偏差</strong>：Lichess 云分析库中 <strong>28–32 子开局/早中局占 44%</strong>，但高水平人类对局极少在开局白送大子，仅有的 6.5% 子力不均样本多为“刚吃一子、下步必吃回”的兑子过渡局面，导致<strong>开局阶段子力差与 Stockfish 评分的相关系数仅 0.069</strong>（残局高达 0.642）。</li>
          <li><strong>纯黑盒网络的 OOD 失明</strong>：端到端网络据此学到捷径——“只要盘面近似 30 子开局，无论缺失何种大子都输出接近 0”。在控制变量探针中，将初始棋盘拿掉白方皇后（净少一后），PeSTO 立刻判定 <code>-996.3 cp</code>，而两个纯端到端网络却输出 <code>ResNet = -0.0498</code>、<code>NNUE = -0.0109</code>！</li>
          <li><strong>在线树搜索放大 OOD 漏洞</strong>：无静止搜索的 <code>depth=2</code> Alpha-Beta 树会主动探索大量真实语料中从未出现过的“白送大子”OOD 叶子节点（如第 1 盘 <code>9. Bf4?? exf4 10. Bxf7+?? Rxf7</code>），搜索的 <code>argmax</code> 机制专门挑出网络高估的 OOD 送子漏洞，而 PeSTO 凭借硬编码子力表天然免疫此类失明。</li>
          <li><strong>工程启示与后续演进</strong>：这精准揭示了纯离线黑盒蒸馏接入在线规划/搜索系统的经典痛点，也指明了高价值改进路线——<strong>神经-符号残差蒸馏（Residual Distillation：PeSTO 物理先验 + ResNet 残差网络）</strong>或结合 <strong>Quiescence 静止搜索 + 随机扰动子力 OOD 增强样本</strong>。</li>
        </ul>
      </div>

      <h3>OOD 分布偏移定量诊断与受控探针原始数据</h3>
      <div class="two-col">
        <div class="table-wrap" style="margin:0;">
          <table class="compact-table">
            <thead><tr><th>场上棋子数区间</th><th>测试样本量</th><th>y 均值</th><th>y 标准差</th><th>Corr(子力差, y)</th><th>|子力差|≥200 占比</th></tr></thead>
            <tbody>
              <tr><td>2–10 子 (残局)</td><td class="num">5,072</td><td class="num">+0.460</td><td class="num">0.620</td><td class="num"><strong>+0.642</strong></td><td class="num">60.4%</td></tr>
              <tr><td>11–20 子 (中残局)</td><td class="num">4,992</td><td class="num">+0.122</td><td class="num">0.624</td><td class="num">+0.401</td><td class="num">34.0%</td></tr>
              <tr><td>21–27 子 (中局)</td><td class="num">6,733</td><td class="num">+0.071</td><td class="num">0.449</td><td class="num">+0.130</td><td class="num">23.5%</td></tr>
              <tr class="highlight-row"><td><strong>28–32 子 (开局/早中局)</strong></td><td class="num"><strong>13,200 (44%)</strong></td><td class="num">+0.057</td><td class="num">0.199</td><td class="num"><strong style="color:var(--rose);">+0.069</strong></td><td class="num"><strong>6.5%</strong></td></tr>
            </tbody>
          </table>
        </div>
        <div class="table-wrap" style="margin:0;">
          <table class="compact-table">
            <thead><tr><th>受控探针局面</th><th>ResNet 估值 y</th><th>NNUE 估值 y</th><th>PeSTO 估值 (cp)</th></tr></thead>
            <tbody>
              <tr><td>Game 1 均势局面 (9.Bf4 前)</td><td class="num">+0.1890</td><td class="num">+0.0609</td><td class="num">-44.0</td></tr>
              <tr><td>Game 1 走 9.Bf4?? (挂象)</td><td class="num">+0.2177</td><td class="num">+0.0272</td><td class="num">-48.0</td></tr>
              <tr class="highlight-row"><td><strong>Game 1 9.Bf4 exf4 (白少一象)</strong></td><td class="num"><strong style="color:var(--rose);">+0.1427</strong></td><td class="num">-0.0282</td><td class="num"><strong>-387.5</strong></td></tr>
              <tr><td>Game 1 走 9.O-O (正常易位)</td><td class="num">+0.0190</td><td class="num">+0.0146</td><td class="num">-25.0</td></tr>
              <tr class="highlight-row"><td><strong>极限探针：初始开局少白后</strong></td><td class="num"><strong style="color:var(--rose);">-0.0498</strong></td><td class="num"><strong style="color:var(--rose);">-0.0109</strong></td><td class="num"><strong>-996.3</strong></td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <h3>典型 PGN 案例摘录（Round 1：展示第 9–10 回合 OOD 连续弃象）</h3>
      <pre class="code-block">{html.escape(sample_pgn)}</pre>

      <h3>全部 90 盘实战对弈逐局明细数据</h3>
      {''.join(match_detail_accordions)}
    </section>

    <!-- 7. 方案 A：神经-符号残差蒸馏改进与三大传统基线 210 盘实战验证 -->
    <section class="section" id="residual-upgrade">
      <h2>7. 方案 A（神经-符号残差蒸馏）改进与三大传统基线 210 盘实战验证</h2>
      <details class="glossary-box" open>
        <summary>本节技术名词通俗导读（残差蒸馏、物理先验兜底与批量叶节点加速）</summary>
        <div class="glossary-grid">
          <div class="term-item">
            <strong>神经-符号残差蒸馏（Residual Distillation）</strong>
            <span>把传统符号规则（PeSTO 棋子价值表）与深度学习结合：不再让网络从零猜总分，而是令 <code>最终分 = PeSTO 先验 + 深度残差修正</code>。遇从未见过的“开局白送后”局面时，先验立刻守住子力底线，网络专注学习传统规则看不懂的深度战术。</span>
          </div>
          <div class="term-item">
            <strong>Logit 空间残差叠加与温和 L2 约束</strong>
            <span>在 <code>tanh</code> 压缩前的原始分值空间里叠加残差 <code>p(s) + α·f_θ(s)</code>（最大修正幅度 ±1000 cp），并给残差加上微小的 L2 约束（<code>5e-4</code>）——让网络在陌生 OOD 局面上自动趋向于“不乱改先验”，搜索阶段则直接输出无饱和等效 cp 分，利于残局将杀。</span>
          </div>
          <div class="term-item">
            <strong>与全部三大传统基线实战对抗（210 盘）</strong>
            <span>将残差升级后的 ResNet-CNN 与 NNUE-MLP 分别接入统一 <code>depth=2</code> 引擎，与 <strong>PeSTO 启发式</strong>、<strong>Ridge 线性回归</strong>、<strong>LightGBM 增强组</strong> 三类非深度学习基线及彼此之间各战 30 盘（15 经典开局 × 黑白互换）。</span>
          </div>
          <div class="term-item">
            <strong>批量叶节点 Alpha-Beta 加速</strong>
            <span>在搜索树最底层（<code>depth=1</code>）把所有合法子局面拼成一个批次交给 GPU 一次性前向算完，数学上与逐一评估 100% 严格等价，同时将对弈速度提升 4–20 倍。</span>
          </div>
        </div>
      </details>

      <p class="lead">
        针对第 6 节定位的“开局 OOD 送子盲区”，我们落地实施了<strong>方案 A：神经-符号残差蒸馏</strong>，
        将 <code>ResNet-CNN (8块×64通+SE)</code> 与 <code>NNUE-MLP (LeakyReLU, 1024-256-64)</code> 升级为 PeSTO 物理先验之上的深度残差网络，
        并开展了覆盖全部三类传统基线（<code>PST_PeSTO</code>、<code>Ridge_1152</code>、<code>LightGBM_Craft</code>）及双残差互博的 <strong>7 组共 210 盘</strong>实战验证。
      </p>

      <div class="figure-box">
        <img src="{figs_uri.get('fig07', '')}" alt="方案A残差蒸馏210盘实战与OOD探针修复对比图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 7：方案 A 神经-符号残差蒸馏模型对抗三大传统基线及互博的 210 盘全战绩（左）与受控 OOD 送子探针改进前后对比（右）。</div>
      </div>

      <div class="callout callout-emerald">
        <strong>方案 A 实战验证四大核心结论（210 盘统一 depth=2 实证）：</strong><br />
        1. <strong>OOD 盲区彻底修复，对 PeSTO 棋力暴涨 +209 ~ +311 Elo</strong>：缺白后探针从失明状态（<code>-0.05 / -0.01</code>）恢复为精准负分（<code>-0.980 / -0.982</code>）；对 <code>PST_PeSTO</code> 战绩从 <code>0胜 6平 24负 (-381.7 Elo)</code> 跃升至 <code>4胜 16平 10负 (-70.4 Elo)</code>。<br />
        2. <strong>全面压制最强非深度学习机器学习基线 LightGBM 增强组</strong>：<code>ResNet-CNN 残差版</code> 以 <strong>12 胜 18 平 0 负（得分率 70.0%，+147.2 Elo）不败横扫</strong> 43 维手工特征 LightGBM，<code>NNUE-MLP 残差版</code> 亦以 <strong>14 胜 12 平 4 负（66.7%，+120.4 Elo）</strong>大胜。<br />
        3. <strong>揭示“线性守恒 vs 非线性 OOD”的统一规律</strong>：<code>Ridge 回归</code> 因本质是线性加权（数学上等价于数据学出的 PST），天然具备子力加性守恒，因此在线 <code>depth=2</code> 下反超非线性树模型 LightGBM，并与 <code>ResNet 残差版</code> 战成 <code>4胜 20平 6负 (46.7%)</code> 基本持平；而纯非线性黑盒模型若无物理先验极易受 OOD 树搜索冲击。<br />
        4. <strong>双残差主线正面交锋 ResNet-CNN 胜出</strong>：<code>ResNet-CNN 残差版</code> 以 <strong>8 胜 19 平 3 负（得分率 58.3%，+58.5 Elo）</strong>击败 <code>NNUE-MLP 残差版</code>，从离线精度与在线棋力两个维度共同确立了 <strong>ResNet-CNN 作为报告主算法</strong>的地位。
      </div>

      <h3>图 7 右侧底层数据：OOD 送子盲区受控探针（改进前 vs 改进后）</h3>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>受控探针局面</th><th>PeSTO 物理先验</th>
              <th>改进前 ResNet (纯端到端)</th><th>改进后 ResNet 残差版</th>
              <th>改进前 NNUE (纯端到端)</th><th>改进后 NNUE 残差版</th>
            </tr>
          </thead>
          <tbody>
            {''.join(res_probe_rows_html)}
          </tbody>
        </table>
      </div>

      <h3>图 7 左侧底层数据：7 组共 210 盘实战对弈总战绩（depth = 2，黑白互换 30 盘/组）</h3>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>对阵双方（甲方 vs 乙方）</th><th>深度</th><th>总盘数</th><th>甲方胜</th><th>和棋</th><th>甲方负</th>
              <th>甲方得分率</th><th>估算 ΔElo</th><th>平均半回合</th><th>总耗时</th>
            </tr>
          </thead>
          <tbody>
            {''.join(res_match_summary_html)}
          </tbody>
        </table>
      </div>

      <h3>方案 A 残差模型 30 轮训练曲线与 210 盘逐局明细原始数据</h3>
      {''.join(res_hist_accordions)}
      {''.join(res_match_detail_accordions)}

      <h3>升级验证：depth = 5 全套加速引擎 4 组 120 盘深度实战（纯 ResNet-CNN 主线）</h3>
      <p class="lead">
        集成 <strong>Bitboard 极速编码 + Zobrist 置换表 + 迭代加深与渴望窗口 + 杀手/历史排序 + 空着裁剪(NMP) + PVS/LMR/LMP + RTX 4060 FP16 CUDA Graph 静态图重放（单批提速 9.6×）+ 6 进程并发</strong>，
        将搜索深度推进至 <strong>depth = 5</strong>，让 <code>ResNet-CNN 残差最终版</code> 分别与全部三个传统基线及未残差优化版 ResNet 各战 30 盘（共 120 盘）。
      </p>
      <div class="figure-box">
        <img src="{figs_uri.get('fig08', '')}" alt="depth=5 120盘实战与OOD探针图" onclick="openLightbox(this.src)" />
        <div class="figure-caption">图 8：ResNet-CNN 残差最终版在 depth=5 全套加速引擎下对抗三大传统基线及未优化 ResNet 的 120 盘战绩与 OOD 探针对比。</div>
      </div>
      <div class="table-wrap">
        <table class="compact-table">
          <thead>
            <tr>
              <th>对阵双方（甲方 vs 乙方）</th><th>深度</th><th>总盘数</th><th>甲方胜</th><th>和棋</th><th>甲方负</th>
              <th>甲方得分率</th><th>估算 ΔElo</th><th>平均半回合</th><th>均步耗时(甲/乙)</th><th>总耗时</th>
            </tr>
          </thead>
          <tbody>
            {''.join(d5_summary_html)}
          </tbody>
        </table>
      </div>
      {''.join(d5_detail_accordions)}
    </section>

    <!-- 8. 主算法推荐与全量绘图数据导出 -->
    <section class="section" id="conclusion">
      <h2>8. 课程报告主算法推荐与全量绘图原始数据打包</h2>
      <div class="callout callout-amber">
        <strong>最终报告叙事建议：推荐以 <code>ResNet-CNN (8块×64通+SE)</code> 为主深度学习算法，以 <code>NNUE-MLP (LeakyReLU, 1024-256-64)</code> 为高吞吐对比架构</strong><br />
        1. <strong>精度与表征力领先</strong>：<code>ResNet-CNN 调优版</code> 在测试集 RMSE (<code>{resnet_best['rmse_tanh']:.4f}</code>)、R² (<code>{resnet_best['r2_tanh']:.4f}</code>)、Spearman 相关性 (<code>{resnet_best['spearman_rho']:.4f}</code>) 与优势方向准确率 (<code>{fmt_pct(resnet_best['sign_acc_100cp'])}</code>) 上全面夺冠，且参数量（676.9K）不到宽 MLP（1.46M）的一半。<br />
        2. <strong>学术叙事亮点极强</strong>：2D 残差卷积的空间归纳偏置 + <strong>SE-Block 仅增 1.2% 参数换来 R² +4.60% 跃升</strong>的消融结果，极具深度学习方法论说服力。<br />
        3. <strong>双主线互补形成完整工程权衡</strong>：<code>NNUE-MLP 调优版</code> 实现了接近的精度（<code>R²={nnue_best['r2_tanh']:.4f}</code>、最低 <code>MAE={nnue_best['mae_cp_clipped']:.2f} cp</code>），同时在 CPU 单局面推理上快 <strong>9.1 倍</strong>（<code>0.458 ms</code> vs <code>4.172 ms</code>）、GPU 吞吐快 <strong>22.6 倍</strong>（180 万 vs 8 万局面/秒），与 ResNet 共同构成教科书级的“精度 vs 吞吐”Pareto 前沿。
      </div>

      <h3>全量绘图原始数据（JSON 格式一键复制 / 下载）</h3>
      <p class="lead">
        下方内置了生成本报告全部 6 张图表与所有分析表格的 100% 原始底层数据（含数据集分布统计、全 8 模型离线与测速指标、4 模型 × 30 轮逐轮训练日志、22 条超参控制变量结果、4 个典型局面预测、90 盘实战逐局记录及 OOD 探针数据），可直接用于二次绘图、PPT 制表或报告核验。
      </p>
      <div class="filter-bar">
        <button class="btn active" onclick="downloadAllData()">下载完整绘图数据 (.json)</button>
        <button class="btn" onclick="copyAllData(this)">复制完整 JSON 到剪贴板</button>
      </div>
      <details class="data-accordion">
        <summary>展开预览全量内嵌 JSON 绘图数据</summary>
        <pre class="code-block" id="raw-json-preview">{html.escape(bundled_json_str)}</pre>
      </details>
    </section>
  </main>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightbox-img" src="" alt="放大预览" />
</div>

<script id="bundled-data" type="application/json">{safe_script_json}</script>
<script>
  function openLightbox(src) {{
    document.getElementById('lightbox-img').src = src;
    document.getElementById('lightbox').classList.add('open');
  }}

  function filterTuning(group, btn) {{
    document.querySelectorAll('#tuning .filter-bar .btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('#tuning-table tbody tr').forEach(tr => {{
      if (group === 'ALL' || tr.dataset.group === group) {{
        tr.style.display = '';
      }} else {{
        tr.style.display = 'none';
      }}
    }});
  }}

  const sortState = {{}};
  function sortTable(tableId, colIdx, isNumeric) {{
    const table = document.getElementById(tableId);
    const tbody = table.querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    const key = tableId + '_' + colIdx;
    const asc = !sortState[key];
    sortState[key] = asc;

    rows.sort((a, b) => {{
      let va = a.children[colIdx].innerText.replace(/[,%—]/g, '').trim();
      let vb = b.children[colIdx].innerText.replace(/[,%—]/g, '').trim();
      if (isNumeric) {{
        const na = parseFloat(va);
        const nb = parseFloat(vb);
        const aNaN = isNaN(na), bNaN = isNaN(nb);
        if (aNaN && bNaN) return 0;
        if (aNaN) return 1;
        if (bNaN) return -1;
        return asc ? na - nb : nb - na;
      }}
      return asc ? va.localeCompare(vb, 'zh-CN') : vb.localeCompare(va, 'zh-CN');
    }});
    rows.forEach(r => tbody.appendChild(r));
  }}

  function downloadAllData() {{
    const raw = document.getElementById('bundled-data').textContent;
    const blob = new Blob([raw], {{ type: 'application/json;charset=utf-8' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'silverfish_all_plotting_data.json';
    a.click();
    URL.revokeObjectURL(url);
  }}

  function copyAllData(btn) {{
    const raw = document.getElementById('bundled-data').textContent;
    navigator.clipboard.writeText(raw).then(() => {{
      const orig = btn.innerText;
      btn.innerText = '已复制全部 JSON 数据！';
      setTimeout(() => btn.innerText = orig, 2000);
    }});
  }}
</script>
</body>
</html>
"""

    out_path = ROOT_DIR / "SilverFish_Research_Report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"[完成] 交互式自包含 HTML 研究报告已生成: {out_path} ({size_mb:.2f} MB)", flush=True)
    return out_path


if __name__ == "__main__":
    build_html_report()
