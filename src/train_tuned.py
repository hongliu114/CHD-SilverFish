"""基于步骤五控制变量调优结论，训练 30 轮调优冠军版双深度学习模型：
  1. NNUE-MLP-Tuned: 宽网络 (1024-256-64) + LeakyReLU + lr=2e-3 + wd=5e-4 + dropout=0.10 + Cosine
  2. ResNet-CNN-Tuned: 深层 8 残差块 × 64 通道 + SE-Block + lr=1.5e-3 + wd=2e-4 + dropout=0.05 + Cosine

执行方式:
    python -u -m src.train_tuned
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import CHECKPOINTS_DIR, DEFAULT_BATCH_SIZE, METRICS_DIR, SEED, set_seed
from src.dataset import load_cached_splits
from src.models.mlp_nnue import NNUEMLP
from src.models.resnet_cnn import ResNetChessEval
from src.train_dl import train_and_evaluate_model


def run_train_tuned() -> None:
    set_seed(SEED)
    print("[调优冠军训练] 加载统一数据集缓存...", flush=True)
    splits = load_cached_splits()

    results = []
    histories = {}

    # 1. NNUE-MLP 调优冠军版（若已存在则直接复用，节省时间）
    metrics_json = METRICS_DIR / "dl_tuned_metrics.json"
    hist_json = METRICS_DIR / "dl_tuned_history.json"
    nnue_ckpt = CHECKPOINTS_DIR / "nnue_mlp_tuned_best.pt"
    if nnue_ckpt.exists() and metrics_json.exists() and hist_json.exists():
        prev_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
        prev_hist = json.loads(hist_json.read_text(encoding="utf-8"))
        nnue_prev = next((r for r in prev_metrics if r["model"] == "NNUE_MLP_Tuned"), None)
        if nnue_prev is not None and "NNUE_MLP_Tuned" in prev_hist:
            print("[调优冠军训练] 检测到已完成的 NNUE_MLP_Tuned，直接复用其权重与指标。", flush=True)
            results.append(nnue_prev)
            histories["NNUE_MLP_Tuned"] = prev_hist["NNUE_MLP_Tuned"]
        else:
            nnue_ckpt = None
    else:
        nnue_ckpt = None

    if nnue_ckpt is None:
        nnue_tuned = NNUEMLP(
            hidden_dims=(1024, 256, 64),
            activation="leaky_relu",
            dropout=0.10,
            use_layernorm=True,
        )
        nnue_sum, nnue_hist = train_and_evaluate_model(
            model=nnue_tuned,
            model_name="NNUE_MLP_Tuned",
            model_type="nnue_mlp",
            display_name="NNUE-MLP 调优版 (LeakyReLU, 1024-256-64)",
            splits=splits,
            flatten=True,
            epochs=30,
            batch_size=DEFAULT_BATCH_SIZE,
            lr=2e-3,
            weight_decay=5e-4,
            scheduler_name="cosine",
            loss_name="mse",
            patience=8,
            seed=SEED,
            checkpoint_path=CHECKPOINTS_DIR / "nnue_mlp_tuned_best.pt",
            run_benchmark=True,
            verbose=True,
        )
        results.append(nnue_sum)
        histories["NNUE_MLP_Tuned"] = nnue_hist

    # 2. ResNet-CNN 调优冠军版（沿用 Group 2 验证最优的 8块×64通道+SE 与稳健 lr=1e-3, wd=1e-4）
    resnet_tuned = ResNetChessEval(
        channels=64,
        num_blocks=8,
        use_se=True,
        head_channels=8,
        head_hidden=128,
        dropout=0.05,
    )
    resnet_sum, resnet_hist = train_and_evaluate_model(
        model=resnet_tuned,
        model_name="ResNet_CNN_Tuned",
        model_type="resnet_cnn",
        display_name="ResNet-CNN 调优版 (8块×64通道+SE)",
        splits=splits,
        flatten=False,
        epochs=30,
        batch_size=DEFAULT_BATCH_SIZE,
        lr=1e-3,
        weight_decay=1e-4,
        scheduler_name="cosine",
        loss_name="mse",
        patience=8,
        seed=SEED,
        checkpoint_path=CHECKPOINTS_DIR / "resnet_cnn_tuned_best.pt",
        run_benchmark=True,
        verbose=True,
    )
    results.append(resnet_sum)
    histories["ResNet_CNN_Tuned"] = resnet_hist

    metrics_csv = METRICS_DIR / "dl_tuned_metrics.csv"

    metrics_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "model_config"} for r in results]
    ).to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    hist_json.write_text(json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[完成] 双主线调优冠军模型结果已保存至:\n  - {metrics_json}\n  - {metrics_csv}\n  - {hist_json}",
        flush=True,
    )


if __name__ == "__main__":
    run_train_tuned()
