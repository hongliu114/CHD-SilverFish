"""双深度学习主线模型（NNUE-MLP & ResNet-CNN）统一训练、早停、测速与评测脚本。

执行方式:
    python -m src.train_dl
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LR,
    DEFAULT_WEIGHT_DECAY,
    METRICS_DIR,
    SEED,
    get_device,
    set_seed,
)
from src.dataset import build_dataloaders, load_cached_splits
from src.metrics import compute_eval_metrics
from src.models.mlp_nnue import NNUEMLP, count_parameters
from src.models.resnet_cnn import ResNetChessEval


def build_loss_fn(loss_name: str) -> nn.Module:
    key = loss_name.lower()
    if key == "mse":
        return nn.MSELoss()
    if key in ("huber", "smooth_l1"):
        return nn.SmoothL1Loss(beta=0.2)
    raise ValueError(f"不支持的损失函数: {loss_name}")


@torch.inference_mode()
def predict_loader(model: nn.Module, loader) -> tuple[np.ndarray, float]:
    """在验证/测试集上批量推理并返回预测值数组与平均 MSE 损失。"""
    model.eval()
    preds = []
    sq_err_sum = 0.0
    n_total = 0
    for xb, yb in loader:
        out = model(xb)
        preds.append(out.detach().cpu().numpy())
        diff = out - yb
        sq_err_sum += float((diff * diff).sum().item())
        n_total += len(yb)
    return np.concatenate(preds, axis=0), sq_err_sum / max(n_total, 1)


@torch.inference_mode()
def benchmark_torch_model(
    model: nn.Module,
    X_sample: np.ndarray,
    flatten: bool,
    device: torch.device,
    n_cpu_runs: int = 400,
) -> dict[str, float]:
    """同时测量单局面 CPU 推理延迟（贴近 Alpha-Beta 搜索）与 GPU 批量吞吐量。"""
    # 1. CPU 单局面延迟
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    sample_arr = X_sample[:n_cpu_runs].astype(np.float32)
    if flatten:
        cpu_inputs = [torch.from_numpy(sample_arr[i].reshape(1, -1)) for i in range(n_cpu_runs)]
    else:
        cpu_inputs = [torch.from_numpy(sample_arr[i : i + 1]) for i in range(n_cpu_runs)]

    for x in cpu_inputs[:20]:
        _ = model_cpu(x)
    t0 = time.perf_counter()
    for x in cpu_inputs:
        _ = model_cpu(x)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu_runs
    cpu_pos_per_s = 1000.0 / max(cpu_ms, 1e-6)

    # 2. GPU 批量吞吐量 (batch=1024)
    gpu_pos_per_s = 0.0
    gpu_ms_per_pos = 0.0
    if device.type == "cuda":
        model.to(device).eval()
        bs = min(1024, len(X_sample))
        batch_arr = X_sample[:bs].astype(np.float32)
        if flatten:
            xb = torch.from_numpy(batch_arr.reshape(bs, -1)).to(device)
        else:
            xb = torch.from_numpy(batch_arr).to(device)
        for _ in range(10):
            _ = model(xb)
        torch.cuda.synchronize()
        n_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(xb)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gpu_pos_per_s = (bs * n_iters) / dt
        gpu_ms_per_pos = 1000.0 / gpu_pos_per_s

    return {
        "cpu_ms_per_pos": round(cpu_ms, 4),
        "cpu_pos_per_sec": round(cpu_pos_per_s, 1),
        "gpu_ms_per_pos": round(gpu_ms_per_pos, 5),
        "gpu_pos_per_sec": round(gpu_pos_per_s, 1),
    }


def train_and_evaluate_model(
    model: nn.Module,
    model_name: str,
    model_type: str,
    display_name: str,
    splits: dict[str, np.ndarray],
    flatten: bool,
    epochs: int = 30,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    scheduler_name: str = "cosine",
    loss_name: str = "mse",
    patience: int = 7,
    seed: int = SEED,
    checkpoint_path: Path | None = None,
    run_benchmark: bool = True,
    verbose: bool = True,
) -> tuple[dict, list[dict]]:
    """统一训练、早停、保存最优权重与测试集评测流程（兼供 tune.py 复用）。"""
    set_seed(seed)
    device = get_device()
    model = model.to(device)
    n_params = count_parameters(model)

    train_loader, val_loader, test_loader = build_dataloaders(
        splits,
        batch_size=batch_size,
        flatten=flatten,
        device=device,
        seed=seed,
    )

    criterion = build_loss_fn(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * 0.02
        )
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=lr * 0.01
        )
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    if verbose:
        print(
            f"\n=== 开始训练 {display_name} ({model_name}) | "
            f"参数量={n_params:,} | 设备={device} | lr={lr} | sched={scheduler_name} | loss={loss_name} ==="
        )

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_train = 0

        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = len(yb)
            train_loss_sum += float(loss.item()) * bs
            n_train += bs

        train_loss = train_loss_sum / max(n_train, 1)
        val_pred, val_mse = predict_loader(model, val_loader)
        val_rmse = float(np.sqrt(val_mse))
        val_mae = float(np.mean(np.abs(val_pred - splits["y_val"])))
        cur_lr = float(optimizer.param_groups[0]["lr"])

        if scheduler_name == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_rmse)

        ep_time = time.perf_counter() - t_ep
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_mse": round(val_mse, 6),
            "val_rmse": round(val_rmse, 5),
            "val_mae": round(val_mae, 5),
            "lr": round(cur_lr, 7),
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(row)

        improved = val_rmse < best_val_rmse - 1e-5
        if improved:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved or epoch == epochs):
            mark = "*" if improved else " "
            print(
                f"  Epoch {epoch:02d}/{epochs} {mark} | "
                f"train_loss={train_loss:.5f} | val_rmse={val_rmse:.5f} | "
                f"val_mae={val_mae:.5f} | lr={cur_lr:.2e} | {ep_time:.2f}s"
            )

        if no_improve >= patience:
            if verbose:
                print(f"  [早停] 验证集连续 {patience} 轮未提升，于第 {epoch} 轮停止（最优轮={best_epoch}）。")
            break

    train_time_s = round(time.perf_counter() - t_train_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        torch.save(
            {
                "model_name": model_name,
                "model_type": model_type,
                "model_config": model.config,
                "state_dict": best_state,
                "best_val_rmse": best_val_rmse,
                "best_epoch": best_epoch,
                "seed": seed,
            },
            checkpoint_path,
        )

    # 在统一 30,000 测试集上评测
    test_pred, _ = predict_loader(model, test_loader)
    test_metrics = compute_eval_metrics(
        splits["y_test"], test_pred, splits["cp_test"], splits["is_mate_test"]
    )

    bench = (
        benchmark_torch_model(model, splits["X_test"], flatten=flatten, device=device)
        if run_benchmark
        else {}
    )

    summary = {
        "model": model_name,
        "model_type": model_type,
        "display_name": display_name,
        "category": "深度学习",
        "feature_desc": "1152维原始棋盘编码（无手工特征）"
        if flatten
        else "18×8×8 原始棋盘张量（无手工特征）",
        "params": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_rmse": round(best_val_rmse, 5),
        "train_time_s": train_time_s,
        "lr": lr,
        "weight_decay": weight_decay,
        "scheduler": scheduler_name,
        "loss": loss_name,
        "model_config": model.config,
        **bench,
        **test_metrics,
    }
    if verbose:
        print(f"=== {display_name} 测试集汇总 ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "model_config"}, indent=2, ensure_ascii=False))
    return summary, history


def run_mainline_dl() -> None:
    set_seed(SEED)
    print("[双主线训练] 加载统一数据集缓存...")
    splits = load_cached_splits()

    results = []
    histories = {}

    # 1. 主线 B: 简化版 NNUE-MLP (SCReLU)
    nnue_model = NNUEMLP(
        hidden_dims=(512, 128, 32),
        activation="screlu",
        dropout=0.05,
        use_layernorm=True,
    )
    nnue_summary, nnue_hist = train_and_evaluate_model(
        model=nnue_model,
        model_name="NNUE_MLP",
        model_type="nnue_mlp",
        display_name="NNUE-MLP (SCReLU, 512-128-32)",
        splits=splits,
        flatten=True,
        epochs=30,
        batch_size=DEFAULT_BATCH_SIZE,
        lr=1e-3,
        weight_decay=1e-4,
        scheduler_name="cosine",
        loss_name="mse",
        patience=7,
        seed=SEED,
        checkpoint_path=CHECKPOINTS_DIR / "nnue_mlp_best.pt",
    )
    results.append(nnue_summary)
    histories["NNUE_MLP"] = nnue_hist

    # 2. 主线 A: 轻量 ResNet-CNN (6 Blocks, 64 ch, SE-Block)
    resnet_model = ResNetChessEval(
        channels=64,
        num_blocks=6,
        use_se=True,
        head_channels=8,
        head_hidden=128,
        dropout=0.05,
    )
    resnet_summary, resnet_hist = train_and_evaluate_model(
        model=resnet_model,
        model_name="ResNet_CNN",
        model_type="resnet_cnn",
        display_name="ResNet-CNN (6块×64通道+SE)",
        splits=splits,
        flatten=False,
        epochs=30,
        batch_size=DEFAULT_BATCH_SIZE,
        lr=1e-3,
        weight_decay=1e-4,
        scheduler_name="cosine",
        loss_name="mse",
        patience=7,
        seed=SEED,
        checkpoint_path=CHECKPOINTS_DIR / "resnet_cnn_best.pt",
    )
    results.append(resnet_summary)
    histories["ResNet_CNN"] = resnet_hist

    # 保存结果
    metrics_json = METRICS_DIR / "dl_metrics.json"
    metrics_csv = METRICS_DIR / "dl_metrics.csv"
    hist_json = METRICS_DIR / "dl_training_history.json"

    metrics_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "model_config"} for r in results]
    ).to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    hist_json.write_text(json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[完成] 双深度学习主线结果已保存至:\n  - {metrics_json}\n  - {metrics_csv}\n  - {hist_json}")


if __name__ == "__main__":
    run_mainline_dl()
