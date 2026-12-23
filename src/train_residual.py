"""训练方案 A（神经-符号残差蒸馏）双主线冠军模型并进行 OOD 缺后探针验证。

模型：
  1. NNUE_MLP_Residual: PeSTO 先验 + LeakyReLU(1024-256-64) 残差网络
  2. ResNet_CNN_Residual: PeSTO 先验 + ResNet-CNN(8块×64通+SE) 残差网络

执行方式:
    python -u -m src.train_residual
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_BATCH_SIZE,
    METRICS_DIR,
    SEED,
    TANH_SCALE,
    get_device,
    set_seed,
)
from src.dataset import load_cached_splits
from src.features import board_to_planes
from src.metrics import compute_eval_metrics
from src.models.mlp_nnue import count_parameters
from src.models.pst_eval import evaluate_board_pst_cp, evaluate_planes_pst_cp
from src.models.residual_eval import ResidualChessEval


class ResidualBatchLoader:
    """将 (X_uint8, pst_cp, y) 预驻留 GPU 显存的高速残差批次迭代器。"""

    def __init__(
        self,
        X: np.ndarray,
        pst_cp: np.ndarray,
        y: np.ndarray,
        batch_size: int = DEFAULT_BATCH_SIZE,
        shuffle: bool = False,
        flatten: bool = False,
        device: torch.device | None = None,
        seed: int = SEED,
    ):
        x_arr = X.reshape(len(X), -1) if flatten else X
        self.device = device
        self.preload = bool(device is not None and device.type == "cuda")
        xt = torch.from_numpy(np.ascontiguousarray(x_arr))
        pt = torch.from_numpy(np.ascontiguousarray(pst_cp.astype(np.float32, copy=False)))
        yt = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32, copy=False)))
        if self.preload:
            self.X, self.pst, self.y = xt.to(device), pt.to(device), yt.to(device)
        else:
            self.X, self.pst, self.y = xt, pt, yt
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(y)
        self._gen = torch.Generator()
        self._gen.manual_seed(seed)

    def __iter__(self):
        indices = torch.randperm(self.n, generator=self._gen) if self.shuffle else None
        if indices is not None and self.preload:
            indices = indices.to(self.device)
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if indices is not None:
                idx = indices[start:end]
                xb, pb, yb = self.X[idx], self.pst[idx], self.y[idx]
            else:
                xb, pb, yb = self.X[start:end], self.pst[start:end], self.y[start:end]
            if self.preload:
                xb = xb.to(dtype=torch.float32)
            elif self.device is not None:
                xb = xb.to(self.device, dtype=torch.float32)
                pb = pb.to(self.device, dtype=torch.float32)
                yb = yb.to(self.device, dtype=torch.float32)
            else:
                xb = xb.to(dtype=torch.float32)
            yield xb, pb, yb


@torch.inference_mode()
def predict_residual(model: ResidualChessEval, loader: ResidualBatchLoader) -> tuple[np.ndarray, float]:
    model.eval()
    preds = []
    sq_sum = 0.0
    n_tot = 0
    for xb, pb, yb in loader:
        out = model(xb, pb)
        preds.append(out.detach().cpu().numpy())
        diff = out - yb
        sq_sum += float((diff * diff).sum().item())
        n_tot += len(yb)
    return np.concatenate(preds, axis=0), sq_sum / max(n_tot, 1)


@torch.inference_mode()
def benchmark_residual_model(
    model: ResidualChessEval,
    X_sample: np.ndarray,
    pst_sample: np.ndarray,
    flatten: bool,
    device: torch.device,
    n_cpu_runs: int = 300,
) -> dict[str, float]:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    arr = X_sample[:n_cpu_runs].astype(np.float32)
    p_arr = pst_sample[:n_cpu_runs].astype(np.float32)
    cpu_x = [
        torch.from_numpy(arr[i].reshape(1, -1) if flatten else arr[i : i + 1])
        for i in range(n_cpu_runs)
    ]
    cpu_p = [torch.tensor([p_arr[i]], dtype=torch.float32) for i in range(n_cpu_runs)]

    for x, p in zip(cpu_x[:20], cpu_p[:20]):
        _ = model_cpu(x, p)
    t0 = time.perf_counter()
    for x, p in zip(cpu_x, cpu_p):
        _ = model_cpu(x, p)
    # 加上单局面 PeSTO 约 0.047 ms 开销以如实反映端到端 CPU 耗时
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu_runs + 0.0472

    gpu_pos_per_s = 0.0
    gpu_ms = 0.0
    if device.type == "cuda":
        model.to(device).eval()
        bs = min(1024, len(X_sample))
        bx = torch.from_numpy(
            X_sample[:bs].astype(np.float32).reshape(bs, -1)
            if flatten
            else X_sample[:bs].astype(np.float32)
        ).to(device)
        bp = torch.from_numpy(pst_sample[:bs].astype(np.float32)).to(device)
        for _ in range(10):
            _ = model(bx, bp)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(bx, bp)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gpu_pos_per_s = (bs * 50) / dt
        gpu_ms = 1000.0 / gpu_pos_per_s

    return {
        "cpu_ms_per_pos": round(cpu_ms, 4),
        "cpu_pos_per_sec": round(1000.0 / max(cpu_ms, 1e-6), 1),
        "gpu_ms_per_pos": round(gpu_ms, 5),
        "gpu_pos_per_sec": round(gpu_pos_per_s, 1),
    }


def train_residual_model(
    model: ResidualChessEval,
    model_name: str,
    display_name: str,
    splits: dict[str, np.ndarray],
    pst_splits: dict[str, np.ndarray],
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    res_l2_weight: float = 5e-4,
    patience: int = 8,
    checkpoint_path: Path | None = None,
) -> tuple[dict, list[dict]]:
    set_seed(SEED)
    device = get_device()
    model = model.to(device)
    n_params = count_parameters(model)

    train_loader = ResidualBatchLoader(
        splits["X_train"], pst_splits["train"], splits["y_train"],
        batch_size=DEFAULT_BATCH_SIZE, shuffle=True, flatten=model.flatten, device=device, seed=SEED,
    )
    val_loader = ResidualBatchLoader(
        splits["X_val"], pst_splits["val"], splits["y_val"],
        batch_size=DEFAULT_BATCH_SIZE * 2, shuffle=False, flatten=model.flatten, device=device, seed=SEED,
    )
    test_loader = ResidualBatchLoader(
        splits["X_test"], pst_splits["test"], splits["y_test"],
        batch_size=DEFAULT_BATCH_SIZE * 2, shuffle=False, flatten=model.flatten, device=device, seed=SEED,
    )

    mse = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    print(
        f"\n=== 开始训练 {display_name} ({model_name}) | 参数量={n_params:,} | "
        f"alpha={model.alpha} | lr={lr} | wd={weight_decay} | res_l2={res_l2_weight} ===",
        flush=True,
    )
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_tr = 0
        for xb, pb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            y_hat, delta = model.forward_with_residual(xb, pb)
            loss = mse(y_hat, yb) + res_l2_weight * torch.mean(delta * delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            bs = len(yb)
            loss_sum += float(loss.item()) * bs
            n_tr += bs

        train_loss = loss_sum / max(n_tr, 1)
        val_pred, val_mse = predict_residual(model, val_loader)
        val_rmse = float(np.sqrt(val_mse))
        val_mae = float(np.mean(np.abs(val_pred - splits["y_val"])))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        ep_t = time.perf_counter() - t_ep
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_mse": round(val_mse, 6),
                "val_rmse": round(val_rmse, 5),
                "val_mae": round(val_mae, 5),
                "lr": round(cur_lr, 7),
                "epoch_time_s": round(ep_t, 2),
            }
        )
        improved = val_rmse < best_val_rmse - 1e-5
        if improved:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epoch == epochs:
            mark = "*" if improved else " "
            print(
                f"  Epoch {epoch:02d}/{epochs} {mark} | train_loss={train_loss:.5f} | "
                f"val_rmse={val_rmse:.5f} | val_mae={val_mae:.5f} | lr={cur_lr:.2e} | {ep_t:.2f}s",
                flush=True,
            )
        if no_improve >= patience:
            print(f"  [早停] 于第 {epoch} 轮停止（最优轮={best_epoch}）。", flush=True)
            break

    train_s = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        torch.save(
            {
                "model_name": model_name,
                "model_type": "residual_eval",
                "model_config": model.config,
                "state_dict": best_state,
                "best_val_rmse": best_val_rmse,
                "best_epoch": best_epoch,
                "seed": SEED,
            },
            checkpoint_path,
        )

    test_pred, _ = predict_residual(model, test_loader)
    test_metrics = compute_eval_metrics(
        splits["y_test"], test_pred, splits["cp_test"], splits["is_mate_test"]
    )
    bench = benchmark_residual_model(
        model, splits["X_test"], pst_splits["test"], flatten=model.flatten, device=device
    )

    summary = {
        "model": model_name,
        "model_type": "residual_eval",
        "backbone_type": model.backbone_type,
        "display_name": display_name,
        "category": "神经-符号残差蒸馏",
        "feature_desc": "PeSTO物理先验 + 原始棋盘残差修正",
        "params": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_rmse": round(best_val_rmse, 5),
        "train_time_s": train_s,
        "lr": lr,
        "weight_decay": weight_decay,
        "res_l2_weight": res_l2_weight,
        "alpha": model.alpha,
        "model_config": model.config,
        **bench,
        **test_metrics,
    }
    print(f"=== {display_name} 测试集汇总 ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "model_config"}, indent=2, ensure_ascii=False), flush=True)
    return summary, history


@torch.inference_mode()
def run_ood_probe_check(models_dict: dict[str, ResidualChessEval]) -> list[dict]:
    """用之前的 OOD 缺后探针与 Game 1 送象局面检验残差模型是否彻底消除 OOD 盲区。"""
    b = chess.Board()
    for san in ["e4","e5","Nf3","Nc6","Bc4","Bc5","d3","Bb4+","c3","Bd6","Qc2","Nf6","a4","O-O","h4","h6"]:
        b.push_san(san)

    cases = [
        ("Game1 均势局面 (9.Bf4 前)", b.copy()),
        ("Game1 9.Bf4 exf4 (白净少一象)", None),
        ("Game1 9.O-O (正常短易位)", None),
        ("极限探针：初始开局少白后", chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")),
    ]
    b_bf4 = b.copy()
    b_bf4.push_san("Bf4")
    b_bf4.push_san("exf4")
    cases[1] = ("Game1 9.Bf4 exf4 (白净少一象)", b_bf4)

    b_oo = b.copy()
    b_oo.push_san("O-O")
    cases[2] = ("Game1 9.O-O (正常短易位)", b_oo)

    device = get_device()
    rows = []
    print("\n=== OOD 盲区修复受控探针检验 ===", flush=True)
    for label, brd in cases:
        pst_cp = evaluate_board_pst_cp(brd)
        planes = board_to_planes(brd).astype(np.float32)
        rec = {"case": label, "pst_cp": round(pst_cp, 1)}
        msg = f"  {label:30s} | PST={pst_cp:+7.1f} cp"
        for name, m in models_dict.items():
            m = m.to(device).eval()
            x = torch.from_numpy(planes.reshape(1, -1) if m.flatten else planes[None]).to(device)
            p = torch.tensor([pst_cp], dtype=torch.float32, device=device)
            y_hat = float(m(x, p).item())
            s_cp = float(m.predict_cp(x, p).item())
            rec[f"{name}_y"] = round(y_hat, 4)
            rec[f"{name}_cp"] = round(s_cp, 1)
            msg += f" | {name}={y_hat:+.3f} ({s_cp:+.0f} cp)"
        print(msg, flush=True)
        rows.append(rec)
    return rows


def main() -> None:
    set_seed(SEED)
    print("[残差蒸馏] 加载统一数据集缓存并向量化计算 PeSTO 先验分...", flush=True)
    splits = load_cached_splits()
    t0 = time.perf_counter()
    pst_splits = {
        "train": evaluate_planes_pst_cp(splits["X_train"]),
        "val": evaluate_planes_pst_cp(splits["X_val"]),
        "test": evaluate_planes_pst_cp(splits["X_test"]),
    }
    print(f"[残差蒸馏] 30 万样本 PeSTO 先验计算完成（耗时 {time.perf_counter() - t0:.2f}s）。", flush=True)

    results = []
    histories = {}
    trained_models = {}

    # 1. NNUE-MLP 残差蒸馏版
    nnue_res = ResidualChessEval(
        backbone_type="nnue_mlp",
        backbone_config={
            "hidden_dims": [1024, 256, 64],
            "activation": "leaky_relu",
            "dropout": 0.10,
            "use_layernorm": True,
        },
        alpha=2.5,
    )
    s_nnue, h_nnue = train_residual_model(
        model=nnue_res,
        model_name="NNUE_MLP_Residual",
        display_name="NNUE-MLP 残差蒸馏版 (PeSTO+LeakyReLU)",
        splits=splits,
        pst_splits=pst_splits,
        epochs=30,
        lr=2e-3,
        weight_decay=5e-4,
        res_l2_weight=5e-4,
        patience=8,
        checkpoint_path=CHECKPOINTS_DIR / "nnue_mlp_residual_best.pt",
    )
    results.append(s_nnue)
    histories["NNUE_MLP_Residual"] = h_nnue
    trained_models["NNUE_Res"] = nnue_res

    # 2. ResNet-CNN 残差蒸馏版（主算法升级版）
    resnet_res = ResidualChessEval(
        backbone_type="resnet_cnn",
        backbone_config={
            "channels": 64,
            "num_blocks": 8,
            "use_se": True,
            "head_channels": 8,
            "head_hidden": 128,
            "dropout": 0.05,
        },
        alpha=2.5,
    )
    s_res, h_res = train_residual_model(
        model=resnet_res,
        model_name="ResNet_CNN_Residual",
        display_name="ResNet-CNN 残差蒸馏版 (PeSTO+8块SE)",
        splits=splits,
        pst_splits=pst_splits,
        epochs=30,
        lr=1e-3,
        weight_decay=1e-4,
        res_l2_weight=5e-4,
        patience=8,
        checkpoint_path=CHECKPOINTS_DIR / "resnet_cnn_residual_best.pt",
    )
    results.append(s_res)
    histories["ResNet_CNN_Residual"] = h_res
    trained_models["ResNet_Res"] = resnet_res

    # OOD 受控探针检验
    probe_rows = run_ood_probe_check(trained_models)

    # 落盘
    (METRICS_DIR / "dl_residual_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "model_config"} for r in results]
    ).to_csv(METRICS_DIR / "dl_residual_metrics.csv", index=False, encoding="utf-8-sig")
    (METRICS_DIR / "dl_residual_history.json").write_text(
        json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (METRICS_DIR / "ood_probe_residual.json").write_text(
        json.dumps(probe_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[完成] 方案 A 双主线残差蒸馏模型训练与 OOD 探针检验全部完成！", flush=True)


if __name__ == "__main__":
    main()
