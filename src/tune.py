"""四组超参数控制变量与结构消融实验脚本（覆盖 NNUE-MLP 与 ResNet-CNN 双主线）。

四组严格控制变量实验（统一 15 epochs、seed=42、相同 240k/30k/30k 划分）：
  - Group 1（学习率与调度器）: lr ∈ {3e-4, 1e-3, 3e-3} + Cosine vs ReduceLROnPlateau
  - Group 2（网络容量：宽度/深度）:
      * NNUE-MLP 隐藏宽度: (256,64,32) vs (512,128,32) vs (1024,256,64)
      * ResNet-CNN 深度/通道: 3块×48通 vs 6块×64通 vs 8块×64通
  - Group 3（激活函数与 SE 注意力模块消融）:
      * NNUE-MLP 激活函数: SCReLU vs ReLU vs LeakyReLU
      * ResNet-CNN 通道注意力: 有 SE-Block vs 无 SE-Block
  - Group 4（正则化强度与损失函数消融）:
      * NNUE-MLP: 无正则化 vs 标准正则 vs 强正则 vs Huber(SmoothL1)
      * ResNet-CNN: 标准正则 vs 强正则 vs Huber(SmoothL1)

执行方式:
    python -u -m src.tune
"""

from __future__ import annotations

import json
import time

import pandas as pd
import torch

from src.config import CHECKPOINTS_DIR, DEFAULT_BATCH_SIZE, METRICS_DIR, SEED, set_seed
from src.dataset import load_cached_splits
from src.models.mlp_nnue import NNUEMLP
from src.models.resnet_cnn import ResNetChessEval
from src.train_dl import train_and_evaluate_model

TUNE_EPOCHS = 15
TUNE_PATIENCE = 5


def _save_progress(records: list[dict], histories: dict[str, list[dict]]) -> None:
    json_path = METRICS_DIR / "tuning_results.json"
    csv_path = METRICS_DIR / "tuning_results.csv"
    hist_path = METRICS_DIR / "tuning_histories.json"

    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    flat_rows = [{k: v for k, v in r.items() if k != "model_config"} for r in records]
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    hist_path.write_text(json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8")


def run_tuning() -> None:
    set_seed(SEED)
    t_all = time.perf_counter()
    print("[超参调优] 加载统一数据集缓存...", flush=True)
    splits = load_cached_splits()

    # 缓存已运行实验，便于跨组复用锚点（避免重复训练完全相同配置）
    cache_summary: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {}
    all_records: list[dict] = []

    def run_or_reuse(
        exp_id: str,
        group: str,
        group_cn: str,
        label: str,
        arch: str,
        model_builder,
        flatten: bool,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_name: str = "cosine",
        loss_name: str = "mse",
        reuse_from: str | None = None,
    ) -> dict:
        if reuse_from is not None and reuse_from in cache_summary:
            base = dict(cache_summary[reuse_from])
            rec = {
                **base,
                "exp_id": exp_id,
                "group": group,
                "group_cn": group_cn,
                "variant_label": label,
                "arch": arch,
                "reused_from": reuse_from,
            }
            all_records.append(rec)
            print(
                f"  [复用锚点 {reuse_from}] {group} | {label} -> "
                f"Val RMSE={rec['best_val_rmse']:.5f}, Test RMSE={rec['rmse_tanh']:.5f}",
                flush=True,
            )
            _save_progress(all_records, histories)
            return rec

        model = model_builder()
        summary, hist = train_and_evaluate_model(
            model=model,
            model_name=exp_id,
            model_type=arch,
            display_name=f"[{group}] {label}",
            splits=splits,
            flatten=flatten,
            epochs=TUNE_EPOCHS,
            batch_size=DEFAULT_BATCH_SIZE,
            lr=lr,
            weight_decay=weight_decay,
            scheduler_name=scheduler_name,
            loss_name=loss_name,
            patience=TUNE_PATIENCE,
            seed=SEED,
            checkpoint_path=None,
            run_benchmark=False,
            verbose=True,
        )
        rec = {
            **summary,
            "exp_id": exp_id,
            "group": group,
            "group_cn": group_cn,
            "variant_label": label,
            "arch": arch,
            "reused_from": "",
        }
        cache_summary[exp_id] = summary
        histories[exp_id] = hist
        all_records.append(rec)
        _save_progress(all_records, histories)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return rec

    # ==================== Group 1: 学习率与调度策略 (NNUE-MLP) ====================
    print("\n================ Group 1: 学习率与调度器对比 (NNUE-MLP) ================", flush=True)
    run_or_reuse(
        exp_id="G1_lr_3e-4_cos",
        group="G1_LR_Scheduler",
        group_cn="组1：学习率与调度器",
        label="lr=3e-4 + Cosine",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.05),
        flatten=True,
        lr=3e-4,
        scheduler_name="cosine",
    )
    run_or_reuse(
        exp_id="G1_lr_1e-3_cos",
        group="G1_LR_Scheduler",
        group_cn="组1：学习率与调度器",
        label="lr=1e-3 + Cosine (基准)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.05),
        flatten=True,
        lr=1e-3,
        scheduler_name="cosine",
    )
    run_or_reuse(
        exp_id="G1_lr_3e-3_cos",
        group="G1_LR_Scheduler",
        group_cn="组1：学习率与调度器",
        label="lr=3e-3 + Cosine",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.05),
        flatten=True,
        lr=3e-3,
        scheduler_name="cosine",
    )
    run_or_reuse(
        exp_id="G1_lr_1e-3_plateau",
        group="G1_LR_Scheduler",
        group_cn="组1：学习率与调度器",
        label="lr=1e-3 + Plateau",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.05),
        flatten=True,
        lr=1e-3,
        scheduler_name="plateau",
    )

    # ==================== Group 2: 网络容量（宽度与深度） ====================
    print("\n================ Group 2: 网络容量对比 (NNUE-MLP & ResNet-CNN) ================", flush=True)
    run_or_reuse(
        exp_id="G2_nnue_256",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="NNUE 窄网络 (256-64-32)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(256, 64, 32), activation="screlu", dropout=0.05),
        flatten=True,
    )
    run_or_reuse(
        exp_id="G2_nnue_512",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="NNUE 标准 (512-128-32)",
        arch="nnue_mlp",
        model_builder=None,
        flatten=True,
        reuse_from="G1_lr_1e-3_cos",
    )
    run_or_reuse(
        exp_id="G2_nnue_1024",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="NNUE 宽网络 (1024-256-64)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(1024, 256, 64), activation="screlu", dropout=0.05),
        flatten=True,
    )
    run_or_reuse(
        exp_id="G2_resnet_3b48c",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="ResNet 轻量 (3块×48通+SE)",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=48, num_blocks=3, use_se=True, dropout=0.05),
        flatten=False,
    )
    run_or_reuse(
        exp_id="G2_resnet_6b64c",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="ResNet 标准 (6块×64通+SE)",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=64, num_blocks=6, use_se=True, dropout=0.05),
        flatten=False,
    )
    run_or_reuse(
        exp_id="G2_resnet_8b64c",
        group="G2_Capacity",
        group_cn="组2：网络容量（宽度/深度）",
        label="ResNet 深层 (8块×64通+SE)",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=64, num_blocks=8, use_se=True, dropout=0.05),
        flatten=False,
    )

    # ==================== Group 3: 激活函数与 SE 注意力消融 ====================
    print("\n================ Group 3: 激活函数与 SE 模块消融 ================", flush=True)
    run_or_reuse(
        exp_id="G3_nnue_screlu",
        group="G3_Activation_SE",
        group_cn="组3：激活函数与SE注意力消融",
        label="NNUE SCReLU (基准)",
        arch="nnue_mlp",
        model_builder=None,
        flatten=True,
        reuse_from="G1_lr_1e-3_cos",
    )
    run_or_reuse(
        exp_id="G3_nnue_relu",
        group="G3_Activation_SE",
        group_cn="组3：激活函数与SE注意力消融",
        label="NNUE ReLU",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="relu", dropout=0.05),
        flatten=True,
    )
    run_or_reuse(
        exp_id="G3_nnue_leaky",
        group="G3_Activation_SE",
        group_cn="组3：激活函数与SE注意力消融",
        label="NNUE LeakyReLU",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="leaky_relu", dropout=0.05),
        flatten=True,
    )
    run_or_reuse(
        exp_id="G3_resnet_with_se",
        group="G3_Activation_SE",
        group_cn="组3：激活函数与SE注意力消融",
        label="ResNet 有 SE-Block (基准)",
        arch="resnet_cnn",
        model_builder=None,
        flatten=False,
        reuse_from="G2_resnet_6b64c",
    )
    run_or_reuse(
        exp_id="G3_resnet_no_se",
        group="G3_Activation_SE",
        group_cn="组3：激活函数与SE注意力消融",
        label="ResNet 无 SE-Block",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=64, num_blocks=6, use_se=False, dropout=0.05),
        flatten=False,
    )

    # ==================== Group 4: 正则化强度与损失函数消融 ====================
    print("\n================ Group 4: 正则化与损失函数消融 ================", flush=True)
    run_or_reuse(
        exp_id="G4_nnue_noreg",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="NNUE 无正则 (wd=0, drop=0)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.0),
        flatten=True,
        weight_decay=0.0,
    )
    run_or_reuse(
        exp_id="G4_nnue_stdreg",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="NNUE 标准正则 (wd=1e-4, d=0.05)",
        arch="nnue_mlp",
        model_builder=None,
        flatten=True,
        reuse_from="G1_lr_1e-3_cos",
    )
    run_or_reuse(
        exp_id="G4_nnue_strongreg",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="NNUE 强正则 (wd=1e-3, d=0.15)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.15),
        flatten=True,
        weight_decay=1e-3,
    )
    run_or_reuse(
        exp_id="G4_nnue_huber",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="NNUE Huber 损失 (SmoothL1)",
        arch="nnue_mlp",
        model_builder=lambda: NNUEMLP(hidden_dims=(512, 128, 32), activation="screlu", dropout=0.05),
        flatten=True,
        loss_name="huber",
    )
    run_or_reuse(
        exp_id="G4_resnet_stdreg",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="ResNet 标准正则 (wd=1e-4, d=0.05)",
        arch="resnet_cnn",
        model_builder=None,
        flatten=False,
        reuse_from="G2_resnet_6b64c",
    )
    run_or_reuse(
        exp_id="G4_resnet_strongreg",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="ResNet 强正则 (wd=1e-3, d=0.15)",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=64, num_blocks=6, use_se=True, dropout=0.15),
        flatten=False,
        weight_decay=1e-3,
    )
    run_or_reuse(
        exp_id="G4_resnet_huber",
        group="G4_Reg_Loss",
        group_cn="组4：正则化与损失函数消融",
        label="ResNet Huber 损失 (SmoothL1)",
        arch="resnet_cnn",
        model_builder=lambda: ResNetChessEval(channels=64, num_blocks=6, use_se=True, dropout=0.05),
        flatten=False,
        loss_name="huber",
    )

    elapsed = round(time.perf_counter() - t_all, 1)
    print(f"\n[完成] 全部 4 组共 {len(all_records)} 条超参对比记录已完成（总耗时 {elapsed}s）！", flush=True)


if __name__ == "__main__":
    run_tuning()
