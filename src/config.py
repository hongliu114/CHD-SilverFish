"""SilverFish 全局路径、超参数、随机种子与中文绘图配置。"""

from __future__ import annotations

import os
import random
from pathlib import Path
import numpy as np

# ===================== 目录路径 =====================
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MATCHES_DIR = OUTPUTS_DIR / "matches"

for _d in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CHECKPOINTS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    MATCHES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ===================== 随机种子 =====================
SEED = 42

# ===================== 数据与特征配置 =====================
HF_DATASET_NAME = "Lichess/chess-position-evaluations"
TOTAL_SAMPLES = 300_000
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

MIN_DEPTH = 20
MAX_MATE_RATIO = 0.08  # 必杀局面占比上限，避免极端样本主导
TANH_SCALE = 400.0
CP_CLIP_FOR_METRICS = 1000.0
SIGN_ACC_THRESHOLD_CP = 100.0

NUM_PLANES = 18  # 12棋子 + 1行棋方 + 4易位权限 + 1过路兵
FLAT_DIM = NUM_PLANES * 8 * 8  # 1152

RAW_SAMPLE_PATH = RAW_DATA_DIR / "lichess_evals_300k.parquet"
DATASET_CACHE_PATH = PROCESSED_DATA_DIR / "dataset_300k.npz"

# ===================== 默认训练配置 =====================
DEFAULT_BATCH_SIZE = 512
DEFAULT_EPOCHS = 25
DEFAULT_PATIENCE = 6
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4

# ===================== 可视化配置 =====================
FIGURE_DPI = 220


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保障严格可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def get_device():
    """优先返回 CUDA 设备。"""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_matplotlib_chinese() -> None:
    """配置 Matplotlib 中文无乱码与学术美观风格。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = FIGURE_DPI
    plt.rcParams["savefig.dpi"] = FIGURE_DPI
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
