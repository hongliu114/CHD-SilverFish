"""PyTorch Dataset 与高速张量批次加载工具。"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import DATASET_CACHE_PATH, DEFAULT_BATCH_SIZE, SEED


class ChessEvalDataset(Dataset):
    """标准 PyTorch Dataset，按需将 uint8 棋盘张量转为 float32。"""

    def __init__(self, X: np.ndarray, y: np.ndarray, flatten: bool = False):
        self.X = X
        self.y = y.astype(np.float32, copy=False)
        self.flatten = flatten

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.X[idx].astype(np.float32, copy=False))
        if self.flatten:
            x = x.reshape(-1)
        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, y


class FastTensorBatchLoader:
    """向量化批次迭代器：整块持有 uint8 张量（30万样本仅约 330 MB），
    消除 Windows 下 Python 逐样本 __getitem__ 瓶颈，充分发挥 RTX 4060 吞吐。"""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = DEFAULT_BATCH_SIZE,
        shuffle: bool = False,
        flatten: bool = False,
        device: torch.device | None = None,
        seed: int = SEED,
        preload_gpu: bool = True,
    ):
        x_arr = X.reshape(len(X), -1) if flatten else X
        x_tensor = torch.from_numpy(np.ascontiguousarray(x_arr))  # uint8
        y_tensor = torch.from_numpy(np.ascontiguousarray(y.astype(np.float32, copy=False)))
        self.preload = bool(preload_gpu and device is not None and device.type == "cuda")
        if self.preload:
            self.X = x_tensor.to(device)
            self.y = y_tensor.to(device)
        else:
            self.X = x_tensor
            self.y = y_tensor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device
        self.n = len(self.y)
        self._gen = torch.Generator()
        self._gen.manual_seed(seed)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            indices = torch.randperm(self.n, generator=self._gen)
            if self.preload:
                indices = indices.to(self.device)
        else:
            indices = None

        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if indices is not None:
                idx = indices[start:end]
                xb = self.X[idx]
                yb = self.y[idx]
            else:
                xb = self.X[start:end]
                yb = self.y[start:end]

            if self.preload:
                xb = xb.to(dtype=torch.float32)
            elif self.device is not None:
                xb = xb.to(self.device, dtype=torch.float32, non_blocking=True)
                yb = yb.to(self.device, dtype=torch.float32, non_blocking=True)
            else:
                xb = xb.to(dtype=torch.float32)
            yield xb, yb


def load_cached_splits(cache_path=DATASET_CACHE_PATH) -> dict[str, np.ndarray]:
    """加载预处理后的统一 train/val/test 缓存。"""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"未找到缓存数据集 {cache_path}，请先运行 `python -m src.preprocess`。"
        )
    data = np.load(cache_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def build_dataloaders(
    splits: dict[str, np.ndarray],
    batch_size: int = DEFAULT_BATCH_SIZE,
    flatten: bool = False,
    device: torch.device | None = None,
    seed: int = SEED,
) -> tuple[FastTensorBatchLoader, FastTensorBatchLoader, FastTensorBatchLoader]:
    """构造固定随机种子的高速 train / val / test 批次加载器。"""
    train_loader = FastTensorBatchLoader(
        splits["X_train"],
        splits["y_train"],
        batch_size=batch_size,
        shuffle=True,
        flatten=flatten,
        device=device,
        seed=seed,
    )
    val_loader = FastTensorBatchLoader(
        splits["X_val"],
        splits["y_val"],
        batch_size=batch_size * 2,
        shuffle=False,
        flatten=flatten,
        device=device,
        seed=seed,
    )
    test_loader = FastTensorBatchLoader(
        splits["X_test"],
        splits["y_test"],
        batch_size=batch_size * 2,
        shuffle=False,
        flatten=flatten,
        device=device,
        seed=seed,
    )
    return train_loader, val_loader, test_loader
