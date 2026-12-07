"""
utils.py — 随机种子固定、唯一可训练参数去重计数、JSON 持久化与设备工具
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Any, Set

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证实验严格可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_unique_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    按底层张量内存指针 (data_ptr) 去重统计模型唯一可训练参数量：
    - 确保 Weight Tying（如源/目 Embedding 与输出分类头共享权重）只计数一次；
    - 同时拆分 Embedding 参数量与非嵌入（主干网络）参数量，便于透明汇报。
    """
    emb_ptrs: Set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    emb_ptrs.add(p.data_ptr())

    seen_ptrs: Set[int] = set()
    total_params = 0
    embedding_params = 0
    non_embedding_params = 0

    for p in model.parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        n = p.numel()
        total_params += n
        if ptr in emb_ptrs:
            embedding_params += n
        else:
            non_embedding_params += n

    return {
        "total_unique_params": total_params,
        "embedding_params": embedding_params,
        "non_embedding_params": non_embedding_params,
        "total_m": round(total_params / 1e6, 4),
        "embedding_m": round(embedding_params / 1e6, 4),
        "non_embedding_m": round(non_embedding_params / 1e6, 4),
    }


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """精确计时器（GPU 环境下自动同步 CUDA 流，避免异步计时失真）。"""

    def __init__(self, use_cuda: bool = False):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.start_time = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        if self.use_cuda:
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        if self.use_cuda:
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.start_time
