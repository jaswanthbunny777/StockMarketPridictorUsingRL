"""
Reproducibility Utilities for AMRL Framework.

Purpose:
    Ensure deterministic, reproducible results across all experiments by
    controlling random number generators in Python, NumPy, PyTorch, and CUDA.

Why This Exists:
    Reproducibility is a cornerstone of scientific research. Without controlled
    seeding, different runs of the same experiment can produce different results
    due to:
    - Random weight initialization in neural networks
    - Random mini-batch sampling in data loaders
    - Non-deterministic CUDA operations (e.g., atomicAdd in reduction kernels)
    - Random exploration in RL (action sampling from policy distributions)

    For IEEE publication, we must report results as mean ± std across N seeds,
    which requires each individual run to be exactly reproducible.

Inputs:
    seed (int): Master seed for all random number generators.
    deterministic (bool): Whether to force fully deterministic CUDA operations.

Outputs:
    None — modifies global RNG state as a side effect.

Dependencies:
    - random (stdlib)
    - numpy
    - torch

Algorithm:
    1. Set Python's random.seed(seed)
    2. Set numpy.random.seed(seed)
    3. Set torch.manual_seed(seed) — covers CPU and all GPUs
    4. If deterministic: enable torch.backends.cudnn.deterministic,
       disable torch.backends.cudnn.benchmark
    5. Optionally set CUBLAS_WORKSPACE_CONFIG for full determinism

Possible Failure Cases:
    - Some PyTorch operations (e.g., scatter_add, index_add) are inherently
      non-deterministic on CUDA. Setting deterministic=True may cause
      RuntimeErrors for these operations.
    - deterministic=True has a ~10-20% performance penalty on CUDA.

Research Notes:
    - For final results, always use deterministic=False with N=5 seeds
    - For debugging, use deterministic=True to isolate issues
    - The performance penalty of determinism is acceptable during development

Example Usage:
    >>> from src.utils.reproducibility import set_global_seed
    >>> set_global_seed(42, deterministic=True)
    >>> # All subsequent operations will be reproducible
"""

import os
import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set random seed for all relevant libraries to ensure reproducibility.

    This function seeds Python's random module, NumPy, and PyTorch (CPU + CUDA).
    When deterministic=True, it additionally configures CUDA for fully
    deterministic operations at the cost of some performance.

    Args:
        seed: Integer seed value. Must be non-negative.
              Convention: use 42, 123, 456, 789, 1024 for 5-seed experiments.
        deterministic: If True, forces CUDA deterministic mode.
                       Trades ~10-20% GPU performance for exact reproducibility.

    Raises:
        ValueError: If seed is negative.

    Example:
        >>> set_global_seed(42)
        >>> torch.randn(3)  # Will always produce the same values
        tensor([...])
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")

    # 1. Python stdlib random
    random.seed(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch — manual_seed covers CPU + all CUDA devices
    torch.manual_seed(seed)

    # 4. CUDA determinism settings
    if deterministic:
        # CuDNN: use deterministic algorithms, disable auto-tuner
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # PyTorch 2.0+: global deterministic algorithms flag
        # This will raise RuntimeError if a non-deterministic operation is used
        torch.use_deterministic_algorithms(True, warn_only=False)

        # CUBLAS workspace config for deterministic reductions
        # See: https://docs.nvidia.com/cuda/cublas/index.html
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        # Allow CuDNN auto-tuner for performance (non-deterministic)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Get the best available compute device.

    Args:
        prefer_gpu: If True, use CUDA GPU if available.

    Returns:
        torch.device: The selected device ('cuda' or 'cpu').

    Example:
        >>> device = get_device()
        >>> model = model.to(device)
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        # Log GPU info for experiment records
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[AMRL] Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("[AMRL] Using CPU")

    return device


def seed_worker(worker_id: int) -> None:
    """Seed function for PyTorch DataLoader workers.

    When using num_workers > 0 in DataLoader, each worker process gets a
    different random state. This function ensures reproducible data loading
    by seeding each worker based on PyTorch's initial seed.

    Usage:
        DataLoader(
            dataset,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(42),
        )

    Args:
        worker_id: Integer ID of the DataLoader worker (set automatically).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded PyTorch Generator for DataLoader and sampling.

    This generator should be passed to DataLoader and any sampling operations
    to ensure reproducible data ordering.

    Args:
        seed: Integer seed for the generator.

    Returns:
        torch.Generator: A seeded generator instance.

    Example:
        >>> g = create_generator(42)
        >>> loader = DataLoader(dataset, generator=g, worker_init_fn=seed_worker)
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g
