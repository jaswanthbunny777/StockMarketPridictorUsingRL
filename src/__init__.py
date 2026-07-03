"""
AMRL — Adaptive Market Representation Learning Framework.

A research-grade implementation of adaptive technical indicator optimization
using Meta-Reinforcement Learning for stock market prediction.

Modules:
    data:        Data acquisition, preprocessing, and PyTorch datasets
    indicators:  Dynamic technical indicators with parameterized windows
    models:      Neural network architectures (Market Encoder, AMRA, TFT, Trading Agent)
    environment: Gymnasium-compatible trading environment and portfolio simulator
    training:    Phased training scripts
    evaluation:  Metrics, backtesting, and baseline comparisons
    utils:       Shared utilities (config, logging, reproducibility, visualization)

Author: AMRL Research Team
Version: 0.1.0
"""

__version__ = "0.1.0"
