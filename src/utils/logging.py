"""
Structured Logging Utility for AMRL Framework.

Purpose:
    Provide a consistent, configurable logging setup across all modules.
    Supports:
    - Console logging with color-coded levels
    - File logging for persistent experiment records
    - JSON logging for machine-readable experiment tracking
    - Research log for paper writing

Why Custom Logger?
    - Consistent format across all modules
    - Experiment-level log files (one file per run)
    - JSON mode for easy parsing with pandas later
    - No external dependency (stdlib logging)

Example Usage:
    >>> setup_logging("logs/experiment_001.log")
    >>> logger = get_logger("amra.training")
    >>> logger.info("Training started")
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    log_file: Optional[str] = None,
    level: str = "INFO",
    json_file: Optional[str] = None,
) -> None:
    """Configure global logging for the framework.

    Args:
        log_file: Path to write logs to (in addition to console).
        level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR").
        json_file: Optional path for JSON-format logs (machine-readable).
    """
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    log_level = level_map.get(level.upper(), logging.INFO)

    # Root logger
    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()

    # Console handler
    console_fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(console_fmt, datefmt="%H:%M:%S"))
    root.addHandler(console_handler)

    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(log_level)
        file_fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        file_handler.setFormatter(logging.Formatter(file_fmt))
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Get a named logger.

    Args:
        name: Logger name (e.g., "amra.training").

    Returns:
        Configured Logger instance.
    """
    return logging.getLogger(name)


def log_config(config_dict: dict, logger: Optional[logging.Logger] = None) -> None:
    """Log configuration dictionary in a readable format.

    Args:
        config_dict: Configuration to log.
        logger: Logger to use (uses root logger if None).
    """
    if logger is None:
        logger = logging.getLogger()

    logger.info("Configuration:")
    for key, val in config_dict.items():
        logger.info(f"  {key}: {val}")


class ExperimentLogger:
    """Tracks experiment metrics across training for paper results.

    Maintains a record of all metrics per episode/epoch for:
    1. Training curves (for paper figures)
    2. Final results table
    3. Reproducibility (seed, config, metrics all in one file)
    """

    def __init__(self, experiment_name: str, log_dir: str = "logs") -> None:
        """Initialize the experiment logger.

        Args:
            experiment_name: Name for this experiment run.
            log_dir: Directory to save experiment logs.
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"{experiment_name}_{timestamp}.jsonl"

        self.records = []

    def log(self, step: int, phase: str, metrics: dict) -> None:
        """Log metrics for a single step.

        Args:
            step: Current step/episode number.
            phase: Training phase ("phase1", "phase2", "phase3", "eval").
            metrics: Dictionary of metric name → value.
        """
        record = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "phase": phase,
            **{k: float(v) if isinstance(v, (int, float)) else v for k, v in metrics.items()},
        }
        self.records.append(record)

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def get_history(self, phase: Optional[str] = None, metric: Optional[str] = None):
        """Retrieve logged history.

        Args:
            phase: Filter by phase (None = all phases).
            metric: Specific metric to extract (None = all metrics).

        Returns:
            List of record dicts, or list of values if metric is specified.
        """
        records = self.records
        if phase:
            records = [r for r in records if r.get("phase") == phase]
        if metric:
            return [r[metric] for r in records if metric in r]
        return records

    def save_summary(self, final_metrics: dict) -> None:
        """Save a summary JSON with final results.

        Args:
            final_metrics: Final evaluation metrics for the paper table.
        """
        summary = {
            "experiment_name": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "total_steps_logged": len(self.records),
            "final_metrics": final_metrics,
        }
        summary_path = self.log_dir / f"{self.experiment_name}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
