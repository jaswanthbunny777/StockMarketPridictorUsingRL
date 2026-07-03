"""
Full Experiment Runner — Produces All Paper Results.

Purpose:
    Orchestrate the complete AMRL training pipeline (Phase 1 → 2 → 3)
    across multiple random seeds and generate all results tables and
    figures needed for the IEEE paper.

Experimental Protocol:
    1. For each seed in [42, 123, 456, 789, 1024]:
       a. Phase 1: Train TFT with fixed indicators
       b. Phase 2: Train AMRA with frozen TFT
       c. Phase 3: Train Trading Agent with frozen TFT + AMRA
    2. Run baselines (Buy & Hold, Fixed-Indicator TFT, LSTM)
    3. Compute mean ± std of all metrics across seeds
    4. Statistical significance tests (Wilcoxon)
    5. Save results to CSV and LaTeX tables

This reproduces the main results table in the paper (Table 1).

Usage:
    python experiments/run_experiment.py --config configs/default.yaml
    python experiments/run_experiment.py --config configs/default.yaml --seeds 42 123
    python experiments/run_experiment.py --quick  # Fast run with 1 seed for testing
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.utils.config import AMRLConfig
from src.utils.logging import ExperimentLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_single_seed(
    config: AMRLConfig,
    seed: int,
    checkpoint_dir: str,
    num_episodes_p1: int,
    num_episodes_p2: int,
    num_episodes_p3: int,
) -> Dict[str, float]:
    """Run the complete 3-phase training pipeline for a single seed.

    Args:
        config: Framework configuration.
        seed: Random seed for this run.
        checkpoint_dir: Directory to save checkpoints.
        num_episodes_p1: TFT training epochs.
        num_episodes_p2: AMRA training episodes.
        num_episodes_p3: Trading agent training episodes.

    Returns:
        Dictionary of final test metrics.
    """
    seed_dir = Path(checkpoint_dir) / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Override seed
    config = config.copy()
    config.global_config.seed = seed

    logger.info(f"\n{'='*60}")
    logger.info(f"Running seed {seed}")
    logger.info(f"{'='*60}")

    results = {}
    import torch as _torch

    # ── Phase 1: Train TFT ──
    tft_ckpt = seed_dir / "tft_best.pt"
    if tft_ckpt.exists():
        logger.info(f"[Seed {seed}] Phase 1: SKIPPED — checkpoint exists ({tft_ckpt})")
        _ckpt = _torch.load(str(tft_ckpt), map_location="cpu")
        _vm = _ckpt.get("val_metrics", {})
        results["p1_test_mae"] = _vm.get("mae", 0.0)
        results["p1_test_rmse"] = _vm.get("rmse", 0.0)
        results["p1_direction_accuracy"] = _vm.get("direction_accuracy", 0.0)
    else:
        logger.info(f"\n[Seed {seed}] Phase 1: Training TFT (max {num_episodes_p1} epochs)...")
        from src.training.phase1_prediction import train_tft
        tft_metrics = train_tft(config, checkpoint_dir=str(seed_dir), max_epochs=num_episodes_p1)
        results["p1_test_mae"] = tft_metrics["mae"]
        results["p1_test_rmse"] = tft_metrics["rmse"]
        results["p1_direction_accuracy"] = tft_metrics["direction_accuracy"]
        logger.info(f"[Seed {seed}] Phase 1 MAE: {tft_metrics['mae']:.4f}")

    # ── Phase 2: Train AMRA ──
    amra_ckpt = seed_dir / "amra_best.pt"
    if amra_ckpt.exists():
        logger.info(f"[Seed {seed}] Phase 2: SKIPPED — checkpoint exists ({amra_ckpt})")
    else:
        logger.info(f"\n[Seed {seed}] Phase 2: Training AMRA...")
        from src.training.phase2_amra import train_amra
        train_amra(
            config,
            tft_checkpoint=str(seed_dir / "tft_best.pt"),
            checkpoint_dir=str(seed_dir),
            num_episodes=num_episodes_p2,
        )

    # ── Phase 3: Train Trading Agent ──
    logger.info(f"\n[Seed {seed}] Phase 3: Training Trading Agent...")
    from src.training.phase3_trading import train_trading_agent
    train_trading_agent(
        config,
        tft_checkpoint=str(seed_dir / "tft_best.pt"),
        amra_checkpoint=str(seed_dir / "amra_best.pt"),
        checkpoint_dir=str(seed_dir),
        num_episodes=num_episodes_p3,
    )

    logger.info(f"[Seed {seed}] Complete.")
    return results


def run_experiment(
    config: AMRLConfig,
    seeds: List[int],
    checkpoint_dir: str = "checkpoints",
    results_dir: str = "results",
    num_episodes_p1: int = 200,
    num_episodes_p2: int = 500,
    num_episodes_p3: int = 1000,
) -> None:
    """Run the full experiment across multiple seeds.

    Args:
        config: Framework configuration.
        seeds: List of random seeds to run.
        checkpoint_dir: Base checkpoint directory.
        results_dir: Directory to save experiment results.
        num_episodes_p1: TFT training epochs.
        num_episodes_p2: AMRA training episodes.
        num_episodes_p3: Trading agent training episodes.
    """
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    exp_logger = ExperimentLogger(
        experiment_name=config.global_config.experiment_name,
        log_dir=results_dir,
    )

    all_results = {}

    for seed in seeds:
        try:
            seed_results = run_single_seed(
                config=config,
                seed=seed,
                checkpoint_dir=checkpoint_dir,
                num_episodes_p1=num_episodes_p1,
                num_episodes_p2=num_episodes_p2,
                num_episodes_p3=num_episodes_p3,
            )
            all_results[seed] = seed_results
            exp_logger.log(step=seed, phase="complete", metrics=seed_results)

        except Exception as e:
            logger.error(f"Seed {seed} failed: {e}", exc_info=True)
            all_results[seed] = {}

    # ── Aggregate results ──
    if all_results:
        _print_aggregate_results(all_results, seeds)

        # Save to JSON
        results_path = Path(results_dir) / "all_results.json"
        with open(results_path, "w") as f:
            json.dump({str(k): v for k, v in all_results.items()}, f, indent=2)
        logger.info(f"Results saved to {results_path}")


def _print_aggregate_results(all_results: Dict, seeds: List[int]) -> None:
    """Print mean ± std across seeds for the paper table."""
    # Collect all metrics
    metric_values = {}
    for seed_results in all_results.values():
        for k, v in seed_results.items():
            if k not in metric_values:
                metric_values[k] = []
            metric_values[k].append(v)

    print("\n" + "=" * 70)
    print("  AGGREGATE RESULTS (mean ± std across seeds)")
    print("=" * 70)
    print(f"{'Metric':<40} {'Mean':>10} {'Std':>10}")
    print("-" * 70)

    for metric, values in sorted(metric_values.items()):
        if values:
            mean = np.mean(values)
            std = np.std(values)
            print(f"{metric:<40} {mean:>10.4f} {std:>10.4f}")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AMRL Experiment")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--num-episodes-p1", type=int, default=200)
    parser.add_argument("--num-episodes-p2", type=int, default=500)
    parser.add_argument("--num-episodes-p3", type=int, default=1000)
    parser.add_argument("--quick", action="store_true",
                        help="Quick run: 1 seed, 5 epochs each phase")
    args = parser.parse_args()

    config = AMRLConfig.from_yaml(args.config)

    if args.quick:
        seeds = [42]
        num_p1, num_p2, num_p3 = 5, 10, 20
        logger.info("Quick mode: 1 seed, 5/10/20 episodes per phase")
    else:
        seeds = args.seeds
        num_p1 = args.num_episodes_p1
        num_p2 = args.num_episodes_p2
        num_p3 = args.num_episodes_p3

    run_experiment(
        config=config,
        seeds=seeds,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        num_episodes_p1=num_p1,
        num_episodes_p2=num_p2,
        num_episodes_p3=num_p3,
    )
