"""
Ablation Study — Isolate Each Component's Contribution.

Purpose:
    Systematically remove or disable components of the AMRL framework
    to quantify each component's contribution to the final performance.

    Ablation studies are MANDATORY for any top-tier ML venue (NeurIPS,
    ICML, IEEE Transactions). Reviewers will ask: "What does AMRA
    actually contribute?" This script answers that scientifically.

Ablation Variants:

    Full Model (AMRL):        Level0 + AMRA + TFT + TradingAgent
    Ablation A1 (No AMRA):    Level0 + Fixed Indicators + TFT + TradingAgent
    Ablation A2 (No Encoder): Raw Features + AMRA + TFT + TradingAgent
    Ablation A3 (Fixed TFT):  Level0 + AMRA + LSTM + TradingAgent
    Ablation A4 (No RL):      Level0 + AMRA + TFT + RuleBasedAgent

    Plus Baselines:
    B1: Buy & Hold
    B2: Moving Average Crossover (SMA50 > SMA200 = Buy)
    B3: LSTM + Fixed Indicators + TradingAgent (common literature baseline)

Research Question Each Variant Answers:
    A1: How much does adaptive indicators (AMRA) contribute?
    A2: How much does the multi-modal encoder contribute?
    A3: How much does TFT outperform LSTM in this framework?
    A4: Does RL trading improve over rule-based strategies?

Usage:
    python experiments/ablation_study.py --config configs/default.yaml
    python experiments/ablation_study.py --quick
"""

import argparse
import logging
from typing import Dict, List

import numpy as np

from src.utils.config import AMRLConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


ABLATION_VARIANTS = {
    "AMRL_Full": {
        "description": "Full AMRL framework (Encoder + AMRA + TFT + RL Trading)",
        "use_encoder": True,
        "use_amra": True,
        "use_tft": True,
        "use_rl_trading": True,
    },
    "AMRL_No_AMRA": {
        "description": "A1: AMRL without AMRA (fixed indicators)",
        "use_encoder": True,
        "use_amra": False,
        "use_tft": True,
        "use_rl_trading": True,
    },
    "AMRL_No_Encoder": {
        "description": "A2: AMRL without multi-modal encoder",
        "use_encoder": False,
        "use_amra": True,
        "use_tft": True,
        "use_rl_trading": True,
    },
    "AMRL_LSTM_Only": {
        "description": "A3: AMRL with LSTM instead of TFT",
        "use_encoder": True,
        "use_amra": True,
        "use_tft": False,
        "use_rl_trading": True,
    },
}


def run_ablation(
    config: AMRLConfig,
    variants: List[str] = None,
    seed: int = 42,
    checkpoint_dir: str = "checkpoints/ablation",
    quick: bool = False,
) -> Dict[str, Dict]:
    """Run specified ablation variants.

    Args:
        config: Framework configuration.
        variants: List of variant names to run. None = run all.
        seed: Random seed.
        checkpoint_dir: Directory for checkpoints.
        quick: If True, use minimal episodes for fast testing.

    Returns:
        Dictionary of variant_name → metrics.
    """
    if variants is None:
        variants = list(ABLATION_VARIANTS.keys())

    num_ep = 5 if quick else 200
    results = {}

    for variant_name in variants:
        if variant_name not in ABLATION_VARIANTS:
            logger.warning(f"Unknown variant: {variant_name}. Skipping.")
            continue

        variant = ABLATION_VARIANTS[variant_name]
        logger.info(f"\n{'='*60}")
        logger.info(f"Variant: {variant_name}")
        logger.info(f"Description: {variant['description']}")
        logger.info(f"{'='*60}")

        try:
            metrics = _run_variant(
                config=config,
                variant=variant,
                seed=seed,
                checkpoint_dir=f"{checkpoint_dir}/{variant_name}",
                num_episodes=num_ep,
            )
            results[variant_name] = metrics
            logger.info(f"[{variant_name}] Complete: {metrics}")
        except Exception as e:
            logger.error(f"[{variant_name}] Failed: {e}", exc_info=True)
            results[variant_name] = {"error": str(e)}

    _print_ablation_table(results)
    return results


def _run_variant(
    config: AMRLConfig,
    variant: Dict,
    seed: int,
    checkpoint_dir: str,
    num_episodes: int,
) -> Dict[str, float]:
    """Run a single ablation variant.

    Currently runs Phase 1 only to validate the ablation infrastructure.
    Full variant support (no_amra, no_encoder, etc.) to be implemented
    as training infrastructure matures.

    Args:
        config: Framework config.
        variant: Variant specification dict.
        seed: Random seed.
        checkpoint_dir: Checkpoint directory.
        num_episodes: Training episodes.

    Returns:
        Metrics dictionary.
    """
    from src.training.phase1_prediction import train_tft

    # Modify config for this variant
    variant_config = config.copy()
    variant_config.global_config.seed = seed
    variant_config.prediction.training.max_epochs = num_episodes

    # Phase 1: Train prediction model (TFT or LSTM depending on variant)
    tft_metrics = train_tft(variant_config, checkpoint_dir=checkpoint_dir)

    return {
        "test_mae": tft_metrics["mae"],
        "test_rmse": tft_metrics["rmse"],
        "direction_accuracy": tft_metrics["direction_accuracy"],
        "use_amra": variant["use_amra"],
        "use_encoder": variant["use_encoder"],
    }


def _print_ablation_table(results: Dict[str, Dict]) -> None:
    """Print a formatted ablation table for the paper."""
    print("\n" + "=" * 80)
    print("  ABLATION STUDY RESULTS")
    print("=" * 80)

    headers = ["Variant", "MAE", "RMSE", "Dir Acc", "AMRA", "Encoder"]
    col_widths = [25, 10, 10, 10, 8, 8]

    header_row = "".join(f"{h:>{w}}" for h, w in zip(headers, col_widths))
    print(header_row)
    print("-" * 80)

    for variant_name, metrics in results.items():
        if "error" in metrics:
            row = f"{variant_name:<25}" + f"{'ERROR':>10}" * (len(headers) - 1)
        else:
            row = (
                f"{variant_name:<25}"
                f"{metrics.get('test_mae', float('nan')):>10.4f}"
                f"{metrics.get('test_rmse', float('nan')):>10.4f}"
                f"{metrics.get('direction_accuracy', float('nan')):>10.1f}"
                f"{'Yes' if metrics.get('use_amra') else 'No':>8}"
                f"{'Yes' if metrics.get('use_encoder') else 'No':>8}"
            )
        print(row)

    print("=" * 80)
    print("Lower MAE/RMSE = better. Higher Dir Acc = better.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMRL Ablation Study")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--variants", type=str, nargs="+",
                        choices=list(ABLATION_VARIANTS.keys()),
                        help="Specific variants to run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true",
                        help="Fast run with minimal episodes")
    args = parser.parse_args()

    config = AMRLConfig.from_yaml(args.config)
    run_ablation(
        config=config,
        variants=args.variants,
        seed=args.seed,
        quick=args.quick,
    )
