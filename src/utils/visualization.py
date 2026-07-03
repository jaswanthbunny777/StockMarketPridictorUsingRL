"""
Visualization Utilities for AMRL Framework.

Purpose:
    Generate all figures needed for the IEEE research paper using
    matplotlib. Clean, publication-quality plots with consistent styling.

    Figures generated:
    F1. Training curves (Phase 1 TFT loss, Phase 2 AMRA reward, Phase 3 Sharpe)
    F2. Portfolio equity curves (AMRL vs baselines)
    F3. AMRA action heatmap (indicator parameters over time)
    F4. TFT attention visualization (interpretability)
    F5. Ablation study bar chart
    F6. Variable importance over time (VSN weights)

Why Matplotlib (not plotly)?
    - Matplotlib generates vector PDFs suitable for IEEE journals
    - No JavaScript/browser dependency for CI
    - Fine-grained control over every visual element
    - Academic standard (80% of ML papers use matplotlib)

Dependencies:
    - matplotlib
    - numpy
    - pandas (optional, for DataFrames)

Example Usage:
    >>> from src.utils.visualization import PaperPlotter
    >>> plotter = PaperPlotter(output_dir="paper/figures")
    >>> plotter.plot_equity_curves(results_list)
    >>> plotter.plot_training_curves(loss_history)
    >>> plotter.plot_amra_heatmap(actions_over_time)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Defer matplotlib import to avoid failure in headless environments
_plt = None
_mpl = None


def _get_plt():
    """Lazy-load matplotlib with a non-interactive backend."""
    global _plt, _mpl
    if _plt is None:
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive for CI/headless
            import matplotlib.pyplot as plt
            import matplotlib.ticker as ticker
            _plt = plt
            _mpl = matplotlib
        except ImportError:
            raise ImportError(
                "matplotlib is required for visualization. "
                "Install with: pip install matplotlib"
            )
    return _plt


# ── Style Constants ────────────────────────────────────────────────────────────
# IEEE double-column figure width = 3.5 inches; full-width = 7.16 inches
IEEE_SINGLE_COL = 3.5
IEEE_DOUBLE_COL = 7.16

# Color palette: colorblind-safe
COLORS = {
    "amrl": "#2196F3",         # Blue
    "baseline_bnh": "#4CAF50", # Green
    "baseline_ma": "#FF9800",  # Orange
    "baseline_random": "#9E9E9E",  # Gray
    "ablation": "#E91E63",     # Pink
    "grid": "#EEEEEE",
    "text": "#212121",
}

FONT_SIZES = {
    "title": 10,
    "label": 9,
    "tick": 8,
    "legend": 8,
    "annotation": 7,
}


def set_ieee_style() -> None:
    """Set matplotlib rcParams for IEEE publication style."""
    plt = _get_plt()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": FONT_SIZES["label"],
        "axes.labelsize": FONT_SIZES["label"],
        "axes.titlesize": FONT_SIZES["title"],
        "xtick.labelsize": FONT_SIZES["tick"],
        "ytick.labelsize": FONT_SIZES["tick"],
        "legend.fontsize": FONT_SIZES["legend"],
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
    })


class PaperPlotter:
    """Generates publication-quality figures for the AMRL paper.

    All plots are saved as PDF (vector) and PNG (raster) simultaneously.
    """

    def __init__(self, output_dir: str = "paper/figures") -> None:
        """Initialize plotter.

        Args:
            output_dir: Directory to save generated figures.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        set_ieee_style()

    def _save(self, filename: str) -> None:
        """Save current figure as both PDF and PNG."""
        plt = _get_plt()
        pdf_path = self.output_dir / f"{filename}.pdf"
        png_path = self.output_dir / f"{filename}.png"
        plt.savefig(str(pdf_path), bbox_inches="tight")
        plt.savefig(str(png_path), bbox_inches="tight", dpi=300)
        plt.close()
        logger.info(f"Saved: {pdf_path}, {png_path}")

    def plot_equity_curves(
        self,
        results: List[Dict],
        title: str = "Portfolio Equity Curves",
        filename: str = "equity_curves",
    ) -> None:
        """Plot portfolio equity curves for multiple strategies (Figure 2).

        Args:
            results: List of dicts with 'portfolio_values', 'name' keys.
            title: Plot title.
            filename: Output filename (without extension).
        """
        plt = _get_plt()
        fig, axes = plt.subplots(2, 1, figsize=(IEEE_DOUBLE_COL, 5),
                                 gridspec_kw={"height_ratios": [3, 1]})

        ax_eq, ax_dd = axes
        colors_list = [COLORS["amrl"], COLORS["baseline_bnh"],
                       COLORS["baseline_ma"], COLORS["baseline_random"]]

        for i, result in enumerate(results):
            name = result.get("name", f"Strategy {i+1}")
            values = np.array(result["portfolio_values"])
            initial = values[0]
            returns = (values / initial - 1) * 100  # Percentage

            color = colors_list[i % len(colors_list)]
            lw = 2.0 if i == 0 else 1.2  # AMRL highlighted
            ls = "-" if i == 0 else "--"

            ax_eq.plot(returns, label=name, color=color, linewidth=lw, linestyle=ls)

            # Drawdown
            rolling_max = np.maximum.accumulate(values)
            drawdown = (values / rolling_max - 1) * 100
            ax_dd.fill_between(range(len(drawdown)), drawdown, 0,
                                alpha=0.3, color=color)

        ax_eq.set_ylabel("Cumulative Return (%)")
        ax_eq.set_title(title)
        ax_eq.legend(loc="upper left", framealpha=0.9)
        ax_eq.axhline(0, color="black", linewidth=0.8, linestyle=":")

        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.set_xlabel("Trading Days")
        ax_dd.axhline(0, color="black", linewidth=0.8)

        plt.tight_layout()
        self._save(filename)

    def plot_training_curves(
        self,
        phase1_losses: List[float],
        phase2_rewards: Optional[List[float]] = None,
        phase3_sharpes: Optional[List[float]] = None,
        filename: str = "training_curves",
    ) -> None:
        """Plot training curves for all 3 phases (Figure 1).

        Args:
            phase1_losses: TFT validation losses per epoch.
            phase2_rewards: AMRA average rewards per episode.
            phase3_sharpes: Trading agent Sharpe ratios per evaluation.
            filename: Output filename.
        """
        plt = _get_plt()
        n_plots = 1 + (phase2_rewards is not None) + (phase3_sharpes is not None)
        fig, axes = plt.subplots(1, n_plots, figsize=(IEEE_DOUBLE_COL, 2.5))
        if n_plots == 1:
            axes = [axes]

        # Phase 1: TFT Loss
        ax = axes[0]
        epochs = range(1, len(phase1_losses) + 1)
        ax.plot(epochs, phase1_losses, color=COLORS["amrl"])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss")
        ax.set_title("Phase 1: TFT Training")

        # Phase 2: AMRA Rewards
        if phase2_rewards is not None and len(axes) > 1:
            ax = axes[1]
            smoothed = _smooth(phase2_rewards, window=20)
            ax.plot(phase2_rewards, alpha=0.3, color=COLORS["amrl"], linewidth=0.5)
            ax.plot(smoothed, color=COLORS["amrl"])
            ax.set_xlabel("Episode")
            ax.set_ylabel("Avg. Reward")
            ax.set_title("Phase 2: AMRA Training")

        # Phase 3: Trading Sharpe
        if phase3_sharpes is not None and len(axes) > 2:
            ax = axes[2]
            evaluations = range(1, len(phase3_sharpes) + 1)
            ax.plot(evaluations, phase3_sharpes, color=COLORS["amrl"], marker="o",
                    markersize=3)
            ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
            ax.set_xlabel("Evaluation")
            ax.set_ylabel("Sharpe Ratio")
            ax.set_title("Phase 3: Trading Agent")

        plt.tight_layout()
        self._save(filename)

    def plot_amra_heatmap(
        self,
        actions: np.ndarray,
        param_names: Optional[List[str]] = None,
        filename: str = "amra_heatmap",
    ) -> None:
        """Plot AMRA indicator parameters over time (Figure 3).

        Args:
            actions: (T, 11) array of AMRA actions.
            param_names: Names for each parameter dimension.
            filename: Output filename.
        """
        plt = _get_plt()
        if param_names is None:
            param_names = [
                "SMA window", "EMA window", "RSI period",
                "MACD fast", "MACD slow", "MACD signal",
                "ATR window", "BB window",
                "Gate: Sentiment", "Gate: Macro", "Gate: Volume",
            ]

        # Only show indicator params (first 8 dims) in the main heatmap
        indicator_actions = actions[:, :8].T  # (8, T)

        fig, (ax_map, ax_gates) = plt.subplots(
            2, 1, figsize=(IEEE_DOUBLE_COL, 4),
            gridspec_kw={"height_ratios": [4, 1]}
        )

        im = ax_map.imshow(
            indicator_actions, aspect="auto", cmap="RdYlGn",
            vmin=0, vmax=1, interpolation="nearest"
        )
        ax_map.set_yticks(range(8))
        ax_map.set_yticklabels(param_names[:8], fontsize=7)
        ax_map.set_xlabel("Time Step")
        ax_map.set_title("AMRA Adaptive Indicator Parameters (Normalized)")
        plt.colorbar(im, ax=ax_map, fraction=0.02, label="Normalized Value")

        # Gate activations
        if actions.shape[1] >= 11:
            gates = actions[:, 8:11].T  # (3, T)
            ax_gates.imshow(gates, aspect="auto", cmap="Blues",
                            vmin=0, vmax=1, interpolation="nearest")
            ax_gates.set_yticks(range(3))
            ax_gates.set_yticklabels(["Sentiment", "Macro", "Volume"], fontsize=7)
            ax_gates.set_xlabel("Time Step")
            ax_gates.set_title("Feature Gates")

        plt.tight_layout()
        self._save(filename)

    def plot_ablation_bars(
        self,
        ablation_results: Dict[str, Dict],
        metric: str = "sharpe_ratio",
        filename: str = "ablation_study",
    ) -> None:
        """Plot ablation study bar chart (Figure 5).

        Args:
            ablation_results: Dict of variant_name → metrics dict.
            metric: Which metric to plot.
            filename: Output filename.
        """
        plt = _get_plt()
        names = list(ablation_results.keys())
        values = [ablation_results[n].get(metric, 0) for n in names]

        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3))
        colors = [COLORS["amrl"] if "Full" in n else COLORS["ablation"] for n in names]
        bars = ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)

        # Annotate values
        for bar, val in zip(bars, values):
            ax.text(max(val + 0.01, 0.01), bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", ha="left",
                    fontsize=FONT_SIZES["annotation"])

        ax.set_xlabel(metric.replace("_", " ").title())
        ax.set_title("Ablation Study")
        ax.axvline(0, color="black", linewidth=0.8)

        plt.tight_layout()
        self._save(filename)

    def plot_attention_weights(
        self,
        attention: np.ndarray,
        filename: str = "attention_weights",
    ) -> None:
        """Plot TFT attention weight matrix (Figure 4).

        Args:
            attention: (seq_len, seq_len) attention matrix.
            filename: Output filename.
        """
        plt = _get_plt()
        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_COL * 0.9))
        im = ax.imshow(attention, cmap="Blues", vmin=0, vmax=attention.max(),
                       aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xlabel("Key (Source) Position")
        ax.set_ylabel("Query (Target) Position")
        ax.set_title("TFT Attention Weights")
        plt.tight_layout()
        self._save(filename)


# ── Helper Functions ───────────────────────────────────────────────────────────

def _smooth(values: List[float], window: int = 10) -> np.ndarray:
    """Apply a simple moving average to smooth a series."""
    values = np.array(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def plot_quick_equity(
    portfolio_values: List[float],
    baseline_values: Optional[List[float]] = None,
    title: str = "Equity Curve",
    save_path: Optional[str] = None,
) -> None:
    """Quick single-chart equity plot for debugging during training.

    Args:
        portfolio_values: Strategy portfolio values.
        baseline_values: Optional buy-and-hold baseline.
        title: Chart title.
        save_path: Optional save path. If None, shows interactively.
    """
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    v = np.array(portfolio_values)
    ax.plot((v / v[0] - 1) * 100, label="Strategy", color=COLORS["amrl"])
    if baseline_values is not None:
        b = np.array(baseline_values)
        ax.plot((b / b[0] - 1) * 100, label="Buy & Hold",
                color=COLORS["baseline_bnh"], linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Return (%)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()
