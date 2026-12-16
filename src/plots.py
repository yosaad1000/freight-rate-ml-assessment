"""The regime chart used in the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_regime(daily: pd.DataFrame, threshold: float, path: Path) -> None:
    """daily columns: qcorr, and a 'group' column."""
    figure, axis = plt.subplots(figsize=(10.8, 4.6), dpi=150)
    colors = {
        "quote_following": "#0F6F6A",
        "other_development": "#D06A2B",
        "validation": "#064A56",
    }
    labels = {
        "quote_following": "Development days where quotes fall with distance",
        "other_development": "Other development days",
        "validation": "November–December days to score",
    }
    order = ["quote_following", "other_development", "validation"]
    for name in order:
        sub = daily[daily["group"] == name]
        if sub.empty:
            continue
        axis.scatter(
            sub.index,
            sub["qcorr"],
            s=16,
            color=colors[name],
            label=labels[name],
            zorder=3,
        )
    axis.axhline(threshold, color="#7D8B90", linewidth=1.0, linestyle="--", label="Regime threshold")
    axis.axvline(pd.Timestamp("2025-11-01"), color="#7D8B90", linewidth=0.8, linestyle=":")
    axis.set_title(
        "When quotes follow distance, the posted rate is the quote",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    axis.set_ylabel("Correlation of log(distance) and quote")
    axis.set_ylim(-1.05, 1.05)
    axis.grid(axis="y", color="#E3E8EA", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9DAFB3")
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
