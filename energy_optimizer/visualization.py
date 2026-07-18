"""Visualization utilities for energy optimization reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_optimization_report(
    full_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold_kwh: float,
    output_path: Path,
) -> None:
    """Create and save a dual-panel report for model behavior and peak risk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep the first 48 hours from the test window for a compact comparison view.
    comparison_window = test_df.head(48).copy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), constrained_layout=True)

    axes[0].plot(
        comparison_window["Timestamp"],
        comparison_window["Energy_Consumption_kWh"],
        label="Actual Consumption",
        linewidth=2,
    )
    axes[0].plot(
        comparison_window["Timestamp"],
        comparison_window["Predicted_Energy_kWh"],
        label="AI-Predicted Consumption",
        linewidth=2,
        linestyle="--",
    )
    axes[0].set_title("Actual vs AI-Predicted Energy Consumption (48-Hour Window)")
    axes[0].set_xlabel("Timestamp")
    axes[0].set_ylabel("Energy Consumption (kWh)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    peak_zone = full_df[full_df["Energy_Consumption_kWh"] > threshold_kwh]
    normal_zone = full_df[full_df["Energy_Consumption_kWh"] <= threshold_kwh]

    axes[1].scatter(
        normal_zone["Outdoor_Temperature_C"],
        normal_zone["Energy_Consumption_kWh"],
        alpha=0.6,
        label="Normal Zone",
    )
    axes[1].scatter(
        peak_zone["Outdoor_Temperature_C"],
        peak_zone["Energy_Consumption_kWh"],
        alpha=0.9,
        color="red",
        label="Peak Threshold Violations",
    )
    axes[1].axhline(
        y=threshold_kwh,
        color="red",
        linestyle=":",
        linewidth=2,
        label=f"Peak Threshold ({threshold_kwh:.1f} kWh)",
    )
    axes[1].set_title("Temperature vs Energy Consumption with Peak Risk Highlight")
    axes[1].set_xlabel("Outdoor Temperature (C)")
    axes[1].set_ylabel("Energy Consumption (kWh)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("AI-Based Energy Consumption Optimization Report", fontsize=14, weight="bold")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
