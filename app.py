"""Streamlit web app for AI-based energy consumption optimization."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from energy_optimizer.config import (
    DATA_DIR,
    DATA_FILE,
    DAYS_TO_SIMULATE,
    PEAK_THRESHOLD_KWH,
    RANDOM_SEED,
)
from energy_optimizer.data_generation import create_energy_dataset
from energy_optimizer.modeling import train_and_evaluate
from energy_optimizer.optimization import (
    build_optimization_directive,
    predict_next_hour_consumption,
)


st.set_page_config(
    page_title="AI-Based Energy Optimization",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data
def load_or_create_dataset() -> pd.DataFrame:
    """Load historical data from disk, or generate it if absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE, parse_dates=["Timestamp"])
    else:
        df = create_energy_dataset(days=DAYS_TO_SIMULATE, seed=RANDOM_SEED)
        df.to_csv(DATA_FILE, index=False)

    return df


@st.cache_resource
def get_model_and_test_frame(df: pd.DataFrame):
    """Train and cache the regression model for repeated UI interactions."""
    return train_and_evaluate(df, test_ratio=0.2)


def render_header() -> None:
    """Render app heading and context text."""
    st.title("AI-Based Energy Consumption Optimization")
    st.caption(
        "Predicting hourly building energy demand using temperature and occupancy, "
        "then triggering AI smart directives when peak demand risk is detected."
    )


def render_sidebar_controls() -> tuple[float, int, float]:
    """Render interactive sidebar controls for live scenario simulation."""
    st.sidebar.header("Live Controls")

    temperature_c = st.sidebar.slider(
        "Current Outdoor Temperature (C)", min_value=0.0, max_value=50.0, value=30.0, step=0.5
    )
    occupancy_count = st.sidebar.slider(
        "Current Occupancy Count", min_value=0, max_value=200, value=75, step=1
    )
    peak_threshold_kwh = st.sidebar.slider(
        "Energy Peak Threshold Limit (kWh)",
        min_value=25.0,
        max_value=120.0,
        value=float(PEAK_THRESHOLD_KWH),
        step=0.5,
    )

    st.sidebar.info(
        "Adjust values to see real-time AI forecasting behavior and optimization decisions."
    )

    return temperature_c, occupancy_count, peak_threshold_kwh


def render_prediction_panel(
    predicted_kwh: float,
    threshold_kwh: float,
    temperature_c: float,
    occupancy_count: int,
    model_mae: float,
    model_r2: float,
) -> None:
    """Render live forecast outputs and AI optimization directives."""
    col_left, col_mid, col_right = st.columns(3)
    col_left.metric("AI Predicted Consumption", f"{predicted_kwh:.2f} kWh")
    col_mid.metric("Active Peak Threshold", f"{threshold_kwh:.2f} kWh")
    col_right.metric("Risk Margin", f"{predicted_kwh - threshold_kwh:+.2f} kWh")

    with st.expander("Model Transparency", expanded=True):
        st.write(
            f"Live Inputs -> Temperature: {temperature_c:.1f} C, Occupancy: {occupancy_count}"
        )
        st.write(f"Model MAE: {model_mae:.3f} kWh")
        st.write(f"Model R2 Score: {model_r2:.3f}")

    directive = build_optimization_directive(
        predicted_kwh=predicted_kwh,
        threshold_kwh=threshold_kwh,
    )

    if predicted_kwh > threshold_kwh:
        st.error(
            "AI Smart Directive: Automated Action Taken: Dimming non-essential "
            "lighting and stepping up thermostat target by 1.5C to reduce peak demand."
        )
        st.warning(f"System Note: {directive}")
    else:
        st.success(
            "AI Smart Directive: Demand is healthy. Current HVAC and appliance strategy "
            "is optimized for efficiency and comfort."
        )


def render_dashboard_charts(df: pd.DataFrame, threshold_kwh: float) -> None:
    """Render historical line and peak-violation scatter charts."""
    st.subheader("Historical 30-Day Dashboard")

    chart_df = df[["Timestamp", "Energy_Consumption_kWh"]].set_index("Timestamp")
    st.line_chart(chart_df, height=300)

    peak_points = df[df["Energy_Consumption_kWh"] > threshold_kwh]
    normal_points = df[df["Energy_Consumption_kWh"] <= threshold_kwh]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(
        normal_points["Outdoor_Temperature_C"],
        normal_points["Energy_Consumption_kWh"],
        alpha=0.55,
        label="Normal Operation",
    )
    ax.scatter(
        peak_points["Outdoor_Temperature_C"],
        peak_points["Energy_Consumption_kWh"],
        alpha=0.9,
        color="red",
        label="Peak Threshold Violations",
    )
    ax.axhline(
        y=threshold_kwh,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold ({threshold_kwh:.1f} kWh)",
    )
    ax.set_title("Temperature vs Energy Consumption")
    ax.set_xlabel("Outdoor Temperature (C)")
    ax.set_ylabel("Energy Consumption (kWh)")
    ax.grid(alpha=0.3)
    ax.legend()

    st.pyplot(fig, clear_figure=True)

    st.caption(
        f"Detected violations with current threshold: {len(peak_points)} out of {len(df)} records."
    )


def main() -> None:
    """Run the Streamlit application."""
    render_header()

    history_df = load_or_create_dataset()
    model_result = get_model_and_test_frame(history_df)

    temperature_c, occupancy_count, threshold_kwh = render_sidebar_controls()

    predicted_kwh = predict_next_hour_consumption(
        model_result.model,
        temperature_c=temperature_c,
        occupancy=occupancy_count,
    )

    render_prediction_panel(
        predicted_kwh=predicted_kwh,
        threshold_kwh=threshold_kwh,
        temperature_c=temperature_c,
        occupancy_count=occupancy_count,
        model_mae=model_result.mean_absolute_error,
        model_r2=model_result.r2_score_value,
    )

    st.divider()
    render_dashboard_charts(history_df, threshold_kwh=threshold_kwh)


if __name__ == "__main__":
    main()
