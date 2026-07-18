"""Run the AI-based energy consumption forecasting and optimization workflow."""

from __future__ import annotations

import pandas as pd

from energy_optimizer.config import DATA_FILE, PEAK_THRESHOLD_KWH, REPORT_FILE
from energy_optimizer.modeling import train_and_evaluate
from energy_optimizer.optimization import (
    build_optimization_directive,
    predict_next_hour_consumption,
)
from energy_optimizer.visualization import save_optimization_report


def infer_next_hour_inputs(df: pd.DataFrame) -> tuple[pd.Timestamp, float, int]:
    """Create a simple next-hour scenario from the latest record."""
    latest = df.iloc[-1]
    next_timestamp = pd.to_datetime(latest["Timestamp"]) + pd.Timedelta(hours=1)

    # Small deterministic shift keeps demo behavior consistent for presentations.
    next_temperature_c = float(latest["Outdoor_Temperature_C"]) + 0.6

    if 9 <= next_timestamp.hour <= 17:
        next_occupancy = max(25, int(latest["Occupancy_Count"]) + 8)
    else:
        next_occupancy = max(5, int(latest["Occupancy_Count"]) - 6)

    return next_timestamp, next_temperature_c, next_occupancy


def main() -> None:
    print("=" * 70)
    print("AI-BASED ENERGY CONSUMPTION OPTIMIZATION")
    print("=" * 70)

    print("\n[1/4] Loading and preprocessing data...")
    energy_df = pd.read_csv(DATA_FILE, parse_dates=["Timestamp"])
    print(f"Loaded dataset with {len(energy_df)} hourly records from {DATA_FILE}")

    print("\n[2/4] Training AI model (LinearRegression)...")
    model_result = train_and_evaluate(energy_df, test_ratio=0.2)
    print(f"Model Mean Absolute Error (MAE): {model_result.mean_absolute_error:.3f} kWh")
    print(f"Model R2 Score: {model_result.r2_score_value:.3f}")

    print("\n[3/4] Predicting next-hour demand and applying optimization logic...")
    next_time, next_temp, next_occupancy = infer_next_hour_inputs(energy_df)
    predicted_next_hour_kwh = predict_next_hour_consumption(
        model_result.model,
        temperature_c=next_temp,
        occupancy=next_occupancy,
    )

    directive = build_optimization_directive(
        predicted_kwh=predicted_next_hour_kwh,
        threshold_kwh=PEAK_THRESHOLD_KWH,
    )

    print(f"Next Hour Timestamp: {next_time}")
    print(f"Forecast Inputs -> Temperature: {next_temp:.2f} C, Occupancy: {next_occupancy}")
    print(f"Predicted Next-Hour Energy: {predicted_next_hour_kwh:.2f} kWh")
    print(f"Peak Threshold: {PEAK_THRESHOLD_KWH:.2f} kWh")
    print(f"AI Optimization Directive: {directive}")

    print("\n[4/4] Building professional visualization report...")
    save_optimization_report(
        full_df=energy_df,
        test_df=model_result.test_frame,
        threshold_kwh=PEAK_THRESHOLD_KWH,
        output_path=REPORT_FILE,
    )
    print(f"Report saved to: {REPORT_FILE}")

    print("\nWorkflow complete. You can now present this output in your internship demo.")


if __name__ == "__main__":
    main()
