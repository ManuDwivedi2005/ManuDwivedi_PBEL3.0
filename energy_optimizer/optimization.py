"""Optimization directives based on AI-predicted peak demand."""

from __future__ import annotations

import pandas as pd


def predict_next_hour_consumption(model, temperature_c: float, occupancy: int) -> float:
    """Predict next-hour energy usage from temperature and occupancy."""
    input_frame = pd.DataFrame(
        [{"Outdoor_Temperature_C": temperature_c, "Occupancy_Count": occupancy}]
    )
    prediction = model.predict(input_frame)[0]
    return float(prediction)


def build_optimization_directive(predicted_kwh: float, threshold_kwh: float) -> str:
    """Generate actionable optimization guidance based on demand level."""
    if predicted_kwh > threshold_kwh:
        return (
            "Peak demand predicted! Action taken: Dimming hallway lights by 20% "
            "and adjusting thermostat up by 1.5C to reduce AC compressor load."
        )

    return (
        "Demand is within safe limits. Action taken: Maintain standard appliance "
        "schedule and continue passive monitoring."
    )
