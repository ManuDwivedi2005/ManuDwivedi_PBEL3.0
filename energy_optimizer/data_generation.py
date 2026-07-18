"""Generate synthetic building energy data for demonstration and modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_energy_dataset(days: int, seed: int) -> pd.DataFrame:
    """Create hourly energy data with realistic relationships.

    Features:
    - Outdoor temperature follows a daily sinusoidal pattern.
    - Occupancy increases during office hours on weekdays.
    - Energy usage is strongly influenced by both temperature and occupancy.
    """
    rng = np.random.default_rng(seed)
    periods = days * 24

    timestamps = pd.date_range(start="2026-01-01", periods=periods, freq="h")
    hours = timestamps.hour.to_numpy()
    weekdays = timestamps.dayofweek.to_numpy()  # Monday=0, Sunday=6

    # Daytime heat and nighttime cooling pattern with minor noise.
    daily_cycle = np.sin(2 * np.pi * (hours - 6) / 24)
    base_temperature = 24 + 8 * daily_cycle
    temperature_noise = rng.normal(loc=0.0, scale=1.8, size=periods)
    outdoor_temperature = base_temperature + temperature_noise

    occupancy = np.zeros(periods)
    for idx, (hour, weekday) in enumerate(zip(hours, weekdays, strict=False)):
        is_work_hour = 9 <= hour <= 17
        is_weekday = weekday < 5

        if is_work_hour and is_weekday:
            occupancy[idx] = rng.normal(loc=85, scale=12)
        elif 7 <= hour <= 20:
            occupancy[idx] = rng.normal(loc=28, scale=8)
        else:
            occupancy[idx] = rng.normal(loc=8, scale=4)

    occupancy = np.clip(occupancy, 0, None)

    # Engineered to correlate heavily with temperature and occupancy.
    # Extra interaction term mimics HVAC amplification under crowded hot conditions.
    interaction = (outdoor_temperature * occupancy) / 100
    energy_consumption = (
        10
        + 1.2 * outdoor_temperature
        + 0.21 * occupancy
        + 0.95 * interaction
        + rng.normal(loc=0.0, scale=2.2, size=periods)
    )
    energy_consumption = np.clip(energy_consumption, 5, None)

    dataset = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Outdoor_Temperature_C": np.round(outdoor_temperature, 2),
            "Occupancy_Count": np.round(occupancy).astype(int),
            "Energy_Consumption_kWh": np.round(energy_consumption, 2),
        }
    )

    return dataset
