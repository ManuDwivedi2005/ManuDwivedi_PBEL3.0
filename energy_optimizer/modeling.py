"""Train and evaluate the AI model for energy consumption forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


@dataclass
class ModelResult:
    """Container for trained model outputs and evaluation artifacts."""

    model: LinearRegression
    test_frame: pd.DataFrame
    mean_absolute_error: float
    r2_score_value: float


def train_and_evaluate(df: pd.DataFrame, test_ratio: float = 0.2) -> ModelResult:
    """Train a linear regression model and compute basic evaluation metrics."""
    feature_columns = ["Outdoor_Temperature_C", "Occupancy_Count"]
    target_column = "Energy_Consumption_kWh"

    split_index = int(len(df) * (1 - test_ratio))

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    model = LinearRegression()
    model.fit(train_df[feature_columns], train_df[target_column])

    predictions = model.predict(test_df[feature_columns])
    test_df["Predicted_Energy_kWh"] = predictions

    mae = mean_absolute_error(test_df[target_column], predictions)
    r2 = r2_score(test_df[target_column], predictions)

    return ModelResult(
        model=model,
        test_frame=test_df,
        mean_absolute_error=mae,
        r2_score_value=r2,
    )
