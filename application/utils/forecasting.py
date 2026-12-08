
import numpy as np
import pandas as pd
import joblib


def load_forecasting_engine(data_path, model_path):
    """Load historical demand and the saved LightGBM model bundle."""

    df = pd.read_csv(data_path)

    df["timestamp"] = (
        pd.to_datetime(df["dteday"]) +
        pd.to_timedelta(df["hr"], unit="h")
    )

    history = (
        df[["timestamp", "cnt"]]
        .set_index("timestamp")
        .sort_index()
    )

    bundle = joblib.load(model_path)

    model = bundle["model"]
    feature_cols = bundle["features"]

    return history, model, feature_cols


def add_calendar_features(timestamp):
    """Generate the original calendar features."""

    return pd.DataFrame({
        "hour": [timestamp.hour],
        "day_of_week": [timestamp.dayofweek],
        "hour_sin": [
            np.sin(2 * np.pi * timestamp.hour / 24)
        ],
        "hour_cos": [
            np.cos(2 * np.pi * timestamp.hour / 24)
        ]
    }, index=[timestamp])


def generate_historical_features(timestamp, history):
    """Generate lag and rolling features using previous observations."""

    result = add_calendar_features(timestamp)

    # Exact timestamp-based lag features
    for lag in [1, 24, 48, 168, 336]:
        lag_timestamp = timestamp - pd.Timedelta(hours=lag)

        result[f"lag_{lag}"] = (
            history["cnt"].reindex([lag_timestamp]).values
        )

    # Rolling features from previous observations only
    previous = history.loc[
        history.index < timestamp, "cnt"
    ]

    for window in [6, 24, 168]:
        recent = previous.tail(window)

        result[f"rolling_mean_{window}"] = recent.mean()
        result[f"rolling_std_{window}"] = recent.std()

    return result


def forecast_next_hours(history, model, feature_cols, hours=24):
    """Generate recursive hourly demand predictions."""

    history = history[["cnt"]].copy().sort_index()

    predictions = []
    generated_features = []

    start_time = history.index.max() + pd.Timedelta(hours=1)

    future_index = pd.date_range(
        start=start_time,
        periods=hours,
        freq="h"
    )

    for timestamp in future_index:

        # Generate exactly the model's required features
        features = generate_historical_features(
            timestamp,
            history
        )

        X_future = features[feature_cols]

        # Predict demand
        prediction = float(model.predict(X_future)[0])

        # Demand cannot be negative
        prediction = max(prediction, 0)

        predictions.append(prediction)
        generated_features.append(X_future.iloc[0].copy())

        # Add prediction to history for the next forecast hour
        history.loc[timestamp, "cnt"] = prediction

    predictions_df = pd.DataFrame(
        {"predicted_cnt": predictions},
        index=future_index
    )

    features_df = pd.DataFrame(
        generated_features,
        index=future_index
    )

    return predictions_df, features_df
