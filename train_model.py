from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "air_quality_clean.csv"   # created by eda.py
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "aqi_model.pkl"

POLLUTANTS = ["PM2.5", "NO2", "SO2", "CO", "O3"]   # PM10 dropped: ~44% missing
BASE_FEATURES = [
    "aqi_today",
    "aqi_lag1",
    "aqi_lag2",
    "aqi_roll3",
    *POLLUTANTS,
    "month_sin",
    "month_cos",
]

TARGET = "aqi_tomorrow"
TEST_DAYS = 365          # the last year is kept aside as the test set


def build_features(data):
    """Create lag features and the next-day target for each city."""
    data = data.sort_values(["City", "Date"]).reset_index(drop=True)
    grouped = data.groupby("City")

    # Lags are only valid when the previous/next row is really the previous/next day
    one_day = pd.Timedelta(days=1)
    prev_ok = (data["Date"] - grouped["Date"].shift(1)) == one_day
    prev2_ok = (data["Date"] - grouped["Date"].shift(2)) == 2 * one_day
    next_ok = (grouped["Date"].shift(-1) - data["Date"]) == one_day

    data["aqi_today"] = data["AQI"]
    data["aqi_lag1"] = grouped["AQI"].shift(1).where(prev_ok)
    data["aqi_lag2"] = grouped["AQI"].shift(2).where(prev_ok & prev2_ok)
    data["aqi_roll3"] = data[["aqi_today", "aqi_lag1", "aqi_lag2"]].mean(axis=1)
    data["month_sin"] = np.sin(2 * np.pi * data["Date"].dt.month / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["Date"].dt.month / 12)
    data[TARGET] = grouped["AQI"].shift(-1).where(next_ok)   # tomorrow's AQI
    return data


def evaluate(y_true, predictions):
    return {
        "mae": mean_absolute_error(y_true, predictions),
        "mse": mean_squared_error(y_true, predictions),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": r2_score(y_true, predictions),
    }


def train_model():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found, run eda.py first"
        )
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    required_columns = ["City", "Date", "AQI"] + POLLUTANTS
    missing_columns = [c for c in required_columns if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing dataset columns:{missing_columns}")

    data = build_features(data)

    # City becomes 0/1 columns (City_Delhi, City_Patna, ...)
    cities = sorted(data["City"].unique().tolist())
    city_columns = pd.get_dummies(data["City"], prefix="City").astype(int)
    data = pd.concat([data, city_columns], axis=1)
    features = BASE_FEATURES + list(city_columns.columns)

    data = data.dropna(subset=features + [TARGET])
    if len(data) < 100:
        raise ValueError("atleast 100 valid records are required")

    # Time based split (no random split, so the model never sees the future)
    cutoff = data["Date"].max() - pd.Timedelta(days=TEST_DAYS)
    train = data[data["Date"] <= cutoff]
    test = data[data["Date"] > cutoff]

    x_train, y_train = train[features], train[TARGET]
    x_test, y_test = test[features], test[TARGET]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    scores = evaluate(y_test, predictions)

    # For comparison: "tomorrow will be the same as today" and Linear Regression
    baseline = evaluate(y_test, test["aqi_today"])
    linear = LinearRegression().fit(x_train, y_train)
    linear_scores = evaluate(y_test, linear.predict(x_test))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "features": features,
        "base_features": BASE_FEATURES,
        "cities": cities,
        "mae": float(scores["mae"]),
        "rmse": float(scores["rmse"]),
        "r2": float(scores["r2"]),
        "baseline_mae": float(baseline["mae"]),
    }
    with MODEL_FILE.open("wb") as file:
        pickle.dump(model_data, file)

    importance = pd.Series(model.feature_importances_, index=features)
    importance = importance.sort_values(ascending=False).head(8)

    print("Model training completed successfully")
    print("Cities:", ", ".join(cities))
    print("Training Records:", len(x_train), f"(up to {cutoff.date()})")
    print("Testing Records:", len(x_test), f"(last {TEST_DAYS} days)")
    print("\n--- Test results (predicting tomorrow's AQI) ---")
    print(f"{'Model':28s}{'MAE':>8s}{'RMSE':>8s}{'R2':>8s}")
    print(f"{'Baseline (tomorrow = today)':28s}{baseline['mae']:8.2f}{baseline['rmse']:8.2f}{baseline['r2']:8.3f}")
    print(f"{'Linear Regression':28s}{linear_scores['mae']:8.2f}{linear_scores['rmse']:8.2f}{linear_scores['r2']:8.3f}")
    print(f"{'Random Forest':28s}{scores['mae']:8.2f}{scores['rmse']:8.2f}{scores['r2']:8.3f}")
    print("\nTop features:")
    print(importance.round(3).to_string())
    print("\nModel saved at:", MODEL_FILE)


if __name__ == "__main__":
    train_model()
