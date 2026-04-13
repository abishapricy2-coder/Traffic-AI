import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = "data/traffic_data.csv"
DEFAULT_MODEL_PATH = "models/traffic_model.pkl"
FEATURE_COLUMNS = ["time", "speed"]
TARGET_COLUMN = "vehicles"


def generate_synthetic_data(path: str, n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic traffic dataset and save it to CSV."""
    rng = np.random.RandomState(random_state)
    rows = []
    for _ in range(n_samples):
        time = int(rng.choice(range(24)))
        speed = rng.uniform(20.0, 120.0)

        base_count = 10 + 2.5 * speed
        time_multiplier = 1.0 + 0.8 * np.sin((time / 24.0) * 2.0 * np.pi)
        noise = rng.normal(loc=0.0, scale=12.0)
        vehicles = max(5, int(round(base_count * time_multiplier + noise)))

        rows.append([time, vehicles, round(speed, 2)])

    df = pd.DataFrame(rows, columns=["time", "vehicles", "speed"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path: str) -> pd.DataFrame:
    """Load the traffic dataset from CSV."""
    df = pd.read_csv(path)
    validate_data(df)
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Validate the dataset has the required columns and numeric types."""
    required_columns = ["time", "vehicles", "speed"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' must be numeric.")


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split the dataset into training and testing sets."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_pipeline() -> Pipeline:
    """Create a regression pipeline with feature scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train the regression model."""
    model = build_pipeline()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate model performance and return metrics."""
    predictions = model.predict(X_test)
    return {
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mean_squared_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions, squared=False),
    }


def save_model(model: Pipeline, path: str) -> None:
    """Save the trained model to disk."""
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)


def predict_sample(model: Pipeline, time: int, speed: float) -> float:
    """Predict the number of vehicles for a sample input."""
    row = pd.DataFrame([[time, speed]], columns=FEATURE_COLUMNS)
    return float(model.predict(row)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a traffic regression model.")
    parser.add_argument("--generate-data", action="store_true", help="Generate a sample traffic dataset.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to the traffic data CSV file.")
    parser.add_argument("--samples", type=int, default=200, help="Number of samples to generate when using --generate-data.")
    parser.add_argument("--save-model", default=DEFAULT_MODEL_PATH, help="Path to save the trained model pickle file.")
    args = parser.parse_args()

    if args.generate_data:
        print(f"Generating {args.samples} sample rows into {args.data}")
        generate_synthetic_data(args.data, n_samples=args.samples)

    data = load_data(args.data)
    print(f"Loaded dataset from {args.data} with {len(data)} rows")

    X_train, X_test, y_train, y_test = split_data(data)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    print("\nModel evaluation")
    print(f"R^2 score: {metrics['r2']:.4f}")
    print(f"Mean Absolute Error: {metrics['mae']:.2f}")
    print(f"Root Mean Squared Error: {metrics['rmse']:.2f}")

    save_model(model, args.save_model)
    print(f"Saved trained model to {args.save_model}")

    print("\nSample predictions")
    for time_val, speed_val in [(8, 40.0), (12, 60.0), (18, 80.0)]:
        prediction = predict_sample(model, time_val, speed_val)
        print(f"time={time_val}, speed={speed_val:.1f} -> vehicles={prediction:.0f}")


if __name__ == "__main__":
    main()
