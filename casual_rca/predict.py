"""
predict.py
----------
Run the trained Isolation Forest on a new CSV of service metrics.
Outputs a CSV with anomaly predictions and scores appended.

Usage:
    python predict.py --input data/new_metrics.csv --model_dir models/
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd

# Reuse the same feature column list from data_loader
from data_loader import METRIC_COLUMNS


def load_artifacts(model_dir: str):
    """Load saved model, scaler, and metadata."""
    from anomaly_detector import IsolationForestDetector

    detector = IsolationForestDetector.load(model_dir)
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    scaler = joblib.load(scaler_path)
    print(f"[Predict] Scaler loaded from '{scaler_path}'")
    return detector, scaler


def predict_csv(input_path: str, model_dir: str, output_path: str | None = None):
    """
    Load a new metrics CSV, run anomaly detection, and write results.

    Parameters
    ----------
    input_path  : path to CSV with service metrics
    model_dir   : directory with saved model artifacts
    output_path : where to write output CSV (defaults to <input>_predictions.csv)
    """
    detector, scaler = load_artifacts(model_dir)

    # Load input
    df = pd.read_csv(input_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print(f"[Predict] Loaded {len(df):,} rows from '{input_path}'")

    # Select features (same logic as data_loader)
    feature_names = detector.feature_names
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        print(f"[Predict] WARNING: Missing columns {missing} — filling with 0.0")
        for col in missing:
            df[col] = 0.0

    X = df[feature_names].fillna(0.0).values.astype(np.float64)
    X_scaled = scaler.transform(X)

    # Predict
    predictions = detector.predict(X_scaled)      # 0 = normal, 1 = anomaly
    scores = detector.anomaly_scores(X_scaled)    # 0..1

    # Append to dataframe
    df["anomaly_prediction"] = predictions
    df["anomaly_score"] = scores.round(4)

    n_anomalies = predictions.sum()
    print(f"[Predict] Flagged {n_anomalies:,} anomalies "
          f"({n_anomalies/len(df)*100:.1f}% of {len(df):,} rows)")

    # Print top anomalies
    top = df[df["anomaly_prediction"] == 1].sort_values("anomaly_score", ascending=False)
    print(f"\n--- Top {min(10, len(top))} highest-scoring anomalies ---")
    print(top.head(10).to_string(index=False))
    print()

    # Save output
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_predictions{ext}"

    df.to_csv(output_path, index=False)
    print(f"[Predict] Results saved → '{output_path}'")
    return df


def parse_args():
    p = argparse.ArgumentParser(description="Run trained Isolation Forest on new data")
    p.add_argument("--input", type=str, required=True,
                   help="Path to input CSV with service metrics")
    p.add_argument("--model_dir", type=str, default="models",
                   help="Directory containing saved model files")
    p.add_argument("--output", type=str, default=None,
                   help="Output CSV path (optional)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_csv(args.input, args.model_dir, args.output)