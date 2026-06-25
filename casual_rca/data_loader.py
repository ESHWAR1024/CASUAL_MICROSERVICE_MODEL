"""
data_loader.py
--------------
Loads and preprocesses the RCAEval dataset for Isolation Forest training.

RCAEval dataset structure (expected):
  Each CSV file contains per-service metrics with columns like:
    timestamp, service_name, latency_p50, latency_p95, latency_p99,
    error_rate, call_rate, [optional: label / anomaly_flag]

Usage:
    from data_loader import RCAEvalLoader
    loader = RCAEvalLoader("data/rcaeval")
    X_train, X_test, feature_names, meta = loader.load()
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Column name aliases — RCAEval uses these names; tweak if your CSV differs
# ---------------------------------------------------------------------------
METRIC_COLUMNS = [
    "latency_p50",
    "latency_p95",
    "latency_p99",
    "error_rate",
    "call_rate",
]

# If your CSVs have a label column, set this (0 = normal, 1 = anomaly)
LABEL_COLUMN = "anomaly"   # set to None if no labels exist yet


class RCAEvalLoader:
    """Loads the RCAEval dataset from a folder of CSVs."""

    def __init__(self, data_dir: str, test_size: float = 0.2, random_state: int = 42):
        """
        Parameters
        ----------
        data_dir   : path to folder containing RCAEval CSV files
        test_size  : fraction of data to hold out for evaluation
        random_state : reproducibility seed
        """
        self.data_dir = data_dir
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()

    # ------------------------------------------------------------------
    def _find_csvs(self) -> list[str]:
        pattern = os.path.join(self.data_dir, "**", "*.csv")
        files = glob.glob(pattern, recursive=True)
        if not files:
            raise FileNotFoundError(
                f"No CSV files found under '{self.data_dir}'.\n"
                "Please download the RCAEval dataset and place the CSVs there.\n"
                "Download: https://github.com/NetManAIOps/RCAEval"
            )
        print(f"[DataLoader] Found {len(files)} CSV file(s) in '{self.data_dir}'")
        return files

    # ------------------------------------------------------------------
    def _load_single(self, filepath: str) -> pd.DataFrame:
        """Load one CSV and normalise column names to lowercase."""
        df = pd.read_csv(filepath)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        return df

    # ------------------------------------------------------------------
    def _select_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """
        Pick only the numeric metric columns that actually exist in this CSV.
        Falls back gracefully if some columns are missing.
        """
        available = [c for c in METRIC_COLUMNS if c in df.columns]
        if not available:
            # Try to auto-detect: use all numeric columns except label/timestamp/id cols
            skip = {"timestamp", "time", "label", "anomaly", "service", "service_name"}
            available = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c not in skip
            ]
        if not available:
            raise ValueError(
                f"No usable metric columns found in DataFrame.\n"
                f"Columns present: {list(df.columns)}"
            )
        return df[available], available

    # ------------------------------------------------------------------
    def load(self) -> tuple:
        """
        Main entry point.

        Returns
        -------
        X_train       : np.ndarray  — scaled training features
        X_test        : np.ndarray  — scaled test features
        y_test        : np.ndarray or None — labels for test set (if available)
        feature_names : list[str]   — names of features in order
        meta          : dict        — extra info (scaler, raw df, etc.)
        """
        files = self._find_csvs()
        frames = [self._load_single(f) for f in files]
        df_all = pd.concat(frames, ignore_index=True)

        print(f"[DataLoader] Total rows after concat: {len(df_all):,}")

        # Extract labels if present
        y = None
        if LABEL_COLUMN and LABEL_COLUMN in df_all.columns:
            y = df_all[LABEL_COLUMN].values.astype(int)
            print(f"[DataLoader] Labels found — anomaly rate: "
                  f"{y.mean()*100:.2f}%  ({y.sum():,} anomalies / {len(y):,} total)")

        # Feature matrix
        X_df, feature_names = self._select_features(df_all)
        X_df = X_df.fillna(X_df.median(numeric_only=True))  # simple imputation
        X = X_df.values.astype(np.float64)

        print(f"[DataLoader] Feature matrix shape: {X.shape}")
        print(f"[DataLoader] Features used: {feature_names}")

        # Train / test split
        # Isolation Forest is unsupervised — we train on ALL data (labels optional)
        # But we keep a test split for anomaly score evaluation
        indices = np.arange(len(X))
        if y is not None:
            idx_train, idx_test = train_test_split(
                indices, test_size=self.test_size,
                random_state=self.random_state, stratify=y
            )
        else:
            idx_train, idx_test = train_test_split(
                indices, test_size=self.test_size,
                random_state=self.random_state
            )

        X_train_raw = X[idx_train]
        X_test_raw = X[idx_test]

        # Scale
        X_train = self.scaler.fit_transform(X_train_raw)
        X_test = self.scaler.transform(X_test_raw)

        y_test = y[idx_test] if y is not None else None

        meta = {
            "scaler": self.scaler,
            "df_all": df_all,
            "idx_train": idx_train,
            "idx_test": idx_test,
            "raw_feature_names": feature_names,
            "n_files": len(files),
        }

        print("[DataLoader] Done.\n")
        return X_train, X_test, y_test, feature_names, meta


# ---------------------------------------------------------------------------
# Quick smoke test — run directly: python data_loader.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/rcaeval"
    loader = RCAEvalLoader(data_path)
    X_train, X_test, y_test, feature_names, meta = loader.load()
    print(f"X_train: {X_train.shape}")
    print(f"X_test : {X_test.shape}")
    print(f"y_test : {y_test.shape if y_test is not None else 'None (no labels)'}")
    print(f"Features: {feature_names}")