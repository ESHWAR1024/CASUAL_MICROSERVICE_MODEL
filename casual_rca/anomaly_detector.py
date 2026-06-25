"""
anomaly_detector.py
-------------------
Isolation Forest anomaly detector for microservice latency metrics.

This is Phase 2 of the Causal Root Cause Localization system.
The model learns what 'normal' looks like per service, then flags
deviations. When triggered, it fires a signal to the causal engine.

Usage:
    python anomaly_detector.py --data_dir data/rcaeval --save_dir models/
"""

import argparse
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    average_precision_score,
)

from data_loader import RCAEvalLoader


# ---------------------------------------------------------------------------
# Default hyperparameters (tune via CLI or config)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "n_estimators": 200,        # number of trees — higher = more stable
    "max_samples": "auto",      # 'auto' uses min(256, n_samples)
    "contamination": 0.05,      # expected anomaly fraction (5% from project spec)
    "max_features": 1.0,        # fraction of features per tree
    "bootstrap": False,
    "n_jobs": -1,               # use all CPU cores
    "random_state": 42,
    "verbose": 0,
}


# ---------------------------------------------------------------------------
class IsolationForestDetector:
    """
    Wraps sklearn IsolationForest with project-specific helpers:
      - fit / predict / score_samples
      - save / load (joblib)
      - threshold tuning
      - evaluation report
    """

    def __init__(self, params: dict | None = None):
        self.params = params or DEFAULT_PARAMS
        self.model = IsolationForest(**self.params)
        self.threshold: float | None = None   # learned decision boundary
        self.feature_names: list[str] = []

    # ------------------------------------------------------------------
    def fit(self, X_train: np.ndarray, feature_names: list[str] | None = None):
        """
        Train the Isolation Forest on normal (or mixed) data.

        Parameters
        ----------
        X_train       : scaled feature matrix [n_samples, n_features]
        feature_names : optional list of column names for reporting
        """
        print(f"[IsoForest] Training on {X_train.shape[0]:,} samples, "
              f"{X_train.shape[1]} features ...")
        self.model.fit(X_train)
        self.feature_names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]

        # Compute default threshold from training scores
        train_scores = self.model.score_samples(X_train)   # more negative = more anomalous
        # threshold at 5th percentile of training scores (ties to contamination=0.05)
        self.threshold = np.percentile(train_scores, 5)
        print(f"[IsoForest] Training complete. Anomaly threshold: {self.threshold:.4f}")
        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Returns binary predictions: 1 = anomaly, 0 = normal.
        sklearn IsolationForest returns +1 (inlier) / -1 (outlier),
        so we remap to 0/1.
        """
        raw = self.model.predict(X)   # +1 or -1
        return np.where(raw == -1, 1, 0)

    # ------------------------------------------------------------------
    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Returns anomaly scores in [0, 1] where 1 = most anomalous.
        sklearn's score_samples() are negative; we flip and normalise.
        """
        raw_scores = self.model.score_samples(X)   # more negative = worse
        # Flip so higher = more anomalous
        flipped = -raw_scores
        # Normalise to [0, 1] range (min-max over this batch)
        s_min, s_max = flipped.min(), flipped.max()
        if s_max == s_min:
            return np.zeros_like(flipped)
        return (flipped - s_min) / (s_max - s_min)

    # ------------------------------------------------------------------
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray | None = None) -> dict:
        """
        Evaluate the model. If y_test is provided, computes full metrics.
        Always returns the anomaly score distribution.
        """
        preds = self.predict(X_test)
        scores = self.anomaly_scores(X_test)
        n_flagged = preds.sum()

        print("\n" + "=" * 55)
        print("  ANOMALY DETECTION EVALUATION")
        print("=" * 55)
        print(f"  Test samples : {len(X_test):,}")
        print(f"  Flagged      : {n_flagged:,}  ({n_flagged/len(X_test)*100:.1f}%)")

        results = {
            "n_test": len(X_test),
            "n_flagged": int(n_flagged),
            "flag_rate": float(n_flagged / len(X_test)),
            "predictions": preds,
            "scores": scores,
        }

        if y_test is not None:
            print("\n  Classification Report (anomaly = positive class):")
            print(classification_report(y_test, preds, target_names=["normal", "anomaly"]))
            auc = roc_auc_score(y_test, scores)
            ap = average_precision_score(y_test, scores)
            cm = confusion_matrix(y_test, preds)
            print(f"  ROC-AUC : {auc:.4f}")
            print(f"  Avg Precision (PR-AUC) : {ap:.4f}")
            results.update({"roc_auc": auc, "avg_precision": ap, "confusion_matrix": cm})
        else:
            print("\n  [No labels provided — skipping classification metrics]")
            print("  Showing anomaly score statistics:")
            print(f"    mean={scores.mean():.3f}  std={scores.std():.3f}  "
                  f"min={scores.min():.3f}  max={scores.max():.3f}")

        print("=" * 55 + "\n")
        return results

    # ------------------------------------------------------------------
    def save(self, save_dir: str = "models"):
        """Save model + threshold to disk using joblib."""
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, "isolation_forest.pkl")
        meta_path = os.path.join(save_dir, "detector_meta.pkl")

        joblib.dump(self.model, model_path)
        joblib.dump(
            {"threshold": self.threshold, "feature_names": self.feature_names},
            meta_path
        )
        print(f"[IsoForest] Model saved → {model_path}")
        print(f"[IsoForest] Meta  saved → {meta_path}")

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, save_dir: str = "models") -> "IsolationForestDetector":
        """Load a previously saved model from disk."""
        model_path = os.path.join(save_dir, "isolation_forest.pkl")
        meta_path = os.path.join(save_dir, "detector_meta.pkl")
        detector = cls()
        detector.model = joblib.load(model_path)
        meta = joblib.load(meta_path)
        detector.threshold = meta["threshold"]
        detector.feature_names = meta["feature_names"]
        print(f"[IsoForest] Model loaded from '{save_dir}'")
        return detector


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_score_distribution(scores: np.ndarray, y_test: np.ndarray | None,
                             save_path: str | None = None):
    """Histogram of anomaly scores, optionally coloured by true label."""
    plt.figure(figsize=(10, 4))
    if y_test is not None:
        plt.hist(scores[y_test == 0], bins=50, alpha=0.6, label="Normal", color="steelblue")
        plt.hist(scores[y_test == 1], bins=50, alpha=0.6, label="Anomaly", color="tomato")
        plt.legend()
    else:
        plt.hist(scores, bins=50, color="steelblue", alpha=0.8)
    plt.xlabel("Anomaly Score (0 = normal, 1 = anomalous)")
    plt.ylabel("Count")
    plt.title("Isolation Forest — Anomaly Score Distribution")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Saved → {save_path}")
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, save_path: str | None = None):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Saved → {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train Isolation Forest on RCAEval dataset")
    p.add_argument("--data_dir", type=str, default="data/rcaeval",
                   help="Path to folder containing RCAEval CSV files")
    p.add_argument("--save_dir", type=str, default="models",
                   help="Directory to save trained model")
    p.add_argument("--output_dir", type=str, default="outputs",
                   help="Directory to save evaluation plots")
    p.add_argument("--contamination", type=float, default=0.05,
                   help="Expected anomaly fraction (default: 0.05)")
    p.add_argument("--n_estimators", type=int, default=200,
                   help="Number of trees in Isolation Forest (default: 200)")
    p.add_argument("--no_plots", action="store_true",
                   help="Skip plotting (useful for headless environments)")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Load data
    loader = RCAEvalLoader(data_dir=args.data_dir)
    X_train, X_test, y_test, feature_names, meta = loader.load()

    # Save scaler alongside model so inference pipeline can use it
    os.makedirs(args.save_dir, exist_ok=True)
    joblib.dump(meta["scaler"], os.path.join(args.save_dir, "scaler.pkl"))
    print(f"[Main] Scaler saved → {args.save_dir}/scaler.pkl")

    # 2. Build & train model
    params = {**DEFAULT_PARAMS,
              "contamination": args.contamination,
              "n_estimators": args.n_estimators}
    detector = IsolationForestDetector(params=params)
    detector.fit(X_train, feature_names=feature_names)

    # 3. Evaluate
    results = detector.evaluate(X_test, y_test)

    # 4. Save model
    detector.save(save_dir=args.save_dir)

    # 5. Plots
    if not args.no_plots:
        os.makedirs(args.output_dir, exist_ok=True)
        plot_score_distribution(
            results["scores"], y_test,
            save_path=os.path.join(args.output_dir, "score_distribution.png")
        )
        if "confusion_matrix" in results:
            plot_confusion_matrix(
                results["confusion_matrix"],
                save_path=os.path.join(args.output_dir, "confusion_matrix.png")
            )

    print("[Main] Training pipeline complete.")


if __name__ == "__main__":
    main()