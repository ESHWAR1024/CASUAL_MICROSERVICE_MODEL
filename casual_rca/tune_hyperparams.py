"""
tune_hyperparams.py
-------------------
Grid search over Isolation Forest hyperparameters using the RCAEval dataset.
Optimises for ROC-AUC if labels exist, otherwise flags rate stability.

Usage:
    python tune_hyperparams.py --data_dir data/rcaeval
"""

import argparse
import itertools
import json
import os
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score

from data_loader import RCAEvalLoader


PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "contamination": [0.01, 0.03, 0.05, 0.10],
    "max_features": [0.5, 0.75, 1.0],
    "max_samples": ["auto", 0.5, 256],
}


def grid_search(X_train, X_test, y_test, param_grid: dict, random_state: int = 42):
    """Run full grid search. Returns sorted list of (score, params) tuples."""
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    total = len(combos)
    print(f"[Tune] Grid search over {total} combinations ...\n")

    results = []
    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        params["random_state"] = random_state
        params["n_jobs"] = -1

        model = IsolationForest(**params)
        model.fit(X_train)

        raw_scores = -model.score_samples(X_test)   # flip: higher = more anomalous
        preds = np.where(model.predict(X_test) == -1, 1, 0)
        flag_rate = preds.mean()

        if y_test is not None:
            auc = roc_auc_score(y_test, raw_scores)
            ap = average_precision_score(y_test, raw_scores)
            score_key = auc
            score_str = f"ROC-AUC={auc:.4f}  PR-AUC={ap:.4f}"
        else:
            # Without labels: prefer moderate flag rate (closest to contamination param)
            target = params["contamination"]
            score_key = -abs(flag_rate - target)   # negative penalty
            score_str = f"flag_rate={flag_rate:.3f}  (target={target:.3f})"

        results.append((score_key, params, score_str))

        if i % 10 == 0 or i == total:
            print(f"  [{i}/{total}]  {params}  →  {score_str}")

    results.sort(key=lambda x: x[0], reverse=True)
    return results


def main():
    p = argparse.ArgumentParser(description="Tune Isolation Forest hyperparameters")
    p.add_argument("--data_dir", type=str, default="data/rcaeval")
    p.add_argument("--output_dir", type=str, default="outputs")
    args = p.parse_args()

    loader = RCAEvalLoader(args.data_dir)
    X_train, X_test, y_test, feature_names, _ = loader.load()

    results = grid_search(X_train, X_test, y_test, PARAM_GRID)

    print("\n" + "=" * 60)
    print("  TOP 5 CONFIGURATIONS")
    print("=" * 60)
    for rank, (score, params, score_str) in enumerate(results[:5], 1):
        print(f"\n  #{rank}  {score_str}")
        print(f"       Params: {params}")

    best_score, best_params, best_str = results[0]
    print(f"\n  Best: {best_str}")
    print(f"  Best params: {best_params}")

    # Save best params to JSON
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "best_hyperparams.json")
    with open(out_path, "w") as f:
        # max_samples may be 'auto' — keep as string
        json.dump(best_params, f, indent=2, default=str)
    print(f"\n[Tune] Best params saved → '{out_path}'")


if __name__ == "__main__":
    main()