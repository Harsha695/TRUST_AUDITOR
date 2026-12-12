"""
Fusion layer - combines Module A (review farm score) and Module B (dark pattern score).

Input CSV (listings.csv), one row per product listing:
  listing_id, farm_score, n_patterns, severity, human_rating
    farm_score   : 0-1, from Module A (e.g. share of that listing's reviews flagged fake, or max cluster score)
    n_patterns   : count of dark patterns found by Module B
    severity     : weighted sum from Module B
    human_rating : average 1-5 "how manipulative does this listing feel" from 2-3 independent raters

Run:
  python fusion.py --csv listings.csv
  python fusion.py --demo        # synthetic data ONLY to test that the pipeline runs - never report these numbers
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {
    "Module A only (reviews)": ["farm_score"],
    "Module B only (dark UI)": ["n_patterns", "severity"],
    "Fused (A + B)": ["farm_score", "n_patterns", "severity"],
}
REQUIRED_COLS = ["farm_score", "n_patterns", "severity", "human_rating"]


def make_demo(n=80, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.random(n)
    df = pd.DataFrame({
        "listing_id": range(n),
        "farm_score": np.clip(latent * 0.6 + rng.normal(0, 0.25, n), 0, 1),
        "n_patterns": np.clip((latent * 3 + rng.normal(0, 1.2, n)).round(), 0, 5),
        "severity": 0.0,
    })
    df["severity"] = df["n_patterns"] * 2 + rng.integers(0, 2, n)
    df["human_rating"] = np.clip(1 + 4 * latent + rng.normal(0, 0.5, n), 1, 5)
    return df


def validate_dataframe(df):
    if df.empty:
        raise ValueError("Input dataset is empty.")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Expected at least {REQUIRED_COLS}.")

    cleaned = df.copy()
    for col in REQUIRED_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        bad_count = int((~np.isfinite(cleaned[col])).sum())
        if bad_count > 0:
            raise ValueError(f"Column '{col}' contains {bad_count} missing, non-numeric, or non-finite value(s).")

    if ((cleaned["farm_score"] < 0) | (cleaned["farm_score"] > 1)).any():
        raise ValueError("Column 'farm_score' must contain values in [0, 1].")
    if (cleaned["n_patterns"] < 0).any():
        raise ValueError("Column 'n_patterns' must be non-negative (>= 0).")
    if (cleaned["severity"] < 0).any():
        raise ValueError("Column 'severity' must be non-negative (>= 0).")
    if ((cleaned["human_rating"] < 1) | (cleaned["human_rating"] > 5)).any():
        raise ValueError("Column 'human_rating' must contain values in [1, 5].")
    return cleaned


def cv_auc(df, cols, y, repeats=10, folds=5, seed=42):
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    X = df[cols].values
    aucs = []
    for tr, te in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main(args):
    if args.demo:
        print("*** DEMO MODE: synthetic data, pipeline test only (do not report as real results) ***")
        df = make_demo()
    else:
        if not os.path.isfile(args.csv):
            raise FileNotFoundError(f"Listings CSV not found: {args.csv}")
        df = pd.read_csv(args.csv)

    df = validate_dataframe(df)
    y = (df["human_rating"] >= args.threshold).astype(int).values
    pos_count = int(y.sum())
    neg_count = int((1 - y).sum())
    min_class = min(pos_count, neg_count)
    print(f"Listings: {len(df)} | manipulative (rating >= {args.threshold}): {pos_count} | not: {neg_count}")

    if pos_count == 0 or neg_count == 0:
        raise ValueError("Target has only one class after thresholding; cannot train or evaluate binary fusion model.")
    if min_class < 2:
        raise ValueError(f"Minority class has only {min_class} example(s); at least 2 are required for stratified CV.")

    n_splits = 5
    if min_class < 5:
        n_splits = min_class
        print(
            f"WARNING: Minority class has only {min_class} examples (< 5). "
            f"Dynamically reducing CV folds from 5 to {n_splits}. "
            "Results are preliminary/unreliable due to small sample size and must NOT be reported as proven accuracy."
        )
    elif min_class < 10 or len(df) < 30:
        print(
            "WARNING: Small dataset detected (minority class < 10 or total listings < 30). "
            "CV estimates may have high variance and should not be presented as proven accuracy."
        )

    rows = {}
    for name, cols in FEATURE_SETS.items():
        mean, std = cv_auc(df, cols, y, folds=n_splits)
        rows[name] = {
            "CV AUC (mean)": round(mean, 3),
            "std": round(std, 3),
            "folds": n_splits,
            "small_sample_warning": bool(min_class < 10 or len(df) < 30),
        }
    table = pd.DataFrame(rows).T
    print(f"\n=== Repeated {n_splits}-fold CV, AUC against human ratings ===")
    print(table)

    final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    final.fit(df[FEATURE_SETS["Fused (A + B)"]].values, y)
    coefs = final[-1].coef_[0]
    print("\nFused model weights (standardised):",
          dict(zip(FEATURE_SETS["Fused (A + B)"], coefs.round(3))))

    if args.demo:
        print("Demo mode complete: skipped saving results_fusion.csv and fusion_model.joblib.")
    else:
        table.to_csv("results_fusion.csv")
        joblib.dump(final, "fusion_model.joblib")
        print("Saved results_fusion.csv and fusion_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="listings.csv")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--threshold", type=float, default=3.5)
    main(ap.parse_args())
