from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/synthetic/fedence_synth_clean.csv"
OUT = ROOT / "data/experiments/federation"

FED_FEATURES_FILE = OUT / "federated_feature_columns.json"
LOCAL_FEATURES_FILE = OUT / "feature_columns.json"

df = pd.read_csv(DATA).reset_index(drop=True)

with open(FED_FEATURES_FILE) as f:
    fed_cols = json.load(f)

with open(LOCAL_FEATURES_FILE) as f:
    local_cols = json.load(f)

# Recreate the local baseline's original feature encoding.
excluded = {
    "bank_id", "customer_id", "account_id", "transaction_id",
    "label", "is_fraud", "risk_score", "scenario", "synthetic",
    "source_type", "timestamp",
}
raw_feature_cols = [
    c for c in df.columns
    if c not in excluded and not c.lower().endswith("_id")
]

X_all = pd.get_dummies(
    df[raw_feature_cols].copy(),
    dummy_na=True,
    dtype=int,
)
X_all = X_all.replace([np.inf, -np.inf], np.nan).fillna(0)
X_all = X_all.reindex(columns=local_cols, fill_value=0)

results = []

for bank in sorted(df["bank_id"].dropna().unique()):
    print(f"\nEvaluating {bank}...")

    test_path = OUT / f"{bank}_federated_test.csv"
    model_path = (
        OUT / "nvflare_workspace" / "fedence_four_bank_xgboost"
        / bank / "simulate_job" / "model.json"
    )

    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {test_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing federated model: {model_path}")

    test = pd.read_csv(test_path)
    test_customers = set(test["customer_id"].unique())

    # Recover precisely the source rows represented in the federated test CSV.
    bank_mask = df["bank_id"].eq(bank)
    bank_df = df.loc[bank_mask].copy()
    bank_X = X_all.loc[bank_mask]

    raw_test_mask = bank_df["customer_id"].isin(test_customers)
    raw_test = bank_df.loc[raw_test_mask].copy()
    local_test_X = bank_X.loc[raw_test_mask].copy()

    # Verify row ordering and labels before scoring.
    if len(raw_test) != len(test):
        raise ValueError(
            f"{bank}: source/test row count mismatch: "
            f"{len(raw_test)} vs {len(test)}. "
            "Check whether the federation test file was generated "
            "from this dataset version."
        )

    if not np.array_equal(
        raw_test["customer_id"].to_numpy(),
        test["customer_id"].to_numpy(),
    ):
        raise ValueError(
            f"{bank}: customer row order differs between source and test CSV."
        )

    if not np.array_equal(
        raw_test["is_fraud"].astype(int).to_numpy(),
        test["is_fraud"].astype(int).to_numpy(),
    ):
        raise ValueError(f"{bank}: test labels do not match source labels.")

    y_true = test["is_fraud"].astype(int).to_numpy()

    # Federated model: use its own 82-feature schema.
    X_fed = test.reindex(columns=fed_cols, fill_value=0)
    fed_model = xgb.XGBClassifier()
    fed_model.load_model(str(model_path))
    fed_probs = fed_model.predict_proba(X_fed)[:, 1]

    # Local baseline: train on the same non-test customers.
    # This ensures the local model has not trained on the held-out customers.
    train_mask = (
        bank_df["customer_id"].notna()
        & ~bank_df["customer_id"].isin(test_customers)
    )
    X_train = bank_X.loc[train_mask].reindex(
        columns=local_cols, fill_value=0
    )
    y_train = bank_df.loc[train_mask, "is_fraud"].astype(int)

    local_model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2,
    )
    local_model.fit(X_train, y_train)

    local_probs = local_model.predict_proba(
        local_test_X.reindex(columns=local_cols, fill_value=0)
    )[:, 1]

    for model_name, probs in [
        ("Local XGBoost (same test customers)", local_probs),
        ("Federated XGBoost", fed_probs),
    ]:
        preds = (probs >= 0.5).astype(int)

        row = {
            "bank_id": str(bank),
            "model": model_name,
            "train_rows_local": int(len(X_train)),
            "test_rows": int(len(y_true)),
            "test_customers": int(len(test_customers)),
            "positive_rate": float(y_true.mean()),
            "pr_auc": float(average_precision_score(y_true, probs)),
            "roc_auc": float(roc_auc_score(y_true, probs)),
            "precision": float(precision_score(
                y_true, preds, zero_division=0
            )),
            "recall": float(recall_score(
                y_true, preds, zero_division=0
            )),
            "f1": float(f1_score(y_true, preds, zero_division=0)),
        }
        results.append(row)
        print(json.dumps(row, indent=2))

results_df = pd.DataFrame(results)
results_path = OUT / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\n=== FINAL COMPARISON ===")
print(results_df.to_string(index=False))
print(f"\nSaved results to: {results_path}")
