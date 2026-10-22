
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
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/synthetic/fedence_synth_clean.csv"
OUT = ROOT / "data/experiments/federation"
OUT.mkdir(parents=True, exist_ok=True)

print("XGBoost:", xgb.__version__)
print("Dataset:", DATA)

df = pd.read_csv(DATA)
print("Rows:", len(df), "| Columns:", len(df.columns))

# Check whether per-bank results already exist.
print("\nExisting federation experiment files:")
for path in sorted(OUT.rglob("*")):
    if path.is_file():
        print(" -", path.relative_to(ROOT))

required = {"bank_id", "customer_id", "is_fraud"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing expected columns: {sorted(missing)}")

# Exclude IDs, bank labels, scenario metadata and constructed risk score.
excluded = {
    "bank_id", "customer_id", "account_id", "transaction_id",
    "label", "is_fraud", "risk_score", "scenario", "synthetic", "source_type",
    "timestamp",
}
feature_cols = [
    c for c in df.columns
    if c not in excluded
    and not c.lower().endswith("_id")
]

# Encode categorical columns consistently across all four banks.
X = df[feature_cols].copy()
X = pd.get_dummies(X, dummy_na=True, dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Use the same encoded feature schema at every bank.
feature_cols = list(X.columns)
df = df.reset_index(drop=True)
X.index = df.index

print("Features:", len(feature_cols))
print("Feature names:", feature_cols)

results = []
all_test_predictions = []

for bank in sorted(df["bank_id"].dropna().unique()):
    bank_mask = df["bank_id"].eq(bank)
    bank_df = df.loc[bank_mask].copy()
    bank_X = X.loc[bank_mask]
    y = bank_df["is_fraud"].astype(int)

    # Keep customers entirely within one split.
    customer_labels = bank_df[["customer_id", "is_fraud"]].drop_duplicates(
        "customer_id"
    )
    train_customers, test_customers = train_test_split(
        customer_labels["customer_id"],
        test_size=0.20,
        random_state=42,
        stratify=customer_labels["is_fraud"],
    )

    train_mask = bank_df["customer_id"].isin(set(train_customers))
    test_mask = bank_df["customer_id"].isin(set(test_customers))

    X_train, y_train = bank_X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = bank_X.loc[test_mask], y.loc[test_mask]

    model = xgb.XGBClassifier(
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
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "bank_id": str(bank),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_customers": int(len(set(train_customers))),
        "test_customers": int(len(set(test_customers))),
        "test_positive_rate": float(y_test.mean()),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }
    results.append(metrics)

    model.save_model(OUT / f"{bank}_local_xgboost.json")

    pred_df = pd.DataFrame({
        "bank_id": str(bank),
        "customer_id": bank_df.loc[test_mask, "customer_id"].values,
        "y_true": y_test.values,
        "probability": probs,
        "prediction": preds,
    })
    all_test_predictions.append(pred_df)

    print("\n", json.dumps(metrics, indent=2))

pd.DataFrame(results).to_csv(OUT / "local_bank_results.csv", index=False)
pd.concat(all_test_predictions, ignore_index=True).to_csv(
    OUT / "local_bank_predictions.csv", index=False
)

(OUT / "feature_columns.json").write_text(
    json.dumps(feature_cols, indent=2)
)

print("\nSaved local bank models and results to:", OUT)
print(pd.DataFrame(results).to_string(index=False))
