
import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

DATA = "synthetic/fedence_synth_clean.csv"
OUT = "experiments"
TARGET = "is_fraud"

print("Loading FeDence-Synth...")
df = pd.read_csv(DATA)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month_num"] = df["timestamp"].dt.month

# Metadata, identifiers and constructed risk score must not be predictors.
excluded = {
    "customer_id", "transaction_id", "bank_id",
    "timestamp", "scenario", "synthetic", "source_type",
    "risk_score", TARGET
}

features = [c for c in df.columns if c not in excluded]
X = df[features]
y = df[TARGET].astype(int)

# Keep every customer's transactions in only ONE split.
customer_labels = df.groupby("customer_id")[TARGET].max()
customer_ids = customer_labels.index.to_numpy()
customer_y = customer_labels.to_numpy()

train_ids, temp_ids = train_test_split(
    customer_ids, test_size=0.30, random_state=42,
    stratify=customer_y
)
temp_y = customer_labels.loc[temp_ids].to_numpy()
val_ids, test_ids = train_test_split(
    temp_ids, test_size=0.50, random_state=42,
    stratify=temp_y
)

train = df[df["customer_id"].isin(train_ids)]
val = df[df["customer_id"].isin(val_ids)]
test = df[df["customer_id"].isin(test_ids)]

X_train, y_train = train[features], train[TARGET].astype(int)
X_val, y_val = val[features], val[TARGET].astype(int)
X_test, y_test = test[features], test[TARGET].astype(int)

print(f"Features: {len(features)}")
for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    print(
        f"{name}: {len(part):,} rows | "
        f"{part.customer_id.nunique():,} customers | "
        f"labelled positive: {part[TARGET].mean():.2%}"
    )

categorical = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()
numeric = [c for c in features if c not in categorical]

def make_preprocessor(scale_numeric):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

def best_threshold(y_true, probs):
    thresholds = np.unique(probs)
    best_t, best_f1 = 0.5, -1
    for t in thresholds:
        score = f1_score(y_true, probs >= t, zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), score
    return best_t

models = {
    "LogisticRegression": Pipeline([
        ("prep", make_preprocessor(True)),
        ("model", LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ))
    ])
}

try:
    from xgboost import XGBClassifier

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())

    models["XGBoost"] = Pipeline([
        ("prep", make_preprocessor(False)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives / max(positives, 1),
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1
        ))
    ])
except ImportError:
    print("XGBoost not installed; only Logistic Regression will run.")
    print("Install it with: pip install xgboost")

os.makedirs(OUT, exist_ok=True)
results = []
prediction_output = pd.DataFrame({
    "customer_id": test["customer_id"].to_numpy(),
    "transaction_id": test["transaction_id"].to_numpy(),
    "actual": y_test.to_numpy()
})

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_probs)

    test_probs = model.predict_proba(X_test)[:, 1]
    pred = (test_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    row = {
        "dataset": "FeDence-Synth",
        "model": name,
        "feature_count": len(features),
        "threshold": threshold,
        "test_pr_auc": average_precision_score(y_test, test_probs),
        "test_roc_auc": roc_auc_score(y_test, test_probs),
        "test_precision": precision_score(y_test, pred, zero_division=0),
        "test_recall": recall_score(y_test, pred, zero_division=0),
        "test_f1": f1_score(y_test, pred, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }
    results.append(row)
    prediction_output[f"{name}_probability"] = test_probs
    prediction_output[f"{name}_prediction"] = pred

    print(
        f"PR-AUC: {row['test_pr_auc']:.4f} | "
        f"ROC-AUC: {row['test_roc_auc']:.4f} | "
        f"Precision: {row['test_precision']:.4f} | "
        f"Recall: {row['test_recall']:.4f} | "
        f"F1: {row['test_f1']:.4f}"
    )
    print(f"Validation threshold: {threshold:.4f}")

pd.DataFrame(results).to_csv(
    f"{OUT}/synthetic_baseline_results.csv", index=False
)
prediction_output.to_csv(
    f"{OUT}/synthetic_baseline_predictions.csv", index=False
)

print("\nSaved results to experiments/synthetic_baseline_results.csv")
print("Saved test predictions to experiments/synthetic_baseline_predictions.csv")