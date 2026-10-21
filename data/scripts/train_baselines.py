
import gc
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from xgboost import XGBClassifier


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(".")
RESULT_FILE = ROOT / "experiments" / "baseline_results.csv"

RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)

results = []


# --------------------------------------------------
# DATASET LOADING AND SPLITTING
# --------------------------------------------------

def load_dataset(name):
    if name == "BAF":
        df = pd.read_csv("processed/baf_clean.csv")

        # Train: months 0-5
        # Validation: month 6
        # Test: month 7
        train = df[df["month"] <= 5]
        val = df[df["month"] == 6]
        test = df[df["month"] == 7]

        target = "fraud_bool"
        excluded = ["fraud_bool", "month"]

    elif name == "NVIDIA":
        df = pd.read_csv("processed/nvidia_clean.csv")
        df = df.sort_values("Time").reset_index(drop=True)

        # Chronological 70% / 15% / 15% split
        n = len(df)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:]

        target = "Class"
        excluded = ["Class", "Time"]

    elif name == "Elliptic++":
        df = pd.read_csv("processed/elliptic_model_ready.csv")

        # Later time steps are held out for evaluation
        train = df[df["Time step"] <= 34]
        val = df[df["Time step"].between(35, 41)]
        test = df[df["Time step"].between(42, 49)]

        target = "is_illicit"
        excluded = [
            "txId",
            "Time step",
            "class",
            "is_illicit",
        ]

    else:
        raise ValueError(f"Unknown dataset: {name}")

    feature_cols = [
        c for c in df.columns if c not in excluded
    ]

    X_train = train[feature_cols]
    y_train = train[target].astype(int)

    X_val = val[feature_cols]
    y_val = val[target].astype(int)

    X_test = test[feature_cols]
    y_test = test[target].astype(int)

    # Fail early if a split has no positive or negative labels
    for split_name, y in [
        ("train", y_train),
        ("validation", y_val),
        ("test", y_test),
    ]:
        if y.nunique() != 2:
            raise ValueError(
                f"{name}: {split_name} must contain both classes. "
                f"Counts: {y.value_counts().to_dict()}"
            )

    print(f"\n{'=' * 55}")
    print(f"{name}: dataset split")
    print(f"{'=' * 55}")

    for label, y in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        print(
            f"{label}: {len(y):,} rows | "
            f"positive={int(y.sum()):,} | "
            f"negative={int((y == 0).sum()):,}"
        )

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
    )


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def make_preprocessor(X, scale_numeric):
    numeric_cols = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_cols = [
        c for c in X.columns if c not in numeric_cols
    ]

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])


# --------------------------------------------------
# THRESHOLD SELECTION ON VALIDATION ONLY
# --------------------------------------------------

def choose_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    return float(thresholds[np.argmax(f1)])


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

def run_model(dataset_name, model_name, model,
              preprocessor, data):
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
    ) = data

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model),
    ])

    print(f"\nTraining {dataset_name} | {model_name}...")

    pipeline.fit(X_train, y_train)

    # Validation chooses the decision threshold
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_probs)

    # Test set is evaluated only after threshold selection
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    predictions = (test_probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    row = {
        "dataset": dataset_name,
        "model": model_name,
        "test_rows": len(y_test),
        "threshold": threshold,
        "PR_AUC": average_precision_score(
            y_test, test_probs
        ),
        "ROC_AUC": roc_auc_score(
            y_test, test_probs
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }

    results.append(row)

    print(f"Validation-selected threshold: {threshold:.4f}")
    print(f"Test PR-AUC:  {row['PR_AUC']:.4f}")
    print(f"Test ROC-AUC: {row['ROC_AUC']:.4f}")
    print(f"Test Precision: {row['precision']:.4f}")
    print(f"Test Recall:    {row['recall']:.4f}")
    print(f"Test F1:        {row['F1']:.4f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    del pipeline, val_probs, test_probs, predictions
    gc.collect()


# --------------------------------------------------
# RUN ALL THREE DATASETS
# --------------------------------------------------

for dataset_name in ["BAF", "NVIDIA", "Elliptic++"]:

    data = load_dataset(dataset_name)
    X_train = data[0]

    # Logistic Regression preprocessing
    lr_preprocessor = make_preprocessor(
        X_train, scale_numeric=True
    )

    # XGBoost preprocessing
    xgb_preprocessor = make_preprocessor(
        X_train, scale_numeric=False
    )

    y_train = data[1]
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)

    if positives == 0:
        raise ValueError(f"{dataset_name}: no positive training labels")

    lr = LogisticRegression(
        max_iter=300,
        class_weight="balanced",
        solver="liblinear",
        random_state=42,
    )

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=negatives / positives,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    run_model(
        dataset_name, "Logistic Regression",
        lr, lr_preprocessor, data
    )

    run_model(
        dataset_name, "XGBoost",
        xgb, xgb_preprocessor, data
    )

    del data, X_train, y_train, lr, xgb
    gc.collect()


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df.to_csv(RESULT_FILE, index=False)

print("\n" + "=" * 55)
print("ALL BASELINES COMPLETE")
print("=" * 55)

print(
    results_df[
        ["dataset", "model", "PR_AUC", "ROC_AUC",
         "precision", "recall", "F1"]
    ].to_string(index=False)
)

print(f"\nResults saved to: {RESULT_FILE}")