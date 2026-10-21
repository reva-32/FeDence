from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# =========================
# FILE PATHS
# =========================
FEATURES_FILE = Path("processed/elliptic_features_clean.csv")
CLASSES_FILE = Path("processed/elliptic_classes_clean.csv")

RESULTS_FILE = Path(
    "experiments/elliptic_local_vs_aggregate_results.csv"
)
PREDICTIONS_FILE = Path(
    "experiments/elliptic_local_vs_aggregate_predictions.csv"
)

ID_COL = "txId"
TIME_COL = "Time step"
TARGET_COL = "class"

# Chronological split — same as our previous experiment
TRAIN_END = 34
VALID_END = 41
TEST_END = 49

LOCAL_FEATURES = [
    f"Local_feature_{i}" for i in range(1, 94)
]

AGGREGATE_FEATURES = [
    f"Aggregate_feature_{i}" for i in range(1, 73)
]


# =========================
# THRESHOLD SELECTION
# =========================
def choose_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.unique(probabilities):
        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


# =========================
# MODELS
# =========================
def create_models(y_train):
    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ])
    }

    if XGBClassifier is None:
        warnings.warn(
            "XGBoost is not installed. "
            "Only Logistic Regression will run."
        )
    else:
        positives = max(int((y_train == 1).sum()), 1)
        negatives = int((y_train == 0).sum())

        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    scale_pos_weight=negatives / positives,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ])

    return models


# =========================
# TRAIN AND EVALUATE
# =========================
def run_experiment(data, feature_columns, feature_set_name):
    # Class 1 = illicit, Class 2 = licit.
    # Class 3 = unknown, so exclude it.
    data = data[data[TARGET_COL].isin([1, 2])].copy()

    data["target"] = (
        data[TARGET_COL] == 1
    ).astype(int)

    train = data[data[TIME_COL] <= TRAIN_END]

    validation = data[
        (data[TIME_COL] > TRAIN_END)
        & (data[TIME_COL] <= VALID_END)
    ]

    test = data[
        (data[TIME_COL] > VALID_END)
        & (data[TIME_COL] <= TEST_END)
    ]

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "One of the time splits is empty. Check Time step values."
        )

    missing = set(feature_columns) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)[:10]}"
        )

    X_train = train[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    X_valid = validation[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    X_test = test[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    y_train = train["target"].to_numpy()
    y_valid = validation["target"].to_numpy()
    y_test = test["target"].to_numpy()

    print("\n" + "=" * 65)
    print(f"FEATURE SET: {feature_set_name}")
    print(f"Number of features: {len(feature_columns)}")
    print(
        f"Train: {len(train):,} | "
        f"Fraud: {y_train.sum():,}"
    )
    print(
        f"Validation: {len(validation):,} | "
        f"Fraud: {y_valid.sum():,}"
    )
    print(
        f"Test: {len(test):,} | "
        f"Fraud: {y_test.sum():,}"
    )

    results = []

    predictions_df = test[
        [ID_COL, TIME_COL, TARGET_COL]
    ].copy()

    predictions_df["feature_set"] = feature_set_name
    predictions_df["actual_fraud"] = y_test

    for model_name, model in create_models(y_train).items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        # Select threshold using validation data only
        validation_probabilities = (
            model.predict_proba(X_valid)[:, 1]
        )

        threshold, validation_f1 = choose_threshold(
            y_valid,
            validation_probabilities,
        )

        # Final evaluation on the untouched test split
        test_probabilities = (
            model.predict_proba(X_test)[:, 1]
        )

        test_predictions = (
            test_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1],
        ).ravel()

        result = {
            "dataset": "Elliptic++",
            "feature_set": feature_set_name,
            "feature_count": len(feature_columns),
            "model": model_name,
            "threshold": threshold,
            "validation_f1": validation_f1,
            "test_pr_auc": average_precision_score(
                y_test, test_probabilities
            ),
            "test_roc_auc": roc_auc_score(
                y_test, test_probabilities
            ),
            "test_precision": precision_score(
                y_test, test_predictions,
                zero_division=0,
            ),
            "test_recall": recall_score(
                y_test, test_predictions,
                zero_division=0,
            ),
            "test_f1": f1_score(
                y_test, test_predictions,
                zero_division=0,
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
        }

        results.append(result)

        predictions_df[
            f"{model_name}_probability"
        ] = test_probabilities

        predictions_df[
            f"{model_name}_prediction"
        ] = test_predictions

        print(
            f"PR-AUC: {result['test_pr_auc']:.4f} | "
            f"ROC-AUC: {result['test_roc_auc']:.4f} | "
            f"Precision: {result['test_precision']:.4f} | "
            f"Recall: {result['test_recall']:.4f} | "
            f"F1: {result['test_f1']:.4f}"
        )

        print(f"Threshold: {threshold:.4f}")

    return results, predictions_df


# =========================
# MAIN
# =========================
def main():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {FEATURES_FILE}. "
            "Run this script from your FeDence repo root."
        )

    if not CLASSES_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {CLASSES_FILE}. "
            "Check your processed folder."
        )

    print("Loading Elliptic++ datasets...")

    features = pd.read_csv(FEATURES_FILE)
    classes = pd.read_csv(CLASSES_FILE)

    if features[ID_COL].duplicated().any():
        raise ValueError(
            "Duplicate txId found in features file."
        )

    if classes[ID_COL].duplicated().any():
        raise ValueError(
            "Duplicate txId found in classes file."
        )

    # Join feature and label tables
    data = features.merge(
        classes[[ID_COL, TARGET_COL]],
        on=ID_COL,
        how="inner",
        validate="one_to_one",
    )

    data[TIME_COL] = pd.to_numeric(
        data[TIME_COL], errors="coerce"
    )

    data[TARGET_COL] = pd.to_numeric(
        data[TARGET_COL], errors="coerce"
    )

    data = data[
        data[TIME_COL].between(1, TEST_END)
    ].copy()

    # Experiment 1: 93 local features
    # Experiment 2: 93 local + 72 aggregate features
    experiments = [
        ("local_only_93", LOCAL_FEATURES),
        (
            "local_plus_aggregate_165",
            LOCAL_FEATURES + AGGREGATE_FEATURES,
        ),
    ]

    all_results = []
    all_predictions = []

    for name, columns in experiments:
        results, predictions = run_experiment(
            data,
            columns,
            name,
        )

        all_results.extend(results)
        all_predictions.append(predictions)

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(all_results).to_csv(
        RESULTS_FILE,
        index=False,
    )

    pd.concat(
        all_predictions,
        ignore_index=True,
    ).to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")

    results_df = pd.DataFrame(all_results)

    print(
        results_df[
            [
                "feature_set",
                "model",
                "feature_count",
                "test_pr_auc",
                "test_roc_auc",
                "test_precision",
                "test_recall",
                "test_f1",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved to: {RESULTS_FILE}")
    print(f"Predictions saved to: {PREDICTIONS_FILE}")

    print(
        "\nIMPORTANT: Aggregate features are experimental. "
        "Audit how they were constructed before interpreting "
        "their performance as deployable fraud detection."
    )


if __name__ == "__main__":
    main()