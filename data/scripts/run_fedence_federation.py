from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nvflare.app_opt.xgboost.recipes import XGBHorizontalRecipe
from nvflare.app_opt.xgboost.histogram_based_v2.csv_data_loader import CSVDataLoader
from nvflare.recipe import SimEnv, set_per_site_config

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/synthetic/fedence_synth_clean.csv"
OUT = ROOT / "data/experiments/federation"
CLIENTS = ["Bank_A", "Bank_B", "Bank_C", "Bank_D"]
LABEL = "is_fraud"
SEED = 42

OUT.mkdir(parents=True, exist_ok=True)
CSV_ROOT = OUT / "nvflare_data"
CSV_ROOT.mkdir(parents=True, exist_ok=True)

print("Python:", sys.version.split()[0])
print("Loading:", DATA)

df = pd.read_csv(DATA)
required = {"bank_id", "customer_id", LABEL}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

# Keep transaction behavior features only. Exclude identifiers, timestamps,
# synthetic scenario metadata, and precomputed risk scores.
exclude = {
    "customer_id", "bank_id", "transaction_id", "timestamp",
    LABEL, "risk_score", "scenario", "synthetic", "source_type",
}
raw_features = [c for c in df.columns if c not in exclude]

# One shared encoding guarantees identical feature columns at every site.
X = pd.get_dummies(df[raw_features], dummy_na=False, dtype=np.float32)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
X = X.astype(np.float32)
y = df[LABEL].astype(np.int32)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError(f"{LABEL} must contain only binary 0/1 labels")

feature_names = list(X.columns)
with open(OUT / "federated_feature_columns.json", "w") as f:
    json.dump(feature_names, f, indent=2)

print(f"Rows: {len(df):,} | Features: {len(feature_names)}")
print(f"Overall positive rate: {y.mean():.4f}")

split_rows = []
client_configs = {}

for bank in CLIENTS:
    bank_df = df.loc[df["bank_id"] == bank]
    if bank_df.empty:
        raise ValueError(f"No rows found for {bank}")

    # Split by customer, never by transaction, to avoid customer overlap.
    customers = bank_df["customer_id"].drop_duplicates().to_numpy()
    customer_labels = (
        bank_df.groupby("customer_id")[LABEL].max()
        .reindex(customers)
        .to_numpy()
    )

    train_ids, test_ids = train_test_split(
        customers,
        test_size=0.20,
        random_state=SEED,
        stratify=customer_labels,
    )

    train_mask = bank_df["customer_id"].isin(train_ids).to_numpy()
    test_mask = bank_df["customer_id"].isin(test_ids).to_numpy()
    bank_indices = bank_df.index.to_numpy()

    train_idx = bank_indices[train_mask]
    test_idx = bank_indices[test_mask]

    # Save a shared held-out test set for fair local/central/federated scoring.
    test_frame = X.loc[test_idx].copy()
    test_frame.insert(0, LABEL, y.loc[test_idx].to_numpy())
    test_frame.insert(0, "bank_id", bank)
    test_frame.insert(1, "customer_id", df.loc[test_idx, "customer_id"].to_numpy())
    test_frame.to_csv(
        OUT / f"{bank}_federated_test.csv", index=False
    )

    # NVFlare CSVDataLoader expects label in column 0 and no CSV header.
    site_dir = CSV_ROOT / bank
    site_dir.mkdir(parents=True, exist_ok=True)

    train_csv = pd.concat(
        [y.loc[train_idx].reset_index(drop=True),
         X.loc[train_idx].reset_index(drop=True)],
        axis=1,
    )
    valid_csv = pd.concat(
        [y.loc[test_idx].reset_index(drop=True),
         X.loc[test_idx].reset_index(drop=True)],
        axis=1,
    )

    train_csv.to_csv(site_dir / "train.csv", index=False, header=False)
    valid_csv.to_csv(site_dir / "valid.csv", index=False, header=False)

    split_rows.append({
        "bank": bank,
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_customers": len(train_ids),
        "test_customers": len(test_ids),
        "train_positive_rate": float(y.loc[train_idx].mean()),
        "test_positive_rate": float(y.loc[test_idx].mean()),
    })

    print(
        f"{bank}: train={len(train_idx):,}, test={len(test_idx):,}, "
        f"train customers={len(train_ids):,}, test customers={len(test_ids):,}"
    )

    client_configs[bank] = {
        "data_loader": CSVDataLoader(folder=str(CSV_ROOT))
    }

pd.DataFrame(split_rows).to_csv(OUT / "federated_splits.csv", index=False)

recipe = XGBHorizontalRecipe(
    name="fedence_four_bank_xgboost",
    min_clients=4,
    num_rounds=30,
    early_stopping_rounds=5,
    xgb_params={
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": 4,
        "eta": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": SEED,
        "nthread": 2,
    },
)

set_per_site_config(recipe, client_configs)
env = SimEnv(
    clients=CLIENTS,
    num_threads=4,
    workspace_root=str(OUT / "nvflare_workspace"),
)

print("\nStarting NVFlare four-bank simulation...")
run = recipe.execute(env)
print("\nNVFlare execute() returned:", repr(run))
print("Workspace:", OUT / "nvflare_workspace")

# Print model/artifact paths so the next comparison step can locate them.
for p in sorted((OUT / "nvflare_workspace").rglob("*")):
    if p.is_file() and (
        p.suffix.lower() in {".json", ".ubj", ".model", ".log", ".csv"}
        or "model" in p.name.lower()
    ):
        print("ARTIFACT:", p.relative_to(OUT))

print("\nFederated run script finished.")
print("Review the simulation logs above for successful completion.")

