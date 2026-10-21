
import pandas as pd
from pathlib import Path

BASE = Path("processed")

FEATURES_FILE = BASE / "elliptic_features_clean.csv"
CLASSES_FILE = BASE / "elliptic_classes_clean.csv"
EDGES_FILE = BASE / "elliptic_edgelist_clean.csv"

for path in [FEATURES_FILE, CLASSES_FILE, EDGES_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

features = pd.read_csv(FEATURES_FILE)
classes = pd.read_csv(CLASSES_FILE)
edges = pd.read_csv(EDGES_FILE)

print("=" * 65)
print("ELLIPTIC++ FEATURE AUDIT")
print("=" * 65)

# 1. Dataset shapes and schema
for name, df in [
    ("Features", features),
    ("Classes", classes),
    ("Edges", edges),
]:
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("Duplicate rows:", df.duplicated().sum())
    print("Missing values:", df.isna().sum().sum())
    print("Columns:", df.columns.tolist())

# 2. Label distribution
print("\n--- Class distribution ---")
print(classes["class"].value_counts(dropna=False).sort_index())

# 3. Check ID integrity before joining
print("\n--- ID integrity ---")
print("Feature txId unique:", features["txId"].is_unique)
print("Class txId unique:", classes["txId"].is_unique)

feature_ids = set(features["txId"])
class_ids = set(classes["txId"])

print("Feature IDs absent from classes:", len(feature_ids - class_ids))
print("Class IDs absent from features:", len(class_ids - feature_ids))

# 4. Join labels to features
joined = features.merge(
    classes,
    on="txId",
    how="left",
    validate="one_to_one",
    indicator=True,
)

print("\n--- Join verification ---")
print(joined["_merge"].value_counts())
print("Missing joined labels:", joined["class"].isna().sum())

# 5. Missingness by feature
print("\n--- Columns with missing values ---")
missing = features.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if missing.empty:
    print("No missing feature values.")
else:
    print(missing.to_string())

# 6. Missingness by class
print("\n--- Missing values by class ---")
feature_cols = [
    col for col in features.columns
    if col not in ["txId", "Time step"]
]

for label, group in joined.groupby("class", dropna=False):
    total_missing = group[feature_cols].isna().sum().sum()
    print(
        f"Class {label}: rows={len(group)}, "
        f"missing feature cells={total_missing}"
    )

# Show the specific missing columns by class
if not missing.empty:
    cols = missing.index.tolist()
    print("\nMissing cells by class and feature:")
    print(joined.groupby("class")[cols].apply(
        lambda group: group.isna().sum()
    ).to_string())

# 7. Time-step coverage and class distribution
print("\n--- Time-step coverage ---")
print("Unique time steps:", features["Time step"].nunique())
print("Minimum time step:", features["Time step"].min())
print("Maximum time step:", features["Time step"].max())

print("\n--- Class distribution by time step ---")
print(pd.crosstab(joined["Time step"], joined["class"]).to_string())

# 8. Feature groups and candidate input columns
local_cols = [
    c for c in features.columns
    if c.startswith("Local_feature_")
]
aggregate_cols = [
    c for c in features.columns
    if c.startswith("Aggregate_feature_")
]
other_cols = [
    c for c in features.columns
    if c not in ["txId", "Time step"]
    and not c.startswith("Local_feature_")
    and not c.startswith("Aggregate_feature_")
]

print("\n--- Feature inventory ---")
print("Local features:", len(local_cols))
print("Aggregate features:", len(aggregate_cols))
print("Other numeric/network features:", len(other_cols))
print("Total candidate predictors:", len(local_cols) +
      len(aggregate_cols) + len(other_cols))
print("Local columns:", local_cols)
print("Aggregate columns:", aggregate_cols)
print("Other columns:", other_cols)

# 9. Edge integrity
print("\n--- Graph edge integrity ---")
print("Self-loops:", (edges["txId1"] == edges["txId2"]).sum())
print("Source IDs absent from features:",
      len(set(edges["txId1"]) - feature_ids))
print("Target IDs absent from features:",
      len(set(edges["txId2"]) - feature_ids))

print("\nAudit complete. No files were modified.")