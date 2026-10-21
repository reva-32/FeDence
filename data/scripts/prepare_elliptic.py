
import pandas as pd
from pathlib import Path

BASE = Path("processed")

FEATURES_FILE = BASE / "elliptic_features_clean.csv"
CLASSES_FILE = BASE / "elliptic_classes_clean.csv"
OUTPUT_FILE = BASE / "elliptic_model_ready.csv"

# 1. Load audited datasets
features = pd.read_csv(FEATURES_FILE)
classes = pd.read_csv(CLASSES_FILE)

# 2. Verify transaction IDs
assert features["txId"].is_unique
assert classes["txId"].is_unique
assert set(features["txId"]) == set(classes["txId"])

# 3. Join features with labels
df = features.merge(
    classes,
    on="txId",
    how="inner",
    validate="one_to_one"
)

# 4. Keep only known labels:
# 1 = illicit, 2 = licit, 3 = unknown
df = df[df["class"].isin([1, 2])].copy()

# 5. Select local features for baseline
local_features = [
    col for col in df.columns
    if col.startswith("Local_feature_")
]

assert len(local_features) == 93
assert df[local_features].isna().sum().sum() == 0

# 6. Create binary target: 1 = illicit, 0 = licit
df["is_illicit"] = (df["class"] == 1).astype(int)

# 7. Keep time and IDs for tracking/splitting,
# but do NOT use them as model predictors
output_columns = [
    "txId",
    "Time step",
    "class",
    "is_illicit"
] + local_features

model_df = (
    df[output_columns]
    .sort_values("Time step")
    .reset_index(drop=True)
)

# 8. Save separately; original files remain unchanged
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
model_df.to_csv(OUTPUT_FILE, index=False)

# 9. Print verification
print("Elliptic++ preparation complete!")
print("Saved to:", OUTPUT_FILE)
print("Shape:", model_df.shape)

print("\nTarget distribution (0 = licit, 1 = illicit):")
print(model_df["is_illicit"].value_counts().sort_index())

print("\nTime-step range:")
print(model_df["Time step"].min(), "to",
      model_df["Time step"].max())

print("\nLocal features:", len(local_features))
print("Missing local feature cells:",
      model_df[local_features].isna().sum().sum())