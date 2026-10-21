import os
import pandas as pd

DATASETS = {
    "BAF": "data/raw/baf/Base.csv",
    "NVIDIA": "data/raw/nvidia/creditcard.csv",
    "Elliptic Features": "data/raw/elliptic/txs_features.csv",
    "Elliptic Classes": "data/raw/elliptic/txs_classes.csv",
    "Elliptic Edges": "data/raw/elliptic/txs_edgelist.csv",
}


def inspect_dataset(name, path):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    if not os.path.exists(path):
        print("❌ FILE NOT FOUND:", path)
        return

    df = pd.read_csv(path)

    print("Rows       :", len(df))
    print("Columns    :", len(df.columns))
    print("Memory     :", round(df.memory_usage(deep=True).sum() / 1024**2, 2), "MB")

    print("\nColumns:")
    print(list(df.columns))

    print("\nData types:")
    print(df.dtypes.value_counts())

    print("\nMissing values:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing):
        print(missing.sort_values(ascending=False).head(15))
    else:
        print("None")

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nPotential ID columns:")
    ids = [
        col for col in df.columns
        if "id" in col.lower()
        or "account" in col.lower()
        or "transaction" in col.lower()
        or "address" in col.lower()
    ]
    print(ids if ids else "None detected")

    print("\nPotential target columns:")
    targets = [
        col for col in df.columns
        if any(x in col.lower()
               for x in ["fraud", "class", "target", "label", "isfraud"])
    ]
    print(targets if targets else "None detected")

    for target in targets:
        print(f"\nTarget distribution: {target}")
        print(df[target].value_counts(dropna=False).head(10))

    print("\nConstant columns:")
    constant = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    print(constant if constant else "None")

    print("\nFirst 3 rows:")
    print(df.head(3).to_string())


for name, path in DATASETS.items():
    inspect_dataset(name, path)

print("\n" + "=" * 70)
print("DATASET VERIFICATION COMPLETE")
print("=" * 70)