
import pandas as pd
from pathlib import Path

FILES = {
    "BAF": ("processed/baf_clean.csv", "fraud_bool"),
    "NVIDIA": ("processed/nvidia_clean.csv", "Class"),
    "Elliptic Features": ("processed/elliptic_features_clean.csv", None),
    "Elliptic Classes": ("processed/elliptic_classes_clean.csv", "class"),
    "Elliptic Edges": ("processed/elliptic_edgelist_clean.csv", None),
    "FeDence Synth": ("synthetic/fedence_synth_clean.csv", "is_fraud"),
}

for name, (path, target) in FILES.items():
    print(f"\n{'=' * 45}\n{name}\n{'=' * 45}")

    if not Path(path).exists():
        print(f"FILE NOT FOUND: {path}")
        continue

    df = pd.read_csv(path, nrows=5)
    print("Columns:", len(df.columns))
    print("Column names:", df.columns.tolist())
    print("Target:", target)