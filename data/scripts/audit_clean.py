import pandas as pd
import os

# =========================
# CONFIG
# =========================

INPUT_FILE = "raw/elliptic/txs_edgelist.csv"
OUTPUT_FILE = "processed/elliptic_edgelist_clean.csv"
TARGET = None

# =========================
# LOAD
# =========================

df = pd.read_csv(INPUT_FILE)

print("\n========== DATASET AUDIT ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# =========================
# 1. MISSING VALUES
# =========================

print("\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing[missing > 0])

# =========================
# 2. DUPLICATES
# =========================

print("\n--- Duplicate Rows ---")
print("Duplicate rows:", df.duplicated().sum())

# =========================
# 3. DATA TYPES
# =========================

print("\n--- Data Types ---")
print(df.dtypes)

# =========================
# 4. CONSTANT COLUMNS
# =========================

print("\n--- Constant Columns ---")

constant_cols = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]

print(constant_cols)

# =========================
# 5. POSSIBLE ID COLUMNS
# =========================

print("\n--- Possible ID Columns ---")

for col in df.columns:
    if df[col].nunique() == len(df):
        print(col)

# =========================
# 6. TARGET DISTRIBUTION
# =========================

"""
if TARGET in df.columns:
    print("\n--- Target Distribution ---")
    print(df[TARGET].value_counts())
    print(df[TARGET].value_counts(normalize=True))  
"""    

# =========================
# 7. BASIC NUMERICAL CHECK
# =========================

print("\n--- Numerical Summary ---")
print(df.describe().T)

# =========================
# CLEANING
# =========================

# Remove exact duplicate rows
df_clean = df.drop_duplicates().copy()

# Remove constant columns
if constant_cols:
    df_clean = df_clean.drop(columns=constant_cols)

# =========================
# SAVE
# =========================

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\n========== CLEANING COMPLETE ==========")
print("Original rows :", len(df))
print("Cleaned rows  :", len(df_clean))
print("Rows removed  :", len(df) - len(df_clean))
print("Saved to      :", OUTPUT_FILE)