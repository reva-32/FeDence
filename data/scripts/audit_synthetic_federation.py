import pandas as pd

FILE = "data/synthetic/fedence_synth_clean.csv"
df = pd.read_csv(FILE)

print("=" * 65)
print("FEDENCE-SYNTH: FEDERATION READINESS AUDIT")
print("=" * 65)

# 1. Overall dataset
print(f"\nRows: {len(df):,}")
print(f"Customers: {df['customer_id'].nunique():,}")
print(f"Banks: {df['bank_id'].nunique()}")
print(f"Overall positive-label rate: {df['is_fraud'].mean():.2%}")

# 2. Client distribution: essential for non-IID experiments
print("\n--- PER-BANK DISTRIBUTION ---")
bank_summary = df.groupby("bank_id").agg(
    rows=("is_fraud", "size"),
    customers=("customer_id", "nunique"),
    positive_rate=("is_fraud", "mean"),
    unique_scenarios=("scenario", "nunique"),
)
print(bank_summary.to_string())

# 3. Scenario-label relationship
print("\n--- LABEL RATE BY SCENARIO ---")
print(
    df.groupby("scenario")["is_fraud"]
    .agg(["count", "mean"])
    .sort_values("mean", ascending=False)
    .to_string()
)

# 4. Check whether scenarios are exclusive to particular banks
print("\n--- BANK / SCENARIO DISTRIBUTION ---")
print(pd.crosstab(df["bank_id"], df["scenario"], normalize="index").round(3))

# 5. Numeric features strongly associated with the label.
# High association is a warning to investigate, not proof of leakage.
excluded = {
    "customer_id", "transaction_id", "bank_id", "timestamp",
    "scenario", "synthetic", "source_type", "risk_score", "is_fraud"
}
numeric = [
    c for c in df.select_dtypes(include="number").columns
    if c not in excluded
]

print("\n--- NUMERIC FEATURE / LABEL CORRELATIONS ---")
corr = (
    df[numeric].corrwith(df["is_fraud"])
    .dropna()
    .sort_values(key=abs, ascending=False)
)
print(corr.head(20).to_string())

# 6. Look for suspiciously direct label mappings in categorical columns
print("\n--- CATEGORICAL FEATURES VS LABEL ---")
categorical = [
    c for c in df.select_dtypes(include=["object", "category"]).columns
    if c not in excluded and c != "timestamp"
]
for col in categorical:
    rates = df.groupby(col, dropna=False)["is_fraud"].mean()
    print(f"\n{col}: {rates.nunique()} distinct label rates")
    print(rates.sort_values(ascending=False).head(10).to_string())

print("\nAudit complete. No files were modified.")
print("Investigate suspicious relationships before training federation.")
