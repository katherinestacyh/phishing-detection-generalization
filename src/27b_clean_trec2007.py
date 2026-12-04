import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT = DATA_DIR / "unfamiliar_data.csv"
OUTPUT = DATA_DIR / "trec2007_cleaned.csv"
SUMMARY = RESULTS_DIR / "27b_trec_cleaning_summary.csv"

df = pd.read_csv(INPUT, low_memory=False)

required = {"label", "subject", "message"}
assert required.issubset(df.columns), "Missing required columns"

print("=" * 60)
print("SCRIPT 27b: TREC 2007 CLEANING")
print("=" * 60)

original_count = len(df)

# Keep an ID to trace records back to the original CSV.
df["original_row_id"] = range(original_count)

# Verify labels before processing.
assert df["label"].notna().all(), "Missing labels found"
assert set(df["label"].unique()).issubset({0, 1}), (
    "Unexpected label values"
)

# Combine subject and message.
df["subject"] = df["subject"].fillna("").astype(str)
df["message"] = df["message"].fillna("").astype(str)

df["combined_text"] = (
    df["subject"].str.strip()
    + " "
    + df["message"].str.strip()
).str.strip()

# 1. Set aside empty text records.
empty_mask = df["combined_text"].eq("")
empty_count = int(empty_mask.sum())
df = df.loc[~empty_mask].copy()

# 2. Find identical text associated with conflicting labels.
label_counts = df.groupby("combined_text")["label"].nunique()
conflicting_texts = label_counts[label_counts > 1].index

conflict_mask = df["combined_text"].isin(conflicting_texts)
conflicting_rows = int(conflict_mask.sum())
conflicting_groups = len(conflicting_texts)

# Set aside all records from conflicting groups.
df = df.loc[~conflict_mask].copy()

# 3. Keep one copy per exactly identical text.
before_dedup = len(df)

df = df.drop_duplicates(
    subset=["combined_text"],
    keep="first"
).copy()

duplicate_copies_removed = before_dedup - len(df)

# 4. Save cleaned copy.
df.to_csv(OUTPUT, index=False)

# 5. Save cleaning summary.
summary = pd.DataFrame([{
    "original_records": original_count,
    "empty_records_removed": empty_count,
    "conflicting_label_groups": conflicting_groups,
    "conflicting_rows_removed": conflicting_rows,
    "exact_duplicate_copies_removed": duplicate_copies_removed,
    "cleaned_records": len(df),
    "spam_records": int((df["label"] == 1).sum()),
    "legitimate_records": int((df["label"] == 0).sum())
}])

summary.to_csv(SUMMARY, index=False)

print("\nCLEANING RESULTS")
print(summary.to_string(index=False))

print("\nCLEANED DATASET SAVED TO:")
print(OUTPUT)

print("\nSUMMARY SAVED TO:")
print(SUMMARY)

print("\nNEXT STEPS STILL REQUIRED:")
print("- Confirm label definitions against dataset documentation")
print("- Compare against original email datasets")
print("- Check normalized and near-duplicate overlap")
print("- Evaluate only eligible independent records")

print("\nNo model training or evaluation performed.")
