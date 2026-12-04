
import pandas as pd
from pathlib import Path

# Path to the downloaded Kaggle TREC 2007 dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "unfamiliar_data.csv"

# Check that the file exists before loading
if not Path(DATA_PATH).exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Check the filename and upload location."
    )

df = pd.read_csv(DATA_PATH, low_memory=False)

print("=" * 60)
print("SCRIPT 27: TREC 2007 DATASET INSPECTION")
print("=" * 60)

# ------------------------------------------------------------
# 1. DATASET SHAPE
# ------------------------------------------------------------
print("\nDATASET SHAPE")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

# ------------------------------------------------------------
# 2. COLUMN NAMES
# ------------------------------------------------------------
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# ------------------------------------------------------------
# 3. MISSING VALUES
# ------------------------------------------------------------
print("\nMISSING VALUES")
print(df.isna().sum().to_string())

# ------------------------------------------------------------
# 4. LABEL DISTRIBUTION
# ------------------------------------------------------------
if "label" in df.columns:
    print("\nLABEL DISTRIBUTION")
    print(df["label"].value_counts(dropna=False).to_string())

# ------------------------------------------------------------
# 5. REQUIRED COLUMN CHECK
# ------------------------------------------------------------
required = {"subject", "message", "label"}
missing = required - set(df.columns)

if missing:
    print("\nSTOP: Missing expected columns:", sorted(missing))
    print("Review the dataset schema before preprocessing.")

else:
    # --------------------------------------------------------
    # 6. PREPARE TEXT FOR INSPECTION
    # --------------------------------------------------------
    # Preserve original records and labels.
    subjects = df["subject"].fillna("").astype(str).str.strip()
    bodies = df["message"].fillna("").astype(str).str.strip()

    df["combined_text"] = (
        subjects + " " + bodies
    ).str.strip()

    # --------------------------------------------------------
    # 7. DATA QUALITY CHECK
    # --------------------------------------------------------
    print("\nDATA QUALITY CHECK")

    print(
        "Empty combined texts:",
        int(df["combined_text"].eq("").sum())
    )

    print(
        "Exact duplicate texts:",
        int(df["combined_text"].duplicated().sum())
    )

    conflicting_labels = (
        df.groupby("combined_text")["label"].nunique() > 1
    ).sum()

    print(
        "Conflicting labels for identical text:",
        int(conflicting_labels)
    )

    # --------------------------------------------------------
    # 8. EMAIL LENGTH STATISTICS
    # --------------------------------------------------------
    print("\nEMAIL LENGTH STATISTICS (CHARACTERS)")

    email_lengths = df["combined_text"].str.len()

    print(
        email_lengths.describe().round(2).to_string()
    )

    # --------------------------------------------------------
    # 9. INSPECTION SUMMARY
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)

    print(f"Total records inspected: {len(df):,}")
    print("Original records preserved.")
    print("No records have been removed.")
    print("No model training or evaluation has been performed.")
    print("Cross-dataset duplicate checks are still required.")
