
import pandas as pd
from pathlib import Path
from collections import defaultdict
import hashlib
import re
import unicodedata

# ============================================================
# SCRIPT 27c: CROSS-DATASET OVERLAP AUDIT
# Deliverable 4 - TREC 2007 Generalization Testing
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ORIGINAL_PATH = DATA_DIR / "spam_near_duplicate_master_v2.csv"
TREC_PATH = DATA_DIR / "trec2007_cleaned.csv"

AUDIT_PATH = DATA_DIR / "trec2007_overlap_audit.csv"
SUMMARY_PATH = RESULTS_DIR / "27c_trec_overlap_summary.csv"
SOURCE_PATH = RESULTS_DIR / "27c_trec_overlap_by_source.csv"

print("=" * 65)
print("SCRIPT 27c: TREC 2007 CROSS-DATASET OVERLAP AUDIT")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------
for path in [ORIGINAL_PATH, TREC_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

original = pd.read_csv(ORIGINAL_PATH, low_memory=False)
trec = pd.read_csv(TREC_PATH, low_memory=False)

print(f"\nOriginal corpus: {len(original):,} emails")
print(f"Cleaned TREC:    {len(trec):,} emails")

required_original = {
    "source_id", "subject", "body", "model_text"
}
required_trec = {
    "original_row_id", "label", "combined_text"
}

assert required_original.issubset(original.columns), (
    "Original dataset missing expected columns"
)
assert required_trec.issubset(trec.columns), (
    "TREC dataset missing expected columns"
)

# ------------------------------------------------------------
# 2. TEXT NORMALIZATION AND HASHING
# ------------------------------------------------------------
def normalized_text(value):
    if pd.isna(value):
        return ""

    value = unicodedata.normalize("NFKC", str(value))
    value = value.casefold()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def text_hash(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def clean_value(value):
    return "" if pd.isna(value) else str(value).strip()


def combine_text(subject, body):
    return (
        clean_value(subject) + " " + clean_value(body)
    ).strip()


# ------------------------------------------------------------
# 3. BUILD ORIGINAL DATASET LOOKUP
# ------------------------------------------------------------
# Compare against both raw subject/body and model_text.
# This avoids relying on only one text representation.

exact_lookup = defaultdict(set)
normalized_lookup = defaultdict(set)

print("\nBuilding original dataset reference hashes...")

for row in original.itertuples(index=False):
    source = str(row.source_id)

    raw_text = combine_text(row.subject, row.body)
    model_text = clean_value(row.model_text)

    for value in {raw_text, model_text}:
        if not value:
            continue

        exact_lookup[text_hash(value)].add(source)

        normalized_lookup[
            text_hash(normalized_text(value))
        ].add(source)

print("Original reference hashes created.")

# ------------------------------------------------------------
# 4. COMPARE TREC AGAINST ORIGINAL DATASETS
# ------------------------------------------------------------
print("\nChecking external dataset overlap...")

records = []

for row in trec.itertuples(index=False):
    value = clean_value(row.combined_text)

    exact_sources = exact_lookup.get(
        text_hash(value), set()
    )

    norm_sources = normalized_lookup.get(
        text_hash(normalized_text(value)), set()
    )

    all_sources = exact_sources | norm_sources

    records.append({
        "original_row_id": row.original_row_id,
        "label": row.label,
        "exact_overlap": bool(exact_sources),
        "normalized_overlap": bool(norm_sources),
        "any_overlap": bool(all_sources),
        "matched_sources": ";".join(sorted(all_sources))
    })

audit = pd.DataFrame(records)

# ------------------------------------------------------------
# 5. SUMMARIZE OVERLAP
# ------------------------------------------------------------
total = len(audit)
exact_count = int(audit["exact_overlap"].sum())
normalized_count = int(audit["normalized_overlap"].sum())
any_count = int(audit["any_overlap"].sum())
unmatched_count = int((~audit["any_overlap"]).sum())

summary = pd.DataFrame([{
    "original_corpus_records": len(original),
    "trec_cleaned_records": total,
    "exact_overlap_records": exact_count,
    "normalized_overlap_records": normalized_count,
    "any_exact_or_normalized_overlap": any_count,
    "no_detected_exact_or_normalized_overlap": unmatched_count
}])

# Count matching TREC records for each original source.
source_counts = defaultdict(int)

for sources in audit.loc[
    audit["any_overlap"], "matched_sources"
]:
    for source in sources.split(";"):
        if source:
            source_counts[source] += 1

source_summary = pd.DataFrame(
    [
        {"source": source, "matched_trec_records": count}
        for source, count in sorted(source_counts.items())
    ],
    columns=["source", "matched_trec_records"]
)

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------
audit.to_csv(AUDIT_PATH, index=False)
summary.to_csv(SUMMARY_PATH, index=False)
source_summary.to_csv(SOURCE_PATH, index=False)

print("\n" + "=" * 65)
print("CROSS-DATASET OVERLAP RESULTS")
print("=" * 65)

print(f"Cleaned TREC emails:              {total:,}")
print(f"Exact overlap:                    {exact_count:,}")
print(f"Normalized overlap:               {normalized_count:,}")
print(f"Any exact or normalized overlap:  {any_count:,}")
print(f"No detected overlap so far:       {unmatched_count:,}")

print("\nMATCHES BY ORIGINAL SOURCE")
if source_summary.empty:
    print("No exact or normalized overlap detected.")
else:
    print(source_summary.to_string(index=False))

print("\nFILES SAVED")
print(AUDIT_PATH)
print(SUMMARY_PATH)
print(SOURCE_PATH)

print("\nIMPORTANT")
print("No TREC emails have been deleted.")
print("No model training or evaluation was performed.")
print("Near-duplicate overlap checks are still required.")
print("Unmatched emails are not yet certified as independent.")
