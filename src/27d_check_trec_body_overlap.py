
import pandas as pd
from pathlib import Path
import hashlib
import re
import unicodedata

# ============================================================
# SCRIPT 27d: TREC 2007 BODY-LEVEL OVERLAP CHECK
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

original = pd.read_csv(
    DATA / "spam_near_duplicate_master_v2.csv",
    usecols=["source_id", "body", "clean_body"],
    low_memory=False
)

trec = pd.read_csv(
    DATA / "trec2007_cleaned.csv",
    usecols=["original_row_id", "label", "message"],
    low_memory=False
)

def normalize(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    value = value.casefold()
    value = re.sub(r"\s+", " ", value)
    return value.strip()

def fingerprint(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

print("=" * 60)
print("SCRIPT 27d: BODY-LEVEL OVERLAP CHECK")
print("=" * 60)

# Build normalized body hashes from both original
# body representations.
reference = set()

for col in ["body", "clean_body"]:
    for value in original[col]:
        text = normalize(value)
        if len(text) >= 100:
            reference.add(fingerprint(text))

# Process TREC bodies without displaying email content.
trec_bodies = trec["message"].map(normalize)

trec["body_length"] = trec_bodies.str.len()

trec["body_overlap"] = [
    fingerprint(text) in reference if len(text) >= 100
    else False
    for text in trec_bodies
]

# Diagnostic: compare the first 200 normalized characters.
# Matching prefixes are candidates, NOT proven duplicates.
reference_prefixes = set()

for col in ["body", "clean_body"]:
    for value in original[col]:
        text = normalize(value)
        if len(text) >= 200:
            reference_prefixes.add(fingerprint(text[:200]))

trec["prefix_200_match"] = [
    fingerprint(text[:200]) in reference_prefixes
    if len(text) >= 200 else False
    for text in trec_bodies
]

print("\nORIGINAL DATASET")
print(f"Records: {len(original):,}")

print("\nTREC DATASET")
print(f"Records: {len(trec):,}")

print("\nOVERLAP RESULTS")
print(
    "Exact normalized body matches:",
    f"{trec['body_overlap'].sum():,}"
)

print(
    "Matching 200-character body prefixes:",
    f"{trec['prefix_200_match'].sum():,}"
)

print(
    "TREC emails with body length below 100:",
    f"{(trec['body_length'] < 100).sum():,}"
)

# Save record IDs and match flags only.
output = RESULTS / "27d_trec_body_overlap_audit.csv"

trec[
    [
        "original_row_id",
        "label",
        "body_length",
        "body_overlap",
        "prefix_200_match"
    ]
].to_csv(output, index=False)

print("\nResults saved to:")
print(output)

print("\nNOTE:")
print("Prefix matches require additional verification.")
print("No datasets were modified.")
print("No model training or evaluation was performed.")
