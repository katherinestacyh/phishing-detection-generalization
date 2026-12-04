
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    auc,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

TRAIN_FILE = DATA / "controlled_train_label_checked_v2.csv"
TREC_FILE = DATA / "trec2007_cleaned.csv"

METRICS_FILE = RESULTS / "28_trec2007_model_metrics.csv"
COMPARISON_FILE = RESULTS / "28_validation_vs_trec.csv"
CONFUSION_FILE = RESULTS / "28_trec2007_confusion_matrices.csv"

SEED = 42

# TREC 2007 Kaggle label convention:
# 0 = legitimate, 1 = spam
# This must agree with the original project's project_label.
SPAM_LABEL = 1

print("=" * 65)
print("SCRIPT 28: EXTERNAL TREC 2007 MODEL EVALUATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

for path in [TRAIN_FILE, TREC_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

train = pd.read_csv(TRAIN_FILE, low_memory=False)
trec = pd.read_csv(TREC_FILE, low_memory=False)

required_train = {"model_text", "project_label"}
required_trec = {"combined_text", "label", "original_row_id"}

if not required_train.issubset(train.columns):
    raise ValueError("Missing training columns")

if not required_trec.issubset(trec.columns):
    raise ValueError("Missing TREC columns")

train["model_text"] = train["model_text"].fillna("").astype(str)
trec["combined_text"] = trec["combined_text"].fillna("").astype(str)

if train["model_text"].str.strip().eq("").any():
    raise ValueError("Empty training text detected")

if trec["combined_text"].str.strip().eq("").any():
    raise ValueError("Empty TREC text detected")

if not train["project_label"].isin([0, 1]).all():
    raise ValueError("Invalid training labels")

if not trec["label"].isin([0, 1]).all():
    raise ValueError("Invalid TREC labels")

if trec["original_row_id"].duplicated().any():
    raise ValueError("Duplicate TREC record IDs")

print("\nDATASETS")
print(f"Training emails: {len(train):,}")
print(f"TREC evaluation emails: {len(trec):,}")

print("\nTRAINING CLASS DISTRIBUTION")
print(train["project_label"].value_counts().sort_index())

print("\nTREC CLASS DISTRIBUTION")
print(trec["label"].value_counts().sort_index())

print("\nLABEL CONVENTION")
print("0 = legitimate")
print("1 = spam")

# ------------------------------------------------------------
# 2. TF-IDF FEATURES - SAME AS SCRIPT 23
# ------------------------------------------------------------

print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=30000,
    min_df=3,
    ngram_range=(1, 2),
    sublinear_tf=True,
)

# IMPORTANT:
# Fit TF-IDF only on the original training emails.
X_train = tfidf.fit_transform(train["model_text"])

# Transform TREC with the SAME fitted vocabulary.
X_trec = tfidf.transform(trec["combined_text"])

y_train = train["project_label"].to_numpy(dtype=int)
y_trec = trec["label"].to_numpy(dtype=int)

print(f"TF-IDF features learned: {X_train.shape[1]:,}")
print(f"Training feature matrix: {X_train.shape}")
print(f"TREC feature matrix: {X_trec.shape}")

# ------------------------------------------------------------
# 3. MODELS - SAME SETTINGS AS SCRIPT 23
# ------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=SEED,
    ),
    "Linear SVM": LinearSVC(
        C=1.0,
        dual=False,
        max_iter=5000,
        random_state=SEED,
    ),
}

# ------------------------------------------------------------
# 4. METRIC CALCULATION
# ------------------------------------------------------------

def calculate_metrics(y_true, predictions, scores):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision_curve, recall_curve, _ = (
        precision_recall_curve(y_true, scores)
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "average_precision": average_precision_score(
            y_true, scores
        ),
        "pr_auc_trapezoid": auc(
            recall_curve, precision_curve
        ),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ------------------------------------------------------------
# 5. TRAIN ON ORIGINAL DATA; EVALUATE ON TREC
# ------------------------------------------------------------

results = []
confusion_rows = []

for name, model in models.items():

    print("\n" + "-" * 65)
    print(f"MODEL: {name}")
    print("-" * 65)

    print("Training on original corrected training data...")
    model.fit(X_train, y_train)

    print("Evaluating on cleaned TREC 2007...")
    predictions = model.predict(X_trec)

    if name == "Logistic Regression":
        scores = model.predict_proba(X_trec)[:, SPAM_LABEL]
    else:
        scores = model.decision_function(X_trec)

    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores for {name}")

    metrics = calculate_metrics(
        y_trec, predictions, scores
    )

    results.append({
        "model": name,
        "dataset": "TREC_2007_external_exploratory",
        "training_emails": len(train),
        "evaluation_emails": len(trec),
        "overlap_status": "partial_checks_only",
        **metrics,
    })

    confusion_rows.append({
        "model": name,
        "true_negative": metrics["tn"],
        "false_positive": metrics["fp"],
        "false_negative": metrics["fn"],
        "true_positive": metrics["tp"],
    })

    print("\nEVALUATION METRICS")
    print(f"Accuracy:         {metrics['accuracy']:.4f}")
    print(f"Precision:        {metrics['precision']:.4f}")
    print(f"Recall:           {metrics['recall']:.4f}")
    print(f"F1-score:         {metrics['f1']:.4f}")
    print(f"Average Precision:{metrics['average_precision']:.4f}")
    print(f"PR-AUC (trap.):   {metrics['pr_auc_trapezoid']:.4f}")

    print("\nCONFUSION MATRIX")
    print(f"True Negatives:   {metrics['tn']:,}")
    print(f"False Positives:  {metrics['fp']:,}")
    print(f"False Negatives:  {metrics['fn']:,}")
    print(f"True Positives:   {metrics['tp']:,}")

    print("\nSECURITY INTERPRETATION")
    print(
        f"Spam missed: {metrics['fn']:,} "
        f"({metrics['false_negative_rate']:.2%} of actual spam)"
    )
    print(
        f"Legitimate emails falsely flagged: {metrics['fp']:,} "
        f"({metrics['false_positive_rate']:.2%} of actual legitimate)"
    )

# ------------------------------------------------------------
# 6. SAVE METRICS
# ------------------------------------------------------------

metrics_df = pd.DataFrame(results)
metrics_df.to_csv(METRICS_FILE, index=False)

pd.DataFrame(confusion_rows).to_csv(
    CONFUSION_FILE, index=False
)

# ------------------------------------------------------------
# 7. COMPARE WITH CORRECTED VALIDATION RESULTS
# ------------------------------------------------------------

validation_file = (
    RESULTS / "23_controlled_validation_metrics_v2.csv"
)

if validation_file.exists():
    validation = pd.read_csv(validation_file)

    keep = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "false_positive_rate",
        "false_negative_rate",
    ]

    comparison = validation[keep].merge(
        metrics_df[keep],
        on="model",
        suffixes=("_validation", "_trec"),
        validate="one_to_one",
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
    ]:
        comparison[f"{metric}_change_pp"] = 100 * (
            comparison[f"{metric}_trec"]
            - comparison[f"{metric}_validation"]
        )

    comparison.to_csv(
        COMPARISON_FILE, index=False
    )

    print("\n" + "=" * 65)
    print("CORRECTED VALIDATION VS EXTERNAL TREC")
    print("=" * 65)

    print(
        comparison[
            [
                "model",
                "f1_validation",
                "f1_trec",
                "f1_change_pp",
            ]
        ].to_string(index=False)
    )
else:
    print("\nValidation metrics not found.")
    print("TREC results were still saved.")

# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SCRIPT 28 COMPLETE")
print("=" * 65)

print("\nSaved:")
print(METRICS_FILE)
print(CONFUSION_FILE)

if validation_file.exists():
    print(COMPARISON_FILE)

print("\nIMPORTANT NOTES")
print("- Both models trained only on corrected original training data.")
print("- TREC was used for evaluation, not training.")
print("- Reserved final test set was not accessed.")
print("- Model configurations match Script 23.")
print("- TREC near-duplicate overlap was not fully investigated.")
print("- External evaluation results are exploratory.")
print("- No individual email text or predictions were exported.")
