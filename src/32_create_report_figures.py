from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

VALIDATION_TREC_FILE = RESULTS_DIR / "28_validation_vs_trec.csv"
FINAL_TEST_FILE = RESULTS_DIR / "31_final_test_metrics.csv"
DEFENSE_FILE = RESULTS_DIR / "29_before_after_defense.csv"

FIG1_PATH = FIGURES_DIR / "32_validation_test_trec_f1_comparison.png"
FIG2_PATH = FIGURES_DIR / "32_adversarial_defense_comparison.png"

print("=" * 70)
print("SCRIPT 32: CREATE FINAL REPORT FIGURES")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------
for path in [VALIDATION_TREC_FILE, FINAL_TEST_FILE, DEFENSE_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

validation_trec = pd.read_csv(VALIDATION_TREC_FILE)
final_test = pd.read_csv(FINAL_TEST_FILE)
defense = pd.read_csv(DEFENSE_FILE)

print("\nLoaded:")
print(f"- {VALIDATION_TREC_FILE}")
print(f"- {FINAL_TEST_FILE}")
print(f"- {DEFENSE_FILE}")

# ------------------------------------------------------------
# 2. FIGURE 1: VALIDATION VS FINAL TEST VS TREC F1
# ------------------------------------------------------------
print("\nCreating Figure 1: validation vs final test vs TREC F1 comparison...")

# Normalize model naming
def normalize_model_name(name):
    name = str(name).strip()
    if name.lower() == "logistic regression":
        return "Logistic Regression"
    if name.lower() == "linear svm":
        return "Linear SVM"
    return name

validation_trec["model"] = validation_trec["model"].map(normalize_model_name)
final_test["model"] = final_test["model"].map(normalize_model_name)

# Build combined table
records = []

for _, row in validation_trec.iterrows():
    records.append({
        "model": row["model"],
        "dataset": "Validation",
        "f1": row["f1_validation"]
    })
    records.append({
        "model": row["model"],
        "dataset": "TREC 2007",
        "f1": row["f1_trec"]
    })

# final test file may contain baseline row too, so filter to the two ML models
keep_models = {"Logistic Regression", "Linear SVM"}
final_test_subset = final_test[final_test["model"].isin(keep_models)].copy()

for _, row in final_test_subset.iterrows():
    records.append({
        "model": row["model"],
        "dataset": "Final Test",
        "f1": row["f1"]
    })

plot_df = pd.DataFrame(records)

dataset_order = ["Validation", "Final Test", "TREC 2007"]
model_order = ["Logistic Regression", "Linear SVM"]

pivot = (
    plot_df.pivot(index="dataset", columns="model", values="f1")
    .reindex(dataset_order)
    [model_order]
)

x = np.arange(len(pivot.index))
width = 0.35

plt.figure(figsize=(9, 6))
plt.bar(x - width / 2, pivot["Logistic Regression"], width, label="Logistic Regression")
plt.bar(x + width / 2, pivot["Linear SVM"], width, label="Linear SVM")

plt.xticks(x, pivot.index)
plt.ylim(0.85, 1.0)
plt.ylabel("F1-score")
plt.xlabel("Evaluation dataset")
plt.title("Model F1-score Across Validation, Final Test, and External TREC Data")
plt.legend()

# annotate bars
for i, value in enumerate(pivot["Logistic Regression"]):
    plt.text(x[i] - width / 2, value + 0.002, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

for i, value in enumerate(pivot["Linear SVM"]):
    plt.text(x[i] + width / 2, value + 0.002, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(FIG1_PATH, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {FIG1_PATH}")

# ------------------------------------------------------------
# 3. FIGURE 2: ADVERSARIAL DEFENSE BEFORE VS AFTER
# ------------------------------------------------------------
print("\nCreating Figure 2: adversarial defense comparison...")

defense["model"] = defense["model"].map(normalize_model_name)

# Keep the two attack scenarios that actually changed results
attack_order = ["keyword_obfuscation", "zero_width_words"]
attack_labels = {
    "keyword_obfuscation": "Keyword\nObfuscation",
    "zero_width_words": "Zero-Width\nWords"
}

defense_subset = defense[defense["scenario"].isin(attack_order)].copy()

# We will plot newly missed spam before vs after defense
def get_value(model, scenario, column):
    row = defense_subset[
        (defense_subset["model"] == model) &
        (defense_subset["scenario"] == scenario)
    ]
    if row.empty:
        raise ValueError(f"Missing row for {model}, {scenario}")
    return int(row.iloc[0][column])

lr_before = [get_value("Logistic Regression", s, "baseline_newly_missed") for s in attack_order]
lr_after = [get_value("Logistic Regression", s, "defense_newly_missed") for s in attack_order]
svm_before = [get_value("Linear SVM", s, "baseline_newly_missed") for s in attack_order]
svm_after = [get_value("Linear SVM", s, "defense_newly_missed") for s in attack_order]

x = np.arange(len(attack_order))
width = 0.2

plt.figure(figsize=(10, 6))
plt.bar(x - 1.5 * width, lr_before, width, label="LR Before Defense")
plt.bar(x - 0.5 * width, lr_after, width, label="LR After Defense")
plt.bar(x + 0.5 * width, svm_before, width, label="SVM Before Defense")
plt.bar(x + 1.5 * width, svm_after, width, label="SVM After Defense")

plt.xticks(x, [attack_labels[s] for s in attack_order])
plt.ylabel("Newly missed spam emails")
plt.xlabel("Adversarial scenario")
plt.title("Effect of Normalization Defense on Missed Spam Under Simulated Attacks")
plt.legend()

# annotate bars
all_series = [
    (x - 1.5 * width, lr_before),
    (x - 0.5 * width, lr_after),
    (x + 0.5 * width, svm_before),
    (x + 1.5 * width, svm_after),
]

for positions, values in all_series:
    for xpos, value in zip(positions, values):
        plt.text(xpos, value + 0.1, str(value), ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(FIG2_PATH, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {FIG2_PATH}")

# ------------------------------------------------------------
# 4. FINAL MESSAGE
# ------------------------------------------------------------
print("\n" + "=" * 70)
print("SCRIPT 32 COMPLETE")
print("=" * 70)
print("Created figures:")
print(f"- {FIG1_PATH}")
print(f"- {FIG2_PATH}")
print("\nUse these in Deliverable 4:")
print("1. Validation vs Final Test vs TREC F1 comparison")
print("2. Adversarial defense before vs after comparison")