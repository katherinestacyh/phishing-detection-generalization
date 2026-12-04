
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
TRAIN_FILE = DATA / "controlled_train_label_checked_v2.csv"
VAL_FILE = DATA / "controlled_validation_v2.csv"
TEST_FILE = DATA / "controlled_test_v2.csv"  # IDs/groups only; no evaluation
REFERENCE_PREDICTIONS = DATA / "23_controlled_validation_predictions_v2_PRIVATE.csv"
SEED = 42
KEY = ["source_id", "source_row"]
GROUP = "leakage_group_id"
SOURCES = {"CEAS_08", "Enron", "Ling", "SpamAssasin"}

# Same deterministic attacks as Script 25.
OBFUSCATIONS = {
    "free": "fr33", "prize": "pr1ze", "winner": "w1nner",
    "urgent": "urg3nt", "verify": "ver1fy", "account": "acc0unt",
    "password": "passw0rd", "bonus": "b0nus", "offer": "0ffer",
    "click": "cl1ck", "reward": "rew4rd", "money": "m0ney",
    "limited": "lim1ted", "congratulations": "congratulati0ns",
}
KEYWORD_PATTERN = re.compile(
    r"\b(?:" + "|".join(map(re.escape, OBFUSCATIONS)) + r")\b", re.IGNORECASE
)
LONG_WORD_PATTERN = re.compile(r"\b[A-Za-z]{7,}\b")
PROTECTED_PATTERN = re.compile(r"https?://\S+|www\.\S+|\S+@\S+", re.IGNORECASE)


def change_case(text):
    return text.swapcase()


def obfuscate_keywords(text):
    replaced = 0
    def replace(match):
        nonlocal replaced
        if replaced >= 3:
            return match.group(0)
        replaced += 1
        return OBFUSCATIONS[match.group(0).lower()]
    return KEYWORD_PATTERN.sub(replace, text)


def insert_zero_width_spaces(text):
    protected = [(m.start(), m.end()) for m in PROTECTED_PATTERN.finditer(text)]
    inserted = 0
    def replace(match):
        nonlocal inserted
        if inserted >= 3 or any(a <= match.start() < b for a, b in protected):
            return match.group(0)
        word = match.group(0)
        halfway = len(word) // 2
        inserted += 1
        return word[:halfway] + "\u200b" + word[halfway:]
    return LONG_WORD_PATTERN.sub(replace, text)

PERTURBATIONS = {
    "case_change": change_case,
    "keyword_obfuscation": obfuscate_keywords,
    "zero_width_words": insert_zero_width_spaces,
}

# Targeted preprocessing defense, deliberately matched to the *known* attacks.
# It is NOT a claim of robustness against adaptive or unknown obfuscations.
REVERSE_OBFUSCATIONS = {v: k for k, v in OBFUSCATIONS.items()}
REVERSE_PATTERN = re.compile(
    r"\b(?:" + "|".join(map(re.escape, REVERSE_OBFUSCATIONS)) + r")\b",
    re.IGNORECASE,
)
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def defend(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(ZERO_WIDTH)
    text = REVERSE_PATTERN.sub(lambda m: REVERSE_OBFUSCATIONS[m.group(0).lower()], text)
    return text


def read_split(path, include_text):
    if not path.is_file():
        raise FileNotFoundError(path)
    cols = KEY + [GROUP] + (["project_label", "model_text"] if include_text else [])
    df = pd.read_csv(path, usecols=cols, dtype={"source_id": str}, low_memory=False)
    if df[KEY + [GROUP]].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"Missing identifiers or duplicate record IDs in {path.name}")
    df["source_row"] = pd.to_numeric(df["source_row"], errors="raise").astype("int64")
    df[GROUP] = df[GROUP].astype(str)
    if include_text:
        if not df["project_label"].isin([0, 1]).all():
            raise ValueError(f"Invalid labels in {path.name}")
        df["model_text"] = df["model_text"].fillna("").astype(str)
    return df


def check_splits(train, val, test):
    for name_a, a, name_b, b in [
        ("train", train, "validation", val),
        ("train", train, "reserved test", test),
        ("validation", val, "reserved test", test),
    ]:
        a_ids = set(a[KEY].itertuples(index=False, name=None))
        b_ids = set(b[KEY].itertuples(index=False, name=None))
        if a_ids & b_ids or set(a[GROUP]) & set(b[GROUP]):
            raise ValueError(f"Split leakage detected: {name_a} vs {name_b}")
    if set(train["source_id"]) != SOURCES or set(val["source_id"]) != SOURCES:
        raise ValueError("Unexpected training or validation sources")


def vectorizer():
    return TfidfVectorizer(max_features=30000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)


def models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver="liblinear", random_state=SEED),
        "Linear SVM": LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=SEED),
    }


def report_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
        "fnr": fn / (fn + tp) if fn + tp else np.nan,
    }


def verify_original_against_script23(val, baseline):
    if not REFERENCE_PREDICTIONS.is_file():
        raise FileNotFoundError(f"Script 23 prediction file missing: {REFERENCE_PREDICTIONS}")
    ref = pd.read_csv(REFERENCE_PREDICTIONS,
                      usecols=KEY + ["model", "predicted_label"], dtype={"source_id": str})
    ref["source_row"] = pd.to_numeric(ref["source_row"], errors="raise").astype("int64")
    if ref.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate IDs/models in Script 23 predictions")
    rows = []
    for model_name, prediction in baseline.items():
        piece = val[KEY].copy()
        piece["model"] = model_name
        piece["predicted_label"] = prediction
        rows.append(piece)
    actual = pd.concat(rows, ignore_index=True)
    check = actual.merge(ref, on=KEY + ["model"], how="left", validate="one_to_one",
                         suffixes=("_new", "_script23"), indicator=True)
    if len(actual) != len(ref) or (check["_merge"] != "both").any() or (
        check["predicted_label_new"] != check["predicted_label_script23"]
    ).any():
        raise ValueError("Baseline differs from Script 23; stop and investigate")
    print("PASS: baseline predictions exactly reproduce Script 23")


def main():
    print("=" * 68)
    print("SCRIPT 29: ADVERSARIAL DEFENSE EXPERIMENT")
    print("=" * 68)
    train = read_split(TRAIN_FILE, True)
    val = read_split(VAL_FILE, True)
    test = read_split(TEST_FILE, False)
    check_splits(train, val, test)
    print(f"Train={len(train):,} | Validation={len(val):,} | reserved test NOT evaluated")

    original_train = train["model_text"].tolist()
    original_val = val["model_text"].tolist()
    y_train = train["project_label"].to_numpy(dtype=int)
    y_val = val["project_label"].to_numpy(dtype=int)

    # Two complete pipelines: original baseline and defense consistently
    # applied to BOTH model fitting and inference.
    approaches = {
        "baseline": (original_train, original_val),
        "normalized_defense": (
            [defend(text) for text in original_train],
            [defend(text) for text in original_val],
        ),
    }

    attacks = {"clean": original_val}
    for attack_name, func in PERTURBATIONS.items():
        attacks[attack_name] = [func(text) for text in original_val]

    results = []
    clean_preds = {}
    attacked_preds = {}
    for approach_name, (training_text, clean_eval_text) in approaches.items():
        print(f"\n=== {approach_name.upper()} ===")
        tfidf = vectorizer()
        x_train = tfidf.fit_transform(training_text)
        x_clean = tfidf.transform(clean_eval_text)
        for model_name, model in models().items():
            print(f"Training {model_name}...")
            model.fit(x_train, y_train)
            clean_pred = model.predict(x_clean)
            clean_preds[(approach_name, model_name)] = clean_pred
            for attack_name, attack_text in attacks.items():
                # Baseline: raw attacked text; defended: normalize attacked text.
                input_text = attack_text if approach_name == "baseline" else [defend(t) for t in attack_text]
                pred = clean_pred if attack_name == "clean" else model.predict(tfidf.transform(input_text))
                attacked_preds[(approach_name, model_name, attack_name)] = pred
                metrics = report_metrics(y_val, pred)
                text_changed = np.fromiter(
                    (left != right for left, right in zip(original_val, attack_text)),
                    dtype=bool, count=len(original_val),
                )
                # Newly missed and newly flagged always compare against
                # THIS pipeline's own predictions on CLEAN emails.
                new_missed = int(np.sum(
                    text_changed & (y_val == 1) & (clean_pred == 1) & (pred == 0)
                ))
                new_flagged = int(np.sum(
                    text_changed & (y_val == 0) & (clean_pred == 0) & (pred == 1)
                ))
                flips = int(np.sum(clean_pred != pred))
                results.append({
                    "approach": approach_name,
                    "model": model_name,
                    "scenario": attack_name,
                    "emails": len(val),
                    "emails_modified": int(text_changed.sum()),
                    "prediction_flips_from_own_clean": flips,
                    "newly_missed_spam_from_own_clean": new_missed,
                    "newly_flagged_legitimate_from_own_clean": new_flagged,
                    **metrics,
                })
                print(f"  {attack_name:22s} F1={metrics['f1']:.4f} FN={metrics['fn']:,} "
                      f"FP={metrics['fp']:,} newly_missed={new_missed} "
                      f"newly_flagged={new_flagged}")
        del x_train, x_clean

    verify_original_against_script23(val, {
        m: clean_preds[("baseline", m)] for m in models()
    })

    output = pd.DataFrame(results)
    output.to_csv(RESULTS / "29_defense_comparison.csv", index=False)
    # Also compare the two pipelines on the SAME attacked emails and on clean.
    comparative = []
    for name in models():
        for scenario in attacks:
            base = output.loc[(output["approach"] == "baseline") &
                              (output["model"] == name) & (output["scenario"] == scenario)].iloc[0]
            defense = output.loc[(output["approach"] == "normalized_defense") &
                                 (output["model"] == name) & (output["scenario"] == scenario)].iloc[0]
            comparative.append({
                "model": name, "scenario": scenario,
                "baseline_f1": base["f1"], "defense_f1": defense["f1"],
                "f1_change_pp": 100 * (defense["f1"] - base["f1"]),
                "baseline_fn": base["fn"], "defense_fn": defense["fn"],
                "baseline_fp": base["fp"], "defense_fp": defense["fp"],
                "baseline_newly_missed": base["newly_missed_spam_from_own_clean"],
                "defense_newly_missed": defense["newly_missed_spam_from_own_clean"],
                "baseline_newly_flagged": base["newly_flagged_legitimate_from_own_clean"],
                "defense_newly_flagged": defense["newly_flagged_legitimate_from_own_clean"],
            })
    comparison = pd.DataFrame(comparative)
    comparison.to_csv(RESULTS / "29_before_after_defense.csv", index=False)
    print("\n=== BEFORE VS AFTER DEFENSE ===")
    print(comparison[["model", "scenario", "baseline_fn", "defense_fn", "baseline_fp",
                      "defense_fp", "baseline_newly_missed", "defense_newly_missed"]].to_string(index=False))
    print("\nSaved results/29_defense_comparison.csv and results/29_before_after_defense.csv")
    print("Note: This defense specifically reverses the simulated obfuscations.")
    print("Its performance does not establish protection from unseen/adaptive attacks.")
    print("No raw email text was exported. Reserved test and TREC were not evaluated.")


if __name__ == "__main__":
    main()
