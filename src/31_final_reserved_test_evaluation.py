

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve, auc, confusion_matrix,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

TRAIN_FILE = DATA / "controlled_train_label_checked_v2.csv"
VALIDATION_FILE = DATA / "controlled_validation_v2.csv"
TEST_FILE = DATA / "controlled_test_v2.csv"
REFERENCE_FILE = DATA / "23_controlled_validation_predictions_v2_PRIVATE.csv"

METRICS_FILE = RESULTS / "31_final_test_metrics.csv"
BY_SOURCE_FILE = RESULTS / "31_final_test_by_source.csv"
CONFUSION_FILE = RESULTS / "31_final_test_confusion_matrices.csv"
CONFIG_FILE = RESULTS / "31_final_test_protocol.csv"

KEY = ["source_id", "source_row"]
GROUP = "leakage_group_id"
SOURCES = {"CEAS_08", "Enron", "Ling", "SpamAssasin"}
SEED = 42
EXPECTED_COUNTS = {"training": 54379, "validation": 12019, "reserved test": 11151}


def load_split(path: Path, name: str, include_text: bool = True) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")
    df = pd.read_csv(path, low_memory=False, dtype={"source_id": str})
    needed = set(KEY + [GROUP, "project_label"] + (["model_text"] if include_text else []))
    if not needed.issubset(df.columns):
        raise ValueError(f"{name} missing columns: {sorted(needed - set(df.columns))}")
    if df[KEY + [GROUP, "project_label"]].isna().any().any():
        raise ValueError(f"{name} has missing IDs, groups or labels")
    if df.duplicated(KEY).any():
        raise ValueError(f"{name} has duplicate source/row IDs")
    if not df["project_label"].isin([0, 1]).all():
        raise ValueError(f"{name} contains invalid labels")
    df["source_row"] = pd.to_numeric(df["source_row"], errors="raise").astype("int64")
    df[GROUP] = df[GROUP].astype(str)
    if include_text:
        df["model_text"] = df["model_text"].fillna("").astype(str)
        if df["model_text"].str.strip().eq("").any():
            raise ValueError(f"{name} contains empty model text")
    return df


def record_keys(df):
    return set(df[KEY].itertuples(index=False, name=None))


def check_boundaries(train, val, test):
    for left_name, a, right_name, b in [
        ("training", train, "validation", val),
        ("training", train, "reserved test", test),
        ("validation", val, "reserved test", test),
    ]:
        if record_keys(a) & record_keys(b):
            raise ValueError(f"Record overlap between {left_name} and {right_name}")
        if set(a[GROUP]) & set(b[GROUP]):
            raise ValueError(f"Detected duplicate-family overlap between {left_name} and {right_name}")
    for label, frame in [
        ("training", train), ("validation", val), ("reserved test", test)
    ]:
        if len(frame) != EXPECTED_COUNTS[label]:
            raise ValueError(f"{label} count changed: {len(frame):,}; expected {EXPECTED_COUNTS[label]:,}")
        if not set(frame["source_id"]).issubset(SOURCES):
            raise ValueError(f"Unexpected source(s) in {label}")
        if frame["project_label"].nunique() != 2:
            raise ValueError(f"Both classes are required in {label}")
    print("PASS: record IDs and detected duplicate-family groups are disjoint across all splits.")


def make_vectorizer():
    return TfidfVectorizer(
        max_features=30000, min_df=3, ngram_range=(1, 2),
        sublinear_tf=True,
    )


def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, solver="liblinear", random_state=SEED,
        ),
        "Linear SVM": LinearSVC(
            C=1.0, dual=False, max_iter=5000, random_state=SEED,
        ),
    }


def scores_for(model, name, matrix):
    if name == "Logistic Regression":
        return model.predict_proba(matrix)[:, 1]
    return model.decision_function(matrix)


def calculate_metrics(y, pred, score):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    score = np.asarray(score, dtype=float)
    if not (len(y) == len(pred) == len(score)):
        raise ValueError("Metric array lengths differ")
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite score encountered")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(y, score)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "average_precision": average_precision_score(y, score),
        "pr_auc_trapezoid": auc(recall_curve, precision_curve),
        "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
        "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def verify_script23_validation(val, models, x_val):
    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Script 23 prediction reference missing: {REFERENCE_FILE}. "
            "Do not open the final test until validation reproducibility is verified."
        )
    ref = pd.read_csv(
        REFERENCE_FILE, usecols=KEY + ["model", "predicted_label"],
        dtype={"source_id": str}, low_memory=False,
    )
    ref["source_row"] = pd.to_numeric(ref["source_row"], errors="raise").astype("int64")
    if ref.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate record/model combinations in Script 23 reference")
    if len(ref) != len(val) * len(models):
        raise ValueError("Script 23 reference prediction row count mismatch")
    for name, model in models.items():
        prediction = model.predict(x_val)
        actual = val[KEY].copy()
        actual["predicted_label"] = prediction
        expected = ref.loc[ref["model"] == name, KEY + ["predicted_label"]]
        merged = actual.merge(
            expected, on=KEY, validate="one_to_one", how="left",
            suffixes=("_new", "_script23"), indicator=True,
        )
        if len(expected) != len(val) or (merged["_merge"] != "both").any():
            raise ValueError(f"Script 23 reference records differ for {name}")
        differing = int((merged["predicted_label_new"] != merged["predicted_label_script23"]).sum())
        if differing:
            raise ValueError(f"{name} differs from Script 23 on {differing} validation emails")
        print(f"  PASS: {name} reproduces Script 23; validation F1={f1_score(val['project_label'], prediction):.4f}")


def save_plot(metrics_df, confusion, y_test, preds, scores):
    # Graphs are created only from final, already-locked predictions.
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay

    names = ["Majority Class Dummy", "Logistic Regression", "Linear SVM"]
    f1_values = [float(metrics_df.loc[metrics_df["model"] == n, "f1"].iloc[0]) for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, f1_values)
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Final reserved-test F1 comparison")
    ax.tick_params(axis="x", labelrotation=12)
    for bar, value in zip(bars, f1_values):
        ax.text(bar.get_x() + bar.get_width()/2, value + 0.015, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIGURES / "31_final_test_f1_comparison.png", dpi=180)
    plt.close(fig)

    # PR plot for actual machine-learning models, not dummy constant-score curve.
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in ["Logistic Regression", "Linear SVM"]:
        PrecisionRecallDisplay.from_predictions(y_test, scores[name], name=name, ax=ax)
    ax.set_title("Final reserved-test precision–recall curves")
    fig.tight_layout()
    fig.savefig(FIGURES / "31_final_test_precision_recall.png", dpi=180)
    plt.close(fig)

    for name in ["Logistic Regression", "Linear SVM"]:
        matrix = confusion_matrix(y_test, preds[name], labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        ConfusionMatrixDisplay(matrix, display_labels=["Legitimate", "Spam"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"Final reserved test — {name}")
        fig.tight_layout()
        slug = "logistic_regression" if name == "Logistic Regression" else "linear_svm"
        fig.savefig(FIGURES / f"31_final_test_confusion_{slug}.png", dpi=180)
        plt.close(fig)


def main():
    print("=" * 72)
    print("SCRIPT 31: FINAL RESERVED TEST EVALUATION")
    print("=" * 72)
    # Prevent accidental re-use/replacement of the one-time final test outputs.
    existing = [p for p in [METRICS_FILE, BY_SOURCE_FILE, CONFUSION_FILE, CONFIG_FILE]
                if p.exists()]
    if existing:
        raise FileExistsError(
            "Final evaluation results already exist. Do not rerun/tune against the "
            "reserved test. Existing files: " + ", ".join(p.name for p in existing)
        )

    train = load_split(TRAIN_FILE, "training")
    val = load_split(VALIDATION_FILE, "validation")
    # Initially use reserved-test identifiers/groups/labels solely for structural checks.
    test_meta = load_split(TEST_FILE, "reserved test", include_text=False)
    check_boundaries(train, val, test_meta)
    print(f"Training={len(train):,} | Validation={len(val):,} | Reserved test={len(test_meta):,}")

    print("\nFitting original Script 23 TF-IDF and fixed model configurations...")
    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train["model_text"])
    x_val = vectorizer.transform(val["model_text"])
    y_train = train["project_label"].to_numpy(dtype=int)
    models = make_models()
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
    verify_script23_validation(val, models, x_val)

    # Only after validation replication: open reserved-test text and evaluate the fixed models.
    print("\nValidation reproduced. Opening reserved test for the first final evaluation.")
    test = load_split(TEST_FILE, "reserved test")
    if not test[KEY + [GROUP, "project_label"]].equals(
        test_meta[KEY + [GROUP, "project_label"]]
    ):
        raise ValueError("Reserved test metadata changed during this run")
    x_test = vectorizer.transform(test["model_text"])
    y_test = test["project_label"].to_numpy(dtype=int)

    # A simple naive reference comparator, fitted ONLY on corrected training labels.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(x_train, y_train)

    all_models = {"Majority Class Dummy": dummy, **models}
    preds = {}
    scores = {}
    metric_rows = []
    source_rows = []
    confusion_rows = []
    for name, model in all_models.items():
        pred = model.predict(x_test)
        if name == "Majority Class Dummy":
            classes = list(model.classes_)
            score = model.predict_proba(x_test)[:, classes.index(1)]
        else:
            score = scores_for(model, name, x_test)
        preds[name] = pred
        scores[name] = score
        result = calculate_metrics(y_test, pred, score)
        metric_rows.append({
            "model": name,
            "dataset": "corrected_reserved_test_v2",
            "train_emails": len(train),
            "test_emails": len(test),
            **result,
        })
        confusion_rows.append({
            "model": name, "tn": result["tn"], "fp": result["fp"],
            "fn": result["fn"], "tp": result["tp"],
        })
        for source in sorted(test["source_id"].unique()):
            mask = test["source_id"].to_numpy() == source
            if len(set(y_test[mask])) < 2:
                continue
            sub = calculate_metrics(y_test[mask], pred[mask], score[mask])
            source_rows.append({"model": name, "source": source, "emails": int(mask.sum()), **sub})
        print(
            f"  {name:21s} F1={result['f1']:.4f} "
            f"Precision={result['precision']:.4f} Recall={result['recall']:.4f} "
            f"AP={result['average_precision']:.4f} FP={result['fp']:,} FN={result['fn']:,}"
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(METRICS_FILE, index=False)
    pd.DataFrame(source_rows).to_csv(BY_SOURCE_FILE, index=False)
    pd.DataFrame(confusion_rows).to_csv(CONFUSION_FILE, index=False)
    pd.DataFrame([
        {"setting": "training_file", "value": TRAIN_FILE.name},
        {"setting": "validation_file", "value": VALIDATION_FILE.name},
        {"setting": "reserved_test_file", "value": TEST_FILE.name},
        {"setting": "test_evaluated_once", "value": True},
        {"setting": "train_only_tfidf_fit", "value": True},
        {"setting": "tfidf_max_features", "value": 30000},
        {"setting": "tfidf_min_df", "value": 3},
        {"setting": "tfidf_ngram_range", "value": "(1, 2)"},
        {"setting": "tfidf_sublinear_tf", "value": True},
        {"setting": "logistic_regression", "value": "liblinear; max_iter=1000; random_state=42"},
        {"setting": "linear_svm", "value": "C=1.0; dual=False; max_iter=5000; random_state=42"},
        {"setting": "majority_dummy", "value": "most_frequent"},
        {"setting": "model_selection_before_test", "value": "Logistic Regression primary; SVM comparator"},
        {"setting": "normalization_defense_included", "value": False},
        {"setting": "test_used_for_tuning", "value": False},
    ]).to_csv(CONFIG_FILE, index=False)
    save_plot(pd.DataFrame(metric_rows), pd.DataFrame(confusion_rows), y_test, preds, scores)

    print("\n" + "=" * 72)
    print("FINAL TEST EVALUATION COMPLETE")
    print("=" * 72)
    print("Reports:")
    for p in [METRICS_FILE, BY_SOURCE_FILE, CONFUSION_FILE, CONFIG_FILE]:
        print(f" - {p.relative_to(ROOT)}")
    print("Figures:")
    for p in sorted(FIGURES.glob("31_*.png")):
        print(f" - {p.relative_to(ROOT)}")
    print("\nNo model tuning, retraining after results, or test-dependent selection was performed.")
    print("Test predictions and raw emails were not exported.")
    print("Report these as final reserved-test metrics for the ORIGINAL models.")
    print("The Script 29 defense is separate and is not part of these test results.")
    print("Near-duplicate grouping remains approximate, not a guarantee of zero leakage.")


if __name__ == "__main__":
    main()
