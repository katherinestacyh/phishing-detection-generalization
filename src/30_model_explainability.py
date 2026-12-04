from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "controlled_train_label_checked_v2.csv"
VAL_FILE = DATA / "controlled_validation_v2.csv"
REFERENCE_FILE = DATA / "23_controlled_validation_predictions_v2_PRIVATE.csv"
KEY = ["source_id", "source_row"]
SEED = 42
TOP_N = 15
EXAMPLES_PER_TYPE = 3


def load_split(path, name):
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")
    columns = KEY + ["project_label", "model_text"]
    df = pd.read_csv(path, usecols=columns, dtype={"source_id": str}, low_memory=False)
    if df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"{name} has missing/duplicate record identifiers")
    df["source_row"] = pd.to_numeric(df["source_row"], errors="raise").astype("int64")
    if df["project_label"].isna().any() or not df["project_label"].isin([0, 1]).all():
        raise ValueError(f"{name} has invalid labels")
    df["model_text"] = df["model_text"].fillna("").astype(str)
    return df


def verify_against_script23(val, model_name, predictions):
    if not REFERENCE_FILE.exists():
        raise FileNotFoundError("Run Script 23 first; reference predictions are needed for verification")
    reference = pd.read_csv(
        REFERENCE_FILE, usecols=KEY + ["model", "predicted_label"],
        dtype={"source_id": str}, low_memory=False,
    )
    reference["source_row"] = pd.to_numeric(reference["source_row"], errors="raise").astype("int64")
    reference = reference.loc[reference["model"] == model_name].copy()
    if reference.duplicated(KEY).any() or len(reference) != len(val):
        raise ValueError(f"Unexpected reference prediction rows for {model_name}")
    check = val[KEY].copy()
    check["new_prediction"] = predictions
    merged = check.merge(reference[KEY + ["predicted_label"]], on=KEY,
                         how="left", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError(f"Script 23 reference IDs do not match for {model_name}")
    disagree = int((merged["new_prediction"] != merged["predicted_label"]).sum())
    if disagree:
        raise ValueError(f"{model_name} differs from Script 23 on {disagree} predictions")
    print(f"  PASS: {model_name} exactly reproduces Script 23 predictions")


def top_coefficient_table(model, feature_names, model_name):
    coef = model.coef_[0]
    rows = []
    for direction, indices in [
        ("spam", np.argsort(coef)[-TOP_N:][::-1]),
        ("legitimate", np.argsort(coef)[:TOP_N]),
    ]:
        for rank, i in enumerate(indices, 1):
            rows.append({"model": model_name, "direction": direction,
                         "rank": rank, "feature": feature_names[i],
                         "coefficient": float(coef[i])})
    return pd.DataFrame(rows)


def plot_top_features(table, model_name):
    # Each model gets a separate figure. Positive weights favor spam;
    # negative weights favor legitimate. This is association, not causation.
    subset = pd.concat([
        table.loc[table["direction"] == "legitimate"].head(10).iloc[::-1],
        table.loc[table["direction"] == "spam"].head(10).iloc[::-1],
    ], ignore_index=True)
    labels = subset["feature"].astype(str).tolist()
    weights = subset["coefficient"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(weights)), weights)
    ax.set_yticks(range(len(weights)), labels=labels)
    ax.set_xlabel("Model coefficient (negative = legitimate; positive = spam)")
    ax.set_title(f"Most influential TF-IDF features — {model_name}")
    ax.axvline(0, linewidth=1)
    fig.tight_layout()
    slug = "logistic_regression" if model_name == "Logistic Regression" else "linear_svm"
    path = FIGURES / f"30_feature_coefficients_{slug}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def local_explanations(model, x_val, val, predictions, model_name, feature_names):
    """Explain contributions for a reproducible handful of validation emails.

    A linear text model's score is intercept + sum(TF-IDF value * weight).
    Local contributions indicate how the *fitted model* scored observed terms.
    """
    truth = val["project_label"].to_numpy(dtype=int)
    categories = {
        "false_positive": (truth == 0) & (predictions == 1),
        "false_negative": (truth == 1) & (predictions == 0),
        "true_positive": (truth == 1) & (predictions == 1),
        "true_negative": (truth == 0) & (predictions == 0),
    }
    chosen = []
    for kind, mask in categories.items():
        # First rows in stable source_id/source_row order, not best-looking examples.
        indices = np.flatnonzero(mask)
        indices = sorted(indices, key=lambda i: (str(val.iloc[i]["source_id"]),
                                                  int(val.iloc[i]["source_row"])))
        for i in indices[:EXAMPLES_PER_TYPE]:
            chosen.append((int(i), kind))

    coef = model.coef_[0]
    intercept = float(model.intercept_[0])
    rows = []
    examples = []
    for idx, kind in chosen:
        vector = x_val.getrow(idx)
        contributions = vector.data * coef[vector.indices]
        raw_margin = intercept + float(contributions.sum())
        examples.append({
            "source_id": str(val.iloc[idx]["source_id"]),
            "source_row": int(val.iloc[idx]["source_row"]),
            "model": model_name, "error_type": kind,
            "actual_label": int(truth[idx]), "predicted_label": int(predictions[idx]),
            "linear_score": raw_margin,
            "nonzero_features": int(vector.nnz),
        })
        if not len(contributions):
            continue
        positive = np.argsort(contributions)[-5:][::-1]
        negative = np.argsort(contributions)[:5]
        kept = list(dict.fromkeys([int(x) for x in list(positive) + list(negative)]))
        for j in kept:
            rows.append({
                "source_id": str(val.iloc[idx]["source_id"]),
                "source_row": int(val.iloc[idx]["source_row"]),
                "model": model_name, "error_type": kind,
                "feature": feature_names[vector.indices[j]],
                "tfidf_value": float(vector.data[j]),
                "coefficient": float(coef[vector.indices[j]]),
                "contribution_to_spam_score": float(contributions[j]),
            })
    return pd.DataFrame(examples), pd.DataFrame(rows)


def main():
    print("=" * 68)
    print("SCRIPT 30: MODEL EXPLAINABILITY")
    print("=" * 68)
    train = load_split(TRAIN_FILE, "training")
    val = load_split(VAL_FILE, "validation")
    if set(map(tuple, train[KEY].to_numpy())) & set(map(tuple, val[KEY].to_numpy())):
        raise ValueError("Training and validation IDs overlap")
    print(f"Training={len(train):,} | Validation={len(val):,}")
    print("Reserved test and TREC are NOT accessed")

    vec = TfidfVectorizer(
        max_features=30000, min_df=3, ngram_range=(1, 2), sublinear_tf=True
    )
    x_train = vec.fit_transform(train["model_text"])
    x_val = vec.transform(val["model_text"])
    y_train = train["project_label"].to_numpy(dtype=int)
    y_val = val["project_label"].to_numpy(dtype=int)
    features = vec.get_feature_names_out()
    print(f"TF-IDF features: {len(features):,}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, solver="liblinear", random_state=SEED
        ),
        "Linear SVM": LinearSVC(
            C=1.0, dual=False, max_iter=5000, random_state=SEED
        ),
    }
    all_coefficients = []
    all_examples = []
    all_contributions = []
    for name, model in models.items():
        print(f"\nTraining {name} on corrected original training set...")
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        verify_against_script23(val, name, pred)
        print(f"  Corrected validation F1: {f1_score(y_val, pred):.4f}")
        table = top_coefficient_table(model, features, name)
        all_coefficients.append(table)
        figure = plot_top_features(table, name)
        print(f"  Figure saved: {figure.relative_to(ROOT)}")
        print("  Highest-weight spam-associated features:",
              ", ".join(table.loc[table.direction == "spam", "feature"].head(5)))
        print("  Highest-weight legitimate-associated features:",
              ", ".join(table.loc[table.direction == "legitimate", "feature"].head(5)))
        examples, contributions = local_explanations(
            model, x_val, val, pred, name, features
        )
        all_examples.append(examples)
        all_contributions.append(contributions)
        print("  Sampled validation cases:", examples.error_type.value_counts().to_dict())

    coefficients_path = RESULTS / "30_top_model_features.csv"
    pd.concat(all_coefficients, ignore_index=True).to_csv(coefficients_path, index=False)
    # Record IDs + per-email explanation output remain local / gitignored.
    examples_path = DATA / "30_explanation_examples_PRIVATE.csv"
    contribution_path = DATA / "30_explanation_contributions_PRIVATE.csv"
    pd.concat(all_examples, ignore_index=True).to_csv(examples_path, index=False)
    pd.concat(all_contributions, ignore_index=True).to_csv(contribution_path, index=False)
    print("\nSaved:")
    for path in [coefficients_path, examples_path, contribution_path]:
        print(" -", path)
    print("\nNo raw email text exported. Review feature coefficients for sensitive terms before publishing.")
    print("These are linear model associations, not causal explanations.")
    print("Script 29's targeted normalization defense is a separate candidate; this script explains the Script 23 baselines.")
    print("Reserved test and TREC were not evaluated.")


if __name__ == "__main__":
    main()
