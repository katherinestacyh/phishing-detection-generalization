# Spam Email Detection Generalization

IS 665: Cybersecurity Analytics — Fall 2026  
California State University, Long Beach  
Team 8: Katherine Hernandez and Jennifer Lopez

## Research Question

How well do machine-learning spam detection models generalize to emails from unseen data sources when source-specific patterns and duplicate leakage are controlled?

## Project Overview

This project evaluates Logistic Regression and Linear SVM classifiers using TF-IDF features to distinguish spam (1) from legitimate email (0). We examine controlled validation performance, leave-one-source-out (LOSO) generalization, adversarial text perturbations, and performance on an external TREC 2007 corpus.

The final corrected original data consists of 54,379 training, 12,019 validation, and 11,151 reserved test emails. The four evaluated sources are CEAS_08, Enron, Ling, and SpamAssasin (source ID spelling retained from the data).

## Data Handling

The original email data is not distributed in this repository. Data files are excluded via .gitignore. Reproducing the experiments requires obtaining the original licensed/available corpora and recreating the corrected local files using the preparation scripts. Do not publicly redistribute email records or private prediction/explanation files.

Core local inputs:
- data/controlled_train_label_checked_v2.csv
- data/controlled_validation_v2.csv
- data/controlled_test_v2.csv
- data/trec2007_cleaned.csv

The corrected splits use detected duplicate-family boundaries. Near-duplicate identification is approximate and cannot guarantee zero unseen overlap.

## Models

TF-IDF vectorization: max_features=30000, min_df=3, ngram_range=(1, 2), sublinear_tf=True. Vocabulary is fitted on training data only.

Logistic Regression: max_iter=1000, solver=liblinear, random_state=42.

Linear SVM: C=1.0, dual=False, max_iter=5000, random_state=42.

## Main Experiments

- Scripts 01–19b: data audit, exploratory analysis, duplicate controls, initial splits, and baselines.
- Scripts 20–23: controlled model comparisons, LOSO evaluation, confidence intervals, and corrected data-split verification.
- Scripts 24–26: error analysis, controlled adversarial perturbations, and LOSO visualization.
- Scripts 27–27d: external TREC 2007 inspection, cleaning, and limited overlap checks.
- Script 28: evaluation of original models on external TREC 2007 email data.
- Script 29: targeted normalization defense against predefined obfuscations and zero-width characters.
- Script 30: global coefficient-based feature importance and sampled individual prediction explanations.
- Script 31: final reserved test evaluation of the original model configurations.

## Key Results

| Dataset | Logistic Regression F1 | Linear SVM F1 |
|---|---:|---:|
| Corrected validation (12,019 emails) | 0.9873 | 0.9052 |
| Final reserved test (11,151 emails) | 0.9845 | 0.9894 |
| External TREC 2007 (63,569 cleaned emails) | 0.9367 | 0.9476 |

On the reserved test set, Logistic Regression produced 90 false positives and 69 false negatives. Linear SVM produced 57 false positives and 51 false negatives. The test set was opened after earlier experiments; no test-dependent tuning was performed.

The targeted normalization defense restored the clean-validation results under the predefined simulated obfuscation and zero-width-space attacks. It is not evidence of general robustness to unfamiliar or adaptive adversaries.

## Reproducibility

Create and activate a Python virtual environment, then install the dependencies listed in requirements.txt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The working directory must be the repository root. Key final experiment commands:

```bash
python src/23_verify_updated_model_evaluations.py
python src/25_adversarial_robustness_testing.py
python src/28_evaluate_trec2007.py
python src/29_adversarial_defense_testing.py
python src/30_model_explainability.py
```

Run Script 31 only as a documented final-evaluation reproduction, not for selecting or tuning a new model using test results. Its output-overwrite safeguards may require an appropriate clean reproduction workspace.

Script order for rebuilding all intermediate data depends on the original source files and is documented by the numbered preparation scripts. Their input paths should be verified before an independent reproduction attempt.

## Additional Documentation

The following documents provide additional details about the project:

- **[Model Card](docs/MODEL_CARD.md):** Describes the models, intended use, training data, evaluation results, limitations, and responsible AI considerations.
- **[Monitoring and Response Plan](docs/MONITORING_RESPONSE_PLAN.md):** Outlines proposed monitoring metrics, feedback procedures, analyst review, and responses to model performance deterioration.

These documents describe our research findings and proposed deployment safeguards. No production email filtering or live monitoring system was implemented.

## Limitations

- Source distributions and source-specific vocabulary influence generalization.
- LOSO and external TREC results vary from within-source validation/test outcomes.
- The external TREC dataset came from a third-party preprocessed release. Exact and normalized text overlap checks found no matches, but 156 potential body-prefix overlaps were not fully investigated.
- Email labels represent spam versus legitimate email, not exclusively verified phishing attacks.
- Some feature coefficients may capture corpus names or historical patterns rather than transferable spam indicators.
- Simulated attacks are not representative of all real-world adversarial strategies.
- No live deployment, operational monitoring, or analyst-response system was implemented.

## Responsible Use

Treat this project as a research prototype. Predictions should not automatically delete or block user messages without an appropriate review and appeal process. Production use would require additional data governance, independent evaluation, privacy safeguards, monitoring, and human oversight.

## Project Authors

Team 8 — Katherine Hernandez and Jennifer Lopez  
IS 665, California State University, Long Beach, Fall 2026
