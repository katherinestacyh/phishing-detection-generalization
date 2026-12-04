# Model Card: Spam Email Detection Generalization

**Project:** IS 665 Cybersecurity Analytics - Team 8  
**Institution:** California State University, Long Beach  
**Models:** TF-IDF + Logistic Regression; TF-IDF + Linear SVM  
**Version:** Research evaluation, Fall 2026

## 1. Model Overview

This project evaluates two machine-learning classifiers designed to distinguish spam emails from legitimate emails. Both models use TF-IDF text features and binary classification, where 1 represents spam and 0 represents legitimate email.

The primary objective is to investigate how well these models generalize across email sources, particularly when duplicate leakage and source-specific patterns are controlled.

## 2. Intended Use

The models are intended for educational research and comparative cybersecurity analysis. They may help demonstrate how automated spam detection could support email filtering and security monitoring.

They are not production-ready systems and should not be used as the sole basis for automatically deleting or permanently blocking emails.

## 3. Training and Evaluation Data

The original dataset contains emails from four sources: CEAS_08, Enron, Ling, and SpamAssasin.

After cleaning and leakage-control procedures, the corrected datasets contain:

| Split | Emails |
|---|---:|
| Training | 54,379 |
| Validation | 12,019 |
| Reserved test | 11,151 |

An additional 63,569 cleaned emails from a preprocessed TREC 2007 dataset were used for exploratory external evaluation.

The project used detected duplicate-family groupings to reduce overlap between the original splits. However, near-duplicate detection is approximate, and the external dataset was not fully verified for all potential overlaps.

## 4. Model Development

Both models use TF-IDF with a maximum of 30,000 features, a minimum document frequency of 3, unigram and bigram features, and sublinear term-frequency scaling.

Logistic Regression uses the `liblinear` solver, a maximum of 1,000 iterations, and random state 42.

Linear SVM uses `C=1.0`, `dual=False`, a maximum of 5,000 iterations, and random state 42.

The TF-IDF vocabulary was fitted using training data only.

## 5. Evaluation Results

| Dataset | Logistic Regression F1 | Linear SVM F1 |
|---|---:|---:|
| Controlled validation | 0.9873 | 0.9052 |
| Reserved test | 0.9845 | 0.9894 |
| External TREC 2007 | 0.9367 | 0.9476 |

On the final reserved test set, Logistic Regression produced 90 false positives and 69 false negatives. Linear SVM produced 57 false positives and 51 false negatives.

Leave-one-source-out evaluation also demonstrated that model performance varied depending on which email source was excluded during training.

## 6. Interpretability

We examined TF-IDF feature coefficients to understand the models' predictions.

Both models associated some promotional language with spam but also assigned substantial weights to source-related features, including terms associated with Enron emails.

These findings suggest that the models may rely partly on source-specific vocabulary. Feature coefficients represent statistical associations, not causal explanations.

## 7. Adversarial Robustness

We evaluated three simulated text perturbations: capitalization changes, predefined keyword obfuscation, and inserted zero-width characters.

The original models experienced additional classification errors under some perturbations.

A targeted normalization defense restored clean-validation performance under the tested attacks without reducing clean-validation F1.

This result applies only to the predefined perturbations. Robustness against unfamiliar or adaptive adversarial attacks has not been established.

The defense was evaluated separately and was not included in the final reserved-test metrics.

## 8. Risks and Limitations

- Models may learn source-specific vocabulary rather than fully generalizable spam indicators.
- False positives could incorrectly flag legitimate communications.
- False negatives could allow unwanted messages through.
- External TREC evaluation has unresolved potential overlap concerns.
- Email source labels may contain inconsistencies or historical biases.
- The binary spam-versus-legitimate task does not establish that every positive email is a phishing attempt.
- Performance has not been established for live production email traffic.
- No production monitoring or automated response system was implemented.

## 9. Responsible AI and Privacy

Raw emails and private prediction records should not be distributed publicly because email corpora may contain personal or sensitive information.

A production deployment should include access controls, data minimization, secure retention policies, monitoring for performance deterioration, and human review of uncertain predictions.

Users should have a way to report or appeal incorrectly flagged legitimate messages.

## 10. Monitoring Recommendations

If deployed in the future, the system should monitor false-positive and false-negative rates, precision, recall, changes in email sources, input distribution drift, and potential adversarial text patterns.

Significant deterioration should trigger investigation, analyst review, and consideration of retraining using appropriately reviewed and labeled data.

## 11. Overall Assessment

Both models performed well on the reserved test set, but their rankings and performance changed across evaluation datasets. This indicates that strong performance on one split does not guarantee equivalent performance on unfamiliar email sources.

The models are suitable for research and comparison, but additional external validation, governance, monitoring, and security testing would be necessary before production use.