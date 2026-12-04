# Monitoring, Feedback, and Response Plan

**IS 665 Cybersecurity Analytics — Team 8**  
**Status:** Proposed deployment design; **not implemented or tested in production**.

## 1. Purpose and scope

This plan describes how a future spam-versus-legitimate email classifier could be monitored and operated. The research project evaluated TF-IDF with Logistic Regression and Linear SVM offline. The final reserved-test results apply to the original, undefended models. Script 29's normalization defense was tested separately on controlled validation data and is not part of the reported final test results.

This plan is **not evidence of a deployed monitoring system**. All triggers, review procedures, and response actions below are proposals to be calibrated against production data and an organization's risk tolerance.

## 2. Security decisions and human oversight

- Class **1 = spam**; class **0 = legitimate**. A spam prediction does not independently prove phishing or maliciousness.
- For a future deployment, route positively classified emails to a **reviewable quarantine** rather than automatically deleting them. Keep uncertain or disputed decisions available for analyst review.
- Provide a user reporting/appeals channel for incorrectly quarantined legitimate mail and for missed spam.
- Prioritize high-impact false positives (e.g., time-critical legitimate communication) and suspected harmful false negatives for analyst investigation.
- Require human approval for model promotion, broad blocking-rule changes, or rollback decisions that affect users.

## 3. Proposed monitoring signals

| Signal | How to measure | Why it matters | Proposed cadence |
|---|---|---|---|
| Message volume and source mix | Daily counts and proportions by approved source or channel | Detects abrupt changes and source shift | Daily |
| Predicted spam rate | Number and share of predicted positives | Can indicate distribution drift or rule problems | Daily |
| Feature/text drift | Compare recent text length, sparse-vector statistics, and selected token frequencies to a documented baseline | Detects input changes; not proof of accuracy loss | Weekly or on alert |
| Performance on adjudicated examples | Precision, recall, F1, and false-positive/negative counts on a reviewed labeled sample | Directly tests correctness, subject to sample representativeness and label delay | Weekly/monthly once labels exist |
| User appeals and spam reports | Counts and rates of overturned quarantine decisions and reported missed spam | Captures visible operational harm | Daily/weekly |
| Obfuscation patterns | Prevalence of zero-width characters and known keyword substitutions | Identifies patterns relevant to Script 25/29 experiments | Daily/weekly |
| Operational health | Inference errors, processing latency, queue size, log completeness | Ensures availability and observability | Continuous if deployed |

**Measurement qualification:** Accuracy metrics cannot be inferred from predictions alone. They require independent, reviewed labels; a reviewed sample can be biased, so document sampling, coverage, and label delay. Aggregate metrics may hide failures on a particular email source.

## 4. Alert triggers and escalation

The following are **illustrative starting rules**, not empirically validated production thresholds:

1. **Operational incident:** repeated inference errors, dropped messages, or an unprocessed quarantine queue -> alert on-call operator immediately; use an approved safe fallback and preserve messages for later review.
2. **Source or feature drift:** a sustained large departure from a documented rolling baseline -> initiate analyst investigation, check data pipeline and sender/channel composition, and increase labeled sampling. Do not assume drift means model failure.
3. **Confirmed quality decline:** a meaningful rise in independently verified false positives or false negatives, especially for a specific source -> open a model incident; review representative cases and consider temporary manual routing or rollback to a previously approved version.
4. **Adversarial indicator:** an increase in suspicious text obfuscations or repeated evasion reports -> escalate for security analysis and test candidate mitigations offline before deployment.
5. **Privacy incident:** unexpected exposure of raw messages, personal information, or detailed prediction logs -> limit access, preserve audit evidence, and follow the organization's incident and notification procedures.

**Threshold selection:** Establish numerical thresholds only after obtaining representative production data, labeled-case availability, operational capacity, and a documented acceptable false-positive/false-negative tradeoff. Classroom validation or TREC numbers should not be directly used as live alert thresholds.

## 5. Proposed feedback and incident workflow

```mermaid
flowchart TD
    A[Incoming email] --> B[Approved preprocessing and TF-IDF]
    B --> C[Spam classification]
    C --> D{Prediction and review policy}
    D -->|Spam or uncertain| E[Reviewable quarantine / analyst queue]
    D -->|Legitimate| F[Deliver with reporting option]
    E --> G[Analyst review and user appeal]
    F --> H[User report of missed spam]
    G --> I[Reviewed labels and incident log]
    H --> I
    C --> J[Aggregate operational and drift metrics]
    I --> K[Quality metrics on adjudicated samples]
    J --> L{Alert or trend detected?}
    K --> L
    L -->|No| M[Continue monitoring]
    L -->|Yes| N[Investigate source, errors, pipeline, privacy]
    N --> O{Mitigation necessary?}
    O -->|No| P[Document findings and monitor]
    O -->|Yes| Q[Human-approved containment / rollback]
    Q --> R[Offline evaluation on fresh labeled data]
    R --> S[Governance and security review]
    S --> T{Approved release?}
    T -->|Yes| U[Controlled rollout and enhanced monitoring]
    T -->|No| P
    U --> J
```

## 6. Logs, privacy, and governance

- Prefer aggregated counts, model version, processing outcomes, timestamps, and pseudonymous record identifiers. Avoid logging raw subject/body text unless needed for a specific authorized investigation.
- Restrict access to email content, labels, appeal records, and model-related logs using least-privilege controls.
- Establish documented retention and deletion schedules appropriate to policy and law; do not presume a universal retention period.
- Secure analyst exports and remove or redact personal information in published figures and examples.
- Track model version, preprocessing version, source distributions, dataset provenance, approvals, and rollback history.
- Treat public release of model features, example records, and detailed logs as a separate privacy review decision.

## 7. Research evidence informing the plan

- Corrected validation (12,019 emails): Logistic Regression F1 **0.9873**; Linear SVM F1 **0.9052**.
- Final reserved test (11,151 emails): Logistic Regression F1 **0.9845**, **90 FP / 69 FN**; Linear SVM F1 **0.9894**, **57 FP / 51 FN**.
- Exploratory external TREC 2007 (63,569 cleaned emails): Logistic Regression F1 **0.9367**; Linear SVM F1 **0.9476**. Potential external near-overlap remains incompletely resolved.
- Script 29's targeted normalizer restored clean-validation predictions under the **specific simulated** keyword and zero-width-space edits. No claims are made about adaptive or unknown attacks.
- The interpretability experiment identified source-associated terms such as `enron`, supporting the need for source-wise monitoring; coefficient associations alone do not establish causation.

## 8. Limitations and future validation

This proposed workflow has not been deployed, instrumented, or operationally evaluated. Before any real deployment, the team would need representative data, reviewed labels, calibrated decision thresholds, human-review procedures, privacy/security approvals, reliability tests, and controlled pilot results. The project does not report real-world false-positive rates, incident-response times, or live drift detection outcomes.
