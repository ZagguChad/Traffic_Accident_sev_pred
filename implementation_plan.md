# Audit Remediation Implementation Plan

This plan outlines the specific steps to address the 6 vulnerabilities identified for the academic panel review.

## User Review Required
None of these changes alter the fundamental structure of the models, but they fortify the methodology significantly. Please review the responses to the panel questions in the documentation below.

## Proposed Changes

### Documentation and Presentation (Addressing 2.1, 2.2, 2.3)
#### [MODIFY] [README.md](file:///f:/phase_01/README.md)
*   **2.1 Class Imbalance (TNR vs Accuracy)**: Shift the primary focus from "Accuracy improvement" to demonstrating robustness in True Negative Rate (TNR) on the minority class. Explicitly benchmark our Hard Voting TNR against the paper's `0.330`.
*   **2.2 Cross-Validation ("Outperforms")**: Soften the overly aggressive "physically outperforms" claim to academically sound language ("comparable or improved performance"). Document the explicit random seed (`42`), the 70/30 stratified train-test split, and the exact Z-score outlier boundaries to enforce reproducibility.
*   **2.3 Stacking**: Formally document the Stacking ensemble in the README. Detail the meta-learner used (`LogisticRegression` with 5-fold CV) and report its Accuracy and TNR explicitly since the paper highlights Stacking.

### Script Enhancements (Addressing 2.2, 2.3, 2.4)
#### [MODIFY] [Traffic_Severity_Replication_v1.py](file:///f:/phase_01/Traffic_Severity_Replication_v1.py)
*   **Fix Metric Logic Bugs**: Soft Voting and Stacking are currently printing metrics based on `y_pred_hard` (copy-paste error in lines 725-733 and 778-786). Update them to use `y_pred_vs` and `y_pred_stack` to calculate valid TNR and Accuracy.
*   **2.2 Add K-Fold Cross-Validation**: Add `StratifiedKFold` (k=5) evaluation for the benchmark ensembles (Hard Voting, Soft Voting) to provide variance/std-dev bounds, definitively proving our metrics aren't just a "lucky split."
*   **2.4 Feature Selection Validation**: Add a block extracting `feature_importances_` from the Balanced Random Forest to dynamically identify the 4 least important features. We will then programmatically drop these 4 features and re-evaluate to structurally prove the paper's claim that dropping them "does not affect accuracy."

### Repository Restructuring (Addressing 2.5, 2.6)
#### [NEW] [requirements.txt](file:///f:/phase_01/requirements.txt)
*   **2.6 Environment**: Generate a strict `requirements.txt` containing the exact library versions (`scikit-learn`, `xgboost`, `pandas`, `imbalanced-learn`, etc.) using `pip freeze` to guarantee reproducible behavior.

#### [DELETE/MOVE] Helper Scripts (2.5)
*   Move all working scratch files (`fix_metrics.py`, `metric_test.py`, `add_cells.py`, etc.) and internal audit logs (`audit_report.txt`, `comprehensive_audit_report.md`) into the `archive/` folder to present a clean, professional deliverable repository to the panel.

## Verification Plan

### Automated Tests
1.  Run the updated `Traffic_Severity_Replication_v1.py` script locally to verify it executes without error.
2.  Capture the fresh Accuracy and TNR outputs for Hard Voting, Soft Voting, and Stacking.
3.  Ensure the newly calculated metrics match the narrative in the updated `README.md`.

### Manual Verification
1.  Review the `archive/` folder to ensure the root directory is clean and professional.
2.  Review the `requirements.txt` to ensure package versions are locked.
