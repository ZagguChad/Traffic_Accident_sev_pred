# Audit Remediation Implementation Plan — v2
**Updated based on direct code audit of `Combined_Traffic_Severity.ipynb`**

---

## ⚠️ Corrections to Original Plan

Two critical bugs found in the actual notebook were **NOT addressed** in v1 of this plan. They are the highest priority fixes and are added below. Additionally, the original plan referenced a "70/30 stratified split" — but the actual code uses an **80/20 non-stratified split**. The plan must match the code, not contradict it.

---

## Priority 0 — Critical Code Bugs (NEW — Not in v1)

These were missing from the original plan entirely. Fix these before anything else.

### BUG A — Wrong Class: `RandomForestClassifier` instead of `BalancedRandomForestClassifier`

**File:** `Combined_Traffic_Severity.ipynb` (Cell 4) / `Traffic_Severity_Replication_v1.py`

**Current code (wrong):**
```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
```

**Why this is wrong:** The paper uses `BalancedRandomForestClassifier` from `imbalanced-learn`, which handles class imbalance via **internal random undersampling** on each bootstrap sample — a fundamentally different mechanism from `class_weight='balanced'` which just reweights the loss. This is why your Balanced Random Forest TNR (0.138) is less than half the paper's (0.320).

**Fix:**
```python
from imblearn.ensemble import BalancedRandomForestClassifier
rf = BalancedRandomForestClassifier(n_estimators=50, random_state=42)
```

**Impact:** This single fix will significantly improve your BRF TNR and cascade into improved Voting (Hard) TNR — your most important benchmark metric.

---

### BUG B — Data Leakage: StandardScaler Fit on Full Dataset Before Split

**File:** `Combined_Traffic_Severity.ipynb` (Cell 2) / `Traffic_Severity_Replication_v1.py`

**Current code (wrong):**
```python
scaler = StandardScaler()
X = scaler.fit_transform(X)          # ← scaler sees test data here
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

**Why this is wrong:** The scaler computes mean/std from the entire dataset including test samples. This leaks test set statistics into training, which inflates performance metrics and violates the core principle of train/test isolation. Any panel reviewer with ML knowledge will flag this immediately.

**Fix:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit ONLY on train
X_test = scaler.transform(X_test)         # transform test using train's stats
```

Note: `stratify=y` is also added here to ensure both splits maintain the same class ratio — important for imbalanced datasets.

---

## Priority 1 — Documentation and Presentation (From v1, Updated)

### [MODIFY] README.md

- **TNR vs Accuracy:** Shift the primary headline metric from accuracy to TNR. Explicitly state that Voting (Hard) TNR is the key benchmark. After applying Bug A fix, report updated TNR alongside paper's 0.330 baseline.
- **"Outperforms" claim:** REMOVE entirely or replace with: *"achieves comparable results; specific differences in TNR are discussed in the analysis section."* The current claim is contradicted by your own TNR numbers.
- **Split documentation:** Document the actual split used: 80/20, `random_state=42`, with `stratify=y` (after fix). Do NOT reference 70/30 — this does not match the code.
- **BalancedRandomForest clarification:** Add a note explaining that `BalancedRandomForestClassifier` from `imbalanced-learn` was used, not sklearn's RF — this directly addresses the most likely panel question about how imbalance was handled.

---

## Priority 2 — Missing Implementation (From v1, Retained)

### [ADD] Stacking Ensemble

The paper's Table V includes Stacking (Accuracy: 0.872, TNR: 0.029). Your notebook currently has no stacking implementation. Add to Cell 4:

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

stacking = StackingClassifier(
    estimators=[('dt', dt), ('brf', rf), ('xgb', xgb)],
    final_estimator=LogisticRegression(),
    cv=5
)
stacking.fit(X_train, y_train)
global_metrics['Stacking'] = evaluate(y_test, stacking.predict(X_test))
```

---

## Priority 3 — Script Metric Bug (From v1, Retained)

### [MODIFY] `Traffic_Severity_Replication_v1.py`

Fix the copy-paste error where Soft Voting and Stacking metric calculations reference `y_pred_hard` instead of `y_pred_vs` and `y_pred_stack` respectively (lines 725-733 and 778-786). This means your `.py` file is currently reporting wrong metrics for two of the three ensemble methods.

---

## Priority 4 — Feature Selection Justification (From v1, Retained)

### [ADD] Feature Importance Block

Add after model training in the notebook:

```python
importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
print("4 least important features:", importances.head(4).index.tolist())
importances.tail(10).plot(kind='barh', title='Top 10 Feature Importances')
plt.tight_layout()
plt.show()
```

This answers the panel question: *"Which 4 features did you drop and why?"* — you can show that the dropped columns (Reference Number, Easting, Northing, Accident Date, Time) have near-zero feature importance.

---

## Priority 5 — Repository Cleanup (From v1, Retained)

### [DELETE/MOVE] Helper Scripts

Move to `archive/` folder before panel review:
- `fix_metrics.py`
- `metric_test.py`
- `metric_test_xgb.py`
- `add_cells.py`
- `add_comparison_cells.py`
- `build_combined.py`
- `read_pdf.py`
- `audit_report.txt`
- `comprehensive_audit_report.md`
- `pdf_text.txt`
- `pdf_content.txt`

### [NEW] `requirements.txt`

Generate with pinned versions:
```
pandas==2.x.x
numpy==1.x.x
scikit-learn==1.x.x
imbalanced-learn==0.x.x
xgboost==2.x.x
torch==2.x.x
matplotlib==3.x.x
scipy==1.x.x
```
Run `pip freeze > requirements.txt` in your environment and commit the output.

---

## Expected Outcome After All Fixes

| Metric | Before Fixes | Expected After Fixes |
|---|---|---|
| BRF TNR | 0.138 | ~0.280–0.330 (matches paper) |
| Voting (Hard) TNR | 0.158 | ~0.280–0.320 |
| Data leakage | Present | Eliminated |
| Stacking | Missing | Added |
| README claim | "Outperforms" (false) | "Comparable results" (honest) |
| Repo cleanliness | Poor | Professional |

---

## Verification Checklist

- [ ] `BalancedRandomForestClassifier` from `imblearn` is imported and used
- [ ] `StandardScaler` is fit only on `X_train`, not full `X`
- [ ] `train_test_split` uses `stratify=y`
- [ ] Stacking results appear in metrics table
- [ ] `.py` file Soft Voting and Stacking use correct `y_pred` variables
- [ ] Feature importance plot is present in notebook
- [ ] README no longer says "outperforms"
- [ ] README documents actual 80/20 split with random_state=42
- [ ] `requirements.txt` exists with pinned versions
- [ ] Root directory contains only: notebooks, `.py` files, `requirements.txt`, `README.md`, `archive/`
