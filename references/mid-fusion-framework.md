# Mid-Level Fusion Framework

Architecture for combining SERS spectral features with clinical tabular data. Based on systematic comparison of mid-fusion, late fusion, and single-modality approaches.

## Architecture

```
SERS Spectra                       Clinical Features (tabular)
    |                                     |
    v                                     v
Preprocessing                      Group-Median Imputation
(airPLS+SG+ZScore)                 (per-class NaN fill)
    |                                     |
    v                                     v
PCA(n_components)                   Z-Score Normalization
    |                                     |
    +------- hstack (concatenate) --------+
                     |
                     v
              SMOTE(k=3)
                     |
                     v
          RandomForest(n=50, depth=3)
                     |
                     v
              Prediction + Probability
```

## Data Preparation

### Clinical Feature Handling

Clinical data often contains missing values. **Group-median imputation is critical** — fill NaN with the median of the SAME CLASS, not the global median.

```python
def group_median_impute(values, y_group, test_val=None):
    """Per-class median imputation for NaN values."""
    values = np.asarray(values, dtype=float)
    mal_idx = (y_group == 1)
    ben_idx = (y_group == 0)

    mal_median = np.nanmedian(values[mal_idx]) if mal_idx.sum() > 0 else np.nanmedian(values)
    ben_median = np.nanmedian(values[ben_idx]) if ben_idx.sum() > 0 else np.nanmedian(values)

    filled = values.copy()
    nan_mask = np.isnan(filled)
    filled[nan_mask & mal_idx] = mal_median
    filled[nan_mask & ben_idx] = ben_median

    if test_val is not None:
        test_filled = np.nanmedian(values) if np.isnan(test_val) else test_val
        return filled, test_filled
    return filled
```

**Why per-class matters**: Global median imputation erases the diagnostic signal carried by missingness patterns. If malignant patients tend to have higher (or lower) values that are sometimes missing, global fill homogenizes the classes.

### Within-LOOCV Imputation

**CRITICAL**: Imputation must happen INSIDE the LOOCV loop — compute medians from training set only, apply to the held-out test sample. Never compute medians from the full dataset.

## Fusion: Mid vs Late

### Mid-Fusion (Feature Concatenation)

```python
X_fusion = np.hstack([X_sers_pca, X_clinical_normalized])
```

- Pros: Single model sees all features, can learn cross-modal interactions
- Cons: Weak clinical features can pollute the feature space
- Best when: Both modalities have comparable predictive power

### Late Fusion (Decision-Level Ensemble)

```python
prob_fusion = w * prob_sers + (1 - w) * prob_clinical
```

- Pros: Each modality modeled independently, no cross-contamination
- Cons: Cannot learn interactions between modalities
- Best when: One modality is much stronger than the other

### When to Choose Which

- Mid-fusion wins when clinical features add genuine complementary information
- Late fusion wins when clinical features are weak (AUC < 0.75) and risk dragging down the stronger spectral model
- **Test both**: The relative performance is data-dependent

## LOOCV Implementation

For N < 100, use Leave-One-Out Cross-Validation:

```python
for i in range(N):
    train_idx = [j for j in range(N) if j != i]
    test_idx = i

    # --- ALL preprocessing inside LOOCV ---
    # Clinical: group-median impute from training set
    Xc_train = impute_and_normalize(clinical[train_idx], y[train_idx])
    Xc_test = apply_to_single(clinical[test_idx], y[train_idx])

    # SERS: PCA fit on training only
    Xs_train = preprocess_and_pca(sers[train_idx])
    Xs_test = apply_pca(sers[test_idx])

    # Fusion
    Xf_train = np.hstack([Xs_train, Xc_train])
    Xf_test = np.hstack([Xs_test, Xc_test])

    # SMOTE + RF (fit on training only)
    sm = SMOTE(random_state=42, k_neighbors=3)
    Xf_resampled, y_resampled = sm.fit_resample(Xf_train, y[train_idx])
    rf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
    rf.fit(Xf_resampled, y_resampled)
    probas[i] = rf.predict_proba(Xf_test)[0, 1]
    predictions[i] = rf.predict(Xf_test)[0]
```

## Classifier Configuration

### Verified Optimal (from systematic grid search)

```python
RandomForestClassifier(
    n_estimators=50,        # 50 > 100 > 200 (more trees = overfitting on small N)
    max_depth=3,            # 3 > 5 > 7 > None (shallow = better generalization)
    random_state=42,
    # NO class_weight (redundant with SMOTE)
)
```

### SMOTE Configuration

```python
SMOTE(random_state=42, k_neighbors=3)
```

- k=3 is optimal — verified against k=1 and k=5
- k=1: under-sampling, Acc drops >10%
- k=5: over-generalization, moderate degradation

### Why NOT class_weight="balanced"

With SMOTE already handling class imbalance, adding `class_weight="balanced"` to RF provides **zero benefit**. Verified across systematic grid search: RF+SMOTE and RF+SMOTE+CW produce identical predictions. Including it adds unnecessary complexity to the model description.

## Performance Metrics (for small N)

Always report:
- Accuracy, AUC, Sensitivity, Specificity, F1
- Confusion matrix (TP/TN/FP/FN counts)
- Bootstrap 95% CI (1000 iterations) for AUC
- Per-patient prediction probabilities for error analysis

Never report only accuracy — it masks class imbalance issues.
