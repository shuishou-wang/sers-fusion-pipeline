# Statistical Conventions for Biomedical ML Papers

Standardized statistical testing and reporting conventions used throughout the project.

## Group Comparison: Mann-Whitney U Test

For comparing feature distributions between two groups (malignant vs benign), use the non-parametric Mann-Whitney U test:

```python
from scipy.stats import mannwhitneyu

def compare_groups(values_group1, values_group2):
    statistic, p_value = mannwhitneyu(
        values_group1, values_group2,
        alternative="two-sided"
    )
    return p_value
```

### Why MW-U, not t-test

- SERS data and clinical markers are rarely normally distributed
- Small sample sizes (N < 100) make normality assumptions unreliable
- Non-parametric tests are more conservative and harder to challenge in review
- MW-U was used in both reference papers (Lin 2024, Li 2025)

## Significance Notation

Standard asterisk convention for figure annotations:

```python
def significance_label(p_value):
    if p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."  # not significant
```

### Significance Bracket in Figures

Draw a bracket above the two groups being compared:

```python
y_max = max(percentile(group1, 95), percentile(group2, 95)) + 0.5
y_bracket = y_max + 0.3

# Bracket lines
ax.plot([0, 0, 1, 1], [y_max, y_bracket, y_bracket, y_max],
        "k-", lw=0.5, clip_on=False)

# Label centered above bracket
ax.text(0.5, y_bracket + 0.15, p_label,
        ha="center", va="bottom", fontsize=7,
        fontweight="bold", color="#333333")
```

## Effect Size: Cohen's d

For continuous features (PCA scores), report both significance AND effect size:

```python
def cohens_d(group1, group2):
    """Cohen's d for independent groups."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    return (np.mean(group1) - np.mean(group2)) / pooled_std
```

Interpretation:
- |d| < 0.2: negligible
- 0.2 <= |d| < 0.5: small
- 0.5 <= |d| < 0.8: medium
- |d| >= 0.8: large

**Always report Cohen's d alongside p-values for PCA score comparisons.** P-values alone can be misleading with small N — a non-significant p may mask a moderate effect size worth discussing.

## Bootstrap Confidence Intervals

For model performance metrics (Acc, AUC, Sens, Spec), compute 95% CI via bootstrap:

```python
def bootstrap_ci(y_true, y_pred, y_prob, metric_fn, n_iterations=1000):
    n = len(y_true)
    bootstrapped = np.zeros(n_iterations)

    for i in range(n_iterations):
        idx = np.random.choice(n, size=n, replace=True)
        if metric_fn in [roc_auc_score]:
            # AUC only needs probabilities
            bootstrapped[i] = metric_fn(y_true[idx], y_prob[idx])
        else:
            # Acc/Sens/Spec need binary predictions
            bootstrapped[i] = metric_fn(y_true[idx], y_pred[idx])

    ci_lo = np.percentile(bootstrapped, 2.5)
    ci_hi = np.percentile(bootstrapped, 97.5)
    return ci_lo, ci_hi, bootstrapped
```

### Reporting Format

```
RF Mid-Fusion: Acc=XX.X% [XX.X-XX.X], AUC=0.XXX [0.XXX-0.XXX]
```

Always report the point estimate WITH the 95% CI bracket.

## Feature Selection: Statistical Filters

### For Spectral Peaks (MW-U)

```python
from scipy.stats import mannwhitneyu

p_values = np.zeros(n_wavelengths)
for j in range(n_wavelengths):
    _, p_values[j] = mannwhitneyu(
        spectra_malignant[:, j],
        spectra_benign[:, j],
        alternative="two-sided"
    )

significant_peaks = np.where(p_values < 0.05)[0]
```

### For Clinical Features (Mixed Methods)

- Continuous features: Mann-Whitney U test
- Categorical features: Chi-squared test
- Only retain features with p < 0.05
- **Caveat**: With very small N, statistical feature selection can be unreliable (low power). Consider keeping all clinically relevant features and letting the model handle selection.

## Multiple Comparison Correction

When testing many features simultaneously (e.g., 1000 wavelengths), consider Bonferroni correction:

```python
alpha_corrected = 0.05 / n_wavelengths
significant_peaks_bonf = np.where(p_values < alpha_corrected)[0]
```

However, Bonferroni with 1000 wavelengths is very conservative. In practice, top-N peaks by lowest p-value often work better as model features than strict statistical thresholding.

## When Tests Fail

### Identical Predictions Across Configurations

When LOOCV produces identical predictions across multiple parameter settings (e.g., 6/8 SG configurations), this is NOT a bug. It means:
1. The preprocessing variation is too small to affect spectral shape meaningfully
2. PCA captures the same variance regardless
3. The classifier is robust to these preprocessing choices

**This is a finding worth reporting** — it demonstrates pipeline stability.

### Non-Deterministic Results

Some classifiers (LightGBM) can produce non-deterministic results even with fixed random_state on certain platforms (Windows Python 3.13). Report a range rather than a point estimate if observed, and prefer deterministic classifiers (RF) for primary results.
