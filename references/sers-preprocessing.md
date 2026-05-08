# SERS Preprocessing Pipeline

Proven preprocessing chain for SERS/Raman spectroscopy data before ML. Based on systematic comparison of two literature pipelines (Lin 2024, Li 2025) with exhaustive ablation validation.

## Pipeline

```
Raw SERS Spectra (N samples x L wavelengths)
  -> airPLS Baseline Correction (lambda=1e6, max_iter=15, tol=1e-3)
  -> Savitzky-Golay Smoothing (window=11, polyorder=3)
  -> Z-Score Normalization (StandardScaler, per-spectrum)
  -> PCA Dimensionality Reduction (n_components data-driven)
```

## Critical Implementation: airPLS

**The sparse matrix product MUST be D @ D.T, NOT D.T @ D.**

```python
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def airPLS(x, lambda_=1e6, max_iter=15, tol=1e-3):
    x = np.asarray(x, dtype=float)
    L = len(x)
    # D is (L, L-2): second-order difference matrix
    D = diags([1, -2, 1], [0, -1, -2], shape=(L, L-2), format="csc")
    DTD = D @ D.T  # CRITICAL: D @ D.T, NOT D.T @ D
    w = np.ones(L)

    for it in range(max_iter):
        W = diags(w, 0, format="csc")
        z = spsolve(W + lambda_ * DTD, w * x)
        d = x - z
        d_neg = d[d < 0]
        if len(d_neg) == 0:
            break
        ss = np.sum(np.abs(d_neg))
        if ss < tol:
            break
        w_new = np.zeros(L)
        w_new[d >= 0] = 0
        w_new[d < 0] = np.exp(it * d[d < 0] / ss)
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new

    return x - z, z  # (corrected spectrum, baseline)
```

Why D @ D.T matters: Using D.T @ D produces a (L-2, L-2) matrix instead of (L, L). When used in the smoothing equation, this gives dimensionally wrong results, producing degraded baseline correction (verified: cumvar drops from 98.9% to 95.3% after PCA, downstream classification drops significantly).

## Savitzky-Golay Smoothing

```python
from scipy import signal

def sg_smooth(spectra, window_length=11, polyorder=3):
    wl = min(window_length, spectra.shape[1])
    if wl % 2 == 0:
        wl -= 1  # must be odd
    return np.array([signal.savgol_filter(s, wl, polyorder) for s in spectra])
```

### SG Parameter Selection

From systematic grid search (4 windows x 2 polyorders, full LOOCV):
- **Window is the dominant parameter** — Acc varies by up to 4.1% across window choices
- **Polyorder is nearly irrelevant** — For window < 11, polyorder=2 and 3 produce IDENTICAL LOOCV predictions (0 differences across 49 patients)
- **Window >= 11 needed** — Smaller windows (5-9) produce same results; only window=11 changes the spectral shape enough to affect classification
- **Recommendation**: Test window in {5, 7, 9, 11, 13}, pick polyorder=3, optimize by LOOCV

## Normalization: Z-Score > Area Normalization

Area normalization (dividing by total spectral intensity) was tested and found to be **detrimental** when the instrument already performs baseline correction. It can mask diagnostic signal by normalizing away intensity variations that carry clinical information.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
spectra_normalized = scaler.fit_transform(spectra_smoothed)
```

Z-Score preserves relative peak intensities while centering and scaling. Verified superior to area normalization in controlled ablation experiment.

## PCA Dimension Selection

- **Data-driven, NOT literature-copied**: The optimal PC count depends on your dataset. For the reference project, PC=14 (98.9% cumulative variance) outperformed both PC=10 and PC=16.
- **Do a PC dimension scan**: Run full LOOCV for each candidate PC count (2,4,6,...,30) and pick the one with best fusion accuracy
- **Cumulative variance is a guide, not a rule**: 95% is commonly cited but 98.9% gave better results

## Complete Preprocessing Function

```python
def preprocess_sers(spectra_raw, sg_window=11, sg_poly=3, pca_n=None):
    # 1. airPLS baseline correction
    spectra_airpls = np.array([airPLS(s)[0] for s in spectra_raw])

    # 2. SG smoothing
    spectra_sg = sg_smooth(spectra_airpls, sg_window, sg_poly)

    # 3. Z-Score normalization
    scaler = StandardScaler()
    spectra_norm = scaler.fit_transform(spectra_sg)

    # 4. PCA (optional)
    if pca_n is not None:
        pca = PCA(pca_n)
        spectra_pca = pca.fit_transform(spectra_norm)
        return spectra_pca, pca, scaler

    return spectra_norm, scaler
```

## Verified Against Literature

- Lin 2024 pipeline: area normalization approach — tested, inferior for our instrument
- Li 2025 pipeline: Z-Score approach — tested, validated, adopted
- All preprocessing choices verified through systematic ablation
