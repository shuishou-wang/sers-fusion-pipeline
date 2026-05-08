---
name: sers-fusion-pipeline
description: SERS spectroscopy + clinical data mid-level fusion pipeline for biomedical ML papers. Use when building preprocessing pipelines (airPLS, SG smoothing, PCA), designing mid-level or late fusion architectures, creating Nature-journal publication figures (Arial 7pt, SVG+PDF+TIFF+PNG), running LOOCV with SMOTE, or performing statistical significance testing (Mann-Whitney U, Cohen's d, Bootstrap CI). Triggers on requests involving SERS data processing, multi-modal biomedical fusion, spectroscopy ML, publication-ready figure generation, or clinical+spectral data integration.
---

# SERS Fusion Pipeline

Biomedical multi-modal fusion methodology for integrating SERS spectroscopy with clinical features. Covers the full workflow: preprocessing → dimensionality reduction → fusion architecture → classification → publication-ready visualization.

## When to Use

- Processing raw SERS/Raman spectroscopy data for ML
- Building multi-modal fusion models (spectral + tabular clinical data)
- Creating figures that meet Nature/Science/ACA family journal standards
- Running rigorous small-N validation (LOOCV + Bootstrap CI)
- Statistical testing of spectral features (Mann-Whitney U, Cohen's d)

## Quick Reference

| Task | Reference |
|------|-----------|
| Figure standards | `references/nature-figure-standards.md` |
| SERS preprocessing | `references/sers-preprocessing.md` |
| Fusion architecture | `references/mid-fusion-framework.md` |
| Statistical conventions | `references/statistical-conventions.md` |

## Core Principles

1. **Small-N rigor**: With N < 100, use LOOCV not k-fold. Bootstrap CI (1000 iterations) for confidence intervals. Avoid nested CV when N is small — it's unreliable.
2. **Simple > Complex**: Every additional parameter is overfitting risk on small datasets. Prefer RF over deep networks, fixed thresholds over learned ones.
3. **Data-driven > Literature-prior**: PCA dimension, SG window, significant peaks — all should be optimized on YOUR data, not copied from papers.
4. **Late Fusion >= Mid Fusion**: Avoid polluting strong spectral features with weak clinical features by concatenating. Late fusion (separate models -> weighted ensemble) often outperforms mid-fusion.
5. **Editable SVG**: Always set `svg.fonttype: 'none'` for Illustrator-editability.

## Key Pitfalls

1. **airPLS implementation**: Must use sparse `D @ D.T` (not `D.T @ D`), where `D = diags([1,-2,1], [0,-1,-2], shape=(L, L-2), format='csc')`. Wrong product gives degraded baseline correction.
2. **Group-median imputation**: Clinical NaN values must be imputed per-class (malignant/benign median), NOT globally. Global fill masks diagnostic signal.
3. **SMOTE + class_weight is redundant**: With SMOTE(k=3), adding `class_weight='balanced'` to RF provides zero benefit — verified across systematic grid search.
4. **SG window >> polyorder**: Window size drives classification performance; polyorder (2 vs 3) has negligible effect for window < 11.
