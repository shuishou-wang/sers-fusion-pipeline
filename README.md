# SERS Fusion Pipeline

Biomedical multi-modal fusion skill for Claude Code. Covers the full workflow from SERS spectroscopy preprocessing to publication-ready figure generation.

## What's Inside

| File | Content |
|------|---------|
| `SKILL.md` | Skill manifest, core principles, key pitfalls, quick reference |
| `references/nature-figure-standards.md` | Figure standards for Nature/ACA journals — palettes, rcParams, templates |
| `references/sers-preprocessing.md` | SERS preprocessing — airPLS, SG smoothing, ZScore, PCA, critical bug fixes |
| `references/mid-fusion-framework.md` | Mid-level & late fusion architecture, LOOCV, SMOTE+RF, group-median imputation |
| `references/statistical-conventions.md` | Mann-Whitney U, Cohen's d, Bootstrap CI, significance notation |

## Key Capabilities

- **SERS preprocessing**: airPLS baseline correction, Savitzky-Golay smoothing, normalization
- **Fusion architectures**: Mid-level and late fusion with SMOTE + Random Forest
- **Small-N rigor**: LOOCV validation, Bootstrap CI (1000 iterations), Mann-Whitney U tests
- **Publication figures**: Arial 7pt, SVG/PDF/PNG/TIFF export, Nature-family journal standards

## Core Principles

1. **Small-N rigor**: LOOCV over k-fold when N < 100
2. **Simple > Complex**: Prefer RF over deep networks on small datasets
3. **Data-driven > Literature-prior**: Optimize PCA dimensions, SG window, and peaks on your data
4. **Late Fusion >= Mid Fusion**: Avoid polluting strong spectral features with weak clinical features
5. **Editable SVG**: Always `svg.fonttype: 'none'`

## Usage

Place this directory in your Obsidian vault under `skills/`. Claude Code will auto-load it when tasks involve SERS data processing, multi-modal biomedical fusion, or spectroscopy ML.
