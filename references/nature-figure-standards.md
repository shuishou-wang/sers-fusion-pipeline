# Nature-Figure Standards for Biomedical Papers

Proven conventions that pass Nature/Science/ACA-family journal review.

## Core rcParams

```python
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
})
```

## Mandatory Rules

1. **Remove right and top spines** on every axes
2. **Ticks outward**: `ax.tick_params(direction="out")`
3. **No polar outer circle** on radar charts
4. **Export 4 formats**: SVG, PDF, PNG(600dpi), TIF(600dpi)
5. **No grid lines** unless explicitly requested
6. **Legends**: `frameon=False`, fontsize=6-6.5, `handletextpad=0.4`

## Color Palette

### Three-Modality Core
| Name | Hex | Use |
|------|-----|-----|
| Blue (SERS/Spectral) | `#0F4D92` | Spectral modality, controls, benign |
| Red (Fusion/Malignant) | `#B64342` | Fusion modality, malignant/case group |
| Green (Clinical) | `#8BCF8B` | Clinical modality |

### Six-Classifier Palette
RF=`#2166AC`, PLS-DA=`#00A087`, PCA-LDA=`#E8922F`, LR=`#9047A2`, MLP=`#D9362B`, SVM=`#5F97C9`

## Figure Type Templates

### Box Plot (Significant Features)
- Z-Score normalize all features for unified y-axis scale
- Single row: 1 row x N features, clean boxes only
- Significance bracket + asterisk annotation above each pair
- y-axis: +-3.5 Z-Score, no jittered scatter overlay

### ROC Curves (Parameter Sweep)
- Multiple ROC curves on same axes, color gradient by parameter value
- Optimal parameter highlighted with bold black line + legend entry
- Diagonal dashed reference, colorbar for parameter mapping

### Confusion Matrix
- 3 matrices side-by-side, blue tint for correct cells, red for errors
- Numbers centered with white text on dark backgrounds

### Bar Chart (Performance)
- Grouped bars with thin white edge, value labels above bars
- y-axis starts at 0, Legend frameon=False

### Heatmap (Parameter Grid)
- Sequential colormap, value annotated in each cell
- Optimal cell highlighted with red border + label, horizontal colorbar

### Error Analysis
- Per-patient predicted probability scatter, sorted by label then prob
- FN/FP highlighted with enlarged markers + patient ID annotations
- Threshold line at 0.5, vertical divider between classes

## Significance Annotation

p < 0.01: **  |  p < 0.05: *  |  p >= 0.05: n.s.

## Font Sizes
Axis labels: 7pt | Title: 8pt bold | Ticks: 6.5pt | Legend: 6-6.5pt | Annotations: 5.5pt
