# 🔬 3D Cancer Organoid Analysis — Spatial Topology, Morphology & Cell Condition Classification

> **A computational biology pipeline for analyzing 3D cancer spheroid structure using morphological features, spatial topology metrics, and machine learning.**

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Biological Background](#-biological-background)
- [Dataset Description](#-dataset-description)
- [Project Structure](#-project-structure)
- [Pipeline Walkthrough](#-pipeline-walkthrough)
  - [1. Data Exploration](#1-data-exploration)
  - [2. Morphology Analysis](#2-morphology-analysis)
  - [3. Spatial Topology & ML Classification](#3-spatial-topology--ml-classification)
- [Key Visualizations](#-key-visualizations)
- [Tech Stack](#-tech-stack)
- [Setup & Installation](#-setup--installation)
- [Future Work](#-future-work)
- [Author](#-author)
---

## 🧬 Project Overview

This project investigates **how different experimental conditions affect the 3D spatial organization and morphology of cancer cells in organoid (spheroid) cultures**. Using cell-level measurements from fluorescence microscopy, we:

1. **Explore and clean** multi-file Excel datasets of raw cell measurements.
2. **Statistically test** whether osmotic stress (hypertonic medium) alters cell morphology.
3. **Engineer spatial topology features** that quantify how each cell is organized relative to its neighbors in 3D.
4. **Train machine learning classifiers** to distinguish 8 experimental well conditions purely from topology features.
5. **Visualize** condition separation via UMAP dimensionality reduction.

The central scientific question:
> *Can the spatial arrangement of cells in a 3D organoid serve as a fingerprint of the biological condition they were grown in?*

---

## 🧫 Biological Background

| Concept | Explanation |
|---|---|
| **3D Organoids / Spheroids** | Cancer cells grown in 3D culture to mimic in-vivo tumor structure |
| **Osmotic Stress** | Hypertonic medium forces cells to shrink, stressing the cytoskeleton and chromatin |
| **Spatial Topology** | Measures how each cell relates to its neighbors: density, regularity, anisotropy |
| **Ripley Correction** | Edge-correction for cells at the organoid boundary to avoid boundary artifacts |
| **Crystal Distance** | Expected inter-cell distance if cells were in a perfect crystal lattice (regularity baseline) |
| **Ellipsoid Fitting** | Fitting a 3D ellipsoid to a cell's neighborhood — major/medium/minor axes describe 3D shape |

**Experimental Conditions (Wells):**

| Well | Sample | Description |
|---|---|---|
| A01 | A1_ctrl | Control epithelial cells |
| A02 | — | Condition 2 |
| A03 | — | Condition 3 |
| A04 | — | Condition 4 |
| A05 | — | Condition 5 |
| A06 | — | Condition 6 |
| A07 | B1_HMECyst | HME Cyst-forming cells |
| A08 | — | Condition 8 |

---

## 📁 Dataset Description

### Osmotic Stress Dataset (`OSMOTIC STRESS.xlsx`)
- **Sheet:** `Cell statistics`
- **Conditions:** Isotonic (control) vs Hypertonic (stressed)
- **Design:** 2 wells × 6 imaging fields per condition
- **Total cells:** ~2,062
- **Features:** Morphological measurements (cell volume, shape, chromatin organization)

### Spatial Topology Dataset (`41592_2025_2685_MOESM11_ESM.xlsx`)
- **Conditions:** 8 experimental wells (A01–A09)
- **Hierarchy:** `Batch → Sample → Well → Field → Cell`
- **Feature prefix:** `Value of Default_`
- **Topology features (15):**

| Category | Features |
|---|---|
| Neighbor Distances | `distance_to_neighbors_centroids`, `neighbors_average_distance_to_nuclei` |
| Neighbor Counts | `n_nuclei_neighbors`, `nb_nuclei_neighbors_ripley` |
| Ellipsoid Fitting | `major_axis`, `medium_axis`, `minor_axis` |
| Axis Ratios | `ratio_minor_by_medium`, `ratio_medium_by_major`, `ratio_minor_by_major` |
| Density Metrics | `nb_nuclei_by_mm_3`, `nb_nuclei_by_mm_3_ripley`, `ratio_density_normal_per_ripley` |
| Regularity Metrics | `crystal_distance`, `crystal_distance_ripley` |

---

## 📂 Project Structure

```
3D-organoids-project/
│
├── notebooks/
│   ├── DATA_EXPLORATION.ipynb          # EDA, cleaning, quality checks
│   ├── Morphology_Analysis.ipynb       # Osmotic stress morphology analysis
│   └── TOPOLOGY.ipynb                  # Topology features + ML classification
│
├── data/
│   ├── OSMOTIC STRESS.xlsx             # Morphology dataset (2 conditions)
│   └── 41592_2025_2685_MOESM11_ESM.xlsx  # Topology dataset (8 conditions)
│
├── outputs/
│   ├── umap_plot.png                   # UMAP of 8 conditions
│   ├── cell_model.pkl                  # Saved RandomForest model
│   ├── label_encoder.pkl               # LabelEncoder for well conditions
│   ├── feature_names.pkl               # Ordered feature list for inference
│   └── feature_stats.pkl              # Per-feature min/max/mean for UI sliders
│
├── README.md
└── requirements.txt
```

---

## 🔄 Pipeline Walkthrough

### 1. Data Exploration

**Notebook:** `DATA_EXPLORATION.ipynb`

** Understand the shape, quality, and hierarchy of raw data before any analysis.
---

### 2. Morphology Analysis

**Notebook:** `Morphology_Analysis.ipynb`

**Goal:** Determine whether osmotic stress (hypertonic medium) significantly alters cell morphology.

**Hypothesis:**
- **H₀:** Hypertonic medium has no effect on cell morphology.
- **H₁:** Hypertonic medium causes significant changes in cell volume, shape, and chromatin organization.

 **Assumption checking:**
   - **Shapiro-Wilk test** for normality (subsampled to 5,000 cells for speed)
   - **Levene's test** for equal variance
 **Statistical testing:**
   - Most biological data → **Mann-Whitney U test** (non-parametric, robust to outliers)
 **Effect size:** Cohen's d (pooled standard deviation) for every feature
6. **Multiple testing correction:** Bonferroni correction 


---

### 3. Spatial Topology & ML Classification

**Notebook:** `TOPOLOGY.ipynb`

Use spatial topology features to classify cells into 8 experimental conditions using machine learning.

#### Part 1: Feature Understanding
- Annotate each of the 15 topology features with biological meaning.

#### Part 2: Pairwise Condition Comparison (A01 vs A07)
- Compare control (A01) vs HMECyst (A07) using **Mann-Whitney U** with **Bonferroni correction**.
- Rank features by **Cohen's d** (effect size).
- Key findings:
  - `crystal_distance` — no overlapping distributions (strongest separator)
  - HMECyst cells have more neighbors and higher raw density but lower Ripley-corrected density
  - Control cells show more disorganized, variable spacing and density patterns

#### Part 3: Correlation Analysis & Feature Selection
- Compute full correlation matrix across all 15 topology features.
- Flag pairs with |r| > 0.8.
- Remove redundant features (keep one from each highly correlated pair).

#### Part 4: ML Classification (8-class)

**Models compared:**
Binary:
|Model | CV Accuracy | CV F1 (weighted)
|---|---|---|
|**Logistic Regression(baseline) (Best)**| - suggest linear relationship 
|Random Forest|
|XGBoost|

| Model | CV Accuracy | CV F1 (weighted) |
|---|---|---|
| Initially ith PCA | 53% | — |
| Random Forest (baseline) | 61.9% | ~0.611 |
| Random Forest + GridSearchCV | ~61% | Best RF |
| **XGBoost (best)** | **~62%** | **~0.62** |

**Validation strategy:** 5-fold Stratified K-Fold (preserves class balance per fold).

** Final Model Hyperparameter tuning :**

| Parameter | Grid |
|---|---|
| `n_estimators` |  500 |
| `max_depth` | 10|
| `min_samples_leaf` | 1 |
| `max_features` | `sqrt` |

```

#### Part 5: UMAP Visualization
- Scale features → **UMAP** (n_neighbors=30, min_dist=0.1)
- Color points by condition (well)
- Reveals **two macro-clusters**: {A01–A04} and {A05–A07, A09}


> **Scientific interpretation:** The model perfectly separates two biological macro-groups but cannot resolve fine-grained conditions within a group. This is not a modeling failure — it reflects genuine biological similarity in spatial organization. These conditions likely share the same tissue architecture.

### Accuracy progression during experimentation:
| Stage | Accuracy |
|---|---|
| With PCA | 53.0% ← PCA hurt performance |
| Without PCA | 61.9% ← recovered |
| After feature engineering | 61.0% |
| XGBoost tuned | **62.0%** ← best |

---

## 🖼️ Key Visualizations

### UMAP — 8 Cell Conditions (Spatial Topology Features)

![UMAP Plot](outputs/umap_plot.png)

**Reading this plot:**
- **Bottom-left cluster (UMAP 1: -1 to 2):** Conditions A01, A02, A03, A04 — mixed, overlapping. These share similar spatial topology.
- **Top-right cluster (UMAP 1: 4–10):** Conditions A05, A06, A07, A09 — partially separated. These have distinct topology signatures.
- **The gap** at UMAP 1 ≈ 3 represents a genuine biological boundary between two groups of conditions.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Statistics | `scipy.stats` (Shapiro-Wilk, Levene, Mann-Whitney U, t-test) |
| Machine Learning | `scikit-learn` (RF, LR, GridSearchCV, StratifiedKFold, Pipeline) |
| Gradient Boosting | `xgboost` |
| Dimensionality Reduction | `umap-learn` |
| Model Serialization | `joblib` |

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/3d-organoid-analysis.git
cd 3d-organoid-analysis

# Install dependencies
pip install -r requirements.txt```

### 3. Run the app

```bash
streamlit run app.py
```
## Requirements.txt
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
xgboost
umap-learn
joblib
openpyxl
 
---


## Future Work

### Future Directions

- [ ] **Hierarchical modeling** — treat the organoid as the unit of analysis, not individual cells
- [ ] **Multi-modal fusion** — combine topology + morphology features for richer fingerprinting

---

## 📄 Reference

Dataset source: Supplementary material from Nature Methods 2025

---

## 👤 Author

**[Kunda Firke]**
> BTech | Computer Science | 

---

*This project was developed as part of a research analysis pipeline for 3D cancer organoid spatial classification.*
