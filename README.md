# Eye Disease Classification & Explainability Using Graph Convolutional Networks

> A dual-pipeline framework for automated retinal fundus image analysis — combining hierarchical graph-based classification with clinically interpretable biomarker quantification.

---

## Overview

This project addresses two distinct clinical requirements simultaneously:

1. **Classification** — Accurate multi-class detection of retinal diseases from fundus images using EfficientNetB0 feature extraction and Graph Convolutional Networks with hierarchical coarsening
2. **Explainability** — Independent, statistically validated quantification of disease-specific biomarkers to provide numerical, clinician-interpretable evidence of disease presence

The two pipelines are entirely independent — explainability is not post-hoc rationalisation of the classifier but a separate, clinically grounded analysis pipeline.

---

## Disease Classes

| Class | Biomarkers Quantified |
|---|---|
| Diabetic Retinopathy | Microaneurysm Count, Hemorrhage Area Ratio, Exudate Area Ratio, Vessel Density |
| Glaucoma | Cup-to-Disc Ratio, Rim Thinning, RNFL Density, PPA, Disc Hemorrhage |
| Cataract | Log-Laplacian Variance (Sharpness), Vessel Contrast, Power Spectrum Slope (Transmission) |
| Normal | Baseline reference for all statistical comparisons |

---

## Project Structure

```
capstone/
│
├── config.py                          # All hyperparameters, paths, class configs
├── stats_utils.py                     # 7-part non-parametric statistical analysis
│
├── 01_preprocessing.ipynb             # Median filter + CLAHE (LAB space)
├── 02_efficientnet_training.ipynb     # EfficientNetB0 training + feature extraction
├── 03_gcn_training.ipynb              # k-NN graph construction + GCN training
├── 04_gcn_coarsening.ipynb            # Hierarchical coarsened GCN
├── 05_ablation_study.ipynb            # 10-config ablation study
├── 06_5fold_crossvalidation.ipynb     # 5-fold stratified CV (all 3 models)
├── 07_explainability_cataract.ipynb   # Cataract biomarker pipeline + statistics
├── 08_explainability_glaucoma.ipynb   # Glaucoma biomarker pipeline + statistics
├── 09_explainability_dr.ipynb         # DR biomarker pipeline + statistics
│
├── data/
│   ├── raw/                           # Original dataset (not tracked by git)
│   │   ├── cataract/
│   │   ├── diabetic_retinopathy/
│   │   ├── glaucoma/
│   │   └── normal/
│   └── preprocessed/                  # Preprocessed images (not tracked by git)
│
└── outputs/
    ├── weights/                       # Saved model weights (not tracked by git)
    ├── metrics/                       # CSV metrics and classification reports
    ├── figures/                       # Training curves, confusion matrices
    ├── features/                      # Extracted feature vectors (.npy)
    ├── ablation/                      # Per-config ablation results
    ├── crossvalidation/               # Per-fold CV results
    └── explainability/                # Biomarker CSVs and statistical outputs
        ├── cataract/
        ├── glaucoma/
        └── dr/
```

---

## Dataset

- **Source:** Kaggle Eye Disease Dataset
- **Total images:** 4,217 retinal fundus images
- **Distribution:** ~1,000 images per class (balanced)
- **Split:** Global 80/20 stratified train/test split (saved as `split_indices.pkl`, reused across all models)

> Place raw images in `data/raw/{class_name}/` before running notebook 01.

---

## Architecture

### Classification Pipeline

```
Retinal Fundus Images
        ↓
01. Preprocessing
    Median Filter (kernel=3) → CLAHE in LAB space → Resize 224×224
        ↓
02. EfficientNetB0 (ImageNet pretrained)
    First 100 layers frozen → GlobalAveragePooling → 1280-dim feature vectors
        ↓
03. Graph Construction
    Cosine similarity k-NN graph (k=12) → 4217 nodes, ~83k edges
        ↓
    GCNConv(1280→512) → GCNConv(512→256) → GCNConv(256→128) → Linear(128→4)
        ↓
04. Coarsened GCN
    L0 (4217 nodes) → L1 (50%, ~2108 nodes) → L2 (25%, ~1054 nodes)
    MiniBatchKMeans coarsening with PCA-assisted clustering
    GCNConv at each level with mean-pooling between levels
        ↓
    Classification (4 classes)
```

### Explainability Pipeline (Independent)

```
Preprocessed Image
        ↓
Disease-specific biomarker extraction (classical image processing)
        ↓
7-Part Non-Parametric Statistical Analysis:
  Part 1: Descriptive statistics (mean, median, IQR, MAD, percentiles)
  Part 2: Normality tests (Shapiro-Wilk, KS, D'Agostino, Anderson-Darling)
  Part 3: Distribution shape (skewness, kurtosis, KDE, Q-Q plots)
  Part 4: Inferential tests (Mann-Whitney U, rank-biserial effect size)
  Part 5: Correlation (Spearman PRIMARY, Kendall Tau, Pearson reference)
  Part 6: ROC analysis (per biomarker + combined, 90% sensitivity threshold)
  Part 7: Multiple comparison correction (Bonferroni + Benjamini-Hochberg FDR)
```

---

## Installation

### Requirements

```bash
Python 3.10+
```

### Install Dependencies

```bash
pip install tensorflow>=2.12
pip install torch torchvision
pip install torch-geometric
pip install scikit-learn scikit-image
pip install opencv-python
pip install numpy pandas matplotlib seaborn
pip install scipy statsmodels
pip install tqdm
pip install networkx
```

> **GPU:** CUDA-enabled GPU strongly recommended for EfficientNet training. CPU is sufficient for GCN training and all explainability notebooks.

---

## Usage

Run notebooks **in order** for the classification pipeline:

```bash
# 1. Preprocess images and save global split
jupyter notebook 01_preprocessing.ipynb

# 2. Train EfficientNetB0 and extract 1280-dim feature vectors
jupyter notebook 02_efficientnet_training.ipynb

# 3. Build k-NN graph and train GCN
jupyter notebook 03_gcn_training.ipynb

# 4. Run hierarchical coarsened GCN
jupyter notebook 04_gcn_coarsening.ipynb

# 5. Ablation study (optional, requires notebooks 02-04 complete)
jupyter notebook 05_ablation_study.ipynb

# 6. 5-fold cross-validation (optional)
jupyter notebook 06_5fold_crossvalidation.ipynb
```

Run explainability notebooks **independently** (only requires preprocessed images):

```bash
jupyter notebook 07_explainability_cataract.ipynb
jupyter notebook 08_explainability_glaucoma.ipynb
jupyter notebook 09_explainability_dr.ipynb
```

---

## Configuration

All hyperparameters are centralised in `config.py`:

```python
# Key settings
SEED                    = 42
IMG_SIZE                = 224
BATCH_SIZE              = 32
EPOCHS_EFFICIENTNET     = 35
EPOCHS_GCN              = 200
K_NEIGHBORS             = 12        # k-NN graph
COARSEN_LEVEL_1_RATIO   = 0.50      # L0 → L1
COARSEN_LEVEL_2_RATIO   = 0.25      # L0 → L2
NUM_FOLDS               = 5
LR_INITIAL              = 1e-3
EFFICIENTNET_FROZEN_LAYERS = 100
```

Update `PATHS['raw']` in `config.py` to point to your dataset location.

---

## Results

| Model | Test Accuracy | Macro F1 |
|---|---|---|
| EfficientNetB0 | — | — |
| GCN | 98.70% | 0.9863 |
| Coarsened GCN | — | — |

> Fill EfficientNetB0 and Coarsened GCN results after training.

### Ablation Study

| Config | Description | Accuracy |
|---|---|---|
| A1 | Full model | — |
| A2 | No coarsening | — |
| A3 | No GCN (MLP only) | — |
| A4 | No pretrained weights | — |
| A5 | No graph structure | — |
| A6–A8 | k = 3 / 5 / 20 | — |
| A9–A10 | Coarsen 25% / 75% | — |

---

## Saved Outputs

Every run saves the following (excluded from git via `.gitignore`):

```
outputs/weights/efficientnet/
    efficientnet_best.keras
    efficientnet_final.keras
    efficientnet_feature_extractor.h5

outputs/weights/gcn/
    gcn_best.pt
    gcn_final.pt

outputs/weights/gcn_coarsened/
    coarsened_gcn_best.pt
    coarsened_gcn_final.pt

outputs/features/
    features.npy                   (4217, 1280)
    labels.npy
    edge_index.pt
    train_val_test_masks.pt
    gcn_embeddings.npy             (4217, 128)
    coarsened_X/A/y/P_L0-L2.npy

outputs/metrics/{model}/
    training_history.csv
    test_metrics.txt
    classification_report.csv
    confusion_matrix.csv

outputs/explainability/{disease}/
    features/      (biomarker CSVs)
    stats/         (7-part analysis outputs)
    filter_visuals/ (step-by-step filter images)
```

---

## Statistical Analysis Framework

The explainability pipeline applies an identical 7-part non-parametric analysis for each disease class vs normal:

- **Normality decision gate:** if any of Shapiro-Wilk, KS, D'Agostino, or Anderson-Darling rejects normality (p < 0.05) → non-parametric path confirmed
- **Primary inferential test:** Mann-Whitney U with rank-biserial correlation as effect size
- **Primary correlation:** Spearman (Kendall Tau secondary, Pearson reference only)
- **Multiple comparison correction:** both Bonferroni and Benjamini-Hochberg FDR applied
- **ROC threshold:** selected at 90% sensitivity across all biomarkers

---

## SDG Alignment

**SDG Goal 3 — Good Health and Well-Being**

This project contributes to accessible, automated screening for preventable blindness in resource-limited settings where specialist availability is constrained.

---

## Citation

If you use this work, please cite:

```
@project{eye_disease_gcn_2025,
  title   = {Eye Disease Classification and Explainability Using
             Hierarchical Graph Convolutional Networks},
  year    = {2025},
  note    = {Retinal fundus image analysis with EfficientNetB0
             feature extraction, GCN-based classification, and
             clinically validated biomarker explainability}
}
```

---

## License

This project is for academic research purposes.
