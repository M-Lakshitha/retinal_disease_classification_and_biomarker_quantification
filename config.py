# =============================================================================
# config.py — Shared Configuration for All Notebooks
# Eye Disease Classification & Explainability Project
# =============================================================================

import os
from pathlib import Path

# =============================================================================
# REPRODUCIBILITY
# =============================================================================
SEED = 42

# =============================================================================
# DATASET
# =============================================================================
CLASSES = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']
NUM_CLASSES = 4
IMG_SIZE = 224          # EfficientNetB0 input size
PREPROCESS_SIZE = 512   # Preprocessing working size (explainability)

# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================
BATCH_SIZE = 32
EPOCHS_EFFICIENTNET = 30
EPOCHS_GCN = 200
EPOCHS_COARSENED_GCN = 200
PATIENCE_EARLY_STOP = 10
LR_INITIAL = 1e-3
LR_MIN = 1e-6
EFFICIENTNET_FROZEN_LAYERS = 100   # First N layers frozen

# =============================================================================
# GCN HYPERPARAMETERS
# =============================================================================
K_NEIGHBORS = 12                   # k-NN graph construction
GCN_HIDDEN_1 = 512
GCN_HIDDEN_2 = 256
GCN_HIDDEN_3 = 128
GCN_DROPOUT = 0.5
GCN_LR = 0.01
GCN_WEIGHT_DECAY = 5e-4

# =============================================================================
# COARSENING HYPERPARAMETERS
# =============================================================================
COARSEN_LEVEL_1_RATIO = 0.50       # Reduce to 50% of nodes
COARSEN_LEVEL_2_RATIO = 0.25       # Reduce to 25% of nodes

# =============================================================================
# CROSS VALIDATION
# =============================================================================
NUM_FOLDS = 5

# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================
TEST_SIZE = 0.20                   # Global 80/20 split — saved and reused

# =============================================================================
# PREPROCESSING
# =============================================================================
MEDIAN_KERNEL_SIZE = 5             # Must be odd

# CLAHE settings
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)

# Morphological kernel sizes per class
MORPH_KERNELS = {
    'diabetic_retinopathy': {'type': 'tophat',   'shape': 'ellipse', 'size': (12, 12)},
    'cataract':             {'type': 'blackhat',  'shape': 'rect',    'size': (15, 15)},
    'glaucoma':             {'type': 'opening',   'shape': 'disk',    'size': (5, 5)},
    'normal':               {'type': 'tophat',    'shape': 'ellipse', 'size': (9, 9)},
}

# =============================================================================
# EXPLAINABILITY — BIOMARKERS
# =============================================================================
CATARACT_BIOMARKERS = [
    'log_laplacian_variance',
    'vessel_contrast',
    'power_spectrum_slope'
]

GLAUCOMA_BIOMARKERS = [
    'CDR',
    'rim_thinning',
    'rnfl_density',
    'ppa',
    'disc_hemorrhage'
]

DR_BIOMARKERS = [
    'microaneurysm_count',
    'hemorrhage_area_ratio',
    'exudate_area_ratio',
    'vessel_density'
]

# DR detection thresholds
DR_MA_TOPHAT_KERNEL = (12, 12)
DR_MA_THRESHOLD = 15
DR_MA_MIN_SIZE = 10
DR_HEMORRHAGE_THRESHOLD = 30
DR_EXUDATE_HSV_LOWER = [15, 40, 150]
DR_EXUDATE_HSV_UPPER = [35, 255, 255]
DR_VESSEL_FRANGI_THRESHOLD = 0.1

# Glaucoma detection
GLAUCOMA_DISC_RADII = (40, 200, 3)   # min, max, step for Hough
GLAUCOMA_DISC_SIGMA = 3
GLAUCOMA_CUP_PERCENTILE = 90
GLAUCOMA_CUP_CENTER_RATIO = 0.5
GLAUCOMA_RNFL_INNER_RATIO = 1.1
GLAUCOMA_RNFL_OUTER_RATIO = 1.8

# Cataract detection
CATARACT_BILATERAL_D = 9
CATARACT_BILATERAL_SIGMA_COLOR = 75
CATARACT_BILATERAL_SIGMA_SPACE = 75
CATARACT_CLAHE_CLIP = 2.0
CATARACT_GAMMA = 0.95

# =============================================================================
# STATISTICS
# =============================================================================
ALPHA = 0.05                        # Significance level
NORMALITY_SAMPLE_MAX = 500          # Max sample for Shapiro-Wilk
TARGET_SENSITIVITY = 0.90           # For ROC threshold selection

# =============================================================================
# PATHS  — all relative to project root
# =============================================================================
BASE_DIR = Path(__file__).parent.resolve()

PATHS = {
    # Data
    'raw':                  BASE_DIR / 'data' / 'raw',
    'preprocessed':         BASE_DIR / 'data' / 'preprocessed',
    'split_indices':        BASE_DIR / 'data' / 'split_indices.pkl',

    # Features
    'features':             BASE_DIR / 'outputs' / 'features',

    # Weights
    'weights_efficientnet': BASE_DIR / 'outputs' / 'weights' / 'efficientnet',
    'weights_gcn':          BASE_DIR / 'outputs' / 'weights' / 'gcn',
    'weights_coarsened':    BASE_DIR / 'outputs' / 'weights' / 'gcn_coarsened',
    'weights_ablation':     BASE_DIR / 'outputs' / 'weights' / 'ablation',
    'weights_cv':           BASE_DIR / 'outputs' / 'weights' / 'crossvalidation',

    # Metrics
    'metrics_efficientnet': BASE_DIR / 'outputs' / 'metrics' / 'efficientnet',
    'metrics_gcn':          BASE_DIR / 'outputs' / 'metrics' / 'gcn',
    'metrics_coarsened':    BASE_DIR / 'outputs' / 'metrics' / 'gcn_coarsened',
    'metrics_ablation':     BASE_DIR / 'outputs' / 'metrics' / 'ablation',
    'metrics_cv':           BASE_DIR / 'outputs' / 'metrics' / 'crossvalidation',

    # Figures
    'figures_preprocessing':BASE_DIR / 'outputs' / 'figures' / 'preprocessing',
    'figures_efficientnet': BASE_DIR / 'outputs' / 'figures' / 'efficientnet',
    'figures_gcn':          BASE_DIR / 'outputs' / 'figures' / 'gcn',
    'figures_coarsened':    BASE_DIR / 'outputs' / 'figures' / 'gcn_coarsened',
    'figures_ablation':     BASE_DIR / 'outputs' / 'figures' / 'ablation',
    'figures_cv':           BASE_DIR / 'outputs' / 'figures' / 'crossvalidation',

    # Explainability
    'explain_cataract':     BASE_DIR / 'outputs' / 'explainability' / 'cataract',
    'explain_glaucoma':     BASE_DIR / 'outputs' / 'explainability' / 'glaucoma',
    'explain_dr':           BASE_DIR / 'outputs' / 'explainability' / 'dr',
}


def create_all_dirs():
    """Create all output directories if they do not exist."""
    for key, path in PATHS.items():
        if key == 'split_indices':
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)

    # Sub-dirs for explainability
    for disease in ['cataract', 'glaucoma', 'dr']:
        base = PATHS[f'explain_{disease}']
        (base / 'filter_visuals').mkdir(parents=True, exist_ok=True)
        (base / 'stats').mkdir(parents=True, exist_ok=True)
        (base / 'features').mkdir(parents=True, exist_ok=True)

    # Sub-dirs for ablation
    ablation_configs = [
        'A1_full_model', 'A2_no_coarsening', 'A3_no_gcn',
        'A4_no_pretrained', 'A5_no_graph', 'A6_k3',
        'A7_k5', 'A8_k20', 'A9_coarsen25', 'A10_coarsen75'
    ]
    for cfg in ablation_configs:
        (PATHS['weights_ablation'] / cfg).mkdir(parents=True, exist_ok=True)
        (PATHS['metrics_ablation'] / cfg).mkdir(parents=True, exist_ok=True)

    # Sub-dirs for cross validation
    for model in ['efficientnet', 'gcn', 'gcn_coarsened']:
        for fold in range(1, NUM_FOLDS + 1):
            (PATHS['weights_cv'] / model / f'fold_{fold}').mkdir(parents=True, exist_ok=True)
            (PATHS['metrics_cv'] / model / f'fold_{fold}').mkdir(parents=True, exist_ok=True)

    print("All directories created successfully.")


if __name__ == '__main__':
    create_all_dirs()
