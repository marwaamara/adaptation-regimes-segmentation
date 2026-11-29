"""
SEPA Configuration — All hyperparameters and paths in one place.
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")

# ─── Dataset ─────────────────────────────────────────────────────────
DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATASET_FILENAME = "online_retail_II.xlsx"
REFERENCE_DATE = "2011-12-10"  # One day after last transaction

# ─── Stage 1: Data Ingestion ────────────────────────────────────────
# RFM features are Z-score normalized (StandardScaler)

# ─── Stage 2: MiniBatchKMeans ────────────────────────────────────────
MINIBATCH_SIZE = 1000
K_VALUES = [2, 3, 4, 5]
DEFAULT_K = 4

# ─── Stage 3: Deep Learning ─────────────────────────────────────────
# CNN
CNN_IN_CHANNELS = 1
CNN_OUT_CHANNELS = 16
CNN_KERNEL_SIZE = 2
CNN_LEARNING_RATE = 1e-3
CNN_EPOCHS = 20

# LSTM
LSTM_INPUT_SIZE = 3        # R, F, M
LSTM_HIDDEN_SIZE = 32
LSTM_NUM_LAYERS = 1
LSTM_SEQ_LENGTH = 3        # 3-month lookback
LSTM_LEARNING_RATE = 1e-3
LSTM_EPOCHS = 30

# ─── Stage 4: Feature Fusion (PCA) ──────────────────────────────────
PCA_N_COMPONENTS = 3

# ─── Stage 5: Adaptive Segmentation ─────────────────────────────────
# Ward linkage agglomerative clustering
# n_clusters set dynamically or from K_VALUES for comparison

# ─── Evaluation ──────────────────────────────────────────────────────
SCALABILITY_VOLUMES = [10_000, 50_000, 100_000, 200_000, 300_000, 400_000, 500_000]
DRIFT_MONTHS = [3, 6, 9]  # Concept drift event indices (0-based month indices)

# ─── Technical Debt Weights ──────────────────────────────────────────
DEBT_WEIGHT_MODEL_DRIFT = 0.30
DEBT_WEIGHT_FEATURE_STALENESS = 0.20
DEBT_WEIGHT_PREDICTION_ERROR = 0.20
DEBT_WEIGHT_CLUSTER_INSTABILITY = 0.30
DEBT_WEIGHT_OPERATIONAL_COST = 0.20  # Engineer-hour weighting

# MLOps operational-cost parameters (engineer-hours per event)
DEBT_ALPHA_RETRAIN = 1.0     # Hours per scheduled retraining event
DEBT_BETA_VALIDATION = 0.5   # Hours per validation/approval gate

# ─── Visualization ───────────────────────────────────────────────────
COLOR_BLUE = "#4285F4"    # K-means / general
COLOR_RED = "#EA4335"     # Static baseline
COLOR_YELLOW = "#FBBC04"  # Batch-retrained / MLOps
COLOR_GREEN = "#34A853"   # SEPA

# ─── Random Seed ─────────────────────────────────────────────────────
RANDOM_SEED = 42
