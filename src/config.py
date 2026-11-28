"""Central configuration for the buyer segmentation project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "report" / "figures"

CLIENTS_FILE = RAW_DIR / "clients.csv"
PROPERTIES_FILE = RAW_DIR / "properties.csv"
SEGMENTED_FILE = PROCESSED_DIR / "clients_segmented.csv"
METRICS_FILE = PROCESSED_DIR / "model_metrics.json"
PROFILE_FILE = PROCESSED_DIR / "segment_profiles.csv"

# Reference date used to convert date of birth into age
AGE_REFERENCE_DATE = "2025-12-31"

RANDOM_STATE = 42

# Cluster search range and final number of clusters
K_MIN, K_MAX = 2, 10
N_CLUSTERS = 4

# Countries kept as separate one-hot columns; all others become "Other"
TOP_COUNTRIES = 5

# Weight applied to one-hot columns (1.0 = no re-weighting).
ONE_HOT_WEIGHT = 1.0

NUMERIC_FEATURES = [
    "age",
    "satisfaction_score",
    "n_units",
    "total_spend",
    "avg_price",
    "office_share",
]
CATEGORICAL_FEATURES = [
    "client_type",
    "acquisition_purpose",
    "loan_applied",
    "referral_channel",
    "country_group",
]
