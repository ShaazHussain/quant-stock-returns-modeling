"""Default project settings. Change these names/paths for each dataset."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESOURCE_DIR = PROJECT_ROOT / "Resources"

FEATURES_TRAIN_FILE = DATA_DIR / "features_train.parquet"
TARGETS_TRAIN_FILE = DATA_DIR / "targets_train.parquet"
FEATURES_TEST_FILE = DATA_DIR / "features_test.parquet"
TARGETS_TEST_FILE = DATA_DIR / "targets_test.parquet"
MODEL_DIR = RESOURCE_DIR / "trained_models" / "tree_ensemble"
PREDICTIONS_FILE = PROJECT_ROOT / "predictions.parquet"

TIME_COL = "period"
ID_COL = "asset_id"
TARGET_COL = "target"
PREDICTION_COL = "prediction"
