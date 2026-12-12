"""Small dataset-loading helpers for common competition file formats."""
from pathlib import Path
import pandas as pd


def load_table(path):
    """Load CSV, Parquet, or Feather data based on the file extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".feather", ".ft"}:
        return pd.read_feather(path)
    raise ValueError(
        f"Unsupported file extension '{suffix}'. Use CSV, Parquet, or Feather."
    )


def save_table(frame, path):
    """Save a DataFrame to CSV, Parquet, or Feather."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    elif suffix == ".csv":
        frame.to_csv(path, index=False)
    elif suffix in {".feather", ".ft"}:
        frame.reset_index(drop=True).to_feather(path)
    else:
        raise ValueError(
            f"Unsupported output extension '{suffix}'. Use CSV, Parquet, or Feather."
        )
    return path
