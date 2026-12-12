"""Command-line entry point for model training.

Run from the repository root: python -m Main.train
"""
import argparse
from pathlib import Path

from Main.data_io import load_table
from Main.modeling import train_ensemble, ModelConfig
from Main import settings


def build_parser():
    parser = argparse.ArgumentParser(description="Train the panel return ensemble.")
    parser.add_argument("--features", default=str(settings.FEATURES_TRAIN_FILE))
    parser.add_argument("--targets", default=str(settings.TARGETS_TRAIN_FILE))
    parser.add_argument("--model-dir", default=str(settings.MODEL_DIR))
    parser.add_argument("--time-col", default=settings.TIME_COL)
    parser.add_argument("--id-col", default=settings.ID_COL)
    parser.add_argument("--target-col", default=settings.TARGET_COL)
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--n-time-bins", type=int, default=10)
    parser.add_argument("--keep-ratio", type=float, default=0.50)
    return parser


def main():
    args = build_parser().parse_args()
    X_train = load_table(args.features)
    y_train = load_table(args.targets)
    config = ModelConfig(
        n_folds=args.n_folds,
        n_time_bins=args.n_time_bins,
        feature_keep_ratio=args.keep_ratio,
    )
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    train_ensemble(
        X_train,
        y_train,
        args.model_dir,
        time_col=args.time_col,
        id_col=args.id_col,
        target_col=args.target_col,
        config=config,
    )


if __name__ == "__main__":
    main()
