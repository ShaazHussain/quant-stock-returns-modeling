"""Command-line entry point for generating holdout/live predictions.

Run from the repository root: python -m Main.infer
"""
import argparse
from Main.data_io import load_table, save_table
from Main.modeling import infer_ensemble
from Main import settings


def build_parser():
    parser = argparse.ArgumentParser(description="Run ensemble inference.")
    parser.add_argument("--features", default=str(settings.FEATURES_TEST_FILE))
    parser.add_argument("--model-dir", default=str(settings.MODEL_DIR))
    parser.add_argument("--output", default=str(settings.PREDICTIONS_FILE))
    parser.add_argument("--time-col", default=settings.TIME_COL)
    parser.add_argument("--id-col", default=settings.ID_COL)
    return parser


def main():
    args = build_parser().parse_args()
    X_test = load_table(args.features)
    predictions = infer_ensemble(
        X_test,
        args.model_dir,
        time_col=args.time_col,
        id_col=args.id_col,
    )
    save_table(predictions, args.output)
    print(f"Saved {len(predictions):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
