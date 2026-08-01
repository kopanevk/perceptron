"""Run nested threshold-selection evaluation on the bundled real dataset."""

import argparse
from pathlib import Path

from linear_to_neural.real_data_evaluation import (
    MODEL_NAMES,
    run_real_data_evaluation,
    save_real_data_results,
)


def _positive_integer(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _at_least_two(value):
    parsed = _positive_integer(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("value must be at least 2")
    return parsed


def _batch_size(value):
    if value.lower() in ("none", "full", "full-batch"):
        return None
    return _positive_integer(value)


def build_parser():
    parser = argparse.ArgumentParser(description="Nested real-data binary-classification evaluation.")
    parser.add_argument("--outer-splits", type=_at_least_two, default=5)
    parser.add_argument("--outer-repeats", type=_positive_integer, default=3)
    parser.add_argument("--inner-splits", type=_at_least_two, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/real_breast_cancer"))
    parser.add_argument("--bootstrap-resamples", type=_positive_integer, default=10_000)
    parser.add_argument("--hidden-units", type=_positive_integer, default=16)
    parser.add_argument("--max-epochs", type=_positive_integer, default=1000)
    parser.add_argument("--batch-size", type=_batch_size, default=32)
    parser.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser


def _print_summary(result):
    probability = {(row.model_name, row.metric): row for row in result.probability_summaries}
    threshold = {(row.model_name, row.policy, row.metric): row for row in result.threshold_summaries}
    print("\nEducational Breast Cancer Wisconsin comparison (malignant = positive class 1)")
    print("-" * 126)
    print(f"{'Model':<22} {'ROC-AUC':>14} {'PR-AUC':>14} {'Log loss':>14} {'Brier':>14} {'F1 @ 0.5':>14} {'F1 @ inner-F1':>17} {'Recall @ inner-F2':>19}")
    print("-" * 126)
    for model in MODEL_NAMES:
        values = (
            probability[(model, "roc_auc")].mean,
            probability[(model, "pr_auc")].mean,
            probability[(model, "log_loss")].mean,
            probability[(model, "brier_score")].mean,
            threshold[(model, "default_0_5", "f1")].mean,
            threshold[(model, "inner_oof_best_f1", "f1")].mean,
            threshold[(model, "inner_oof_best_f2", "recall")].mean,
        )
        print(f"{model:<22}" + "".join(f"{value:>14.4f}" for value in values[:5]) + f"{values[5]:>17.4f}{values[6]:>19.4f}")
    print("-" * 126)
    print("Educational public-data benchmark only; not for clinical diagnosis or deployment.")


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = run_real_data_evaluation(
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
        bootstrap_resamples=args.bootstrap_resamples,
        mlp_configuration={
            "hidden_units": args.hidden_units,
            "max_epochs": args.max_epochs,
            "batch_size": args.batch_size,
            "activation": args.activation,
        },
    )
    save_real_data_results(
        result, args.output_dir, create_plots=not args.no_plots, show=args.show
    )
    _print_summary(result)
    print(f"Artifacts: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
