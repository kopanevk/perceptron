"""Compare fixed raw and polynomial feature mappings on paired outer splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from linear_to_neural.feature_mapping_evaluation import (
    build_feature_mapping_metadata,
    run_feature_mapping_benchmark,
    save_feature_mapping_results,
)


DEFAULT_BOOTSTRAP_SEED = 20_240_501


def _positive_integer(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _degree(value):
    parsed = int(value)
    if parsed not in (1, 2, 3):
        raise argparse.ArgumentTypeError("degree must be 1, 2, or 3")
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(
        description="Repeated paired comparison of raw and polynomial features."
    )
    parser.add_argument(
        "--seeds",
        type=_positive_integer,
        default=20,
        help="number of experiment seeds, using range 0..N-1",
    )
    parser.add_argument(
        "--degrees",
        type=_degree,
        nargs="+",
        default=[1, 2, 3],
        help="fixed feature degrees to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/feature_mapping"),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=_positive_integer,
        default=10_000,
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser


def _print_summary(benchmark):
    lookup = {
        (summary.dataset_name, summary.degree, summary.model_name, summary.metric): summary.summary
        for summary in benchmark.summaries
    }
    print("\nRepeated feature-mapping benchmark")
    print(f"Experiment seeds: {len(benchmark.experiment_seeds)}")
    print(f"Fixed degrees: {', '.join(map(str, benchmark.degrees))}")
    print("-" * 103)
    print(
        f"{'Dataset':<18} {'Degree':<8} {'Model':<20} "
        f"{'Balanced accuracy':>20} {'ROC-AUC':>16} {'PR-AUC':>16}"
    )
    print("-" * 103)
    datasets = sorted({run.dataset_name for run in benchmark.runs})
    models = (
        "majority_dummy",
        "custom_perceptron",
        "custom_logistic",
        "custom_hinge",
        "sklearn_logistic",
        "sklearn_perceptron",
    )
    for dataset_name in datasets:
        for degree in benchmark.degrees:
            for model_name in models:
                balanced = lookup.get(
                    (dataset_name, degree, model_name, "balanced_accuracy")
                )
                roc_auc = lookup.get((dataset_name, degree, model_name, "roc_auc"))
                pr_auc = lookup.get((dataset_name, degree, model_name, "pr_auc"))
                if balanced is None:
                    continue
                format_summary = lambda item: (
                    "" if item is None else f"{item.mean:.4f}±{item.std:.4f}"
                )
                print(
                    f"{dataset_name:<18} {degree:<8} {model_name:<20} "
                    f"{format_summary(balanced):>20} "
                    f"{format_summary(roc_auc):>16} {format_summary(pr_auc):>16}"
                )
    print("-" * 103)
    print("Degrees are pre-specified; outer test is used only for final run evaluation.")


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    if len(set(arguments.degrees)) != len(arguments.degrees):
        raise SystemExit("--degrees must not contain duplicates")
    benchmark = run_feature_mapping_benchmark(
        experiment_seeds=tuple(range(arguments.seeds)),
        degrees=tuple(arguments.degrees),
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    metadata = build_feature_mapping_metadata(
        benchmark,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    save_feature_mapping_results(
        benchmark,
        metadata,
        arguments.output_dir,
        create_plots=not arguments.no_plots,
        show=arguments.show,
    )
    _print_summary(benchmark)
    print(f"Artifacts: {arguments.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
