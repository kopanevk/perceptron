"""Run the primary repeated benchmark for the linear-classifier project."""

from __future__ import annotations

import argparse
from pathlib import Path

from linear_to_neural.evaluation import (
    build_benchmark_metadata,
    run_repeated_benchmark,
    save_benchmark_results,
)


DEFAULT_BOOTSTRAP_SEED = 20_240_401


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed custom and sklearn linear classifiers on paired "
            "outer splits across repeated experiment seeds."
        )
    )
    parser.add_argument(
        "--seeds",
        type=_positive_integer,
        default=20,
        help="number of experiment seeds, using the deterministic range 0..N-1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="directory for tables and figures (default: reports)",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=_positive_integer,
        default=10_000,
        help="percentile-bootstrap resamples for paired differences",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="write machine-readable tables without figures",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="show figures interactively after saving them",
    )
    return parser


def _print_summary(benchmark) -> None:
    print("\nRepeated outer-test benchmark (fixed hyperparameters)")
    print(f"Experiment seeds: {len(benchmark.experiment_seeds)}")
    print("-" * 86)
    print(f"{'Dataset':<18} {'Model':<22} {'Accuracy':>18} {'Balanced accuracy':>22}")
    print("-" * 86)
    lookup = {
        (summary.dataset_name, summary.model_name, summary.metric): summary.summary
        for summary in benchmark.summaries
    }
    datasets = sorted({run.dataset_name for run in benchmark.runs})
    models = (
        "majority_dummy",
        "custom_logistic",
        "sklearn_logistic",
        "custom_hinge",
        "linear_svc",
        "sklearn_perceptron",
    )
    for dataset_name in datasets:
        for model_name in models:
            accuracy = lookup.get((dataset_name, model_name, "accuracy"))
            balanced = lookup.get((dataset_name, model_name, "balanced_accuracy"))
            if accuracy is None or balanced is None:
                continue
            accuracy_text = f"{accuracy.mean:.4f} ± {accuracy.std:.4f}"
            balanced_text = f"{balanced.mean:.4f} ± {balanced.std:.4f}"
            print(
                f"{dataset_name:<18} {model_name:<22} "
                f"{accuracy_text:>18} {balanced_text:>22}"
            )
    print("-" * 86)
    print("Differences and 95% CIs are paired by dataset and experiment seed.")


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    benchmark = run_repeated_benchmark(
        experiment_seeds=tuple(range(arguments.seeds)),
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    metadata = build_benchmark_metadata(
        benchmark,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    save_benchmark_results(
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
