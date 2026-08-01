"""Compare fixed manual feature mappings with a raw-input NumPy MLP."""

import argparse
from pathlib import Path

from linear_to_neural.representation_evaluation import (
    DEFAULT_BOOTSTRAP_SEED,
    build_representation_metadata,
    fixed_mlp_configuration,
    run_representation_benchmark,
    save_representation_results,
)


def _positive_integer(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _batch_size(value):
    if value.lower() in ("none", "full", "full-batch"):
        return None
    return _positive_integer(value)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Repeated comparison of manual and learned representations."
    )
    parser.add_argument("--seeds", type=_positive_integer, default=20)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/representation_learning")
    )
    parser.add_argument("--bootstrap-resamples", type=_positive_integer, default=10_000)
    parser.add_argument("--hidden-units", type=_positive_integer, default=16)
    parser.add_argument("--max-epochs", type=_positive_integer, default=2000)
    parser.add_argument("--batch-size", type=_batch_size, default=32)
    parser.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser


def _print_summary(benchmark):
    lookup = {
        (item.dataset_name, item.model_name, item.metric): item.summary
        for item in benchmark.summaries
    }
    print("\nManual features versus learned representation")
    print(f"Experiment seeds: {len(benchmark.experiment_seeds)}")
    print("-" * 111)
    print(
        f"{'Dataset':<18} {'Model':<34} {'Balanced accuracy':>19} "
        f"{'ROC-AUC':>16} {'PR-AUC':>16}"
    )
    print("-" * 111)
    models = (
        "majority_dummy",
        "raw_logistic",
        "polynomial_degree_2_logistic",
        "polynomial_degree_3_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
    )
    for dataset in sorted({run.dataset_name for run in benchmark.runs}):
        for model in models:
            values = [lookup.get((dataset, model, metric)) for metric in ("balanced_accuracy", "roc_auc", "pr_auc")]
            if values[0] is None:
                continue
            formatted = [f"{item.mean:.4f}±{item.std:.4f}" for item in values]
            print(
                f"{dataset:<18} {model:<34} {formatted[0]:>19} "
                f"{formatted[1]:>16} {formatted[2]:>16}"
            )
    print("-" * 111)
    print("MLP uses only scaled raw [x1, x2]; configurations are fixed before outer test.")


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    mlp_configuration = fixed_mlp_configuration(
        hidden_units=arguments.hidden_units,
        max_epochs=arguments.max_epochs,
        batch_size=arguments.batch_size,
        activation=arguments.activation,
    )
    benchmark = run_representation_benchmark(
        experiment_seeds=tuple(range(arguments.seeds)),
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
        mlp_configuration=mlp_configuration,
    )
    metadata = build_representation_metadata(
        benchmark,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    save_representation_results(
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
