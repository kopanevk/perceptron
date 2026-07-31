"""Compare the manual NumPy MLP with its CPU-float64 PyTorch reference."""

import argparse
from pathlib import Path

try:
    from linear_to_neural.torch_evaluation import (
        DEFAULT_BOOTSTRAP_SEED,
        build_torch_parity_metadata,
        fixed_mlp_configuration,
        run_exact_parity_checks,
        run_torch_parity_benchmark,
        save_torch_parity_results,
    )
except ImportError as error:
    if error.name != "torch":
        raise
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error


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
        description="Repeated NumPy/PyTorch MLP parity comparison."
    )
    parser.add_argument("--seeds", type=_positive_integer, default=20)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/pytorch_parity")
    )
    parser.add_argument("--bootstrap-resamples", type=_positive_integer, default=10_000)
    parser.add_argument("--hidden-units", type=_positive_integer, default=16)
    parser.add_argument("--max-epochs", type=_positive_integer, default=2000)
    parser.add_argument("--batch-size", type=_batch_size, default=32)
    parser.add_argument("--activation", choices=("tanh", "relu"), default="tanh")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser


def _print_summary(benchmark, exact_checks):
    lookup = {
        (item.dataset_name, item.model_name, item.metric): item.summary
        for item in benchmark.summaries
    }
    worst_exact = max(
        row.maximum_absolute_difference
        for rows in exact_checks.values()
        for row in rows
    )
    print("\nNumPy versus PyTorch MLP parity")
    print(f"Maximum exact-parity absolute difference: {worst_exact:.3e}")
    print(f"Experiment seeds: {len(benchmark.experiment_seeds)}")
    print("-" * 112)
    print(
        f"{'Dataset':<18} {'Model':<30} {'Balanced accuracy':>19} "
        f"{'ROC-AUC':>16} {'PR-AUC':>16}"
    )
    print("-" * 112)
    models = (
        "majority_dummy",
        "raw_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
        "raw_torch_mlp",
    )
    for dataset in sorted({run.dataset_name for run in benchmark.runs}):
        for model in models:
            values = [
                lookup.get((dataset, model, metric))
                for metric in ("balanced_accuracy", "roc_auc", "pr_auc")
            ]
            if values[0] is None:
                continue
            formatted = [f"{item.mean:.4f}±{item.std:.4f}" for item in values]
            print(
                f"{dataset:<18} {model:<30} {formatted[0]:>19} "
                f"{formatted[1]:>16} {formatted[2]:>16}"
            )
    print("-" * 112)
    print("Exact parity uses fixed CPU float64 full batches; repeated fits use shared initialization and framework-local batch RNGs.")


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    configuration = fixed_mlp_configuration(
        hidden_units=arguments.hidden_units,
        max_epochs=arguments.max_epochs,
        batch_size=arguments.batch_size,
        activation=arguments.activation,
    )
    exact_checks = run_exact_parity_checks()
    benchmark = run_torch_parity_benchmark(
        experiment_seeds=tuple(range(arguments.seeds)),
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
        mlp_configuration=configuration,
    )
    metadata = build_torch_parity_metadata(
        benchmark,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        bootstrap_resamples=arguments.bootstrap_resamples,
    )
    save_torch_parity_results(
        benchmark,
        exact_checks,
        metadata,
        arguments.output_dir,
        create_plots=not arguments.no_plots,
        show=arguments.show,
    )
    _print_summary(benchmark, exact_checks)
    print(f"Artifacts: {arguments.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
