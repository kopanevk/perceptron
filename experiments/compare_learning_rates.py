"""This module demonstrates one controlled configuration.

Use ``run_linear_benchmark`` for repeated evaluation.
"""

from sklearn.datasets import make_classification

from linear_to_neural.model_selection import (
    ModelConfiguration,
    run_evaluation_protocol,
    stratified_train_test_split,
)
from linear_to_neural.models import LogisticRegressionFromScratch


def _print_cv_results(result):
    print("\nLearning-rate comparison (outer-train CV only)")
    print("-" * 56)
    print(f"{'Learning rate':<18} {'CV mean':<14} {'CV std':<14}")
    print("-" * 56)
    for cv_result in result.selection.results:
        print(
            f"{cv_result.configuration.learning_rate:<18g} "
            f"{cv_result.mean_metric:<14.4f} "
            f"{cv_result.std_metric:<14.4f}"
        )
    print("-" * 56)


def main() -> None:
    features, targets = make_classification(
        n_samples=500,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=42,
    )
    split = stratified_train_test_split(
        features, targets, test_size=0.3, random_state=42
    )
    configurations = [
        ModelConfiguration(
            model_class=LogisticRegressionFromScratch,
            learning_rate=learning_rate,
        )
        for learning_rate in (0.001, 0.01, 0.5, 1.0)
    ]
    result = run_evaluation_protocol(
        split,
        configurations,
        folds=5,
        random_state=42,
        direction="maximize",
    )

    _print_cv_results(result)
    print(f"Selected learning rate: {result.selection.best_configuration.learning_rate:g}")
    print(f"Final outer-train accuracy: {result.train_metric:.4f}")
    print(f"Final test accuracy:        {result.test_metric:.4f}")
    print("Selection is based on one seeded CV run; it is not a universal ranking.")


if __name__ == "__main__":
    main()
