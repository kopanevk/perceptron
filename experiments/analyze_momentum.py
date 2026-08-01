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


def _label(configuration):
    if configuration.momentum == 0.0:
        return "SGD"
    return f"Logistic momentum={configuration.momentum:g}"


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
            model_class=LogisticRegressionFromScratch, momentum=0.0
        ),
        ModelConfiguration(
            model_class=LogisticRegressionFromScratch, momentum=0.5
        ),
        ModelConfiguration(
            model_class=LogisticRegressionFromScratch, momentum=0.9
        ),
        ModelConfiguration(
            model_class=LogisticRegressionFromScratch, momentum=0.99
        ),
    ]
    result = run_evaluation_protocol(
        split,
        configurations,
        folds=5,
        random_state=42,
        direction="maximize",
    )

    print("\nMomentum comparison (outer-train CV only)")
    print("-" * 64)
    print(f"{'Optimizer':<28} {'CV mean':<14} {'CV std':<14}")
    print("-" * 64)
    for cv_result in result.selection.results:
        print(
            f"{_label(cv_result.configuration):<28} "
            f"{cv_result.mean_metric:<14.4f} "
            f"{cv_result.std_metric:<14.4f}"
        )
    print("-" * 64)
    print(f"Selected optimizer:         {_label(result.selection.best_configuration)}")
    print(f"Final outer-train accuracy: {result.train_metric:.4f}")
    print(f"Final test accuracy:        {result.test_metric:.4f}")
    print("A single seed is insufficient for a universal momentum claim.")


if __name__ == "__main__":
    main()
