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
            batch_size=batch_size,
        )
        for learning_rate in (0.001, 0.01, 0.1, 0.5, 1.0)
        for batch_size in (1, 16, 32, 64, 256)
    ]
    result = run_evaluation_protocol(
        split,
        configurations,
        folds=5,
        random_state=42,
        direction="maximize",
    )

    print("\nFold-local cross-validation results")
    print("-" * 74)
    print(
        f"{'Learning rate':<16} {'Batch size':<14} "
        f"{'CV mean':<14} {'CV std':<14}"
    )
    print("-" * 74)
    for cv_result in result.selection.results:
        configuration = cv_result.configuration
        print(
            f"{configuration.learning_rate:<16g} "
            f"{configuration.batch_size:<14} "
            f"{cv_result.mean_metric:<14.4f} "
            f"{cv_result.std_metric:<14.4f}"
        )
    print("-" * 74)
    best = result.selection.best_configuration
    print(f"Selected learning rate:     {best.learning_rate:g}")
    print(f"Selected batch size:        {best.batch_size}")
    print(f"Selected CV mean:           {result.selection.best_result.mean_metric:.4f}")
    print(f"Selected CV std:            {result.selection.best_result.std_metric:.4f}")
    print(f"Final outer-train accuracy: {result.train_metric:.4f}")
    print(f"Final test accuracy:        {result.test_metric:.4f}")


if __name__ == "__main__":
    main()
