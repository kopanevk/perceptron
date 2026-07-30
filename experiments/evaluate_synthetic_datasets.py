"""This module demonstrates one controlled configuration.

Use ``run_linear_benchmark`` for repeated evaluation.
"""

import numpy as np

from linear_to_neural.datasets import (
    generate_circle_data,
    generate_gaussian_data,
    generate_xor_data,
)
from linear_to_neural.metrics import accuracy_score
from linear_to_neural.model_selection import (
    ModelConfiguration,
    fit_final_configuration,
    stratified_train_test_split,
)
from linear_to_neural.models import LogisticRegressionFromScratch


def _evaluate_dataset(features, targets, name):
    split = stratified_train_test_split(
        features, targets, test_size=0.3, random_state=42
    )
    configuration = ModelConfiguration(
        model_class=LogisticRegressionFromScratch,
        learning_rate=0.1,
        batch_size=32,
        epochs=100,
    )
    fitted = fit_final_configuration(
        split.train_features,
        split.train_targets,
        configuration,
        random_state=42,
    )

    train_predictions = fitted.model.predict(
        fitted.scaler.transform(split.train_features)
    )
    test_predictions = fitted.model.predict(
        fitted.scaler.transform(split.test_features)
    )
    train_accuracy = accuracy_score(split.train_targets, train_predictions)
    test_accuracy = accuracy_score(split.test_targets, test_predictions)

    labels, counts = np.unique(split.train_targets, return_counts=True)
    majority_label = labels[np.argmax(counts)]
    majority_predictions = np.full(split.test_targets.shape, majority_label)
    majority_accuracy = accuracy_score(split.test_targets, majority_predictions)
    class_distribution = ", ".join(
        f"class {label}: {count}" for label, count in zip(labels, counts)
    )

    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)
    print(f"Outer-train class distribution: {class_distribution}")
    print("Model class:                   LogisticRegressionFromScratch")
    print(f"Outer-train accuracy:           {train_accuracy:.4f}")
    print(f"Final test accuracy:            {test_accuracy:.4f}")
    print(f"Train-majority test baseline:   {majority_accuracy:.4f}")
    return train_accuracy, test_accuracy, majority_accuracy


def main() -> None:
    datasets = [
        (
            "Well-separated Gaussian blobs",
            *generate_gaussian_data(
                n_samples=500,
                center_0=(-2, -2),
                center_1=(2, 2),
                covariance=[[1, 0], [0, 1]],
                random_state=42,
            ),
        ),
        (
            "XOR nonlinear data",
            *generate_xor_data(n_samples=500, random_state=42),
        ),
        (
            "Circle nonlinear data",
            *generate_circle_data(n_samples=500, radius=0.5, random_state=42),
        ),
    ]

    results = []
    for name, features, targets in datasets:
        results.append((name, *_evaluate_dataset(features, targets, name)))

    print("\nFinal test results for fixed linear configurations")
    print("-" * 92)
    print(
        f"{'Dataset':<38} {'Train acc':<12} {'Final test':<14} "
        f"{'Majority baseline':<18}"
    )
    print("-" * 92)
    for name, train_accuracy, test_accuracy, majority_accuracy in results:
        print(
            f"{name:<38} {train_accuracy:<12.4f} "
            f"{test_accuracy:<14.4f} {majority_accuracy:<18.4f}"
        )
    print("-" * 92)
    print(
        "Circle accuracy matches the majority-class baseline: this demonstrates "
        "a limitation of a linear boundary, not successful circle learning."
    )


if __name__ == "__main__":
    main()
