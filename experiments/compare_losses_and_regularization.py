from sklearn.datasets import make_classification

from model_selection import (
    ModelConfiguration,
    run_evaluation_protocol,
    stratified_train_test_split,
)


def _label(configuration):
    return f"{configuration.loss_type.upper()}, lambda={configuration.l2_lambda:g}"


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
        ModelConfiguration(loss_type="bce", l2_lambda=0.0),
        ModelConfiguration(loss_type="hinge", l2_lambda=0.0),
        ModelConfiguration(loss_type="bce", l2_lambda=0.001),
        ModelConfiguration(loss_type="bce", l2_lambda=0.01),
        ModelConfiguration(loss_type="bce", l2_lambda=0.1),
        ModelConfiguration(loss_type="bce", l2_lambda=1.0),
    ]
    result = run_evaluation_protocol(
        split,
        configurations,
        folds=5,
        random_state=42,
        direction="maximize",
    )

    print("\nLoss and L2 comparison (shared outer-train folds)")
    print("-" * 64)
    print(f"{'Configuration':<28} {'CV mean':<14} {'CV std':<14}")
    print("-" * 64)
    for cv_result in result.selection.results:
        print(
            f"{_label(cv_result.configuration):<28} "
            f"{cv_result.mean_metric:<14.4f} "
            f"{cv_result.std_metric:<14.4f}"
        )
    print("-" * 64)
    print(f"Selected configuration:     {_label(result.selection.best_configuration)}")
    print(f"Final outer-train accuracy: {result.train_metric:.4f}")
    print(f"Final test accuracy:        {result.test_metric:.4f}")
    print("This one-seed result does not establish that one loss is universally best.")


if __name__ == "__main__":
    main()
