"""This module demonstrates one controlled configuration.

Use ``run_linear_benchmark`` for repeated evaluation.
"""

from sklearn.datasets import make_classification

from linear_to_neural.metrics import (
    accuracy_score,
    confusion_matrix_values,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score_from_scratch,
)
from linear_to_neural.model_selection import (
    ModelConfiguration,
    fit_final_configuration,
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

    test_features = fitted.scaler.transform(split.test_features)
    test_predictions = fitted.model.predict(test_features)
    test_scores = fitted.model.predict_proba(test_features)[:, 1]
    tp, tn, fp, fn = confusion_matrix_values(split.test_targets, test_predictions)

    print("Final test metrics for a pre-specified logistic configuration")
    print("-" * 56)
    print(f"Accuracy:  {accuracy_score(split.test_targets, test_predictions):.4f}")
    print(f"Precision: {precision_score(split.test_targets, test_predictions):.4f}")
    print(f"Recall:    {recall_score(split.test_targets, test_predictions):.4f}")
    print(f"F1-score:  {f1_score(split.test_targets, test_predictions):.4f}")
    print(
        f"ROC-AUC:   "
        f"{roc_auc_score_from_scratch(split.test_targets, test_scores):.4f}"
    )
    print("-" * 56)
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print("ROC-AUC is computed from probabilities, not thresholded class labels.")


if __name__ == "__main__":
    main()
