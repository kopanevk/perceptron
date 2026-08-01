"""Reproducible experiment entry points for the linear-classifier project."""

EXPERIMENT_MODULES = (
    "experiments.analyze_momentum",
    "experiments.compare_feature_mappings",
    "experiments.compare_learning_rates",
    "experiments.compare_losses_and_regularization",
    "experiments.compare_manual_and_learned_representations",
    "experiments.compare_numpy_and_pytorch_mlp",
    "experiments.evaluate_real_breast_cancer",
    "experiments.evaluate_roc_auc",
    "experiments.evaluate_synthetic_datasets",
    "experiments.run_linear_benchmark",
    "experiments.tune_with_cross_validation",
)

__all__ = ["EXPERIMENT_MODULES"]
