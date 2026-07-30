import numpy as np

from ._base import _BaseBinaryLinearClassifier


class LogisticRegressionFromScratch(_BaseBinaryLinearClassifier):
    """Binary logistic regression trained with mini-batch gradient descent."""

    @staticmethod
    def _sigmoid(scores):
        clipped = np.clip(scores, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _loss_from_scores(self, targets, scores):
        return np.mean(np.logaddexp(0.0, scores) - targets * scores)

    def _data_gradient(self, features, targets):
        probabilities = self._sigmoid(self._compute_scores(features))
        errors = probabilities - targets
        gradient_weights = features.T @ errors / len(targets)
        gradient_bias = np.mean(errors)
        return gradient_weights, gradient_bias

    def predict_proba(self, features):
        scores = self.decision_function(features)
        probability_class_1 = self._sigmoid(scores)
        return np.column_stack((1.0 - probability_class_1, probability_class_1))

    def predict(self, features):
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(int)
