import numpy as np

from ._base import _BaseBinaryLinearClassifier


class LinearHingeClassifierFromScratch(_BaseBinaryLinearClassifier):
    """Binary linear classifier optimized with the hinge objective."""

    @staticmethod
    def _encode_targets(targets):
        return np.where(np.asarray(targets) == 0, -1.0, 1.0)

    def _loss_from_scores(self, targets, scores):
        signed_targets = self._encode_targets(targets)
        return np.mean(np.maximum(0.0, 1.0 - signed_targets * scores))

    def _data_gradient(self, features, targets):
        signed_targets = self._encode_targets(targets)
        scores = self._compute_scores(features)
        active = signed_targets * scores < 1.0
        if not np.any(active):
            return np.zeros_like(self.weights_), 0.0

        gradient_weights = (
            -(features[active].T @ signed_targets[active]) / len(targets)
        )
        gradient_bias = -np.sum(signed_targets[active]) / len(targets)
        return gradient_weights, gradient_bias

    def predict(self, features):
        return (self.decision_function(features) >= 0.0).astype(int)
