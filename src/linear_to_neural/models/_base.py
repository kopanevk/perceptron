from numbers import Integral, Real

import numpy as np


def _validate_binary_targets(targets, n_samples, *, require_both=True):
    """Return finite numeric binary labels as an independent integer array."""
    array = np.asarray(targets)
    if array.ndim != 1:
        raise ValueError("targets must be a one-dimensional array")
    if array.size == 0:
        raise ValueError("targets must not be empty")
    if array.size != n_samples:
        raise ValueError("features and targets must have the same length")
    if np.issubdtype(array.dtype, np.bool_) or not np.issubdtype(
        array.dtype, np.number
    ):
        raise ValueError("targets must contain numeric labels 0 and 1")
    if not np.all(np.isfinite(array)):
        raise ValueError("targets must contain only finite values")
    if not np.all(np.isin(array, [0, 1])):
        raise ValueError("targets must contain only labels 0 and 1")
    if require_both and np.unique(array).size != 2:
        raise ValueError("training targets must contain both classes 0 and 1")
    return np.array(array, dtype=int, copy=True)


class _BaseBinaryLinearClassifier:
    """Shared training mechanics for binary linear classifiers."""

    def __init__(
        self,
        learning_rate=0.1,
        epochs=100,
        batch_size=32,
        l2_strength=0.0,
        momentum=0.0,
        random_state=None,
        warm_start=False,
    ):
        self.learning_rate = self._validate_positive_real(
            "learning_rate", learning_rate
        )
        self.epochs = self._validate_positive_integer("epochs", epochs)
        self.batch_size = self._validate_positive_integer("batch_size", batch_size)
        self.l2_strength = self._validate_nonnegative_real(
            "l2_strength", l2_strength
        )
        self.momentum = self._validate_momentum(momentum)
        self.random_state = self._validate_random_state(random_state)
        if not isinstance(warm_start, bool):
            raise TypeError("warm_start must be a bool")
        self.warm_start = warm_start
        self.is_fitted_ = False
        self._rng = None

    @staticmethod
    def _validate_positive_real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and greater than 0")
        return float(value)

    @staticmethod
    def _validate_nonnegative_real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return float(value)

    @staticmethod
    def _validate_positive_integer(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be greater than 0")
        return int(value)

    @classmethod
    def _validate_momentum(cls, value):
        value = cls._validate_nonnegative_real("momentum", value)
        if value >= 1:
            raise ValueError("momentum must be less than 1")
        return value

    @staticmethod
    def _validate_random_state(value):
        if value is None:
            return None
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError("random_state must be None or an integer")
        return int(value)

    @staticmethod
    def _validate_features(features):
        array = np.asarray(features)
        if array.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        if array.shape[0] == 0:
            raise ValueError("features must contain at least one sample")
        if array.shape[1] == 0:
            raise ValueError("features must contain at least one feature")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("features must contain numeric values")
        try:
            float_array = np.array(array, dtype=float, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("features must be safely convertible to floating dtype") from error
        if not np.all(np.isfinite(float_array)):
            raise ValueError("features must contain only finite values")
        return float_array

    @staticmethod
    def _validate_targets(targets, n_samples):
        return _validate_binary_targets(targets, n_samples)

    @classmethod
    def _validate_training_data(cls, features, targets):
        feature_array = cls._validate_features(features)
        target_array = cls._validate_targets(targets, len(feature_array))
        return feature_array, target_array

    @classmethod
    def _validate_validation_data(cls, validation_data, n_features):
        if validation_data is None:
            return None
        if not isinstance(validation_data, tuple) or len(validation_data) != 2:
            raise ValueError(
                "validation_data must be None or a tuple of "
                "(validation_features, validation_targets)"
            )
        features, targets = cls._validate_training_data(*validation_data)
        if features.shape[1] != n_features:
            raise ValueError(
                "validation features must have the same number of features as train"
            )
        return features, targets

    def _initialize_state(self, n_features):
        self._rng = np.random.default_rng(self.random_state)
        self.weights_ = self._rng.normal(0.0, 0.01, size=n_features)
        self.bias_ = 0.0
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = n_features
        self.history_ = {"train_loss": [], "validation_loss": []}
        self._weight_velocity_ = np.zeros(n_features, dtype=float)
        self._bias_velocity_ = 0.0
        self.is_fitted_ = True

    def _check_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("model must be fit before prediction")

    def _validate_prediction_features(self, features):
        self._check_fitted()
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features has a different number of features than the fitted data"
            )
        return array

    def _compute_scores(self, features):
        return features @ self.weights_ + self.bias_

    def decision_function(self, features):
        feature_array = self._validate_prediction_features(features)
        return self._compute_scores(feature_array)

    def _loss_from_scores(self, targets, scores):
        raise NotImplementedError

    def _data_gradient(self, features, targets):
        raise NotImplementedError

    def _objective(self, features, targets):
        scores = self._compute_scores(features)
        data_loss = self._loss_from_scores(targets, scores)
        penalty = self.l2_strength * np.sum(self.weights_**2) / 2.0
        return float(data_loss + penalty)

    def _gradient(self, features, targets):
        gradient_weights, gradient_bias = self._data_gradient(features, targets)
        gradient_weights = gradient_weights + self.l2_strength * self.weights_
        return gradient_weights, float(gradient_bias)

    def fit(self, features, targets, *, validation_data=None):
        feature_array, target_array = self._validate_training_data(features, targets)
        validation = self._validate_validation_data(
            validation_data, feature_array.shape[1]
        )

        continuing = self.warm_start and self.is_fitted_
        if continuing:
            if feature_array.shape[1] != self.n_features_in_:
                raise ValueError(
                    "warm_start requires the same number of features as the first fit"
                )
        else:
            self._initialize_state(feature_array.shape[1])

        for _ in range(self.epochs):
            permutation = self._rng.permutation(len(feature_array))
            shuffled_features = feature_array[permutation]
            shuffled_targets = target_array[permutation]

            for start in range(0, len(feature_array), self.batch_size):
                batch_features = shuffled_features[start : start + self.batch_size]
                batch_targets = shuffled_targets[start : start + self.batch_size]
                gradient_weights, gradient_bias = self._gradient(
                    batch_features, batch_targets
                )

                self._weight_velocity_ = (
                    self.momentum * self._weight_velocity_ + gradient_weights
                )
                self._bias_velocity_ = (
                    self.momentum * self._bias_velocity_ + gradient_bias
                )
                self.weights_ -= self.learning_rate * self._weight_velocity_
                self.bias_ -= self.learning_rate * self._bias_velocity_

            self.history_["train_loss"].append(
                self._objective(feature_array, target_array)
            )
            if validation is not None:
                validation_features, validation_targets = validation
                self.history_["validation_loss"].append(
                    self._objective(validation_features, validation_targets)
                )

        return self
