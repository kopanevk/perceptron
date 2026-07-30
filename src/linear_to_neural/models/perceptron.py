"""Classical binary perceptron with explicit reset and warm-start semantics."""

from numbers import Integral, Real

import numpy as np


class ClassicalPerceptronFromScratch:
    """Rosenblatt's online perceptron for public labels ``{0, 1}``.

    Internally labels are mapped to ``{-1, +1}``.  A score of exactly zero is
    classified as ``+1``.  Training updates an observation whenever
    ``signed_target * score <= 0``.
    """

    def __init__(
        self,
        learning_rate=1.0,
        max_epochs=100,
        shuffle=True,
        random_state=None,
        warm_start=False,
        early_stopping=True,
    ):
        if isinstance(learning_rate, (bool, np.bool_)) or not isinstance(
            learning_rate, Real
        ):
            raise TypeError("learning_rate must be a real number")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and greater than 0")
        if isinstance(max_epochs, (bool, np.bool_)) or not isinstance(
            max_epochs, Integral
        ):
            raise TypeError("max_epochs must be an integer")
        if max_epochs <= 0:
            raise ValueError("max_epochs must be greater than 0")
        for name, value in (
            ("shuffle", shuffle),
            ("warm_start", warm_start),
            ("early_stopping", early_stopping),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a bool")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
        ):
            raise TypeError("random_state must be None or an integer")

        self.learning_rate = float(learning_rate)
        self.max_epochs = int(max_epochs)
        self.shuffle = bool(shuffle)
        self.random_state = None if random_state is None else int(random_state)
        self.warm_start = bool(warm_start)
        self.early_stopping = bool(early_stopping)
        self.is_fitted_ = False
        self._rng = None

    @staticmethod
    def _validate_features(features):
        array = np.asarray(features)
        if array.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must not be empty")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("features must contain numeric values")
        try:
            float_array = np.array(array, dtype=float, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("features must be safely convertible to float") from error
        if not np.all(np.isfinite(float_array)):
            raise ValueError("features must contain only finite values")
        return float_array

    @staticmethod
    def _validate_targets(targets, n_samples):
        array = np.asarray(targets)
        if array.ndim != 1:
            raise ValueError("targets must be a one-dimensional array")
        if array.size != n_samples:
            raise ValueError("features and targets must have the same length")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("targets must contain numeric labels")
        if not np.all(np.isfinite(array)) or not np.all(np.isin(array, [0, 1])):
            raise ValueError("targets must contain only labels 0 and 1")
        if np.unique(array).size != 2:
            raise ValueError("targets must contain both classes 0 and 1")
        return np.array(array, dtype=int, copy=True)

    def _initialize_state(self, n_features):
        self.weights_ = np.zeros(n_features, dtype=float)
        self.bias_ = 0.0
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = n_features
        self.history_ = {"errors": []}
        self.n_iter_ = 0
        self.converged_ = False
        self._rng = np.random.default_rng(self.random_state)
        self.is_fitted_ = True

    def fit(self, features, targets):
        feature_array = self._validate_features(features)
        target_array = self._validate_targets(targets, len(feature_array))
        continuing = self.warm_start and self.is_fitted_
        if continuing:
            if feature_array.shape[1] != self.n_features_in_:
                raise ValueError(
                    "warm_start requires the same number of features as the first fit"
                )
        else:
            self._initialize_state(feature_array.shape[1])

        signed_targets = np.where(target_array == 0, -1.0, 1.0)
        self.converged_ = False
        for _ in range(self.max_epochs):
            indices = np.arange(len(feature_array))
            if self.shuffle:
                self._rng.shuffle(indices)
            errors = 0
            for index in indices:
                score = float(feature_array[index] @ self.weights_ + self.bias_)
                signed_target = signed_targets[index]
                if signed_target * score <= 0.0:
                    self.weights_ += (
                        self.learning_rate * signed_target * feature_array[index]
                    )
                    self.bias_ += self.learning_rate * signed_target
                    errors += 1
            self.history_["errors"].append(errors)
            self.n_iter_ += 1
            if errors == 0:
                self.converged_ = True
                if self.early_stopping:
                    break
        return self

    def _validate_prediction_features(self, features):
        if not self.is_fitted_:
            raise RuntimeError("model must be fit before prediction")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features has a different number of features than the fitted data"
            )
        return array

    def decision_function(self, features):
        feature_array = self._validate_prediction_features(features)
        return feature_array @ self.weights_ + self.bias_

    def predict(self, features):
        return (self.decision_function(features) >= 0.0).astype(int)

