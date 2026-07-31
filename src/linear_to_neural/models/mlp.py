"""A transparent one-hidden-layer NumPy MLP for binary classification."""

from numbers import Integral, Real

import numpy as np


class MLPBinaryClassifierFromScratch:
    """Binary MLP trained by manually implemented mini-batch backpropagation."""

    def __init__(
        self,
        hidden_units=16,
        activation="tanh",
        learning_rate=0.05,
        max_epochs=2000,
        batch_size=32,
        l2_strength=0.0,
        shuffle=True,
        random_state=None,
        warm_start=False,
    ):
        self.hidden_units = self._positive_integer("hidden_units", hidden_units)
        self.max_epochs = self._positive_integer("max_epochs", max_epochs)
        if batch_size is None:
            self.batch_size = None
        else:
            self.batch_size = self._positive_integer("batch_size", batch_size)
        self.learning_rate = self._positive_real("learning_rate", learning_rate)
        self.l2_strength = self._nonnegative_real("l2_strength", l2_strength)
        if activation not in ("tanh", "relu"):
            raise ValueError("activation must be 'tanh' or 'relu'")
        self.activation = activation
        if not isinstance(shuffle, (bool, np.bool_)):
            raise TypeError("shuffle must be a bool")
        if not isinstance(warm_start, (bool, np.bool_)):
            raise TypeError("warm_start must be a bool")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
        ):
            raise TypeError("random_state must be None or an integer")
        self.shuffle = bool(shuffle)
        self.random_state = None if random_state is None else int(random_state)
        self.warm_start = bool(warm_start)
        self.is_fitted_ = False
        self._rng = None

    @staticmethod
    def _positive_integer(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be greater than 0")
        return int(value)

    @staticmethod
    def _positive_real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and greater than 0")
        return float(value)

    @staticmethod
    def _nonnegative_real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return float(value)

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
            float_array = np.array(array, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("features must be safely convertible to float64") from error
        if not np.all(np.isfinite(float_array)):
            raise ValueError("features must contain only finite values")
        return float_array

    @staticmethod
    def _validate_targets(targets, n_samples, *, require_both):
        array = np.asarray(targets)
        if array.ndim != 1:
            raise ValueError("targets must be a one-dimensional array")
        if array.size != n_samples or array.size == 0:
            raise ValueError("features and targets must have the same non-zero length")
        if np.issubdtype(array.dtype, np.bool_) or not np.issubdtype(
            array.dtype, np.integer
        ):
            raise ValueError("targets must contain integer labels 0 and 1")
        if not np.all(np.isin(array, [0, 1])):
            raise ValueError("targets must contain only labels 0 and 1")
        if require_both and np.unique(array).size != 2:
            raise ValueError("training targets must contain both classes 0 and 1")
        return np.array(array, dtype=np.float64, copy=True)

    @classmethod
    def _validate_training_data(cls, features, targets, *, require_both=True):
        feature_array = cls._validate_features(features)
        target_array = cls._validate_targets(
            targets, len(feature_array), require_both=require_both
        )
        return feature_array, target_array

    @classmethod
    def _validate_validation_data(cls, validation_data, n_features):
        if validation_data is None:
            return None
        if not isinstance(validation_data, tuple) or len(validation_data) != 2:
            raise ValueError(
                "validation_data must be None or a tuple of (features, targets)"
            )
        features, targets = cls._validate_training_data(
            validation_data[0], validation_data[1], require_both=False
        )
        if features.shape[1] != n_features:
            raise ValueError(
                "validation features must match the training feature count"
            )
        return features, targets

    @staticmethod
    def _stable_sigmoid(logits):
        values = np.asarray(logits, dtype=np.float64)
        result = np.empty_like(values)
        positive = values >= 0.0
        result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
        exponent = np.exp(values[~positive])
        result[~positive] = exponent / (1.0 + exponent)
        return result

    @staticmethod
    def _binary_cross_entropy_from_logits(targets, logits):
        target_array = np.asarray(targets, dtype=np.float64)
        logit_array = np.asarray(logits, dtype=np.float64)
        return float(np.mean(np.logaddexp(0.0, logit_array) - target_array * logit_array))

    def _initialize_parameters(self, n_features):
        self._rng = np.random.default_rng(self.random_state)
        if self.activation == "tanh":
            hidden_limit = np.sqrt(6.0 / (n_features + self.hidden_units))
            self.weights_input_hidden_ = self._rng.uniform(
                -hidden_limit, hidden_limit, size=(n_features, self.hidden_units)
            )
        else:
            hidden_scale = np.sqrt(2.0 / n_features)
            self.weights_input_hidden_ = self._rng.normal(
                0.0, hidden_scale, size=(n_features, self.hidden_units)
            )
        self.bias_hidden_ = np.zeros(self.hidden_units, dtype=np.float64)
        output_limit = np.sqrt(6.0 / (self.hidden_units + 1))
        self.weights_hidden_output_ = self._rng.uniform(
            -output_limit, output_limit, size=(self.hidden_units, 1)
        )
        self.bias_output_ = np.zeros(1, dtype=np.float64)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = int(n_features)
        self.hidden_units_ = self.hidden_units
        self.activation_ = self.activation
        self.number_of_parameters_ = (
            n_features * self.hidden_units
            + self.hidden_units
            + self.hidden_units
            + 1
        )
        self.history_ = {"train_loss": [], "validation_loss": []}
        self.n_iter_ = 0
        self.is_fitted_ = True

    def _activation(self, values):
        if self.activation == "tanh":
            return np.tanh(values)
        return np.maximum(values, 0.0)

    def _forward_with_cache(self, features):
        hidden_pre_activation = (
            features @ self.weights_input_hidden_ + self.bias_hidden_
        )
        hidden_activation = self._activation(hidden_pre_activation)
        logits = (
            hidden_activation @ self.weights_hidden_output_ + self.bias_output_
        ).reshape(-1)
        probabilities = self._stable_sigmoid(logits)
        return logits, {
            "features": features,
            "hidden_pre_activation": hidden_pre_activation,
            "hidden_activation": hidden_activation,
            "logits": logits,
            "probabilities": probabilities,
        }

    def _objective(self, features, targets):
        logits, _ = self._forward_with_cache(features)
        data_loss = self._binary_cross_entropy_from_logits(targets, logits)
        penalty = 0.5 * self.l2_strength * (
            np.sum(self.weights_input_hidden_**2)
            + np.sum(self.weights_hidden_output_**2)
        )
        return float(data_loss + penalty)

    def _loss_and_gradients(self, features, targets):
        logits, cache = self._forward_with_cache(features)
        sample_count = len(features)
        output_gradient = (cache["probabilities"] - targets) / sample_count
        weights_hidden_output_gradient = (
            cache["hidden_activation"].T @ output_gradient[:, None]
            + self.l2_strength * self.weights_hidden_output_
        )
        bias_output_gradient = np.array([np.sum(output_gradient)])
        hidden_activation_gradient = (
            output_gradient[:, None] @ self.weights_hidden_output_.T
        )
        if self.activation == "tanh":
            hidden_pre_activation_gradient = hidden_activation_gradient * (
                1.0 - cache["hidden_activation"] ** 2
            )
        else:
            hidden_pre_activation_gradient = hidden_activation_gradient * (
                cache["hidden_pre_activation"] > 0.0
            )
        weights_input_hidden_gradient = (
            features.T @ hidden_pre_activation_gradient
            + self.l2_strength * self.weights_input_hidden_
        )
        bias_hidden_gradient = np.sum(hidden_pre_activation_gradient, axis=0)
        gradients = {
            "weights_input_hidden": weights_input_hidden_gradient,
            "bias_hidden": bias_hidden_gradient,
            "weights_hidden_output": weights_hidden_output_gradient,
            "bias_output": bias_output_gradient,
        }
        if gradients["weights_input_hidden"].shape != self.weights_input_hidden_.shape:
            raise RuntimeError("invalid input-hidden gradient shape")
        if gradients["bias_hidden"].shape != self.bias_hidden_.shape:
            raise RuntimeError("invalid hidden-bias gradient shape")
        if gradients["weights_hidden_output"].shape != self.weights_hidden_output_.shape:
            raise RuntimeError("invalid hidden-output gradient shape")
        if gradients["bias_output"].shape != self.bias_output_.shape:
            raise RuntimeError("invalid output-bias gradient shape")
        return self._objective(features, targets), gradients

    def _apply_gradients(self, gradients):
        self.weights_input_hidden_ -= (
            self.learning_rate * gradients["weights_input_hidden"]
        )
        self.bias_hidden_ -= self.learning_rate * gradients["bias_hidden"]
        self.weights_hidden_output_ -= (
            self.learning_rate * gradients["weights_hidden_output"]
        )
        self.bias_output_ -= self.learning_rate * gradients["bias_output"]

    def fit(self, features, targets, *, validation_data=None):
        feature_array, target_array = self._validate_training_data(features, targets)
        validation = self._validate_validation_data(
            validation_data, feature_array.shape[1]
        )
        continuing = self.warm_start and self.is_fitted_
        if continuing:
            if feature_array.shape[1] != self.n_features_in_:
                raise ValueError(
                    "warm_start requires the original number of input features"
                )
            if (
                self.hidden_units != self.hidden_units_
                or self.activation != self.activation_
            ):
                raise ValueError("warm_start requires an unchanged architecture")
        else:
            self._initialize_parameters(feature_array.shape[1])

        sample_count = len(feature_array)
        effective_batch_size = (
            sample_count if self.batch_size is None else self.batch_size
        )
        for _ in range(self.max_epochs):
            indices = np.arange(sample_count)
            if self.shuffle:
                self._rng.shuffle(indices)
            for start in range(0, sample_count, effective_batch_size):
                batch_indices = indices[start : start + effective_batch_size]
                _, gradients = self._loss_and_gradients(
                    feature_array[batch_indices], target_array[batch_indices]
                )
                self._apply_gradients(gradients)
            self.history_["train_loss"].append(
                self._objective(feature_array, target_array)
            )
            if validation is not None:
                validation_features, validation_targets = validation
                self.history_["validation_loss"].append(
                    self._objective(validation_features, validation_targets)
                )
            self.n_iter_ += 1
        return self

    def _validate_prediction_features(self, features):
        if not self.is_fitted_:
            raise RuntimeError("model must be fit before inference")
        array = self._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features has a different number of features than the fitted data"
            )
        return array

    def hidden_representation(self, features):
        feature_array = self._validate_prediction_features(features)
        hidden_pre_activation = (
            feature_array @ self.weights_input_hidden_ + self.bias_hidden_
        )
        return self._activation(hidden_pre_activation)

    def decision_function(self, features):
        feature_array = self._validate_prediction_features(features)
        logits, _ = self._forward_with_cache(feature_array)
        return logits

    def predict_proba(self, features):
        probability_class_1 = self._stable_sigmoid(self.decision_function(features))
        return np.column_stack((1.0 - probability_class_1, probability_class_1))

    def predict(self, features):
        return (self.decision_function(features) >= 0.0).astype(int)

