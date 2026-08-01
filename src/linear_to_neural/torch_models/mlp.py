"""CPU float64 PyTorch reference for the one-hidden-layer NumPy MLP."""

from numbers import Integral

import numpy as np

try:
    import torch
except ImportError as error:
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error

from ..models import MLPBinaryClassifierFromScratch


class TorchMLPNetwork(torch.nn.Module):
    """Exactly one affine hidden layer, activation, and affine logit output."""

    def __init__(
        self,
        n_features,
        hidden_units=16,
        *,
        activation="tanh",
        random_state=None,
    ):
        super().__init__()
        n_features = MLPBinaryClassifierFromScratch._positive_integer(
            "n_features", n_features
        )
        hidden_units = MLPBinaryClassifierFromScratch._positive_integer(
            "hidden_units", hidden_units
        )
        if activation not in ("tanh", "relu"):
            raise ValueError("activation must be 'tanh' or 'relu'")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
        ):
            raise TypeError("random_state must be None or an integer")

        self.n_features = n_features
        self.hidden_units = hidden_units
        self.activation = activation
        self.random_state = None if random_state is None else int(random_state)

        # nn.Linear initializes eagerly with the global generator. fork_rng restores
        # that state; the documented initialization below uses only a local generator.
        with torch.random.fork_rng(devices=[]):
            self.input_hidden = torch.nn.Linear(
                n_features,
                hidden_units,
                bias=True,
                dtype=torch.float64,
                device="cpu",
            )
            self.hidden_output = torch.nn.Linear(
                hidden_units,
                1,
                bias=True,
                dtype=torch.float64,
                device="cpu",
            )
            self._reset_parameters()

    def _reset_parameters(self):
        generator = torch.Generator(device="cpu")
        if self.random_state is None:
            generator.seed()
        else:
            generator.manual_seed(self.random_state)
        with torch.no_grad():
            if self.activation == "tanh":
                torch.nn.init.xavier_uniform_(
                    self.input_hidden.weight, generator=generator
                )
            else:
                torch.nn.init.kaiming_normal_(
                    self.input_hidden.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                    generator=generator,
                )
            torch.nn.init.zeros_(self.input_hidden.bias)
            torch.nn.init.xavier_uniform_(
                self.hidden_output.weight, generator=generator
            )
            torch.nn.init.zeros_(self.hidden_output.bias)

    def _activate(self, values):
        if self.activation == "tanh":
            return torch.tanh(values)
        return torch.relu(values)

    def hidden_representation(self, features):
        return self._activate(self.input_hidden(features))

    def forward(self, features):
        return self.hidden_output(self.hidden_representation(features)).squeeze(-1)


def torch_binary_objective(network, logits, targets, l2_strength):
    """Mean BCE-with-logits plus the NumPy model's weights-only L2 penalty."""
    data_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="mean"
    )
    penalty = 0.5 * l2_strength * (
        torch.sum(network.input_hidden.weight.square())
        + torch.sum(network.hidden_output.weight.square())
    )
    return data_loss + penalty


class TorchMLPBinaryClassifier:
    """Small sklearn-like training wrapper around :class:`TorchMLPNetwork`."""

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
        validator = MLPBinaryClassifierFromScratch
        self.hidden_units = validator._positive_integer("hidden_units", hidden_units)
        self.max_epochs = validator._positive_integer("max_epochs", max_epochs)
        self.batch_size = (
            None
            if batch_size is None
            else validator._positive_integer("batch_size", batch_size)
        )
        self.learning_rate = validator._positive_real(
            "learning_rate", learning_rate
        )
        self.l2_strength = validator._nonnegative_real(
            "l2_strength", l2_strength
        )
        if activation not in ("tanh", "relu"):
            raise ValueError("activation must be 'tanh' or 'relu'")
        if not isinstance(shuffle, (bool, np.bool_)):
            raise TypeError("shuffle must be a bool")
        if not isinstance(warm_start, (bool, np.bool_)):
            raise TypeError("warm_start must be a bool")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
        ):
            raise TypeError("random_state must be None or an integer")
        self.activation = activation
        self.shuffle = bool(shuffle)
        self.random_state = None if random_state is None else int(random_state)
        self.warm_start = bool(warm_start)
        self.is_fitted_ = False
        self._batch_generator = None
        self._pending_initial_parameter_state = None

    def _set_initial_parameter_state(self, state):
        required = {
            "weights_input_hidden",
            "bias_hidden",
            "weights_hidden_output",
            "bias_output",
        }
        if set(state) != required:
            raise ValueError("initial parameter state has invalid keys")
        copied = {}
        for name, value in state.items():
            array = np.array(value, dtype=np.float64, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError("initial parameter state must be finite")
            copied[name] = array
        self._pending_initial_parameter_state = copied
        return self

    def _initialize(self, n_features):
        self.network_ = TorchMLPNetwork(
            n_features,
            self.hidden_units,
            activation=self.activation,
            random_state=self.random_state,
        )
        if self._pending_initial_parameter_state is not None:
            from .parity import copy_numpy_state_to_torch

            copy_numpy_state_to_torch(
                self._pending_initial_parameter_state, self.network_
            )
        self._batch_generator = torch.Generator(device="cpu")
        if self.random_state is None:
            self._batch_generator.seed()
        else:
            self._batch_generator.manual_seed(self.random_state)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = int(n_features)
        self.hidden_units_ = self.hidden_units
        self.activation_ = self.activation
        self.history_ = {"train_loss": [], "validation_loss": []}
        self.n_iter_ = 0
        self.number_of_parameters_ = sum(
            parameter.numel() for parameter in self.network_.parameters()
        )
        self.device_ = "cpu"
        self.dtype_ = "torch.float64"
        self.is_fitted_ = True

    @staticmethod
    def _as_feature_tensor(features):
        return torch.as_tensor(features, dtype=torch.float64, device="cpu")

    @staticmethod
    def _as_target_tensor(targets):
        return torch.as_tensor(targets, dtype=torch.float64, device="cpu")

    def _full_objective(self, features, targets):
        self.network_.eval()
        with torch.no_grad():
            logits = self.network_(features)
            return float(
                torch_binary_objective(
                    self.network_, logits, targets, self.l2_strength
                ).item()
            )

    def fit(self, features, targets, *, validation_data=None):
        validator = MLPBinaryClassifierFromScratch
        feature_array, target_array = validator._validate_training_data(
            features, targets
        )
        validation = validator._validate_validation_data(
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
            self._initialize(feature_array.shape[1])

        feature_tensor = self._as_feature_tensor(feature_array)
        target_tensor = self._as_target_tensor(target_array)
        validation_tensors = None
        if validation is not None:
            validation_tensors = (
                self._as_feature_tensor(validation[0]),
                self._as_target_tensor(validation[1]),
            )
        optimizer = torch.optim.SGD(
            self.network_.parameters(),
            lr=self.learning_rate,
            momentum=0.0,
            dampening=0.0,
            nesterov=False,
        )
        sample_count = len(feature_array)
        effective_batch_size = (
            sample_count if self.batch_size is None else self.batch_size
        )
        for _ in range(self.max_epochs):
            if self.shuffle:
                indices = torch.randperm(
                    sample_count, generator=self._batch_generator, device="cpu"
                )
            else:
                indices = torch.arange(sample_count, device="cpu")
            self.network_.train()
            for start in range(0, sample_count, effective_batch_size):
                batch_indices = indices[start : start + effective_batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = self.network_(feature_tensor[batch_indices])
                loss = torch_binary_objective(
                    self.network_,
                    logits,
                    target_tensor[batch_indices],
                    self.l2_strength,
                )
                loss.backward()
                optimizer.step()
            self.history_["train_loss"].append(
                self._full_objective(feature_tensor, target_tensor)
            )
            if validation_tensors is not None:
                self.history_["validation_loss"].append(
                    self._full_objective(*validation_tensors)
                )
            self.n_iter_ += 1
        return self

    def _validate_prediction_features(self, features):
        if not self.is_fitted_:
            raise RuntimeError("model must be fit before inference")
        array = MLPBinaryClassifierFromScratch._validate_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features has a different number of features than the fitted data"
            )
        return array

    def decision_function(self, features):
        feature_array = self._validate_prediction_features(features)
        self.network_.eval()
        with torch.no_grad():
            return self.network_(self._as_feature_tensor(feature_array)).cpu().numpy().copy()

    def predict_proba(self, features):
        logits = self.decision_function(features)
        probabilities = torch.sigmoid(
            torch.as_tensor(logits, dtype=torch.float64, device="cpu")
        ).numpy()
        return np.column_stack((1.0 - probabilities, probabilities))

    def predict(self, features):
        return (self.decision_function(features) >= 0.0).astype(int)

    def hidden_representation(self, features):
        feature_array = self._validate_prediction_features(features)
        self.network_.eval()
        with torch.no_grad():
            return (
                self.network_
                .hidden_representation(self._as_feature_tensor(feature_array))
                .cpu()
                .numpy()
                .copy()
            )
