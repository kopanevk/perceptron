import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from linear_to_neural.datasets import generate_xor_data
from linear_to_neural.model_selection import stratified_train_test_split
from linear_to_neural.preprocessing import StandardScalerFromScratch
from linear_to_neural.torch_models import TorchMLPBinaryClassifier, TorchMLPNetwork


def _linear_data():
    features = np.array(
        [[-2.0, -1.0], [-1.0, -1.5], [-0.5, -0.2], [0.4, 0.7], [1.0, 1.2], [2.0, 1.0]]
    )
    return features, np.array([0, 0, 0, 1, 1, 1])


def _model(**overrides):
    parameters = dict(
        hidden_units=4,
        activation="tanh",
        learning_rate=0.1,
        max_epochs=30,
        batch_size=4,
        l2_strength=1e-4,
        shuffle=True,
        random_state=12,
    )
    parameters.update(overrides)
    return TorchMLPBinaryClassifier(**parameters)


def _parameter_arrays(model):
    return [parameter.detach().numpy().copy() for parameter in model.network_.parameters()]


def test_training_loss_decreases_and_fitted_state_is_complete():
    features, targets = _linear_data()
    model = _model(max_epochs=100).fit(features, targets)

    assert model.history_["train_loss"][-1] < model.history_["train_loss"][0]
    assert model.n_iter_ == 100
    assert len(model.history_["train_loss"]) == 100
    assert model.history_["validation_loss"] == []
    assert model.is_fitted_
    assert model.n_features_in_ == 2
    assert model.hidden_units_ == 4
    assert model.activation_ == "tanh"
    assert model.number_of_parameters_ == 17
    assert model.device_ == "cpu"
    assert model.dtype_ == "torch.float64"


def test_fixed_xor_smoke_is_well_above_chance():
    features, targets = generate_xor_data(n_samples=500, noise=0.0, random_state=8)
    split = stratified_train_test_split(features, targets, test_size=0.3, random_state=9)
    scaler = StandardScalerFromScratch()
    train = scaler.fit_transform(split.train_features)
    test = scaler.transform(split.test_features)
    model = _model(hidden_units=8, max_epochs=1000, batch_size=32, random_state=10)
    model.fit(train, split.train_targets)
    predictions = model.predict(test)
    recall_0 = np.mean(predictions[split.test_targets == 0] == 0)
    recall_1 = np.mean(predictions[split.test_targets == 1] == 1)
    assert (recall_0 + recall_1) / 2.0 > 0.80


def test_constructor_and_fit_preserve_global_numpy_and_torch_rng():
    np.random.seed(501)
    expected_numpy = np.random.random(8)
    np.random.seed(501)
    torch.manual_seed(502)
    expected_torch = torch.rand(8)
    torch.manual_seed(502)

    TorchMLPNetwork(2, 4, random_state=7)
    features, targets = _linear_data()
    _model().fit(features, targets)

    np.testing.assert_array_equal(np.random.random(8), expected_numpy)
    torch.testing.assert_close(torch.rand(8), expected_torch, rtol=0.0, atol=0.0)


def test_seed_reproducibility_different_seeds_and_reset():
    features, targets = _linear_data()
    first = _model(random_state=3).fit(features, targets)
    second = _model(random_state=3).fit(features, targets)
    different = _model(random_state=4).fit(features, targets)
    for left, right in zip(_parameter_arrays(first), _parameter_arrays(second)):
        np.testing.assert_array_equal(left, right)
    assert any(
        not np.array_equal(left, right)
        for left, right in zip(_parameter_arrays(first), _parameter_arrays(different))
    )

    before = _parameter_arrays(first)
    history = list(first.history_["train_loss"])
    first.fit(features, targets)
    for actual, expected in zip(_parameter_arrays(first), before):
        np.testing.assert_array_equal(actual, expected)
    assert first.history_["train_loss"] == history


def test_warm_start_matches_one_continuous_fit():
    features, targets = _linear_data()
    continued = _model(max_epochs=10, warm_start=True).fit(features, targets)
    continued.fit(features, targets)
    continuous = _model(max_epochs=20, warm_start=False).fit(features, targets)

    for left, right in zip(_parameter_arrays(continued), _parameter_arrays(continuous)):
        np.testing.assert_array_equal(left, right)
    assert continued.history_ == continuous.history_
    assert continued.n_iter_ == continuous.n_iter_ == 20


def test_validation_targets_do_not_change_parameters():
    features, targets = _linear_data()
    validation_features = features[:3]
    first = _model().fit(
        features, targets, validation_data=(validation_features, np.array([0, 0, 1]))
    )
    second = _model().fit(
        features, targets, validation_data=(validation_features, np.array([1, 1, 0]))
    )

    for left, right in zip(_parameter_arrays(first), _parameter_arrays(second)):
        np.testing.assert_array_equal(left, right)
    assert len(first.history_["validation_loss"]) == first.max_epochs
    assert first.history_["validation_loss"] != second.history_["validation_loss"]


def test_feature_mismatch_and_invalid_validation_data_are_rejected():
    features, targets = _linear_data()
    model = _model(max_epochs=1).fit(features, targets)
    with pytest.raises(ValueError):
        model.predict(np.ones((2, 3)))
    with pytest.raises(ValueError):
        _model(max_epochs=1).fit(
            features, targets, validation_data=(np.ones((2, 3)), np.array([0, 1]))
        )
    with pytest.raises(ValueError):
        _model(max_epochs=1).fit(features, targets, validation_data=(features,))


def test_warm_start_rejects_changed_architecture_and_feature_count():
    features, targets = _linear_data()
    model = _model(max_epochs=1, warm_start=True).fit(features, targets)
    model.hidden_units = 5
    with pytest.raises(ValueError):
        model.fit(features, targets)
    model.hidden_units = 4
    with pytest.raises(ValueError):
        model.fit(np.column_stack((features, np.ones(len(features)))), targets)


def test_last_partial_batch_and_full_batch_mode(monkeypatch):
    features, targets = _linear_data()
    original_step = torch.optim.SGD.step
    calls = []

    def recording_step(optimizer, *args, **kwargs):
        calls.append(1)
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.SGD, "step", recording_step)
    _model(max_epochs=2, batch_size=4, shuffle=False).fit(features, targets)
    assert len(calls) == 4
    calls.clear()
    _model(max_epochs=2, batch_size=None, shuffle=False).fit(features, targets)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"hidden_units": True}, TypeError),
        ({"max_epochs": 0}, ValueError),
        ({"batch_size": False}, TypeError),
        ({"learning_rate": np.inf}, ValueError),
        ({"l2_strength": -1.0}, ValueError),
        ({"activation": "sigmoid"}, ValueError),
        ({"shuffle": 1}, TypeError),
        ({"warm_start": 0}, TypeError),
        ({"random_state": True}, TypeError),
    ],
)
def test_invalid_hyperparameters(kwargs, error):
    with pytest.raises(error):
        TorchMLPBinaryClassifier(**kwargs)


@pytest.mark.parametrize(
    "features,targets",
    [
        (np.ones(3), np.array([0, 1, 0])),
        (np.empty((0, 2)), np.array([], dtype=int)),
        (np.array([[0.0, np.nan], [1.0, 2.0]]), np.array([0, 1])),
        (np.ones((2, 2)), np.array([-1, 1])),
        (np.ones((2, 2)), np.array([False, True])),
        (np.ones((2, 2)), np.array([0.0, 1.0])),
        (np.ones((2, 2)), np.array([[1, 0], [0, 1]])),
        (np.ones((2, 2)), np.array([1, 1])),
    ],
)
def test_invalid_training_data(features, targets):
    with pytest.raises(ValueError):
        _model(max_epochs=1).fit(features, targets)


def test_imports_work_outside_repository_without_pythonpath_override():
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from linear_to_neural.torch_models import TorchMLPNetwork, TorchMLPBinaryClassifier; print(TorchMLPNetwork.__name__, TorchMLPBinaryClassifier.__name__)",
        ],
        cwd=Path("/tmp"),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "TorchMLPNetwork TorchMLPBinaryClassifier" in result.stdout


def test_base_package_import_does_not_eagerly_import_torch():
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import linear_to_neural; print('torch' in sys.modules)",
        ],
        cwd=Path("/tmp"),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
