import numpy as np
import pytest

from linear_to_neural.datasets import generate_xor_data
from linear_to_neural.metrics import balanced_accuracy_score
from linear_to_neural.model_selection import stratified_train_test_split
from linear_to_neural.models import MLPBinaryClassifierFromScratch
from linear_to_neural.preprocessing import StandardScalerFromScratch


def _linear_data():
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [-1.0, -1.0], [1.0, 1.0], [1.0, 2.0], [2.0, 1.0]]
    )
    targets = np.array([0, 0, 0, 1, 1, 1])
    return features, targets


def _small_model(**overrides):
    parameters = dict(
        hidden_units=4,
        activation="tanh",
        learning_rate=0.1,
        max_epochs=40,
        batch_size=4,
        l2_strength=0.0,
        shuffle=True,
        random_state=11,
    )
    parameters.update(overrides)
    return MLPBinaryClassifierFromScratch(**parameters)


def test_training_loss_decreases_and_model_learns_separable_data():
    features, targets = _linear_data()
    model = _small_model(max_epochs=100, batch_size=None).fit(features, targets)

    assert model.history_["train_loss"][-1] < model.history_["train_loss"][0]
    assert np.mean(model.predict(features) == targets) >= 0.95
    assert len(model.history_["train_loss"]) == 100
    assert model.history_["validation_loss"] == []


def test_seed_reproducibility_different_seeds_and_global_rng_isolation():
    features, targets = _linear_data()
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])

    first = _small_model(random_state=17).fit(features, targets)
    second = _small_model(random_state=17).fit(features, targets)
    different = _small_model(random_state=18).fit(features, targets)
    after = np.random.get_state()

    np.testing.assert_array_equal(first.weights_input_hidden_, second.weights_input_hidden_)
    assert not np.array_equal(first.weights_input_hidden_, different.weights_input_hidden_)
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_reset_fit_reproduces_same_parameters_and_history():
    features, targets = _linear_data()
    model = _small_model()
    model.fit(features, targets)
    first_weights = model.weights_input_hidden_.copy()
    first_history = tuple(model.history_["train_loss"])

    model.fit(features, targets)

    np.testing.assert_array_equal(model.weights_input_hidden_, first_weights)
    assert tuple(model.history_["train_loss"]) == first_history
    assert model.n_iter_ == model.max_epochs


def test_two_warm_start_fits_equal_one_continuous_fit():
    features, targets = _linear_data()
    warm = _small_model(max_epochs=5, warm_start=True).fit(features, targets)
    warm.fit(features, targets)
    continuous = _small_model(max_epochs=10, warm_start=True).fit(features, targets)

    for name in (
        "weights_input_hidden_",
        "bias_hidden_",
        "weights_hidden_output_",
        "bias_output_",
    ):
        np.testing.assert_allclose(getattr(warm, name), getattr(continuous, name))
    np.testing.assert_allclose(warm.decision_function(features), continuous.decision_function(features))
    np.testing.assert_allclose(warm.predict_proba(features), continuous.predict_proba(features))
    assert warm.history_ == continuous.history_
    assert warm.n_iter_ == continuous.n_iter_ == 10


def test_validation_targets_do_not_affect_parameters_and_only_monitor_history():
    features, targets = _linear_data()
    validation_features = features + 0.1
    first = _small_model().fit(
        features, targets, validation_data=(validation_features, targets)
    )
    second = _small_model().fit(
        features, targets, validation_data=(validation_features, 1 - targets)
    )

    for name in (
        "weights_input_hidden_",
        "bias_hidden_",
        "weights_hidden_output_",
        "bias_output_",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert len(first.history_["validation_loss"]) == first.max_epochs
    assert first.history_["validation_loss"] != second.history_["validation_loss"]


def test_last_partial_minibatch_uses_every_observation_once():
    features, targets = _linear_data()
    model = _small_model(max_epochs=1, batch_size=4, shuffle=False)
    seen = []
    original = model._loss_and_gradients

    def recording_loss_and_gradients(batch_features, batch_targets):
        seen.extend(tuple(row) for row in batch_features)
        return original(batch_features, batch_targets)

    model._loss_and_gradients = recording_loss_and_gradients
    model.fit(features, targets)

    assert len(seen) >= len(features)
    assert seen[: len(features)] == [tuple(row) for row in features]


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        (np.ones((3, 2)), np.array([0, 1, 2])),
        (np.ones((3, 2)), np.array([0.0, 1.0, 0.0])),
        (np.ones((3, 2)), np.array([True, False, True])),
        (np.ones((3, 2)), np.array([[0], [1], [0]])),
        (np.array([[1.0, np.nan], [0, 1], [1, 0]]), np.array([0, 1, 0])),
        (np.ones((0, 2)), np.array([], dtype=int)),
    ],
)
def test_invalid_training_data_is_rejected(features, targets):
    with pytest.raises(ValueError):
        _small_model().fit(features, targets)


def test_inference_before_fit_and_feature_mismatch_are_rejected():
    model = _small_model()
    for method in (
        model.decision_function,
        model.predict_proba,
        model.predict,
        model.hidden_representation,
    ):
        with pytest.raises(RuntimeError):
            method(np.ones((2, 2)))
    features, targets = _linear_data()
    model.fit(features, targets)
    with pytest.raises(ValueError):
        model.predict(np.ones((2, 3)))


def test_invalid_validation_data_is_rejected():
    features, targets = _linear_data()
    with pytest.raises(ValueError):
        _small_model().fit(features, targets, validation_data=(features,))
    with pytest.raises(ValueError):
        _small_model().fit(
            features, targets, validation_data=(np.ones((3, 3)), np.array([0, 1, 0]))
        )


def test_deterministic_raw_xor_scientific_smoke_exceeds_chance():
    features, targets = generate_xor_data(n_samples=400, random_state=101)
    split = stratified_train_test_split(features, targets, test_size=0.3, random_state=102)
    scaler = StandardScalerFromScratch().fit(split.train_features)
    model = MLPBinaryClassifierFromScratch(
        hidden_units=8,
        activation="tanh",
        learning_rate=0.05,
        max_epochs=1000,
        batch_size=32,
        l2_strength=1e-4,
        random_state=103,
    ).fit(scaler.transform(split.train_features), split.train_targets)
    predictions = model.predict(scaler.transform(split.test_features))
    assert balanced_accuracy_score(split.test_targets, predictions) > 0.8

