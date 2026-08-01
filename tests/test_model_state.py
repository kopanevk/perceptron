import numpy as np
import pytest

from linear_to_neural.datasets import (
    generate_circle_data,
    generate_gaussian_data,
    generate_xor_data,
)
from linear_to_neural.models import LogisticRegressionFromScratch


def _dataset():
    features = np.array(
        [[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]], dtype=float
    )
    targets = np.array([0, 0, 0, 1, 1, 1])
    return features, targets


def _global_rng_state():
    state = np.random.get_state()
    return state[0], state[1].copy(), state[2], state[3], state[4]


def _assert_global_rng_state_equal(first, second):
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert first[2:] == second[2:]


def test_repeat_fit_without_warm_start_reproduces_parameters():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(
        epochs=4, batch_size=2, momentum=0.8, random_state=9
    )
    model.fit(features, targets)
    first_weights = model.weights_.copy()
    first_bias = model.bias_

    model.fit(features, targets)

    np.testing.assert_array_equal(model.weights_, first_weights)
    assert model.bias_ == first_bias


def test_repeat_fit_without_warm_start_replaces_history():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=3, random_state=9)

    model.fit(features, targets)
    model.fit(features, targets)

    assert len(model.history_["train_loss"]) == 3
    assert model.history_["validation_loss"] == []


def test_repeat_fit_without_warm_start_resets_momentum_state():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(
        epochs=3, batch_size=2, momentum=0.8, random_state=9
    )
    model.fit(features, targets)
    first_velocity = model._weight_velocity_.copy()

    model.fit(features, targets)

    np.testing.assert_array_equal(model._weight_velocity_, first_velocity)


def test_warm_start_continues_weights_and_history():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(
        epochs=2, batch_size=2, momentum=0.8, random_state=9, warm_start=True
    )
    model.fit(features, targets)
    first_weights = model.weights_.copy()
    first_velocity = model._weight_velocity_.copy()

    model.fit(features, targets)

    assert not np.array_equal(model.weights_, first_weights)
    assert len(model.history_["train_loss"]) == 4
    assert not np.array_equal(model._weight_velocity_, first_velocity)


def test_warm_start_rejects_feature_count_mismatch():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(
        epochs=1, random_state=9, warm_start=True
    ).fit(features, targets)

    with pytest.raises(ValueError, match="features"):
        model.fit(np.column_stack((features, features)), targets)


def test_validation_history_has_one_value_per_epoch_only_when_provided():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=3, random_state=9)

    model.fit(features, targets, validation_data=(features, targets))

    assert len(model.history_["train_loss"]) == 3
    assert len(model.history_["validation_loss"]) == 3


def test_model_constructor_does_not_change_global_numpy_rng():
    before = _global_rng_state()

    LogisticRegressionFromScratch(random_state=123)

    _assert_global_rng_state_equal(before, _global_rng_state())


def test_model_fit_does_not_change_global_numpy_rng():
    features, targets = _dataset()
    before = _global_rng_state()

    LogisticRegressionFromScratch(epochs=3, random_state=123).fit(
        features, targets
    )

    _assert_global_rng_state_equal(before, _global_rng_state())


@pytest.mark.parametrize(
    "generator",
    [generate_gaussian_data, generate_xor_data, generate_circle_data],
)
def test_synthetic_generator_does_not_change_global_numpy_rng(generator):
    before = _global_rng_state()

    generator(n_samples=20, random_state=123)

    _assert_global_rng_state_equal(before, _global_rng_state())


def test_same_seed_is_reproducible_and_different_seed_changes_result():
    features, targets = _dataset()
    first = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )
    second = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )
    different = LogisticRegressionFromScratch(epochs=2, random_state=4).fit(
        features, targets
    )

    np.testing.assert_array_equal(first.weights_, second.weights_)
    assert not np.array_equal(first.weights_, different.weights_)


def test_independent_model_call_order_does_not_change_results():
    features, targets = _dataset()
    first_seed_1 = LogisticRegressionFromScratch(epochs=2, random_state=1).fit(
        features, targets
    )
    first_seed_2 = LogisticRegressionFromScratch(epochs=2, random_state=2).fit(
        features, targets
    )
    second_seed_2 = LogisticRegressionFromScratch(epochs=2, random_state=2).fit(
        features, targets
    )
    second_seed_1 = LogisticRegressionFromScratch(epochs=2, random_state=1).fit(
        features, targets
    )

    np.testing.assert_array_equal(first_seed_1.weights_, second_seed_1.weights_)
    np.testing.assert_array_equal(first_seed_2.weights_, second_seed_2.weights_)


def test_warm_start_continues_rng_and_optimizer_like_one_long_fit():
    features, targets = _dataset()
    warm = LogisticRegressionFromScratch(
        epochs=2,
        batch_size=2,
        momentum=0.8,
        random_state=17,
        warm_start=True,
    )
    warm.fit(features, targets)
    warm.fit(features, targets)
    uninterrupted = LogisticRegressionFromScratch(
        epochs=4,
        batch_size=2,
        momentum=0.8,
        random_state=17,
    ).fit(features, targets)

    np.testing.assert_array_equal(warm.weights_, uninterrupted.weights_)
    assert warm.bias_ == uninterrupted.bias_
    np.testing.assert_array_equal(
        warm._weight_velocity_, uninterrupted._weight_velocity_
    )
    assert warm._bias_velocity_ == uninterrupted._bias_velocity_
    assert warm.history_ == uninterrupted.history_
