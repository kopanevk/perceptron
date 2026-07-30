import numpy as np
import pytest

from linear_to_neural.models import LinearHingeClassifierFromScratch


EPSILON = 1e-6


def _dataset():
    features = np.array(
        [[-2.0, -1.0], [-1.0, -0.5], [1.0, 0.5], [2.0, 1.0]]
    )
    targets = np.array([0, 0, 1, 1])
    return features, targets


def _set_fitted_parameters(model, weights, bias):
    model.weights_ = np.asarray(weights, dtype=float).copy()
    model.bias_ = float(bias)
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = model.weights_.size
    model.is_fitted_ = True


def test_hinge_fit_returns_self_and_accepts_public_binary_labels():
    features, targets = _dataset()
    model = LinearHingeClassifierFromScratch(epochs=2, random_state=3)

    assert model.fit(features, targets) is model
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_hinge_internal_target_mapping_is_signed():
    encoded = LinearHingeClassifierFromScratch._encode_targets(
        np.array([0, 1, 1, 0])
    )

    np.testing.assert_array_equal(encoded, [-1.0, 1.0, 1.0, -1.0])


def test_hinge_predict_returns_binary_labels():
    features, targets = _dataset()
    model = LinearHingeClassifierFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )

    predictions = model.predict(features)
    assert predictions.shape == (len(features),)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_hinge_decision_function_has_one_score_per_sample():
    features, targets = _dataset()
    model = LinearHingeClassifierFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )

    assert model.decision_function(features).shape == (len(features),)


def test_hinge_partial_active_mask_gradient_matches_finite_differences():
    features = np.array(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]]
    )
    targets = np.array([1, 1, 0, 0])
    model = LinearHingeClassifierFromScratch(l2_strength=0.2)
    _set_fitted_parameters(model, [0.7, 0.3], 0.6)
    signed_targets = model._encode_targets(targets)
    active = signed_targets * model.decision_function(features) < 1.0
    assert np.count_nonzero(active) == 2

    analytical_weights, analytical_bias = model._gradient(features, targets)
    numerical_weights = np.empty_like(model.weights_)
    for index in range(model.weights_.size):
        original = model.weights_[index]
        model.weights_[index] = original + EPSILON
        plus = model._objective(features, targets)
        model.weights_[index] = original - EPSILON
        minus = model._objective(features, targets)
        model.weights_[index] = original
        numerical_weights[index] = (plus - minus) / (2 * EPSILON)

    original_bias = model.bias_
    model.bias_ = original_bias + EPSILON
    plus = model._objective(features, targets)
    model.bias_ = original_bias - EPSILON
    minus = model._objective(features, targets)
    model.bias_ = original_bias
    numerical_bias = (plus - minus) / (2 * EPSILON)

    np.testing.assert_allclose(analytical_weights, numerical_weights, rtol=1e-6)
    assert analytical_bias == pytest.approx(numerical_bias, rel=1e-6)


def test_hinge_gradient_is_zero_when_no_sample_is_active():
    features = np.array([[1.0, 1.0], [-1.0, -1.0]])
    targets = np.array([1, 0])
    model = LinearHingeClassifierFromScratch(l2_strength=0.0)
    _set_fitted_parameters(model, [2.0, 2.0], 0.0)

    gradient_weights, gradient_bias = model._gradient(features, targets)

    np.testing.assert_array_equal(gradient_weights, np.zeros(2))
    assert gradient_bias == 0.0


def test_hinge_l2_does_not_regularize_bias():
    features, targets = _dataset()
    regularized = LinearHingeClassifierFromScratch(l2_strength=0.3)
    unregularized = LinearHingeClassifierFromScratch(l2_strength=0.0)
    for model in (regularized, unregularized):
        _set_fitted_parameters(model, [0.6, -0.25], 4.0)

    objective_difference = regularized._objective(
        features, targets
    ) - unregularized._objective(features, targets)

    assert objective_difference == pytest.approx(
        0.3 * np.sum(regularized.weights_**2) / 2.0
    )


def test_hinge_has_no_predict_proba_method():
    assert not hasattr(LinearHingeClassifierFromScratch(), "predict_proba")


def test_hinge_predict_uses_zero_score_threshold():
    model = LinearHingeClassifierFromScratch()
    _set_fitted_parameters(model, [1.0], 0.0)
    features = np.array([[-1.0], [0.0], [1.0]])

    np.testing.assert_array_equal(model.predict(features), [0, 1, 1])
