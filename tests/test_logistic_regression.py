import numpy as np
import pytest

from linear_to_neural.models import LogisticRegressionFromScratch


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


def test_logistic_fit_returns_self():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3)

    assert model.fit(features, targets) is model


def test_logistic_decision_function_has_one_score_per_sample():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )

    assert model.decision_function(features).shape == (len(features),)


def test_logistic_predict_returns_binary_vector():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )
    predictions = model.predict(features)

    assert predictions.shape == (len(features),)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_logistic_predict_proba_has_two_columns():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )

    assert model.predict_proba(features).shape == (len(features), 2)


def test_logistic_probabilities_are_bounded_and_sum_to_one():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )
    probabilities = model.predict_proba(features)

    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(len(features)))


def test_logistic_predict_matches_probability_threshold():
    features, targets = _dataset()
    model = LogisticRegressionFromScratch(epochs=2, random_state=3).fit(
        features, targets
    )

    expected = (model.predict_proba(features)[:, 1] >= 0.5).astype(int)
    np.testing.assert_array_equal(model.predict(features), expected)


def test_logistic_bce_gradient_matches_finite_differences():
    features = np.array(
        [[0.2, -0.4], [1.1, 0.3], [-0.7, 0.8], [0.5, 1.2]]
    )
    targets = np.array([0, 1, 1, 0])
    model = LogisticRegressionFromScratch(l2_strength=0.07)
    _set_fitted_parameters(model, [0.31, -0.27], 0.13)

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


def test_logistic_bce_derivative_matches_sigmoid_minus_target():
    features = np.eye(5)
    targets = np.array([1, 0, 1, 1, 0])
    logits = np.array([-20.0, -2.0, 0.0, 2.0, 20.0])
    model = LogisticRegressionFromScratch()
    _set_fitted_parameters(model, logits, 0.0)

    gradient_weights, _ = model._gradient(features, targets)
    expected = (model._sigmoid(logits) - targets) / len(targets)

    np.testing.assert_allclose(gradient_weights, expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("logit", "target", "expected"),
    [
        (1000.0, 0, 1000.0),
        (-1000.0, 1, 1000.0),
        (1000.0, 1, 0.0),
        (-1000.0, 0, 0.0),
    ],
)
def test_logistic_bce_is_stable_for_extreme_logits(logit, target, expected):
    model = LogisticRegressionFromScratch()

    loss = model._loss_from_scores(np.array([target]), np.array([logit]))

    assert np.isfinite(loss)
    assert loss == pytest.approx(expected, abs=1e-10)


def test_logistic_l2_does_not_regularize_bias():
    features, targets = _dataset()
    regularized = LogisticRegressionFromScratch(l2_strength=0.3)
    unregularized = LogisticRegressionFromScratch(l2_strength=0.0)
    for model in (regularized, unregularized):
        _set_fitted_parameters(model, [0.6, -0.25], 4.0)

    objective_difference = regularized._objective(
        features, targets
    ) - unregularized._objective(features, targets)

    assert objective_difference == pytest.approx(
        0.3 * np.sum(regularized.weights_**2) / 2.0
    )


def test_logistic_momentum_matches_two_step_heavy_ball_update():
    features = np.array([[0.2], [0.8], [-0.4], [-1.0]])
    targets = np.array([1, 1, 0, 0])
    learning_rate = 0.05
    momentum = 0.8
    random_state = 12
    rng = np.random.default_rng(random_state)
    expected_weights = rng.normal(0.0, 0.01, size=1)
    expected_bias = 0.0
    velocity_weights = np.zeros(1)
    velocity_bias = 0.0
    permutation = rng.permutation(len(features))

    for start in range(0, len(features), 2):
        indices = permutation[start : start + 2]
        batch_features = features[indices]
        batch_targets = targets[indices]
        scores = batch_features @ expected_weights + expected_bias
        probabilities = 1.0 / (1.0 + np.exp(-scores))
        errors = probabilities - batch_targets
        gradient_weights = batch_features.T @ errors / len(indices)
        gradient_bias = np.mean(errors)
        velocity_weights = momentum * velocity_weights + gradient_weights
        velocity_bias = momentum * velocity_bias + gradient_bias
        expected_weights -= learning_rate * velocity_weights
        expected_bias -= learning_rate * velocity_bias

    model = LogisticRegressionFromScratch(
        learning_rate=learning_rate,
        epochs=1,
        batch_size=2,
        momentum=momentum,
        random_state=random_state,
    ).fit(features, targets)

    np.testing.assert_allclose(model.weights_, expected_weights, rtol=1e-12)
    assert model.bias_ == pytest.approx(expected_bias, rel=1e-12)
