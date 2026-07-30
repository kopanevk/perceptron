import numpy as np
import pytest

from perceptron import SingleLayerPerceptron


FINITE_DIFFERENCE_EPSILON = 1e-6
GRADIENT_RTOL = 1e-6
GRADIENT_ATOL = 1e-8


def _parameter_gradient_from_finite_differences(model, features, targets, loss):
    gradient_weights = np.empty_like(model.w)

    for index in range(model.w.size):
        original = model.w[index]

        model.w[index] = original + FINITE_DIFFERENCE_EPSILON
        loss_plus = loss(model, features, targets)

        model.w[index] = original - FINITE_DIFFERENCE_EPSILON
        loss_minus = loss(model, features, targets)

        model.w[index] = original
        gradient_weights[index] = (
            loss_plus - loss_minus
        ) / (2 * FINITE_DIFFERENCE_EPSILON)

    original_bias = model.b
    model.b = original_bias + FINITE_DIFFERENCE_EPSILON
    loss_plus = loss(model, features, targets)
    model.b = original_bias - FINITE_DIFFERENCE_EPSILON
    loss_minus = loss(model, features, targets)
    model.b = original_bias

    gradient_bias = (
        loss_plus - loss_minus
    ) / (2 * FINITE_DIFFERENCE_EPSILON)

    return gradient_weights, gradient_bias


def _bce_objective(model, features, targets):
    logits = model.forward_linear(features)
    return model.compute_bce_loss(targets, logits)


def _hinge_objective(model, features, targets):
    logits = model.forward_linear(features)
    return model.compute_hinge_loss(targets, logits)


def test_hinge_gradient_matches_finite_differences_with_partial_active_mask():
    features = np.array(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]]
    )
    targets = np.array([1.0, 1.0, -1.0, -1.0])
    model = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="hinge",
        l2_lambda=0.2,
    )
    model.w = np.array([0.7, 0.3])
    model.b = 0.6

    initial_weights = model.w.copy()
    initial_bias = model.b
    logits = model.forward_linear(features)
    margins = targets * logits
    active_mask = margins < 1.0
    batch_size = len(targets)

    assert np.count_nonzero(active_mask) == 2
    assert np.count_nonzero(active_mask) < batch_size
    assert not np.any(np.isclose(margins, 1.0))

    expected_weights = (
        -features[active_mask].T @ targets[active_mask] / batch_size
        + model.l2_lambda * initial_weights
    )
    expected_bias = -np.sum(targets[active_mask]) / batch_size
    numerical_weights, numerical_bias = _parameter_gradient_from_finite_differences(
        model, features, targets, _hinge_objective
    )

    learning_rate = 0.05
    model.fit(
        features,
        targets,
        features,
        targets,
        epochs=1,
        lr=learning_rate,
        batch_size=batch_size,
    )
    update_weights = (initial_weights - model.w) / learning_rate
    update_bias = (initial_bias - model.b) / learning_rate

    np.testing.assert_allclose(
        expected_weights, numerical_weights, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        expected_bias, numerical_bias, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        update_weights, numerical_weights, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        update_bias, numerical_bias, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )


def test_hinge_gradient_is_zero_when_no_object_violates_margin():
    features = np.array([[1.0, 1.0], [-1.0, -1.0]])
    targets = np.array([1.0, -1.0])
    model = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="hinge",
        l2_lambda=0.0,
    )
    model.w = np.array([2.0, 2.0])
    initial_weights = model.w.copy()
    initial_bias = model.b

    model.fit(
        features,
        targets,
        features,
        targets,
        epochs=1,
        lr=0.1,
        batch_size=len(targets),
    )

    np.testing.assert_array_equal(model.w, initial_weights)
    assert model.b == initial_bias


def test_bce_gradient_matches_finite_differences_with_l2():
    features = np.array(
        [[0.2, -0.4], [1.1, 0.3], [-0.7, 0.8], [0.5, 1.2]]
    )
    targets = np.array([0.0, 1.0, 1.0, 0.0])
    model = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=0.07,
    )
    model.w = np.array([0.31, -0.27])
    model.b = 0.13

    initial_weights = model.w.copy()
    initial_bias = model.b
    probabilities = model.sigmoid(model.forward_linear(features))
    expected_weights = (
        features.T @ (probabilities - targets) / len(targets)
        + model.l2_lambda * initial_weights
    )
    expected_bias = np.mean(probabilities - targets)
    numerical_weights, numerical_bias = _parameter_gradient_from_finite_differences(
        model, features, targets, _bce_objective
    )

    learning_rate = 0.05
    model.fit(
        features,
        targets,
        features,
        targets,
        epochs=1,
        lr=learning_rate,
        batch_size=len(targets),
    )
    update_weights = (initial_weights - model.w) / learning_rate
    update_bias = (initial_bias - model.b) / learning_rate

    np.testing.assert_allclose(
        expected_weights, numerical_weights, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        expected_bias, numerical_bias, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        update_weights, numerical_weights, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )
    np.testing.assert_allclose(
        update_bias, numerical_bias, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )


@pytest.mark.parametrize(
    ("logit", "target", "expected_loss"),
    [
        (1000.0, 0.0, 1000.0),
        (-1000.0, 1.0, 1000.0),
        (1000.0, 1.0, 0.0),
        (-1000.0, 0.0, 0.0),
    ],
)
def test_bce_from_logits_is_finite_for_extreme_values(logit, target, expected_loss):
    model = SingleLayerPerceptron(
        n_features=1,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=0.0,
    )

    loss = model.compute_bce_loss(np.array([target]), np.array([logit]))

    assert np.isfinite(loss)
    assert loss == pytest.approx(expected_loss, abs=1e-10)


def test_bce_derivative_from_logits_matches_sigmoid_minus_target():
    logits = np.array([-20.0, -2.0, 0.0, 2.0, 20.0])
    targets = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    model = SingleLayerPerceptron(
        n_features=1,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=0.0,
    )

    numerical_gradient = np.empty_like(logits)
    for index in range(logits.size):
        plus = logits.copy()
        minus = logits.copy()
        plus[index] += FINITE_DIFFERENCE_EPSILON
        minus[index] -= FINITE_DIFFERENCE_EPSILON
        numerical_gradient[index] = (
            model.compute_bce_loss(targets, plus)
            - model.compute_bce_loss(targets, minus)
        ) / (2 * FINITE_DIFFERENCE_EPSILON)

    expected_gradient = (model.sigmoid(logits) - targets) / len(targets)
    np.testing.assert_allclose(
        numerical_gradient,
        expected_gradient,
        rtol=GRADIENT_RTOL,
        atol=GRADIENT_ATOL,
    )


def test_l2_objective_and_gradient_exclude_bias():
    features = np.array([[0.4, -1.0], [1.2, 0.5], [-0.7, 0.2]])
    targets = np.array([0.0, 1.0, 1.0])
    weights = np.array([0.6, -0.25])
    bias = 0.4
    l2_lambda = 0.3

    regularized = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=l2_lambda,
    )
    unregularized = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=0.0,
    )
    for model in (regularized, unregularized):
        model.w = weights.copy()
        model.b = bias

    logits = regularized.forward_linear(features)
    data_loss = np.mean(np.logaddexp(0.0, logits) - targets * logits)
    expected_penalty = l2_lambda * np.sum(weights**2) / 2.0
    assert regularized.compute_bce_loss(targets, logits) - data_loss == pytest.approx(
        expected_penalty, abs=1e-12
    )

    learning_rate = 0.05
    for model in (regularized, unregularized):
        model.fit(
            features,
            targets,
            features,
            targets,
            epochs=1,
            lr=learning_rate,
            batch_size=len(targets),
        )

    regularized_weight_gradient = (weights - regularized.w) / learning_rate
    unregularized_weight_gradient = (weights - unregularized.w) / learning_rate
    regularized_bias_gradient = (bias - regularized.b) / learning_rate
    unregularized_bias_gradient = (bias - unregularized.b) / learning_rate

    np.testing.assert_allclose(
        regularized_weight_gradient - unregularized_weight_gradient,
        l2_lambda * weights,
        rtol=GRADIENT_RTOL,
        atol=GRADIENT_ATOL,
    )
    assert regularized_bias_gradient == pytest.approx(
        unregularized_bias_gradient, abs=GRADIENT_ATOL
    )


def test_momentum_matches_two_step_heavy_ball_update():
    features = np.array([[2.0, -1.0], [0.0, 1.0], [1.0, 3.0]])
    targets = np.array([1.0, 0.0, 1.0])
    initial_weights = np.array([0.1, -0.2])
    initial_bias = 0.3
    learning_rate = 0.05
    beta = 0.8

    expected_weights = initial_weights.copy()
    expected_bias = initial_bias
    velocity_weights = np.zeros_like(expected_weights)
    velocity_bias = 0.0

    for _ in range(2):
        probabilities = 1.0 / (
            1.0 + np.exp(-(features @ expected_weights + expected_bias))
        )
        gradient_weights = features.T @ (probabilities - targets) / len(targets)
        gradient_bias = np.mean(probabilities - targets)
        velocity_weights = beta * velocity_weights + gradient_weights
        velocity_bias = beta * velocity_bias + gradient_bias
        expected_weights -= learning_rate * velocity_weights
        expected_bias -= learning_rate * velocity_bias

    model = SingleLayerPerceptron(
        n_features=2,
        init_type="zeros",
        loss_type="bce",
        l2_lambda=0.0,
    )
    model.w = initial_weights.copy()
    model.b = initial_bias
    model.fit(
        features,
        targets,
        features,
        targets,
        epochs=2,
        lr=learning_rate,
        batch_size=len(targets),
        use_momentum=True,
        beta=beta,
    )

    np.testing.assert_allclose(model.w, expected_weights, rtol=1e-12, atol=1e-12)
    assert model.b == pytest.approx(expected_bias, rel=1e-12, abs=1e-12)
