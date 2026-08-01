import numpy as np
import pytest

from linear_to_neural.models import MLPBinaryClassifierFromScratch


def _configured_model(activation="tanh", l2_strength=0.0):
    model = MLPBinaryClassifierFromScratch(
        hidden_units=2,
        activation=activation,
        max_epochs=1,
        batch_size=None,
        l2_strength=l2_strength,
        shuffle=False,
        random_state=7,
    )
    model._initialize_parameters(2)
    model.weights_input_hidden_ = np.array([[0.2, -0.3], [0.4, 0.1]])
    model.bias_hidden_ = np.array([0.1, -0.2])
    model.weights_hidden_output_ = np.array([[0.5], [-0.6]])
    model.bias_output_ = np.array([0.05])
    return model


def test_parameter_shapes_and_count_follow_one_hidden_layer_architecture():
    model = MLPBinaryClassifierFromScratch(hidden_units=3, max_epochs=1)
    model._initialize_parameters(2)

    assert model.weights_input_hidden_.shape == (2, 3)
    assert model.bias_hidden_.shape == (3,)
    assert model.weights_hidden_output_.shape == (3, 1)
    assert model.bias_output_.shape == (1,)
    assert model.number_of_parameters_ == 2 * 3 + 3 + 3 + 1


def test_forward_and_hidden_representation_match_manual_tanh_calculation():
    features = np.array([[1.0, 2.0], [-1.0, 0.5]])
    model = _configured_model()

    expected_hidden = np.tanh(
        features @ model.weights_input_hidden_ + model.bias_hidden_
    )
    expected_logits = (
        expected_hidden @ model.weights_hidden_output_ + model.bias_output_
    ).reshape(-1)

    np.testing.assert_allclose(model.hidden_representation(features), expected_hidden)
    np.testing.assert_allclose(model.decision_function(features), expected_logits)
    assert model.decision_function(features).shape == (2,)


def test_predict_proba_shape_bounds_sum_and_logit_threshold():
    features = np.array([[1.0, 2.0], [-1.0, 0.5]])
    model = _configured_model()

    probabilities = model.predict_proba(features)
    predictions = model.predict(features)

    assert probabilities.shape == (2, 2)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        predictions, (model.decision_function(features) >= 0.0).astype(int)
    )


def test_stable_sigmoid_and_bce_are_finite_for_extreme_logits():
    logits = np.array([-1000.0, 1000.0])
    probabilities = MLPBinaryClassifierFromScratch._stable_sigmoid(logits)
    loss = MLPBinaryClassifierFromScratch._binary_cross_entropy_from_logits(
        np.array([0, 1]), logits
    )

    assert np.all(np.isfinite(probabilities))
    assert np.isfinite(loss)
    np.testing.assert_allclose(probabilities, [0.0, 1.0], atol=1e-15)


def test_l2_loss_penalizes_weights_but_not_biases():
    features = np.array([[0.2, -0.4], [1.0, 0.5]])
    targets = np.array([0, 1])
    plain = _configured_model(l2_strength=0.0)
    regularized = _configured_model(l2_strength=0.3)

    plain_loss, _ = plain._loss_and_gradients(features, targets)
    regularized_loss, _ = regularized._loss_and_gradients(features, targets)
    expected_penalty = 0.5 * 0.3 * (
        np.sum(regularized.weights_input_hidden_**2)
        + np.sum(regularized.weights_hidden_output_**2)
    )

    assert regularized_loss - plain_loss == pytest.approx(expected_penalty)

    regularized.bias_hidden_ += 10.0
    regularized.bias_output_ += 10.0
    shifted_loss, _ = regularized._loss_and_gradients(features, targets)
    logits = regularized.decision_function(features)
    data_loss = regularized._binary_cross_entropy_from_logits(targets, logits)
    assert shifted_loss - data_loss == pytest.approx(expected_penalty)


def test_loss_and_gradients_reuse_single_forward_pass(monkeypatch):
    features = np.array([[0.2, -0.4], [1.0, 0.5]])
    targets = np.array([0, 1])
    model = _configured_model(l2_strength=0.3)
    logits, _ = model._forward_with_cache(features)
    expected_loss = model._objective_from_logits(targets, logits)
    original_forward = model._forward_with_cache
    call_count = 0

    def counted_forward(values):
        nonlocal call_count
        call_count += 1
        return original_forward(values)

    monkeypatch.setattr(model, "_forward_with_cache", counted_forward)
    actual_loss, _ = model._loss_and_gradients(features, targets)

    assert call_count == 1
    assert actual_loss == expected_loss


def test_forward_does_not_modify_inputs():
    features = np.array([[1.0, 2.0], [-1.0, 0.5]])
    original = features.copy()
    model = _configured_model()
    model.predict_proba(features)
    np.testing.assert_array_equal(features, original)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("hidden_units", True, TypeError),
        ("hidden_units", 0, ValueError),
        ("max_epochs", 0, ValueError),
        ("batch_size", True, TypeError),
        ("batch_size", 0, ValueError),
        ("learning_rate", np.inf, ValueError),
        ("l2_strength", -1.0, ValueError),
        ("activation", "sigmoid", ValueError),
        ("shuffle", 1, TypeError),
        ("warm_start", 1, TypeError),
        ("random_state", True, TypeError),
    ],
)
def test_invalid_hyperparameters_are_rejected(name, value, error):
    kwargs = {name: value}
    with pytest.raises(error):
        MLPBinaryClassifierFromScratch(**kwargs)
