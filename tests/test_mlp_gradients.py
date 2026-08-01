import numpy as np
import pytest

from linear_to_neural.models import MLPBinaryClassifierFromScratch


PARAMETERS = (
    "weights_input_hidden_",
    "bias_hidden_",
    "weights_hidden_output_",
    "bias_output_",
)

GRADIENT_KEYS = {
    "weights_input_hidden_": "weights_input_hidden",
    "bias_hidden_": "bias_hidden",
    "weights_hidden_output_": "weights_hidden_output",
    "bias_output_": "bias_output",
}


def _gradient_model(activation, l2_strength):
    model = MLPBinaryClassifierFromScratch(
        hidden_units=2,
        activation=activation,
        learning_rate=0.1,
        max_epochs=1,
        batch_size=None,
        l2_strength=l2_strength,
        shuffle=False,
        random_state=3,
    )
    model._initialize_parameters(2)
    model.weights_input_hidden_ = np.array([[0.7, -0.4], [0.2, 0.6]])
    model.bias_hidden_ = np.array([0.5, 0.7])
    model.weights_hidden_output_ = np.array([[0.3], [-0.8]])
    model.bias_output_ = np.array([0.2])
    return model


def _numerical_gradient(model, parameter_name, features, targets, epsilon=1e-6):
    parameter = getattr(model, parameter_name)
    gradient = np.zeros_like(parameter)
    for index in np.ndindex(parameter.shape):
        original = parameter[index]
        parameter[index] = original + epsilon
        plus, _ = model._loss_and_gradients(features, targets)
        parameter[index] = original - epsilon
        minus, _ = model._loss_and_gradients(features, targets)
        parameter[index] = original
        gradient[index] = (plus - minus) / (2.0 * epsilon)
    return gradient


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("l2_strength", [0.0, 0.2])
def test_manual_backpropagation_matches_central_finite_differences(
    activation, l2_strength
):
    features = np.array([[0.2, -0.4], [1.0, 0.5], [-0.5, 0.8]])
    targets = np.array([0, 1, 1])
    model = _gradient_model(activation, l2_strength)
    _, analytical = model._loss_and_gradients(features, targets)

    for parameter_name in PARAMETERS:
        numerical = _numerical_gradient(model, parameter_name, features, targets)
        actual = analytical[GRADIENT_KEYS[parameter_name]]
        np.testing.assert_allclose(actual, numerical, atol=1e-6, rtol=1e-6)


def test_one_sgd_update_matches_exact_manual_parameter_update():
    features = np.array([[0.2, -0.4], [1.0, 0.5], [-0.5, 0.8]])
    targets = np.array([0, 1, 1])
    model = _gradient_model("tanh", 0.1)
    _, gradients = model._loss_and_gradients(features, targets)
    before = {name: getattr(model, name).copy() for name in PARAMETERS}

    expected = {
        name: before[name] - model.learning_rate * gradients[GRADIENT_KEYS[name]]
        for name in PARAMETERS
    }
    model._apply_gradients(gradients)

    for name in PARAMETERS:
        np.testing.assert_allclose(getattr(model, name), expected[name], atol=1e-15)

