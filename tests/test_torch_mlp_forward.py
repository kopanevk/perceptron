import numpy as np
import pytest
import torch

from linear_to_neural.torch_models import TorchMLPBinaryClassifier, TorchMLPNetwork


@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_network_has_one_hidden_layer_and_float64_cpu_outputs(activation):
    network = TorchMLPNetwork(2, 3, activation=activation, random_state=7)
    features = torch.tensor([[0.2, -0.4], [1.0, 0.5]], dtype=torch.float64)

    hidden = network.hidden_representation(features)
    logits = network(features)

    assert tuple(network.input_hidden.weight.shape) == (3, 2)
    assert tuple(network.hidden_output.weight.shape) == (1, 3)
    assert hidden.shape == (2, 3)
    assert logits.shape == (2,)
    assert logits.dtype == torch.float64
    assert logits.device.type == "cpu"


def test_network_forward_matches_manual_tanh_calculation():
    network = TorchMLPNetwork(2, 2, activation="tanh", random_state=1)
    with torch.no_grad():
        network.input_hidden.weight.copy_(
            torch.tensor([[0.7, 0.2], [-0.4, 0.6]], dtype=torch.float64)
        )
        network.input_hidden.bias.copy_(torch.tensor([0.5, 0.7], dtype=torch.float64))
        network.hidden_output.weight.copy_(
            torch.tensor([[0.3, -0.8]], dtype=torch.float64)
        )
        network.hidden_output.bias.copy_(torch.tensor([0.2], dtype=torch.float64))
    features = torch.tensor([[0.2, -0.4], [1.0, 0.5]], dtype=torch.float64)

    expected_hidden = torch.tanh(
        features @ network.input_hidden.weight.T + network.input_hidden.bias
    )
    expected_logits = (
        expected_hidden @ network.hidden_output.weight.T + network.hidden_output.bias
    ).squeeze(-1)

    torch.testing.assert_close(network.hidden_representation(features), expected_hidden)
    torch.testing.assert_close(network(features), expected_logits)


def test_wrapper_inference_api_and_threshold():
    features = np.array([[-1.0, -1.0], [-0.5, -0.7], [0.8, 0.9], [1.2, 0.7]])
    targets = np.array([0, 0, 1, 1])
    model = TorchMLPBinaryClassifier(
        hidden_units=3,
        max_epochs=5,
        batch_size=None,
        shuffle=False,
        random_state=4,
    ).fit(features, targets)

    logits = model.decision_function(features)
    probabilities = model.predict_proba(features)
    hidden = model.hidden_representation(features)

    assert logits.shape == (4,)
    assert probabilities.shape == (4, 2)
    assert hidden.shape == (4, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-15)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_array_equal(model.predict(features), (logits >= 0.0).astype(int))
    np.testing.assert_array_equal(model.classes_, np.array([0, 1]))


@pytest.mark.parametrize(
    "method", ["decision_function", "predict_proba", "predict", "hidden_representation"]
)
def test_wrapper_rejects_inference_before_fit(method):
    model = TorchMLPBinaryClassifier(max_epochs=1)
    with pytest.raises(RuntimeError):
        getattr(model, method)(np.ones((2, 2)))


@pytest.mark.parametrize("activation", ["sigmoid", "TANH", ""])
def test_network_rejects_invalid_activation(activation):
    with pytest.raises(ValueError):
        TorchMLPNetwork(2, 3, activation=activation)
