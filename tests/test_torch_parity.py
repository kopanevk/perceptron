import numpy as np
import pytest
import torch

from linear_to_neural.models import MLPBinaryClassifierFromScratch
from linear_to_neural.torch_models import TorchMLPNetwork
from linear_to_neural.torch_models.parity import (
    copy_numpy_parameters_to_torch,
    copy_torch_parameters_to_numpy,
    torch_binary_objective,
)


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


def _numpy_model(activation="tanh", l2_strength=0.0):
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


def _torch_network(numpy_model):
    network = TorchMLPNetwork(
        2, 2, activation=numpy_model.activation, random_state=91
    )
    copy_numpy_parameters_to_torch(numpy_model, network)
    return network


def _batch():
    return (
        np.array([[0.2, -0.4], [1.0, 0.5], [-0.5, 0.8]], dtype=np.float64),
        np.array([0, 1, 1]),
    )


def test_numpy_to_torch_mapping_transposes_and_copies_float64():
    numpy_model = _numpy_model()
    originals = {name: getattr(numpy_model, name).copy() for name in PARAMETERS}
    network = _torch_network(numpy_model)

    np.testing.assert_array_equal(network.input_hidden.weight.detach().numpy(), originals["weights_input_hidden_"].T)
    np.testing.assert_array_equal(network.input_hidden.bias.detach().numpy(), originals["bias_hidden_"])
    np.testing.assert_array_equal(network.hidden_output.weight.detach().numpy(), originals["weights_hidden_output_"].T)
    np.testing.assert_array_equal(network.hidden_output.bias.detach().numpy(), originals["bias_output_"])
    assert all(parameter.dtype == torch.float64 for parameter in network.parameters())
    assert all(parameter.grad_fn is None for parameter in network.parameters())

    with torch.no_grad():
        network.input_hidden.weight[0, 0] += 1.0
    for name in PARAMETERS:
        np.testing.assert_array_equal(getattr(numpy_model, name), originals[name])


def test_parameter_round_trip_preserves_all_arrays_without_shared_memory():
    source = _numpy_model()
    network = _torch_network(source)
    destination = _numpy_model()
    copy_torch_parameters_to_numpy(network, destination)

    for name in PARAMETERS:
        np.testing.assert_array_equal(getattr(destination, name), getattr(source, name))
        assert not np.shares_memory(getattr(destination, name), getattr(source, name))


def test_transfer_rejects_shape_mismatch_and_nonfinite_values():
    numpy_model = _numpy_model()
    wrong_network = TorchMLPNetwork(3, 2, activation="tanh")
    with pytest.raises(ValueError):
        copy_numpy_parameters_to_torch(numpy_model, wrong_network)

    numpy_model.weights_input_hidden_[0, 0] = np.nan
    network = TorchMLPNetwork(2, 2, activation="tanh")
    with pytest.raises(ValueError):
        copy_numpy_parameters_to_torch(numpy_model, network)

    numpy_model = _numpy_model()
    network = _torch_network(numpy_model)
    with torch.no_grad():
        network.hidden_output.bias[0] = torch.inf
    with pytest.raises(ValueError):
        copy_torch_parameters_to_numpy(network, numpy_model)


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("l2_strength", [0.0, 0.2])
def test_forward_loss_and_gradient_parity(activation, l2_strength):
    features, targets = _batch()
    numpy_model = _numpy_model(activation, l2_strength)
    network = _torch_network(numpy_model)
    torch_features = torch.as_tensor(features, dtype=torch.float64)
    torch_targets = torch.as_tensor(targets, dtype=torch.float64)

    numpy_logits, cache = numpy_model._forward_with_cache(features)
    torch_hidden_pre = network.input_hidden(torch_features)
    torch_hidden = network.hidden_representation(torch_features)
    torch_logits = network(torch_features)
    torch_probabilities = torch.sigmoid(torch_logits)
    numpy_loss, numpy_gradients = numpy_model._loss_and_gradients(features, targets)
    torch_loss = torch_binary_objective(network, torch_logits, torch_targets, l2_strength)
    torch_loss.backward()

    np.testing.assert_allclose(torch_hidden_pre.detach().numpy(), cache["hidden_pre_activation"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(torch_hidden.detach().numpy(), cache["hidden_activation"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(torch_logits.detach().numpy(), numpy_logits, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(torch_probabilities.detach().numpy(), cache["probabilities"], atol=1e-12, rtol=1e-12)
    assert abs(torch_loss.item() - numpy_loss) <= 1e-12

    torch_gradients = {
        "weights_input_hidden": network.input_hidden.weight.grad.T.detach().numpy(),
        "bias_hidden": network.input_hidden.bias.grad.detach().numpy(),
        "weights_hidden_output": network.hidden_output.weight.grad.T.detach().numpy(),
        "bias_output": network.hidden_output.bias.grad.detach().numpy(),
    }
    for key, expected in numpy_gradients.items():
        np.testing.assert_allclose(torch_gradients[key], expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("l2_strength", [0.0, 0.2])
def test_one_sgd_step_has_exact_parameter_parity(activation, l2_strength):
    features, targets = _batch()
    numpy_model = _numpy_model(activation, l2_strength)
    network = _torch_network(numpy_model)
    optimizer = torch.optim.SGD(network.parameters(), lr=numpy_model.learning_rate)

    _, gradients = numpy_model._loss_and_gradients(features, targets)
    numpy_model._apply_gradients(gradients)
    optimizer.zero_grad(set_to_none=True)
    logits = network(torch.as_tensor(features, dtype=torch.float64))
    loss = torch_binary_objective(
        network,
        logits,
        torch.as_tensor(targets, dtype=torch.float64),
        l2_strength,
    )
    loss.backward()
    optimizer.step()

    destination = _numpy_model(activation, l2_strength)
    copy_torch_parameters_to_numpy(network, destination)
    for name in PARAMETERS:
        np.testing.assert_allclose(getattr(destination, name), getattr(numpy_model, name), atol=1e-15, rtol=1e-15)


def test_ten_deterministic_full_batch_steps_remain_in_parity():
    features, targets = _batch()
    numpy_model = _numpy_model("tanh", 0.2)
    network = _torch_network(numpy_model)
    optimizer = torch.optim.SGD(network.parameters(), lr=numpy_model.learning_rate)
    torch_features = torch.as_tensor(features, dtype=torch.float64)
    torch_targets = torch.as_tensor(targets, dtype=torch.float64)

    for _ in range(10):
        _, gradients = numpy_model._loss_and_gradients(features, targets)
        numpy_model._apply_gradients(gradients)
        optimizer.zero_grad(set_to_none=True)
        loss = torch_binary_objective(
            network, network(torch_features), torch_targets, 0.2
        )
        loss.backward()
        optimizer.step()

    destination = _numpy_model("tanh", 0.2)
    copy_torch_parameters_to_numpy(network, destination)
    for name in PARAMETERS:
        np.testing.assert_allclose(getattr(destination, name), getattr(numpy_model, name), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(network(torch_features).detach().numpy(), numpy_model.decision_function(features), atol=1e-14, rtol=1e-14)
    assert abs(torch_binary_objective(network, network(torch_features), torch_targets, 0.2).item() - numpy_model._objective(features, targets)) <= 1e-14


@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_extreme_logit_loss_parity_is_finite(activation):
    numpy_model = _numpy_model(activation)
    network = _torch_network(numpy_model)
    logits = np.array([-1000.0, 1000.0])
    targets = np.array([0.0, 1.0])
    numpy_loss = numpy_model._binary_cross_entropy_from_logits(targets, logits)
    torch_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(logits), torch.as_tensor(targets), reduction="mean"
    ).item()
    assert np.isfinite(numpy_loss)
    assert np.isfinite(torch_loss)
    assert abs(numpy_loss - torch_loss) <= 1e-12
