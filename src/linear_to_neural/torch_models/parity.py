"""Exact parameter transfer and objective helpers for NumPy/PyTorch parity."""

import numpy as np

try:
    import torch
except ImportError as error:
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error

from .mlp import torch_binary_objective


NUMPY_STATE_NAMES = (
    "weights_input_hidden",
    "bias_hidden",
    "weights_hidden_output",
    "bias_output",
)


def numpy_parameter_state(numpy_model):
    """Return detached float64 copies of the four fitted NumPy parameters."""
    if not getattr(numpy_model, "is_fitted_", False):
        raise RuntimeError("NumPy model must be initialized before parameter transfer")
    state = {
        "weights_input_hidden": np.array(
            numpy_model.weights_input_hidden_, dtype=np.float64, copy=True
        ),
        "bias_hidden": np.array(numpy_model.bias_hidden_, dtype=np.float64, copy=True),
        "weights_hidden_output": np.array(
            numpy_model.weights_hidden_output_, dtype=np.float64, copy=True
        ),
        "bias_output": np.array(numpy_model.bias_output_, dtype=np.float64, copy=True),
    }
    if not all(np.all(np.isfinite(value)) for value in state.values()):
        raise ValueError("NumPy parameters must contain only finite values")
    return state


def _expected_shapes(torch_network):
    return {
        "weights_input_hidden": (
            torch_network.input_hidden.in_features,
            torch_network.input_hidden.out_features,
        ),
        "bias_hidden": (torch_network.input_hidden.out_features,),
        "weights_hidden_output": (
            torch_network.hidden_output.in_features,
            torch_network.hidden_output.out_features,
        ),
        "bias_output": (torch_network.hidden_output.out_features,),
    }


def copy_numpy_state_to_torch(state, torch_network):
    """Copy a validated NumPy-oriented state into transposed Linear weights."""
    if set(state) != set(NUMPY_STATE_NAMES):
        raise ValueError("NumPy parameter state has invalid keys")
    expected = _expected_shapes(torch_network)
    arrays = {}
    for name in NUMPY_STATE_NAMES:
        array = np.array(state[name], dtype=np.float64, copy=True)
        if array.shape != expected[name]:
            raise ValueError(
                f"{name} has shape {array.shape}, expected {expected[name]}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
        arrays[name] = array
    with torch.no_grad():
        torch_network.input_hidden.weight.copy_(
            torch.as_tensor(arrays["weights_input_hidden"].T, dtype=torch.float64)
        )
        torch_network.input_hidden.bias.copy_(
            torch.as_tensor(arrays["bias_hidden"], dtype=torch.float64)
        )
        torch_network.hidden_output.weight.copy_(
            torch.as_tensor(arrays["weights_hidden_output"].T, dtype=torch.float64)
        )
        torch_network.hidden_output.bias.copy_(
            torch.as_tensor(arrays["bias_output"], dtype=torch.float64)
        )


def copy_numpy_parameters_to_torch(numpy_model, torch_network):
    """Copy numpy parameters to torch."""
    copy_numpy_state_to_torch(numpy_parameter_state(numpy_model), torch_network)


def torch_parameter_state(torch_network):
    """Return detached copies using the NumPy orientation conventions."""
    tensors = {
        "weights_input_hidden": torch_network.input_hidden.weight.detach().T,
        "bias_hidden": torch_network.input_hidden.bias.detach(),
        "weights_hidden_output": torch_network.hidden_output.weight.detach().T,
        "bias_output": torch_network.hidden_output.bias.detach(),
    }
    if not all(torch.isfinite(value).all().item() for value in tensors.values()):
        raise ValueError("PyTorch parameters must contain only finite values")
    return {
        name: value.cpu().numpy().astype(np.float64, copy=True)
        for name, value in tensors.items()
    }


def copy_torch_parameters_to_numpy(torch_network, numpy_model):
    """Copy torch parameters to numpy."""
    if not getattr(numpy_model, "is_fitted_", False):
        raise RuntimeError("NumPy model must be initialized before parameter transfer")
    state = torch_parameter_state(torch_network)
    expected = {
        "weights_input_hidden": numpy_model.weights_input_hidden_.shape,
        "bias_hidden": numpy_model.bias_hidden_.shape,
        "weights_hidden_output": numpy_model.weights_hidden_output_.shape,
        "bias_output": numpy_model.bias_output_.shape,
    }
    for name, value in state.items():
        if value.shape != expected[name]:
            raise ValueError(
                f"{name} has shape {value.shape}, expected {expected[name]}"
            )
    numpy_model.weights_input_hidden_ = state["weights_input_hidden"].copy()
    numpy_model.bias_hidden_ = state["bias_hidden"].copy()
    numpy_model.weights_hidden_output_ = state["weights_hidden_output"].copy()
    numpy_model.bias_output_ = state["bias_output"].copy()


__all__ = [
    "copy_numpy_parameters_to_torch",
    "copy_numpy_state_to_torch",
    "copy_torch_parameters_to_numpy",
    "numpy_parameter_state",
    "torch_binary_objective",
    "torch_parameter_state",
]
