"""Optional PyTorch reference models for validating the NumPy implementation."""

try:
    from .mlp import TorchMLPBinaryClassifier, TorchMLPNetwork
except ImportError as error:
    if error.name != "torch":
        raise
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error

__all__ = ["TorchMLPBinaryClassifier", "TorchMLPNetwork"]
