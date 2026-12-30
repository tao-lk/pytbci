"""Public entry point for the optional PyTorch training backend."""

from .._neural_backend import TorchTopicModel, resolve_device

__all__ = ["TorchTopicModel", "resolve_device"]