from typing import Callable

import torch


def get_activation(name_or_fn: Callable | str = None) -> Callable:
    """Accepts a callable or a string; returns an torch activation function (callable)."""
    if callable(name_or_fn):
        return name_or_fn

    name = (name_or_fn or "relu").lower()  # default activation
    activations = {
        "relu": torch.nn.functional.relu,
        "gelu": torch.nn.functional.gelu,
        "swish": torch.nn.functional.silu,
        "silu": torch.nn.functional.silu,
        "tanh": torch.nn.functional.tanh,
        "elu": torch.nn.functional.elu,
        "leakyrelu": torch.nn.functional.leaky_relu,
        "linear": torch.nn.functional.linear,
    }

    if name in activations:
        return activations[name]

    raise ValueError(f"Unknown activation: {name_or_fn}")
