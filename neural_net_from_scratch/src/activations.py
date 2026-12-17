"""
activations.py
--------------
Activation functions for the neural network.
Each activation exposes:
    forward(z)  -> activated output
    backward(z) -> gradient of activation w.r.t. pre-activation input z

Keeping forward and backward separate (rather than caching inside a class)
makes the data flow in network.py explicit and easy to follow.
"""

import numpy as np


# ---------------------------------------------------------------------------
# ReLU
# ---------------------------------------------------------------------------

def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, z)."""
    return np.maximum(0, z)


def relu_backward(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU: 1 where z > 0, else 0."""
    return (z > 0).astype(z.dtype)


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid: 1 / (1 + exp(-z))."""
    # Clip to avoid overflow in exp for large negative values
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )


def sigmoid_backward(z: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid: s(z) * (1 - s(z))."""
    s = sigmoid(z)
    return s * (1 - s)


# ---------------------------------------------------------------------------
# Softmax  (used in the output layer — gradient is handled via cross-entropy)
# ---------------------------------------------------------------------------

def softmax(z: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax along the last axis.
    Subtracts row-wise max before exp to prevent overflow.

    Input shape:  (batch_size, num_classes)
    Output shape: (batch_size, num_classes)
    """
    shifted = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


# Note: softmax_backward is intentionally omitted.
# When paired with cross-entropy loss the combined gradient simplifies to
# (predictions - one_hot_labels), which is computed directly in losses.py.


# ---------------------------------------------------------------------------
# Registry — lets network.py look up activations by name
# ---------------------------------------------------------------------------

ACTIVATIONS = {
    "relu":    (relu,    relu_backward),
    "sigmoid": (sigmoid, sigmoid_backward),
    # Softmax is only valid as an output activation and is paired with
    # cross-entropy; it lives in the registry for completeness.
    "softmax": (softmax, None),
}


def get_activation(name: str):
    """
    Return (forward_fn, backward_fn) for the given activation name.
    Raises ValueError for unknown names.
    """
    name = name.lower()
    if name not in ACTIVATIONS:
        raise ValueError(
            f"Unknown activation '{name}'. "
            f"Available: {list(ACTIVATIONS.keys())}"
        )
    return ACTIVATIONS[name]