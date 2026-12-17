"""
losses.py
---------
Loss functions and metrics.

Each loss exposes:
    forward(probs, y)  -> scalar loss
    backward(probs, y) -> gradient w.r.t. network output (passed to net.backward)

Currently implemented:
    CrossEntropyLoss   — softmax output + negative log-likelihood
    accuracy(probs, y) — fraction of correct predictions
"""

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_onehot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class labels to one-hot matrix."""
    onehot = np.zeros((y.shape[0], num_classes))
    onehot[np.arange(y.shape[0]), y] = 1.0
    return onehot


# ---------------------------------------------------------------------------
# Cross-Entropy Loss  (paired with Softmax output)
# ---------------------------------------------------------------------------

class CrossEntropyLoss:
    """
    Softmax cross-entropy loss.

    forward()  returns the mean negative log-likelihood over the batch.
    backward() returns the combined softmax+CE gradient: (probs - y_onehot).

    This combined gradient is exact and numerically stable — it avoids
    computing the Jacobian of softmax explicitly.
    """

    def __init__(self, eps: float = 1e-12):
        # eps prevents log(0)
        self.eps = eps
        self._cache: dict = {}

    def forward(self, probs: np.ndarray, y: np.ndarray) -> float:
        """
        Parameters
        ----------
        probs : (batch, num_classes)  — softmax probabilities
        y     : (batch,)              — integer class labels

        Returns
        -------
        scalar mean cross-entropy loss
        """
        batch_size = probs.shape[0]
        # Pick the probability assigned to the correct class for each sample
        correct_probs = probs[np.arange(batch_size), y]  # (batch,)
        loss = -np.mean(np.log(correct_probs + self.eps))

        self._cache = {"probs": probs, "y": y}
        return float(loss)

    def backward(self) -> np.ndarray:
        """
        Returns the gradient of the loss w.r.t. the softmax input.
        Shape: (batch, num_classes)

        The math: d(CE)/d(z_i) = p_i - y_i
        where p_i is the softmax probability and y_i is the one-hot label.
        The batch dimension is NOT averaged here — network.py averages
        grad_W / grad_b over the batch during backward().
        """
        probs = self._cache["probs"]
        y     = self._cache["y"]
        num_classes = probs.shape[1]

        onehot = _to_onehot(y, num_classes)
        return probs - onehot   # (batch, num_classes)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """
    Classification accuracy.

    Parameters
    ----------
    probs : (batch, num_classes) — softmax probabilities
    y     : (batch,)             — integer class labels

    Returns
    -------
    float in [0, 1]
    """
    predictions = np.argmax(probs, axis=1)
    return float(np.mean(predictions == y))