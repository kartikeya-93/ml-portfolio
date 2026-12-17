"""
network.py
----------
Core building blocks:

    Layer          — a single fully-connected layer (weights, bias, activation)
    NeuralNetwork  — stack of Layers with forward pass, backward pass, and
                     parameter update (SGD with optional momentum)

Design goals
    • Pure NumPy — no autograd, no frameworks.
    • Explicit cache: every forward pass stores the values needed for backprop.
    • Easy to extend: swap activations, add layers, change init schemes.

Typical usage
    >>> net = NeuralNetwork([
    ...     Layer(784, 128, activation="relu"),
    ...     Layer(128,  64, activation="relu"),
    ...     Layer( 64,  10, activation="softmax"),
    ... ])
    >>> probs  = net.forward(X_batch)          # (batch, 10)
    >>> grads  = net.backward(d_loss)          # populates layer.grad_* caches
    >>> net.update(lr=0.01)                    # SGD step
"""

import numpy as np
from activations import get_activation


class Layer:
    """
    A single fully-connected (dense) layer.

    Parameters
    ----------
    in_features  : int   — number of input neurons
    out_features : int   — number of output neurons
    activation   : str   — name passed to get_activation() ("relu", "sigmoid", "softmax")
    init         : str   — weight initialisation scheme ("he" or "xavier")
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "relu",
        init: str = "he",
    ):
        self.in_features  = in_features
        self.out_features = out_features
        self.activation_name = activation

        self.act_fn, self.act_backward = get_activation(activation)

        # --- Weight initialisation -------------------------------------------
        # He   (Kaiming): good default for ReLU — keeps variance stable
        # Xavier (Glorot): better for sigmoid/tanh
        if init == "he" or (init == "auto" and activation == "relu"):
            std = np.sqrt(2.0 / in_features)
        else:  # xavier
            std = np.sqrt(1.0 / in_features)

        rng = np.random.default_rng(seed=None)
        self.W = rng.normal(0, std, size=(in_features, out_features))  # (in, out)
        self.b = np.zeros((1, out_features))                            # (1, out)

        # --- Gradient accumulators (populated during backward) ---------------
        self.grad_W: np.ndarray | None = None
        self.grad_b: np.ndarray | None = None

        # --- Momentum buffers (populated on first update if momentum > 0) ----
        self.vel_W = np.zeros_like(self.W)
        self.vel_b = np.zeros_like(self.b)

        # --- Forward-pass cache (needed for backprop) ------------------------
        self._cache: dict = {}

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, A_in: np.ndarray) -> np.ndarray:
        """
        Compute the layer output.

        A_in  : (batch, in_features)
        returns: (batch, out_features)  — post-activation
        """
        Z = A_in @ self.W + self.b          # linear combination
        A_out = self.act_fn(Z)              # activation

        # Cache everything needed for the backward pass
        self._cache = {"A_in": A_in, "Z": Z}

        return A_out

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, dA_out: np.ndarray) -> np.ndarray:
        """
        Backpropagate gradients through this layer.

        dA_out : upstream gradient, shape (batch, out_features)
                 For the output softmax+CE layer this is already (probs - y).
        returns: dA_in — gradient to pass to the previous layer,
                 shape (batch, in_features)
        """
        A_in = self._cache["A_in"]
        Z    = self._cache["Z"]
        batch_size = A_in.shape[0]

        # --- Gradient through activation ------------------------------------
        if self.act_backward is not None:
            # element-wise multiply upstream gradient by local derivative
            dZ = dA_out * self.act_backward(Z)   # (batch, out)
        else:
            # Softmax output layer: gradient already collapsed by loss
            dZ = dA_out

        # --- Parameter gradients (averaged over batch) ----------------------
        self.grad_W = (A_in.T @ dZ) / batch_size   # (in, out)
        self.grad_b = dZ.mean(axis=0, keepdims=True) # (1, out)

        # --- Gradient for previous layer ------------------------------------
        dA_in = dZ @ self.W.T                       # (batch, in)
        return dA_in

    # ------------------------------------------------------------------
    # Parameter update (called by NeuralNetwork.update)
    # ------------------------------------------------------------------

    def _apply_update(self, lr: float, momentum: float = 0.0, weight_decay: float = 0.0):
        """SGD with optional momentum and L2 weight decay."""
        if self.grad_W is None:
            raise RuntimeError("backward() must be called before update().")

        # L2 regularisation: add λ·W to gradient
        grad_W = self.grad_W + weight_decay * self.W

        if momentum > 0:
            self.vel_W = momentum * self.vel_W - lr * grad_W
            self.vel_b = momentum * self.vel_b - lr * self.grad_b
            self.W += self.vel_W
            self.b += self.vel_b
        else:
            self.W -= lr * grad_W
            self.b -= lr * self.grad_b

    def __repr__(self) -> str:
        return (
            f"Layer({self.in_features} → {self.out_features}, "
            f"activation={self.activation_name!r})"
        )


# ---------------------------------------------------------------------------
# NeuralNetwork
# ---------------------------------------------------------------------------

class NeuralNetwork:
    """
    A stack of fully-connected layers.

    Parameters
    ----------
    layers : list[Layer]  — ordered list, input → output

    Example
    -------
    >>> net = NeuralNetwork([
    ...     Layer(784, 256, activation="relu"),
    ...     Layer(256,  64, activation="relu"),
    ...     Layer( 64,  10, activation="softmax"),
    ... ])
    """

    def __init__(self, layers: list[Layer]):
        if not layers:
            raise ValueError("NeuralNetwork requires at least one Layer.")
        self.layers = layers

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Run input through all layers.

        X       : (batch, input_dim)
        returns : (batch, output_dim) — raw output of the last layer
        """
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, grad_output: np.ndarray) -> None:
        """
        Backpropagate gradient from the loss through all layers (in reverse).

        grad_output : gradient of the loss w.r.t. the network output,
                      shape (batch, output_dim).
                      For softmax + cross-entropy this is (probs - y_onehot).
        """
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # ------------------------------------------------------------------
    # Parameter update
    # ------------------------------------------------------------------

    def update(
        self,
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        """Apply SGD update to every layer."""
        for layer in self.layers:
            layer._apply_update(lr, momentum=momentum, weight_decay=weight_decay)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class index with highest probability."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def summary(self) -> None:
        """Print a layer-by-layer summary."""
        total_params = 0
        print("=" * 50)
        print(f"{'NeuralNetwork Summary':^50}")
        print("=" * 50)
        for i, layer in enumerate(self.layers):
            params = layer.W.size + layer.b.size
            total_params += params
            print(f"  [{i}] {layer}  |  params: {params:,}")
        print("-" * 50)
        print(f"  Total trainable parameters: {total_params:,}")
        print("=" * 50)

    def __repr__(self) -> str:
        layer_str = "\n  ".join(repr(l) for l in self.layers)
        return f"NeuralNetwork(\n  {layer_str}\n)"