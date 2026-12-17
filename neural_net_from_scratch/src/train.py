"""
train.py
--------
Mini-batch training loop for NeuralNetwork on MNIST.

Features:
    • Mini-batch SGD with momentum + L2 weight decay
    • Step-based learning rate decay
    • Per-epoch train loss, train accuracy, val accuracy
    • Results saved to results/ as loss_curve.png and accuracy.png

Usage:
    python train.py
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless — no display required
import matplotlib.pyplot as plt

# Make sure src/ is on the path when run from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from network  import Layer, NeuralNetwork
from losses   import CrossEntropyLoss, accuracy


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_mnist():
    """
    Load MNIST via keras (only used for data; no keras model is built).
    Falls back to sklearn if keras is unavailable.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test
        X: float32 arrays of shape (N, 784), values in [0, 1]
        y: int32 arrays of shape (N,), values in {0, …, 9}
    """
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
    except ImportError:
        try:
            from keras.datasets import mnist
            (X_train, y_train), (X_test, y_test) = mnist.load_data()
        except ImportError:
            raise ImportError(
                "MNIST loader requires tensorflow or keras.\n"
                "Install with:  pip install tensorflow\n"
                "Or swap in any (N,784) float array and (N,) int labels."
            )

    # Flatten 28×28 → 784 and normalise to [0, 1]
    X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0
    X_test  = X_test.reshape(-1, 784).astype(np.float32) / 255.0
    y_train = y_train.astype(np.int32)
    y_test  = y_test.astype(np.int32)

    # Carve out a validation split (last 10 000 of train)
    X_val,   y_val   = X_train[-10_000:], y_train[-10_000:]
    X_train, y_train = X_train[:-10_000], y_train[:-10_000]

    print(
        f"Loaded MNIST: train={X_train.shape[0]}, "
        f"val={X_val.shape[0]}, test={X_test.shape[0]}"
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    net: NeuralNetwork,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    *,
    epochs:       int   = 20,
    batch_size:   int   = 128,
    lr:           float = 0.1,
    momentum:     float = 0.9,
    weight_decay: float = 1e-4,
    lr_decay:     float = 0.5,      # multiply lr by this factor …
    lr_decay_every: int = 5,        # … every N epochs
    results_dir:  str   = "../results",
) -> dict:
    """
    Train `net` for `epochs` epochs using mini-batch SGD.

    Returns a history dict with keys:
        train_loss, train_acc, val_acc  (lists, one entry per epoch)
    """
    os.makedirs(results_dir, exist_ok=True)
    loss_fn = CrossEntropyLoss()
    n = X_train.shape[0]
    rng = np.random.default_rng(seed=0)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    current_lr = lr

    for epoch in range(1, epochs + 1):

        # --- LR decay -------------------------------------------------------
        if epoch > 1 and (epoch - 1) % lr_decay_every == 0:
            current_lr *= lr_decay
            print(f"  [lr decay] → {current_lr:.5f}")

        # --- Shuffle training data ------------------------------------------
        perm = rng.permutation(n)
        X_shuf, y_shuf = X_train[perm], y_train[perm]

        epoch_loss, epoch_acc = 0.0, 0.0
        num_batches = 0

        # --- Mini-batch loop ------------------------------------------------
        for start in range(0, n, batch_size):
            X_batch = X_shuf[start : start + batch_size]
            y_batch = y_shuf[start : start + batch_size]

            # Forward
            probs = net.forward(X_batch)

            # Loss + accuracy
            batch_loss = loss_fn.forward(probs, y_batch)
            batch_acc  = accuracy(probs, y_batch)

            # Backward
            grad = loss_fn.backward()
            net.backward(grad)

            # Update
            net.update(current_lr, momentum=momentum, weight_decay=weight_decay)

            epoch_loss += batch_loss
            epoch_acc  += batch_acc
            num_batches += 1

        # --- Epoch metrics --------------------------------------------------
        epoch_loss /= num_batches
        epoch_acc  /= num_batches

        # Validation (no gradient needed — just forward pass)
        val_probs = net.forward(X_val)
        val_acc   = accuracy(val_probs, y_val)

        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:>3}/{epochs}  |  "
            f"loss: {epoch_loss:.4f}  |  "
            f"train acc: {epoch_acc:.4f}  |  "
            f"val acc: {val_acc:.4f}"
        )

    # --- Save plots ---------------------------------------------------------
    _plot_history(history, results_dir)
    return history


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_history(history: dict, results_dir: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["train_loss"], marker="o", markersize=3, label="Train loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "loss_curve.png"), dpi=150)
    plt.close(fig)

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["train_acc"], marker="o", markersize=3, label="Train acc")
    ax.plot(epochs, history["val_acc"],   marker="s", markersize=3, label="Val acc")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "accuracy.png"), dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to {results_dir}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist()

    net = NeuralNetwork([
        Layer(784, 256, activation="relu"),
        Layer(256,  64, activation="relu"),
        Layer( 64,  10, activation="softmax"),
    ])
    net.summary()

    history = train(
        net,
        X_train, y_train,
        X_val,   y_val,
        epochs=20,
        batch_size=128,
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        lr_decay=0.5,
        lr_decay_every=5,
    )

    # Final test evaluation
    test_probs = net.forward(X_test)
    test_acc   = accuracy(test_probs, y_test)
    print(f"\nTest accuracy: {test_acc:.4f}")