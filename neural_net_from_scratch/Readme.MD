# Neural Network from Scratch — MNIST Digit Classification

A fully-connected neural network built using only NumPy. No PyTorch, no TensorFlow model — every forward pass, backpropagation step, and weight update is written by hand.

The NumPy classifier reached **98.30% test accuracy** after 20 epochs on MNIST in a fresh run.

---

## Why build this?

Understanding a neural network means being able to implement one without a framework doing the work for you. This project builds every component from scratch:

- Activation functions and their derivatives
- Forward pass through stacked layers
- Backpropagation via the chain rule
- Mini-batch SGD with momentum and weight decay

---

## Architecture

```
Input (784)  →  Dense(256, ReLU)  →  Dense(64, ReLU)  →  Dense(10, Softmax)
```

| Layer | Input | Output | Parameters |
|-------|-------|--------|------------|
| Dense 0 | 784 | 256 | 200,960 |
| Dense 1 | 256 | 64  | 16,448  |
| Dense 2 | 64  | 10  | 650     |
| **Total** | | | **218,058** |

**Weight init:** He initialisation for ReLU layers (keeps gradient variance stable with depth).

**Optimiser:** SGD with momentum (0.9) and L2 weight decay (1e-4).

**Learning rate:** 0.1, decayed by 0.5× every 5 epochs.

---

## Project structure

```
neural_net_from_scratch/
│
├── src/
│   ├── activations.py   # ReLU, Sigmoid, Softmax — forward + backward
│   ├── network.py       # Layer and NeuralNetwork classes
│   ├── losses.py        # Cross-entropy loss, accuracy metric
│   └── train.py         # Training loop, data loading, plots
│
├── notebooks/
│   └── exploration.ipynb
│
├── results/
│   ├── loss_curve.png
│   └── accuracy.png
│
├── Requirements.txt
└── Readme.MD
```

---

## How to run

**1. Install dependencies from the `neural_net_from_scratch/` directory**

```bash
python -m pip install -r Requirements.txt
```

**2. Train**
```bash
cd src
python train.py
```

Selected output from that run

```
Loaded MNIST: train=50000, val=10000, test=10000

Epoch   1/20  |  loss: 0.2762  |  train acc: 0.9149  |  val acc: 0.9619
Epoch   5/20  |  loss: 0.0440  |  train acc: 0.9885  |  val acc: 0.9727
Epoch  10/20  |  loss: 0.0048  |  train acc: 0.9989  |  val acc: 0.9816
Epoch  20/20  |  loss: 0.0024  |  train acc: 1.0000  |  val acc: 0.9823

Test accuracy: 0.9830
```

The first run downloads MNIST if it is missing from the Keras cache. Plots are saved to `results/` in the project directory. Accuracy varies with the network's random initialization.

---

## Key implementation details

### Softmax + cross-entropy gradient shortcut

Rather than computing the full Jacobian of softmax and multiplying by the cross-entropy gradient separately, the two combine to a clean closed form:

```
d(Loss)/d(z) = probs - one_hot(y)
```

This is mathematically exact and numerically stable. It's computed directly in `losses.py` and passed straight into `net.backward()`.

### Forward-pass caching

Each `Layer` caches its pre-activation output `Z` and input `A_in` during `forward()`. These are reused in `backward()` to compute gradients — the same values the chain rule needs.

### Mini-batch SGD with momentum

Rather than updating weights after every single sample (slow, noisy) or after the full dataset (too much memory), training uses mini-batches of 128 samples. Momentum accumulates a velocity term that smooths out noisy gradient directions and speeds up learning in consistent ones.

---

## Results

| Metric | Value |
|--------|-------|
| Test accuracy in the 20-epoch run | 98.30% |
| Epochs | 20 |
| Batch size | 128 |

The [exploration notebook](notebooks/exploration.ipynb) includes a saved five-epoch run with **97.49% test accuracy**. To run it interactively, install JupyterLab in the same Python environment and launch it from the project directory with `python -m jupyterlab notebooks/exploration.ipynb`.

---

## Concepts demonstrated

- Forward and backward pass through a multi-layer network
- Chain rule / backpropagation by hand
- He weight initialisation
- Numerically stable softmax and sigmoid
- Mini-batch SGD with momentum and L2 regularisation
- Learning rate decay
- Train / validation / test split

---

## What's next

The next project in this portfolio applies these same ideas to a reinforcement learning setting — a traffic signal controller trained with Deep Q-Networks (DQN), where the network learns from environment interaction rather than a labelled dataset.
