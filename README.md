# Machine Learning Portfolio

Four projects covering NumPy neural networks, reinforcement learning, and predictive modelling on retail transaction data.

| Project | What it demonstrates | Result |
| --- | --- | --- |
| [Neural Network from Scratch](neural_net_from_scratch/Readme.MD) | Implements forward passes, backpropagation, and mini-batch training in NumPy for MNIST digit classification. | A fresh 20-epoch run reached **98.30%** test accuracy. [Training notebook](neural_net_from_scratch/notebooks/exploration.ipynb) |
| [Snake DQN](snake_rl/README.MD) | Trains a NumPy Deep Q-Network with experience replay and a target network to play Snake. | The saved agent averaged **27.7** pieces of food per game across 20 seeded games. [Analysis notebook](snake_rl/notebooks/training_analysis.ipynb) · [Demo](snake_rl/results/demo.gif) |
| [Traffic Signal Control](Traffic_signal_rl/README.md) | Compares three trained DQNs with rule-based controllers at a simulated intersection using matched vehicle arrivals. | At the default load, the best DQNs averaged **6.02** queued vehicles per timestep versus **6.12** for the queue-based rule. The rule led at light and heavy loads. |
| [E-commerce Repeat Purchases](data_science_project/README.md) | Builds customer features from purchase history and compares logistic regression with a recency baseline on later scoring dates. | Average precision increased from **0.346 to 0.546** in October and **0.448 to 0.641** in November. [Modelling notebook](data_science_project/notebooks/04_modelling.ipynb) |

Each project README explains how to run the experiment and reproduce its evaluation.
