"""
dqn.py

The Q-network (plain NumPy MLP, same style as Project 1's MNIST network)
plus the DQNAgent class that ties together:
  - forward pass (predict Q-values)
  - action selection (epsilon-greedy)
  - the Bellman learning update (train_step)
  - target network sync

Network architecture: 11 -> 64 -> 64 -> 3
  input:  11-value state vector
  output: 3 raw Q-values (straight, right, left) -- no softmax, this is regression
"""

import numpy as np


class QNetwork:
    """Plain NumPy MLP. ReLU hidden layers, linear output (raw Q-values)."""

    def __init__(self, input_size=11, hidden_size=64, output_size=3, seed=None):
        if seed is not None:
            np.random.seed(seed)

        # He initialization (good default for ReLU networks)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden_size)

        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(hidden_size)

        self.W3 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b3 = np.zeros(output_size)

    def forward(self, x):
        """
        x: (batch, input_size)
        Returns Q-values: (batch, output_size)
        Caches intermediate values on self for use in backward().
        """
        self.x = x

        self.z1 = x @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(0, self.z2)  # ReLU

        self.z3 = self.a2 @ self.W3 + self.b3  # linear output -- raw Q-values

        return self.z3

    def backward(self, grad_output, lr):
        """
        grad_output: (batch, output_size) -- gradient of loss w.r.t. network output (z3)
        Standard backprop, same mechanics as Project 1, just no softmax at the end.
        Updates weights in place via plain SGD.
        """
        batch_size = grad_output.shape[0]

        # --- Layer 3 (output) gradients ---
        dW3 = self.a2.T @ grad_output / batch_size
        db3 = np.mean(grad_output, axis=0)
        da2 = grad_output @ self.W3.T

        # --- Layer 2 gradients (through ReLU) ---
        dz2 = da2 * (self.z2 > 0)  # ReLU derivative: 1 where z2>0, else 0
        dW2 = self.a1.T @ dz2 / batch_size
        db2 = np.mean(dz2, axis=0)
        da1 = dz2 @ self.W2.T

        # --- Layer 1 gradients (through ReLU) ---
        dz1 = da1 * (self.z1 > 0)
        dW1 = self.x.T @ dz1 / batch_size
        db1 = np.mean(dz1, axis=0)

        # --- SGD update ---
        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def copy_weights_from(self, other):
        """Used to sync the target network from the main network."""
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()
        self.W3, self.b3 = other.W3.copy(), other.b3.copy()


class DQNAgent:
    def __init__(self, state_size=11, action_size=3, lr=0.001, gamma=0.95, seed=None):
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma  # discount factor

        # Main network: trained every step
        self.main_network = QNetwork(state_size, 64, action_size, seed=seed)

        # Target network: frozen copy, synced periodically (see sync_target_network)
        self.target_network = QNetwork(state_size, 64, action_size, seed=seed)
        self.target_network.copy_weights_from(self.main_network)

    def choose_action(self, state, epsilon):
        """
        Epsilon-greedy action selection.
        state: (state_size,) single state vector
        Returns: int action (0=straight, 1=right, 2=left)
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.action_size)

        # Exploit: pick the action with highest predicted Q-value
        state_batch = state.reshape(1, -1)  # network expects (batch, input_size)
        q_values = self.main_network.forward(state_batch)
        return int(np.argmax(q_values[0]))

    def train_step(self, states, actions, rewards, next_states, dones):
        """
        One Bellman update on a sampled batch from the replay buffer.

        states, next_states: (batch, state_size)
        actions: (batch,) int
        rewards: (batch,) float
        dones:   (batch,) float, 1.0 if episode ended else 0.0
        """
        batch_size = states.shape[0]

        # 1. Predict current Q-values for the states we saw (main network)
        current_q = self.main_network.forward(states)  # (batch, action_size)

        # 2. Predict next-state Q-values using the TARGET network (stability)
        next_q = self.target_network.forward(next_states)  # (batch, action_size)
        max_next_q = np.max(next_q, axis=1)  # best possible future value, per sample

        # 3. Bellman target -- if done, there is no future, so target = reward only
        targets = rewards + self.gamma * max_next_q * (1 - dones)

        # 4. Build the full target matrix: identical to current_q, except we
        #    overwrite only the action-taken column with the real target.
        #    (see masking explanation -- this makes untaken actions contribute 0 loss)
        target_q = current_q.copy()
        target_q[np.arange(batch_size), actions] = targets

        # 5. MSE loss gradient: d(loss)/d(prediction) = 2*(prediction - target) / N
        #    We fold the 2/N constant into the learning rate via backward()'s /batch_size,
        #    so here we just pass (prediction - target).
        grad_output = (current_q - target_q)

        # 6. Backprop through the main network only (target network never trains directly)
        self.main_network.backward(grad_output, self.lr)

        # Return the loss value for logging/plotting (reward_curve.png etc.)
        loss = np.mean((current_q - target_q) ** 2)
        return loss

    def sync_target_network(self):
        """Copy main network weights into the target network. Call periodically."""
        self.target_network.copy_weights_from(self.main_network)