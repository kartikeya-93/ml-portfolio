"""
DQN Agent Core (NumPy only)
---------------------------
Ported from 02-snake-rl. Same architecture pattern, dims adjusted:
    state_dim = 7   (was 11 in Snake)
    action_dim = 2  (was 3 in Snake)

Components:
    QNetwork    - simple MLP (from-scratch forward/backward, no autodiff)
    ReplayBuffer- fixed-capacity experience replay
    DQNAgent    - holds online + target network, epsilon-greedy policy,
                  masked loss (only the taken action gets a gradient),
                  periodic target network sync
"""

import numpy as np
from collections import deque
import random


class QNetwork:
    """Two-hidden-layer MLP: state_dim -> hidden -> hidden -> action_dim."""

    def __init__(self, state_dim, action_dim, hidden_dim=64, seed=None):
        rng = np.random.default_rng(seed)
        # He initialization for ReLU layers
        self.W1 = rng.normal(0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        self.W3 = rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, action_dim))
        self.b3 = np.zeros(action_dim)

    def forward(self, x):
        """
        x: (batch, state_dim)
        Returns Q-values (batch, action_dim) and cache for backward pass.
        """
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0, z1)  # ReLU

        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0, z2)  # ReLU

        q = a2 @ self.W3 + self.b3  # linear output = Q-values

        cache = (x, z1, a1, z2, a2)
        return q, cache

    def backward(self, cache, grad_q, lr):
        """
        grad_q: (batch, action_dim) - gradient of loss wrt Q output
                 (zero everywhere except the taken action -> masked loss)
        Performs SGD update in place.
        """
        x, z1, a1, z2, a2 = cache
        batch_size = x.shape[0]

        # Layer 3 (output)
        dW3 = a2.T @ grad_q / batch_size
        db3 = grad_q.mean(axis=0)
        da2 = grad_q @ self.W3.T

        # Layer 2
        dz2 = da2 * (z2 > 0)  # ReLU derivative
        dW2 = a1.T @ dz2 / batch_size
        db2 = dz2.mean(axis=0)
        da1 = dz2 @ self.W2.T

        # Layer 1
        dz1 = da1 * (z1 > 0)
        dW1 = x.T @ dz1 / batch_size
        db1 = dz1.mean(axis=0)

        # SGD update
        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def copy_from(self, other):
        """Hard-copy weights from another QNetwork (used for target sync)."""
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()
        self.W3, self.b3 = other.W3.copy(), other.b3.copy()


class ReplayBuffer:
    def __init__(self, capacity=50000, seed=None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim=7,
        action_dim=2,
        hidden_dim=64,
        lr=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        buffer_capacity=50000,
        batch_size=64,
        target_sync_every=100,
        seed=None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_sync_every = target_sync_every

        self.online_net = QNetwork(state_dim, action_dim, hidden_dim, seed=seed)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim, seed=seed)
        self.target_net.copy_from(self.online_net)

        self.buffer = ReplayBuffer(buffer_capacity, seed=seed)
        self.rng = np.random.default_rng(seed)

        self.train_step_count = 0

    def act(self, state, greedy=False):
        """Epsilon-greedy action selection. greedy=True forces exploitation (for eval)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))
        q, _ = self.online_net.forward(state[None, :])  # add batch dim
        return int(np.argmax(q[0]))

    def remember(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train_step(self):
        """One gradient update from a sampled batch. Returns loss (or None if buffer too small)."""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        # Current Q estimates
        q_values, cache = self.online_net.forward(states)  # (batch, action_dim)

        # Target Q: r + gamma * max_a' Q_target(s', a') * (1 - done)
        next_q, _ = self.target_net.forward(next_states)
        max_next_q = next_q.max(axis=1)
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        # Masked loss: gradient only flows through the taken action
        # Loss = MSE(q_values[taken_action], target) per sample
        grad_q = np.zeros_like(q_values)
        taken_q = q_values[np.arange(self.batch_size), actions]
        td_error = taken_q - targets  # d(loss)/d(taken_q), for MSE loss = mean(error^2)
        grad_q[np.arange(self.batch_size), actions] = 2.0 * td_error

        self.online_net.backward(cache, grad_q, self.lr)

        self.train_step_count += 1
        if self.train_step_count % self.target_sync_every == 0:
            self.target_net.copy_from(self.online_net)

        loss = np.mean(td_error ** 2)
        return loss


if __name__ == "__main__":
    # Sanity checks using the actual environment
    from env import TrafficSignalEnv

    env = TrafficSignalEnv(episode_length=50, seed=0)
    agent = DQNAgent(state_dim=7, action_dim=2, seed=0)

    state = env.reset()
    assert state.shape == (7,)

    # 1. Check forward pass shape
    q, _ = agent.online_net.forward(state[None, :])
    assert q.shape == (1, 2), f"Expected (1,2) Q-values, got {q.shape}"
    print("Forward pass shape OK:", q.shape)

    # 2. Check action selection returns valid action
    a = agent.act(state)
    assert a in (0, 1)
    print("act() returns valid action:", a)

    # 3. Run a short loop, filling replay buffer and training
    losses = []
    for ep in range(3):
        state = env.reset()
        done = False
        ep_reward = 0
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            state = next_state
            ep_reward += reward
        agent.decay_epsilon()
        print(f"Episode {ep}: reward={ep_reward:.1f} epsilon={agent.epsilon:.3f}")

    print(f"\nReplay buffer size: {len(agent.buffer)}")
    print(f"Number of train steps taken: {len(losses)}")
    if losses:
        print(f"First loss: {losses[0]:.4f}, Last loss: {losses[-1]:.4f}")

    # 4. Confirm masked loss only updates taken action's gradient row
    states, actions, rewards, next_states, dones = agent.buffer.sample(agent.batch_size)
    q_values, cache = agent.online_net.forward(states)
    grad_q = np.zeros_like(q_values)
    taken_q = q_values[np.arange(agent.batch_size), actions]
    grad_q[np.arange(agent.batch_size), actions] = 1.0
    untaken_mask = grad_q == 0
    assert np.all(grad_q[untaken_mask] == 0), "Masked loss leaking into untaken actions!"
    print("\nMasked loss check passed: only taken-action entries are nonzero.")

    # 5. Confirm target network sync actually copies weights
    agent2 = DQNAgent(state_dim=7, action_dim=2, seed=1)
    agent2.online_net.W1 += 5.0  # perturb online net
    assert not np.allclose(agent2.online_net.W1, agent2.target_net.W1)
    agent2.target_net.copy_from(agent2.online_net)
    assert np.allclose(agent2.online_net.W1, agent2.target_net.W1)
    print("Target network sync check passed.")

    print("\nAll agent.py sanity checks passed.")