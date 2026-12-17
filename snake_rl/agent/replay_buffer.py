"""
replay_buffer.py

Fixed-capacity memory of past experiences, used to break the correlation
between consecutive steps during DQN training (see training loop trace).

Public interface:
    push(state, action, reward, next_state, done)  -> store one experience
    sample(batch_size)                             -> random batch, as np arrays
    __len__()                                       -> current number of stored experiences
"""

import numpy as np
import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        # deque with maxlen automatically drops the oldest entry
        # once capacity is exceeded (FIFO eviction).
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Store one experience tuple."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Randomly sample `batch_size` experiences (without replacement).
        Returns 5 separate np arrays, ready for batched network ops:
            states, actions, rewards, next_states, dones
        """
        batch = random.sample(self.buffer, batch_size)

        # Unzip the list of tuples into 5 separate lists, then stack each
        # into its own array -- same idea as batching MNIST images/labels.
        states, actions, rewards, next_states, dones = zip(*batch)

        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)  # 1.0 if done else 0.0

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)