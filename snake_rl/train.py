"""
train.py

The full DQN training loop -- wires together SnakeEnv, ReplayBuffer, and
DQNAgent. This is the same loop we traced through conceptually:

    for episode:
        reset env
        while not done:
            choose_action (epsilon-greedy)
            step env
            push to replay buffer
            train_step on a sampled batch (once buffer has enough data)
            periodically sync target network
        decay epsilon

Saves:
    results/reward_curve.png  -- reward per episode over training
    results/weights.npz       -- trained main network weights
"""

import numpy as np
import matplotlib.pyplot as plt

from env.snake_env import SnakeEnv
from agent.replay_buffer import ReplayBuffer
from agent.dqn import DQNAgent


# ----------------------------------------------------------------------
# Hyperparameters / config
# ----------------------------------------------------------------------
NUM_EPISODES = 1000
GRID_SIZE = 20

BUFFER_CAPACITY = 100_000
MIN_BUFFER_SIZE = 1_000     # don't start training until buffer has this many experiences
BATCH_SIZE = 64

LEARNING_RATE = 0.001
GAMMA = 0.95

EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995       # multiplied into epsilon at the end of each episode

TARGET_SYNC_EVERY = 1000    # sync target network every N environment steps

PRINT_EVERY = 50            # log progress every N episodes


def train():
    env = SnakeEnv(grid_size=GRID_SIZE)
    buffer = ReplayBuffer(capacity=BUFFER_CAPACITY)
    agent = DQNAgent(state_size=11, action_size=3, lr=LEARNING_RATE, gamma=GAMMA)

    epsilon = EPSILON_START
    total_steps = 0
    episode_rewards = []

    for episode in range(1, NUM_EPISODES + 1):
        state = env.reset()
        done = False
        episode_reward = 0
        episode_losses = []

        while not done:
            # 1. Choose action (epsilon-greedy)
            action = agent.choose_action(state, epsilon)

            # 2. Step the environment
            next_state, reward, done = env.step(action)
            episode_reward += reward

            # 3. Store experience
            buffer.push(state, action, reward, next_state, done)

            # 4. Train on a sampled batch, once buffer has enough data
            if len(buffer) >= MIN_BUFFER_SIZE:
                states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE)
                loss = agent.train_step(states, actions, rewards, next_states, dones)
                episode_losses.append(loss)

            # 5. Move to next state
            state = next_state
            total_steps += 1

            # 6. Periodic target network sync
            if total_steps % TARGET_SYNC_EVERY == 0:
                agent.sync_target_network()

        # End of episode: decay epsilon
        epsilon = max(epsilon * EPSILON_DECAY, EPSILON_MIN)
        episode_rewards.append(episode_reward)

        if episode % PRINT_EVERY == 0:
            avg_reward = np.mean(episode_rewards[-PRINT_EVERY:])
            avg_loss = np.mean(episode_losses) if episode_losses else 0.0
            print(
                f"Episode {episode:5d} | "
                f"avg_reward(last {PRINT_EVERY})={avg_reward:6.2f} | "
                f"epsilon={epsilon:.3f} | "
                f"buffer={len(buffer):6d} | "
                f"last_loss={avg_loss:.4f}"
            )

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, alpha=0.3, label="Episode reward")
    # rolling average for a cleaner trend line
    window = 50
    if len(episode_rewards) >= window:
        rolling_avg = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(episode_rewards)), rolling_avg, label=f"{window}-episode avg")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Snake DQN Training Reward Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/reward_curve.png")
    print("Saved reward curve to results/reward_curve.png")

    np.savez(
        "results/weights.npz",
        W1=agent.main_network.W1, b1=agent.main_network.b1,
        W2=agent.main_network.W2, b2=agent.main_network.b2,
        W3=agent.main_network.W3, b3=agent.main_network.b3,
    )
    print("Saved trained weights to results/weights.npz")

    return agent, episode_rewards


if __name__ == "__main__":
    train()