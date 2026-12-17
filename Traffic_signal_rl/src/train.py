"""
Training script for Traffic Signal DQN
---------------------------------------
Ties env.py + agent.py together. Runs training for N episodes,
logs reward/epsilon/loss per episode, and saves results to results/.

Usage:
    python train.py
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import TrafficSignalEnv
from agent import DQNAgent

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
WEIGHT_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")


def train(
    num_episodes=1000,
    episode_length=500,
    seed=0,
    print_every=50,
    arrival_rate=0.6,
    results_dir=RESULTS_DIR,
):
    os.makedirs(results_dir, exist_ok=True)

    env = TrafficSignalEnv(episode_length=episode_length, seed=seed, arrival_rate=arrival_rate)
    agent = DQNAgent(state_dim=7, action_dim=2, seed=seed)

    episode_rewards = []
    episode_avg_losses = []
    epsilons = []

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0
        ep_losses = []

        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)
            state = next_state
            ep_reward += reward

        agent.decay_epsilon()

        episode_rewards.append(ep_reward)
        episode_avg_losses.append(np.mean(ep_losses) if ep_losses else np.nan)
        epsilons.append(agent.epsilon)

        if (ep + 1) % print_every == 0:
            recent_avg = np.mean(episode_rewards[-print_every:])
            print(
                f"Episode {ep + 1}/{num_episodes} | "
                f"avg_reward(last {print_every})={recent_avg:.1f} | "
                f"epsilon={agent.epsilon:.3f}"
            )

    # Save metrics
    np.save(os.path.join(results_dir, "episode_rewards.npy"), np.array(episode_rewards))
    np.save(os.path.join(results_dir, "episode_avg_losses.npy"), np.array(episode_avg_losses))
    np.save(os.path.join(results_dir, "epsilons.npy"), np.array(epsilons))
    np.savez(
        os.path.join(results_dir, "checkpoint.npz"),
        **{name: getattr(agent.online_net, name) for name in WEIGHT_NAMES},
        arrival_rate=arrival_rate,
        episode_length=episode_length,
        num_episodes=num_episodes,
        seed=seed,
    )

    return agent, env, episode_rewards, episode_avg_losses, epsilons


def evaluate(agent, env, num_episodes=10):
    """Greedy (epsilon=0) evaluation, no exploration, no learning."""
    eval_rewards = []
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action = agent.act(state, greedy=True)
            state, reward, done, _ = env.step(action)
            ep_reward += reward
        eval_rewards.append(ep_reward)
    return eval_rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the traffic signal DQN.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for training")
    parser.add_argument(
        "--output-dir",
        help="Directory for checkpoint and metrics (defaults to a seed-specific path)",
    )
    args = parser.parse_args()
    default_dir = RESULTS_DIR if args.seed == 0 else os.path.join(RESULTS_DIR, f"seed_{args.seed}")
    results_dir = args.output_dir or default_dir

    print("Starting training...\n")
    agent, env, rewards, losses, epsilons = train(seed=args.seed, results_dir=results_dir)

    print("\nTraining complete. Running greedy evaluation (10 episodes)...")
    eval_rewards = evaluate(agent, env, num_episodes=10)
    print(f"Greedy eval rewards: {eval_rewards}")
    print(f"Greedy eval mean: {np.mean(eval_rewards):.1f}")

    print(f"\nResults saved to {os.path.abspath(results_dir)}")
    print("Files: episode_rewards.npy, episode_avg_losses.npy, epsilons.npy, checkpoint.npz")
