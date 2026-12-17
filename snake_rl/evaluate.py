"""
evaluate.py

Loads the trained weights from results/weights.npz and runs the agent
GREEDILY (epsilon=0 -- no random exploration, always pick the best known action).

Does two things:
  1. Runs N episodes, prints score (food eaten) and total reward per episode,
     plus an average -- this is your "how good is the trained agent" metric.
  2. Records ONE episode as an animated GIF (results/demo.gif) so you can
     actually watch the agent play.
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from env.snake_env import SnakeEnv
from agent.dqn import DQNAgent


NUM_EVAL_EPISODES = 20
GRID_SIZE = 20
WEIGHTS_PATH = "results/weights.npz"
GIF_PATH = "results/demo.gif"


def load_trained_agent(path=WEIGHTS_PATH):
    agent = DQNAgent(state_size=11, action_size=3)
    with np.load(path) as data:
        agent.main_network.W1 = data["W1"]
        agent.main_network.b1 = data["b1"]
        agent.main_network.W2 = data["W2"]
        agent.main_network.b2 = data["b2"]
        agent.main_network.W3 = data["W3"]
        agent.main_network.b3 = data["b3"]

    return agent


def run_episode(env, agent, record_frames=False):
    """
    Runs one greedy episode (epsilon=0).
    Returns (score, total_reward, frames) where frames is a list of
    snake/food snapshots per step, only populated if record_frames=True.
    """
    state = env.reset()
    done = False
    total_reward = 0
    frames = []

    while not done:
        if record_frames:
            # Snapshot enough info to redraw this frame later
            frames.append((list(env.snake), env.food))

        action = agent.choose_action(state, epsilon=0.0)  # pure greedy, no exploration
        next_state, reward, done = env.step(action)
        total_reward += reward
        state = next_state

    if record_frames and env.food is None:
        frames.append((list(env.snake), env.food))

    score = len(env.snake) - 3  # snake starts at length 3; growth = food eaten
    return score, total_reward, frames


def save_gif(frames, grid_size, path):
    """Renders recorded frames as an animated GIF using matplotlib."""
    fig, ax = plt.subplots(figsize=(5, 5))

    def draw_frame(i):
        ax.clear()
        snake, food = frames[i]
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])

        # snake body
        xs = [p[0] for p in snake]
        ys = [p[1] for p in snake]
        ax.scatter(xs, ys, c="green", s=200, marker="s")
        # head highlighted
        ax.scatter([xs[0]], [ys[0]], c="darkgreen", s=220, marker="s")
        # food
        if food is not None:
            ax.scatter([food[0]], [food[1]], c="red", s=200, marker="o")

        ax.set_title(f"Step {i} | Length {len(snake)}")

    ani = animation.FuncAnimation(fig, draw_frame, frames=len(frames), interval=100)
    ani.save(path, writer="pillow")
    plt.close(fig)


def evaluate(seed=None):
    env = SnakeEnv(grid_size=GRID_SIZE, seed=seed)
    agent = load_trained_agent()

    scores = []
    rewards = []

    for episode in range(1, NUM_EVAL_EPISODES + 1):
        record = (episode == NUM_EVAL_EPISODES)  # record only the LAST episode for the gif
        score, total_reward, frames = run_episode(env, agent, record_frames=record)
        scores.append(score)
        rewards.append(total_reward)
        print(f"Episode {episode:3d} | score (food eaten) = {score:3d} | total_reward = {total_reward:.1f}")

        if record and len(frames) > 0:
            save_gif(frames, GRID_SIZE, GIF_PATH)
            print(f"Saved demo gif to {GIF_PATH}")

    print()
    print(f"Average score over {NUM_EVAL_EPISODES} episodes: {np.mean(scores):.2f}")
    print(f"Average reward over {NUM_EVAL_EPISODES} episodes: {np.mean(rewards):.2f}")
    print(f"Best score: {max(scores)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained Snake agent.")
    parser.add_argument("--seed", type=int, help="Seed for reproducible food placement")
    evaluate(seed=parser.parse_args().seed)
