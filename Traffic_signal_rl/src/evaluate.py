"""Compare saved traffic signal policies on matched, held-out arrivals."""

import argparse
from pathlib import Path

import numpy as np

from agent import DQNAgent
from env import TrafficSignalEnv
from train import RESULTS_DIR, WEIGHT_NAMES


EVALUATION_SEEDS = range(10_000, 10_050)
ARRIVAL_RATES = (0.3, 0.6, 0.9)


def queue_based_action(state, _step, _rng):
    """Switch to red when its queue is longer and the phase is unlocked."""
    phase = int(state[4])
    north_south = state[:2].sum()
    east_west = state[2:4].sum()
    green, red = (north_south, east_west) if phase == 0 else (east_west, north_south)
    if not state[6] and red > green:
        return 1 - phase
    return phase


BASELINES = {
    "Queue-based": queue_based_action,
    "Random": lambda _state, _step, rng: int(rng.integers(2)),
    "Always NS": lambda _state, _step, _rng: 0,
    "Fixed cycle 10": lambda _state, step, _rng: (step // 10) % 2,
    "Fixed cycle 20": lambda _state, step, _rng: (step // 20) % 2,
}


def load_checkpoint(path):
    agent = DQNAgent()
    with np.load(path) as checkpoint:
        for name in WEIGHT_NAMES:
            weight = checkpoint[name]
            if weight.shape != getattr(agent.online_net, name).shape or not np.isfinite(weight).all():
                raise ValueError(f"Invalid checkpoint weights for {name} in {path}")
            setattr(agent.online_net, name, weight)
        metadata = {
            name: checkpoint[name].item()
            for name in ("seed", "arrival_rate", "episode_length", "num_episodes")
        }
    return agent, metadata


def rollout(policy, seed, arrival_rate, episode_length):
    env = TrafficSignalEnv(arrival_rate=arrival_rate, episode_length=episode_length, seed=seed)
    rng = np.random.default_rng(seed + 100_000)
    states = [env.reset()]
    total_queue = 0

    for step in range(episode_length):
        state = states[-1]
        action = policy(state, step, rng)
        next_state, reward, done, _ = env.step(action)
        states.append(next_state)
        total_queue -= reward
        assert done == (step == episode_length - 1)
        assert -reward == next_state[:4].sum()
        if state[6]:
            assert next_state[4] == state[4]

    return total_queue / episode_length, np.array(states)


def compare_checkpoints(paths):
    policies = {}
    episode_lengths = set()
    for path in paths:
        agent, metadata = load_checkpoint(path)
        seed = metadata["seed"]
        name = f"DQN seed {seed}"
        if seed in EVALUATION_SEEDS or name in policies:
            raise ValueError(f"Expected distinct training seeds outside the evaluation seeds. Got {seed}.")
        episode_lengths.add(metadata["episode_length"])
        policies[name] = lambda state, _step, _rng, model=agent: model.act(state, greedy=True)

    if len(episode_lengths) != 1:
        raise ValueError("Expected checkpoints trained with the same episode length.")
    episode_length = episode_lengths.pop()
    policies.update(BASELINES)

    print(f"{len(EVALUATION_SEEDS)} matched evaluation episodes per arrival rate, {episode_length} steps each.")
    print("Mean total queued vehicles per timestep (lower is better).")
    print(f"{'Policy':<18}" + "".join(f"{rate:>9.2f}" for rate in ARRIVAL_RATES))
    for name, policy in policies.items():
        means = [
            np.mean([rollout(policy, seed, rate, episode_length)[0] for seed in EVALUATION_SEEDS])
            for rate in ARRIVAL_RATES
        ]
        print(f"{name:<18}" + "".join(f"{mean:>9.2f}" for mean in means))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoints", type=Path, nargs="*", default=[Path(RESULTS_DIR) / "checkpoint.npz"],
        help="Checkpoint files to compare against the baselines",
    )
    compare_checkpoints(parser.parse_args().checkpoints)
