# Snake RL — Deep Q-Network from Scratch

A Snake-playing agent trained with Deep Q-Learning (DQN), implemented entirely in
NumPy — no ML frameworks. Second project in a broader `ml-portfolio/` series,
following directly from a from-scratch neural network (MNIST) project.

![Demo](results/demo.gif)

## Overview

The agent learns to play Snake purely through trial and error — no labeled
data, no hand-coded strategy. It plays thousands of games, and gradually
learns which moves lead to survival and food through reward feedback alone.

## Design Decisions

**State representation — 11-value feature vector**, not a raw grid:
- 3 danger flags (collision risk: straight, right, left of current heading)
- 4 direction one-hot values (current heading: up/down/left/right)
- 4 food-direction flags (is food up/down/left/right of the head)

A feature vector was chosen over a raw grid + CNN because it reuses the same
MLP architecture as the neural-network-from-scratch project, and keeps the
input small and information-dense rather than requiring the network to learn
spatial structure from a full board image.

**Action space — 3 relative actions**: `straight`, `turn right`, `turn left`
(relative to current heading), rather than 4 absolute directions
(`up/down/left/right`). This makes instant self-reversal structurally
impossible, removing an entire class of trivial deaths the agent would
otherwise have to learn to avoid.

**Reward shaping**:
| Event | Reward |
|---|---|
| Eat food | +10 |
| Die (wall/self collision) | -10 |
| Move closer to food | +1 |
| Move farther from food | -1 |
| Step-limit exceeded (300 steps without eating) | -10 |

Pure sparse rewards (+1 food / -1 death only) were considered but rejected —
early training would have almost no learning signal, since a randomly-moving
snake rarely reaches food by chance. Light shaping gives the agent a reward
signal every step.

## Architecture

- **Network**: 11 → 64 → 64 → 3 MLP, ReLU hidden layers, linear output
  (raw Q-values, no softmax — this is regression, not classification)
- **Replay buffer**: fixed-capacity (100,000) deque, randomly sampled in
  batches of 64 to break correlation between consecutive game steps
- **Target network**: a frozen copy of the main network, synced every 1,000
  steps, used to compute stable Bellman targets
- **Loss**: masked MSE — only the Q-value for the action actually taken
  contributes to the gradient; the other two output values are left
  unchanged for that sample
- **Exploration**: epsilon-greedy, decaying from 1.0 → 0.01 (×0.995 per
  episode)

## Results

Trained for 1,000 episodes:

| Episode | Avg Reward (last 50) | Epsilon |
|---|---|---|
| 50 | -10.80 | 0.778 |
| 200 | 33.96 | 0.367 |
| 400 | 123.28 | 0.135 |
| 600 | 294.72 | 0.049 |
| 800 | 492.04 | 0.018 |
| 1000 | 509.98 | 0.010 |

See the [training reward curve](results/reward_curve.png) and the [training analysis notebook](notebooks/training_analysis.ipynb).

**Greedy evaluation of the included weights** (epsilon=0, 20 episodes, food-placement seed 0)

| Metric | Value |
|---|---|
| Average score (food eaten) | 27.70 |
| Average total reward | 624.80 |
| Best score | 42 |

The saved agent ate between 9 and 42 pieces of food across these episodes. A fresh 1,000-episode training run averaged 28.20 pieces of food in the same evaluation. Training uses random initialization and exploration, so scores can vary.

## Project Structure

```
snake_rl/
├── env/
│   └── snake_env.py       # game logic, state vector, reward shaping
├── agent/
│   ├── dqn.py              # Q-network + Bellman update + target network
│   └── replay_buffer.py    # experience replay
├── notebooks/
│   └── training_analysis.ipynb
├── results/
│   ├── reward_curve.png
│   ├── demo.gif
│   └── weights.npz
├── tests/
│   └── test_snake_env.py
├── train.py                 # training loop
├── evaluate.py               # greedy evaluation + gif recording
├── requirements.txt
└── README.MD
```

## Running It

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python evaluate.py --seed 0
```

Run these commands from the project directory. The evaluator loads the included weights and rewrites `results/demo.gif`. To retrain for 1,000 episodes, run `python train.py`. Training replaces `results/weights.npz` and `results/reward_curve.png`.

## Key Learnings

- RL agents generate their own training data through environment interaction
  — no external dataset is needed, unlike supervised learning.
- Sparse rewards alone are insufficient for stable training in an environment
  like Snake; light reward shaping and a step-limit cutoff prevent degenerate
  behaviors (e.g., the snake circling forever without eating).
- In DQN, only the action actually taken receives a gradient signal per
  training sample — this required explicitly masking the loss so the other
  action outputs are left untouched.
- A target network is necessary to stabilize training, since using a single
  network to both predict and generate its own targets causes the target to
  shift under the model as it updates.

## Next Project

The [Traffic Signal Control project](../Traffic_signal_rl/README.md) applies the same DQN and replay-buffer approach to a simulated intersection.
