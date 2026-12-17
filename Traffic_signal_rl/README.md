# Traffic Signal Control with a NumPy DQN

A from-scratch Deep Q-Network learns when to switch the green phase at a simulated four-way intersection. The goal is to reduce the number of vehicles waiting across the four approaches.

## How it works

- **Simulator.** Vehicles arrive independently on each approach according to a Poisson distribution. Each green approach can discharge up to two vehicles per timestep. A minimum-green rule gates phase changes, and the simulator caps each approach queue at 50 vehicles.
- **State and action.** The agent observes four queue lengths, the current green phase, its age, and whether switching is locked. It requests either north–south or east–west green.
- **Learning.** A NumPy MLP with two 64-unit hidden layers predicts one Q-value per action. Training uses replay, a target network, and epsilon-greedy exploration. Each timestep's reward is the negative of the total remaining queue.
- **Queue-based baseline.** The rule switches when the red side has more queued vehicles than the green side and the minimum-green requirement has been met. It keeps the current phase on ties.

## Evaluation

Each DQN was trained for 1,000 episodes of 500 timesteps at the default arrival rate of 0.6 vehicles per approach per timestep. The saved policies were then evaluated greedily at light (0.3), default (0.6), and heavy (0.9) loads. For each load, all policies saw the same arrival sequences across 50 held-out seeds (10000–10049).

The metric is the mean total queue across all four approaches after each timestep. Lower is better.

| Policy | Light (0.3) | Default (0.6) | Heavy (0.9) |
| --- | ---: | ---: | ---: |
| DQN seed 0 | 2.59 | **6.02** | 39.46 |
| DQN seed 1 | 2.34 | **6.02** | 20.35 |
| DQN seed 2 | 2.86 | 6.16 | 19.44 |
| Queue-based | **2.33** | 6.12 | **19.40** |
| Random | 2.85 | 7.29 | 25.30 |
| Always north–south | 83.05 | 91.69 | 94.67 |
| Fixed phase request every 10 steps | 3.75 | 9.37 | 25.74 |
| Fixed phase request every 20 steps | 7.24 | 17.73 | 39.16 |

Two DQNs edged out the queue-based rule at the default load. The rule had the lowest mean queue under both light and heavy loads. Under heavy traffic, DQN results ranged from 19.44 to 39.46 across training seeds. These results cover one simulated intersection with equal arrival rates on all approaches.

## Reproduce the experiment

From this directory, install NumPy and run the evaluation with the included checkpoints.

```bash
python -m pip install numpy
python src/evaluate.py results/checkpoint.npz results/seed_1/checkpoint.npz results/seed_2/checkpoint.npz
```

To retrain all three models, run the following commands. They replace the checkpoints, episode rewards, losses, and exploration rates in the corresponding results directories. Use `--output-dir` to save a run elsewhere.

```bash
python src/train.py --seed 0
python src/train.py --seed 1
python src/train.py --seed 2
```

Retraining all three seeds during verification reproduced the saved checkpoint arrays, training metrics, and the held-out evaluation table.

The [training analysis notebook](notebooks/training_analysis.ipynb) uses Matplotlib and contains the original model's learning curves, default-load baseline comparison, and example queue trace.
