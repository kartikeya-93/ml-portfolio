"""
Traffic Signal Control Environment
----------------------------------
Single 4-way intersection. Two phases: NS-green or EW-green.
Cars arrive stochastically (Poisson) on each approach per timestep,
and drain at a fixed discharge rate when their direction has green.

State (7 values):
    [queue_N, queue_S, queue_E, queue_W, phase, time_in_phase, min_green_lock]

    phase: 0 = NS green, 1 = EW green
    min_green_lock: 1 if agent is not yet allowed to switch phase, else 0

Action (2 discrete):
    0 = request NS green
    1 = request EW green
    (If min_green_lock is active, requested switch is ignored and phase stays the same.)

Reward:
    -(queue_N + queue_S + queue_E + queue_W) at each timestep
"""

import numpy as np


class TrafficSignalEnv:
    def __init__(
        self,
        arrival_rate=0.6,      # Poisson mean cars/timestep, per approach
        discharge_rate=2,      # cars cleared per timestep on green
        min_green_steps=5,     # minimum timesteps before phase can switch
        max_queue=50,          # cap to keep state bounded (clipped, not a hard sim limit)
        episode_length=500,
        seed=None,
    ):
        self.arrival_rate = arrival_rate
        self.discharge_rate = discharge_rate
        self.min_green_steps = min_green_steps
        self.max_queue = max_queue
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)

        self.reset()

    def reset(self):
        self.queues = {"N": 0, "S": 0, "E": 0, "W": 0}
        self.phase = 0  # 0 = NS green, 1 = EW green
        self.time_in_phase = 0
        self.t = 0
        return self._get_state()

    def _get_state(self):
        lock = 1 if self.time_in_phase < self.min_green_steps else 0
        return np.array(
            [
                self.queues["N"],
                self.queues["S"],
                self.queues["E"],
                self.queues["W"],
                self.phase,
                self.time_in_phase,
                lock,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        """
        action: 0 (request NS green) or 1 (request EW green)
        Returns: next_state, reward, done, info
        """
        assert action in (0, 1)

        locked = self.time_in_phase < self.min_green_steps

        # Only allow switch if not locked and action requests the other phase
        if not locked and action != self.phase:
            self.phase = action
            self.time_in_phase = 0
        else:
            self.time_in_phase += 1

        # Arrivals: Poisson draw per approach
        for d in self.queues:
            arrivals = self.rng.poisson(self.arrival_rate)
            self.queues[d] = min(self.queues[d] + arrivals, self.max_queue)

        # Discharge: green direction's queues drain
        green_dirs = ("N", "S") if self.phase == 0 else ("E", "W")
        for d in green_dirs:
            self.queues[d] = max(self.queues[d] - self.discharge_rate, 0)

        reward = -sum(self.queues.values())

        self.t += 1
        done = self.t >= self.episode_length

        info = {"phase": self.phase, "queues": dict(self.queues)}

        return self._get_state(), reward, done, info


if __name__ == "__main__":
    # Quick sanity checks
    env = TrafficSignalEnv(seed=42)
    state = env.reset()
    print("Initial state:", state)
    assert state.shape == (7,)
    assert state[4] == 0  # starts NS green
    assert state[6] == 1  # locked at start (time_in_phase=0 < min_green_steps)

    total_reward = 0
    for i in range(10):
        action = 1 if i % 2 == 0 else 0  # alternate, to test lock behavior
        state, reward, done, info = env.step(action)
        total_reward += reward
        print(
            f"t={i:2d} action={action} phase={info['phase']} "
            f"queues={info['queues']} reward={reward} lock={state[6]}"
        )

    print("\nSanity checks passed.")
    print(f"Total reward over 10 steps: {total_reward}")

    # Run a full episode to confirm 'done' triggers correctly
    env2 = TrafficSignalEnv(episode_length=20, seed=1)
    env2.reset()
    steps = 0
    done = False
    while not done:
        _, _, done, _ = env2.step(np.random.randint(0, 2))
        steps += 1
    assert steps == 20
    print(f"Episode length check passed: ran {steps} steps.")