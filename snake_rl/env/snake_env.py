"""
snake_env.py

The Snake game environment. Knows nothing about neural networks, Q-values,
or epsilon -- it only knows how to play Snake and report back state/reward/done.

Public interface (this is all the DQN agent / training loop will ever call):
    reset()          -> state (np.ndarray, shape (11,))
    step(action)     -> (next_state, reward, done)

Everything else is internal implementation detail.
"""

import numpy as np
import random


class SnakeEnv:
    # Absolute directions, represented as (dx, dy) moves on the grid.
    # Grid convention: x grows right, y grows down (top-left origin).
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    # Order matters: this defines what "turn right" / "turn left" means.
    # Going clockwise: UP -> RIGHT -> DOWN -> LEFT -> UP
    DIRECTIONS = [UP, RIGHT, DOWN, LEFT]

    def __init__(self, grid_size=20, *, seed=None):
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3.")
        self.grid_size = grid_size
        self.rng = random if seed is None else random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self):
        """Start a new episode. Returns the initial state vector."""
        center = self.grid_size // 2
        head_x = max(2, center)

        # Snake starts as a length-3 body in the middle, moving RIGHT.
        # Index 0 is the head.
        self.snake = [
            (head_x, center),
            (head_x - 1, center),
            (head_x - 2, center),
        ]
        self.direction = self.RIGHT

        self.food = self._spawn_food()
        self.steps_since_food = 0
        self.max_steps_without_food = 100 * len(self.snake)

        self.done = False

        return self._get_state()

    def step(self, action):
        """
        action: int, one of 0 (straight), 1 (turn right), 2 (turn left)
                -- relative to the snake's current direction.

        Returns: (next_state, reward, done)
        """
        if self.done:
            raise RuntimeError("step() called after episode ended. Call reset() first.")

        # 1. Translate relative action -> new absolute direction
        self.direction = self._relative_to_absolute(action)

        # 2. Compute new head position
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        new_head = (head_x + dx, head_y + dy)

        # 3. Distance-to-food BEFORE the move (needed for reward shaping)
        old_dist = self._manhattan_dist(self.snake[0], self.food)

        # 4. Check death conditions
        if self._is_collision(new_head):
            self.done = True
            reward = -10
            return self._get_state(), reward, self.done

        # 5. Move the snake: add new head
        self.snake.insert(0, new_head)

        ate_food = (new_head == self.food)

        if ate_food:
            # Grow: don't remove the tail
            reward = 10
            self.steps_since_food = 0
            if len(self.snake) == self.grid_size * self.grid_size:
                self.food = None
                self.done = True
                return self._get_state(), reward, self.done
            self.food = self._spawn_food()
        else:
            # Normal move: remove the tail (snake stays same length)
            self.snake.pop()
            self.steps_since_food += 1

            new_dist = self._manhattan_dist(self.snake[0], self.food)
            if new_dist < old_dist:
                reward = 1
            else:
                reward = -1

        # 6. Check step-limit cutoff (prevents infinite wandering episodes)
        if self.steps_since_food >= self.max_steps_without_food:
            self.done = True
            reward = -10

        return self._get_state(), reward, self.done

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _relative_to_absolute(self, action):
        """
        action: 0 = straight, 1 = turn right, 2 = turn left
        Uses self.DIRECTIONS (clockwise order) to rotate from current direction.
        """
        idx = self.DIRECTIONS.index(self.direction)

        if action == 0:  # straight
            new_idx = idx
        elif action == 1:  # turn right (clockwise)
            new_idx = (idx + 1) % 4
        elif action == 2:  # turn left (counter-clockwise)
            new_idx = (idx - 1) % 4
        else:
            raise ValueError(f"Invalid action: {action}. Must be 0, 1, or 2.")

        return self.DIRECTIONS[new_idx]

    def _is_collision(self, position):
        """True if `position` hits a wall or the snake's own body."""
        x, y = position

        # Wall collision
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return True

        # Self collision (check against body, tail included --
        # tail hasn't been popped yet at the point we call this)
        if position in self.snake:
            return True

        return False

    def _spawn_food(self):
        """Place food on a random empty cell (not on the snake)."""
        while True:
            pos = (
                self.rng.randint(0, self.grid_size - 1),
                self.rng.randint(0, self.grid_size - 1),
            )
            if pos not in self.snake:
                return pos

    @staticmethod
    def _manhattan_dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _get_state(self):
        """
        Build the 11-value feature vector:
          [0:3]  danger straight, danger right, danger left
          [3:7]  current direction one-hot (up, down, left, right)
          [7:11] food direction flags (food up, food down, food left, food right)
        """
        head_x, head_y = self.snake[0]

        # --- Danger detection ---
        # Check the cell one step ahead in each relative direction.
        straight_dir = self.direction
        right_dir = self.DIRECTIONS[(self.DIRECTIONS.index(self.direction) + 1) % 4]
        left_dir = self.DIRECTIONS[(self.DIRECTIONS.index(self.direction) - 1) % 4]

        danger_straight = self._is_collision(
            (head_x + straight_dir[0], head_y + straight_dir[1])
        )
        danger_right = self._is_collision(
            (head_x + right_dir[0], head_y + right_dir[1])
        )
        danger_left = self._is_collision(
            (head_x + left_dir[0], head_y + left_dir[1])
        )

        # --- Current direction one-hot ---
        dir_up = self.direction == self.UP
        dir_down = self.direction == self.DOWN
        dir_left = self.direction == self.LEFT
        dir_right = self.direction == self.RIGHT

        # --- Food direction flags ---
        food_up = self.food is not None and self.food[1] < head_y
        food_down = self.food is not None and self.food[1] > head_y
        food_left = self.food is not None and self.food[0] < head_x
        food_right = self.food is not None and self.food[0] > head_x

        state = [
            danger_straight, danger_right, danger_left,
            dir_up, dir_down, dir_left, dir_right,
            food_up, food_down, food_left, food_right,
        ]

        return np.array(state, dtype=np.float32)
