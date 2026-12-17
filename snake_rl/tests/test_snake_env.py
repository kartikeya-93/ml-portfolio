import unittest

import numpy as np

from env.snake_env import SnakeEnv


class SnakeEnvTests(unittest.TestCase):
    def test_eating_final_food_ends_the_episode(self):
        env = SnakeEnv(grid_size=3, seed=0)
        env.snake = [(1, 0), (0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (1, 2), (0, 2)]
        env.direction = env.RIGHT
        env.food = (2, 0)

        state, reward, done = env.step(0)

        self.assertTrue(done)
        self.assertEqual(reward, 10)
        self.assertEqual(len(env.snake), 9)
        self.assertIsNone(env.food)
        self.assertEqual(state.shape, (11,))
        np.testing.assert_array_equal(state[-4:], np.zeros(4))
        with self.assertRaises(RuntimeError):
            env.step(0)

        env.reset()
        self.assertFalse(env.done)
        self.assertEqual(len(env.snake), 3)
        self.assertNotIn(env.food, env.snake)
