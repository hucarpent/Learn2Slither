import numpy as np


class Interpreter:
    DEFAULT_GREEN_APPLE_REWARD = 1.0
    DEFAULT_RED_APPLE_REWARD = -1.0
    DEFAULT_EMPTY_CELL_REWARD = -0.05
    DEFAULT_GAME_OVER_REWARD = -20.0

    def __init__(self):
        self.green_apple_reward = self.DEFAULT_GREEN_APPLE_REWARD
        self.red_apple_reward = self.DEFAULT_RED_APPLE_REWARD
        self.empty_cell_reward = self.DEFAULT_EMPTY_CELL_REWARD
        self.game_over_reward = self.DEFAULT_GAME_OVER_REWARD
        self.mode = 'train'
        self.reward_config = {
            'green_apple_reward': self.DEFAULT_GREEN_APPLE_REWARD,
            'red_apple_reward': self.DEFAULT_RED_APPLE_REWARD,
            'empty_cell_reward': self.DEFAULT_EMPTY_CELL_REWARD,
            'game_over_reward': self.DEFAULT_GAME_OVER_REWARD
        }

    def validate(self, params):
        errors = {key: '' for key in params.keys()}
        for key in ['green_apple_reward', 'red_apple_reward', 'empty_cell_reward', 'game_over_reward']:
            if key in params:
                try:
                    val = float(params[key])
                    setattr(self, key, val)
                    self.reward_config[key] = val
                except ValueError:
                    errors[key] = 'must be a float'
        return errors

    def generate_state(self, board, head_coords, directions):

        state = []
        board_height, board_width = board.shape
        max_distance = max(board_height, board_width)

        for direction in directions:
            scan_coords = self._add_tuples(head_coords, direction)
            scan_distance = 1

            while (cell_type := board[scan_coords]) == 0:
                scan_coords = self._add_tuples(scan_coords, direction)
                scan_distance += 1

            norm_dist = 1.0 - (scan_distance / max_distance)

            state.extend([
                norm_dist,
                1.0 if cell_type == 1 else 0.0,
                1.0 if cell_type == 3 else 0.0,
                1.0 if cell_type == 4 else 0.0,
                1.0 if cell_type == 5 else 0.0
            ])

        expected_size = len(directions) * 5
        if len(state) < expected_size:
            state.extend([0.0] * (expected_size - len(state)))
        elif len(state) > expected_size:
            state = state[:expected_size]

        return np.array(state, dtype=np.float32)

    def _add_tuples(self, t1, t2):

        return tuple(a + b for a, b in zip(t1, t2))

    def process_step(self, board, head_coords, directions, action, item_hit=None, done=False):

        state = self.generate_state(board, head_coords, directions)
        reward = self.calculate_reward(done, item_hit)
        return state, reward

    def calculate_reward(self, done=False, item_hit=None):

        if done:
            return self._calculate_terminal_reward()
        else:
            return self._calculate_step_reward(item_hit)

    def _calculate_terminal_reward(self):

        return self.reward_config['game_over_reward']

    def _calculate_step_reward(self, item_hit):

        if item_hit == 'green':
            return self.reward_config['green_apple_reward']
        elif item_hit == 'red':
            return self.reward_config['red_apple_reward']
        elif item_hit == 'empty':
            return self.reward_config['empty_cell_reward']
        return 0.0
