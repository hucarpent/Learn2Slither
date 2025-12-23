import numpy as np


class Interpreter:
    DEFAULT_GREEN_APPLE_REWARD = 1.0
    DEFAULT_RED_APPLE_REWARD = -1.0
    DEFAULT_EMPTY_CELL_REWARD = -0.05
    DEFAULT_GAME_OVER_REWARD = -20.0

    def __init__(self):
        self.mode = "train"
        self.reward_config = {
            "green_apple_reward": self.DEFAULT_GREEN_APPLE_REWARD,
            "red_apple_reward": self.DEFAULT_RED_APPLE_REWARD,
            "empty_cell_reward": self.DEFAULT_EMPTY_CELL_REWARD,
            "game_over_reward": self.DEFAULT_GAME_OVER_REWARD,
        }

    def validate(self, params):
        errors = {key: "" for key in params.keys()}
        for key in [
            "green_apple_reward",
            "red_apple_reward",
            "empty_cell_reward",
            "game_over_reward",
        ]:
            if key in params:
                try:
                    val = float(params[key])
                    self.reward_config[key] = val
                except ValueError:
                    errors[key] = "must be a float"
        return errors

    def generate_state(self, board, head_coords, directions, env):
        state = []
        board_height, board_width = board.shape
        max_distance = max(board_height, board_width)

        wall_id = env.wall
        body_id = env.body
        green_id = env.green
        red_id = env.red

        for direction in directions:
            scan_coords = tuple(a + b for a, b in zip(head_coords, direction))
            scan_distance = 1

            body_distance = green_distance = red_distance = max_distance

            while (cell_type := board[scan_coords]) != wall_id:
                if cell_type == body_id:
                    body_distance = scan_distance
                elif cell_type == green_id:
                    green_distance = scan_distance
                elif cell_type == red_id:
                    red_distance = scan_distance

                scan_coords = tuple(
                    a + b for a, b in zip(scan_coords, direction)
                )
                scan_distance += 1

            state.extend(
                [
                    1.0 - (scan_distance / max_distance),
                    1.0 - (body_distance / max_distance),
                    1.0 - (green_distance / max_distance),
                    1.0 - (red_distance / max_distance),
                ]
            )

        return np.array(state, dtype=np.float32)

    def process_step(
        self, board, head_coords, directions, env, item_hit=None, done=False
    ):
        state = (
            np.zeros(16, dtype=np.float32)
            if done
            else self.generate_state(board, head_coords, directions, env)
        )
        reward = self.calculate_reward(done, item_hit)
        return state, reward

    def calculate_reward(self, done=False, item_hit=None):
        if done:
            return self._calculate_terminal_reward()
        else:
            return self._calculate_step_reward(item_hit)

    def _calculate_terminal_reward(self):
        return self.reward_config["game_over_reward"]

    def _calculate_step_reward(self, item_hit):
        if item_hit == "green":
            return self.reward_config["green_apple_reward"]
        elif item_hit == "red":
            return self.reward_config["red_apple_reward"]
        elif item_hit == "empty":
            return self.reward_config["empty_cell_reward"]
        return 0.0
