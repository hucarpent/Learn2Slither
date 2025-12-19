import numpy as np
import random


class Environment:
    DEFAULT_BOARD_WIDTH = 10
    DEFAULT_BOARD_HEIGHT = 10
    DEFAULT_INITIAL_SNAKE_LENGTH = 3
    DEFAULT_GREEN_APPLES = 2
    DEFAULT_RED_APPLES = 1
    DEFAULT_STEP_INTERVAL = 0.1
    DEFAULT_MAX_SNAKE_LENGTH = 100
    MAX_BOARD_WIDTH = 50
    MAX_BOARD_HEIGHT = 50

    def __init__(self):
        self.board_width = self.DEFAULT_BOARD_WIDTH
        self.board_height = self.DEFAULT_BOARD_HEIGHT
        self.initial_snake_length = self.DEFAULT_INITIAL_SNAKE_LENGTH
        self.green_apples = self.DEFAULT_GREEN_APPLES
        self.red_apples = self.DEFAULT_RED_APPLES
        self.mode = 'auto'
        self.step_interval = self.DEFAULT_STEP_INTERVAL
        self.board = None
        self.max_snake_length = self.DEFAULT_MAX_SNAKE_LENGTH

        self.empty, self.wall, self.head, self.body, self.green, self.red = 0, 1, 2, 3, 4, 5
        self.ids = {self.wall: 0, self.body: 1, self.green: 2, self.red: 3}

        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def _validate_int(self, params, key, attr_name, errors,
                      min_val=None, max_val=None, valid_flag=None):

        if key in params:
            try:
                value = int(params[key])
                setattr(self, attr_name, value)
                is_valid = True
                if min_val is not None and value < min_val:
                    errors[key] = f'must be ≥ {min_val}'
                    is_valid = False
                elif max_val is not None and value > max_val:
                    errors[key] = f'must be ≤ {max_val}'
                    is_valid = False
                if valid_flag is not None:
                    valid_flag[0] = is_valid
                return is_valid
            except ValueError:
                errors[key] = 'must be an int'
                if valid_flag is not None:
                    valid_flag[0] = False
                return False
        return True

    def validate(self, params):
        errors = {key: '' for key in params.keys()}

        board_width_valid = [True]
        board_height_valid = [True]
        self._validate_int(
            params, 'board_width', 'board_width', errors,
            min_val=2, max_val=self.MAX_BOARD_WIDTH,
            valid_flag=board_width_valid
        )
        self._validate_int(
            params, 'board_height', 'board_height', errors,
            min_val=2, max_val=self.MAX_BOARD_HEIGHT,
            valid_flag=board_height_valid
        )
        board_width_valid = board_width_valid[0]
        board_height_valid = board_height_valid[0]

        initial_snake_length_valid = [True]
        green_apples_valid = [True]
        red_apples_valid = [True]

        if board_width_valid and board_height_valid:
            self._validate_int(
                params, 'initial_snake_length', 'initial_snake_length',
                errors, min_val=1, valid_flag=initial_snake_length_valid
            )
            self._validate_int(
                params, 'green_apples', 'green_apples', errors,
                min_val=0, valid_flag=green_apples_valid
            )
            self._validate_int(
                params, 'red_apples', 'red_apples', errors,
                min_val=0, valid_flag=red_apples_valid
            )
            initial_snake_length_valid = initial_snake_length_valid[0]
            green_apples_valid = green_apples_valid[0]
            red_apples_valid = red_apples_valid[0]

            if initial_snake_length_valid and green_apples_valid and red_apples_valid:
                max_area = self.board_width * self.board_height
                total_items = self.initial_snake_length + self.green_apples + self.red_apples

                if total_items >= max_area:
                    msg = f'too many items for board ({max_area})'
                    if self.initial_snake_length >= max_area:
                        errors['initial_snake_length'] = f'must be < area ({max_area})'
                    else:
                        errors['green_apples'] = msg
                        errors['red_apples'] = msg
                        errors['initial_snake_length'] = msg

        return errors

    def reset(self):

        self.board = np.zeros((self.board_height + 2, self.board_width + 2), dtype=np.int8)

        self.board[0, :] = self.wall
        self.board[-1, :] = self.wall
        self.board[:, 0] = self.wall
        self.board[:, -1] = self.wall

        self.head_coords = self.get_random_empty_coords()
        self.board[self.head_coords] = self.head
        self.snake = [self.head_coords]

        while len(self.snake) < self.initial_snake_length:
            possible_coords = []
            for direction in self.directions:
                coords = self.add_tuples(self.snake[0], direction)
                if self.board[coords] == self.empty:
                    possible_coords.append(coords)
            if possible_coords:
                coords = random.choice(possible_coords)
                self.board[coords] = self.body
                self.snake.insert(0, coords)
            else:
                break

        for _ in range(self.green_apples):
            self.board[self.get_random_empty_coords()] = self.green
        for _ in range(self.red_apples):
            self.board[self.get_random_empty_coords()] = self.red

        self.steps = 0
        self.max_steps = 1000

        return {
            'board': self.get_board_state(),
            'head_coords': self.head_coords,
            'directions': self.directions,
            'ids': self.ids
        }

    def step(self, action):

        new_head = self.add_tuples(self.head_coords, self.directions[action])

        if self.board[new_head] == self.wall:
            done = True
            item_hit = 'wall'
            return {
                'board': self.get_board_state(),
                'head_coords': self.head_coords,
                'directions': self.directions,
                'ids': self.ids,
                'action': action,
                'item_hit': item_hit,
                'snake_length': len(self.snake),
                'max_snake_length': self.max_snake_length,
                'done': done
            }

        if self.board[new_head] == self.body and new_head in self.snake:
            done = True
            item_hit = 'body'
            return {
                'board': self.get_board_state(),
                'head_coords': self.head_coords,
                'directions': self.directions,
                'ids': self.ids,
                'action': action,
                'item_hit': item_hit,
                'snake_length': len(self.snake),
                'max_snake_length': self.max_snake_length,
                'done': done
            }

        self.board[self.head_coords] = self.body
        self.head_coords = new_head

        item = self.board[self.head_coords]
        snake_length = len(self.snake)

        if item == self.green and snake_length == self.max_snake_length:
            done = True
            item_hit = 'green'
        elif item == self.red and snake_length == 1:
            done = True
            item_hit = 'red'
        else:
            done = False
            if item == self.green:
                self.board[self.get_random_empty_coords()] = self.green
                item_hit = 'green'
            elif item == self.red:
                self.board[self.snake.pop(0)] = self.empty
                self.board[self.snake.pop(0)] = self.empty
                self.board[self.get_random_empty_coords()] = self.red
                item_hit = 'red'
            else:
                self.board[self.snake.pop(0)] = self.empty
                item_hit = 'empty'

            self.board[self.head_coords] = self.head
            self.snake.append(self.head_coords)

            if len(self.snake) == 0:
                done = True
                item_hit = 'length_zero'

        return {
            'board': self.get_board_state(),
            'head_coords': self.head_coords,
            'directions': self.directions,
            'ids': self.ids,
            'action': action,
            'item_hit': item_hit,
            'snake_length': len(self.snake),
            'max_snake_length': self.max_snake_length,
            'done': done
        }

    def add_tuples(self, t1, t2):

        return tuple(a + b for a, b in zip(t1, t2))

    def get_random_empty_coords(self):

        empty_cells = np.argwhere(self.board == self.empty)
        if len(empty_cells) > 0:
            return tuple(random.choice(empty_cells))
        return (1, 1)

    def get_board_state(self):

        return self.board
