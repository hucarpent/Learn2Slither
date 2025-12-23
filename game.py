import pygame
import time

import ui


class Game:

    SPEED_OPTION_NAMES = {1.0: "1/s", 0.1: "10/s", 0.01: "100/s", "max": "Max"}

    CELL_TYPE_TO_CHAR = {
        0: "0",
        1: "W",
        2: "H",
        3: "S",
        4: "G",
        5: "R",
    }

    def __init__(
        self,
        general,
        env,
        agent,
        reward_interpreter,
        build_summary,
        screen,
        display_width,
        display_height,
    ):
        self.general = general
        self.env = env
        self.agent = agent
        self.reward_interpreter = reward_interpreter
        self.build_summary = build_summary

        self.game_running = False
        self.current_session = 0
        self.current_state = None
        self.current_done = False
        self.session_data = {}
        self.avg_rewards, self.avg_losses = [], []
        self.max_snake_lengths, self.max_durations = [], []

        self.session_end_time = None
        self.waiting_for_session_end = False

        self.first_step_time = None
        self.waiting_for_first_step = False

        self.current_session_steps = 0
        self.all_time_highest_length = 0

        self.q_value_magnitudes = []
        self.session_q_value_sum = 0.0
        self.session_q_value_count = 0

        self.mode = self.env.mode
        self.pending_mode_change = None
        self.mode_display_names = {"auto": "Auto", "manual": "Manual"}

        self.active_dropdown_id = None
        self.dropdowns = {}

        MAX_SPEED_THRESHOLD = 0.001
        MAX_SPEED_TOLERANCE = 0.0001
        DEFAULT_FPS = 30.0

        if (
            abs(self.env.step_interval - MAX_SPEED_THRESHOLD)
            < MAX_SPEED_TOLERANCE
        ):
            self.current_speed = "max"
        else:
            self.current_speed = self.env.step_interval
            if self.current_speed not in self.SPEED_OPTION_NAMES:

                numeric_options = {
                    k: v
                    for k, v in self.SPEED_OPTION_NAMES.items()
                    if isinstance(k, (int, float))
                }
                self.current_speed = min(
                    numeric_options, key=lambda x: abs(x - self.current_speed)
                )

        self.render_interval = 1.0 / DEFAULT_FPS
        self.max_mode = False

        self.next_button_hover = False
        self.stop_button_hover = False
        self.next_button_rect = None
        self.stop_button_rect = None

        self.process_interval = (
            self.current_speed
            if isinstance(self.current_speed, (int, float))
            else MAX_SPEED_THRESHOLD
        )
        self.display_width = display_width
        self.display_height = display_height
        self.window_width = self.display_width
        self.window_height = self.display_height

        self.screen = screen

        self.last_window_size = self.screen.get_size()
        self.render_surface = pygame.Surface(
            (self.window_width, self.window_height)
        )

        self.board_width = self.env.board_width
        self.board_height = self.env.board_height

        self.metrics_x = ui.CONTENT_PADDING

        self.dropdown_option_height = ui.DROPDOWN_OPTION_HEIGHT

        self.next_button_rect = None
        self.waiting_for_step = False

    def _get_mode_text(self):
        return "Training" if self.agent.mode == "train" else "Testing"

    def _handle_stop_event(self):
        self.game_running = False

    def _process_events(self):
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                self._handle_stop_event()
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._handle_stop_event()
                    return False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_click(event.pos)
            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event.pos)
        return True

    def run(self):
        self.game_running = True
        self.last_process_time = time.time()
        self.last_render_time = time.time()

        MAX_SPEED_INTERVAL = 0.001
        MAX_MODE_FPS = 5.0
        NORMAL_FPS = 30.0

        if self.current_speed == "max":
            self.max_mode = True
            self.process_interval = MAX_SPEED_INTERVAL
            self.render_interval = 1.0 / MAX_MODE_FPS
            self.env.step_interval = MAX_SPEED_INTERVAL
        else:
            self.max_mode = False
            self.process_interval = (
                self.current_speed
                if isinstance(self.current_speed, (int, float))
                else MAX_SPEED_INTERVAL
            )
            self.render_interval = 1.0 / NORMAL_FPS
            self.env.step_interval = self.process_interval

        self.clock = pygame.time.Clock()

        mode_text = self._get_mode_text()
        print(f"{mode_text} started")

        self._start_session()

        while self.game_running:
            current_time = time.time()

            if not self._process_events():
                break

            if not self.game_running:
                break

            if self.pending_mode_change:
                self._change_mode(self.pending_mode_change)
                self.pending_mode_change = None

            if self.mode == "auto":

                if (
                    current_time - self.last_process_time
                    >= self.process_interval
                ):
                    self._update_game()
                    self.last_process_time = current_time
            elif self.mode == "manual":

                if not self.waiting_for_step:
                    self._update_game()

            if current_time - self.last_render_time >= self.render_interval:
                try:
                    self.render()
                    pygame.display.flip()
                    self.last_render_time = current_time
                except pygame.error:
                    break

            if self.mode == "auto":
                if not self.max_mode:
                    MAX_TARGET_FPS = 1000

                    min_interval = min(
                        self.process_interval, self.render_interval
                    )
                    target_fps = min(MAX_TARGET_FPS, 1.0 / min_interval)
                    self.clock.tick(target_fps)

            else:
                MANUAL_MODE_FPS = 30

                self.clock.tick(MANUAL_MODE_FPS)

        if self.current_session >= self.general.sessions:
            ui.clear_screen(self.screen)
            if self.build_summary:
                self.build_summary(
                    self.max_snake_lengths,
                    self.max_durations,
                    self.avg_rewards,
                    self.avg_losses,
                    q_value_magnitudes=self.q_value_magnitudes,
                    screen=self.screen,
                    display_width=self.window_width,
                    display_height=self.window_height,
                )

        return (
            self.avg_rewards,
            self.avg_losses,
            self.max_snake_lengths,
            self.max_durations,
        )

    def _handle_mouse_click(self, pos):
        visible_dropdowns = {}
        if self.mode == "auto":

            if "speed" in self.dropdowns:
                visible_dropdowns["speed"] = self.dropdowns["speed"]

        if "mode" in self.dropdowns:
            visible_dropdowns["mode"] = self.dropdowns["mode"]

        clicked_on_dropdown = False
        if visible_dropdowns:

            for dropdown in visible_dropdowns.values():
                if dropdown.get_rect().collidepoint(pos):
                    clicked_on_dropdown = True
                    break

            if (
                not clicked_on_dropdown
                and self.active_dropdown_id
                and self.active_dropdown_id in visible_dropdowns
            ):
                active_dropdown = visible_dropdowns[self.active_dropdown_id]
                visible_options = active_dropdown.get_visible_options()
                for index in range(len(visible_options)):
                    option_rect = active_dropdown.get_option_rect(
                        index, self.dropdown_option_height
                    )
                    if option_rect and option_rect.collidepoint(pos):
                        clicked_on_dropdown = True
                        break

        if visible_dropdowns:
            new_active, selected_value, selected_id = ui.handle_dropdown_click(
                visible_dropdowns,
                self.active_dropdown_id,
                pos,
                self.dropdown_option_height,
            )

            if selected_id:

                if selected_id == "mode":
                    self.pending_mode_change = selected_value
                elif selected_id == "speed":
                    self.current_speed = selected_value

                    MAX_SPEED_INTERVAL = 0.001
                    MAX_MODE_FPS = 5.0
                    NORMAL_FPS = 30.0

                    if selected_value == "max":
                        self.max_mode = True
                        self.process_interval = MAX_SPEED_INTERVAL
                        self.render_interval = 1.0 / MAX_MODE_FPS
                        self.env.step_interval = MAX_SPEED_INTERVAL
                        print("Speed changed to: Max")
                    else:
                        self.max_mode = False
                        self.process_interval = selected_value
                        self.render_interval = 1.0 / NORMAL_FPS
                        self.env.step_interval = selected_value
                        speed_display = self.SPEED_OPTION_NAMES.get(
                            selected_value, str(selected_value)
                        )
                        print(f"Speed changed to: {speed_display}")
                    if "speed" in self.dropdowns:
                        self.dropdowns["speed"].current_value = selected_value
                self.active_dropdown_id = new_active
                return

            self.active_dropdown_id = new_active

            if new_active is not None:
                return

        if self.active_dropdown_id is not None and not clicked_on_dropdown:
            self.active_dropdown_id = None

        if (
            self.mode == "manual"
            and self.next_button_rect
            and self.next_button_rect.collidepoint(pos)
        ):
            if self.waiting_for_step or self.current_state is None:
                self.waiting_for_step = False
                self._game_step()
            return

        if (
            self.game_running
            and self.stop_button_rect
            and self.stop_button_rect.collidepoint(pos)
        ):
            mode_text = self._get_mode_text()
            if not self.max_mode:
                print(
                    f"{mode_text} stopped by user at session "
                    f"{self.current_session + 1} / {self.general.sessions}"
                )
                print(f"Max Length Achieved: {self.all_time_highest_length}")
            self.game_running = False
            ui.clear_screen(self.screen)
            if self.build_summary:
                self.build_summary(
                    self.max_snake_lengths,
                    self.max_durations,
                    self.avg_rewards,
                    self.avg_losses,
                    q_value_magnitudes=self.q_value_magnitudes,
                    screen=self.screen,
                    display_width=self.display_width,
                    display_height=self.display_height,
                )
            return

    def _handle_mouse_motion(self, pos):
        if self.dropdowns:
            ui.handle_dropdown_hover(
                self.dropdowns,
                self.active_dropdown_id,
                pos,
                self.dropdown_option_height,
            )

        if self.mode == "manual" and self.next_button_rect:
            self.next_button_hover = self.next_button_rect.collidepoint(pos)
        else:
            self.next_button_hover = False

        if self.game_running and self.stop_button_rect:
            self.stop_button_hover = self.stop_button_rect.collidepoint(pos)
        else:
            self.stop_button_hover = False

    def _change_mode(self, new_mode):
        if new_mode == self.mode:
            return

        new_mode_display = self.mode_display_names.get(
            new_mode, new_mode.replace("_", " ").title()
        )
        print(f"Mode changed to: {new_mode_display}")

        self.mode = new_mode
        self.env.mode = new_mode

        self.game_running = True

        self.waiting_for_session_end = False
        self.session_end_time = None

        self.waiting_for_first_step = False
        self.first_step_time = None

        if new_mode == "manual":
            self.waiting_for_step = True
        else:
            self.waiting_for_step = False

        if self.current_state is None:
            self._start_session()

    def _update_game(self):
        if not self.game_running:
            return

        if self.current_done:
            if not self.waiting_for_session_end:
                self.waiting_for_session_end = True
                self.session_end_time = time.time()
                return

            current_time = time.time()
            if current_time - self.session_end_time >= self.env.step_interval:
                self._finish_session()
            return

        if self.waiting_for_first_step:
            current_time = time.time()
            if current_time - self.first_step_time >= self.env.step_interval:
                self.waiting_for_first_step = False
                self.first_step_time = None
                self._game_step()
            return

        self._game_step()

    def _game_step(self):
        if not self.game_running:
            return
        if self.current_done:
            return

        action = self.agent.act(self.current_state)

        game_data = self.env.step(action)

        next_state, reward = self.reward_interpreter.process_step(
            game_data["board"],
            game_data["head_coords"],
            game_data["directions"],
            self.env,
            game_data["item_hit"],
            game_data["done"],
        )

        self.session_data["rewards_sum"] += reward

        if self.agent.mode == "train":
            self.agent.remember(
                self.current_state,
                action,
                reward,
                game_data["done"],
                next_state,
            )

            data = self.agent.train()

            if data["q_values_sum"] != 0.0:
                self.session_data["q_values_sum"] += data["q_values_sum"]
                estimated_avg_q = abs(
                    data["q_values_sum"] / (self.agent.batch_size * 4)
                )
                self.session_q_value_sum += estimated_avg_q
                self.session_q_value_count += 1
            if data["loss"] != 0.0:
                self.session_data["losses_sum"] += data["loss"]

        if len(self.env.snake) > self.session_data["max_snake_length"]:
            self.session_data["max_snake_length"] = len(self.env.snake)
        if self.session_data["duration"] > self.session_data["max_duration"]:
            self.session_data["max_duration"] = self.session_data["duration"]
        self.session_data["duration"] += 1

        self.current_state = next_state
        self.current_done = game_data["done"]

        self.current_session_steps += 1

        if not self.max_mode:
            self._print_action(action)
            self._print_game_view(game_data)

        current_length = len(self.env.snake)
        self.all_time_highest_length = max(
            self.all_time_highest_length, current_length
        )

        if self.mode == "manual":
            self.waiting_for_step = True

    def _start_session(self):
        print(f"Session {self.current_session + 1} started")
        self.session_data = {
            "rewards_sum": 0,
            "q_values_sum": 0,
            "losses_sum": 0,
            "max_snake_length": 0,
            "max_duration": 0,
            "duration": 0,
        }

        self.current_session_steps = 0

        if self.session_q_value_sum > 0:
            self.session_q_value_sum = 0.0
            self.session_q_value_count = 0

        self.env.reset()

        initial_length = len(self.env.snake)
        if (
            self.current_session == 0
            or self.all_time_highest_length < initial_length
        ):
            self.all_time_highest_length = initial_length

        initial_board = self.env.get_board_state()
        self.current_state = self.reward_interpreter.generate_state(
            initial_board,
            self.env.snake[0],
            [(-1, 0), (1, 0), (0, -1), (0, 1)],
            self.env,
        )
        self.current_done = False

        if self.mode != "manual":
            self.waiting_for_first_step = True
            self.first_step_time = time.time()
        else:
            self.waiting_for_step = True

    def _print_action(self, action):
        if not self.max_mode:
            actions = ["UP", "DOWN", "LEFT", "RIGHT"]
            print(actions[action])

    def _cell_type_to_char(self, cell_type):
        return self.CELL_TYPE_TO_CHAR.get(int(cell_type), str(cell_type))

    def _print_game_view(self, game_data):
        board = game_data["board"]
        head_coords = game_data["head_coords"]
        head_y, head_x = head_coords

        above_chars = [
            self._cell_type_to_char(board[y, head_x])
            for y in range(head_y)
        ]
        above_line = "".join(above_chars)

        below_chars = [
            self._cell_type_to_char(board[y, head_x])
            for y in range(head_y + 1, len(board))
        ]
        below_line = "".join(below_chars)

        horizontal_chars = [
            "H" if x == head_x else self._cell_type_to_char(board[head_y, x])
            for x in range(len(board[0]))
        ]
        horizontal_line = "".join(horizontal_chars)

        if not self.max_mode:
            for char in above_line:
                print(" "*head_x + char)
            print(horizontal_line)
            for char in below_line:
                print(" "*head_x + char)

    def _finish_session(self):
        self.waiting_for_session_end = False
        self.session_end_time = None

        self.waiting_for_first_step = False
        self.first_step_time = None

        self.max_snake_lengths.append(self.session_data["max_snake_length"])
        self.max_durations.append(self.session_data["max_duration"])

        duration = self.session_data["duration"]
        if duration > 0:
            self.avg_rewards.append(
                self.session_data["rewards_sum"] / duration
            )
        else:
            self.avg_rewards.append(0)

        if self.agent.mode == "train":
            duration = self.session_data["duration"]
            if duration > 0:
                if self.session_data["losses_sum"] > 0:
                    self.avg_losses.append(
                        self.session_data["losses_sum"] / duration
                    )
                else:
                    self.avg_losses.append(None)
            else:
                self.avg_losses.append(None)

            if self.session_q_value_count > 0:
                avg_q_magnitude = (
                    self.session_q_value_sum / self.session_q_value_count
                )
                self.q_value_magnitudes.append(avg_q_magnitude)
                self.session_q_value_sum = 0.0
                self.session_q_value_count = 0
            else:
                self.q_value_magnitudes.append(0.0)

        self.current_session += 1

        if self.current_session >= self.general.sessions:
            mode_text = self._get_mode_text()

            print(
                f"{mode_text} completed: "
                f"All {self.general.sessions} sessions finished"
            )
            print(f"Max Length Achieved: {self.all_time_highest_length}")
            self.game_running = False
        else:
            self._start_session()

    def render(self):
        screen_size = ui.update_window_size(self, update_display=True)

        if self.render_surface.get_size() != screen_size:
            self.render_surface = pygame.Surface(screen_size)

        self.top_bar_height = 80
        self.top_bar_width = self.window_width

        vertical_center = self.top_bar_height // 2
        button_height = ui.BUTTON_HEIGHT

        ref_surface, ref_rect = ui.render_text_smooth(
            ui.FONT_SMALL, "Ag", ui.WHITE
        )

        text_visual_center_offset = ref_surface.get_height() // 2 - ref_rect.y

        self.baseline_y = vertical_center - text_visual_center_offset

        button_center_y = vertical_center
        self.dropdown_y = button_center_y - button_height // 2
        self.next_button_y = button_center_y - button_height // 2
        self.stop_button_y = button_center_y - button_height // 2
        self.metrics_y = self.baseline_y

        self.render_surface.fill(ui.BLACK)
        original_screen = self.screen
        self.screen = self.render_surface

        self._render_control_panel()

        if not self.max_mode:
            self._render_game_board()

        if (
            self.active_dropdown_id
            and self.active_dropdown_id in self.dropdowns
        ):
            dropdown = self.dropdowns[self.active_dropdown_id]
            ui.render_dropdown_options(
                self.screen, dropdown, self.dropdown_option_height
            )

        self.screen = original_screen
        self.screen.blit(self.render_surface, (0, 0))
        pygame.display.flip()

    def _render_dropdown_with_label(
        self, label_text, dropdown_id, current_x, label_gap, horizontal_padding
    ):

        label_surface, label_rect = ui.render_text_smooth(
            ui.FONT_SMALL, label_text, ui.WHITE
        )
        blit_y = self.baseline_y - label_rect.y
        label_rect.x = 0
        label_rect.y = blit_y

        if dropdown_id not in self.dropdowns:
            return current_x

        dropdown = self.dropdowns[dropdown_id]

        if dropdown.width == 0:
            options = list(
                dropdown.options.values()
                if isinstance(dropdown.options, dict)
                else dropdown.options
            )
            dropdown.width = ui.calculate_dropdown_width(
                options,
                ui.FONT_SMALL,
                lambda opt: dropdown.get_display_text(opt),
            )

        dropdown.height = ui.ELEMENT_HEIGHT
        dropdown.y = self.dropdown_y
        dropdown.x = current_x - dropdown.width
        label_rect.x = dropdown.x - label_rect.width - label_gap

        self.screen.blit(label_surface, label_rect)

        is_active = self.active_dropdown_id == dropdown_id
        ui.render_dropdown_button(self.screen, dropdown, is_active)

        return label_rect.x

    def _render_control_panel(self):
        top_bar_rect = pygame.Rect(
            0, 0, self.top_bar_width, self.top_bar_height
        )
        pygame.draw.rect(self.screen, ui.DARK_GRAY, top_bar_rect)

        self._render_metrics_pygame()

        element_spacing = ui.BUTTON_SPACING
        right_padding = ui.SEPARATOR_OFFSET
        horizontal_padding = ui.ELEMENT_PADDING
        label_gap = ui.DROPDOWN_ARROW_SPACING

        stop_button_text = (
            "Stop Test" if self.agent.mode == "test" else "Stop Training"
        )
        stop_button_width = ui.calculate_button_width(
            stop_button_text, ui.FONT_SMALL
        )
        next_step_button_text = "Next Step"
        next_step_button_width = ui.calculate_button_width(
            next_step_button_text, ui.FONT_SMALL
        )
        button_width = max(stop_button_width, next_step_button_width)

        if self.game_running:
            self.stop_button_x = (
                self.window_width - button_width - right_padding
            )
            self.stop_button_rect = pygame.Rect(
                self.stop_button_x,
                self.stop_button_y,
                button_width,
                ui.ELEMENT_HEIGHT,
            )
            ui.draw_button_with_text(
                self.screen,
                self.stop_button_rect,
                ui.FONT_SMALL,
                stop_button_text,
                ui.WHITE,
                ui.GRAY,
                ui.LIGHT_GRAY,
                self.stop_button_hover,
            )

            current_x = self.stop_button_x - element_spacing
        else:
            current_x = self.window_width - right_padding

        if self.mode == "manual":
            self.next_button_x = current_x - button_width
            self.next_button_rect = pygame.Rect(
                self.next_button_x,
                self.stop_button_y,
                button_width,
                ui.ELEMENT_HEIGHT,
            )
            ui.draw_button_with_text(
                self.screen,
                self.next_button_rect,
                ui.FONT_SMALL,
                next_step_button_text,
                ui.WHITE,
                ui.GRAY,
                ui.LIGHT_GRAY,
                self.next_button_hover,
            )

            current_x = self.next_button_x - element_spacing

        if not self.dropdowns:
            self.dropdowns["mode"] = ui.Dropdown(
                "mode",
                0,
                0,
                0,
                0,
                ["auto", "manual"],
                self.mode,
                self.mode_display_names,
            )
            self.dropdowns["speed"] = ui.Dropdown(
                "speed",
                0,
                0,
                0,
                0,
                self.SPEED_OPTION_NAMES,
                self.current_speed,
            )

        self.dropdowns["mode"].current_value = self.mode
        self.dropdowns["speed"].current_value = self.current_speed

        mode_dropdown = self.dropdowns["mode"]
        speed_dropdown = self.dropdowns["speed"]

        if mode_dropdown.width == 0:
            options = list(
                mode_dropdown.options.values()
                if isinstance(mode_dropdown.options, dict)
                else mode_dropdown.options
            )
            mode_dropdown.width = ui.calculate_dropdown_width(
                options,
                ui.FONT_SMALL,
                lambda opt: mode_dropdown.get_display_text(opt),
            )

        if speed_dropdown.width == 0:
            options = list(
                speed_dropdown.options.values()
                if isinstance(speed_dropdown.options, dict)
                else speed_dropdown.options
            )
            speed_dropdown.width = ui.calculate_dropdown_width(
                options,
                ui.FONT_SMALL,
                lambda opt: speed_dropdown.get_display_text(opt),
            )

        max_dropdown_width = max(mode_dropdown.width, speed_dropdown.width)
        mode_dropdown.width = max_dropdown_width
        speed_dropdown.width = max_dropdown_width

        if self.mode == "auto":

            current_x = self._render_dropdown_with_label(
                "Speed:", "speed", current_x, label_gap, horizontal_padding
            )
            current_x -= element_spacing

        mode_label_surface, mode_label_rect = ui.render_text_smooth(
            ui.FONT_SMALL, "Control Mode:", ui.WHITE
        )
        blit_y = self.baseline_y - mode_label_rect.y
        mode_label_rect.x = 0
        mode_label_rect.y = blit_y

        mode_dropdown.height = ui.ELEMENT_HEIGHT
        mode_dropdown.y = self.dropdown_y

        mode_total_width = mode_label_rect.width + 5 + mode_dropdown.width
        mode_label_rect.x = current_x - mode_total_width
        self.screen.blit(mode_label_surface, mode_label_rect)

        mode_dropdown.x = mode_label_rect.x + mode_label_rect.width + 5

        is_active = self.active_dropdown_id == "mode"
        ui.render_dropdown_button(self.screen, mode_dropdown, is_active)

        current_x = mode_dropdown.x + mode_dropdown.width + element_spacing

    def _render_game_board(self):
        top_bar_height = 80
        game_area_height = self.window_height - top_bar_height
        max_cell_width = self.window_width // self.board_width
        max_cell_height = game_area_height // self.board_height
        cell_size = min(max_cell_width, max_cell_height)

        board_width_pixels = self.board_width * cell_size
        board_height_pixels = self.board_height * cell_size
        board_x = (self.window_width - board_width_pixels) // 2
        board_y = (
            top_bar_height + (game_area_height - board_height_pixels) // 2
        )

        try:
            board = self.env.get_board_state()

            for row in range(self.board_height):
                for col in range(self.board_width):
                    cell_x = board_x + col * cell_size
                    cell_y = board_y + row * cell_size
                    cell_rect = pygame.Rect(
                        cell_x, cell_y, cell_size, cell_size
                    )

                    cell_type = (
                        board[row + 1][col + 1]
                        if (
                            row + 1 < board.shape[0]
                            and col + 1 < board.shape[1]
                        )
                        else 0
                    )
                    color = {
                        1: ui.DARK_GRAY,
                        2: ui.DARK_BLUE,
                        3: ui.LIGHT_BLUE,
                        4: ui.GREEN,
                        5: ui.RED,
                    }.get(cell_type, ui.WHITE)

                    pygame.draw.rect(self.screen, color, cell_rect)
                    pygame.draw.rect(self.screen, ui.DARK_GRAY, cell_rect, 1)
        except Exception:
            for row in range(self.board_height):
                for col in range(self.board_width):
                    cell_x = board_x + col * cell_size
                    cell_y = board_y + row * cell_size
                    cell_rect = pygame.Rect(
                        cell_x, cell_y, cell_size, cell_size
                    )
                    pygame.draw.rect(self.screen, ui.WHITE, cell_rect)
                    pygame.draw.rect(self.screen, ui.DARK_GRAY, cell_rect, 1)

    def _render_metrics_pygame(self):
        x = self.metrics_x
        spacing = ui.BUTTON_SPACING
        min_right_space = 300
        max_metrics_x = self.window_width - min_right_space

        metrics = [
            f"Session: {self.current_session + 1} / {self.general.sessions}"
        ]

        if not self.max_mode:
            snake_length = len(self.env.snake) if self.env.snake else 0
            metrics.append(f"Steps: {self.current_session_steps}")
            metrics.append(f"Length: {snake_length}")

        metrics.append(f"Max Length: {self.all_time_highest_length}")

        for metric_text in metrics:
            surface, rect = ui.render_text_smooth(
                ui.FONT_SMALL, metric_text, ui.WHITE
            )

            rect.x = x
            rect.y = self.baseline_y - rect.y

            if x + rect.width <= max_metrics_x:
                self.screen.blit(surface, rect)
                x += rect.width + spacing
            else:
                break

        return x
