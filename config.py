import pygame
import time

import ui

from general import General
from environment import Environment
from agent import Agent
from interpreter import Interpreter
from game import Game


class Config:

    def __init__(
        self,
        previous_config_params=None,
        screen=None,
        display_width=None,
        display_height=None,
        cli_args=None,
    ):
        self.screen = screen
        self.display_width = display_width
        self.display_height = display_height
        ui.clear_screen(self.screen)

        ui.init_logical_window_size(
            self, self.display_width, self.display_height
        )
        pygame.display.set_caption("Snake Game Configuration")
        ui.init_render_surface(self)

        self.padding = ui.CONTENT_PADDING
        self.label_width = ui.LABEL_WIDTH

        self.last_window_size = (self.display_width, self.display_height)

        self.clock = pygame.time.Clock()

        self.config_params = {
            "general": {
                "sessions": {
                    "name": "Sessions",
                    "default": str(General.DEFAULT_SESSIONS),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Total number of game rounds to play.",
                },
                "mode": {
                    "name": "Control Mode",
                    "default": General.DEFAULT_MODE,
                    "type": "dropdown",
                    "options": General.VALID_MODES,
                    "description": (
                        "Auto mode (automatic progression) or Manual mode "
                        "(step-by-step control)."
                    ),
                },
                "speed": {
                    "name": "Speed",
                    "default": str(Environment.DEFAULT_STEP_INTERVAL),
                    "type": "dropdown",
                    "options": [
                        str(k) if isinstance(k, (int, float)) else k
                        for k in Game.SPEED_OPTION_NAMES.keys()
                    ],
                    "visible_modes": ["auto"],
                    "description": (
                        "Game processing speed (steps per second). "
                        "Only applies in auto mode. "
                        "Max = unlimited speed with minimal rendering."
                    ),
                },
                "agent_mode": {
                    "name": "Agent Mode",
                    "default": General.DEFAULT_AGENT_MODE,
                    "type": "dropdown",
                    "options": General.VALID_AGENT_MODES,
                    "description": (
                        "Train (learn new behavior) or Test "
                        "(run existing model)."
                    ),
                },
            },
            "environment": {
                "board_width": {
                    "name": "Board Width",
                    "default": str(Environment.DEFAULT_BOARD_WIDTH),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Width of the game grid.",
                },
                "board_height": {
                    "name": "Board Height",
                    "default": str(Environment.DEFAULT_BOARD_HEIGHT),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Height of the game grid.",
                },
                "initial_snake_length": {
                    "name": "Initial Snake Length",
                    "default": str(Environment.DEFAULT_INITIAL_SNAKE_LENGTH),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Starting size of the snake.",
                },
                "green_apples": {
                    "name": "Green Apples",
                    "default": str(Environment.DEFAULT_GREEN_APPLES),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Number of reward apples on the board.",
                },
                "red_apples": {
                    "name": "Red Apples",
                    "default": str(Environment.DEFAULT_RED_APPLES),
                    "type": "int",
                    "visible_modes": ["auto", "manual"],
                    "description": "Number of penalty apples on the board.",
                },
            },
            "interpreter": {
                "green_apple_reward": {
                    "name": "Green Apple Reward",
                    "default": str(Interpreter.DEFAULT_GREEN_APPLE_REWARD),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": "Points given for eating a green apple.",
                },
                "red_apple_reward": {
                    "name": "Red Apple Reward",
                    "default": str(Interpreter.DEFAULT_RED_APPLE_REWARD),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": "Points deducted for eating a red apple.",
                },
                "empty_cell_reward": {
                    "name": "Empty Cell Reward",
                    "default": str(Interpreter.DEFAULT_EMPTY_CELL_REWARD),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": (
                        "Points deducted for each step (encourages speed)."
                    ),
                },
                "game_over_reward": {
                    "name": "Game Over Reward",
                    "default": str(Interpreter.DEFAULT_GAME_OVER_REWARD),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": "Points deducted for crashing (game over).",
                },
            },
            "agent": {
                "learning_rate": {
                    "name": "Learning Rate",
                    "default": str(Agent.DEFAULT_LEARNING_RATE),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": (
                        "How fast the agent learns. "
                        "High = unstable; Low = slow."
                    ),
                },
                "gamma": {
                    "name": "Discount Factor",
                    "default": str(Agent.DEFAULT_GAMMA),
                    "type": "float",
                    "visible_modes": ["train"],
                    "description": (
                        "Importance of future rewards "
                        "(0=short-sighted, 1=long-term)."
                    ),
                },
                "batch_size": {
                    "name": "Batch Size",
                    "default": str(Agent.DEFAULT_BATCH_SIZE),
                    "type": "int",
                    "visible_modes": ["train"],
                    "description": (
                        "Number of past experiences to learn from at once."
                    ),
                },
                "memory_size": {
                    "name": "Memory Size",
                    "default": str(Agent.DEFAULT_MEMORY_SIZE),
                    "type": "int",
                    "visible_modes": ["train"],
                    "description": (
                        "Maximum number of past experiences to remember."
                    ),
                },
                "target_update_frequency": {
                    "name": "Target Update Interval",
                    "default": str(Agent.DEFAULT_TARGET_UPDATE_FREQUENCY),
                    "type": "int",
                    "visible_modes": ["train"],
                    "description": (
                        "How often to update the stable target network."
                    ),
                },
                "model_path": {
                    "name": "Model Path",
                    "default": Agent.DEFAULT_MODEL_PATH,
                    "type": "str",
                    "visible_modes": ["test"],
                    "description": "File path to save/load the trained model.",
                },
                "num_hidden_layers": {
                    "name": "Number of Hidden Layers",
                    "default": str(Agent.DEFAULT_NUM_HIDDEN_LAYERS),
                    "type": "int",
                    "visible_modes": ["train"],
                    "description": (
                        "Depth of the neural network "
                        "(more = complex patterns)."
                    ),
                },
                "hidden_layer_size": {
                    "name": "Hidden Layers Size",
                    "default": str(Agent.DEFAULT_HIDDEN_LAYER_SIZE),
                    "type": "int",
                    "visible_modes": ["train"],
                    "description": (
                        "Width of each neural network layer "
                        "(neurons per layer)."
                    ),
                },
                "activation": {
                    "name": "Activation Function",
                    "default": Agent.DEFAULT_ACTIVATION,
                    "type": "dropdown",
                    "options": Agent.VALID_ACTIVATIONS,
                    "visible_modes": ["train"],
                    "description": (
                        "Mathematical function " "for neuron activation."
                    ),
                },
                "temperature": {
                    "name": "Temperature",
                    "default": str(Agent.DEFAULT_TEMPERATURE),
                    "type": "float",
                    "visible_modes": ["train", "test"],
                    "description": (
                        "Action selection randomness "
                        "(0=greedy, 1=softmax, higher=more random)."
                    ),
                },
            },
        }

        for category in self.config_params:
            for param_name in self.config_params[category]:
                self.config_params[category][param_name]["value"] = (
                    self.config_params[category][param_name]["default"]
                )

        if previous_config_params:
            for category in self.config_params:
                if category in previous_config_params:
                    for param_name in self.config_params[category]:
                        if param_name in previous_config_params[category]:
                            self.config_params[category][param_name][
                                "value"
                            ] = previous_config_params[category][param_name][
                                "value"
                            ]

        self.auto_start = False
        if cli_args and cli_args.sessions is not None:
            self.config_params["general"]["sessions"]["value"] = str(
                cli_args.sessions
            )
            self.auto_start = True

        self.running = True
        self.scroll_offset = 0
        self.element_spacing = ui.ELEMENT_SPACING
        self.scroll_bar_dragging = False
        self.scroll_bar_hover = False
        self.scroll_bar_drag_info = None
        self.active_input = None
        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
        self.input_text = ""
        self.input_cursor = 0
        self.open_dropdown = None
        self.open_dropdown_field_rect = None
        self.dropdown_options = []
        self.dropdown_selected = 0
        self.dropdown_hover = None
        self.dropdown_option_hover = None
        self.hovered_input_field = None
        self.model_path_hover = False
        self.start_button_hover = False
        self.reset_button_hover = False
        self.start_button_rect = None
        self.reset_button_rect = None
        self.hovered_param_description = None
        self.bar_rect = None

        self.errors = {}

        self.option_display_names = {
            "mode": {mode: mode.capitalize() for mode in General.VALID_MODES},
            "agent_mode": {
                mode: mode.capitalize() for mode in General.VALID_AGENT_MODES
            },
            "speed": {
                str(k) if isinstance(k, (int, float)) else k: v
                for k, v in Game.SPEED_OPTION_NAMES.items()
            },
            "activation": {
                act: act.capitalize() for act in Agent.VALID_ACTIVATIONS
            },
        }

        self.max_dropdown_width = self._calculate_max_dropdown_width()
        base_field_width = max(
            ui.calculate_input_width(), self.max_dropdown_width
        )
        self.category_box_width = (
            self.padding + self.label_width + base_field_width + self.padding
        )

    def _get_option_display_name(self, param_name, option_value):
        if param_name in self.option_display_names:
            return self.option_display_names[param_name].get(
                option_value, option_value.replace("_", " ").title()
            )
        return option_value.replace("_", " ").title()

    def _calculate_max_dropdown_width(self):
        max_width = 0
        for category, params in self.config_params.items():
            for param_name, param_data in params.items():
                if param_data.get("type") == "dropdown":
                    options = param_data.get("options", [])
                    dropdown_width = ui.calculate_dropdown_width(
                        options,
                        ui.FONT_SMALL,
                        lambda opt: self._get_option_display_name(
                            param_name, str(opt)
                        ),
                    )
                    max_width = max(max_width, dropdown_width)
        return max_width if max_width > 0 else ui.calculate_input_width()

    def _get_current_general_mode(self):
        return self.config_params["general"]["mode"]["value"]

    def _get_current_agent_mode(self):
        return self.config_params["general"]["agent_mode"]["value"]

    def _is_parameter_visible(self, category, param_name):
        param_data = self.config_params[category][param_name]
        if "visible_modes" not in param_data:
            return True

        visible_modes = param_data["visible_modes"]
        if category == "general":
            return self._get_current_general_mode() in visible_modes
        elif category == "environment":
            return self._get_current_general_mode() in visible_modes
        elif category == "agent":
            return self._get_current_agent_mode() in visible_modes
        elif category == "interpreter":
            return self._get_current_agent_mode() in visible_modes
        return True

    def _clear_error(self, category, param_name):
        if (category, param_name) in self.errors:
            del self.errors[(category, param_name)]

    def _get_error_spacing(self, category, param_name):
        return ui.ERROR_SPACING if (category, param_name) in self.errors else 0

    def _validate_category(
        self, category_name, validator_class, params_getter, set_mode=None
    ):
        validator = validator_class()
        if set_mode:
            validator.mode = set_mode
        params = params_getter()
        validation_errors = validator.validate(params)
        for k, v in validation_errors.items():
            if v:
                self.errors[(category_name, k)] = v
        return validator

    def _validate_all_parameters(self):
        self.errors = {}

        general = self._validate_category(
            "general",
            General,
            lambda: {
                k: self.config_params["general"][k]["value"]
                for k in self.config_params["general"]
            },
        )

        environment = self._validate_category(
            "environment",
            Environment,
            lambda: {
                k: self.config_params["environment"][k]["value"]
                for k in self.config_params["environment"]
            },
        )

        agent_mode = self.config_params["general"]["agent_mode"]["value"]
        agent = self._validate_category(
            "agent",
            Agent,
            lambda: (
                {
                    k: self.config_params["agent"][k]["value"]
                    for k in self.config_params["agent"]
                    if k != "model_path"
                }
                if agent_mode == "train"
                else {
                    "model_path": (
                        self.config_params["agent"]["model_path"]["value"]
                    ),
                    "temperature": (
                        self.config_params["agent"]["temperature"]["value"]
                    ),
                    "num_hidden_layers": (
                        self.config_params["agent"]["num_hidden_layers"][
                            "value"
                        ]
                    ),
                    "hidden_layer_size": (
                        self.config_params["agent"]["hidden_layer_size"][
                            "value"
                        ]
                    ),
                    "activation": (
                        self.config_params["agent"]["activation"]["value"]
                    ),
                }
            ),
            set_mode=agent_mode,
        )

        interpreter = self._validate_category(
            "interpreter",
            Interpreter,
            lambda: {
                k: self.config_params["interpreter"][k]["value"]
                for k in self.config_params["interpreter"]
            },
        )

        return (
            None
            if self.errors
            else (general, environment, agent, interpreter, agent_mode)
        )

    def _configure_components(
        self, general, environment, agent, interpreter, agent_mode
    ):
        general.sessions = int(
            self.config_params["general"]["sessions"]["value"]
        )
        general.mode = self.config_params["general"]["mode"]["value"]
        environment.mode = self.config_params["general"]["mode"]["value"]

        MAX_SPEED_INTERVAL = 0.001

        if general.mode == "auto" and "speed" in self.config_params["general"]:
            speed_value = self.config_params["general"]["speed"]["value"]
            if speed_value == "max":
                environment.step_interval = MAX_SPEED_INTERVAL
            else:
                environment.step_interval = float(speed_value)

        agent.build()
        interpreter.mode = agent_mode

    def start_game(self):
        if self.active_input:
            self._save_input()

        result = self._validate_all_parameters()
        if result is None:
            return
        general, environment, agent, interpreter, agent_mode = result

        self._configure_components(
            general, environment, agent, interpreter, agent_mode
        )

        def show_config_callback(
            screen=None, display_width=None, display_height=None
        ):
            new_config = Config(
                previous_config_params=self.config_params,
                screen=screen,
                display_width=display_width,
                display_height=display_height,
            )
            new_config.run()

        def build_summary_callback(
            max_snake_lengths,
            max_durations,
            avg_rewards,
            avg_losses,
            q_value_magnitudes=None,
            screen=None,
            display_width=None,
            display_height=None,
        ):
            from summary import Summary

            summary = Summary(
                show_config_callback,
                screen=screen,
                display_width=display_width,
                display_height=display_height,
                agent=agent,
            )
            summary.build(
                max_snake_lengths,
                max_durations,
                avg_rewards,
                avg_losses,
                q_value_magnitudes=q_value_magnitudes,
            )
            summary.run()

        try:
            if not pygame.get_init():
                self.running = False
                return
        except Exception:
            self.running = False
            return

        try:
            ui.clear_screen(self.screen)
        except (pygame.error, AttributeError):
            self.running = False
            return

        from game import Game

        game = Game(
            general,
            environment,
            agent,
            interpreter,
            build_summary_callback,
            screen=self.screen,
            display_width=self.display_width,
            display_height=self.display_height,
        )
        self.running = False
        game.run()

    def run(self):
        if self.auto_start:
            self.start_game()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    else:
                        self._handle_key_press(event)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self._handle_mouse_click(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        self.scroll_bar_dragging = False
                        self.scroll_bar_drag_info = None
                elif event.type == pygame.MOUSEMOTION:
                    self._handle_mouse_motion(event.pos)
                elif event.type == pygame.MOUSEWHEEL:
                    self._handle_scroll(event.y)

            if not self.running:
                break

            if not ui.safe_render_and_flip(self):
                break

            self.clock.tick(30)
        pygame.quit()

    def _handle_key_press(self, event):
        if self.active_input:
            self._handle_input_key(event)
        elif self.open_dropdown:
            self._handle_dropdown_key(event.key)

    def _handle_input_key(self, event):
        key = event.key
        if key == pygame.K_RETURN:
            self._save_input()
            return
        elif key == pygame.K_ESCAPE:
            self.active_input = None
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
            return
        elif key == pygame.K_BACKSPACE:
            if self.input_cursor > 0:
                self.input_text = (
                    self.input_text[: self.input_cursor - 1]
                    + self.input_text[self.input_cursor:]
                )
                self.input_cursor -= 1
            return
        elif key == pygame.K_DELETE:
            if self.input_cursor < len(self.input_text):
                self.input_text = (
                    self.input_text[: self.input_cursor]
                    + self.input_text[self.input_cursor + 1:]
                )
            return
        elif key == pygame.K_LEFT:
            if self.input_cursor > 0:
                self.input_cursor -= 1
            return
        elif key == pygame.K_RIGHT:
            if self.input_cursor < len(self.input_text):
                self.input_cursor += 1
            return
        elif key == pygame.K_HOME:
            self.input_cursor = 0
            return
        elif key == pygame.K_END:
            self.input_cursor = len(self.input_text)
            return
        elif event.unicode and event.unicode.isprintable():
            self.input_text = (
                self.input_text[: self.input_cursor]
                + event.unicode
                + self.input_text[self.input_cursor:]
            )
            self.input_cursor += 1

    def _handle_dropdown_key(self, key):
        if key == pygame.K_ESCAPE:
            self.open_dropdown = None
        elif key == pygame.K_UP:
            self.dropdown_selected = max(0, self.dropdown_selected - 1)
        elif key == pygame.K_DOWN:
            self.dropdown_selected = min(
                len(self.dropdown_options) - 1, self.dropdown_selected + 1
            )
        elif key == pygame.K_RETURN:
            self._save_dropdown_selection()

    def _handle_mouse_motion(self, pos):
        x, y = pos
        self.hovered_param_description = None

        if self.scroll_bar_dragging:
            geometry = ui.calculate_scroll_bar_geometry(
                self.window_width,
                self.window_height,
                self._calculate_content_height(),
                self.scroll_offset,
            )
            if geometry and getattr(self, "scroll_bar_drag_info", None):
                self.scroll_offset = ui.handle_scroll_bar_drag(
                    geometry, y, self.scroll_bar_drag_info
                )
            return

        self.scroll_bar_hover = False
        self.dropdown_hover = None
        self.dropdown_option_hover = None
        self.hovered_input_field = None
        self.model_path_hover = False
        self.start_button_hover = False
        self.reset_button_hover = False

        geometry = ui.calculate_scroll_bar_geometry(
            self.window_width,
            self.window_height,
            self._calculate_content_height(),
            self.scroll_offset,
        )
        self.scroll_bar_hover = (
            geometry["track_rect"].collidepoint(x, y) if geometry else False
        )

        config_x = (self.window_width - self.category_box_width) // 2
        config_y = -self.scroll_offset

        separator_height = ui.SEPARATOR_HEIGHT
        category_index = 0

        for category, params in self.config_params.items():
            if not any(
                self._is_parameter_visible(category, p) for p in params
            ):
                continue

            if category_index > 0:
                config_y += separator_height
            category_index += 1

            _, title_rect = ui.render_category_title(
                ui.FONT_MEDIUM, category.title()
            )
            config_y += (
                self.padding
                + title_rect.height
                + ui.TITLE_BOTTOM_SPACING
                + ui.TITLE_EXTRA_SPACING
            )

            for param_name, param_data in params.items():
                if not self._is_parameter_visible(category, param_name):
                    continue

                field_x = config_x + self.padding + self.label_width
                field_y = config_y + ui.FIELD_VERTICAL_OFFSET

                if param_data["type"] == "dropdown":
                    field_rect = pygame.Rect(
                        field_x,
                        field_y,
                        self.max_dropdown_width,
                        ui.ELEMENT_HEIGHT,
                    )
                else:
                    field_rect = ui.create_input_rect(field_x, field_y)

                if param_data["type"] == "dropdown":
                    if field_rect.collidepoint(x, y):
                        self.dropdown_hover = (category, param_name)

                    if self.open_dropdown == (category, param_name):
                        visible_options = [
                            opt
                            for opt in self.dropdown_options
                            if opt != param_data["value"]
                        ]
                        dropdown_height = (
                            len(visible_options) * ui.DROPDOWN_OPTION_HEIGHT
                        )
                        dropdown_y = field_rect.bottom - 1
                        dropdown_rect = pygame.Rect(
                            field_rect.x,
                            dropdown_y,
                            field_rect.width,
                            dropdown_height,
                        )

                        if dropdown_rect.collidepoint(x, y):
                            option_index = int(
                                (y - dropdown_y) // ui.DROPDOWN_OPTION_HEIGHT
                            )
                            if 0 <= option_index < len(visible_options):
                                self.dropdown_option_hover = option_index

                row_rect = pygame.Rect(
                    config_x, config_y, self.category_box_width, ui.ROW_HEIGHT
                )

                if (
                    row_rect.collidepoint(x, y)
                    and self.dropdown_option_hover is None
                ):
                    if "description" in param_data:
                        self.hovered_param_description = param_data[
                            "description"
                        ]

                if param_data["type"] != "dropdown":
                    if (
                        self.bar_rect
                        and not self.bar_rect.collidepoint(x, y)
                        and field_rect.collidepoint(x, y)
                    ):
                        self.hovered_input_field = (category, param_name)
                        if category == "agent" and param_name == "model_path":
                            self.model_path_hover = True

                config_y += self._get_error_spacing(category, param_name)
                config_y += ui.ROW_HEIGHT

            config_y -= ui.CATEGORY_BOTTOM_ADJUSTMENT
            config_y += self.padding

        if self.hovered_input_field:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_IBEAM)
        else:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)

        if self.start_button_rect and self.start_button_rect.collidepoint(
            x, y
        ):
            self.start_button_hover = True
        elif self.reset_button_rect and self.reset_button_rect.collidepoint(
            x, y
        ):
            self.reset_button_hover = True

    def _handle_mouse_click(self, pos):
        x, y = pos

        geometry = ui.calculate_scroll_bar_geometry(
            self.window_width,
            self.window_height,
            self._calculate_content_height(),
            self.scroll_offset,
        )
        if geometry and geometry["track_rect"].collidepoint(x, y):
            new_scroll_offset, is_dragging, drag_info = (
                ui.handle_scroll_bar_click(geometry, x, y, self.scroll_offset)
            )
            self.scroll_offset = new_scroll_offset
            if is_dragging:
                self.scroll_bar_dragging = True
                self.scroll_bar_drag_info = drag_info

            if self.open_dropdown:
                self.open_dropdown = None
            return

        if self.start_button_rect and self.start_button_rect.collidepoint(
            x, y
        ):
            if self.open_dropdown:
                self.open_dropdown = None
            self.start_game()
            return

        if self.reset_button_rect and self.reset_button_rect.collidepoint(
            x, y
        ):
            if self.open_dropdown:
                self.open_dropdown = None
            self.reset_to_defaults()
            return

        config_x = (self.window_width - self.category_box_width) // 2
        config_y = -self.scroll_offset
        separator_height = ui.SEPARATOR_HEIGHT
        category_index = 0

        for category, params in self.config_params.items():
            if not any(
                self._is_parameter_visible(category, p) for p in params.keys()
            ):
                continue
            if category_index > 0:
                config_y += separator_height
            category_index += 1

            _, rect = ui.render_category_title(
                ui.FONT_MEDIUM, category.title()
            )
            config_y += self.padding + rect.height + 10 + 13

            for param_name, param_data in params.items():
                if not self._is_parameter_visible(category, param_name):
                    continue

                field_x = config_x + self.padding + self.label_width
                field_y = config_y + ui.FIELD_VERTICAL_OFFSET
                if param_data["type"] == "dropdown":
                    field_rect = pygame.Rect(
                        field_x,
                        field_y,
                        self.max_dropdown_width,
                        ui.ELEMENT_HEIGHT,
                    )
                else:
                    field_rect = ui.create_input_rect(field_x, field_y)

                if field_rect.collidepoint(x, y):

                    if self.open_dropdown == (category, param_name):
                        self.open_dropdown = None
                        return

                    if param_data["type"] == "dropdown":
                        if self.active_input:
                            self._save_input()
                        self.open_dropdown = (category, param_name)
                        self.dropdown_options = param_data["options"]
                        self.dropdown_selected = param_data["options"].index(
                            param_data["value"]
                        )
                        return

                    if self.open_dropdown:
                        self.open_dropdown = None
                    if self.active_input:
                        self._save_input()
                    self.active_input = (category, param_name)
                    self.input_text = param_data["value"]
                    self.input_cursor = len(self.input_text)
                    return

                if self.open_dropdown == (category, param_name):
                    visible_options = [
                        opt
                        for opt in self.dropdown_options
                        if opt != param_data["value"]
                    ]
                    dropdown_height = len(visible_options) * 25
                    dropdown_y = field_rect.bottom - 1
                    dropdown_rect = pygame.Rect(
                        field_rect.x,
                        dropdown_y,
                        field_rect.width,
                        dropdown_height,
                    )

                    if dropdown_rect.collidepoint(x, y):
                        visible_index = (y - dropdown_y) // 25
                        if 0 <= visible_index < len(visible_options):
                            self.dropdown_selected = (
                                self.dropdown_options.index(
                                    visible_options[int(visible_index)]
                                )
                            )
                            self._save_dropdown_selection()
                        return

                config_y += self._get_error_spacing(category, param_name)
                config_y += ui.ROW_HEIGHT
            config_y -= ui.CATEGORY_BOTTOM_ADJUSTMENT
            config_y += self.padding

        if self.open_dropdown:
            self.open_dropdown = None
        if self.active_input:
            self._save_input()

    def _validate_model_path(self, model_path):
        agent_mode = self.config_params["general"]["agent_mode"]["value"]
        if agent_mode == "test":
            from agent import Agent

            agent = Agent()
            agent.mode = "test"
            agent_params = {
                "model_path": model_path,
                "temperature": self.config_params["agent"]["temperature"][
                    "value"
                ],
                "num_hidden_layers": self.config_params["agent"][
                    "num_hidden_layers"
                ]["value"],
                "hidden_layer_size": self.config_params["agent"][
                    "hidden_layer_size"
                ]["value"],
                "activation": self.config_params["agent"]["activation"][
                    "value"
                ],
            }
            agent_errors = agent.validate(agent_params)
            if "model_path" in agent_errors and agent_errors["model_path"]:
                self.errors[("agent", "model_path")] = agent_errors[
                    "model_path"
                ]
            elif ("agent", "model_path") in self.errors:
                del self.errors[("agent", "model_path")]

    def _save_input(self):
        if not self.active_input:
            return
        category, param_name = self.active_input
        param_data = self.config_params[category][param_name]

        param_data["value"] = self.input_text

        if category == "agent" and param_name == "model_path":
            self._validate_model_path(self.input_text)
        else:
            self._clear_error(category, param_name)

        self.active_input = None
        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)

    def _save_dropdown_selection(self):
        if not self.open_dropdown:
            return
        category, param_name = self.open_dropdown
        param_data = self.config_params[category][param_name]
        selected_value = self.dropdown_options[self.dropdown_selected]
        param_data["value"] = selected_value
        self._clear_error(category, param_name)
        self.open_dropdown = None

    def _handle_scroll(self, scroll_y):
        self.scroll_offset -= scroll_y * ui.SCROLL_STEP
        max_scroll = ui.calculate_max_scroll(
            self._calculate_content_height(), self.window_height
        )
        self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))

    def _calculate_content_height(self):
        height = 0
        separator_height = ui.SEPARATOR_HEIGHT
        category_index = 0

        for category, params in self.config_params.items():
            if not any(
                self._is_parameter_visible(category, p) for p in params.keys()
            ):
                continue
            if category_index > 0:
                height += separator_height
            category_index += 1

            _, rect = ui.render_category_title(
                ui.FONT_MEDIUM, category.title()
            )
            height += self.padding + rect.height + 10 + 13

            for pname in params:
                if self._is_parameter_visible(category, pname):
                    height += ui.ROW_HEIGHT
                    if (category, pname) in self.errors:
                        height += ui.ERROR_SPACING

            height -= ui.CATEGORY_BOTTOM_ADJUSTMENT
            height += self.padding

        height += self.padding
        return height

    def _render_tooltip(self):
        if not self.hovered_param_description:
            return
        mouse_pos = pygame.mouse.get_pos()
        text_surface, text_rect = ui.render_text_smooth(
            ui.FONT_SMALL, self.hovered_param_description, ui.WHITE
        )
        bg_rect = text_rect.copy()
        bg_rect.width += ui.TOOLTIP_PADDING_X
        bg_rect.height += ui.TOOLTIP_PADDING_Y
        bg_rect.topleft = (
            mouse_pos[0] + ui.TOOLTIP_OFFSET,
            mouse_pos[1] + ui.TOOLTIP_OFFSET,
        )

        if bg_rect.right > self.window_width:
            bg_rect.right = mouse_pos[0] - 5
        if bg_rect.bottom > self.window_height:
            bg_rect.bottom = mouse_pos[1] - 5
        text_rect.center = bg_rect.center

        pygame.draw.rect(
            self.screen,
            ui.DARK_GRAY,
            bg_rect,
            border_radius=bg_rect.height // 2,
        )
        self.screen.blit(text_surface, text_rect)

    def render(self):
        ui.update_window_size(self, update_display=True)

        self.screen.fill(ui.BLACK)

        self._render_config_area()
        geometry = ui.calculate_scroll_bar_geometry(
            self.window_width,
            self.window_height,
            self._calculate_content_height(),
            self.scroll_offset,
        )
        ui.render_scroll_bar(
            self.screen,
            geometry,
            self.scroll_bar_hover,
            self.scroll_bar_dragging,
        )
        self._render_dropdown_on_top()
        self._render_tooltip()

        config_x = (self.window_width - self.category_box_width) // 2
        self._render_buttons(config_x)

    def _calculate_separator_positions(self):
        separator_height = ui.SEPARATOR_HEIGHT
        separators = []
        current_pos = 0
        for category, params in self.config_params.items():
            if not any(
                self._is_parameter_visible(category, p) for p in params.keys()
            ):
                continue
            if current_pos > 0:
                separators.append(current_pos)
                current_pos += separator_height
            _, rect = ui.render_category_title(
                ui.FONT_MEDIUM, category.title()
            )
            cat_height = (
                self.padding
                + rect.height
                + ui.TITLE_BOTTOM_SPACING
                + ui.TITLE_EXTRA_SPACING
            )
            for pname in params:
                if self._is_parameter_visible(category, pname):
                    cat_height += ui.ROW_HEIGHT
                    if (category, pname) in self.errors:
                        cat_height += ui.ERROR_SPACING
            current_pos += (
                cat_height - ui.CATEGORY_BOTTOM_ADJUSTMENT + self.padding
            )
        return separators

    def _render_parameter_dropdown(
        self,
        config_x,
        field_rect,
        category,
        param_name,
        param_data,
        label_surf,
        label_y,
    ):
        is_hovered = self.dropdown_hover == (category, param_name)
        is_open = self.open_dropdown == (category, param_name)
        color = ui.LIGHT_GRAY if is_hovered else ui.GRAY
        if is_open:
            ui.draw_rounded_rect(
                self.screen,
                field_rect,
                color,
                top_radius=field_rect.height // 2,
                bottom_radius=0,
            )
        else:
            ui.draw_rounded_rect(
                self.screen, field_rect, color, radius=field_rect.height // 2
            )
        display_value = self._get_option_display_name(
            param_name, str(param_data["value"])
        )
        arrow_space = (
            ui.DROPDOWN_ARROW_SPACING
            + (ui.DROPDOWN_ARROW_SIZE * 2)
            + ui.ELEMENT_PADDING
        )
        available_width = field_rect.width - ui.ELEMENT_PADDING - arrow_space
        display_value = ui.truncate_text_to_fit(
            ui.FONT_SMALL, display_value, available_width
        )
        val_surf, val_rect = ui.render_text_smooth(
            ui.FONT_SMALL, display_value, ui.WHITE
        )
        val_y = int(field_rect.centery - val_rect.height / 2)
        self.screen.blit(val_surf, (field_rect.x + ui.ELEMENT_PADDING, val_y))
        label_pos = (config_x + self.padding, label_y)
        self.screen.blit(label_surf, label_pos)
        if is_open:
            if label_surf.get_flags() & pygame.SRCALPHA:
                self.open_dropdown_label_saved = label_surf
            else:
                alpha_surf = pygame.Surface(
                    label_surf.get_size(), pygame.SRCALPHA
                )
                alpha_surf.blit(label_surf, (0, 0))
                self.open_dropdown_label_saved = alpha_surf
            self.open_dropdown_label_pos = label_pos
        arrow_cx = (
            field_rect.right - ui.ELEMENT_PADDING - ui.DROPDOWN_ARROW_SIZE
        )
        arrow_cy = field_rect.centery
        ui.draw_dropdown_arrow(
            self.screen, arrow_cx, arrow_cy, ui.DROPDOWN_ARROW_SIZE, is_open
        )

    def _render_parameter_input(
        self,
        field_rect,
        category,
        param_name,
        param_data,
        label_surf,
        config_x,
        label_y,
    ):
        padding = ui.ELEMENT_PADDING
        if self.active_input == (category, param_name):
            pygame.draw.rect(
                self.screen,
                ui.LIGHT_GRAY,
                field_rect,
                width=2,
                border_radius=field_rect.height // 2,
            )
            available_width = field_rect.width - (padding * 2)

            text_before_cursor = self.input_text[: self.input_cursor]
            cursor_x = (
                ui.render_text_smooth(
                    ui.FONT_SMALL, text_before_cursor, ui.WHITE
                )[1].width
                if text_before_cursor
                else 0
            )

            text_surf, text_rect = ui.render_text_smooth(
                ui.FONT_SMALL, self.input_text, ui.WHITE
            )
            val_y = ui.calculate_input_text_y(field_rect, text_rect)

            scroll_offset = 0
            if text_rect.width > available_width:
                cursor_margin = ui.CURSOR_MARGIN
                if cursor_x + padding > available_width:
                    scroll_offset = cursor_x - available_width + cursor_margin
                scroll_offset = max(
                    0, min(scroll_offset, text_rect.width - available_width)
                )

            if text_rect.width > available_width:
                border_width = 2
                clipped_height = field_rect.bottom - val_y - border_width
                clipped_surf = pygame.Surface(
                    (available_width, clipped_height)
                )
                clipped_surf.fill(ui.BLACK)
                clipped_surf.blit(text_surf, (-scroll_offset, 0))
                self.screen.blit(clipped_surf, (field_rect.x + padding, val_y))
            else:
                self.screen.blit(text_surf, (field_rect.x + padding, val_y))

            if int(time.time() * 2) % 2:
                cx = field_rect.x + padding + cursor_x - scroll_offset
                cx = max(
                    field_rect.x + padding, min(cx, field_rect.right - padding)
                )
                if not self.input_text:
                    _, reference_text_rect = ui.render_text_smooth(
                        ui.FONT_SMALL, "A", ui.WHITE
                    )
                    cursor_y = ui.calculate_input_text_y(
                        field_rect, reference_text_rect
                    )
                    reference_height = ui.get_reference_text_height()
                else:
                    cursor_y = val_y
                    reference_height = ui.get_reference_text_height()
                pygame.draw.line(
                    self.screen,
                    ui.WHITE,
                    (cx, cursor_y),
                    (cx, cursor_y + reference_height),
                    1,
                )
        else:
            outline_color = ui.GRAY
            pygame.draw.rect(
                self.screen,
                outline_color,
                field_rect,
                width=2,
                border_radius=field_rect.height // 2,
            )
            available_width = field_rect.width - (padding * 2)
            display_text = ui.truncate_text_to_fit(
                ui.FONT_SMALL, str(param_data["value"]), available_width
            )
            val_surf, val_rect = ui.render_text_smooth(
                ui.FONT_SMALL, display_text, ui.WHITE
            )
            val_y = ui.calculate_input_text_y(field_rect, val_rect)
            self.screen.blit(val_surf, (field_rect.x + padding, val_y))
        self.screen.blit(label_surf, (config_x + self.padding, label_y))

    def _render_parameter_error(
        self, config_x, field_rect, category, param_name
    ):
        if (category, param_name) not in self.errors:
            return 0
        error_msg = ui.truncate_text_to_fit(
            ui.FONT_SMALL,
            self.errors[(category, param_name)],
            self.category_box_width - 2 * self.padding,
        )
        err_surf, _ = ui.render_text_smooth(ui.FONT_SMALL, error_msg, ui.RED)
        self.screen.blit(
            err_surf, (config_x + self.padding, field_rect.bottom + 2)
        )
        return ui.ERROR_SPACING

    def _render_buttons(self, config_x):
        bottom_bar_height = ui.BOTTOM_BAR_HEIGHT
        bar_y = self.window_height - bottom_bar_height

        self.bar_rect = pygame.Rect(
            0, bar_y, self.window_width, bottom_bar_height
        )
        pygame.draw.rect(self.screen, ui.DARK_GRAY, self.bar_rect)

        agent_mode = self.config_params["general"]["agent_mode"]["value"]
        button_text = (
            "Start Training" if agent_mode == "train" else "Start Testing"
        )

        start_button_width = ui.calculate_button_width(
            button_text, ui.FONT_SMALL
        )
        reset_button_width = ui.calculate_button_width(
            "Reset to Defaults", ui.FONT_SMALL
        )
        button_width = max(start_button_width, reset_button_width)
        btn_spacing = ui.BUTTON_SPACING
        total_buttons_width = button_width + btn_spacing + button_width
        btn_x = config_x + (self.category_box_width - total_buttons_width) // 2
        button_y = bar_y + (bottom_bar_height - ui.ELEMENT_HEIGHT) // 2

        reset_rect = pygame.Rect(
            btn_x, button_y, button_width, ui.ELEMENT_HEIGHT
        )
        ui.draw_button_with_text(
            self.screen,
            reset_rect,
            ui.FONT_SMALL,
            "Reset to Defaults",
            ui.WHITE,
            ui.GRAY,
            ui.LIGHT_GRAY,
            self.reset_button_hover,
        )
        self.reset_button_rect = reset_rect

        start_rect = pygame.Rect(
            btn_x + button_width + btn_spacing,
            button_y,
            button_width,
            ui.ELEMENT_HEIGHT,
        )
        ui.draw_button_with_text(
            self.screen,
            start_rect,
            ui.FONT_SMALL,
            button_text,
            ui.WHITE,
            ui.GRAY,
            ui.LIGHT_GRAY,
            self.start_button_hover,
        )
        self.start_button_rect = start_rect

    def _render_config_area(self):
        config_x = (self.window_width - self.category_box_width) // 2
        config_y = -self.scroll_offset
        separator_height = ui.SEPARATOR_HEIGHT
        bottom_bar_height = ui.BOTTOM_BAR_HEIGHT

        pygame.draw.rect(
            self.screen,
            ui.BLACK,
            (
                config_x,
                0,
                self.category_box_width,
                self.window_height - bottom_bar_height,
            ),
        )
        for sep_y in self._calculate_separator_positions():
            actual_y = sep_y - self.scroll_offset + ui.SEPARATOR_OFFSET
            ui.draw_separator(
                self.screen,
                config_x + self.padding,
                actual_y,
                self.category_box_width - 2 * self.padding,
            )

        category_index = 0
        for category, params in self.config_params.items():
            if not any(
                self._is_parameter_visible(category, p) for p in params.keys()
            ):
                continue
            if category_index > 0:
                config_y += separator_height
            category_index += 1

            title_surf, title_rect = ui.render_category_title(
                ui.FONT_MEDIUM, category.title()
            )
            config_y += self.padding
            self.screen.blit(title_surf, (config_x + self.padding, config_y))
            config_y += title_rect.height + 10 + 13

            for param_name, param_data in params.items():
                if not self._is_parameter_visible(category, param_name):
                    continue
                label_surf, label_rect = ui.render_text_smooth(
                    ui.FONT_SMALL, param_data["name"] + ":", ui.WHITE
                )
                field_y = config_y + ui.FIELD_VERTICAL_OFFSET
                field_x = config_x + self.padding + self.label_width
                label_y = int(
                    field_y + ui.ELEMENT_HEIGHT // 2 - label_rect.height / 2
                )

                if param_data["type"] == "dropdown":
                    field_rect = pygame.Rect(
                        field_x,
                        field_y,
                        self.max_dropdown_width,
                        ui.ELEMENT_HEIGHT,
                    )
                    self._render_parameter_dropdown(
                        config_x,
                        field_rect,
                        category,
                        param_name,
                        param_data,
                        label_surf,
                        label_y,
                    )
                    if self.open_dropdown == (category, param_name):
                        self.open_dropdown_field_rect = field_rect
                else:
                    field_rect = ui.create_input_rect(field_x, field_y)
                    self._render_parameter_input(
                        field_rect,
                        category,
                        param_name,
                        param_data,
                        label_surf,
                        config_x,
                        label_y,
                    )

                config_y += self._render_parameter_error(
                    config_x, field_rect, category, param_name
                )
                config_y += ui.ROW_HEIGHT
            config_y = config_y - ui.CATEGORY_BOTTOM_ADJUSTMENT + self.padding

    def _render_dropdown_on_top(self):
        if not self.open_dropdown or self.open_dropdown_field_rect is None:
            return
        category, param_name = self.open_dropdown
        param_data = self.config_params[category][param_name]
        field_rect = self.open_dropdown_field_rect

        opts = [o for o in self.dropdown_options if o != param_data["value"]]
        dd_y = field_rect.bottom

        right_padding = ui.DROPDOWN_ARROW_SPACING
        horizontal_padding = ui.ELEMENT_PADDING
        option_height = ui.DROPDOWN_OPTION_HEIGHT
        option_radius = option_height // 2

        for i, opt in enumerate(opts):
            opt_rect = pygame.Rect(
                field_rect.x,
                dd_y + i * option_height,
                field_rect.width,
                option_height,
            )
            is_hov = self.dropdown_option_hover == i
            option_color = ui.LIGHT_GRAY if is_hov else ui.GRAY

            corner_kwargs = {
                "border_top_left_radius": 0,
                "border_top_right_radius": 0,
                "border_bottom_left_radius": (
                    option_radius if i == len(opts) - 1 else 0
                ),
                "border_bottom_right_radius": (
                    option_radius if i == len(opts) - 1 else 0
                ),
            }
            pygame.draw.rect(
                self.screen, option_color, opt_rect, **corner_kwargs
            )

            display_opt = self._get_option_display_name(param_name, str(opt))
            display_opt = ui.truncate_text_to_fit(
                ui.FONT_SMALL,
                display_opt,
                field_rect.width - (horizontal_padding + right_padding),
            )
            txt, tr = ui.render_text_smooth(
                ui.FONT_SMALL, display_opt, ui.WHITE
            )
            ty = dd_y + i * option_height + (option_height - tr.height) // 2
            self.screen.blit(txt, (field_rect.x + horizontal_padding, ty))

    def reset_to_defaults(self):
        for category in self.config_params:
            for param_name in self.config_params[category]:
                if "default" in self.config_params[category][param_name]:
                    self.config_params[category][param_name]["value"] = (
                        self.config_params[category][param_name]["default"]
                    )
        self.errors = {}
