import ui
import gc
import torch
from io import BytesIO
import matplotlib.pyplot as plt
import pygame
import sys
import numpy as np
import matplotlib
import time

matplotlib.use("Agg")


class Summary:

    def __init__(
        self,
        show_config_callback,
        screen,
        display_width=None,
        display_height=None,
        agent=None,
    ):
        self.screen = screen
        self.display_width = display_width
        self.display_height = display_height

        ui.clear_screen(screen)

        ui.init_logical_window_size(
            self, self.display_width, self.display_height
        )
        pygame.display.set_caption("Training Technical Dashboard")

        ui.init_render_surface(self)

        self.clock = pygame.time.Clock()
        self.running = True
        self.show_config_callback = show_config_callback
        self.agent = agent
        self.should_call_callback = False

        self.back_button_rect = None
        self.save_button_rect = None
        self.back_button_hover = False
        self.save_button_hover = False

        if (
            self.agent
            and hasattr(self.agent, "model_path")
            and self.agent.model_path
        ):
            default_path = self.agent.model_path
            if not default_path.endswith(".pth"):
                default_path = "model.pth"
            self.model_path_input_text = default_path
        else:
            self.model_path_input_text = "model.pth"
        self.model_path_input_active = False
        self.model_path_input_cursor = len(self.model_path_input_text)
        self.model_path_input_rect = None
        self.model_path_input_hover = False
        self.model_path_error = None

        self.data = {}
        self.graphs = {}

        self.scroll_offset = 0
        self.scroll_bar_dragging = False
        self.scroll_bar_hover = False
        self.scroll_bar_drag_info = None

        self.padding = ui.CONTENT_PADDING
        self.category_box_width = int(self.logical_width * 0.9)

        self.last_window_size = (self.logical_width, self.logical_height)

    def _cleanup_matplotlib(self, fig, old_limit):
        if old_limit is not None:
            try:
                sys.setrecursionlimit(old_limit)
            except Exception:
                pass
        plt.close("all")

    def build(
        self,
        max_snake_lengths,
        max_durations,
        avg_rewards=None,
        avg_losses=None,
        q_value_magnitudes=None,
    ):

        plt.close("all")

        gc.collect()

        try:
            matplotlib.rcdefaults()
        except Exception:
            pass

        def filter_none(data):
            if data is None or len(data) == 0:
                return []

            filtered = [
                (
                    float(v)
                    if v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                    else np.nan
                )
                for v in data
            ]
            return np.array(filtered)

        self.data = {
            "lengths": (
                np.array(max_snake_lengths)
                if max_snake_lengths is not None and len(max_snake_lengths) > 0
                else []
            ),
            "rewards": filter_none(avg_rewards),
            "losses": filter_none(avg_losses),
            "q_values": filter_none(q_value_magnitudes),
            "durations": (
                np.array(max_durations)
                if max_durations is not None and len(max_durations) > 0
                else []
            ),
        }

        stats_width = ui.STATS_WIDTH
        graph_height = ui.GRAPH_HEIGHT

        content_width = self.category_box_width - (2 * self.padding)
        graph_width = content_width - stats_width - self.padding

        has_training_data = len(self.data["losses"]) > 0 and np.any(
            self.data["losses"] != 0
        )

        if has_training_data:

            self.graphs["snake_length"] = self._plot_snake_length(
                graph_width, graph_height
            )
            self.graphs["reward"] = self._plot_reward(
                graph_width, graph_height
            )
            self.graphs["loss"] = self._plot_loss(graph_width, graph_height)
            self.graphs["q_values"] = self._plot_q_values(
                graph_width, graph_height
            )
            self.graphs["exploration"] = self._plot_exploration(
                graph_width, graph_height
            )
        else:

            self.graphs["snake_length"] = self._plot_snake_length(
                graph_width, graph_height
            )
            self.graphs["reward"] = self._plot_reward(
                graph_width, graph_height
            )
            self.graphs["exploration"] = self._plot_duration(
                graph_width, graph_height
            )
            self.graphs["loss"] = None
            self.graphs["q_values"] = None

    def _create_matplotlib_surface(
        self, w, h, x, ys, labels, colors, title, ylabel, log_y=False
    ):
        fig = None
        ax = None
        old_limit = None

        MATPLOTLIB_RECURSION_LIMIT = 500

        plt.close("all")

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(MATPLOTLIB_RECURSION_LIMIT)

        dpi = 100
        fig = plt.figure(
            figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#121212"
        )
        ax = fig.add_subplot(111, facecolor="#121212")

        has_data = False
        valid_ys = [y for y in ys if y is not None and len(y) > 0]
        alpha = 0.6 if len(valid_ys) > 1 else 1.0

        for y, label, color in zip(ys, labels, colors):
            if y is not None and len(y) > 0:

                y_array = np.array(y, dtype=float)

                valid_mask = np.isfinite(y_array)

                if log_y:
                    valid_mask = valid_mask & (y_array > 0)

                if np.any(valid_mask):
                    has_data = True

                    c = tuple(v / 255 for v in color)

                    filtered_y = y_array[valid_mask]
                    filtered_x = np.array(x)[valid_mask[: len(x)]]
                    ax.plot(
                        filtered_x,
                        filtered_y,
                        label=label,
                        color=c,
                        linewidth=1.5,
                        alpha=alpha,
                    )

        if not has_data:

            ax.set_facecolor("#121212")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title("")
            ax.set_ylabel("")
            ax.set_xlabel("")
            ax.text(
                0.5,
                0.5,
                "No Data",
                ha="center",
                va="center",
                color="gray",
                fontsize=12,
            )
        else:
            if log_y and has_data:
                ax.set_yscale("log")

            ax.tick_params(colors="#CCCCCC", labelsize=7)
            ax.grid(True, color="#404040", linestyle="-", alpha=0.5)

            for spine in ax.spines.values():
                spine.set_color("#505050")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.set_title(title, color="white", fontsize=10, pad=10)
            ax.set_ylabel(ylabel, color="white", fontsize=8)
            ax.set_xlabel("Sessions", color="white", fontsize=8)

        plt.tight_layout(pad=1.5)

        buf = BytesIO()
        plt.savefig(
            buf,
            format="png",
            facecolor="#121212",
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.1,
        )
        buf.seek(0)
        surf = pygame.image.load(buf)
        buf.close()

        sys.setrecursionlimit(old_limit)

        plt.close(fig)
        plt.close("all")
        del fig, ax
        return surf

    def _create_matplotlib_surface_dual(
        self, w, h, x, y1, label1, color1, y2, label2, color2, title
    ):
        fig = None
        old_limit = None
        ax1 = None
        ax2 = None

        MATPLOTLIB_RECURSION_LIMIT = 500

        plt.close("all")

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(MATPLOTLIB_RECURSION_LIMIT)

        dpi = 100
        fig = plt.figure(
            figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#121212"
        )
        ax1 = fig.add_subplot(111, facecolor="#121212")

        c1 = tuple(v / 255 for v in color1)
        c2 = tuple(v / 255 for v in color2)

        has_data = False

        has_y1 = y1 is not None and len(y1) > 0
        has_y2 = y2 is not None and len(y2) > 0
        alpha = 0.6 if (has_y1 and has_y2) else 1.0

        if has_y1:
            has_data = True
            ax1.plot(
                x[: len(y1)],
                y1,
                color=c1,
                label=label1,
                linewidth=1.5,
                alpha=alpha,
            )

            if has_y2:
                ax1.set_ylabel(label1, color=c1, fontsize=8)
                ax1.tick_params(
                    axis="y", labelcolor=c1, colors=c1, labelsize=7
                )
            else:
                ax1.set_ylabel(label1, color="white", fontsize=8)
                ax1.tick_params(axis="y", colors="#CCCCCC", labelsize=7)

        ax1.set_xlabel("Sessions", color="white", fontsize=8)
        ax1.tick_params(axis="x", colors="#CCCCCC", labelsize=7)
        ax1.grid(True, color="#404040", linestyle="-", alpha=0.5)

        if has_y2:
            has_data = True
            ax2 = ax1.twinx()
            ax2.plot(
                x[: len(y2)],
                y2,
                color=c2,
                label=label2,
                linewidth=1.5,
                linestyle="-",
                alpha=alpha,
            )

            ax2.set_ylabel(label2, color=c2, fontsize=8)
            ax2.tick_params(
                axis="y", labelcolor=c2, colors=c2, labelsize=7
            )
            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)

            ax2.spines["right"].set_color("#505050")
            ax2.spines["bottom"].set_color("#505050")

        if not has_data:

            ax1.set_facecolor("#121212")
            for spine in ax1.spines.values():
                spine.set_visible(False)
            ax1.set_xticks([])
            ax1.set_yticks([])
            ax1.grid(False)
            ax1.set_title("")
            ax1.set_ylabel("")
            ax1.set_xlabel("")
            if has_y2:
                ax2.set_ylabel("")
            ax1.text(
                0.5,
                0.5,
                "No Data",
                ha="center",
                va="center",
                color="gray",
                fontsize=12,
            )
        else:
            ax1.set_title(title, color="white", fontsize=10, pad=10)

            ax1.spines["top"].set_visible(False)
            ax1.spines["left"].set_color("#505050")
            if has_y2:

                ax1.spines["right"].set_visible(True)
                ax1.spines["right"].set_color("#505050")
            else:
                ax1.spines["right"].set_visible(False)
            ax1.spines["bottom"].set_color("#505050")

        plt.tight_layout(pad=1.5)

        buf = BytesIO()
        plt.savefig(
            buf,
            format="png",
            facecolor="#121212",
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.1,
        )
        buf.seek(0)
        surf = pygame.image.load(buf)
        buf.close()

        sys.setrecursionlimit(old_limit)

        plt.close(fig)
        plt.close("all")
        del fig, ax1
        if ax2 is not None:
            del ax2
        return surf

    def _plot_snake_length(self, w, h):
        return self._create_matplotlib_surface(
            w,
            h,
            x=range(1, len(self.data["lengths"]) + 1),
            ys=[self.data["lengths"]],
            labels=["Snake Length"],
            colors=[ui.WHITE],
            title="",
            ylabel="Length",
        )

    def _plot_reward(self, w, h):
        rewards = self.data["rewards"]
        if len(rewards) == 0 or not np.any(np.isfinite(rewards)):
            return self._create_matplotlib_surface(
                w,
                h,
                x=[],
                ys=[],
                labels=[],
                colors=[],
                title="",
                ylabel="Reward",
                log_y=False,
            )

        return self._create_matplotlib_surface(
            w,
            h,
            x=range(1, len(rewards) + 1),
            ys=[rewards],
            labels=["Avg Reward"],
            colors=[ui.WHITE],
            title="",
            ylabel="Reward",
        )

    def _plot_loss(self, w, h):
        losses = self.data["losses"]
        if len(losses) == 0:

            return self._create_matplotlib_surface(
                w,
                h,
                x=[],
                ys=[],
                labels=[],
                colors=[],
                title="",
                ylabel="Avg Loss",
                log_y=False,
            )

        losses_array = np.array(losses, dtype=float)
        valid_mask = np.isfinite(losses_array) & (losses_array > 0)

        if not np.any(valid_mask):

            return self._create_matplotlib_surface(
                w,
                h,
                x=[],
                ys=[],
                labels=[],
                colors=[],
                title="",
                ylabel="Avg Loss",
                log_y=False,
            )

        filtered_losses = losses_array[valid_mask]
        x_indices = np.where(valid_mask)[0] + 1

        return self._create_matplotlib_surface(
            w,
            h,
            x=x_indices,
            ys=[filtered_losses],
            labels=["Avg Loss (MSE)"],
            colors=[ui.WHITE],
            title="",
            ylabel="Avg Loss",
            log_y=False,
        )

    def _plot_q_values(self, w, h):
        return self._create_matplotlib_surface(
            w,
            h,
            x=range(1, len(self.data["q_values"]) + 1),
            ys=[self.data["q_values"]],
            labels=["Avg Max Q-Value"],
            colors=[ui.WHITE],
            title="",
            ylabel="Q-Value",
        )

    def _plot_exploration(self, w, h):
        return self._create_matplotlib_surface(
            w,
            h,
            x=range(1, len(self.data["durations"]) + 1),
            ys=[self.data["durations"]],
            labels=["Duration (Steps)"],
            colors=[ui.WHITE],
            title="",
            ylabel="Steps",
        )

    def _plot_duration(self, w, h):
        return self._create_matplotlib_surface(
            w,
            h,
            x=range(1, len(self.data["durations"]) + 1),
            ys=[self.data["durations"]],
            labels=["Duration"],
            colors=[ui.WHITE],
            title="",
            ylabel="Steps",
        )

    def _get_snake_length_stats(self):
        lengths = self.data["lengths"]
        stats = []

        if len(lengths) > 0:
            stats.append(("Last:", f"{int(lengths[-1])}"))
            stats.append(("Max:", f"{int(np.max(lengths))}"))
            stats.append(("Average:", f"{int(np.mean(lengths))}"))

        return stats

    def _get_reward_stats(self):
        rewards = self.data["rewards"]
        stats = []

        if len(rewards) > 0 and np.any(np.isfinite(rewards)):
            valid_rewards = rewards[np.isfinite(rewards)]
            if len(valid_rewards) > 0:
                stats.append(("Last:", f"{valid_rewards[-1]:.2f}"))
                stats.append(("Max:", f"{np.max(valid_rewards):.2f}"))
                stats.append(("Average:", f"{np.mean(valid_rewards):.2f}"))

        return stats

    def _get_loss_stats(self):
        losses = self.data["losses"]
        stats = []

        if len(losses) > 0 and np.any(np.isfinite(losses)):
            valid_losses = losses[np.isfinite(losses) & (losses > 0)]
            if len(valid_losses) > 0:
                stats.append(("Last:", f"{valid_losses[-1]:.4f}"))
                stats.append(("Min:", f"{np.min(valid_losses):.4f}"))
                stats.append(("Average:", f"{np.mean(valid_losses):.4f}"))

                if len(valid_losses) > 10:
                    trend = (
                        "↓"
                        if valid_losses[-1] < np.mean(valid_losses[-10:-1])
                        else "↑"
                    )
                elif len(valid_losses) > 1:
                    trend = "↓" if valid_losses[-1] < valid_losses[0] else "↑"
                else:
                    trend = "-"
                stats.append(("Trend:", trend))

        return stats

    def _get_q_values_stats(self):
        q_values = self.data["q_values"]
        stats = []

        if len(q_values) > 0 and np.any(np.isfinite(q_values)):
            valid_q = q_values[np.isfinite(q_values)]
            if len(valid_q) > 0:
                stats.append(("Last:", f"{valid_q[-1]:.2f}"))
                stats.append(("Max:", f"{np.max(valid_q):.2f}"))
                stats.append(("Average:", f"{np.mean(valid_q):.2f}"))

        return stats

    def _get_exploration_stats(self):
        durations = self.data["durations"]
        stats = []

        if len(durations) > 0:
            stats.append(("Last:", f"{int(durations[-1])}"))
            stats.append(("Max:", f"{int(np.max(durations))}"))
            stats.append(("Average:", f"{int(np.mean(durations))}"))

        return stats

    def render(self):
        screen_w, screen_h = ui.update_window_size(self, update_display=False)
        self.category_box_width = min(
            int(screen_w * 0.9), int(self.logical_width * 0.9)
        )

        self.screen.fill(ui.BLACK)

        bottom_bar_height = ui.BOTTOM_BAR_HEIGHT
        stats_width = ui.STATS_WIDTH
        graph_height = ui.GRAPH_HEIGHT
        separator_height = ui.SEPARATOR_HEIGHT

        config_x = (self.window_width - self.category_box_width) // 2
        content_width = self.category_box_width - (2 * self.padding)
        graph_width = content_width - stats_width - self.padding

        y = -self.scroll_offset
        category_index = 0

        categories = []

        def has_data(cat_key, stats_func):
            if cat_key not in self.graphs or not self.graphs[cat_key]:
                return False
            stats = stats_func()
            return len(stats) > 0

        if has_data("snake_length", self._get_snake_length_stats):
            categories.append(
                ("snake_length", "Snake Length", self._get_snake_length_stats)
            )
        if has_data("exploration", self._get_exploration_stats):
            categories.append(
                ("exploration", "Game Duration", self._get_exploration_stats)
            )
        if has_data("reward", self._get_reward_stats):
            categories.append(("reward", "Avg Reward", self._get_reward_stats))
        if has_data("loss", self._get_loss_stats):
            categories.append(
                ("loss", "Learning Stability", self._get_loss_stats)
            )
        if has_data("q_values", self._get_q_values_stats):
            categories.append(
                ("q_values", "Q-Values", self._get_q_values_stats)
            )

        for idx, (cat_key, cat_title, stats_func) in enumerate(categories):
            if category_index > 0:

                separator_y = y + ui.SEPARATOR_OFFSET
                ui.draw_separator(
                    self.screen,
                    config_x + self.padding,
                    separator_y,
                    self.category_box_width - 2 * self.padding,
                )
                y += separator_height
            category_index += 1

            title_surf, title_rect = ui.render_category_title(
                ui.FONT_MEDIUM, cat_title
            )
            y += self.padding

            title_x = (
                config_x + (self.category_box_width - title_rect.width) // 2
            )
            self.screen.blit(title_surf, (title_x, y))

            y += (
                title_rect.height
                + ui.TITLE_BOTTOM_SPACING
                + ui.TITLE_EXTRA_SPACING
            )

            graph_x = config_x + self.padding
            graph_y = y - ui.SEPARATOR_OFFSET

            stats_x = config_x + self.padding + graph_width + self.padding
            stats_y = y
            stats_list = stats_func()

            for label, value in stats_list:

                label_surf, label_rect = ui.render_text_smooth(
                    ui.FONT_SMALL, label, ui.WHITE
                )
                self.screen.blit(label_surf, (stats_x, stats_y))

                value_surf, value_rect = ui.render_text_smooth(
                    ui.FONT_SMALL, value, ui.WHITE
                )
                value_x = stats_x + 150
                self.screen.blit(value_surf, (value_x, stats_y))

                stats_y += ui.ELEMENT_HEIGHT

            if cat_key in self.graphs and self.graphs[cat_key]:

                graph_surf = self.graphs[cat_key]
                if graph_surf.get_size() != (graph_width, graph_height):
                    graph_surf = pygame.transform.smoothscale(
                        graph_surf, (graph_width, graph_height)
                    )
                self.screen.blit(graph_surf, (graph_x, graph_y))

            y = (
                max(stats_y, graph_y + graph_height)
                - ui.CATEGORY_BOTTOM_ADJUSTMENT
                + self.padding
            )

        bar_y = self.window_height - bottom_bar_height

        bar_rect = pygame.Rect(0, bar_y, self.window_width, bottom_bar_height)
        pygame.draw.rect(self.screen, ui.DARK_GRAY, bar_rect)

        back_button_width = ui.calculate_button_width(
            "Back to Configuration", ui.FONT_SMALL
        )

        total_buttons_width = back_button_width
        if self.agent and self.agent.mode == "train":
            save_button_width = ui.calculate_button_width(
                "Save", ui.FONT_SMALL
            )
            input_width = ui.calculate_input_width()
            label_text = "Model Path:"
            label_surf, label_rect = ui.render_text_smooth(
                ui.FONT_SMALL, label_text, ui.WHITE
            )
            label_width = label_rect.width
            label_spacing = ui.CURSOR_MARGIN
            total_buttons_width = (
                back_button_width
                + ui.ELEMENT_HEIGHT
                + label_width
                + label_spacing
                + input_width
                + ui.CURSOR_MARGIN
                + save_button_width
            )
        else:
            save_button_width = 0
            input_width = 0
            label_width = 0
            label_spacing = 0
            label_surf = None
            label_rect = None

        start_x = (self.window_width - total_buttons_width) // 2

        button_y = bar_y + (bottom_bar_height - ui.ELEMENT_HEIGHT) // 2
        self.back_button_rect = ui.create_button_rect(
            start_x, button_y, "Back to Configuration", ui.FONT_SMALL
        )
        ui.draw_button_with_text(
            self.screen,
            self.back_button_rect,
            ui.FONT_SMALL,
            "Back to Configuration",
            ui.WHITE,
            ui.GRAY,
            ui.LIGHT_GRAY,
            self.back_button_hover,
        )

        if self.agent and self.agent.mode == "train":
            label_x = start_x + back_button_width + ui.ELEMENT_HEIGHT
            label_y = int(
                button_y + ui.ELEMENT_HEIGHT // 2 - label_rect.height / 2
            )
            self.screen.blit(label_surf, (label_x, label_y))

            input_x = label_x + label_width + label_spacing
            self.model_path_input_rect = ui.create_input_rect(
                input_x, button_y
            )
            self._render_model_path_input()
            self._render_model_path_error(label_x)

            save_x = input_x + input_width + ui.CURSOR_MARGIN
            self.save_button_rect = ui.create_button_rect(
                save_x, button_y, "Save", ui.FONT_SMALL
            )
            ui.draw_button_with_text(
                self.screen,
                self.save_button_rect,
                ui.FONT_SMALL,
                "Save",
                ui.WHITE,
                ui.GRAY,
                ui.LIGHT_GRAY,
                self.save_button_hover,
            )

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

    def _calculate_content_height(self):
        graph_height = 280
        separator_height = ui.SEPARATOR_HEIGHT

        height = 0
        category_index = 0

        def has_data(cat_key, stats_func):
            if cat_key not in self.graphs or not self.graphs[cat_key]:
                return False
            stats = stats_func()
            return len(stats) > 0

        categories = []
        if has_data("snake_length", self._get_snake_length_stats):
            categories.append(
                ("snake_length", "Snake Length", self._get_snake_length_stats)
            )
        if has_data("exploration", self._get_exploration_stats):
            categories.append(
                ("exploration", "Game Duration", self._get_exploration_stats)
            )
        if has_data("reward", self._get_reward_stats):
            categories.append(("reward", "Avg Reward", self._get_reward_stats))
        if has_data("loss", self._get_loss_stats):
            categories.append(
                ("loss", "Learning Stability", self._get_loss_stats)
            )
        if has_data("q_values", self._get_q_values_stats):
            categories.append(
                ("q_values", "Q-Values", self._get_q_values_stats)
            )

        for _, (_, cat_title, stats_func) in enumerate(categories):
            if category_index > 0:
                height += separator_height
            category_index += 1

            _, title_rect = ui.render_category_title(ui.FONT_MEDIUM, cat_title)

            height += (
                self.padding
                + title_rect.height
                + ui.TITLE_BOTTOM_SPACING
                + ui.TITLE_EXTRA_SPACING
            )

            stats_list = stats_func()
            stats_height = len(stats_list) * ui.ELEMENT_HEIGHT

            height += (
                max(stats_height, graph_height - ui.SEPARATOR_OFFSET)
                - ui.CATEGORY_BOTTOM_ADJUSTMENT
                + self.padding
            )

        return height

    def _handle_scroll(self, scroll_y):
        self.scroll_offset -= scroll_y * ui.SCROLL_STEP
        max_scroll = ui.calculate_max_scroll(
            self._calculate_content_height(), self.window_height
        )
        self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))

    def _render_model_path_input(self):
        if not self.model_path_input_rect:
            return

        field_rect = self.model_path_input_rect

        padding = ui.ELEMENT_PADDING
        if self.model_path_input_active:
            pygame.draw.rect(
                self.screen,
                ui.LIGHT_GRAY,
                field_rect,
                width=2,
                border_radius=field_rect.height // 2,
            )
            available_width = field_rect.width - (padding * 2)

            text_before_cursor = self.model_path_input_text[
                : self.model_path_input_cursor
            ]
            cursor_x = (
                ui.render_text_smooth(
                    ui.FONT_SMALL, text_before_cursor, ui.WHITE
                )[1].width
                if text_before_cursor
                else 0
            )

            text_surf, text_rect = ui.render_text_smooth(
                ui.FONT_SMALL, self.model_path_input_text, ui.WHITE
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
                if not self.model_path_input_text:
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
            display_text = (
                self.model_path_input_text
                if self.model_path_input_text
                else "Enter model path..."
            )
            display_text = ui.truncate_text_to_fit(
                ui.FONT_SMALL, display_text, available_width
            )
            val_surf, val_rect = ui.render_text_smooth(
                ui.FONT_SMALL, display_text, ui.WHITE
            )
            val_y = ui.calculate_input_text_y(field_rect, val_rect)
            self.screen.blit(val_surf, (field_rect.x + padding, val_y))

    def _render_model_path_error(self, label_x):
        if not self.model_path_error or not self.model_path_input_rect:
            return

        label_text = "Model Path:"
        label_surf, label_rect = ui.render_text_smooth(
            ui.FONT_SMALL, label_text, ui.WHITE
        )
        label_width = label_rect.width
        label_spacing = 8
        error_width = (
            label_width + label_spacing + self.model_path_input_rect.width
        )
        error_msg = ui.truncate_text_to_fit(
            ui.FONT_SMALL, self.model_path_error, error_width
        )
        err_surf, _ = ui.render_text_smooth(ui.FONT_SMALL, error_msg, ui.RED)
        self.screen.blit(
            err_surf, (label_x, self.model_path_input_rect.bottom + 2)
        )

    def _handle_input_key(self, event):
        key = event.key
        if key == pygame.K_RETURN:
            self.model_path_input_active = False
            return
        elif key == pygame.K_ESCAPE:
            self.model_path_input_active = False
            return
        elif key == pygame.K_BACKSPACE:
            if self.model_path_input_cursor > 0:
                self.model_path_input_text = (
                    self.model_path_input_text[
                        : self.model_path_input_cursor - 1
                    ]
                    + self.model_path_input_text[
                        self.model_path_input_cursor:
                    ]
                )
                self.model_path_input_cursor -= 1
                self.model_path_error = None
            return
        elif key == pygame.K_DELETE:
            if self.model_path_input_cursor < len(self.model_path_input_text):
                self.model_path_input_text = (
                    self.model_path_input_text[: self.model_path_input_cursor]
                    + self.model_path_input_text[
                        self.model_path_input_cursor + 1:
                    ]
                )
                self.model_path_error = None
            return
        elif key == pygame.K_LEFT:
            if self.model_path_input_cursor > 0:
                self.model_path_input_cursor -= 1
            return
        elif key == pygame.K_RIGHT:
            if self.model_path_input_cursor < len(self.model_path_input_text):
                self.model_path_input_cursor += 1
            return
        elif key == pygame.K_HOME:
            self.model_path_input_cursor = 0
            return
        elif key == pygame.K_END:
            self.model_path_input_cursor = len(self.model_path_input_text)
            return
        elif event.unicode and event.unicode.isprintable():
            self.model_path_input_text = (
                self.model_path_input_text[: self.model_path_input_cursor]
                + event.unicode
                + self.model_path_input_text[self.model_path_input_cursor:]
            )
            self.model_path_input_cursor += 1
            self.model_path_error = None

    def _save_model(self):
        if self.agent.q_network is None:
            return

        try:
            file_path = self.model_path_input_text.strip()

            if not file_path:
                default_path = (
                    self.agent.model_path
                    if hasattr(self.agent, "model_path")
                    else "model.pth"
                )
                if not default_path.endswith(".pth"):
                    default_path = "model.pth"
                file_path = default_path

            if not file_path.endswith(".pth"):
                file_path += ".pth"

            torch.save(self.agent.q_network.state_dict(), file_path)
            print(f"Model saved to {file_path}")
            self.agent.model_path = file_path
            self.model_path_input_text = file_path
            self.model_path_error = None

        except Exception as e:
            error_msg = str(e)
            self.model_path_error = error_msg

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                self.should_call_callback = False
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.model_path_input_active:
                        self.model_path_input_active = False
                    else:
                        self.running = False
                        self.should_call_callback = False
                        return False
                elif self.model_path_input_active:
                    self._handle_input_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if (
                        self.back_button_rect
                        and self.back_button_rect.collidepoint(event.pos)
                    ):
                        self.running = False
                        self.should_call_callback = True
                        return False
                    if (
                        self.save_button_rect
                        and self.save_button_rect.collidepoint(event.pos)
                    ):
                        self._save_model()
                    if (
                        self.model_path_input_rect
                        and self.model_path_input_rect.collidepoint(event.pos)
                    ):
                        if not self.model_path_input_active:
                            self.model_path_input_active = True
                            if not self.model_path_input_text:
                                default_path = (
                                    self.agent.model_path
                                    if (
                                        self.agent
                                        and hasattr(self.agent, "model_path")
                                    )
                                    else "model.pth"
                                )
                                if not default_path.endswith(".pth"):
                                    default_path = "model.pth"
                                self.model_path_input_text = default_path
                                self.model_path_input_cursor = len(
                                    self.model_path_input_text
                                )
                    elif self.model_path_input_active:
                        self.model_path_input_active = False
                        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
                    geometry = ui.calculate_scroll_bar_geometry(
                        self.window_width,
                        self.window_height,
                        self._calculate_content_height(),
                        self.scroll_offset,
                    )
                    if geometry and geometry["track_rect"].collidepoint(
                        event.pos
                    ):
                        new_scroll_offset, is_dragging, drag_info = (
                            ui.handle_scroll_bar_click(
                                geometry,
                                event.pos[0],
                                event.pos[1],
                                self.scroll_offset,
                            )
                        )
                        self.scroll_offset = new_scroll_offset
                        if is_dragging:
                            self.scroll_bar_dragging = True
                            self.scroll_bar_drag_info = drag_info
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.scroll_bar_dragging = False
                    self.scroll_bar_drag_info = None
            elif event.type == pygame.MOUSEMOTION:
                self.back_button_hover = (
                    self.back_button_rect.collidepoint(event.pos)
                    if self.back_button_rect
                    else False
                )
                self.save_button_hover = (
                    self.save_button_rect.collidepoint(event.pos)
                    if self.save_button_rect
                    else False
                )
                self.model_path_input_hover = (
                    self.model_path_input_rect.collidepoint(event.pos)
                    if self.model_path_input_rect
                    else False
                )

                if self.model_path_input_hover:
                    pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_IBEAM)
                else:
                    pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)

                geometry = ui.calculate_scroll_bar_geometry(
                    self.window_width,
                    self.window_height,
                    self._calculate_content_height(),
                    self.scroll_offset,
                )
                self.scroll_bar_hover = (
                    geometry["track_rect"].collidepoint(event.pos)
                    if geometry
                    else False
                )

                if self.scroll_bar_dragging:
                    if (
                        geometry
                        and hasattr(self, "scroll_bar_drag_info")
                        and self.scroll_bar_drag_info
                    ):
                        self.scroll_offset = ui.handle_scroll_bar_drag(
                            geometry, event.pos[1], self.scroll_bar_drag_info
                        )
            elif event.type == pygame.MOUSEWHEEL:

                self._handle_scroll(event.y)
        return True

    def run(self):
        while self.running:
            if not self._handle_events():
                break

            if not ui.safe_render_and_flip(self):
                break

            self.clock.tick(30)
        if not self.should_call_callback:
            pygame.quit()

        if self.should_call_callback and self.show_config_callback:
            if self.screen is not None:
                self.show_config_callback(
                    screen=self.screen,
                    display_width=self.display_width,
                    display_height=self.display_height,
                )
            else:
                self.show_config_callback()
