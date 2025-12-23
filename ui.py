import pygame
import pygame.freetype
import sys

pygame.freetype.init()

BLACK = (18, 18, 18)
DARK_GRAY = (30, 30, 30)
GRAY = (50, 50, 50)
LIGHT_GRAY = (75, 75, 75)
WHITE = (240, 240, 240)
GREEN = (76, 175, 80)
RED = (244, 67, 54)
DARK_BLUE = (50, 100, 200)
LIGHT_BLUE = (100, 150, 255)

FONT_SMALL = pygame.freetype.SysFont("arial", 18)
FONT_MEDIUM = pygame.freetype.SysFont("arial", 24)

BOTTOM_BAR_HEIGHT = 80
SCROLL_BAR_VERTICAL_PADDING = 4
SCROLL_BAR_WIDTH = 15
BUTTON_HEIGHT = 30
SEPARATOR_HEIGHT = 30
CONTENT_PADDING = 20

ELEMENT_HEIGHT = 30
BASE_INPUT_WIDTH = 170
ELEMENT_PADDING = 12
DROPDOWN_ARROW_SIZE = 4
DROPDOWN_ARROW_SPACING = 10

ROW_HEIGHT = 40
FIELD_VERTICAL_OFFSET = 8
TITLE_BOTTOM_SPACING = 10
TITLE_EXTRA_SPACING = 10
CATEGORY_BOTTOM_ADJUSTMENT = 8
ERROR_SPACING = 20
DROPDOWN_OPTION_HEIGHT = 30
SCROLL_STEP = 20
CURSOR_MARGIN = 8
BUTTON_SPACING = 20
TOOLTIP_PADDING_X = 20
TOOLTIP_PADDING_Y = 10
TOOLTIP_OFFSET = 15
SEPARATOR_OFFSET = 15
LABEL_WIDTH = 230
STATS_WIDTH = 250
GRAPH_HEIGHT = 280
ELEMENT_SPACING = 15


def calculate_button_width(text, font=FONT_SMALL):
    _, text_rect = render_text_smooth(font, text, WHITE)
    return text_rect.width + (ELEMENT_PADDING * 2)


def calculate_dropdown_width(
    options, font=FONT_SMALL, get_display_name_func=None
):
    max_width = 0
    for option in options:
        display_text = (
            get_display_name_func(option)
            if get_display_name_func
            else str(option)
        )
        _, text_rect = render_text_smooth(font, display_text, WHITE)
        max_width = max(max_width, text_rect.width)

    arrow_space = DROPDOWN_ARROW_SPACING + (DROPDOWN_ARROW_SIZE * 2)
    return max_width + arrow_space + (ELEMENT_PADDING * 2)


def calculate_input_width():
    return BASE_INPUT_WIDTH + (ELEMENT_PADDING * 2)


def create_button_rect(x, y, text, font=FONT_SMALL):
    width = calculate_button_width(text, font)
    return pygame.Rect(x, y, width, ELEMENT_HEIGHT)


def create_input_rect(x, y):
    width = calculate_input_width()
    return pygame.Rect(x, y, width, ELEMENT_HEIGHT)


_reference_text_height = None
_reference_text_rect_y = None


def get_reference_text_metrics(font=FONT_SMALL):
    global _reference_text_height, _reference_text_rect_y
    if _reference_text_height is None or _reference_text_rect_y is None:
        _, reference_rect = font.render("A", WHITE)
        _reference_text_height = reference_rect.height
        _reference_text_rect_y = reference_rect.y
    return _reference_text_height, _reference_text_rect_y


def get_reference_text_height(font=FONT_SMALL):
    height, _ = get_reference_text_metrics(font)
    return height


def calculate_input_text_y(field_rect, text_rect):
    ref_height, ref_rect_y = get_reference_text_metrics()

    val_y = int(field_rect.top + (field_rect.height - ref_height) // 2)

    y_offset_adjustment = text_rect.y - ref_rect_y
    val_y -= y_offset_adjustment

    return val_y


def render_text_smooth(font, text, color):

    surface, rect = font.render(text, color)

    if not (surface.get_flags() & pygame.SRCALPHA):
        alpha_surface = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        alpha_surface.blit(surface, (0, 0))
        return alpha_surface, rect
    return surface, rect


def draw_rounded_button(
    screen, rect, color, hover_color=None, is_hovered=False
):

    button_color = hover_color if (is_hovered and hover_color) else color
    pygame.draw.rect(
        screen, button_color, rect, border_radius=rect.height // 2
    )


def draw_button_with_text(
    screen,
    rect,
    font,
    text,
    text_color,
    bg_color,
    hover_color=None,
    is_hovered=False,
):

    draw_rounded_button(screen, rect, bg_color, hover_color, is_hovered)
    text_surf, text_rect = render_text_smooth(font, text, text_color)

    text_y = int(rect.centery - text_rect.height / 2)
    text_rect.x = rect.x
    text_rect.y = text_y
    text_rect.centerx = rect.centerx
    screen.blit(text_surf, text_rect)


def draw_dropdown_arrow(
    screen, center_x, center_y, size, is_open, color=WHITE
):

    if is_open:
        points = [
            (center_x - size, center_y + 2),
            (center_x + size, center_y + 2),
            (center_x, center_y - 2),
        ]
    else:
        points = [
            (center_x - size, center_y - 2),
            (center_x + size, center_y - 2),
            (center_x, center_y + 2),
        ]
    pygame.draw.polygon(screen, color, points)


def draw_dropdown_button(
    screen,
    rect,
    font,
    text,
    text_color,
    bg_color,
    hover_color,
    is_hovered,
    is_open,
    arrow_x,
    arrow_y,
    arrow_size=DROPDOWN_ARROW_SIZE,
):

    dropdown_color = hover_color if is_hovered else bg_color
    if is_open:
        pygame.draw.rect(
            screen,
            dropdown_color,
            rect,
            border_top_left_radius=rect.height // 2,
            border_top_right_radius=rect.height // 2,
            border_bottom_left_radius=0,
            border_bottom_right_radius=0,
        )
    else:
        pygame.draw.rect(
            screen, dropdown_color, rect, border_radius=rect.height // 2
        )

    text_surf, text_rect = render_text_smooth(font, text, text_color)

    button_center_y = rect.centery
    val_y = int(button_center_y - text_rect.height / 2)
    text_rect.x = rect.x + ELEMENT_PADDING
    text_rect.y = val_y
    screen.blit(text_surf, text_rect)

    draw_dropdown_arrow(screen, arrow_x, arrow_y, arrow_size, is_open)


def draw_dropdown_option(
    screen,
    rect,
    font,
    text,
    text_color,
    bg_color,
    hover_color,
    is_hovered,
    is_last=False,
    padding=None,
):
    if padding is None:
        padding = ELEMENT_PADDING

    option_color = hover_color if is_hovered else bg_color
    corner_kwargs = {
        "border_top_left_radius": 0,
        "border_top_right_radius": 0,
        "border_bottom_left_radius": rect.height // 2 if is_last else 0,
        "border_bottom_right_radius": rect.height // 2 if is_last else 0,
    }
    pygame.draw.rect(screen, option_color, rect, **corner_kwargs)

    text_surf, text_rect = render_text_smooth(font, text, text_color)
    text_y = rect.y + (rect.height - text_rect.height) // 2
    screen.blit(text_surf, (rect.x + padding, text_y))


def draw_rounded_rect(
    screen, rect, color, radius=None, top_radius=None, bottom_radius=None
):

    if radius is not None:
        pygame.draw.rect(screen, color, rect, border_radius=radius)
    elif top_radius is not None or bottom_radius is not None:
        top_r = top_radius if top_radius is not None else 0
        bottom_r = bottom_radius if bottom_radius is not None else 0
        pygame.draw.rect(
            screen,
            color,
            rect,
            border_top_left_radius=top_r,
            border_top_right_radius=top_r,
            border_bottom_left_radius=bottom_r,
            border_bottom_right_radius=bottom_r,
        )
    else:
        pygame.draw.rect(screen, color, rect, border_radius=rect.height // 2)


def _get_display_flags():

    if sys.platform.startswith("linux"):
        return pygame.HWSURFACE | pygame.DOUBLEBUF | pygame.FULLSCREEN
    else:
        return pygame.FULLSCREEN


def create_window(width, height):

    flags = _get_display_flags()
    screen = pygame.display.set_mode((width, height), flags)
    screen.fill(BLACK)
    pygame.display.flip()
    return screen, width, height


def update_window_size(instance, update_display=True):

    screen_size = instance.screen.get_size()
    instance.window_width, instance.window_height = screen_size
    if update_display and hasattr(instance, "display_width"):
        instance.display_width, instance.display_height = screen_size
    return screen_size


def safe_render_and_flip(instance):

    try:
        instance.render()
        pygame.display.flip()
        return True
    except pygame.error:
        return False


def clear_screen(screen):

    screen.fill(BLACK)
    pygame.display.flip()


def init_logical_window_size(instance, display_width, display_height):

    instance.logical_width = display_width
    instance.logical_height = display_height
    instance.window_width = instance.logical_width
    instance.window_height = instance.logical_height


def init_render_surface(instance):

    instance.render_surface = pygame.Surface(
        (instance.logical_width, instance.logical_height)
    )


def truncate_text_to_fit(font, text, max_width, ellipsis="..."):

    if not text:
        return text

    _, rect = font.render(text, WHITE)
    if rect.width <= max_width:
        return text

    _, ellipsis_rect = font.render(ellipsis, WHITE)
    ellipsis_width = ellipsis_rect.width
    available_width = max_width - ellipsis_width

    if available_width <= 0:
        return ellipsis

    low, high = 0, len(text)
    best_fit = ""

    while low <= high:
        mid = (low + high) // 2
        test_text = text[:mid]
        _, test_rect = font.render(test_text, WHITE)

        if test_rect.width <= available_width:
            best_fit = test_text
            low = mid + 1
        else:
            high = mid - 1

    return best_fit + ellipsis if best_fit else ellipsis


def calculate_scroll_bar_geometry(
    window_width, window_height, content_height, scroll_offset
):

    available_height = window_height - BOTTOM_BAR_HEIGHT
    max_scroll = max(0, content_height - available_height)

    if max_scroll <= 0:
        return None

    horizontal_padding = 4
    bar_width = SCROLL_BAR_WIDTH - horizontal_padding
    vertical_padding = SCROLL_BAR_VERTICAL_PADDING
    track_height = window_height - BOTTOM_BAR_HEIGHT - 2 * vertical_padding

    visible_ratio = available_height / content_height
    thumb_height = max(30, int(track_height * visible_ratio))

    scroll_ratio = scroll_offset / max_scroll if max_scroll > 0 else 0
    thumb_y = vertical_padding + int(
        (track_height - thumb_height) * scroll_ratio
    )

    track_rect = pygame.Rect(
        window_width - bar_width - horizontal_padding,
        vertical_padding,
        bar_width,
        track_height,
    )

    thumb_rect = pygame.Rect(
        window_width - bar_width - horizontal_padding,
        thumb_y,
        bar_width,
        thumb_height,
    )

    return {
        "max_scroll": max_scroll,
        "track_rect": track_rect,
        "thumb_rect": thumb_rect,
        "track_height": track_height,
        "thumb_height": thumb_height,
        "bar_width": bar_width,
        "horizontal_padding": horizontal_padding,
        "vertical_padding": vertical_padding,
    }


def handle_scroll_bar_click(geometry, x, y, current_scroll_offset):

    if geometry is None:
        return current_scroll_offset, False, None

    thumb_rect = geometry["thumb_rect"]

    if thumb_rect.collidepoint(x, y):

        drag_info = {
            "start_y": y,
            "start_offset": current_scroll_offset,
            "thumb_offset": y - thumb_rect.y,
        }
        return current_scroll_offset, True, drag_info
    else:

        relative_y = y - geometry["vertical_padding"]
        scroll_ratio = relative_y / geometry["track_height"]
        new_scroll_offset = int(scroll_ratio * geometry["max_scroll"])
        new_scroll_offset = max(
            0, min(new_scroll_offset, geometry["max_scroll"])
        )
        return new_scroll_offset, False, None


def handle_scroll_bar_drag(geometry, y, drag_info):

    if geometry is None or drag_info is None:
        return 0

    relative_y = y - geometry["vertical_padding"] - drag_info["thumb_offset"]
    scroll_ratio = relative_y / (
        geometry["track_height"] - geometry["thumb_height"]
    )
    new_scroll_offset = int(scroll_ratio * geometry["max_scroll"])
    return max(0, min(new_scroll_offset, geometry["max_scroll"]))


def render_scroll_bar(screen, geometry, is_hovered=False, is_dragging=False):

    if geometry is None:
        return

    thumb_rect = geometry["thumb_rect"]
    color = LIGHT_GRAY if (is_dragging or is_hovered) else GRAY
    pygame.draw.rect(
        screen, color, thumb_rect, border_radius=thumb_rect.width // 2
    )


def draw_separator(screen, x, y, width, color=GRAY):

    pygame.draw.rect(screen, color, (x, y, width, 1))


def render_category_title(font, text, color=WHITE):

    original_strong = getattr(font, "strong", False)
    font.strong = True
    surface, rect = render_text_smooth(font, text, color)
    font.strong = original_strong
    return surface, rect


def calculate_max_scroll(content_height, window_height):

    available_height = window_height - BOTTOM_BAR_HEIGHT
    return max(0, content_height - available_height)


class Dropdown:

    def __init__(
        self,
        id,
        x,
        y,
        width,
        height,
        options,
        current_value,
        display_names=None,
    ):
        self.id = id
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.options = options
        self.current_value = current_value
        self.display_names = display_names or {}
        self.hover = False
        self.option_hover = None

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.width, self.height)

    def get_option_rect(self, index, option_height=DROPDOWN_OPTION_HEIGHT):
        visible_options = self.get_visible_options()
        if 0 <= index < len(visible_options):
            return pygame.Rect(
                self.x,
                self.y + self.height + index * option_height,
                self.width,
                option_height,
            )
        return None

    def get_visible_options(self):
        if isinstance(self.options, dict):
            return [opt for opt in self.options if opt != self.current_value]
        return [opt for opt in self.options if opt != self.current_value]

    def get_display_text(self, value):
        if isinstance(self.options, dict):
            return self.options.get(value, str(value))
        return self.display_names.get(value, str(value))


def handle_dropdown_click(
    dropdowns, active_dropdown_id, pos, option_height=DROPDOWN_OPTION_HEIGHT
):

    x, y = pos

    for dropdown_id, dropdown in dropdowns.items():
        button_rect = dropdown.get_rect()
        if button_rect.collidepoint(x, y):

            if active_dropdown_id == dropdown_id:

                return None, None, None
            else:

                return dropdown_id, None, None

    if active_dropdown_id and active_dropdown_id in dropdowns:
        dropdown = dropdowns[active_dropdown_id]
        visible_options = dropdown.get_visible_options()

        for index, option_value in enumerate(visible_options):
            option_rect = dropdown.get_option_rect(index, option_height)
            if option_rect and option_rect.collidepoint(x, y):

                return None, option_value, active_dropdown_id

        return None, None, None

    return None, None, None


def handle_dropdown_hover(
    dropdowns, active_dropdown_id, pos, option_height=DROPDOWN_OPTION_HEIGHT
):

    x, y = pos

    for dropdown in dropdowns.values():
        dropdown.hover = False
        dropdown.option_hover = None

    for dropdown in dropdowns.values():
        if dropdown.get_rect().collidepoint(x, y):
            dropdown.hover = True
            return

    if active_dropdown_id and active_dropdown_id in dropdowns:
        dropdown = dropdowns[active_dropdown_id]
        visible_options = dropdown.get_visible_options()
        for index, _ in enumerate(visible_options):
            option_rect = dropdown.get_option_rect(index, option_height)
            if option_rect and option_rect.collidepoint(x, y):
                dropdown.option_hover = index
                break


def render_dropdown_button(
    screen,
    dropdown,
    is_active,
    font=FONT_SMALL,
    text_color=WHITE,
    bg_color=GRAY,
    hover_color=LIGHT_GRAY,
    arrow_size=DROPDOWN_ARROW_SIZE,
):

    rect = dropdown.get_rect()
    hover = dropdown.hover
    display_text = dropdown.get_display_text(dropdown.current_value)

    draw_dropdown_button(
        screen,
        rect,
        font,
        display_text,
        text_color,
        bg_color,
        hover_color,
        hover,
        is_active,
        rect.right - ELEMENT_PADDING - DROPDOWN_ARROW_SIZE,
        rect.centery,
        arrow_size,
    )


def render_dropdown_options(
    screen,
    dropdown,
    option_height=DROPDOWN_OPTION_HEIGHT,
    font=FONT_SMALL,
    text_color=WHITE,
    bg_color=GRAY,
    hover_color=LIGHT_GRAY,
    padding=None,
):
    if padding is None:
        padding = ELEMENT_PADDING

    visible_options = dropdown.get_visible_options()

    for index, option_value in enumerate(visible_options):
        option_rect = dropdown.get_option_rect(index, option_height)
        if option_rect:
            is_hovered = dropdown.option_hover == index
            is_last = index == len(visible_options) - 1
            display_text = dropdown.get_display_text(option_value)

            draw_dropdown_option(
                screen,
                option_rect,
                font,
                display_text,
                text_color,
                bg_color,
                hover_color,
                is_hovered,
                is_last,
                padding,
            )
