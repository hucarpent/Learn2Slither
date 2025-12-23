if __name__ == "__main__":
    from config import Config
    import ui

    import argparse
    import pygame

    parser = argparse.ArgumentParser(description="Snake Game Configuration")
    parser.add_argument('--sessions', type=int,
                        help='Number of sessions to run')
    args = parser.parse_args()

    pygame.init()

    info = pygame.display.Info()
    display_width = info.current_w
    display_height = info.current_h

    screen, display_width, display_height = ui.create_window(display_width,
                                                             display_height)

    config = Config(None, screen, display_width, display_height, cli_args=args)
    config.run()
