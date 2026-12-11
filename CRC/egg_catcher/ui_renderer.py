"""Clean, pastoral sunny farm UI renderer for Egg Catcher.

Features:
- Bright sunny sky gradient with rolling green grass hills.
- Illustrated perched hen with soft feathers, red comb, and wattle.
- Authentic woven straw / wicker basket with braided handle.
- Smooth farm eggs with 3D specular highlight.
- Minimal, clean, elegant HUD (no cluttered blocks or tech boxes).
"""
from __future__ import annotations

import math
import pygame

LANE_NAMES = {
    "far_left": "Far Left",
    "mid_left": "Mid Left",
    "center": "Center",
    "mid_right": "Mid Right",
    "far_right": "Far Right",
    "left": "Left",
    "right": "Right",
}

LANE_DOSES = {
    "far_left": "Acid++",
    "mid_left": "Acid+",
    "center": "Both",
    "mid_right": "Base+",
    "far_right": "Base++",
    "left": "Acid",
    "right": "Base",
}


class UIRenderer:
    """Renders the pastoral sunny farm theme for Egg Catcher."""

    def __init__(self, width: int = 900, height: int = 540) -> None:
        self.width = width
        self.height = height
        self.font_title = pygame.font.SysFont("segoeui", 22, bold=True)
        self.font_main = pygame.font.SysFont("segoeui", 17, bold=True)
        self.font_lane = pygame.font.SysFont("segoeui", 14, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui", 12)
        self.font_small = pygame.font.SysFont("segoeui", 13)

        # Pre-render sunny sky surface
        self.sky_surf = pygame.Surface((width, height))
        for y in range(height):
            t = y / (height - 90)
            r = int(125 + t * (235 - 125))
            g = int(190 + t * (248 - 190))
            b = int(245 + t * (255 - 245))
            pygame.draw.line(self.sky_surf, (min(255, r), min(255, g), min(255, b)), (0, y), (width, y))

        # Soft warm sun
        sun_surf = pygame.Surface((220, 220), pygame.SRCALPHA)
        pygame.draw.circle(sun_surf, (255, 245, 175, 55), (110, 110), 85)
        pygame.draw.circle(sun_surf, (255, 248, 190, 110), (110, 110), 60)
        pygame.draw.circle(sun_surf, (255, 252, 220, 230), (110, 110), 40)
        self.sky_surf.blit(sun_surf, (0, -10))

        # Soft distant hills on the horizon
        for x in range(width):
            hy = height - 122 + int(math.sin(x * 0.007) * 16 + math.cos(x * 0.014) * 8)
            pygame.draw.line(self.sky_surf, (140, 205, 130), (x, hy), (x, height - 90))

    def draw_arena(
        self,
        screen: pygame.Surface,
        lane_x: list[float],
        floor_y: float,
        active_lanes: tuple[str, ...],
        highlight_egg_lane: int | None = None,
        highlight_basket_lane: int | None = None,
    ) -> None:
        """Draw sunny sky, rolling green lawn, and subtle lane guide tracks."""
        # Blit pre-rendered sunny sky & distant hills
        screen.blit(self.sky_surf, (0, 0))

        # Lush green grass lawn at bottom
        grass_rect = pygame.Rect(0, floor_y, self.width, self.height - floor_y)
        pygame.draw.rect(screen, (82, 182, 74), grass_rect)
        pygame.draw.line(screen, (55, 145, 50), (0, floor_y), (self.width, floor_y), 3)

        # Subtle grass blades along the border
        for x in range(15, self.width, 24):
            pygame.draw.line(screen, (65, 160, 58), (x, floor_y), (x + 3, floor_y - 6), 2)
            pygame.draw.line(screen, (75, 175, 68), (x + 6, floor_y), (x + 8, floor_y - 5), 2)

        # Subtle vertical dashed lane guide lines (clean and unobtrusive)
        for i, x in enumerate(lane_x):
            is_active = (i == highlight_egg_lane or i == highlight_basket_lane)
            line_color = (155, 195, 225) if not is_active else (115, 165, 205)
            line_w = 2 if is_active else 1

            for ly in range(95, int(floor_y) - 5, 16):
                pygame.draw.line(screen, line_color, (x, ly), (x, ly + 8), line_w)

            # Ground target landing marker
            pad_w = 32
            pad_color = (255, 245, 180) if is_active else (210, 235, 190)
            pygame.draw.ellipse(screen, pad_color, (x - pad_w / 2, floor_y - 3, pad_w, 6))

    def draw_hen(self, screen: pygame.Surface, x: float, y: float = 75.0) -> None:
        """Draw an illustrated white farm hen sitting on a wooden roost."""
        # Wooden roost beam
        pygame.draw.rect(screen, (120, 85, 50), (x - 32, y + 18, 64, 8), border_radius=3)
        pygame.draw.rect(screen, (155, 110, 70), (x - 30, y + 19, 60, 3), border_radius=1)

        # Tail feathers
        tail_poly = [(x - 18, y + 6), (x - 36, y - 8), (x - 32, y + 3), (x - 38, y + 8), (x - 20, y + 12)]
        pygame.draw.polygon(screen, (240, 235, 225), tail_poly)
        pygame.draw.polygon(screen, (205, 198, 185), tail_poly, width=1)

        # Body
        body_rect = pygame.Rect(x - 22, y - 8, 44, 30)
        pygame.draw.ellipse(screen, (252, 250, 244), body_rect)
        pygame.draw.ellipse(screen, (215, 208, 195), body_rect, width=1)

        # Wing
        wing_rect = pygame.Rect(x - 14, y - 2, 26, 18)
        pygame.draw.ellipse(screen, (240, 235, 222), wing_rect)
        pygame.draw.arc(screen, (195, 185, 170), wing_rect, 0.3, 3.1, 2)

        # Head
        head_pos = (int(x + 17), int(y - 2))
        pygame.draw.circle(screen, (252, 250, 244), head_pos, 13)
        pygame.draw.circle(screen, (215, 208, 195), head_pos, 13, width=1)

        # Red Comb (3 soft bumps)
        pygame.draw.circle(screen, (225, 45, 50), (int(x + 13), int(y - 15)), 5)
        pygame.draw.circle(screen, (225, 45, 50), (int(x + 18), int(y - 17)), 6)
        pygame.draw.circle(screen, (225, 45, 50), (int(x + 23), int(y - 14)), 4)

        # Red Wattle
        pygame.draw.ellipse(screen, (225, 45, 50), (x + 21, y + 3, 7, 9))

        # Golden yellow beak
        pygame.draw.polygon(screen, (245, 160, 20), [(x + 26, y - 4), (x + 37, y), (x + 26, y + 4)])

        # Eye
        pygame.draw.circle(screen, (35, 35, 40), (int(x + 20), int(y - 5)), 3)
        pygame.draw.circle(screen, (255, 255, 255), (int(x + 19), int(y - 6)), 1)

    def draw_egg(self, screen: pygame.Surface, x: float, y: float, trail: bool = True) -> None:
        """Draw a smooth farm egg with subtle 3D highlight."""
        ew, eh = 22, 32

        # Motion trail
        if trail:
            for i in range(1, 3):
                s_surf = pygame.Surface((ew, eh), pygame.SRCALPHA)
                pygame.draw.ellipse(s_surf, (245, 230, 200, 50 - i * 20), (2, 2, ew - 4, eh - 4))
                screen.blit(s_surf, (x - ew / 2, (y - i * 10) - eh / 2))

        # Egg shell
        egg_rect = pygame.Rect(x - ew / 2, y - eh / 2, ew, eh)
        pygame.draw.ellipse(screen, (246, 230, 200), egg_rect)
        pygame.draw.ellipse(screen, (215, 195, 165), egg_rect, width=1)

        # Specular 3D highlight
        pygame.draw.ellipse(screen, (255, 252, 240), (x - ew / 2 + 5, y - eh / 2 + 5, 7, 12))

    def draw_basket(self, screen: pygame.Surface, x: float, floor_y: float, bw: float = 40.0) -> None:
        """Draw an authentic woven straw / wicker basket with an arched handle."""
        by = floor_y - 28.0

        # Wicker handle arch
        handle_rect = pygame.Rect(x - bw + 6, by - 36, (bw - 6) * 2, 54)
        pygame.draw.arc(screen, (165, 105, 38), handle_rect, 0, math.pi, 4)
        pygame.draw.arc(screen, (225, 160, 75), (handle_rect.x, handle_rect.y - 1, handle_rect.w, handle_rect.h), 0, math.pi, 2)

        # Basket body polygon (tapered bowl)
        basket_poly = [
            (x - bw, by),
            (x + bw, by),
            (x + bw * 0.74, floor_y - 2),
            (x - bw * 0.74, floor_y - 2),
        ]
        pygame.draw.polygon(screen, (218, 148, 58), basket_poly)
        pygame.draw.polygon(screen, (145, 90, 28), basket_poly, width=2)

        # Woven straw crosshatch texture
        num_strands = max(3, int(bw / 10))
        for i in range(-num_strands, num_strands + 1):
            sx = x + i * (bw / (num_strands + 0.5))
            pygame.draw.line(screen, (170, 105, 35), (sx - 7, by + 4), (sx + 7, floor_y - 3), 2)
            pygame.draw.line(screen, (245, 185, 95), (sx + 7, by + 4), (sx - 7, floor_y - 3), 2)

        # Braided wicker rim
        rim_rect = pygame.Rect(x - bw - 4, by - 4, (bw + 4) * 2, 9)
        pygame.draw.ellipse(screen, (235, 170, 75), rim_rect)
        pygame.draw.ellipse(screen, (150, 95, 30), rim_rect, width=2)

    def draw_header(
        self,
        screen: pygame.Surface,
        egg_num: int,
        max_eggs: int,
        caught: int,
        missed: int,
        title: str = "Reservoir Egg Catcher",
    ) -> None:
        """Draw clean, elegant top score text directly on the sky (no dark blocks)."""
        # Title (Left)
        t_shadow = self.font_title.render(title, True, (210, 230, 245))
        t_surf = self.font_title.render(title, True, (35, 60, 85))
        screen.blit(t_shadow, (33, 19))
        screen.blit(t_surf, (32, 18))

        # Egg Progress (Center)
        curr = min(egg_num, max_eggs)
        prog_text = f"Egg {curr} of {max_eggs}"
        p_surf = self.font_main.render(prog_text, True, (45, 75, 105))
        screen.blit(p_surf, (self.width / 2 - p_surf.get_width() / 2, 20))

        # Score (Right) - Clean text with green and red accents
        score_text = f"Caught: {caught}   •   Missed: {missed}"
        s_surf = self.font_main.render(score_text, True, (35, 65, 90))
        screen.blit(s_surf, (self.width - 32 - s_surf.get_width(), 20))

    def draw_footer_telemetry(
        self,
        screen: pygame.Surface,
        hen_lane_name: str,
        basket_before: str,
        basket_after: str,
        action: str,
        phase: str,
        ratio_val: float | None,
        acid_ml: float,
        base_ml: float,
        egg_result: str = "",
    ) -> None:
        """Draw clean single-line status text along the bottom (no dark blocks)."""
        # If an egg was just caught or missed, show a clean message on screen
        if egg_result:
            res_color = (20, 110, 35) if egg_result == "caught" else (180, 40, 40)
            res_text = f"★ {egg_result.upper()}!" if egg_result == "caught" else f"✖ {egg_result.upper()}!"
            r_surf = self.font_main.render(res_text, True, res_color)
            screen.blit(r_surf, (self.width / 2 - r_surf.get_width() / 2, self.height - 32))

        # Clean telemetry line (unobtrusive single line text)
        if ratio_val is not None:
            telemetry_text = f"R555/480: {ratio_val:.4f}   •   Acid: {acid_ml:.2f} mL / Base: {base_ml:.2f} mL   •   Action: {action.title()}"
            t_surf = self.font_small.render(telemetry_text, True, (240, 250, 235))
            t_shadow = self.font_small.render(telemetry_text, True, (30, 85, 25))
            tx = 32
            ty = self.height - 24
            screen.blit(t_shadow, (tx + 1, ty + 1))
            screen.blit(t_surf, (tx, ty))
