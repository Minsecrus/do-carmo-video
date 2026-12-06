"""Reusable 3Blue1Brown-inspired visual styling and UI helpers for Differential Geometry."""

from __future__ import annotations

import re

from manim import (
    BLACK,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UL,
    UP,
    UR,
    Dot,
    Dot3D,
    MathTex,
    RoundedRectangle,
    Text,
    VGroup,
    WHITE,
)

# ---------------------------------------------------------------------------
# Color Palette (3Blue1Brown inspired, refined dark slate-navy aesthetic)
# ---------------------------------------------------------------------------
BG_COLOR = "#0B1020"          # Deep space navy
GRID_COLOR = "#1E293B"        # Subtle slate grid
AXIS_COLOR = "#64748B"        # Clean muted axis

C_BLUE = "#58C4DD"            # Signature 3B1B sky blue (curves / primary)
C_BLUE_LIGHT = "#93E1F5"      # Soft highlight blue
C_GOLD = "#F4D35E"            # Warm gold (moving dot / key highlight)
C_RED = "#FF6B6B"             # Coral red (velocity vector / singular alert)
C_GREEN = "#6BCB77"           # Mint green (secondary curve / positive)
C_PURPLE = "#C084FC"          # Lavender purple (mapping / z-component)
C_TEAL = "#2EC4B6"            # Teal accent (cylinder / trace)
C_MUTED = "#94A3B8"           # Secondary text
C_PANEL_BG = "#111827"        # Translucent HUD card background
C_PANEL_BORDER = "#334155"    # Subtle HUD border

FONT_SANS = "Noto Sans SC"
FONT_SERIF = "Noto Serif SC"


def zh(
    text: str,
    *,
    font_size: int = 28,
    color: str = WHITE,
    weight: str = "NORMAL",
    serif: bool = False,
    line_spacing: float = 1.25,
) -> Text:
    """Create crisp Chinese text using Noto Sans SC / Noto Serif SC."""
    return Text(
        text,
        font=FONT_SERIF if serif else FONT_SANS,
        font_size=font_size,
        color=color,
        weight=weight,
        line_spacing=line_spacing,
    )


def rich_zh(
    text: str,
    *,
    font_size: int = 24,
    color: str = WHITE,
    math_color: str | None = None,
    weight: str = "NORMAL",
    serif: bool = False,
    math_scale: float = 1.26,
    buff: float = 0.065,
    aligned_edge=ORIGIN,
) -> VGroup:
    """Render Chinese prose with inline `$...$` LaTeX formulas cleanly baseline-aligned."""
    lines = text.split("\n")
    line_groups: list[VGroup] = []
    m_col = math_color or color
    m_size = max(14, int(round(font_size * math_scale)))

    # Reference full-height Chinese glyph for consistent baseline & midline across mixed chunks
    ref_glyph = zh("国", font_size=font_size, weight=weight, serif=serif)
    ref_bot = ref_glyph.get_bottom()[1]
    ref_mid = ref_glyph.get_center()[1]

    for line in lines:
        parts = re.split(r"(\$[^$]+\$)", line)
        mobs = []
        kinds = []  # "math" | "dash" | "text"
        for part in parts:
            if not part:
                continue
            if part.startswith("$") and part.endswith("$") and len(part) >= 2:
                expr = part[1:-1].strip()
                if expr:
                    mobs.append(MathTex(expr, font_size=m_size, color=m_col))
                    kinds.append("math")
            else:
                cleaned = part.strip(" ")
                if cleaned:
                    mobs.append(zh(cleaned, font_size=font_size, color=color, weight=weight, serif=serif))
                    kinds.append("dash" if cleaned.strip("—–-·• ") == "" else "text")
        if not mobs:
            continue
        row = VGroup(*mobs).arrange(RIGHT, buff=buff)
        for mob, kind in zip(mobs, kinds):
            if kind in ("math", "dash"):
                mob.shift(UP * (ref_mid - mob.get_center()[1]))
            else:
                mob.shift(UP * (ref_bot - mob.get_bottom()[1]))
        line_groups.append(row)

    if not line_groups:
        return VGroup()
    if len(line_groups) == 1:
        return line_groups[0]
    return VGroup(*line_groups).arrange(DOWN, aligned_edge=aligned_edge, buff=0.14)


def make_header(section_title: str) -> VGroup:
    """Clean top-right section title (supports inline `$...$` LaTeX)."""
    title = rich_zh(section_title, font_size=22, color=C_MUTED) if "$" in section_title else zh(section_title, font_size=22, color=C_MUTED)
    title.to_corner(UR, buff=0.35)
    return VGroup(title)


def make_caption(text: str, *, font_size: int = 23, color: str = WHITE) -> VGroup:
    """Clean, borderless floating subtitle at the bottom (supports inline `$...$` LaTeX)."""
    label = rich_zh(text, font_size=font_size, color=color, buff=0.06) if "$" in text else zh(text, font_size=font_size, color=color)
    max_w = 13.0
    if label.width > max_w:
        label.scale_to_fit_width(max_w)
    label.to_edge(DOWN, buff=0.30)
    return VGroup(label)


def make_info_card(
    content: VGroup,
    *,
    border_color: str = C_PANEL_BORDER,
    pad_x: float = 0.45,
    pad_y: float = 0.32,
    fill_opacity: float = 0.84,
) -> VGroup:
    """Wrap any mobject/VGroup in a sleek dark rounded card."""
    box = RoundedRectangle(
        corner_radius=0.18,
        width=content.width + pad_x * 2,
        height=content.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=fill_opacity,
        stroke_color=border_color,
        stroke_width=1.5,
    )
    content.move_to(box.get_center())
    return VGroup(box, content)


def glowing_dot(point, color: str = C_GOLD, radius: float = 0.09) -> VGroup:
    """A 3Blue1Brown-style luminous dot with a soft concentric halo."""
    outer = Dot(point, radius=radius * 2.5, color=color, fill_opacity=0.14)
    mid = Dot(point, radius=radius * 1.55, color=color, fill_opacity=0.35)
    core = Dot(point, radius=radius, color=color, fill_opacity=1.0)
    center = Dot(point, radius=radius * 0.45, color=WHITE, fill_opacity=0.85)
    return VGroup(outer, mid, core, center)


def glowing_dot_3d(point, color: str = C_GOLD, radius: float = 0.11) -> Dot3D:
    """A crisp 3D particle dot."""
    return Dot3D(point=point, radius=radius, color=color)


def math_badge(tex: str, *, font_size: int = 32, color: str = WHITE) -> MathTex:
    """Convenience wrapper for crisp MathTex."""
    return MathTex(tex, font_size=font_size, color=color)
