"""Reusable 3Blue1Brown-inspired ManimGL (OpenGL GPU) visual helpers."""

from __future__ import annotations

import re

import numpy as np
from manimlib import (
    Cone,
    Cylinder,
    DOWN,
    Group,
    ORIGIN,
    RIGHT,
    RoundedRectangle,
    Tex,
    Text,
    UP,
    UR,
    VGroup,
    WHITE,
)

BG_COLOR = "#0B1020"
AXIS_COLOR = "#64748B"

C_BLUE = "#58C4DD"
C_BLUE_LIGHT = "#93E1F5"
C_GOLD = "#F4D35E"
C_RED = "#FF6B6B"
C_GREEN = "#6BCB77"
C_PURPLE = "#C084FC"
C_TEAL = "#2EC4B6"
C_MUTED = "#94A3B8"
C_PANEL_BG = "#111827"
C_PANEL_BORDER = "#334155"


def zh_gl(text: str, *, font_size: int = 24, color: str = WHITE, weight: str = "NORMAL") -> Text:
    mob = Text(text, font="Noto Sans SC", font_size=font_size, weight=weight)
    mob.set_color(color)
    return mob


def tex_gl(expr: str, *, font_size: int = 34, color: str = WHITE) -> Tex:
    mob = Tex(
        expr,
        font_size=font_size,
        template="empty_ctex",
        additional_preamble="\\usepackage{amsmath}\n\\usepackage{amssymb}\n\\usepackage{xcolor}",
    )
    mob.set_color(color)
    return mob


def rich_zh_gl(
    text: str,
    *,
    font_size: int = 24,
    color: str = WHITE,
    math_color: str | None = None,
    weight: str = "NORMAL",
    math_scale: float = 1.15,
    buff: float = 0.065,
    aligned_edge=ORIGIN,
) -> VGroup:
    """Render Chinese prose with inline `$...$` LaTeX formulas cleanly baseline-aligned in ManimGL."""
    lines = text.split("\n")
    line_groups: list[VGroup] = []
    m_col = math_color or color
    m_size = max(14, int(round(font_size * math_scale)))

    ref_glyph = zh_gl("国", font_size=font_size, weight=weight)
    ref_bot = ref_glyph.get_bottom()[1]
    ref_mid = ref_glyph.get_center()[1]

    for line in lines:
        parts = re.split(r"(\$[^$]+\$)", line)
        mobs = []
        kinds = []
        for part in parts:
            if not part:
                continue
            if part.startswith("$") and part.endswith("$") and len(part) >= 2:
                expr = part[1:-1].strip()
                if expr:
                    mobs.append(tex_gl(expr, font_size=m_size, color=m_col))
                    kinds.append("math")
            else:
                cleaned = part.strip(" ")
                if cleaned:
                    mobs.append(zh_gl(cleaned, font_size=font_size, color=color, weight=weight))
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


def make_header_gl(section_title: str) -> VGroup:
    header = (
        rich_zh_gl(section_title, font_size=22, color=C_MUTED)
        if "$" in section_title
        else VGroup(zh_gl(section_title, font_size=22, color=C_MUTED))
    )
    header.to_corner(UR, buff=0.35)
    header.fix_in_frame()
    return header


def make_card_gl(
    content,
    *,
    border_color: str = C_BLUE,
    pad_x: float = 0.28,
    pad_y: float = 0.18,
    fill_opacity: float = 0.84,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.16,
        width=content.get_width() + pad_x * 2,
        height=content.get_height() + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=fill_opacity,
        stroke_color=border_color,
        stroke_width=1.6,
    )
    content.move_to(box.get_center())
    return VGroup(box, content)


def make_caption_gl(text: str, *, font_size: int = 23, color: str = WHITE) -> VGroup:
    lbl = (
        rich_zh_gl(text, font_size=font_size, color=color, buff=0.06)
        if "$" in text
        else VGroup(zh_gl(text, font_size=font_size, color=color))
    )
    if lbl.get_width() > 13.0:
        lbl.set_width(13.0)
    lbl.to_edge(DOWN, buff=0.30)
    lbl.fix_in_frame()
    return lbl


def arrow_3d_gl(
    start: np.ndarray,
    end: np.ndarray,
    *,
    color: str = C_RED,
    shaft_radius: float = 0.038,
    tip_radius: float = 0.095,
    tip_height: float = 0.26,
    buff: float = 0.14,
    opacity: float = 1.0,
) -> Group:
    """True solid 3D OpenGL-lit arrow (Cylinder shaft + Cone tip) safe for always_redraw."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    vec = end - start
    total_len = float(np.linalg.norm(vec))
    if total_len <= buff + 0.05:
        # Keep identical (Cylinder, Cone) structure with opacity=0 so ManimGL become() never breaks
        d = np.array([0.0, 0.0, 1.0])
        shaft = Cylinder(radius=0.005, height=0.02, axis=d, color=color, opacity=0.0, resolution=(16, 4)).move_to(start)
        tip = Cone(radius=0.005, height=0.02, axis=d, color=color, opacity=0.0, resolution=(16, 4)).move_to(start)
        return Group(shaft, tip)
    d = vec / total_len
    p0 = start + buff * d
    eff_tip_h = min(tip_height, max(0.06, (total_len - buff) * 0.45))
    shaft_len = max(0.03, total_len - buff - eff_tip_h)
    # Overlap shaft slightly into opaque cone base to prevent rotated-Cone AABB centering seam
    overlap = min(0.07, 0.36 * eff_tip_h)
    draw_shaft_len = shaft_len + overlap
    shaft = Cylinder(
        radius=shaft_radius,
        height=draw_shaft_len,
        axis=d,
        color=color,
        opacity=opacity,
        resolution=(16, 4),
        shading=(0.2, 0.2, 0.35),
    ).move_to(p0 + 0.5 * draw_shaft_len * d)
    tip = Cone(
        radius=tip_radius,
        height=eff_tip_h,
        axis=d,
        color=color,
        opacity=opacity,
        resolution=(16, 4),
        shading=(0.2, 0.2, 0.35),
    ).move_to(p0 + (shaft_len + 0.5 * eff_tip_h) * d)
    return Group(shaft, tip)
