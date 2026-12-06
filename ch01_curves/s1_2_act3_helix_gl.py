"""
do Carmo §1-2 第三幕：空间螺旋线 (ManimGL OpenGL GPU 版本)
与 Manim CE 2D 幕统一视觉配色与无边框字幕，享受 Intel Arc GPU 实时光照与极速 3D 渲染！
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from manimlib import (
    BLUE_C,
    DOWN,
    DashedLine,
    FadeIn,
    FadeOut,
    Group,
    LEFT,
    ORIGIN,
    ParametricCurve,
    ParametricSurface,
    RIGHT,
    RoundedRectangle,
    Scene,
    ShowCreation,
    Sphere,
    SurfaceMesh,
    Tex,
    Text,
    ThreeDAxes,
    UL,
    UP,
    UR,
    VGroup,
    ValueTracker,
    WHITE,
    always_redraw,
    linear,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.style_gl import (  # noqa: E402
    AXIS_COLOR,
    C_BLUE,
    C_BLUE_LIGHT,
    C_GOLD,
    C_MUTED,
    C_RED,
    C_TEAL,
    arrow_3d_gl,
    make_caption_gl,
    make_card_gl,
    make_header_gl,
    tex_gl,
)


class Act3Helix3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # Start top-down (theta=0, phi=0) so projection looks like a pure circle
        self.frame.reorient(0, 0, 0, center=ORIGIN, height=8.0)

        # Clean top-right section title (no cluttered top-left badge)
        header = make_header_gl("二、经典例子：空间螺旋线（do Carmo 例 1）")

        formula = tex_gl(r"\alpha(t) = (a\cos t,\; a\sin t,\; bt)", font_size=34, color=C_BLUE_LIGHT)
        formula_card = make_card_gl(formula, border_color=C_BLUE)
        formula_card.to_corner(UL, buff=0.32)
        formula_card.fix_in_frame()

        cap = make_caption_gl(r"来看 do Carmo 书中的第一个经典例子：空间螺旋线 $\alpha(t) = (a\cos t,\; a\sin t,\; bt)$")
        self.play(FadeIn(header), FadeIn(formula_card), FadeIn(cap), run_time=0.6)

        # 3D Axes shifted slightly right & up; wide enough that x/y labels clear the cylinder
        axes = ThreeDAxes(
            x_range=(-3.3, 3.3, 1.0),
            y_range=(-3.3, 3.3, 1.0),
            z_range=(-2.7, 2.7, 1.0),
            width=6.0,
            height=6.0,
            depth=4.9,
        ).shift(RIGHT * 0.65 + UP * 0.12)
        axes.set_color(AXIS_COLOR)

        x_lbl = tex_gl("x", font_size=28, color=C_MUTED).move_to(axes.c2p(3.55, 0, 0))
        y_lbl = tex_gl("y", font_size=28, color=C_MUTED).move_to(axes.c2p(0, 3.55, 0))
        z_lbl = tex_gl("z", font_size=30, color=C_BLUE_LIGHT).move_to(axes.c2p(0, 0, 3.0))
        for lbl in (x_lbl, y_lbl, z_lbl):
            lbl.apply_depth_test()

        a = 1.6
        b = 0.24
        t_min, t_max = -2.2 * np.pi, 2.2 * np.pi

        def helix_pt(t: float) -> np.ndarray:
            return axes.c2p(a * np.cos(t), a * np.sin(t), b * t)

        def shadow_pt(t: float) -> np.ndarray:
            return axes.c2p(a * np.cos(t), a * np.sin(t), 0.0)

        def helix_vel(t: float) -> np.ndarray:
            scale = 1.05
            p0 = helix_pt(t)
            p1 = axes.c2p(
                a * np.cos(t) - scale * a * np.sin(t),
                a * np.sin(t) + scale * a * np.cos(t),
                b * t + scale * b,
            )
            return p1 - p0

        base_circle = ParametricCurve(
            lambda u: shadow_pt(u),
            t_range=(0, 2 * np.pi, 0.03),
            color=C_TEAL,
            stroke_width=3.2,
            stroke_opacity=0.7,
        )

        # High-resolution GPU-lit translucent cylinder + subtle mesh!
        cylinder = ParametricSurface(
            lambda u, v: axes.c2p(a * np.cos(u), a * np.sin(u), v),
            u_range=(0, 2 * np.pi),
            v_range=(b * t_min, b * t_max),
            resolution=(64, 24),
            color=C_TEAL,
            opacity=0.20,
            shading=(0.35, 0.25, 0.55),
        )
        cyl_mesh = SurfaceMesh(
            cylinder,
            resolution=(18, 7),
            stroke_width=0.9,
            stroke_color=C_TEAL,
            stroke_opacity=0.28,
        )

        full_helix = ParametricCurve(
            helix_pt,
            t_range=(t_min, t_max, 0.025),
            color=C_BLUE,
            stroke_width=5.0,
        )

        self.play(ShowCreation(axes), FadeIn(x_lbl), FadeIn(y_lbl), ShowCreation(base_circle), run_time=1.2)

        # Swap caption cleanly
        new_cap = make_caption_gl(r"从正上方俯视 $xy$ 平面，它在圆柱底面上做标准的匀速圆周运动")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap

        self.play(ShowCreation(full_helix), run_time=1.6)
        self.wait(0.5)

        # Tilt smoothly into 3D with real OpenGL lighting!
        new_cap = make_caption_gl(r"切换至三维视角：随着 $z(t) = bt$ 匀速上升，轨迹盘旋在圆柱 $x^2 + y^2 = a^2$ 表面")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap

        # Rotate labels upright as camera tilts
        self.play(
            self.frame.animate.reorient(-42, 68, 0, center=axes.get_center(), height=7.6),
            FadeIn(z_lbl),
            x_lbl.animate.rotate(68 * np.pi / 180, axis=RIGHT),
            y_lbl.animate.rotate(68 * np.pi / 180, axis=RIGHT),
            z_lbl.animate.rotate(68 * np.pi / 180, axis=RIGHT),
            run_time=2.2,
        )
        self.play(FadeIn(cylinder), ShowCreation(cyl_mesh), run_time=1.0)

        # Glowing 3D sphere + shadow + dashed drop line + crisp coral-red GPU tangent arrow
        t_trk = ValueTracker(-1.8 * np.pi)

        p3d = Sphere(radius=0.145, color=C_GOLD, resolution=(28, 18), shading=(0.2, 0.2, 0.3))
        p3d.add_updater(lambda m: m.move_to(helix_pt(t_trk.get_value())))
        s3d = Sphere(radius=0.08, color=C_TEAL, resolution=(16, 12))
        s3d.add_updater(lambda m: m.move_to(shadow_pt(t_trk.get_value())))

        drop_line = always_redraw(
            lambda: DashedLine(
                helix_pt(t_trk.get_value()),
                shadow_pt(t_trk.get_value()),
                color=C_TEAL,
                stroke_width=2.2,
            )
        )

        vel_arrow = always_redraw(
            lambda: arrow_3d_gl(
                helix_pt(t_trk.get_value()),
                helix_pt(t_trk.get_value()) + helix_vel(t_trk.get_value()),
                color=C_RED,
                buff=0.14,
            )
        )

        vel_formula = VGroup(
            tex_gl(r"\alpha'(t) = (-a\sin t,\; a\cos t,\; b)", font_size=26, color=C_RED),
            tex_gl(r"\|\alpha'(t)\| = \sqrt{a^2 + b^2} = \text{const}", font_size=26, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        vel_card = make_card_gl(vel_formula, border_color=C_RED)
        vel_card.next_to(formula_card, DOWN, aligned_edge=LEFT, buff=0.2)
        vel_card.fix_in_frame()

        new_cap = make_caption_gl(r"红色切向量 $\alpha'(t)$ 速率恒为 $\sqrt{a^2 + b^2}$，且始终与 $z$ 轴保持恒定夹角")
        self.add(p3d, s3d, drop_line, vel_arrow)
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(vel_card), FadeIn(new_cap), run_time=0.4)
        cap = new_cap

        # Smooth simultaneous particle climb + 3D camera orbit!
        self.play(
            t_trk.animate.set_value(1.8 * np.pi),
            self.frame.animate.increment_theta(65 * np.pi / 180),
            run_time=6.2,
            rate_func=linear,
        )
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, x_lbl, y_lbl, z_lbl, base_circle, cylinder, cyl_mesh, full_helix, p3d, s3d, drop_line, vel_arrow)),
            FadeOut(header),
            FadeOut(formula_card),
            FadeOut(vel_card),
            FadeOut(cap),
            run_time=0.8,
        )
