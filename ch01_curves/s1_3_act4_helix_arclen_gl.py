"""
do Carmo §1-3 第四幕：空间螺旋线的弧长参数化 (ManimGL OpenGL GPU 4K60 3D 场景)
展示如何把 α(t) = (a cos t, a sin t, bt) 转化为单位速率螺旋线 α̃(s)，并在 3D 曲线上标出等距弧长刻度！
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import (
    Arrow,
    DOWN,
    FadeIn,
    FadeOut,
    Group,
    LEFT,
    ORIGIN,
    ParametricCurve,
    ParametricSurface,
    RIGHT,
    Scene,
    ShowCreation,
    Sphere,
    SurfaceMesh,
    ThreeDAxes,
    UL,
    UP,
    VGroup,
    ValueTracker,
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
    C_GREEN,
    C_MUTED,
    C_RED,
    C_TEAL,
    arrow_3d_gl,
    make_caption_gl,
    make_card_gl,
    make_header_gl,
    tex_gl,
)


class Act4HelixArcLengthGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # Start in a clean 3D perspective showing the helix & translucent cylinder immediately
        axes = ThreeDAxes(
            x_range=(-3.4, 3.4, 1.0),
            y_range=(-3.4, 3.4, 1.0),
            z_range=(-2.7, 2.7, 1.0),
            width=6.0,
            height=6.0,
            depth=4.9,
        ).shift(RIGHT * 1.15 + UP * 0.05)
        axes.set_color(AXIS_COLOR)
        x_lbl = tex_gl("x", font_size=26, color=C_MUTED).move_to(axes.c2p(3.65, 0, 0)).rotate(66 * np.pi / 180, axis=RIGHT)
        y_lbl = tex_gl("y", font_size=26, color=C_MUTED).move_to(axes.c2p(0, 3.65, 0)).rotate(66 * np.pi / 180, axis=RIGHT)
        z_lbl = tex_gl("z", font_size=28, color=C_BLUE_LIGHT).move_to(axes.c2p(0, 0, 3.0)).rotate(66 * np.pi / 180, axis=RIGHT)

        self.frame.reorient(-38, 66, 0, center=axes.get_center() + LEFT * 0.7, height=7.6)

        header = make_header_gl("四、经典计算：空间螺旋线的弧长参数化")
        cap = make_caption_gl(r"回到空间螺旋线 $\alpha(t) = (a\cos t,\; a\sin t,\; bt)$，亲手求出它的弧长参数化！")

        # Step-by-step derivation cards stacked neatly on the left
        step1 = VGroup(
            tex_gl(r"\alpha(t) = (a\cos t,\; a\sin t,\; bt)", font_size=26, color=C_BLUE_LIGHT),
            tex_gl(r"\|\alpha'(t)\| = \sqrt{a^2 + b^2} = c", font_size=26, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(step1, border_color=C_BLUE, pad_x=0.26, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        # Helix parameters: a = 1.6, b = 0.28 -> c = sqrt(1.6^2 + 0.28^2) ≈ 1.6243
        a = 1.6
        b = 0.28
        c = float(np.hypot(a, b))
        s_min, s_max = -10.5, 10.5

        def helix_s(s: float) -> np.ndarray:
            t = s / c
            return axes.c2p(a * np.cos(t), a * np.sin(t), b * t)

        def unit_tangent_s(s: float) -> np.ndarray:
            t = s / c
            scale = 1.45
            p0 = helix_s(s)
            p1 = axes.c2p(
                a * np.cos(t) - scale * (a / c) * np.sin(t),
                a * np.sin(t) + scale * (a / c) * np.cos(t),
                b * t + scale * (b / c),
            )
            return p1 - p0

        cylinder = ParametricSurface(
            lambda u, v: axes.c2p(a * np.cos(u), a * np.sin(u), v),
            u_range=(0, 2 * np.pi),
            v_range=(b * (s_min / c), b * (s_max / c)),
            resolution=(64, 24),
            color=C_TEAL,
            opacity=0.18,
            shading=(0.35, 0.25, 0.55),
        )
        cyl_mesh = SurfaceMesh(
            cylinder,
            resolution=(18, 7),
            stroke_width=0.85,
            stroke_color=C_TEAL,
            stroke_opacity=0.24,
        )
        helix_curve = ParametricCurve(
            helix_s,
            t_range=(s_min, s_max, 0.05),
            color=C_BLUE,
            stroke_width=5.0,
        )

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(cap),
            ShowCreation(axes),
            FadeIn(x_lbl),
            FadeIn(y_lbl),
            FadeIn(z_lbl),
            FadeIn(cylinder),
            ShowCreation(cyl_mesh),
            ShowCreation(helix_curve),
            run_time=1.5,
        )
        self.wait(0.5)

        # Step 2: Integral s(t) = c*t -> t = s/c
        step2 = VGroup(
            tex_gl(r"s(t) = \int_0^t c\,du = c\,t", font_size=26, color=C_GREEN),
            tex_gl(r"\Longrightarrow\quad t = \frac{s}{c}", font_size=28, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card2 = make_card_gl(step2, border_color=C_GREEN, pad_x=0.26, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.18)
        card2.fix_in_frame()

        new_cap = make_caption_gl(r"因为速率恒为常数 $c = \sqrt{a^2 + b^2}$，弧长积分直接给出 $s = ct$，即 $t = s / c$")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(card2), FadeIn(new_cap), run_time=0.45)
        cap = new_cap
        self.wait(1.0)

        # Step 3: Unit-speed helix formula
        step3 = VGroup(
            tex_gl(r"\tilde{\alpha}(s) = \left(a\cos\frac{s}{c},\; a\sin\frac{s}{c},\; b\frac{s}{c}\right)", font_size=24, color=C_BLUE_LIGHT),
            tex_gl(r"\|\tilde{\alpha}'(s)\| \equiv 1", font_size=26, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card3 = make_card_gl(step3, border_color=C_RED, pad_x=0.26, pad_y=0.16)
        card3.next_to(card2, DOWN, aligned_edge=LEFT, buff=0.18)
        card3.fix_in_frame()

        # Drop glowing evenly-spaced unit arc-length milestones along the 3D helix!
        milestones = Group(
            *[Sphere(radius=0.075, color=C_GREEN, resolution=(14, 10)).move_to(helix_s(float(k))) for k in range(-9, 10, 2)]
        )

        new_cap = make_caption_gl(r"代回即得单位速率螺旋线 $\tilde{\alpha}(s)$：绿色节点每隔 $\Delta s = 2$ 精准标出三维弧长刻度")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(card3), FadeIn(milestones), FadeIn(new_cap), run_time=0.6)
        cap = new_cap

        # Animated golden particle climbing from s = -9 to s = +9 at constant unit speed!
        s_trk = ValueTracker(-9.0)
        p3d = Sphere(radius=0.145, color=C_GOLD, resolution=(28, 18), shading=(0.2, 0.2, 0.3))
        p3d.add_updater(lambda m: m.move_to(helix_s(s_trk.get_value())))

        t_arrow = always_redraw(
            lambda: arrow_3d_gl(
                helix_s(s_trk.get_value()),
                helix_s(s_trk.get_value()) + unit_tangent_s(s_trk.get_value()),
                color=C_RED,
                buff=0.14,
            )
        )
        self.add(p3d, t_arrow)

        new_cap = make_caption_gl(r"红色单位切向量 $\mathbf{T}(s) = \tilde{\alpha}'(s)$ 长度恒为 $1$，随粒子匀速沿螺旋线优雅攀升")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap

        self.play(
            s_trk.animate.set_value(9.0),
            self.frame.animate.increment_theta(72 * np.pi / 180),
            run_time=6.4,
            rate_func=linear,
        )
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, x_lbl, y_lbl, z_lbl, cylinder, cyl_mesh, helix_curve, milestones, p3d, t_arrow)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(card3),
            FadeOut(cap),
            run_time=0.8,
        )
