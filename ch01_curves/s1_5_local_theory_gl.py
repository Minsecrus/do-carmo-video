"""
do Carmo《曲线与曲面的微分几何》 §1-5 弧长参数化曲线的局部理论 — ManimGL OpenGL GPU 3D 幕（共 4 幕）
- Act2FrenetPlanesGL:              Frenet 三面体 {t, n, b} 与三大基本平面（密切/法/从切平面）
- Act6HelixChiralityGL:            螺旋线螺距动态变形：平面圆(τ=0) → 右旋(τ<0) → 左旋(τ>0) 手性对比
- Act8ZeroCurvatureCounterexampleGL: κ(0)=0 反例——C^∞ 光滑衔接两垂直平面，密切平面在原点突变 90°！
- Act10RigidMotionUniquenessGL:    曲线论基本定理 3D 刚体运动（平移 + 旋转）完美重合可视化
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import (
    DOWN,
    DecimalNumber,
    FadeIn,
    FadeOut,
    Group,
    LEFT,
    ORIGIN,
    ParametricCurve,
    ParametricSurface,
    Polygon,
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
    WHITE,
    always_redraw,
    linear,
    smooth,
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
    C_PURPLE,
    C_RED,
    C_TEAL,
    arrow_3d_gl,
    make_caption_gl,
    make_card_gl,
    make_header_gl,
    rich_zh_gl,
    tex_gl,
    zh_gl,
)


def _plane_patch(center, u, v, *, color: str, fill_opacity: float = 0.28, stroke_opacity: float = 0.82) -> Polygon:
    poly = Polygon(
        center - 0.55 * u - 0.55 * v,
        center + 0.75 * u - 0.55 * v,
        center + 0.75 * u + 0.75 * v,
        center - 0.55 * u + 0.75 * v,
        fill_color=color,
        fill_opacity=fill_opacity,
        stroke_color=color,
        stroke_width=2.2,
        stroke_opacity=stroke_opacity,
    )
    poly.apply_depth_test()
    return poly


# ===========================================================================
# Act 2: Frenet 三面体 {t, n, b} 与三大基本平面
# ===========================================================================
class Act2FrenetPlanesGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.2, 3.2, 1.0),
            y_range=(-3.2, 3.2, 1.0),
            z_range=(-2.6, 2.6, 1.0),
            width=5.8,
            height=5.8,
            depth=4.8,
        ).shift(RIGHT * 1.15 + DOWN * 0.05)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-38, 65, 0, center=axes.get_center() + LEFT * 0.6, height=7.4)

        header = make_header_gl("二、Frenet 三面体与三个基本平面")
        cap = make_caption_gl(r"当曲率 $\kappa(s) > 0$ 时，曲线在每一点自带一套右手正交标架 $\{\mathbf{t}, \mathbf{n}, \mathbf{b}\}$（Frenet 三面体）")

        # Left cards: triad definitions + 3 planes legend
        triad_inner = VGroup(
            rich_zh_gl(r"Frenet 标架（要求 $\kappa(s) > 0$）：", font_size=20, color=C_GOLD, weight="BOLD"),
            VGroup(tex_gl(r"\mathbf{t} = \alpha'(s)", font_size=24, color=C_RED), zh_gl("切向量", font_size=18, color=C_RED)).arrange(RIGHT, buff=0.14),
            VGroup(tex_gl(r"\mathbf{n} = \alpha''(s)/\kappa", font_size=24, color=C_GREEN), zh_gl("主法向量", font_size=18, color=C_GREEN)).arrange(RIGHT, buff=0.14),
            VGroup(tex_gl(r"\mathbf{b} = \mathbf{t}\wedge\mathbf{n}", font_size=24, color=C_PURPLE), zh_gl("副法向量", font_size=18, color=C_PURPLE)).arrange(RIGHT, buff=0.14),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        card1 = make_card_gl(triad_inner, border_color=C_BLUE, pad_x=0.25, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        planes_inner = VGroup(
            zh_gl("三组两两正交的基本平面：", font_size=19, color=WHITE, weight="BOLD"),
            VGroup(tex_gl(r"\operatorname{span}(\mathbf{t},\mathbf{n})", font_size=22, color=C_GOLD), zh_gl("密切平面", font_size=18, color=C_GOLD)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl(r"\operatorname{span}(\mathbf{n},\mathbf{b})", font_size=22, color=C_GREEN), zh_gl("法平面", font_size=18, color=C_GREEN)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl(r"\operatorname{span}(\mathbf{t},\mathbf{b})", font_size=22, color=C_BLUE_LIGHT), zh_gl("从切平面", font_size=18, color=C_BLUE_LIGHT)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        card2 = make_card_gl(planes_inner, border_color=C_GOLD, pad_x=0.25, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.18)
        card2.fix_in_frame()

        # Graceful 3D helix passing cleanly through front-right stage
        a, b = 1.65, 0.42
        c = float(np.hypot(a, b))

        def curve_p(t: float) -> np.ndarray:
            return axes.c2p(a * np.cos(t), a * np.sin(t), b * t)

        curve = ParametricCurve(curve_p, t_range=(-1.6 * np.pi, 1.6 * np.pi, 0.04), color=C_BLUE, stroke_width=4.8)

        # Pick showcase point t0 = 0.35 where triad faces camera cleanly
        t0 = 0.35
        p0 = curve_p(t0)
        o = axes.c2p(0, 0, 0)
        T = axes.c2p(-(a / c) * np.sin(t0), (a / c) * np.cos(t0), b / c) - o
        N = axes.c2p(-np.cos(t0), -np.sin(t0), 0.0) - o
        B = axes.c2p((b / c) * np.sin(t0), -(b / c) * np.cos(t0), a / c) - o
        L = 1.55
        T = L * T / np.linalg.norm(T)
        N = L * N / np.linalg.norm(N)
        B = L * B / np.linalg.norm(B)

        dot = Sphere(radius=0.14, color=C_GOLD, resolution=(24, 16), shading=(0.2, 0.2, 0.3)).move_to(p0)
        dot.deactivate_depth_test()
        t_arr = arrow_3d_gl(p0, p0 + T, color=C_RED, shaft_radius=0.042, tip_radius=0.105, tip_height=0.26, buff=0.13)
        n_arr = arrow_3d_gl(p0, p0 + N, color=C_GREEN, shaft_radius=0.042, tip_radius=0.105, tip_height=0.26, buff=0.13)
        b_arr = arrow_3d_gl(p0, p0 + B, color=C_PURPLE, shaft_radius=0.042, tip_radius=0.105, tip_height=0.26, buff=0.13)
        for arr in (t_arr, n_arr, b_arr):
            arr.deactivate_depth_test()

        osc_plane = _plane_patch(p0 - 0.05 * B, 0.85 * T, 0.85 * N, color=C_GOLD, fill_opacity=0.28)
        norm_plane = _plane_patch(p0 - 0.05 * T, 0.85 * N, 0.85 * B, color=C_GREEN, fill_opacity=0.24)
        rect_plane = _plane_patch(p0 - 0.05 * N, 0.85 * T, 0.85 * B, color=C_BLUE_LIGHT, fill_opacity=0.22)

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(cap),
            ShowCreation(axes),
            ShowCreation(curve),
            run_time=1.3,
        )
        self.play(FadeIn(dot), FadeIn(t_arr), FadeIn(n_arr), FadeIn(b_arr), run_time=0.9)
        self.wait(0.8)

        # Reveal Osculating Plane first (sequential caption swap prevents mid-crossfade overlap)
        new_cap = make_caption_gl(r"金色为「密切平面」$\operatorname{span}(\mathbf{t}, \mathbf{n})$：最紧贴曲线弯曲方向的平面，其法向正是紫色副法向量 $\mathbf{b}$！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(card2), FadeIn(osc_plane), FadeIn(new_cap), run_time=0.65)
        cap = new_cap
        self.play(self.frame.animate.increment_theta(30 * np.pi / 180), run_time=2.0, rate_func=smooth)

        # Reveal Normal & Rectifying planes
        new_cap = make_caption_gl(r"再补上绿色「法平面」$\operatorname{span}(\mathbf{n}, \mathbf{b})$ 与蓝色「从切平面」$\operatorname{span}(\mathbf{t}, \mathbf{b})$，构成完整的三维立体坐标系")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(norm_plane), FadeIn(rect_plane), FadeIn(new_cap), run_time=0.7)
        cap = new_cap
        self.play(self.frame.animate.increment_theta(55 * np.pi / 180), run_time=3.2, rate_func=linear)
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, curve, dot, t_arr, n_arr, b_arr, osc_plane, norm_plane, rect_plane)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(cap),
            run_time=0.8,
        )


# ===========================================================================
# Act 6: 螺旋线螺距动态变形 — 平面圆(τ=0) → 右旋(τ<0) → 左旋(τ>0) 手性演示
# ===========================================================================
class Act6HelixChiralityGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.0, 3.0, 1.0),
            y_range=(-3.0, 3.0, 1.0),
            z_range=(-2.8, 2.8, 1.0),
            width=5.4,
            height=5.4,
            depth=4.8,
        ).shift(RIGHT * 1.15 + UP * 0.22)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-36, 66, 0, center=axes.get_center() + LEFT * 0.65, height=9.0)

        header = make_header_gl("七、3D 实景：挠率正负号如何刻画螺旋手性？")
        cap = make_caption_gl(r"固定半径 $a = 1.6$，先令螺距 $b = 0$：曲线退化为平面圆，挠率 $\tau = 0$，紫色 $\mathbf{b}$ 垂直锁死！")

        a = 1.6
        b_trk = ValueTracker(0.0)
        u_trk = ValueTracker(0.0)

        # Left HUD with live DecimalNumbers for b, kappa, tau!
        f_inner = VGroup(
            tex_gl(r"\kappa = \frac{a}{a^2 + b^2}", font_size=25, color=C_GOLD),
            tex_gl(r"\tau = -\frac{b}{a^2 + b^2}", font_size=25, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(f_inner, border_color=C_BLUE, pad_x=0.26, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        b_pre = tex_gl(r"b =", font_size=25, color=C_BLUE_LIGHT)
        b_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=27, color=C_BLUE_LIGHT)
        b_num.add_updater(lambda d: d.set_value(b_trk.get_value()))
        b_row = VGroup(b_pre, b_num).arrange(RIGHT, buff=0.1)

        k_pre = tex_gl(r"\kappa =", font_size=25, color=C_GOLD)
        k_num = DecimalNumber(1.0 / a, num_decimal_places=2, font_size=27, color=C_GOLD)
        k_num.add_updater(lambda d: d.set_value(a / (a**2 + b_trk.get_value() ** 2)))
        k_row = VGroup(k_pre, k_num).arrange(RIGHT, buff=0.1)

        t_pre = tex_gl(r"\tau =", font_size=25, color=C_PURPLE)
        t_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=27, color=C_PURPLE)
        t_num.add_updater(
            lambda d: d.set_value(-b_trk.get_value() / (a**2 + b_trk.get_value() ** 2)).set_color(
                C_GOLD if abs(b_trk.get_value()) < 0.05 else (C_PURPLE if b_trk.get_value() > 0 else C_RED)
            )
        )
        t_row = VGroup(t_pre, t_num).arrange(RIGHT, buff=0.1)

        live_inner = VGroup(b_row, k_row, t_row).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card2 = make_card_gl(live_inner, border_color=C_PURPLE, pad_x=0.26, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.18)
        card2.fix_in_frame()
        for num in (b_num, k_num, t_num):
            num.fix_in_frame()

        # Dynamic helix curve morphing smoothly with b_trk (compact z-extent stays well inside frame!)
        def make_helix():
            bv = b_trk.get_value()
            col = C_TEAL if abs(bv) < 0.05 else (C_BLUE if bv > 0 else C_RED)
            return ParametricCurve(
                lambda u: axes.c2p(a * np.cos(u), a * np.sin(u), bv * u),
                t_range=(-1.42 * np.pi, 1.42 * np.pi, 0.05),
                color=col,
                stroke_width=4.8,
            )

        helix_dyn = always_redraw(make_helix)

        def make_bead_and_triad():
            bv = b_trk.get_value()
            uv = u_trk.get_value()
            c = float(np.hypot(a, bv))
            p0 = axes.c2p(a * np.cos(uv), a * np.sin(uv), bv * uv)
            o = axes.c2p(0, 0, 0)
            T = axes.c2p(-(a / c) * np.sin(uv), (a / c) * np.cos(uv), bv / c) - o
            N = axes.c2p(-np.cos(uv), -np.sin(uv), 0.0) - o
            B = axes.c2p((bv / c) * np.sin(uv), -(bv / c) * np.cos(uv), a / c) - o
            L = 1.15
            T = L * T / np.linalg.norm(T)
            N = L * N / np.linalg.norm(N)
            B = L * B / np.linalg.norm(B)

            bead = Sphere(radius=0.13, color=C_GOLD, resolution=(20, 14)).move_to(p0)
            bead.deactivate_depth_test()
            t_a = arrow_3d_gl(p0, p0 + T, color=C_RED, shaft_radius=0.036, tip_radius=0.09, tip_height=0.24, buff=0.12)
            n_a = arrow_3d_gl(p0, p0 + N, color=C_GREEN, shaft_radius=0.036, tip_radius=0.09, tip_height=0.24, buff=0.12)
            b_a = arrow_3d_gl(p0, p0 + B, color=C_PURPLE, shaft_radius=0.04, tip_radius=0.10, tip_height=0.25, buff=0.12)
            for m in (t_a, n_a, b_a):
                m.deactivate_depth_test()
            return Group(bead, t_a, n_a, b_a)

        triad_dyn = always_redraw(make_bead_and_triad)

        self.play(FadeIn(header), FadeIn(card1), FadeIn(card2), FadeIn(cap), ShowCreation(axes), run_time=1.0)
        self.add(helix_dyn, triad_dyn)
        self.play(u_trk.animate.set_value(0.85 * np.pi), run_time=2.0, rate_func=linear)

        # Stretch upward to b = +0.55 (right-handed helix, tau < 0!)
        new_cap = make_caption_gl(r"向上拉起螺距 $b = +0.55$（右旋螺旋线）：挠率变为负值 $\tau < 0$，紫色 $\mathbf{b}$ 倾斜旋转！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(b_trk.animate.set_value(0.55), u_trk.animate.set_value(-0.65 * np.pi), run_time=1.8, rate_func=smooth)
        self.play(
            u_trk.animate.set_value(0.85 * np.pi),
            self.frame.animate.increment_theta(24 * np.pi / 180),
            run_time=2.8,
            rate_func=linear,
        )

        # Flip pitch to b = -0.55 (left-handed mirror helix, same kappa, OPPOSITE tau > 0!)
        new_cap = make_caption_gl(r"翻转螺距至 $b = -0.55$（左旋镜像螺旋）：曲率 $\kappa$ 完全相同，唯独挠率 $\tau$ 变号为正！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(b_trk.animate.set_value(-0.55), u_trk.animate.set_value(-0.65 * np.pi), run_time=2.0, rate_func=smooth)
        self.play(
            u_trk.animate.set_value(0.85 * np.pi),
            self.frame.animate.increment_theta(26 * np.pi / 180),
            run_time=2.8,
            rate_func=linear,
        )
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, helix_dyn, triad_dyn)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(cap),
            run_time=0.8,
        )


# ===========================================================================
# Act 8: 反例警示 — 为什么必须要求 κ(s) > 0？（原点平坦点密切平面突变 90°！）
# ===========================================================================
class Act8ZeroCurvatureCounterexampleGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.8, 2.8, 1.0),
            y_range=(-0.6, 2.6, 1.0),
            z_range=(-0.6, 2.6, 1.0),
            width=6.0,
            height=4.0,
            depth=4.0,
        ).shift(RIGHT * 1.05 + DOWN * 0.08)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-35, 64, 0, center=axes.get_center() + LEFT * 0.55 + UP * 0.15, height=7.6)

        header = make_header_gl(r"九、关键反例：为什么定理必须要求 $\kappa(s) > 0$？")
        cap = make_caption_gl(r"构造 do Carmo 经典反例：左右两段分别躺在垂直的 $xy$ 平面与 $xz$ 平面，却在原点无穷光滑衔接！")

        # Left formula card for the piecewise C^infinity curve
        c_inner = VGroup(
            rich_zh_gl(r"光滑但 $\kappa(0) = 0$ 的经典反例：", font_size=19, color=C_RED, weight="BOLD"),
            tex_gl(r"\alpha(t) = \begin{cases} (t,\; e^{1/t},\; 0), & t < 0 \\ (0,\; 0,\; 0), & t = 0 \\ (t,\; 0,\; e^{-1/t}), & t > 0 \end{cases}", font_size=22, color=WHITE),
            rich_zh_gl(r"$t = 0$ 处无穷光滑且正则，但 $\kappa(0) = 0$！", font_size=18, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(c_inner, border_color=C_RED, pad_x=0.25, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        # Subtle xy-plane (blue) and xz-plane (green) guides
        xy_plane = Polygon(
            axes.c2p(-2.5, 0, 0),
            axes.c2p(0.2, 0, 0),
            axes.c2p(0.2, 2.2, 0),
            axes.c2p(-2.5, 2.2, 0),
            fill_color=C_BLUE,
            fill_opacity=0.12,
            stroke_color=C_BLUE,
            stroke_width=1.2,
            stroke_opacity=0.45,
        )
        xz_plane = Polygon(
            axes.c2p(-0.2, 0, 0),
            axes.c2p(2.5, 0, 0),
            axes.c2p(2.5, 0, 2.2),
            axes.c2p(-0.2, 0, 2.2),
            fill_color=C_GREEN,
            fill_opacity=0.12,
            stroke_color=C_GREEN,
            stroke_width=1.2,
            stroke_opacity=0.45,
        )

        def counter_pt(t: float) -> np.ndarray:
            if t < -0.04:
                return axes.c2p(t, 2.0 * np.exp(0.95 / t), 0.0)
            if t > 0.04:
                return axes.c2p(t, 0.0, 2.0 * np.exp(-0.95 / t))
            return axes.c2p(t, 0.0, 0.0)

        left_branch = ParametricCurve(counter_pt, t_range=(-2.4, -0.04, 0.04), color=C_BLUE, stroke_width=5.0)
        mid_seg = ParametricCurve(counter_pt, t_range=(-0.04, 0.04, 0.02), color=C_GOLD, stroke_width=5.0)
        right_branch = ParametricCurve(counter_pt, t_range=(0.04, 2.4, 0.04), color=C_GREEN, stroke_width=5.0)
        orig_alert = Sphere(radius=0.12, color=C_RED, resolution=(20, 14)).move_to(axes.c2p(0, 0, 0))
        orig_alert.deactivate_depth_test()

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(cap),
            ShowCreation(axes),
            FadeIn(xy_plane),
            FadeIn(xz_plane),
            ShowCreation(left_branch),
            ShowCreation(mid_seg),
            ShowCreation(right_branch),
            FadeIn(orig_alert),
            run_time=1.6,
        )
        self.wait(0.6)

        # Sliding particle carrying its golden osculating plane — snaps 90 degrees at t = 0!
        t_trk = ValueTracker(-2.1)

        def make_rider():
            tv = t_trk.get_value()
            p = counter_pt(tv)
            bead = Sphere(radius=0.135, color=C_GOLD, resolution=(20, 14)).move_to(p)
            bead.deactivate_depth_test()
            o = axes.c2p(0, 0, 0)
            ex = (axes.c2p(1, 0, 0) - o)
            ey = (axes.c2p(0, 1, 0) - o)
            ez = (axes.c2p(0, 0, 1) - o)
            if tv < 0:
                # Osculating plane is the xy-plane; binormal is +z!
                patch = _plane_patch(p, 0.85 * ex, 0.85 * ey, color=C_GOLD, fill_opacity=0.28)
                b_vec = arrow_3d_gl(p, p + 1.25 * ez, color=C_PURPLE, shaft_radius=0.04, tip_radius=0.10, tip_height=0.25, buff=0.12)
            else:
                # Osculating plane snaps 90° to the xz-plane; binormal snaps to -y!
                patch = _plane_patch(p, 0.85 * ex, 0.85 * ez, color=C_GOLD, fill_opacity=0.28)
                b_vec = arrow_3d_gl(p, p - 1.25 * ey, color=C_PURPLE, shaft_radius=0.04, tip_radius=0.10, tip_height=0.25, buff=0.12)
            b_vec.deactivate_depth_test()
            return Group(patch, bead, b_vec)

        rider = always_redraw(make_rider)
        self.add(rider)

        new_cap = make_caption_gl(r"粒子沿蓝色段驶向原点：金色密切平面水平躺在 $xy$ 面内，紫色法向 $\mathbf{b}$ 竖直向上……")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(t_trk.animate.set_value(-0.08), run_time=2.5, rate_func=smooth)
        self.wait(0.6)

        new_cap = make_caption_gl(r"一跨过 $\kappa(0) = 0$ 的原点，密切平面瞬间跳变 $90^\circ$ 竖进 $xz$ 面！这就是为何必须要求 $\kappa(s) > 0$")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(t_trk.animate.set_value(0.12), run_time=0.4)
        self.play(
            t_trk.animate.set_value(2.1),
            self.frame.animate.increment_theta(22 * np.pi / 180),
            run_time=2.8,
            rate_func=smooth,
        )
        self.wait(1.0)

        self.play(
            FadeOut(Group(axes, xy_plane, xz_plane, left_branch, mid_seg, right_branch, orig_alert, rider)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(cap),
            run_time=0.8,
        )


# ===========================================================================
# Act 10: 曲线论基本定理 3D 视觉高潮 — 刚体运动（平移 + 旋转）完美重合！
# ===========================================================================
class Act10RigidMotionUniquenessGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.4, 3.4, 1.0),
            y_range=(-3.4, 3.4, 1.0),
            z_range=(-2.6, 2.6, 1.0),
            width=6.0,
            height=6.0,
            depth=4.6,
        ).shift(RIGHT * 0.95 + UP * 0.18)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-38, 64, 0, center=axes.get_center() + LEFT * 0.55, height=8.2)

        header = make_header_gl("十一、3D 视觉印证：刚体运动下的唯一性")
        cap = make_caption_gl(r"空间中两条拥有相同 $\kappa(s)$ 与 $\tau(s)$ 的曲线（青色与金色）：形状完全相同，只差一次刚体运动！")

        c_inner = VGroup(
            zh_gl("刚体运动 = 平移 + 正交旋转", font_size=20, color=C_GOLD, weight="BOLD"),
            tex_gl(r"\bar{\alpha}(s) = R\,\alpha(s) + v_0", font_size=26, color=C_BLUE_LIGHT),
            tex_gl(r"R \in SO(3),\quad \det R = +1", font_size=24, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(c_inner, border_color=C_GOLD, pad_x=0.26, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        # Build a distinctive variable-curvature 3D curve segment (t in [0, 3.6])
        def base_curve_data(u: float) -> np.ndarray:
            r = 1.15 + 0.18 * u
            return np.array([r * np.cos(u) - 1.0, r * np.sin(u) - 0.3, 0.42 * u - 0.8])

        def curve_pts(R_mat: np.ndarray, shift_vec: np.ndarray, col: str) -> Group:
            crv = ParametricCurve(
                lambda u: axes.c2p(*(R_mat @ base_curve_data(u) + shift_vec)),
                t_range=(0.0, 3.6, 0.05),
                color=col,
                stroke_width=5.0,
            )
            # Initial point & initial orthonormal triad at u = 0
            p0_d = base_curve_data(0.0)
            p1_d = base_curve_data(0.01)
            p2_d = base_curve_data(0.02)
            v1 = p1_d - p0_d
            v2 = (p2_d - p1_d) - (p1_d - p0_d)
            t0 = v1 / np.linalg.norm(v1)
            n0 = v2 - np.dot(v2, t0) * t0
            n0 /= np.linalg.norm(n0)
            b0 = np.cross(t0, n0)

            p0 = axes.c2p(*(R_mat @ p0_d + shift_vec))
            o = axes.c2p(0, 0, 0)
            L = 1.1
            T = axes.c2p(*(R_mat @ t0)) - o
            N = axes.c2p(*(R_mat @ n0)) - o
            B = axes.c2p(*(R_mat @ b0)) - o
            T = L * T / np.linalg.norm(T)
            N = L * N / np.linalg.norm(N)
            B = L * B / np.linalg.norm(B)

            dot = Sphere(radius=0.12, color=col, resolution=(18, 12)).move_to(p0)
            dot.deactivate_depth_test()
            ta = arrow_3d_gl(p0, p0 + T, color=C_RED, shaft_radius=0.032, tip_radius=0.08, tip_height=0.22, buff=0.10)
            na = arrow_3d_gl(p0, p0 + N, color=C_GREEN, shaft_radius=0.032, tip_radius=0.08, tip_height=0.22, buff=0.10)
            ba = arrow_3d_gl(p0, p0 + B, color=C_PURPLE, shaft_radius=0.032, tip_radius=0.08, tip_height=0.22, buff=0.10)
            for m in (ta, na, ba):
                m.deactivate_depth_test()
            return Group(crv, dot, ta, na, ba)

        # Target curve alpha (cyan) at identity pose
        target_grp = curve_pts(np.eye(3), np.zeros(3), C_BLUE)

        # Rodrigues rotation matrix around axis k by angle phi
        rot_axis = np.array([0.4, -0.5, 0.77])
        rot_axis /= np.linalg.norm(rot_axis)

        def rodrigues(phi: float) -> np.ndarray:
            K = np.array(
                [
                    [0, -rot_axis[2], rot_axis[1]],
                    [rot_axis[2], 0, -rot_axis[0]],
                    [-rot_axis[1], rot_axis[0], 0],
                ]
            )
            return np.eye(3) + np.sin(phi) * K + (1 - np.cos(phi)) * (K @ K)

        # Moving golden curve: starts rotated by 1.35 rad and shifted by (+1.6, +1.0, +0.9)
        phi_trk = ValueTracker(1.35)
        trans_trk = ValueTracker(1.0)  # 1.0 = shifted away, 0.0 = start points aligned!
        p0_base = base_curve_data(0.0)
        init_offset = np.array([1.75, 0.95, 0.95])

        def make_moving_curve():
            R = rodrigues(phi_trk.get_value())
            # Keep start point anchored to p0_base when trans_trk = 0!
            p0_rot = R @ p0_base
            shift_vec = (p0_base - p0_rot) + trans_trk.get_value() * init_offset
            return curve_pts(R, shift_vec, C_GOLD)

        moving_grp = always_redraw(make_moving_curve)

        self.play(FadeIn(header), FadeIn(card1), FadeIn(cap), ShowCreation(axes), FadeIn(target_grp), run_time=1.3)
        self.add(moving_grp)
        self.wait(1.0)

        # Step 1: Translate until starting points meet!
        new_cap = make_caption_gl(r"第一步：平移金色曲线，使两条曲线的起点 $\alpha(s_0)$ 重合……")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(trans_trk.animate.set_value(0.0), run_time=2.2, rate_func=smooth)
        self.wait(0.7)

        # Step 2: Rotate around start point until initial Frenet frames coincide -> ENTIRE curves snap together!
        new_cap = make_caption_gl(r"第二步：绕起点旋转对齐初始标架 $\{\mathbf{t}, \mathbf{n}, \mathbf{b}\}$——整条曲线瞬间丝毫不差地完全重合！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(
            phi_trk.animate.set_value(0.0),
            self.frame.animate.increment_theta(22 * np.pi / 180),
            run_time=2.8,
            rate_func=smooth,
        )
        self.wait(1.4)

        self.play(
            FadeOut(Group(axes, target_grp, moving_grp)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(cap),
            run_time=0.8,
        )
