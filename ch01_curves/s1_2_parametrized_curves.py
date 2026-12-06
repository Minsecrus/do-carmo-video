"""
do Carmo《曲线与曲面的微分几何》 §1-2 参数化曲线 (Parametrized Curves)
3Blue1Brown 风格 Manim 讲解视频脚本（6 个独立幕，便于单独预览和无缝拼接）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
    Arrow3D,
    Axes,
    Circle,
    Create,
    CurvedArrow,
    DEGREES,
    DOWN,
    DashedLine,
    DecimalNumber,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LEFT,
    Line,
    MathTex,
    NumberLine,
    NumberPlane,
    ORIGIN,
    ParametricFunction,
    RIGHT,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Surface,
    ThreeDAxes,
    ThreeDScene,
    Transform,
    UL,
    UP,
    UR,
    VGroup,
    ValueTracker,
    WHITE,
    Write,
    always_redraw,
    config,
    linear,
    smooth,
)

# Allow running directly from workspace root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.style import (  # noqa: E402
    AXIS_COLOR,
    BG_COLOR,
    C_BLUE,
    C_BLUE_LIGHT,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PANEL_BG,
    C_PANEL_BORDER,
    C_PURPLE,
    C_RED,
    C_TEAL,
    glowing_dot,
    glowing_dot_3d,
    make_caption,
    make_header,
    make_info_card,
    rich_zh,
    zh,
)

config.background_color = BG_COLOR


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.45) -> VGroup:
    """Smoothly replace the bottom caption bar."""
    new_cap = make_caption(text)
    if current is None:
        scene.play(FadeIn(new_cap, shift=UP * 0.15), run_time=run_time)
    else:
        scene.play(
            FadeOut(current, shift=DOWN * 0.1),
            FadeIn(new_cap, shift=UP * 0.1),
            run_time=run_time,
        )
    return new_cap


# ===========================================================================
# Act 1: 开篇引入 (Title & Hook)
# ===========================================================================
class Act1Intro(Scene):
    def construct(self):
        # Subtle background coordinate plane
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={
                "stroke_color": "#1E293B",
                "stroke_width": 1.0,
                "stroke_opacity": 0.45,
            },
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.8)

        # Graceful glowing Lissajous-inspired curve dancing in background
        def curve_fn(t):
            return np.array([3.6 * np.sin(t), 1.55 * np.sin(2 * t) - 0.15, 0.0])

        def vel_fn(t):
            return np.array([3.6 * np.cos(t), 3.1 * np.cos(2 * t), 0.0])

        t_tracker = ValueTracker(0.0)
        bg_curve = ParametricFunction(
            curve_fn,
            t_range=[0, 2 * np.pi, 0.02],
            color=C_BLUE,
            stroke_width=3.5,
            stroke_opacity=0.35,
        )
        active_curve = always_redraw(
            lambda: ParametricFunction(
                curve_fn,
                t_range=[0, max(0.02, t_tracker.get_value()), 0.02],
                color=C_BLUE,
                stroke_width=5.0,
            )
        )
        dot = always_redraw(lambda: glowing_dot(curve_fn(t_tracker.get_value()), C_GOLD, 0.09))
        vel = always_redraw(
            lambda: Arrow(
                start=curve_fn(t_tracker.get_value()),
                end=curve_fn(t_tracker.get_value()) + 0.36 * vel_fn(t_tracker.get_value()),
                buff=0,
                color=C_RED,
                stroke_width=4,
                max_tip_length_to_length_ratio=0.22,
            )
        )

        self.add(active_curve, dot, vel)
        self.play(
            t_tracker.animate.set_value(2 * np.pi),
            run_time=4.0,
            rate_func=smooth,
        )
        self.play(
            FadeIn(bg_curve),
            FadeOut(active_curve),
            FadeOut(dot),
            FadeOut(vel),
            run_time=0.8,
        )

        # Title card overlay
        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-2 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("参数化曲线", font_size=68, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Parametrized Curves}", font_size=34, color=C_MUTED)
        divider = Line(LEFT * 3.2, RIGHT * 3.2, color=C_BLUE, stroke_width=2.0)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.28)
        title_group.move_to(UP * 0.45)

        hook = zh(
            "在微分几何里，曲线不只是一条静止的线——它更是一段运动的过程",
            font_size=26,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.55)

        # Soft backdrop behind title for crisp legibility
        title_backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=11.6,
            height=4.8,
            fill_color=BG_COLOR,
            fill_opacity=0.78,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(
            FadeIn(title_backdrop),
            FadeIn(series_tag, shift=DOWN * 0.15),
            Write(main_title),
            run_time=1.3,
        )
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.8)
        self.wait(0.5)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.9)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.9)


# ===========================================================================
# Act 2: 核心定义 — 从一维时间轴映射到空间 (Definition & Mapping)
# ===========================================================================
class Act2Definition(Scene):
    def construct(self):
        header = make_header("一、参数化曲线的定义")
        self.play(FadeIn(header), run_time=0.5)

        # Formal definition at top
        def_formula = MathTex(
            r"\alpha: I \to \mathbb{R}^3,",
            r"\quad \alpha(t) = \big(",
            r"x(t)", r",\, ", r"y(t)", r",\, ", r"z(t)",
            r"\big)",
            font_size=36,
        )
        def_formula[2].set_color(C_BLUE)
        def_formula[4].set_color(C_GREEN)
        def_formula[6].set_color(C_PURPLE)
        def_card = make_info_card(def_formula, border_color=C_BLUE, pad_x=0.38, pad_y=0.22)
        def_card.to_edge(UP, buff=0.92)

        cap = _swap_caption(
            self,
            None,
            r"参数化可微曲线是一个光滑映射 $\alpha$：把一维时间区间 $I$ 中的每个时刻 $t$ 映到空间中",
        )
        self.play(FadeIn(def_card, shift=DOWN * 0.15), run_time=0.9)
        self.wait(0.8)

        # Left panel: 1D open interval I = (a, b)
        interval_line = NumberLine(
            x_range=[-2, 2, 1],
            length=4.0,
            color=AXIS_COLOR,
            include_numbers=False,
            include_tip=True,
            tip_width=0.18,
            tip_height=0.18,
        ).move_to(LEFT * 4.35 + DOWN * 0.35)

        active_seg = Line(
            interval_line.n2p(-1.5),
            interval_line.n2p(1.5),
            color=C_GOLD,
            stroke_width=5.5,
        )
        open_a = Dot(interval_line.n2p(-1.5), radius=0.08, color=BG_COLOR, stroke_color=C_GOLD, stroke_width=2.5)
        open_b = Dot(interval_line.n2p(1.5), radius=0.08, color=BG_COLOR, stroke_color=C_GOLD, stroke_width=2.5)
        lbl_a = MathTex("a", font_size=26, color=C_GOLD).next_to(open_a, DOWN, buff=0.2)
        lbl_b = MathTex("b", font_size=26, color=C_GOLD).next_to(open_b, DOWN, buff=0.2)
        lbl_I = VGroup(
            zh("参数区间（时间轴）", font_size=22, color=C_MUTED),
            MathTex(r"I = (a, b) \subset \mathbb{R}", font_size=28, color=C_GOLD),
        ).arrange(DOWN, buff=0.12).next_to(interval_line, UP, buff=0.55)

        # Center mapping arrow
        map_arrow = CurvedArrow(
            LEFT * 2.0 + UP * 0.15,
            RIGHT * 0.15 + UP * 0.15,
            angle=-0.42,
            color=C_PURPLE,
            stroke_width=4.0,
        )
        map_lbl = MathTex(r"\alpha", font_size=40, color=C_PURPLE).next_to(map_arrow, UP, buff=0.12)

        # Right panel: 2D plane representation (cleaner to read coordinates x(t), y(t))
        axes = Axes(
            x_range=[-3.2, 3.2, 1],
            y_range=[-2.2, 2.2, 1],
            x_length=5.4,
            y_length=3.45,
            axis_config={"color": AXIS_COLOR, "stroke_width": 2.0, "tip_width": 0.16, "tip_height": 0.16},
        ).move_to(RIGHT * 3.35 + DOWN * 0.52)
        x_ax_lbl = MathTex("x", font_size=26, color=C_BLUE).next_to(axes.x_axis.get_end(), RIGHT, buff=0.12)
        y_ax_lbl = MathTex("y", font_size=26, color=C_GREEN).next_to(axes.y_axis.get_end(), RIGHT, buff=0.16)
        space_lbl = zh("目标空间（以二维平面为例）", font_size=22, color=C_MUTED).next_to(axes, UP, buff=0.22)

        self.play(
            Create(interval_line),
            Create(active_seg),
            FadeIn(open_a, open_b, lbl_a, lbl_b, lbl_I),
            run_time=1.0,
        )
        self.play(
            Create(map_arrow),
            Write(map_lbl),
            Create(axes),
            FadeIn(x_ax_lbl, y_ax_lbl, space_lbl),
            run_time=1.0,
        )

        # Smooth curve in axes coordinates: x(t) = 1.65*t, y(t) = 1.25*sin(1.4*t) + 0.2*t^2 - 0.3
        def xy(t: float) -> tuple[float, float]:
            return (1.65 * t, 1.15 * np.sin(1.6 * t) + 0.18 * t)

        def dxy(t: float) -> tuple[float, float]:
            return (1.65, 1.15 * 1.6 * np.cos(1.6 * t) + 0.18)

        t_val = ValueTracker(-1.45)

        t_dot = always_redraw(lambda: glowing_dot(interval_line.n2p(t_val.get_value()), C_GOLD, 0.08))
        t_lbl_static = MathTex("t =", font_size=26, color=C_GOLD)
        t_num = DecimalNumber(t_val.get_value(), num_decimal_places=2, include_sign=True, font_size=26, color=C_GOLD)
        t_num.add_updater(lambda d: d.set_value(t_val.get_value()))
        t_readout = VGroup(t_lbl_static, t_num).arrange(RIGHT, buff=0.12).next_to(interval_line, DOWN, buff=0.72)

        # Glowing trajectory traced so far
        trace_curve = always_redraw(
            lambda: axes.plot_parametric_curve(
                lambda u: np.array([xy(u)[0], xy(u)[1], 0.0]),
                t_range=[-1.45, max(-1.44, t_val.get_value()), 0.02],
                color=C_BLUE,
                stroke_width=4.8,
            )
        )
        p_dot = always_redraw(lambda: glowing_dot(axes.c2p(*xy(t_val.get_value())), C_GOLD, 0.085))

        # Projection dashed lines to x and y axes
        proj_x = always_redraw(
            lambda: DashedLine(
                axes.c2p(*xy(t_val.get_value())),
                axes.c2p(xy(t_val.get_value())[0], 0),
                color=C_BLUE,
                stroke_width=1.8,
                stroke_opacity=0.65,
            )
        )
        proj_y = always_redraw(
            lambda: DashedLine(
                axes.c2p(*xy(t_val.get_value())),
                axes.c2p(0, xy(t_val.get_value())[1]),
                color=C_GREEN,
                stroke_width=1.8,
                stroke_opacity=0.65,
            )
        )

        # Tangent / velocity vector attached to moving particle
        def make_vel_arrow():
            t = t_val.get_value()
            x0, y0 = xy(t)
            vx, vy = dxy(t)
            start = axes.c2p(x0, y0)
            end = axes.c2p(x0 + 0.42 * vx, y0 + 0.42 * vy)
            return Arrow(
                start=start,
                end=end,
                buff=0,
                color=C_RED,
                stroke_width=4.2,
                max_tip_length_to_length_ratio=0.22,
            )

        vel_arrow = always_redraw(make_vel_arrow)
        vel_tag = always_redraw(
            lambda: MathTex(r"\alpha'(t)", font_size=26, color=C_RED).next_to(
                vel_arrow.get_end(), UR, buff=0.14
            )
        )

        self.add(trace_curve, proj_x, proj_y, t_dot, t_readout, p_dot)
        cap = _swap_caption(
            self,
            cap,
            r"随着 $t$ 沿区间滑动，点 $\alpha(t)$ 在空间中移动；它留下的几何路径称为曲线的「轨迹」(Trace)",
        )
        self.play(t_val.animate.set_value(1.45), run_time=4.8, rate_func=smooth)
        self.wait(0.6)

        # Now highlight the velocity / tangent vector!
        self.play(t_val.animate.set_value(-0.9), run_time=0.8)
        self.play(FadeIn(vel_arrow, vel_tag), run_time=0.6)
        cap = _swap_caption(
            self,
            cap,
            r"导数 $\alpha'(t) = (x'(t), y'(t), z'(t))$ 就是此刻的「速度向量 / 切向量」，指向瞬时运动方向",
        )
        self.play(t_val.animate.set_value(1.25), run_time=4.5, rate_func=smooth)
        self.wait(0.6)

        # Subtle distinction callout on left bottom
        distinction = VGroup(
            VGroup(
                rich_zh(r"参数化曲线 $\alpha$：", font_size=20, color=C_PURPLE, weight="BOLD"),
                zh("映射本身（含速度与时刻）", font_size=20, color=WHITE),
            ).arrange(RIGHT, buff=0.08),
            VGroup(
                rich_zh(r"轨迹 $\alpha(I)$：", font_size=20, color=C_BLUE, weight="BOLD"),
                zh("点集本身（静止的形状）", font_size=20, color=WHITE),
            ).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        dist_card = make_info_card(distinction, border_color=C_PURPLE, pad_x=0.28, pad_y=0.18)
        dist_card.move_to(LEFT * 3.85 + DOWN * 2.18)

        self.play(FadeIn(dist_card, shift=UP * 0.15), run_time=0.8)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.8)


# ===========================================================================
# Act 3: 经典例子 1 — 空间螺旋线 (do Carmo Example 1: Helix in 3D)
# ===========================================================================
class Act3Helix3D(ThreeDScene):
    def construct(self):
        # Start top-down so projection looks like a pure circle
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        header = make_header("二、经典例子：空间螺旋线（do Carmo 例 1）")
        formula = MathTex(
            r"\alpha(t) = \big(a\cos t,\; a\sin t,\; b t\big)",
            font_size=34,
            color=C_BLUE_LIGHT,
        )
        formula_card = make_info_card(formula, border_color=C_BLUE, pad_x=0.3, pad_y=0.18)
        formula_card.to_corner(UL, buff=0.32)

        self.add_fixed_in_frame_mobjects(header, formula_card)

        cap = make_caption("来看 do Carmo 书中的第一个经典例子：空间螺旋线 α(t) = (a cos t, a sin t, bt)")
        self.add_fixed_in_frame_mobjects(cap)

        # 3D Axes (compact & raised slightly so top-down view stays clear of caption)
        axes = ThreeDAxes(
            x_range=[-2.8, 2.8, 1],
            y_range=[-2.8, 2.8, 1],
            z_range=[-2.6, 2.6, 1],
            x_length=5.1,
            y_length=5.1,
            z_length=4.7,
            axis_config={"color": AXIS_COLOR, "stroke_width": 2.0},
        ).shift(RIGHT * 0.75 + UP * 0.18)
        x_lbl = MathTex("x", font_size=26, color=C_MUTED).move_to(axes.c2p(3.05, 0, 0))
        y_lbl = MathTex("y", font_size=26, color=C_MUTED).move_to(axes.c2p(0, 3.05, 0))
        z_lbl = MathTex("z", font_size=28, color=C_BLUE_LIGHT).move_to(axes.c2p(0, 0, 2.95))
        ax_labels = VGroup(x_lbl, y_lbl, z_lbl)

        a = 1.6
        b = 0.24
        t_min, t_max = -2.2 * np.pi, 2.2 * np.pi

        def helix_pt(t: float) -> np.ndarray:
            return axes.c2p(a * np.cos(t), a * np.sin(t), b * t)

        def shadow_pt(t: float) -> np.ndarray:
            return axes.c2p(a * np.cos(t), a * np.sin(t), 0.0)

        def helix_vel(t: float) -> np.ndarray:
            # Scaled tangent vector in world coordinates so direction & z-angle read clearly
            scale = 1.05
            p0 = helix_pt(t)
            p1 = axes.c2p(
                a * np.cos(t) - scale * a * np.sin(t),
                a * np.sin(t) + scale * a * np.cos(t),
                b * t + scale * b,
            )
            return p1 - p0

        # Base circle on xy-plane
        base_circle = ParametricFunction(
            lambda u: shadow_pt(u),
            t_range=[0, 2 * np.pi, 0.03],
            color=C_TEAL,
            stroke_width=3.0,
            stroke_opacity=0.65,
        )

        # Translucent cylinder x^2 + y^2 = a^2
        cylinder = Surface(
            lambda u, v: axes.c2p(a * np.cos(u), a * np.sin(u), v),
            u_range=[0, 2 * np.pi],
            v_range=[b * t_min, b * t_max],
            resolution=(16, 4),
            fill_color=C_TEAL,
            fill_opacity=0.14,
            stroke_color=C_TEAL,
            stroke_width=0.4,
            stroke_opacity=0.22,
        )

        full_helix = ParametricFunction(
            helix_pt,
            t_range=[t_min, t_max, 0.03],
            color=C_BLUE,
            stroke_width=4.5,
        )

        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)
        self.play(Create(axes), Create(base_circle), run_time=1.3)
        self.wait(0.4)

        # Update caption for top-down intuition
        self.remove_fixed_in_frame_mobjects(cap)
        self.remove(cap)
        cap = make_caption("从正上方俯视 xy 平面，它在圆柱底面上做标准的匀速圆周运动")
        self.add_fixed_in_frame_mobjects(cap)

        # Draw helix while still top-down (appears as circle!)
        self.play(Create(full_helix), run_time=1.8)
        self.wait(0.6)

        # Now tilt camera smoothly into 3D!
        self.remove_fixed_in_frame_mobjects(cap)
        self.remove(cap)
        cap = make_caption("切换至三维视角：随着 z(t) = bt 匀速上升，轨迹盘旋在圆柱 x² + y² = a² 表面")
        self.add_fixed_in_frame_mobjects(cap)

        self.move_camera(phi=68 * DEGREES, theta=-48 * DEGREES, run_time=2.4)
        self.play(FadeIn(cylinder), run_time=1.0)

        # Animate particle + shadow + drop line + 3D tangent vector (use move_to updaters for fast 3D)
        t_trk = ValueTracker(-1.8 * np.pi)

        p3d = glowing_dot_3d(helix_pt(t_trk.get_value()), C_GOLD, 0.12)
        p3d.add_updater(lambda m: m.move_to(helix_pt(t_trk.get_value())))
        s3d = glowing_dot_3d(shadow_pt(t_trk.get_value()), C_TEAL, 0.07)
        s3d.add_updater(lambda m: m.move_to(shadow_pt(t_trk.get_value())))
        drop_line = always_redraw(
            lambda: DashedLine(
                helix_pt(t_trk.get_value()),
                shadow_pt(t_trk.get_value()),
                color=C_TEAL,
                stroke_width=2.0,
                stroke_opacity=0.75,
            )
        )
        vel_3d = always_redraw(
            lambda: Arrow3D(
                start=helix_pt(t_trk.get_value()),
                end=helix_pt(t_trk.get_value()) + helix_vel(t_trk.get_value()),
                color=C_RED,
                thickness=0.032,
                height=0.28,
                base_radius=0.088,
                resolution=6,
            )
        )

        # Derivative & constant speed card on bottom-left (fixed in frame)
        vel_formula = VGroup(
            MathTex(r"\alpha'(t) = (-a\sin t,\; a\cos t,\; b)", font_size=26, color=C_RED),
            MathTex(r"\|\alpha'(t)\| = \sqrt{a^2 + b^2} = \text{const}", font_size=26, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        vel_card = make_info_card(vel_formula, border_color=C_RED, pad_x=0.26, pad_y=0.18)
        vel_card.next_to(formula_card, DOWN, aligned_edge=LEFT, buff=0.2)

        self.add(p3d, s3d, drop_line, vel_3d)
        self.add_fixed_in_frame_mobjects(vel_card)

        self.remove_fixed_in_frame_mobjects(cap)
        self.remove(cap)
        cap = make_caption("红色切向量 α'(t) 速率恒为 √(a² + b²)，且始终与 z 轴保持恒定夹角")
        self.add_fixed_in_frame_mobjects(cap)

        self.begin_ambient_camera_rotation(rate=0.18)
        self.play(t_trk.animate.set_value(1.8 * np.pi), run_time=6.5, rate_func=linear)
        self.wait(1.0)
        self.stop_ambient_camera_rotation()

        self.remove_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)
        self.play(
            FadeOut(axes, x_lbl, y_lbl, z_lbl, base_circle, cylinder, full_helix, p3d, s3d, drop_line, vel_3d),
            run_time=0.8,
        )
        self.remove_fixed_in_frame_mobjects(header, formula_card, vel_card, cap)
        self.play(FadeOut(header, formula_card, vel_card, cap), run_time=0.5)


# ===========================================================================
# Act 4: 辨析 — 同一条轨迹，不同的参数化 (Same Trace, Different Parametrizations)
# ===========================================================================
class Act4SameTraceDiffSpeed(Scene):
    def construct(self):
        header = make_header("三、核心辨析：轨迹相同 ≠ 同一条参数化曲线")
        self.play(FadeIn(header), run_time=0.5)

        cap = _swap_caption(
            self,
            None,
            "下面三条参数化曲线画出的轨迹都是同一个单位圆——仔细观察它们的运动方式与速度向量！",
        )

        # Shared time slider bar near top
        t_min, t_max = -1.45, 1.45
        t_trk = ValueTracker(t_min)

        time_bar = NumberLine(
            x_range=[-1.5, 1.5, 0.5],
            length=6.0,
            color=AXIS_COLOR,
            include_numbers=True,
            font_size=20,
            decimal_number_config={"num_decimal_places": 1},
        ).to_edge(UP, buff=1.08)
        time_label = MathTex("t", font_size=28, color=C_GOLD).next_to(time_bar, LEFT, buff=0.25)
        time_dot = always_redraw(lambda: glowing_dot(time_bar.n2p(t_trk.get_value()), C_GOLD, 0.075))
        time_zero_mark = rich_zh(r"注意 $t = 0$", font_size=18, color=C_RED).next_to(time_bar.n2p(0), UP, buff=0.14)

        self.play(Create(time_bar), FadeIn(time_label, time_dot, time_zero_mark), run_time=0.8)

        # Three circles side by side
        centers = [LEFT * 4.3, ORIGIN, RIGHT * 4.3]
        R = 1.25
        specs = [
            ("匀速运动", r"\alpha_1(t) = (\cos t,\; \sin t)", C_BLUE, lambda t: t, lambda t: 1.0),
            ("两倍速运动", r"\alpha_2(t) = (\cos 2t,\; \sin 2t)", C_GREEN, lambda t: 2 * t, lambda t: 2.0),
            (r"在 $t = 0$ 处刹停", r"\alpha_3(t) = (\cos t^3,\; \sin t^3)", C_RED, lambda t: t**3, lambda t: 3 * t**2),
        ]

        static_objs = VGroup()
        dynamic_objs = []

        for center, (title_str, tex_str, col, theta_fn, dtheta_fn) in zip(centers, specs):
            c_pos = center + DOWN * 0.48
            circ = Circle(radius=R, color=col, stroke_width=3.2, stroke_opacity=0.65).move_to(c_pos)
            # Subtle crosshair
            h_line = Line(c_pos + LEFT * (R + 0.18), c_pos + RIGHT * (R + 0.18), color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.22)
            v_line = Line(c_pos + DOWN * (R + 0.18), c_pos + UP * (R + 0.18), color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.22)

            lbl_top = (rich_zh(title_str, font_size=22, color=col, weight="BOLD") if "$" in title_str else zh(title_str, font_size=22, color=col, weight="BOLD")).next_to(circ, UP, buff=0.26)
            lbl_bot = MathTex(tex_str, font_size=24, color=WHITE).next_to(circ, DOWN, buff=0.26)

            static_objs.add(h_line, v_line, circ, lbl_top, lbl_bot)

            def make_dot_and_arrow(c_pos=c_pos, col=col, theta_fn=theta_fn, dtheta_fn=dtheta_fn):
                t = t_trk.get_value()
                th = theta_fn(t)
                spd = dtheta_fn(t)
                pt = c_pos + R * np.array([np.cos(th), np.sin(th), 0.0])
                tangent = np.array([-np.sin(th), np.cos(th), 0.0])
                arrow_len = min(1.35, 0.45 * spd)
                grp = VGroup()
                if arrow_len > 0.06:
                    arr = Arrow(
                        start=pt,
                        end=pt + arrow_len * tangent,
                        buff=0,
                        color=C_GOLD if col != C_GOLD else WHITE,
                        stroke_width=4.0,
                        max_tip_length_to_length_ratio=0.26,
                    )
                    grp.add(arr)
                grp.add(glowing_dot(pt, col, 0.085))
                return grp

            spd_prefix = MathTex(r"\|\alpha'\| =", font_size=22, color=col)
            spd_num = DecimalNumber(abs(dtheta_fn(t_trk.get_value())), num_decimal_places=2, font_size=22, color=col)
            spd_num.add_updater(lambda d, fn=dtheta_fn: d.set_value(abs(fn(t_trk.get_value()))))
            spd_grp = VGroup(spd_prefix, spd_num).arrange(RIGHT, buff=0.08).move_to(c_pos)
            spd_pill = RoundedRectangle(
                corner_radius=0.1,
                width=spd_grp.width + 0.30,
                height=spd_grp.height + 0.16,
                fill_color=BG_COLOR,
                fill_opacity=0.80,
                stroke_width=0,
            ).move_to(c_pos)

            dynamic_objs.append(always_redraw(make_dot_and_arrow))
            dynamic_objs.append(VGroup(spd_pill, spd_grp))

        self.play(FadeIn(static_objs), run_time=1.0)
        self.add(*dynamic_objs)
        self.wait(0.4)

        # Run from t_min to 0.0
        self.play(t_trk.animate.set_value(0.0), run_time=3.2, rate_func=linear)

        # Pause dramatically at t = 0 to highlight alpha_3'(0) = 0!
        stop_ring = Circle(radius=0.28, color=C_RED, stroke_width=4.0).move_to(
            centers[2] + DOWN * 0.48 + RIGHT * R
        )
        stop_note = MathTex(r"\alpha_3'(0) = \mathbf{0}", font_size=26, color=C_RED).next_to(
            stop_ring, UP + RIGHT * 0.1, buff=0.14
        )
        cap = _swap_caption(
            self,
            cap,
            r"在 $t = 0$ 这一瞬间，右侧粒子的速度完全降为零——尽管它仍在光滑的单位圆上！",
        )
        self.play(Create(stop_ring), FadeIn(stop_note, scale=1.15), run_time=0.7)
        self.play(Indicate(stop_ring, color=C_GOLD, scale_factor=1.25), run_time=0.8)
        self.wait(1.0)
        self.play(FadeOut(stop_ring, stop_note), run_time=0.4)

        # Continue to t_max
        self.play(t_trk.animate.set_value(t_max), run_time=3.2, rate_func=linear)

        cap = _swap_caption(
            self,
            cap,
            r"结论：同一几何轨迹可以对应无数种参数化；$\alpha'(t) = \mathbf{0}$ 这种「停顿点」会带来意想不到的后果……",
        )
        self.wait(2.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)


# ===========================================================================
# Act 5: 奇点、尖点与自交 (do Carmo Examples 2 & 3)
# ===========================================================================
class Act5CuspsAndSelfIntersection(Scene):
    def construct(self):
        header = make_header("四、当速度归零：尖点与自交（do Carmo 例 2 & 例 3）")
        self.play(FadeIn(header), run_time=0.5)

        # ---------- Part A: Cusp alpha(t) = (t^3, t^2) ----------
        cusp_formula = MathTex(
            r"\alpha(t) = (t^3,\; t^2), \qquad \alpha'(t) = (3t^2,\; 2t)",
            font_size=32,
        )
        cusp_formula.set_color_by_tex("3t^2", C_RED)
        cusp_card = make_info_card(cusp_formula, border_color=C_BLUE, pad_x=0.35, pad_y=0.18)
        cusp_card.to_edge(UP, buff=0.92)

        cap = _swap_caption(
            self,
            None,
            r"看一个神奇的例子：$x(t) = t^3$ 和 $y(t) = t^2$ 都是处处光滑的多项式，没有任何尖角",
        )
        self.play(FadeIn(cusp_card, shift=DOWN * 0.12), run_time=0.8)

        # Left side: two small clean graphs for x(t) = t^3 and y(t) = t^2
        ax_x = Axes(
            x_range=[-1.5, 1.5, 1],
            y_range=[-2.8, 2.8, 2],
            x_length=3.3,
            y_length=1.85,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.6, "tip_width": 0.13, "tip_height": 0.13},
        ).move_to(LEFT * 4.35 + UP * 0.72)
        graph_x = ax_x.plot(lambda u: u**3, x_range=[-1.38, 1.38], color=C_BLUE, stroke_width=3.2)
        lbl_gx = MathTex("x(t) = t^3", font_size=24, color=C_BLUE).next_to(ax_x, UP, buff=0.1)

        ax_y = Axes(
            x_range=[-1.5, 1.5, 1],
            y_range=[-0.4, 2.3, 1],
            x_length=3.3,
            y_length=1.85,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.6, "tip_width": 0.13, "tip_height": 0.13},
        ).move_to(LEFT * 4.35 + DOWN * 1.62)
        graph_y = ax_y.plot(lambda u: u**2, x_range=[-1.38, 1.38], color=C_GREEN, stroke_width=3.2)
        lbl_gy = MathTex("y(t) = t^2", font_size=24, color=C_GREEN).next_to(ax_y, UP, buff=0.1)

        # Right side: xy-plane showing the cusp!
        ax_xy = Axes(
            x_range=[-2.8, 2.8, 1],
            y_range=[-0.4, 2.3, 1],
            x_length=6.6,
            y_length=4.1,
            axis_config={"color": AXIS_COLOR, "stroke_width": 2.0, "tip_width": 0.16, "tip_height": 0.16},
        ).move_to(RIGHT * 2.15 + DOWN * 0.42)
        xy_lbl_x = MathTex("x", font_size=24, color=C_BLUE).next_to(ax_xy.x_axis.get_end(), RIGHT, buff=0.1)
        xy_lbl_y = MathTex("y", font_size=24, color=C_GREEN).next_to(ax_xy.y_axis.get_end(), UP, buff=0.1)

        self.play(
            Create(ax_x), Create(graph_x), FadeIn(lbl_gx),
            Create(ax_y), Create(graph_y), FadeIn(lbl_gy),
            Create(ax_xy), FadeIn(xy_lbl_x, xy_lbl_y),
            run_time=1.3,
        )

        # Animated tracing of cusp
        t_trk = ValueTracker(-1.32)

        dot_gx = always_redraw(lambda: Dot(ax_x.c2p(t_trk.get_value(), t_trk.get_value() ** 3), radius=0.065, color=C_GOLD))
        dot_gy = always_redraw(lambda: Dot(ax_y.c2p(t_trk.get_value(), t_trk.get_value() ** 2), radius=0.065, color=C_GOLD))

        cusp_trace = always_redraw(
            lambda: ax_xy.plot_parametric_curve(
                lambda u: np.array([u**3, u**2, 0.0]),
                t_range=[-1.32, max(-1.31, t_trk.get_value()), 0.015],
                color=C_BLUE,
                stroke_width=4.8,
            )
        )
        dot_xy = always_redraw(
            lambda: glowing_dot(ax_xy.c2p(t_trk.get_value() ** 3, t_trk.get_value() ** 2), C_GOLD, 0.09)
        )

        def make_cusp_vel():
            t = t_trk.get_value()
            vx, vy = 3 * t**2, 2 * t
            start = ax_xy.c2p(t**3, t**2)
            end = ax_xy.c2p(t**3 + 0.28 * vx, t**2 + 0.28 * vy)
            if np.linalg.norm(end - start) < 0.08:
                return VGroup()
            return Arrow(
                start=start,
                end=end,
                buff=0,
                color=C_RED,
                stroke_width=4.2,
                max_tip_length_to_length_ratio=0.22,
            )

        cusp_vel = always_redraw(make_cusp_vel)
        c_t_lbl = MathTex("t =", font_size=24, color=C_GOLD)
        c_t_num = DecimalNumber(t_trk.get_value(), num_decimal_places=2, include_sign=True, font_size=24, color=C_GOLD)
        c_t_num.add_updater(lambda d: d.set_value(t_trk.get_value()))
        c_s_lbl = MathTex(r",\quad \|\alpha'(t)\| =", font_size=24, color=C_GOLD)
        c_s_num = DecimalNumber(
            np.hypot(3 * t_trk.get_value() ** 2, 2 * t_trk.get_value()),
            num_decimal_places=2,
            font_size=24,
            color=C_GOLD,
        )
        c_s_num.add_updater(
            lambda d: d.set_value(np.hypot(3 * t_trk.get_value() ** 2, 2 * t_trk.get_value())).set_color(
                C_RED if abs(t_trk.get_value()) < 0.12 else C_GOLD
            )
        )
        speed_badge = (
            VGroup(c_t_lbl, c_t_num, c_s_lbl, c_s_num)
            .arrange(RIGHT, buff=0.08)
            .to_corner(UR, buff=0.4)
            .shift(DOWN * 1.38 + LEFT * 0.15)
        )

        self.add(cusp_trace, dot_gx, dot_gy, cusp_vel, dot_xy, speed_badge)
        cap = _swap_caption(
            self,
            cap,
            "但合成到平面上后：粒子冲向原点时不断减速，速度向量越来越短……",
        )
        self.play(t_trk.animate.set_value(0.0), run_time=3.4, rate_func=smooth)

        # Dramatic freeze at origin (cusp!) — place callout cleanly below x-axis
        cusp_ring = Circle(radius=0.32, color=C_RED, stroke_width=4.2).move_to(ax_xy.c2p(0, 0))
        cusp_tag = VGroup(
            zh("尖点 (Cusp)", font_size=22, color=C_RED, weight="BOLD"),
            MathTex(r"\alpha'(0) = (0, 0)", font_size=24, color=C_RED),
        ).arrange(DOWN, buff=0.06).next_to(cusp_ring, DOWN, buff=0.14)

        cap = _swap_caption(
            self,
            cap,
            r"在 $t = 0$ 处速度归零，粒子彻底刹停后猛然掉头——于是画出了一个锋利的「尖点」！",
        )
        self.play(Create(cusp_ring), FadeIn(cusp_tag), run_time=0.7)
        self.play(Indicate(cusp_ring, color=C_GOLD, scale_factor=1.3), run_time=0.8)
        self.wait(0.8)

        # Shoot out the right branch
        self.play(t_trk.animate.set_value(1.32), run_time=3.2, rate_func=smooth)
        self.wait(1.2)

        # Clear Part A cleanly
        part_a_objs = [
            cusp_card, ax_x, graph_x, lbl_gx, ax_y, graph_y, lbl_gy,
            ax_xy, xy_lbl_x, xy_lbl_y, cusp_trace, dot_gx, dot_gy,
            cusp_vel, dot_xy, speed_badge, cusp_ring, cusp_tag,
        ]
        self.play(FadeOut(*part_a_objs), run_time=0.7)

        # ---------- Part B: Self-Intersection alpha(t) = (t^3 - 4t, t^2 - 4) ----------
        loop_formula = MathTex(
            r"\alpha(t) = (t^3 - 4t,\; t^2 - 4), \qquad \alpha'(t) = (3t^2 - 4,\; 2t)",
            font_size=32,
            color=C_BLUE_LIGHT,
        )
        loop_card = make_info_card(loop_formula, border_color=C_TEAL, pad_x=0.35, pad_y=0.18)
        loop_card.to_edge(UP, buff=0.92)

        ax_loop = Axes(
            x_range=[-5.2, 5.2, 1],
            y_range=[-4.8, 2.2, 1],
            x_length=7.8,
            y_length=4.5,
            axis_config={"color": AXIS_COLOR, "stroke_width": 2.0, "tip_width": 0.16, "tip_height": 0.16},
        ).move_to(DOWN * 0.42)
        loop_lbl_x = MathTex("x", font_size=24, color=C_BLUE).next_to(ax_loop.x_axis.get_end(), RIGHT, buff=0.1)
        loop_lbl_y = MathTex("y", font_size=24, color=C_GREEN).next_to(ax_loop.y_axis.get_end(), RIGHT, buff=0.14)

        cap = _swap_caption(
            self,
            cap,
            r"再看 do Carmo 例 3：$\alpha(t) = (t^3 - 4t,\; t^2 - 4)$，它的速度处处不为零，但曲线会自己穿过自己",
        )
        self.play(FadeIn(loop_card), Create(ax_loop), FadeIn(loop_lbl_x, loop_lbl_y), run_time=0.9)

        t2 = ValueTracker(-2.32)

        def loop_xy(u: float) -> tuple[float, float]:
            return (u**3 - 4 * u, u**2 - 4)

        def loop_dxy(u: float) -> tuple[float, float]:
            return (3 * u**2 - 4, 2 * u)

        loop_trace = always_redraw(
            lambda: ax_loop.plot_parametric_curve(
                lambda u: np.array([loop_xy(u)[0], loop_xy(u)[1], 0.0]),
                t_range=[-2.32, max(-2.31, t2.get_value()), 0.02],
                color=C_TEAL,
                stroke_width=4.6,
            )
        )
        loop_dot = always_redraw(lambda: glowing_dot(ax_loop.c2p(*loop_xy(t2.get_value())), C_GOLD, 0.09))

        def make_loop_vel():
            u = t2.get_value()
            x0, y0 = loop_xy(u)
            vx, vy = loop_dxy(u)
            start = ax_loop.c2p(x0, y0)
            end = ax_loop.c2p(x0 + 0.18 * vx, y0 + 0.18 * vy)
            return Arrow(
                start=start,
                end=end,
                buff=0,
                color=C_RED,
                stroke_width=4.0,
                max_tip_length_to_length_ratio=0.22,
            )

        loop_vel = always_redraw(make_loop_vel)
        l_t_lbl = MathTex("t =", font_size=24, color=C_GOLD)
        l_t_num = DecimalNumber(t2.get_value(), num_decimal_places=2, include_sign=True, font_size=24, color=C_GOLD)
        l_t_num.add_updater(lambda d: d.set_value(t2.get_value()))
        l_s_lbl = MathTex(r",\quad \|\alpha'(t)\| =", font_size=24, color=C_GOLD)
        l_s_num = DecimalNumber(np.hypot(*loop_dxy(t2.get_value())), num_decimal_places=2, font_size=24, color=C_GOLD)
        l_s_num.add_updater(lambda d: d.set_value(np.hypot(*loop_dxy(t2.get_value()))))
        t2_readout = (
            VGroup(l_t_lbl, l_t_num, l_s_lbl, l_s_num)
            .arrange(RIGHT, buff=0.08)
            .to_corner(UR, buff=0.4)
            .shift(DOWN * 1.38 + LEFT * 0.15)
        )

        self.add(loop_trace, loop_vel, loop_dot, t2_readout)

        # First crossing at t = -2 -> origin (0, 0)
        self.play(t2.animate.set_value(-2.0), run_time=1.3, rate_func=linear)
        v_minus = Arrow(
            ax_loop.c2p(0, 0),
            ax_loop.c2p(0.18 * 8, 0.18 * (-4)),
            buff=0,
            color=C_BLUE,
            stroke_width=4.5,
            max_tip_length_to_length_ratio=0.22,
        )
        lbl_v_minus = MathTex(r"\alpha'(-2)=(8,-4)", font_size=24, color=C_BLUE).next_to(
            v_minus.get_end(), RIGHT, buff=0.38
        ).shift(UP * 0.08)
        self.play(FadeIn(v_minus, lbl_v_minus), run_time=0.6)

        # Sweep around the bottom loop to t = +2 -> origin (0, 0) again!
        self.play(t2.animate.set_value(2.0), run_time=4.0, rate_func=smooth)
        v_plus = Arrow(
            ax_loop.c2p(0, 0),
            ax_loop.c2p(0.18 * 8, 0.18 * 4),
            buff=0,
            color=C_GREEN,
            stroke_width=4.5,
            max_tip_length_to_length_ratio=0.22,
        )
        lbl_v_plus = MathTex(r"\alpha'(+2)=(8,+4)", font_size=24, color=C_GREEN).next_to(
            v_plus.get_end(), UP, buff=0.24
        ).shift(RIGHT * 0.25)
        cross_ring = Circle(radius=0.24, color=C_GOLD, stroke_width=3.5).move_to(ax_loop.c2p(0, 0))
        cap = _swap_caption(
            self,
            cap,
            r"$t = -2$ 与 $t = +2$ 经过同一个点 $(0, 0)$，却拥有两个不同的切向量——参数化曲线允许自交",
        )
        self.play(FadeIn(v_plus, lbl_v_plus), Create(cross_ring), run_time=0.7)
        self.play(t2.animate.set_value(2.32), run_time=1.0, rate_func=linear)
        self.wait(1.8)

        self.play(FadeOut(*self.mobjects), run_time=0.8)


# ===========================================================================
# Act 6: 总结与下一节预告 (Summary & Teaser for §1-3 Regular Curves)
# ===========================================================================
class Act6Outro(Scene):
    def construct(self):
        header = make_header("五、小结与预告")
        self.play(FadeIn(header), run_time=0.5)

        cards_data = [
            ("1. 定义", r"\alpha: I \to \mathbb{R}^3", "光滑映射是运动，\n轨迹只是它的点集", C_BLUE),
            ("2. 切向量", r"\alpha'(t) = (x', y', z')", "刻画瞬时速度大小\n与运动切线方向", C_GREEN),
            ("3. 关键隐患", r"\alpha'(t_0) = \mathbf{0}", "速度归零处可能\n产生尖点，丧失切线", C_RED),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_mob = zh(title_s, font_size=26, color=col, weight="BOLD")
            m_mob = MathTex(math_s, font_size=28, color=WHITE)
            d_mob = zh(desc_s, font_size=21, color=C_MUTED)
            inner = VGroup(t_mob, m_mob, d_mob).arrange(DOWN, buff=0.26)
            box = RoundedRectangle(
                corner_radius=0.2,
                width=4.0,
                height=3.1,
                fill_color=C_PANEL_BG,
                fill_opacity=0.88,
                stroke_color=col,
                stroke_width=1.8,
            )
            inner.move_to(box.get_center())
            cards.add(VGroup(box, inner))

        cards.arrange(RIGHT, buff=0.45).move_to(UP * 0.82)

        cap = _swap_caption(
            self,
            None,
            "回顾本节：我们从「运动」的视角定义了参数化曲线，也发现了速度归零带来的尖点隐患",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.2), run_time=0.65)
        self.wait(1.2)

        # Next section teaser banner
        teaser_inner = VGroup(
            zh("下一节 §1-3：如何保证曲线处处有切线？", font_size=24, color=C_GOLD, weight="BOLD"),
            VGroup(
                zh("要求处处满足", font_size=24, color=WHITE),
                MathTex(r"\alpha'(t) \neq \mathbf{0}", font_size=34, color=C_BLUE_LIGHT),
                MathTex(r"\Longrightarrow", font_size=32, color=C_GOLD),
                zh("正则曲线（Regular Curves）与弧长参数", font_size=24, color=C_GREEN, weight="BOLD"),
            ).arrange(RIGHT, buff=0.22),
        ).arrange(DOWN, buff=0.22)
        teaser_card = make_info_card(teaser_inner, border_color=C_GOLD, pad_x=0.5, pad_y=0.26)
        teaser_card.next_to(cards, DOWN, buff=0.55)

        cap = _swap_caption(
            self,
            cap,
            "只要加上「速度永不为零」的条件，我们就进入微分几何的核心舞台——正则曲线与弧长！",
        )
        self.play(Indicate(cards[2], color=C_GOLD, scale_factor=1.05), run_time=0.7)
        self.play(FadeIn(teaser_card, shift=UP * 0.2), run_time=0.9)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=1.0)
