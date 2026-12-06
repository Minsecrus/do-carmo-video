"""
do Carmo《曲线与曲面的微分几何》 §1-3 正则曲线与弧长 (Regular Curves; Arc Length)
Manim CE (Cairo CPU 2D) 幕：Act1, Act2, Act3, Act5, Act6
（Act4 空间螺旋线的弧长参数化由 ManimGL GPU 负责渲染）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
    Axes,
    Circle,
    Create,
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
    Polygon,
    RIGHT,
    RoundedRectangle,
    Scene,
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
    make_caption,
    make_header,
    make_info_card,
    rich_zh,
    zh,
)

config.background_color = BG_COLOR


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.45) -> VGroup:
    new_cap = make_caption(text)
    if current is None:
        scene.play(FadeIn(new_cap, shift=UP * 0.12), run_time=run_time)
    else:
        scene.play(
            FadeOut(current, shift=DOWN * 0.08),
            FadeIn(new_cap, shift=UP * 0.08),
            run_time=run_time,
        )
    return new_cap


# ===========================================================================
# Act 1: 开篇引入与正则曲线定义 (Title, Regular Curve & Tangent Line)
# ===========================================================================
class Act1RegularIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.6)

        # Title card
        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-3 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("正则曲线与弧长", font_size=66, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Regular Curves;\; Arc Length}", font_size=34, color=C_MUTED)
        divider = Line(LEFT * 3.4, RIGHT * 3.4, color=C_BLUE, stroke_width=2.0)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.26).move_to(UP * 0.45)
        hook = zh(
            "如何彻底消除尖点，并用曲线自身的长度来丈量它的几何？",
            font_size=26,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.52)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=11.8,
            height=4.8,
            fill_color=BG_COLOR,
            fill_opacity=0.80,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.2)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.7)

        # --- Formal definition & visual contrast ---
        header = make_header("一、正则曲线与切线")
        self.play(FadeIn(header), run_time=0.45)

        def_row = VGroup(
            zh("正则曲线定义：", font_size=24, color=C_GOLD, weight="BOLD"),
            MathTex(r"\forall\, t \in I,\quad \alpha'(t) \neq \mathbf{0}", font_size=34, color=C_BLUE_LIGHT),
        ).arrange(RIGHT, buff=0.24)
        def_card = make_info_card(def_row, border_color=C_BLUE, pad_x=0.4, pad_y=0.2)
        def_card.to_edge(UP, buff=0.88)

        cap = _swap_caption(
            self,
            None,
            "回忆上一节：只要速度在某刻归零（奇点），光滑映射也会急停掉头、画出尖角",
        )
        self.play(FadeIn(def_card, shift=DOWN * 0.12), run_time=0.8)

        # Left side: Singular cusp alpha(t) = (t^3, t^2)
        ax_bad = Axes(
            x_range=[-2.4, 2.4, 1],
            y_range=[-0.4, 2.2, 1],
            x_length=4.7,
            y_length=3.3,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.8, "tip_width": 0.14, "tip_height": 0.14},
        ).move_to(LEFT * 3.45 + DOWN * 0.55)
        bad_curve = ax_bad.plot_parametric_curve(
            lambda u: np.array([u**3, u**2, 0.0]),
            t_range=[-1.28, 1.28, 0.02],
            color=C_RED,
            stroke_width=4.2,
        )
        bad_ring = Circle(radius=0.25, color=C_RED, stroke_width=3.2).move_to(ax_bad.c2p(0, 0))
        bad_title = rich_zh(r"奇点：$\alpha'(0) = \mathbf{0}$（无切线）", font_size=22, color=C_RED, weight="BOLD").next_to(ax_bad, UP, buff=0.22)

        # Right side: Smooth regular curve with gliding tangent line!
        ax_ok = Axes(
            x_range=[-2.6, 2.6, 1],
            y_range=[-1.6, 1.8, 1],
            x_length=5.2,
            y_length=3.3,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.8, "tip_width": 0.14, "tip_height": 0.14},
        ).move_to(RIGHT * 3.25 + DOWN * 0.55)

        def ok_xy(u: float) -> tuple[float, float]:
            return (1.6 * u, 0.95 * np.sin(1.5 * u) + 0.25 * u)

        def ok_dxy(u: float) -> tuple[float, float]:
            return (1.6, 0.95 * 1.5 * np.cos(1.5 * u) + 0.25)

        ok_curve = ax_ok.plot_parametric_curve(
            lambda u: np.array([ok_xy(u)[0], ok_xy(u)[1], 0.0]),
            t_range=[-1.45, 1.45, 0.02],
            color=C_BLUE,
            stroke_width=4.5,
        )
        ok_title = rich_zh(r"正则曲线：处处 $\alpha'(t) \neq \mathbf{0}$（处处有唯一切线）", font_size=22, color=C_GREEN, weight="BOLD").next_to(
            ax_ok, UP, buff=0.22
        )

        self.play(
            Create(ax_bad), Create(bad_curve), FadeIn(bad_title), Create(bad_ring),
            Create(ax_ok), Create(ok_curve), FadeIn(ok_title),
            run_time=1.3,
        )

        # Sliding point + full tangent line + tangent vector on right curve
        t_trk = ValueTracker(-1.25)

        def make_tangent_line():
            u = t_trk.get_value()
            p0 = ax_ok.c2p(*ok_xy(u))
            p1 = ax_ok.c2p(ok_xy(u)[0] + ok_dxy(u)[0], ok_xy(u)[1] + ok_dxy(u)[1])
            d = p1 - p0
            d = d / np.linalg.norm(d)
            return Line(p0 - 1.55 * d, p0 + 1.55 * d, color=C_GREEN, stroke_width=2.6, stroke_opacity=0.85)

        def make_vel():
            u = t_trk.get_value()
            p0 = ax_ok.c2p(*ok_xy(u))
            p1 = ax_ok.c2p(ok_xy(u)[0] + 0.45 * ok_dxy(u)[0], ok_xy(u)[1] + 0.45 * ok_dxy(u)[1])
            return Arrow(p0, p1, buff=0, color=C_RED, stroke_width=4.2, max_tip_length_to_length_ratio=0.24)

        tan_line = always_redraw(make_tangent_line)
        vel_arr = always_redraw(make_vel)
        ok_dot = always_redraw(lambda: glowing_dot(ax_ok.c2p(*ok_xy(t_trk.get_value())), C_GOLD, 0.085))

        tan_eq = MathTex(r"L(u) = \alpha(t_0) + u\,\alpha'(t_0)", font_size=26, color=C_GREEN).next_to(
            ax_ok, DOWN, buff=0.24
        )

        self.add(tan_line, vel_arr, ok_dot)
        cap = _swap_caption(
            self,
            cap,
            r"要求 $\alpha'(t)$ 处处不为零后，曲线在每一点都有唯一确定的「切线」$L(u) = \alpha(t_0) + u\,\alpha'(t_0)$",
        )
        self.play(FadeIn(tan_eq), t_trk.animate.set_value(1.25), run_time=4.2, rate_func=smooth)
        self.wait(1.0)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 2: 弧长的几何直觉 — 折线逼近与积分公式 (Polygonal Approximation -> Integral)
# ===========================================================================
class Act2ArcLengthIntuition(Scene):
    def construct(self):
        header = make_header("二、弧长的几何直觉：以直代曲")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            "一条弯曲的曲线究竟有多长？最自然的想法就是「以直代曲」——用折线去逼近它",
        )

        # Smooth curve on left-center stage
        axes = Axes(
            x_range=[-0.4, 5.4, 1],
            y_range=[-0.6, 3.2, 1],
            x_length=6.8,
            y_length=4.4,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.8, "tip_width": 0.14, "tip_height": 0.14},
        ).move_to(LEFT * 2.4 + DOWN * 0.28)

        def c_xy(t: float) -> tuple[float, float]:
            return (t, 1.35 + 0.95 * np.sin(1.25 * t) + 0.18 * t)

        def c_dxy(t: float) -> tuple[float, float]:
            return (1.0, 0.95 * 1.25 * np.cos(1.25 * t) + 0.18)

        t0, t1 = 0.3, 4.7
        # Compute high-precision true arc length
        ts_dense = np.linspace(t0, t1, 2000)
        xs_d, ys_d = c_xy(ts_dense)
        true_len = float(np.sum(np.hypot(np.diff(xs_d), np.diff(ys_d))))

        curve = axes.plot_parametric_curve(
            lambda u: np.array([c_xy(u)[0], c_xy(u)[1], 0.0]),
            t_range=[t0, t1, 0.02],
            color=C_BLUE,
            stroke_width=4.6,
        )
        p_start = glowing_dot(axes.c2p(*c_xy(t0)), C_GOLD, 0.08)
        p_end = glowing_dot(axes.c2p(*c_xy(t1)), C_GOLD, 0.08)
        lbl_t0 = MathTex(r"\alpha(t_0)", font_size=26, color=C_GOLD).next_to(p_start, DOWN, buff=0.22)
        lbl_t1 = MathTex(r"\alpha(t)", font_size=26, color=C_GOLD).next_to(p_end, UP, buff=0.2)

        self.play(Create(axes), Create(curve), FadeIn(p_start, p_end, lbl_t0, lbl_t1), run_time=1.3)

        # Right panel: live readout card (fast DecimalNumber, zero TeX recompiles!)
        n_label = MathTex(r"n =", font_size=30, color=C_GOLD)
        n_val = DecimalNumber(2, num_decimal_places=0, font_size=30, color=C_GOLD)
        n_row = VGroup(n_label, n_val).arrange(RIGHT, buff=0.14)

        sum_label = MathTex(r"\sum \|\Delta \alpha_i\| =", font_size=28, color=C_GREEN)
        sum_val = DecimalNumber(0.0, num_decimal_places=3, font_size=28, color=C_GREEN)
        sum_row = VGroup(sum_label, sum_val).arrange(RIGHT, buff=0.12)

        # Keep pure MathTex + Chinese Text separately so no CJK in LaTeX!
        true_row = VGroup(
            zh("真实弧长", font_size=22, color=C_BLUE_LIGHT),
            MathTex(rf"s \approx {true_len:.3f}", font_size=28, color=C_BLUE_LIGHT),
        ).arrange(RIGHT, buff=0.14)

        stats_inner = VGroup(n_row, sum_row, true_row).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        stats_card = make_info_card(stats_inner, border_color=C_GREEN, pad_x=0.35, pad_y=0.24)
        stats_card.move_to(RIGHT * 4.15 + UP * 1.15)
        self.play(FadeIn(stats_card), run_time=0.6)

        # Polygonal refinement: n = 2 -> 4 -> 8 -> 16 -> 32
        def build_poly(n: int) -> tuple[VGroup, float]:
            us = np.linspace(t0, t1, n + 1)
            pts_data = [c_xy(float(u)) for u in us]
            pts_scene = [axes.c2p(x, y) for x, y in pts_data]
            segs = VGroup(
                *[Line(pts_scene[i], pts_scene[i + 1], color=C_GOLD, stroke_width=3.0) for i in range(n)]
            )
            dots = VGroup(*[Dot(p, radius=0.055 if n <= 8 else 0.035, color=C_RED) for p in pts_scene[1:-1]])
            length = sum(np.hypot(pts_data[i + 1][0] - pts_data[i][0], pts_data[i + 1][1] - pts_data[i][1]) for i in range(n))
            return VGroup(segs, dots), float(length)

        poly_mob, poly_len = build_poly(2)
        n_val.set_value(2)
        sum_val.set_value(poly_len)
        self.play(Create(poly_mob), run_time=0.9)
        self.wait(0.6)

        for n in (4, 8, 16, 32):
            next_poly, next_len = build_poly(n)
            n_val.set_value(n)
            sum_val.set_value(next_len)
            self.play(FadeOut(poly_mob), FadeIn(next_poly), run_time=0.65)
            poly_mob = next_poly
            self.wait(0.35)

        # Differential triangle callout cleanly on the ASCENDING slope (u_a=3.45 -> u_b=4.35)
        u_a, u_b = 3.45, 4.35
        pa = axes.c2p(*c_xy(u_a))
        pb = axes.c2p(*c_xy(u_b))
        pc = axes.c2p(c_xy(u_b)[0], c_xy(u_a)[1])
        tri_dx = DashedLine(pa, pc, color=C_BLUE_LIGHT, stroke_width=2.8)
        tri_dy = DashedLine(pc, pb, color=C_GREEN, stroke_width=2.8)
        tri_ds = Line(pa, pb, color=C_RED, stroke_width=4.4)
        lbl_dx = MathTex(r"dx", font_size=26, color=C_BLUE_LIGHT).next_to(tri_dx, DOWN, buff=0.14)
        lbl_dy = MathTex(r"dy", font_size=26, color=C_GREEN).next_to(tri_dy, RIGHT, buff=0.14)
        lbl_ds = MathTex(r"ds", font_size=26, color=C_RED).next_to(tri_ds.get_center(), UL, buff=0.14)

        cap = _swap_caption(
            self,
            cap,
            r"当折线无限细分，每一小段长度满足 $ds \approx \sqrt{dx^2 + dy^2 + dz^2} = \|\alpha'(t)\|\,dt$",
        )
        self.play(
            FadeOut(poly_mob),
            Create(tri_dx), Create(tri_dy), Create(tri_ds),
            FadeIn(lbl_dx, lbl_dy, lbl_ds),
            run_time=1.0,
        )
        self.wait(0.9)

        # Integral formula card on bottom-right
        int_content = VGroup(
            zh("弧长函数（Arc Length）", font_size=22, color=C_GOLD, weight="BOLD"),
            MathTex(r"s(t) = \int_{t_0}^{t} \|\alpha'(u)\|\,du", font_size=32, color=WHITE),
            MathTex(r"\frac{ds}{dt} = \|\alpha'(t)\| > 0", font_size=30, color=C_GREEN),
        ).arrange(DOWN, buff=0.2)
        int_card = make_info_card(int_content, border_color=C_GOLD, pad_x=0.35, pad_y=0.24)
        int_card.next_to(stats_card, DOWN, buff=0.35)

        cap = _swap_caption(
            self,
            cap,
            r"把微元积分就得到弧长函数 $s(t)$；正因为曲线正则 $\|\alpha'(t)\| > 0$，$s(t)$ 严格递增、必然可逆！",
        )
        self.play(FadeIn(int_card, shift=UP * 0.15), run_time=0.9)
        self.play(Indicate(int_content[2], color=C_GOLD, scale_factor=1.08), run_time=0.9)
        self.wait(2.0)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 3: 按弧长参数化（单位速率曲线）(Arc-Length Reparametrization)
# ===========================================================================
class Act3Reparametrization(Scene):
    def construct(self):
        header = make_header("三、自然参数化：按弧长参数化")
        self.play(FadeIn(header), run_time=0.45)

        # Chain rule formula at top
        chain_tex = MathTex(
            r"\tilde{\alpha}(s) = \alpha\big(t(s)\big)",
            r"\;\Longrightarrow\;",
            r"\|\tilde{\alpha}'(s)\| = \left\|\alpha'(t)\cdot\frac{dt}{ds}\right\| = 1",
            font_size=30,
        )
        chain_tex[0].set_color(C_GREEN)
        chain_tex[1].set_color(C_GOLD)
        chain_tex[2].set_color(C_BLUE_LIGHT)
        top_card = make_info_card(chain_tex, border_color=C_BLUE, pad_x=0.36, pad_y=0.18)
        top_card.to_edge(UP, buff=0.88)

        cap = _swap_caption(
            self,
            None,
            r"既然 $s(t)$ 严格单调可逆，就可以把反函数 $t(s)$ 代回原曲线，得到「按弧长参数化」的新曲线",
        )
        self.play(FadeIn(top_card, shift=DOWN * 0.12), run_time=0.85)

        # Build identical wave curve on LEFT (uneven speed t) and RIGHT (unit speed s)
        def base_xy(u: float) -> tuple[float, float]:
            return (u, 0.85 * np.sin(1.45 * u))

        u_min, u_max = -2.2, 2.2
        u_grid = np.linspace(u_min, u_max, 2000)
        x_g, y_g = base_xy(u_grid)
        s_grid = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_g), np.diff(y_g)))])
        total_s = float(s_grid[-1])

        def u_from_s(s_val: float) -> float:
            return float(np.interp(np.clip(s_val, 0.0, total_s), s_grid, u_grid))

        # Non-uniform parameter map: slow in middle, fast at ends (still strictly increasing!)
        def u_from_t(tau: float) -> float:
            # tau in [0, 1] -> uneven u in [u_min, u_max]
            w = 0.5 + 0.5 * np.tanh(2.4 * (tau - 0.5)) / np.tanh(1.2)
            # Invert slightly so fast in middle, slow at ends
            return u_min + (u_max - u_min) * w

        def du_dtau(tau: float) -> float:
            eps = 1e-4
            return (u_from_t(min(1.0, tau + eps)) - u_from_t(max(0.0, tau - eps))) / (
                min(1.0, tau + eps) - max(0.0, tau - eps)
            )

        # Left axes (arbitrary speed) & Right axes (unit speed)
        ax_l = Axes(
            x_range=[-2.5, 2.5, 1],
            y_range=[-1.4, 1.4, 1],
            x_length=5.6,
            y_length=3.1,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.6, "tip_width": 0.13, "tip_height": 0.13},
        ).move_to(LEFT * 3.4 + DOWN * 0.6)

        ax_r = Axes(
            x_range=[-2.5, 2.5, 1],
            y_range=[-1.4, 1.4, 1],
            x_length=5.6,
            y_length=3.1,
            axis_config={"color": AXIS_COLOR, "stroke_width": 1.6, "tip_width": 0.13, "tip_height": 0.13},
        ).move_to(RIGHT * 3.4 + DOWN * 0.6)

        curve_l = ax_l.plot_parametric_curve(
            lambda u: np.array([base_xy(u)[0], base_xy(u)[1], 0.0]),
            t_range=[u_min, u_max, 0.02],
            color=C_PURPLE,
            stroke_width=4.2,
        )
        curve_r = ax_r.plot_parametric_curve(
            lambda u: np.array([base_xy(u)[0], base_xy(u)[1], 0.0]),
            t_range=[u_min, u_max, 0.02],
            color=C_GREEN,
            stroke_width=4.2,
        )

        # Lay evenly spaced arc-length ruler ticks (s = 0, 1, 2, 3, 4, 5) on the RIGHT curve!
        mile_marks = VGroup()
        for k in range(int(total_s) + 1):
            uk = u_from_s(float(k))
            pk = ax_r.c2p(*base_xy(uk))
            # Normal direction for clean tick mark
            dx, dy = 1.0, 0.85 * 1.45 * np.cos(1.45 * uk)
            nrm = np.array([-dy, dx, 0.0])
            nrm /= np.linalg.norm(nrm)
            tick = Line(pk - 0.12 * nrm, pk + 0.12 * nrm, color=C_GOLD, stroke_width=2.8)
            dot_k = Dot(pk, radius=0.045, color=C_GOLD)
            mile_marks.add(tick, dot_k)

        lbl_l = rich_zh(r"普通参数 $\alpha(t)$：速率忽快忽慢", font_size=22, color=C_PURPLE, weight="BOLD").next_to(ax_l, UP, buff=0.22)
        lbl_r = rich_zh(r"弧长参数 $\tilde{\alpha}(s)$：每单位时间走 $1$ 单位弧长", font_size=22, color=C_GREEN, weight="BOLD").next_to(ax_r, UP, buff=0.20)

        self.play(
            Create(ax_l), Create(curve_l), FadeIn(lbl_l),
            Create(ax_r), Create(curve_r), FadeIn(lbl_r),
            run_time=1.1,
        )
        self.play(FadeIn(mile_marks), run_time=0.7)

        # Animated particles & velocity vectors driven by tau in [0, 1]
        tau = ValueTracker(0.0)

        def speed_left(tv: float) -> float:
            u = u_from_t(tv)
            dx_du = 1.0
            dy_du = 0.85 * 1.45 * np.cos(1.45 * u)
            # Scale so average speed matches ~1.0
            return float(np.hypot(dx_du, dy_du) * du_dtau(tv) / total_s)

        def make_left_mob():
            tv = tau.get_value()
            u = u_from_t(tv)
            pt = ax_l.c2p(*base_xy(u))
            dx, dy = 1.0, 0.85 * 1.45 * np.cos(1.45 * u)
            t_vec = ax_l.c2p(base_xy(u)[0] + dx, base_xy(u)[1] + dy) - pt
            t_vec /= np.linalg.norm(t_vec)
            spd = speed_left(tv)
            arr = Arrow(
                pt,
                pt + min(1.55, 0.72 * spd) * t_vec,
                buff=0,
                color=C_RED,
                stroke_width=4.0,
                max_tip_length_to_length_ratio=0.24,
            )
            return VGroup(arr, glowing_dot(pt, C_GOLD, 0.085))

        def make_right_mob():
            tv = tau.get_value()
            u = u_from_s(tv * total_s)
            pt = ax_r.c2p(*base_xy(u))
            dx, dy = 1.0, 0.85 * 1.45 * np.cos(1.45 * u)
            t_vec = ax_r.c2p(base_xy(u)[0] + dx, base_xy(u)[1] + dy) - pt
            t_vec /= np.linalg.norm(t_vec)
            arr = Arrow(
                pt,
                pt + 0.72 * t_vec,
                buff=0,
                color=C_RED,
                stroke_width=4.0,
                max_tip_length_to_length_ratio=0.24,
            )
            return VGroup(arr, glowing_dot(pt, C_GOLD, 0.085))

        # Fast DecimalNumber speed badges below each plot
        sl_pre = MathTex(r"\|\alpha'(t)\| =", font_size=26, color=C_PURPLE)
        sl_num = DecimalNumber(speed_left(0.0), num_decimal_places=2, font_size=26, color=C_PURPLE)
        sl_num.add_updater(lambda d: d.set_value(speed_left(tau.get_value())))
        sl_row = VGroup(sl_pre, sl_num).arrange(RIGHT, buff=0.1).next_to(ax_l, DOWN, buff=0.22)

        sr_row = MathTex(r"\|\tilde{\alpha}'(s)\| \equiv 1.00", font_size=26, color=C_GREEN).next_to(
            ax_r, DOWN, buff=0.22
        )

        left_dyn = always_redraw(make_left_mob)
        right_dyn = always_redraw(make_right_mob)
        self.add(left_dyn, right_dyn, sl_row, sr_row)

        cap = _swap_caption(
            self,
            cap,
            "对比观察：左侧粒子速度剧烈变化；右侧金色刻度就是「贴在曲线上的软尺」，粒子以恒定单位速率滑过",
        )
        self.play(tau.animate.set_value(1.0), run_time=5.5, rate_func=linear)
        self.wait(0.6)
        self.play(Indicate(sr_row, color=C_GOLD, scale_factor=1.12), run_time=0.8)
        self.wait(1.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 5: 深刻几何推论 — 单位速率 => 加速度垂直于切线！(Unit Speed => a'' ⊥ a')
# ===========================================================================
class Act5WhyUnitSpeedMatters(Scene):
    def construct(self):
        header = make_header("五、单位速率的魔力：加速度纯粹用于拐弯")
        self.play(FadeIn(header), run_time=0.45)

        # Clean one-line proof card at top
        proof = MathTex(
            r"\langle \tilde{\alpha}'(s),\, \tilde{\alpha}'(s) \rangle = 1",
            r"\;\xrightarrow{\;\frac{d}{ds}\;}\;",
            r"2\,\langle \tilde{\alpha}''(s),\, \tilde{\alpha}'(s) \rangle = 0",
            r"\;\Longrightarrow\;",
            r"\tilde{\alpha}''(s) \perp \tilde{\alpha}'(s)",
            font_size=28,
        )
        proof[0].set_color(C_BLUE_LIGHT)
        proof[2].set_color(C_PURPLE)
        proof[4].set_color(C_GOLD)
        proof_card = make_info_card(proof, border_color=C_GOLD, pad_x=0.35, pad_y=0.18)
        proof_card.to_edge(UP, buff=0.88)

        cap = _swap_caption(
            self,
            None,
            r"为什么微分几何如此钟爱弧长参数？对 $\|\tilde{\alpha}'(s)\|^2 = 1$ 两边求导，立刻得 $\tilde{\alpha}''(s) \perp \tilde{\alpha}'(s)$！",
        )
        self.play(FadeIn(proof_card, shift=DOWN * 0.12), run_time=0.9)

        # Ellipse geometry: (a cos theta, b sin theta)
        a, b = 2.05, 1.22
        th_grid = np.linspace(0.0, 2 * np.pi, 3000)
        ds_grid = np.hypot(-a * np.sin(th_grid), b * np.cos(th_grid))
        s_grid = np.concatenate([[0.0], np.cumsum(0.5 * (ds_grid[:-1] + ds_grid[1:]) * np.diff(th_grid))])
        perim = float(s_grid[-1])

        def ell_xy(th: float) -> np.ndarray:
            return np.array([a * np.cos(th), b * np.sin(th), 0.0])

        # Left center & Right center
        c_left = LEFT * 3.45 + DOWN * 0.62
        c_right = RIGHT * 3.45 + DOWN * 0.62

        ell_l = ParametricFunction(
            lambda th: c_left + ell_xy(th),
            t_range=[0, 2 * np.pi, 0.02],
            color=C_BLUE,
            stroke_width=3.8,
            stroke_opacity=0.8,
        )
        ell_r = ParametricFunction(
            lambda th: c_right + ell_xy(th),
            t_range=[0, 2 * np.pi, 0.02],
            color=C_GREEN,
            stroke_width=3.8,
            stroke_opacity=0.8,
        )

        title_l = rich_zh(r"普通速率 $\alpha(t)$：加速度斜着拉（含切向加减速）", font_size=21, color=C_BLUE_LIGHT, weight="BOLD").next_to(
            ell_l, UP, buff=0.3
        )
        title_r = rich_zh(r"单位速率 $\tilde{\alpha}(s)$：加速度始终 $90^\circ$ 垂直于切线！", font_size=21, color=C_GREEN, weight="BOLD").next_to(ell_r, UP, buff=0.28)

        # Legend cleanly centered between the two ellipses at bottom
        legend = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.45, color=C_RED, stroke_width=4.5), rich_zh(r"切向量 $\alpha'$", font_size=20, color=C_RED)).arrange(
                RIGHT, buff=0.1
            ),
            VGroup(
                Line(ORIGIN, RIGHT * 0.45, color=C_PURPLE, stroke_width=4.5), rich_zh(r"加速度 $\alpha''$", font_size=20, color=C_PURPLE)
            ).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.55).move_to(DOWN * 2.55)

        self.play(
            Create(ell_l), FadeIn(title_l),
            Create(ell_r), FadeIn(title_r),
            FadeIn(legend),
            run_time=1.1,
        )

        # Parameter u in [0, 2*pi]
        u_trk = ValueTracker(0.15)

        def make_left_vectors():
            u = u_trk.get_value()
            # Uneven angle theta(u) = u + 0.48 * sin(2u)
            th = u + 0.48 * np.sin(2 * u)
            dth = 1.0 + 0.96 * np.cos(2 * u)
            ddth = -1.92 * np.sin(2 * u)

            pos = c_left + ell_xy(th)
            g1 = np.array([-a * np.sin(th), b * np.cos(th), 0.0])
            g2 = np.array([-a * np.cos(th), -b * np.sin(th), 0.0])

            vel = g1 * dth
            acc = g2 * (dth**2) + g1 * ddth

            v_arr = Arrow(pos, pos + 0.48 * vel, buff=0, color=C_RED, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
            a_arr = Arrow(pos, pos + 0.22 * acc, buff=0, color=C_PURPLE, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
            return VGroup(v_arr, a_arr, glowing_dot(pos, C_GOLD, 0.085))

        def make_right_vectors():
            u = u_trk.get_value()
            s_val = (u / (2 * np.pi)) * perim
            th = float(np.interp(s_val % perim, s_grid, th_grid))

            pos = c_right + ell_xy(th)
            g1 = np.array([-a * np.sin(th), b * np.cos(th), 0.0])
            speed_sq = a**2 * np.sin(th) ** 2 + b**2 * np.cos(th) ** 2
            speed = np.sqrt(speed_sq)

            # Exact unit tangent T(s) and curvature vector a''(s) = kappa * N(s)
            T = g1 / speed
            N = np.array([-b * np.cos(th), -a * np.sin(th), 0.0]) / speed
            kappa = (a * b) / (speed_sq**1.5)

            v_len = 0.95
            a_len = 0.85 * kappa

            v_arr = Arrow(pos, pos + v_len * T, buff=0, color=C_RED, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
            a_arr = Arrow(pos, pos + a_len * N, buff=0, color=C_PURPLE, stroke_width=4.0, max_tip_length_to_length_ratio=0.24)

            # Crisp 90-degree right-angle corner square between T and N!
            sq = 0.19
            elbow = VGroup(
                Line(pos + sq * T, pos + sq * T + sq * N, color=C_GOLD, stroke_width=2.4),
                Line(pos + sq * N, pos + sq * T + sq * N, color=C_GOLD, stroke_width=2.4),
            )
            return VGroup(elbow, v_arr, a_arr, glowing_dot(pos, C_GOLD, 0.085))

        left_vecs = always_redraw(make_left_vectors)
        right_vecs = always_redraw(make_right_vectors)
        self.add(left_vecs, right_vecs)

        cap = _swap_caption(
            self,
            cap,
            "观察右侧的金色直角标志：速度大小锁死为 1 后，加速度再也不负责加减速，只负责「拐弯」！",
        )
        self.play(u_trk.animate.set_value(2 * np.pi + 0.15), run_time=6.8, rate_func=linear)
        cap = _swap_caption(
            self,
            cap,
            r"而且越尖锐的弯道（椭圆左右两端），紫色向量 $\tilde{\alpha}''(s)$ 越长——它的模长就是下一节的「曲率 $\kappa(s)$」！",
        )
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 6: 小结与下节预告 (Summary & Teaser for §1-5 Frenet Frame & Curvature)
# ===========================================================================
class Act6RegularOutro(Scene):
    def construct(self):
        header = make_header("六、小结与预告")
        self.play(FadeIn(header), run_time=0.45)

        cards_data = [
            ("1. 正则曲线", r"\alpha'(t) \neq \mathbf{0}", "排除奇点与尖点，\n处处存在唯一切线", C_BLUE),
            ("2. 弧长函数", r"s(t)=\int_{t_0}^t\|\alpha'\|du", r"$s'(t) = \|\alpha'(t)\| > 0$，" + "\n严格单调且存在光滑逆", C_GREEN),
            ("3. 弧长参数化", r"\|\tilde{\alpha}'(s)\|\equiv 1", "单位速率运动，\n加速度恒垂直于切线", C_PURPLE),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_mob = zh(title_s, font_size=26, color=col, weight="BOLD")
            m_mob = MathTex(math_s, font_size=26, color=WHITE)
            d_mob = rich_zh(desc_s, font_size=20, color=C_MUTED) if "$" in desc_s else zh(desc_s, font_size=20, color=C_MUTED)
            inner = VGroup(t_mob, m_mob, d_mob).arrange(DOWN, buff=0.26)
            box = RoundedRectangle(
                corner_radius=0.2,
                width=4.05,
                height=3.1,
                fill_color=C_PANEL_BG,
                fill_opacity=0.88,
                stroke_color=col,
                stroke_width=1.8,
            )
            inner.move_to(box.get_center())
            cards.add(VGroup(box, inner))

        cards.arrange(RIGHT, buff=0.42).move_to(UP * 0.82)

        cap = _swap_caption(
            self,
            None,
            "通过正则性与弧长参数化，我们终于把曲线从「运动快慢」中解放出来，提炼出纯粹的几何对象",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.2), run_time=0.6)
        self.wait(1.0)

        teaser_inner = VGroup(
            zh("下一节 §1-5：曲线的局部理论与 Frenet 标架", font_size=24, color=C_GOLD, weight="BOLD"),
            VGroup(
                MathTex(r"\kappa(s) = \|\tilde{\alpha}''(s)\|", font_size=30, color=C_PURPLE),
                zh("（弯曲程度：曲率）", font_size=22, color=WHITE),
                MathTex(r"\quad+\quad \tau(s)", font_size=30, color=C_BLUE_LIGHT),
                zh("（扭转程度：挠率）", font_size=22, color=WHITE),
            ).arrange(RIGHT, buff=0.16),
        ).arrange(DOWN, buff=0.22)
        teaser_card = make_info_card(teaser_inner, border_color=C_GOLD, pad_x=0.46, pad_y=0.26)
        teaser_card.next_to(cards, DOWN, buff=0.55)

        cap = _swap_caption(
            self,
            cap,
            r"有了弧长参数这把天然标尺，下一步我们用曲率 $\kappa$ 和挠率 $\tau$，就能唯一决定三维空间中的任意曲线！",
        )
        self.play(Indicate(cards[2], color=C_GOLD, scale_factor=1.05), run_time=0.7)
        self.play(FadeIn(teaser_card, shift=UP * 0.2), run_time=0.9)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.9)
