"""
do Carmo《曲线与曲面的微分几何》 §1-7 平面曲线的整体性质 — Part 1 (Manim CE 2D)
(Global Properties of Plane Curves)

包含 4 幕：
- Act1GlobalIntro:            开篇主标题（第一章压轴）+ 局部到整体跃迁 + 简单闭曲线、Jordan 定理与带符号曲率 k(s)
- Act2TurningAndConvexity:    旋转指标定理 ∫k ds = 2π I_α（三例对比）+ 凸曲线等价刻画 k(s)≥0 与反例
- Act4IsoperimetricIntuition: 等周不等式陈述 l² - 4πA ≥ 0 + 固定周长 l=12 多边形对比与等周商 Q
- Act5SchmidtProof:           Erhard Schmidt (1939) 等周不等式完整证明（双支撑线 + 辅助圆同步动画）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arc,
    Arrow,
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
    NumberPlane,
    ORIGIN,
    ParametricFunction,
    Polygon,
    RIGHT,
    RegularPolygon,
    RoundedRectangle,
    Scene,
    UP,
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


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.32) -> VGroup:
    new_cap = make_caption(text)
    if current is not None:
        scene.play(FadeOut(current, shift=DOWN * 0.05), run_time=0.16)
    scene.play(FadeIn(new_cap, shift=UP * 0.07), run_time=run_time)
    return new_cap


def _fit_w(mob, max_w: float):
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    return mob


def _uniform_card(inner: VGroup, *, width: float, border_color: str, pad_x: float = 0.25, pad_y: float = 0.17, left_align: bool = True) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.17, width=width, height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG, fill_opacity=0.85, stroke_color=border_color, stroke_width=1.6,
    )
    inner.move_to(box.get_center())
    if left_align:
        inner.align_to(box.get_left() + RIGHT * pad_x, LEFT)
    return VGroup(box, inner)


# ===========================================================================
# Act 1: 开篇 + 局部到整体跃迁 + 简单闭曲线、Jordan 定理与带符号曲率 k(s)
# ===========================================================================
class Act1GlobalIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-7 节（压轴大节）", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("平面曲线的整体性质", font_size=58, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Global Properties of Plane Curves}", font_size=30, color=C_MUTED)
        divider = Line(LEFT * 4.3, RIGHT * 4.3, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.50)
        hook = rich_zh(
            r"从「逐点微分」跃迁到「整条闭曲线」：等周不等式、四顶点定理与 $\mathrm{Cauchy\text{-}Crofton}$ 公式！",
            font_size=23, color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.46)
        _fit_w(hook, 12.0)

        backdrop = RoundedRectangle(
            corner_radius=0.25, width=12.6, height=4.9,
            fill_color=BG_COLOR, fill_opacity=0.85, stroke_color=C_PANEL_BORDER, stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.3)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.7)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.6)

        # --- Part B: Simple Closed Curve, Jordan Theorem & Signed Curvature k(s) ---
        header = make_header(r"一、简单闭曲线、定向与带符号曲率 $k(s)$")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"当一条平面正则曲线光滑闭合且无自交时，Jordan 曲线定理保证它把平面严格分成「有界内部」与「无界外部」",
        )

        # Left stage: Smooth bean-shaped simple closed curve showing interior, exterior, t(s), n(s), k>0 & k<0!
        stage_box = RoundedRectangle(
            corner_radius=0.18, width=6.10, height=4.60,
            fill_color=C_PANEL_BG, fill_opacity=0.82, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.25 + UP * 0.10)
        cx, cy = stage_box.get_center()[0], stage_box.get_center()[1] - 0.02

        def bean_pt(t: float) -> np.ndarray:
            # Smooth non-convex simple closed curve (positive orientation = CCW)
            # +0.38*cos(2t) makes a vivid concave dent at top (t=pi/2, k ≈ -3.47 < 0)!
            r = 1.44 - 0.48 * np.sin(t) + 0.38 * np.cos(2.0 * t)
            return np.array([cx + 1.02 * r * np.cos(t), cy + 0.96 * r * np.sin(t) + 0.30, 0.0])

        def bean_tn_k(t: float):
            eps = 1e-4
            p0 = bean_pt(t)
            dp = (bean_pt(t + eps) - bean_pt(t - eps)) / (2 * eps)
            ddp = (bean_pt(t + eps) - 2 * p0 + bean_pt(t - eps)) / (eps**2)
            spd = float(np.linalg.norm(dp))
            t_vec = dp / spd
            n_vec = np.array([-t_vec[1], t_vec[0], 0.0])  # CCW 90° -> inward normal
            k_val = float((dp[0] * ddp[1] - dp[1] * ddp[0]) / (spd**3))
            return p0, t_vec, n_vec, k_val

        # Fill interior softly
        ts_poly = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        interior_poly = Polygon(
            *[bean_pt(tt) for tt in ts_poly],
            fill_color=C_BLUE, fill_opacity=0.15, stroke_width=0,
        )
        bean_curve = ParametricFunction(bean_pt, t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=4.2)

        in_lbl = zh("内部（有界）", font_size=17, color=C_BLUE_LIGHT).move_to(np.array([cx, cy - 0.38, 0.0]))
        out_lbl = zh("外部（无界）", font_size=16, color=C_MUTED).move_to(stage_box.get_corner(UP + LEFT) + RIGHT * 1.12 + DOWN * 0.38)
        dir_lbl = zh("正定向：逆时针", font_size=16, color=C_GOLD, weight="BOLD").move_to(
            stage_box.get_corner(DOWN + RIGHT) + LEFT * 1.12 + UP * 0.30
        )

        # Showcase moving frame {t(s), n(s)} around the bean!
        t_trk = ValueTracker(-0.45)

        t_arr = always_redraw(lambda: Arrow(
            bean_tn_k(t_trk.get_value())[0],
            bean_tn_k(t_trk.get_value())[0] + 0.85 * bean_tn_k(t_trk.get_value())[1],
            color=C_RED, buff=0, stroke_width=3.6, tip_length=0.16,
        ))
        n_arr = always_redraw(lambda: Arrow(
            bean_tn_k(t_trk.get_value())[0],
            bean_tn_k(t_trk.get_value())[0] + 0.78 * bean_tn_k(t_trk.get_value())[2],
            color=C_GREEN, buff=0, stroke_width=3.6, tip_length=0.16,
        ))
        m_dot = glowing_dot(bean_pt(-0.45), color=C_GOLD, radius=0.075)
        m_dot.add_updater(lambda m: m.move_to(bean_pt(t_trk.get_value())))

        k_pre = MathTex(r"k(s) =", font_size=22, color=C_GOLD)
        k_num = DecimalNumber(bean_tn_k(-0.45)[3], num_decimal_places=2, include_sign=True, font_size=23, color=C_GOLD)
        k_num.add_updater(lambda d: d.set_value(bean_tn_k(t_trk.get_value())[3]))
        k_read = VGroup(k_pre, k_num).arrange(RIGHT, buff=0.08).move_to(stage_box.get_corner(DOWN + LEFT) + RIGHT * 1.18 + UP * 0.32)

        # Right column: 2 crisp equal-width definition cards
        c1_in = VGroup(
            zh("1. 简单闭曲线与正定向", font_size=20, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"• 弧长参数化 $\alpha: [0, l] \to \mathbb{R}^2$，周期闭合 $\alpha^{(m)}(0)=\alpha^{(m)}(l)$", font_size=15, color=WHITE),
            rich_zh(r"• 简单性：在 $[0, l)$ 上单射（无自交点）", font_size=15, color=C_MUTED),
            rich_zh(r"• 正定向：沿逆时针行进，有界内部始终在左手侧", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        _fit_w(c1_in, 5.45)

        c2_tn = VGroup(
            MathTex(r"\mathbf{t} = (x', y'),", font_size=20, color=C_RED),
            MathTex(r"\mathbf{n} = (-y', x')", font_size=20, color=C_GREEN),
            MathTex(r"(\text{CCW } 90^\circ)", font_size=18, color=C_MUTED),
        ).arrange(RIGHT, buff=0.14)
        c2_sign = VGroup(
            VGroup(zh("•", font_size=15, color=C_GREEN), rich_zh(r"$k(s) > 0$：向左（内）弯", font_size=15, color=C_GREEN)).arrange(RIGHT, buff=0.10),
            VGroup(zh("•", font_size=15, color=C_RED), rich_zh(r"$k(s) < 0$：向右（凹）弯", font_size=15, color=C_RED)).arrange(RIGHT, buff=0.10),
        ).arrange(RIGHT, buff=0.32)
        c2_in = VGroup(
            rich_zh(r"2. 平面带符号曲率 $k(s)$（与空间 $\kappa \ge 0$ 不同！）", font_size=19, color=C_GOLD, weight="BOLD"),
            c2_tn,
            MathTex(
                r"\mathbf{t}'(s) = k(s)\,\mathbf{n}(s), \qquad \mathbf{n}'(s) = -k(s)\,\mathbf{t}(s)",
                font_size=21, color=WHITE,
            ),
            c2_sign,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        _fit_w(c2_in, 5.45)

        card_w = 5.95
        card1 = _uniform_card(c1_in, width=card_w, border_color=C_BLUE, pad_y=0.18)
        card2 = _uniform_card(c2_in, width=card_w, border_color=C_GOLD, pad_y=0.18)
        right_col = VGroup(card1, card2).arrange(DOWN, buff=0.28).move_to(RIGHT * 3.32 + UP * 0.10)

        self.play(FadeIn(stage_box), Create(bean_curve), FadeIn(interior_poly), FadeIn(in_lbl, out_lbl, dir_lbl), run_time=1.1)
        self.play(FadeIn(card1, shift=LEFT * 0.12), run_time=0.8)
        self.wait(0.6)

        cap = _swap_caption(
            self, cap,
            r"将切向量 $\mathbf{t}$ 逆时针转 $90^\circ$ 得内法向 $\mathbf{n}$：在右侧外凸处 $k > 0$，滑过顶部凹陷时 $k < 0$！",
        )
        self.play(FadeIn(card2, shift=LEFT * 0.12), FadeIn(t_arr, n_arr, m_dot, k_read), run_time=0.85)
        # Slide from right convex side (t=-0.45, k>0) into top concave dent (t=pi/2, k<0)!
        self.play(t_trk.animate.set_value(np.pi / 2.0), run_time=2.8, rate_func=smooth)
        dent_tag = rich_zh(r"凹陷：$k < 0$", font_size=15, color=C_RED, weight="BOLD").move_to(bean_pt(np.pi / 2.0) + UP * 0.56)
        self.play(FadeIn(dent_tag), run_time=0.4)
        self.wait(1.6)
        # Continue around to left-bottom convex side (t=1.28*pi, k>0)
        self.play(FadeOut(dent_tag), run_time=0.25)
        self.play(t_trk.animate.set_value(1.28 * np.pi), run_time=2.6, rate_func=smooth)
        self.wait(1.4)

        m_dot.clear_updaters()
        k_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 2: 旋转指标定理 (Turning Tangents) + 凸曲线等价刻画与反例
# ===========================================================================
class Act2TurningAndConvexity(Scene):
    def construct(self):
        header = make_header("二、旋转指标定理与凸曲线刻画")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"设 $\mathbf{t}(s) = (\cos\theta(s), \sin\theta(s))$，求导立得 $\theta'(s) = k(s)$：走完一圈，总曲率必是 $2\pi$ 的整数倍！",
        )

        # Top formula banner
        top_eq = MathTex(
            r"\int_0^l k(s)\,ds = \theta(l) - \theta(0) = 2\pi\,I_\alpha",
            r"\qquad (I_\alpha \in \mathbb{Z}\;\text{is the rotation index})",
            font_size=25,
        )
        top_eq[0].set_color(C_GOLD)
        top_eq[1].set_color(C_MUTED)
        _fit_w(top_eq, 11.8)
        top_card = make_info_card(top_eq, border_color=C_GOLD, pad_x=0.34, pad_y=0.13)
        top_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(top_card, shift=DOWN * 0.08), run_time=0.7)

        # --- Part A: 3 side-by-side cards comparing I_α = +1, 0, +2 ---
        def make_idx_card(x_pos: float, title_s: str, idx_tex: str, note_s: str, col: str):
            box = RoundedRectangle(
                corner_radius=0.16, width=4.08, height=4.22,
                fill_color=C_PANEL_BG, fill_opacity=0.85, stroke_color=col, stroke_width=1.6,
            ).move_to(np.array([x_pos, -0.25, 0.0]))
            t_m = zh(title_s, font_size=19, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.34)
            eq_m = MathTex(idx_tex, font_size=24, color=WHITE).move_to(box.get_bottom() + UP * 0.72)
            n_m = rich_zh(note_s, font_size=15, color=C_MUTED).move_to(box.get_bottom() + UP * 0.28)
            _fit_w(n_m, 3.72)
            return box, t_m, eq_m, n_m

        b1, t1, e1, n1 = make_idx_card(-4.38, "1. 正定向简单闭曲线", r"I_\alpha = +1 \;\;(2\pi)", r"Umlaufsatz：恒等于 $\pm 1$", C_GREEN)
        b2, t2, e2, n2 = make_idx_card(0.0, "2. 8 字形（自交反例）", r"I_\alpha = 0 \;\;(0)", r"左右两环转向相反抵消！", C_RED)
        b3, t3, e3, n3 = make_idx_card(4.38, "3. 双绕圆（非简单）", r"I_\alpha = +2 \;\;(4\pi)", r"处处 $k>0$，但不简单！", C_PURPLE)

        c1_ctr = b1.get_center() + UP * 0.14
        curve1 = ParametricFunction(
            lambda t: c1_ctr + np.array([1.15 * np.cos(t), 0.76 * np.sin(t) + 0.10 * np.sin(2 * t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_GREEN, stroke_width=3.8,
        )
        c2_ctr = b2.get_center() + UP * 0.14
        curve2 = ParametricFunction(
            lambda t: c2_ctr + np.array([1.35 * np.sin(t), 1.05 * np.sin(t) * np.cos(t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_RED, stroke_width=3.8,
        )
        c3_ctr = b3.get_center() + UP * 0.14
        # Slightly offset double-loop limacon-like curve so both loops are visually distinct!
        curve3 = ParametricFunction(
            lambda t: c3_ctr + (0.86 + 0.18 * np.cos(0.5 * t)) * np.array([np.cos(t), np.sin(t), 0.0]),
            t_range=[0, 4 * np.pi], color=C_PURPLE, stroke_width=3.4,
        )

        # Synchronized moving tangent arrows on all 3 curves!
        u_trk = ValueTracker(0.0)

        def _tan_arrow(fn, u_scale: float, col: str):
            def _make():
                t = u_trk.get_value() * u_scale
                eps = 1e-3
                p = fn(t)
                dp = fn(t + eps) - fn(t - eps)
                dp = dp / max(1e-6, float(np.linalg.norm(dp)))
                return Arrow(p, p + 0.62 * dp, color=col, buff=0, stroke_width=3.2, tip_length=0.14)
            return always_redraw(_make)

        f1 = lambda t: c1_ctr + np.array([1.15 * np.cos(t), 0.76 * np.sin(t) + 0.10 * np.sin(2 * t), 0.0])
        f2 = lambda t: c2_ctr + np.array([1.35 * np.sin(t), 1.05 * np.sin(t) * np.cos(t), 0.0])
        f3 = lambda t: c3_ctr + (0.86 + 0.18 * np.cos(0.5 * t)) * np.array([np.cos(t), np.sin(t), 0.0])

        a1 = _tan_arrow(f1, 2 * np.pi, C_GOLD)
        a2 = _tan_arrow(f2, 2 * np.pi, C_GOLD)
        a3 = _tan_arrow(f3, 4 * np.pi, C_GOLD)
        d1 = Dot(f1(0), radius=0.06, color=C_GOLD)
        d2 = Dot(f2(0), radius=0.06, color=C_GOLD)
        d3 = Dot(f3(0), radius=0.06, color=C_GOLD)
        d1.add_updater(lambda m: m.move_to(f1(u_trk.get_value() * 2 * np.pi)))
        d2.add_updater(lambda m: m.move_to(f2(u_trk.get_value() * 2 * np.pi)))
        d3.add_updater(lambda m: m.move_to(f3(u_trk.get_value() * 4 * np.pi)))

        self.play(
            FadeIn(b1, t1, e1, n1, b2, t2, e2, n2, b3, t3, e3, n3),
            Create(curve1), Create(curve2), Create(curve3),
            run_time=1.1,
        )
        self.play(FadeIn(a1, a2, a3, d1, d2, d3), run_time=0.35)
        cap = _swap_caption(
            self, cap,
            r"观察金色切向量转过的总圈数：简单闭曲线恒转 $+1$ 圈（Hopf 旋转切线定理），自交曲线则可为 $0, 2, 3, \dots$！",
        )
        self.play(u_trk.animate.set_value(1.0), run_time=3.2, rate_func=linear)
        self.wait(0.6)

        for d in (d1, d2, d3):
            d.clear_updaters()
        self.play(
            FadeOut(top_card, b1, t1, e1, n1, b2, t2, e2, n2, b3, t3, e3, n3, curve1, curve2, curve3, a1, a2, a3, d1, d2, d3),
            run_time=0.55,
        )

        # --- Part B: Rolling Tangent + Left Half-Plane Convexity Visualization (3 panels!) ---
        cap = _swap_caption(
            self, cap,
            r"凸曲线刻画：滚动切线观察整条曲线是否始终留在切线左侧——对正定向「简单」闭曲线，凸 $\iff$ 处处 $k(s) \ge 0$！",
        )

        prop_in = rich_zh(
            r"命题（凸曲线）：对正定向简单闭曲线 $C$，$C$ 为凸曲线 $\;\Longleftrightarrow\;$ 处处 $k(s) \ge 0$（注意缺「简单」失效！）",
            font_size=19, color=WHITE,
        )
        _fit_w(prop_in, 12.1)
        prop_card = make_info_card(prop_in, border_color=C_GREEN, pad_x=0.32, pad_y=0.13)
        prop_card.to_edge(UP, buff=0.88)

        def _conv_panel(x_pos: float, title_s: str, sub_s: str, col: str):
            box = RoundedRectangle(
                corner_radius=0.16, width=4.08, height=4.12,
                fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=col, stroke_width=1.6,
            ).move_to(np.array([x_pos, -0.26, 0.0]))
            tm = zh(title_s, font_size=18, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.32)
            sm = rich_zh(sub_s, font_size=14, color=C_MUTED).move_to(box.get_bottom() + UP * 0.30)
            _fit_w(sm, 3.74)
            return box, tm, sm

        cb1, ct1, cs1 = _conv_panel(-4.38, "1. 凸椭圆：永不穿透", r"简单且 $k > 0$，$\theta(s)$ 单调增", C_GREEN)
        cb2, ct2, cs2 = _conv_panel(0.0, "2. 凹豆形：切线穿双肩！", r"凹陷处 $k < 0$，$\theta(s)$ 倒车！", C_RED)
        cb3, ct3, cs3 = _conv_panel(4.38, "3. 双绕圆：穿另一圈！", r"处处 $k > 0$，但非简单不凸！", C_PURPLE)

        cc1 = cb1.get_center() + DOWN * 0.02
        cc2 = cb2.get_center() + UP * 0.16
        cc3 = cb3.get_center() + DOWN * 0.02

        fn_ov = lambda t: cc1 + np.array([1.22 * np.cos(t), 0.78 * np.sin(t), 0.0])
        # +0.34*cos(2t) gives a deep crisp concave dent at top t = pi/2!
        fn_bn = lambda t: cc2 + 0.80 * (1.28 - 0.42 * np.sin(t) + 0.36 * np.cos(2.0 * t)) * np.array([1.02 * np.cos(t), 0.94 * np.sin(t), 0.0])
        fn_db = lambda t: cc3 + (0.76 + 0.24 * np.cos(0.5 * t)) * np.array([np.cos(t), np.sin(t), 0.0])

        oval = ParametricFunction(fn_ov, t_range=[0, 2 * np.pi], color=C_GREEN, stroke_width=3.8)
        bean2 = ParametricFunction(fn_bn, t_range=[0, 2 * np.pi], color=C_RED, stroke_width=3.8)
        dbl2 = ParametricFunction(fn_db, t_range=[0, 4 * np.pi], color=C_PURPLE, stroke_width=3.2)

        roll_trk = ValueTracker(0.0)

        def _rolling_tangent(fn, t_fn, col_band: str, half_len: float = 1.48):
            def _make():
                t = t_fn(roll_trk.get_value())
                eps = 1e-3
                p = fn(t)
                dp = fn(t + eps) - fn(t - eps)
                dp /= max(1e-6, float(np.linalg.norm(dp)))
                n_in = np.array([-dp[1], dp[0], 0.0])
                seg = Line(p - half_len * dp, p + half_len * dp, color=C_GOLD, stroke_width=2.6)
                band = Polygon(
                    p - half_len * dp, p + half_len * dp,
                    p + half_len * dp + 0.32 * n_in, p - half_len * dp + 0.32 * n_in,
                    fill_color=col_band, fill_opacity=0.18, stroke_width=0,
                )
                dt_m = Dot(p, radius=0.065, color=C_GOLD)
                return VGroup(band, seg, dt_m)
            return always_redraw(_make)

        rt1 = _rolling_tangent(fn_ov, lambda u: 0.3 + u * 2.0 * np.pi, C_GREEN, 1.38)
        # Land bean2 cleanly at top concave dent t = pi/2 when u = 1.0!
        rt2 = _rolling_tangent(fn_bn, lambda u: -0.35 + u * (0.5 * np.pi + 0.35), C_RED, 1.42)
        # Land double-loop cleanly on inner loop t = 2*pi (where tangent slices right across outer loop!)
        rt3 = _rolling_tangent(fn_db, lambda u: 0.4 + u * (2.0 * np.pi - 0.4), C_PURPLE, 1.38)

        self.play(FadeIn(prop_card, shift=DOWN * 0.08), run_time=0.6)
        self.play(
            FadeIn(cb1, ct1, cs1, cb2, ct2, cs2, cb3, ct3, cs3),
            Create(oval), Create(bean2), Create(dbl2),
            run_time=1.05,
        )
        self.play(FadeIn(rt1, rt2, rt3), run_time=0.45)
        self.play(roll_trk.animate.set_value(1.0), run_time=3.8, rate_func=smooth)
        cap = _swap_caption(
            self, cap,
            r"定格看清楚：凸椭圆始终留在绿带同侧；凹豆形切线刺穿左右双肩；双绕圆内环切线直接切穿外环！",
        )
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 4: 等周不等式直观引入 + 固定周长 l=12 经典计算对比
# ===========================================================================
class Act4IsoperimetricIntuition(Scene):
    def construct(self):
        header = make_header("四、定理一：等周不等式与经典例题")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"古希腊 Dido 女王的千年名题：用一根固定长度 $l$ 的牛皮绳，怎样才能在平面上圈出最大的土地面积 $A$？",
        )

        # Theorem hero banner
        thm_in = VGroup(
            zh("定理 1（等周不等式，Isoperimetric Inequality）", font_size=20, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"l^2 - 4\pi A \ge 0 \qquad\Longleftrightarrow\qquad A \le \frac{l^2}{4\pi}",
                font_size=32, color=WHITE,
            ),
            rich_zh(r"其中 $l$ 为简单闭曲线 $C$ 的长度，$A$ 为围成面积；等号成立 $\iff$ $C$ 为圆！", font_size=16, color=C_BLUE_LIGHT),
        ).arrange(DOWN, buff=0.10)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.40, pad_y=0.14)
        thm_card.to_edge(UP, buff=0.82)
        self.play(FadeIn(thm_card, shift=DOWN * 0.08), run_time=0.85)

        # 4 fixed-perimeter (l = 12) comparison cards!
        # Exact areas for l = 12:
        #   n=3: side=4, A=4√3 ≈ 6.93, Q = π/(3√3) ≈ 0.605
        #   n=4: side=3, A=9.00,       Q = π/4     ≈ 0.785
        #   n=6: side=2, A=6√3 ≈ 10.39, Q = π/(2√3) ≈ 0.907
        #   circle: r=6/π, A=36/π ≈ 11.46, Q = 1.000
        specs = [
            ("正三角形", 3, r"A = 4\sqrt{3} \approx 6.93", 0.605, C_RED),
            ("正方形", 4, r"A = 9.00", 0.785, C_PURPLE),
            ("正六边形", 6, r"A = 6\sqrt{3} \approx 10.39", 0.907, C_BLUE_LIGHT),
            ("圆（唯一极值）", 0, r"A = \tfrac{36}{\pi} \approx 11.46", 1.000, C_GOLD),
        ]

        sub_lbl = rich_zh(r"具体计算对比：固定周长 $l = 12$，比较面积 $A$ 与等周商 $Q = \tfrac{4\pi A}{l^2} \le 1$", font_size=18, color=C_MUTED)
        sub_lbl.move_to(UP * 1.09)
        self.play(FadeIn(sub_lbl), run_time=0.45)

        cards = VGroup()
        bars_fg = []
        for idx, (name, n_sides, a_tex, q_val, col) in enumerate(specs):
            box = RoundedRectangle(
                corner_radius=0.16, width=3.02, height=3.48,
                fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=col, stroke_width=1.7 if n_sides == 0 else 1.4,
            )
            t_m = zh(name, font_size=18, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.30)

            # Scale shapes proportionally to their TRUE geometric size for l=12!
            # Scale factor k_sc so circle radius (6/π ≈ 1.91) -> 0.76 units
            k_sc = 0.76 / (6.0 / np.pi)
            if n_sides == 0:
                shape = Circle(radius=0.76, color=col, stroke_width=3.4, fill_color=col, fill_opacity=0.22)
            else:
                side = 12.0 / n_sides
                r_circ = side / (2.0 * np.sin(np.pi / n_sides))
                shape = RegularPolygon(n=n_sides, radius=k_sc * r_circ, color=col, stroke_width=3.2, fill_color=col, fill_opacity=0.20)
                if n_sides == 4:
                    shape.rotate(np.pi / 4.0)
            shape.move_to(box.get_center() + UP * 0.25)

            a_m = MathTex(a_tex, font_size=19, color=WHITE).move_to(box.get_bottom() + UP * 0.90)
            q_m = MathTex(rf"Q = {q_val:.3f}", font_size=19, color=col).move_to(box.get_bottom() + UP * 0.56)

            bar_w = 2.32
            bar_bg = RoundedRectangle(corner_radius=0.06, width=bar_w, height=0.16, fill_color="#1E293B", fill_opacity=1.0, stroke_width=0)
            bar_bg.move_to(box.get_bottom() + UP * 0.27)
            bar_fg = RoundedRectangle(corner_radius=0.06, width=bar_w * q_val, height=0.16, fill_color=col, fill_opacity=0.95, stroke_width=0)
            bar_fg.align_to(bar_bg, LEFT).set_y(bar_bg.get_y())
            bars_fg.append(bar_fg)

            cards.add(VGroup(box, t_m, shape, a_m, q_m, bar_bg, bar_fg))

        cards.arrange(RIGHT, buff=0.28).move_to(DOWN * 1.02)

        cap = _swap_caption(
            self, cap,
            r"按真实比例画出周长同为 $l = 12$ 的四个图形：正 $n$ 边形 $Q_n = \tfrac{\pi/n}{\tan(\pi/n)} \to 1$，圆以 $Q = 1$ 独占鳌头！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.14), run_time=0.58)
        self.play(Indicate(cards[3][0], color=C_GOLD, scale_factor=1.04), run_time=0.85)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 5: Erhard Schmidt (1939) 等周不等式完整证明（可视化 + 严格推导）
# ===========================================================================
class Act5SchmidtProof(Scene):
    def construct(self):
        header = make_header("五、完整证明：Erhard Schmidt 的神来之笔")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"1939 年 Erhard Schmidt 用两条平行切线和一个辅助圆，只用 5 行初等不等式就彻底征服了等周不等式！",
        )

        # Left diagram panel: Curve C trapped between L1: x=-r and L2: x=+r, with auxiliary circle right below!
        d_box = RoundedRectangle(
            corner_radius=0.17, width=5.55, height=5.25,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.55 + UP * 0.14)

        dx = d_box.get_center()[0]
        r_vis = 1.10
        y_top = d_box.get_center()[1] + 1.32
        y_bot = d_box.get_center()[1] - 1.16

        # Parallel vertical support lines L1 (x=-r) and L2 (x=+r) spanning both!
        l1 = DashedLine(np.array([dx - r_vis, d_box.get_bottom()[1] + 0.22, 0]), np.array([dx - r_vis, d_box.get_top()[1] - 0.30, 0]), color=C_GOLD, stroke_width=2.1)
        l2 = DashedLine(np.array([dx + r_vis, d_box.get_bottom()[1] + 0.22, 0]), np.array([dx + r_vis, d_box.get_top()[1] - 0.30, 0]), color=C_GOLD, stroke_width=2.1)
        l1_lbl = MathTex(r"x=-r", font_size=16, color=C_GOLD).move_to(np.array([dx - r_vis - 0.44, d_box.get_top()[1] - 0.42, 0]))
        l2_lbl = MathTex(r"x=+r", font_size=16, color=C_GOLD).move_to(np.array([dx + r_vis + 0.44, d_box.get_top()[1] - 0.42, 0]))

        # Closed curve C strictly between x=-r_vis and x=+r_vis, tangent at t=0 (-r) and t=pi (+r)
        def c_pt(t: float) -> np.ndarray:
            x = -r_vis * np.cos(t)
            y = -0.68 * np.sin(t) + 0.18 * np.sin(2.0 * t)
            return np.array([dx + x, y_top + y, 0.0])

        def circ_pt(t: float) -> np.ndarray:
            # Same x(t) = -r*cos(t)! Lower semicircle for t in [0, pi], upper for t in [pi, 2*pi] (CCW!)
            x = -r_vis * np.cos(t)
            y = -r_vis * np.sin(t)
            return np.array([dx + x, y_bot + y, 0.0])

        c_curve = ParametricFunction(c_pt, t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=3.8)
        aux_circ = ParametricFunction(circ_pt, t_range=[0, 2 * np.pi], color=C_TEAL, stroke_width=3.4)
        c_tag = MathTex(r"C\;(A, l)", font_size=19, color=C_BLUE_LIGHT).move_to(np.array([dx, y_top, 0]))
        s_tag = MathTex(r"S^1_r\;(\pi r^2)", font_size=19, color=C_TEAL).move_to(np.array([dx, y_bot, 0]))
        same_x_lbl = rich_zh(r"共享 $x(s)$", font_size=15, color=C_PURPLE, weight="BOLD").move_to(np.array([dx + r_vis + 0.72, 0.5 * (y_top + y_bot) + 0.16, 0]))

        # Tangent points dots
        pt_l = Dot(c_pt(0), radius=0.055, color=C_GOLD)
        pt_r = Dot(c_pt(np.pi), radius=0.055, color=C_GOLD)
        s0_lbl = MathTex(r"s=0", font_size=15, color=C_GOLD).next_to(pt_l, LEFT, buff=0.08)
        s1_lbl = MathTex(r"s=s_1", font_size=15, color=C_GOLD).next_to(pt_r, RIGHT, buff=0.08)

        # Moving vertical correspondence line sharing x(s)!
        t_trk = ValueTracker(0.75)
        sync_line = always_redraw(lambda: DashedLine(
            c_pt(t_trk.get_value()), circ_pt(t_trk.get_value()),
            color=C_PURPLE, stroke_width=2.0,
        ))
        dot_c = glowing_dot(c_pt(0.75), color=C_BLUE_LIGHT, radius=0.065)
        dot_s = glowing_dot(circ_pt(0.75), color=C_TEAL, radius=0.065)
        dot_c.add_updater(lambda m: m.move_to(c_pt(t_trk.get_value())))
        dot_s.add_updater(lambda m: m.move_to(circ_pt(t_trk.get_value())))

        # Right card: Complete 5-step proof
        p_title = zh("完整证明（5 步直达终点）", font_size=20, color=C_GOLD, weight="BOLD")
        st1 = VGroup(
            rich_zh(r"1. 构造同 $x(s)$ 辅助圆 $\bar{\alpha}(s) = (x(s), \bar{y}(s))$：", font_size=15, color=C_MUTED),
            MathTex(r"x(s)^2 + \bar{y}(s)^2 = r^2,\qquad \bar{y} = \mp\sqrt{r^2 - x^2}", font_size=20, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        st2 = VGroup(
            rich_zh(r"2. 用 Green 公式将 $A$ 与圆面积 $\pi r^2$ 相加：", font_size=15, color=C_MUTED),
            MathTex(r"A + \pi r^2 = \int_0^l x y'\,ds - \int_0^l \bar{y} x'\,ds = \int_0^l (x y' - \bar{y} x')\,ds", font_size=20, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        st3 = VGroup(
            rich_zh(r"3. Cauchy-Schwarz + 单位速率 $(x')^2+(y')^2=1$：", font_size=15, color=C_MUTED),
            MathTex(r"x y' - \bar{y} x' \le \sqrt{x^2+\bar{y}^2}\sqrt{(y')^2+(x')^2} = r \cdot 1 = r", font_size=20, color=C_BLUE_LIGHT),
            MathTex(r"\Longrightarrow\quad A + \pi r^2 \le \int_0^l r\,ds = l r", font_size=21, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        st4 = VGroup(
            rich_zh(r"4. 均值不等式（AM-GM）两边平方消去 $r^2$：", font_size=15, color=C_MUTED),
            MathTex(r"\sqrt{A\cdot \pi r^2} \le \frac{A + \pi r^2}{2} \le \frac{l r}{2} \;\Longrightarrow\; 4\pi A \le l^2", font_size=21, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        st5 = VGroup(
            rich_zh(r"5. 等号 $\iff$ $A=\pi r^2,\; l=2\pi r$（任意方向同半径 $r$）", font_size=15, color=C_GOLD),
            MathTex(r"x = r y',\; y = -r x' \;\Longrightarrow\; x^2 + y^2 = r^2\;\; (\text{circle!})", font_size=19, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        p_in = VGroup(p_title, st1, st2, st3, st4, st5).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        _fit_w(p_in, 6.25)
        p_card = make_info_card(p_in, border_color=C_GOLD, pad_x=0.26, pad_y=0.18)
        p_card.move_to(RIGHT * 2.95 + UP * 0.14)

        self.play(
            FadeIn(d_box), Create(l1), Create(l2), FadeIn(l1_lbl, l2_lbl),
            Create(c_curve), FadeIn(c_tag, pt_l, pt_r, s0_lbl, s1_lbl),
            run_time=1.0,
        )
        self.play(Create(aux_circ), FadeIn(s_tag, sync_line, dot_c, dot_s, same_x_lbl), run_time=0.9)
        self.play(FadeIn(p_card[0]), FadeIn(p_title, st1), run_time=0.6)
        self.play(t_trk.animate.set_value(2.0 * np.pi + 0.75), run_time=2.6, rate_func=smooth)

        cap = _swap_caption(
            self, cap,
            r"神之一手：把 $A = \int xy'\,ds$ 与 $\pi r^2 = -\int \bar{y}x'\,ds$ 相加，再用 Cauchy-Schwarz 立刻压成 $\le lr$！",
        )
        self.play(FadeIn(st2, shift=UP * 0.06), run_time=0.75)
        self.wait(0.6)
        self.play(FadeIn(st3, shift=UP * 0.06), run_time=0.85)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"最后 AM-GM 消掉 $r^2$ 得 $4\pi A \le l^2$！且取等时所有方向间距同为 $2r = l/\pi$，推出 $x^2+y^2=r^2$ 必为圆！",
        )
        self.play(FadeIn(st4, shift=UP * 0.06), run_time=0.75)
        self.play(FadeIn(st5, shift=UP * 0.06), Indicate(st4[1], color=C_GOLD, scale_factor=1.03), run_time=0.95)
        self.wait(2.1)

        dot_c.clear_updaters()
        dot_s.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)
