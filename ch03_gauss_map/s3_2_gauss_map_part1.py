r"""
do Carmo《曲线与曲面的微分几何》 §3-2 高斯映射的定义及其基本性质 — Part 1 (Manim CE 2D)
(The Definition of the Gauss Map and Its Fundamental Properties)

包含 4 幕：
- Act1GaussMapIntro:          开篇主标题（融入 §3-1 引言）+ 1D 切向量映射 t:I->S^1 vs 2D 法向量映射 N:S->S^2 + 四步路线图
- Act3DefAndExamples2D:       定义 1（高斯映射 N 与微分 dN_p: T_p(S)->T_p(S)、定向反号）+ 经典四例剖面联动（平面/球面/圆柱/马鞍）
- Act5SelfAdjointProof:       命题 1 严格证明（dN_p 自伴性，x_uv=x_vu 闭环动画）+ 斜交基矩阵不对称反例全整数手算
- Act6SecondFormAndMeusnier:  第二基本形式 II_p(v)、法曲率 k_n 推导 + 【左图右算】Meusnier 定理 R=5 球面 3-4-5 勾股实算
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
    Ellipse,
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
    RoundedRectangle,
    Scene,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
    Write,
    always_redraw,
    config,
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
    rich_zh,
    zh,
)

config.background_color = BG_COLOR


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.34) -> VGroup:
    new_cap = make_caption(text)
    if current is not None:
        scene.play(FadeOut(current, shift=DOWN * 0.05), run_time=0.16)
    scene.play(FadeIn(new_cap, shift=UP * 0.07), run_time=run_time)
    return new_cap


def _fit_w(mob, max_w: float):
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    return mob


def _fixed_w_card(
    inner: VGroup,
    width: float,
    border_color: str,
    pad_x: float = 0.24,
    pad_y: float = 0.13,
    fill_opacity: float = 0.88,
) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=fill_opacity,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.07, pad_y: float = 0.036) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.92,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 1: 开篇主标题（融入 §3-1 引言）+ 1D 切像 vs 2D 高斯映射 + 四步路线图
# ===========================================================================
class Act1GaussMapIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.45)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 3 章 3-2 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("高斯映射的定义及其基本性质", font_size=50, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_sub = zh("The Definition of the Gauss Map and Its Fundamental Properties", font_size=19, color=C_MUTED)
        rule_line = Line(LEFT * 4.4, RIGHT * 4.4, stroke_color=C_GOLD, stroke_width=2.2, stroke_opacity=0.85)
        hook = rich_zh(
            r"第 3 章核心问题：如何定量刻画曲面 $S$ 在点 $p$ 附近偏离切平面 $T_p(S)$ 的快慢？",
            font_size=22,
            color=WHITE,
            math_color=C_GOLD,
        )
        title_grp = VGroup(series_tag, main_title, en_sub, rule_line, hook).arrange(DOWN, buff=0.22)
        title_grp.move_to(UP * 0.25)

        self.play(FadeIn(series_tag, shift=DOWN * 0.12), run_time=0.45)
        self.play(Write(main_title), run_time=0.95)
        self.play(FadeIn(en_sub), Create(rule_line), run_time=0.50)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.55)
        self.wait(1.45)
        self.play(FadeOut(title_grp, shift=UP * 0.25), run_time=0.55)

        # ---- Phase 2: Side-by-side 1D tangent indicatrix vs 2D Gauss map ----
        header = make_header(r"一、从曲线到曲面：如何测量“弯曲”？")
        self.play(FadeIn(header), run_time=0.36)
        cap = _swap_caption(
            self,
            None,
            r"回顾第 1 章：曲线的弯曲由单位切向量 $\mathbf{t}(s)$ 在单位圆上的转动速率 $\|\mathbf{t}'(s)\|=\kappa$ 刻画。",
        )

        # Left card: 1D curve tangent map t: I -> S^1
        l_card = RoundedRectangle(
            corner_radius=0.16,
            width=6.05,
            height=4.85,
            fill_color=C_PANEL_BG,
            fill_opacity=0.88,
            stroke_color=C_BLUE,
            stroke_width=1.6,
        ).move_to(LEFT * 3.25 + UP * 0.08)
        l_ttl = rich_zh(r"第 1 章 · 曲线：切向量映射 $\mathbf{t}: I \to S^1$", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD")
        l_ttl.move_to(l_card.get_top() + DOWN * 0.34)

        crv_ctr = l_card.get_center() + LEFT * 1.35 + DOWN * 0.10
        s_tracker = ValueTracker(-1.15)

        def _crv_pt(t: float) -> np.ndarray:
            return crv_ctr + np.array([0.92 * t, 0.56 * np.sin(1.25 * t) + 0.16 * t * t - 0.15, 0.0])

        def _crv_tan(t: float) -> np.ndarray:
            dx = 0.92
            dy = 0.56 * 1.25 * np.cos(1.25 * t) + 0.32 * t
            v = np.array([dx, dy, 0.0])
            return v / float(np.linalg.norm(v))

        curve_1d = ParametricFunction(_crv_pt, t_range=[-1.35, 1.35], color=C_BLUE, stroke_width=3.6)
        circ_ctr = l_card.get_center() + RIGHT * 1.68 + DOWN * 0.05
        unit_c = Circle(radius=0.92, color=C_TEAL, stroke_width=2.2).move_to(circ_ctr)
        s1_lbl = MathTex(r"S^1", font_size=22, color=C_TEAL).next_to(unit_c, UP, buff=0.08)
        mid_arr1 = Arrow(
            l_card.get_center() + LEFT * 0.05 + UP * 1.26,
            l_card.get_center() + RIGHT * 0.88 + UP * 1.26,
            buff=0,
            color=C_GOLD,
            stroke_width=2.4,
            tip_length=0.11,
        )
        mid_lbl1 = MathTex(r"\mathbf{t}(s)", font_size=20, color=C_GOLD).next_to(mid_arr1, UP, buff=0.05)

        p_dot = always_redraw(lambda: Dot(_crv_pt(s_tracker.get_value()), radius=0.085, color=C_GOLD))
        t_arr_crv = always_redraw(
            lambda: Arrow(
                _crv_pt(s_tracker.get_value()),
                _crv_pt(s_tracker.get_value()) + 0.92 * _crv_tan(s_tracker.get_value()),
                buff=0,
                color=C_RED,
                stroke_width=3.5,
                tip_length=0.13,
            )
        )
        t_arr_s1 = always_redraw(
            lambda: Arrow(
                circ_ctr,
                circ_ctr + 0.92 * _crv_tan(s_tracker.get_value()),
                buff=0,
                color=C_RED,
                stroke_width=3.5,
                tip_length=0.13,
            )
        )
        t_tip_s1 = always_redraw(
            lambda: Dot(circ_ctr + 0.92 * _crv_tan(s_tracker.get_value()), radius=0.075, color=C_GOLD)
        )
        l_eq = MathTex(r"\kappa(s) = \|\mathbf{t}'(s)\|", font_size=28, color=C_GOLD)
        l_eq.move_to(l_card.get_bottom() + UP * 0.56)
        l_note = rich_zh(r"切线唯一 $\implies$ 追踪 $\mathbf{t}$ 的转动", font_size=14.5, color=C_MUTED)
        l_note.next_to(l_eq, DOWN, buff=0.08)

        # Right card: 2D surface Gauss map N: S -> S^2
        r_card = RoundedRectangle(
            corner_radius=0.16,
            width=6.05,
            height=4.85,
            fill_color=C_PANEL_BG,
            fill_opacity=0.88,
            stroke_color=C_GOLD,
            stroke_width=1.6,
        ).move_to(RIGHT * 3.25 + UP * 0.08)
        r_ttl = rich_zh(r"第 3 章 · 曲面：高斯映射 $N: S \to S^2$", font_size=16.5, color=C_GOLD, weight="BOLD")
        r_ttl.move_to(r_card.get_top() + DOWN * 0.34)

        surf_ctr = r_card.get_center() + LEFT * 1.16 + DOWN * 0.28
        u_tracker = ValueTracker(-0.88)

        def _dome_pt(u: float) -> np.ndarray:
            return surf_ctr + np.array([1.08 * u, 0.62 - 0.52 * u * u, 0.0])

        def _dome_nrm(u: float) -> np.ndarray:
            # Outward upward normal to y = 0.62 - 0.52 u^2, x = 1.08 u
            tx = 1.08
            ty = -1.04 * u
            n = np.array([-ty, tx, 0.0])
            return n / float(np.linalg.norm(n))

        dome_fill = Polygon(
            *[_dome_pt(u) for u in np.linspace(-1.2, 1.2, 41)],
            surf_ctr + np.array([1.30, -0.55, 0.0]),
            surf_ctr + np.array([-1.30, -0.55, 0.0]),
            fill_color=C_BLUE,
            fill_opacity=0.22,
            stroke_width=0,
        )
        dome_arc = ParametricFunction(_dome_pt, t_range=[-1.2, 1.2], color=C_BLUE_LIGHT, stroke_width=3.6)
        dome_rib = ParametricFunction(
            lambda u: surf_ctr + np.array([1.08 * u, 0.22 - 0.42 * u * u, 0.0]),
            t_range=[-1.15, 1.15],
            color=C_BLUE,
            stroke_width=1.4,
            stroke_opacity=0.55,
        )
        s2_ctr = r_card.get_center() + RIGHT * 1.68 + DOWN * 0.05
        s2_circ = Circle(radius=0.92, color=C_GREEN, stroke_width=2.2, fill_color=C_GREEN, fill_opacity=0.10).move_to(s2_ctr)
        s2_eq_el = Ellipse(width=1.84, height=0.44, color=C_GREEN, stroke_width=1.3, stroke_opacity=0.60).move_to(s2_ctr)
        s2_lbl = MathTex(r"S^2", font_size=22, color=C_GREEN).next_to(s2_circ, UP, buff=0.08)
        mid_arr2 = Arrow(
            r_card.get_center() + LEFT * 0.05 + UP * 1.26,
            r_card.get_center() + RIGHT * 0.88 + UP * 1.26,
            buff=0,
            color=C_GOLD,
            stroke_width=2.4,
            tip_length=0.11,
        )
        mid_lbl2 = MathTex(r"N(p)", font_size=20, color=C_GOLD).next_to(mid_arr2, UP, buff=0.05)

        q_dot = always_redraw(lambda: Dot(_dome_pt(u_tracker.get_value()), radius=0.085, color=C_GOLD))
        q_tline = always_redraw(
            lambda: Line(
                _dome_pt(u_tracker.get_value()) - 0.56 * np.array([_dome_nrm(u_tracker.get_value())[1], -_dome_nrm(u_tracker.get_value())[0], 0.0]),
                _dome_pt(u_tracker.get_value()) + 0.56 * np.array([_dome_nrm(u_tracker.get_value())[1], -_dome_nrm(u_tracker.get_value())[0], 0.0]),
                color=C_GOLD,
                stroke_width=2.4,
            )
        )
        n_arr_surf = always_redraw(
            lambda: Arrow(
                _dome_pt(u_tracker.get_value()),
                _dome_pt(u_tracker.get_value()) + 0.78 * _dome_nrm(u_tracker.get_value()),
                buff=0,
                color=C_GREEN,
                stroke_width=3.5,
                tip_length=0.13,
            )
        )
        n_arr_s2 = always_redraw(
            lambda: Arrow(
                s2_ctr,
                s2_ctr + 0.92 * _dome_nrm(u_tracker.get_value()),
                buff=0,
                color=C_GREEN,
                stroke_width=3.5,
                tip_length=0.13,
            )
        )
        n_tip_s2 = always_redraw(
            lambda: Dot(s2_ctr + 0.92 * _dome_nrm(u_tracker.get_value()), radius=0.075, color=C_GOLD)
        )
        r_eq = MathTex(r"dN_p: T_p(S) \longrightarrow T_p(S)", font_size=26, color=C_GOLD)
        r_eq.move_to(r_card.get_bottom() + UP * 0.56)
        r_note = rich_zh(r"切方向有无穷多 $\implies$ 改追唯一法向 $N$", font_size=14.5, color=C_MUTED)
        r_note.next_to(r_eq, DOWN, buff=0.08)

        self.play(
            FadeIn(l_card),
            FadeIn(l_ttl),
            Create(curve_1d),
            Create(unit_c),
            FadeIn(s1_lbl),
            FadeIn(mid_arr1, mid_lbl1),
            FadeIn(p_dot, t_arr_crv, t_arr_s1, t_tip_s1),
            FadeIn(l_eq, l_note),
            run_time=0.95,
        )
        self.play(s_tracker.animate.set_value(1.15), run_time=2.0, rate_func=smooth)

        cap = _swap_caption(
            self,
            cap,
            r"曲面上过一点有整张切平面！高斯的天才想法：追踪唯一的单位法向量 $N(p) \in S^2$ 的变化率 $dN_p$！",
        )
        self.play(
            FadeIn(r_card),
            FadeIn(r_ttl),
            FadeIn(dome_fill),
            Create(dome_arc),
            Create(dome_rib),
            Create(s2_circ),
            Create(s2_eq_el),
            FadeIn(s2_lbl),
            FadeIn(mid_arr2, mid_lbl2),
            FadeIn(q_dot, q_tline, n_arr_surf, n_arr_s2, n_tip_s2),
            FadeIn(r_eq, r_note),
            run_time=0.95,
        )
        self.play(u_tracker.animate.set_value(0.88), run_time=2.2, rate_func=smooth)
        self.wait(1.15)

        p_dot.clear_updaters()
        t_arr_crv.clear_updaters()
        t_arr_s1.clear_updaters()
        t_tip_s1.clear_updaters()
        q_dot.clear_updaters()
        q_tline.clear_updaters()
        n_arr_surf.clear_updaters()
        n_arr_s2.clear_updaters()
        n_tip_s2.clear_updaters()

        compare_grp = VGroup(
            l_card, l_ttl, curve_1d, unit_c, s1_lbl, mid_arr1, mid_lbl1,
            p_dot, t_arr_crv, t_arr_s1, t_tip_s1, l_eq, l_note,
            r_card, r_ttl, dome_fill, dome_arc, dome_rib, s2_circ, s2_eq_el, s2_lbl,
            mid_arr2, mid_lbl2, q_dot, q_tline, n_arr_surf, n_arr_s2, n_tip_s2, r_eq, r_note,
        )
        self.play(FadeOut(compare_grp), run_time=0.45)

        # ---- Phase 3: 4-step roadmap ----
        cap = _swap_caption(
            self,
            cap,
            r"本节四步路线图：从高斯映射出发，一口气建立整套曲面外蕴曲率理论与经典手算！",
        )
        steps_data = [
            ("STEP 1", "高斯映射与微分", r"$N: S \to S^2$ 与 $dN_p$" + "\n平面·球·柱·马鞍实景", C_BLUE),
            ("STEP 2", "自伴性与 $\\mathrm{II}_p$", r"命题 1：$dN_p$ 自伴" + "\n法曲率与 Meusnier 定理", C_GREEN),
            ("STEP 3", "主曲率与 $K, H$", r"Euler · Rodrigues 公式" + "\n老熟人抛物面精确手算", C_GOLD),
            ("STEP 4", "点分类与几何定理", r"四类点 · 环面 · 猴鞍" + "\n全脐点定理 · Dupin 标线", C_PURPLE),
        ]
        step_cards = VGroup()
        for tag_s, ttl_s, body_s, col in steps_data:
            t_tag = zh(tag_s, font_size=14, color=col, weight="BOLD")
            t_ttl = rich_zh(ttl_s, font_size=18, color=WHITE, weight="BOLD") if "$" in ttl_s else zh(ttl_s, font_size=18, color=WHITE, weight="BOLD")
            sep = Line(LEFT * 1.15, RIGHT * 1.15, stroke_color=col, stroke_width=1.6, stroke_opacity=0.7)
            t_body = rich_zh(body_s, font_size=14, color=C_MUTED, aligned_edge=ORIGIN)
            inner = VGroup(t_tag, t_ttl, sep, t_body).arrange(DOWN, buff=0.16)
            _fit_w(inner, 2.55)
            box = RoundedRectangle(
                corner_radius=0.16,
                width=2.92,
                height=3.05,
                fill_color=C_PANEL_BG,
                fill_opacity=0.90,
                stroke_color=col,
                stroke_width=1.75,
            )
            inner.move_to(box.get_center())
            step_cards.add(VGroup(box, inner))
        step_cards.arrange(RIGHT, buff=0.38).move_to(UP * 0.12)

        arrows = VGroup(
            *[
                Arrow(
                    step_cards[i].get_right() + RIGHT * 0.03,
                    step_cards[i + 1].get_left() + LEFT * 0.03,
                    buff=0,
                    color=C_GOLD,
                    stroke_width=2.4,
                    tip_length=0.11,
                )
                for i in range(3)
            ]
        )
        for i in range(4):
            if i == 0:
                self.play(FadeIn(step_cards[i], shift=UP * 0.15), run_time=0.40)
            else:
                self.play(Create(arrows[i - 1]), FadeIn(step_cards[i], shift=UP * 0.15), run_time=0.40)
        self.wait(1.9)
        self.play(FadeOut(VGroup(step_cards, arrows, header, cap, plane)), run_time=0.48)


# ===========================================================================
# Act 3: 定义 1（高斯映射 N、微分 dN_p、定向反转）+ 经典四例剖面速览
# ===========================================================================
class Act3DefAndExamples2D(Scene):
    def construct(self):
        header = make_header(r"三、定义 1：$N$、$dN_p$ 与四个经典例子")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"给定可定向正则曲面 $S$ 的一个定向 $N$，就把每点 $p\in S$ 映到单位球面上的点 $N(p)\in S^2$。",
        )

        # ---- Top two definition cards ----
        d1_inner = VGroup(
            rich_zh(r"定义 1 · 高斯映射（Gauss Map）", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"N: S \longrightarrow S^2, \qquad N(\mathbf{x}(u,v)) = \frac{\mathbf{x}_u \wedge \mathbf{x}_v}{\|\mathbf{x}_u \wedge \mathbf{x}_v\|}", font_size=24, color=WHITE),
            rich_zh(r"• 局部正则性保证 $\mathbf{x}_u \wedge \mathbf{x}_v \neq \mathbf{0}$，故 $N$ 是 $C^\infty$ 可微映射", font_size=13.6, color=C_MUTED),
            rich_zh(r"• 任何正则曲面皆可局部定义 $N$；整体定义 $\iff S$ 可定向（§2-6）", font_size=13.6, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        card_d1 = _fixed_w_card(d1_inner, width=6.28, border_color=C_BLUE, pad_y=0.16)

        d2_inner = VGroup(
            rich_zh(r"微分 $dN_p$ 的平行切平面等同", font_size=16.5, color=C_GOLD, weight="BOLD"),
            MathTex(r"T_{N(p)}(S^2) = N(p)^\perp = T_p(S) \implies dN_p: T_p(S) \to T_p(S)", font_size=22.5, color=C_GOLD),
            rich_zh(r"• 沿曲线 $\alpha(t)\subset S$（$\alpha(0)=p,\;\alpha'(0)=v$）：$dN_p(v) = \left.\frac{d}{dt}\right|_{t=0} N(\alpha(t)) = N'(0)$", font_size=13.4, color=WHITE),
            rich_zh(r"• 反转定向 $N \mapsto -N \implies d(-N)_p = -dN_p$（线性算子整体反号！）", font_size=13.4, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        card_d2 = _fixed_w_card(d2_inner, width=6.28, border_color=C_GOLD, pad_y=0.16)

        # Match heights for crisp horizontal symmetry
        max_h = max(card_d1[0].height, card_d2[0].height)
        for c in (card_d1, card_d2):
            c[0].stretch_to_fit_height(max_h)
            c[1].move_to(c[0].get_left() + RIGHT * (0.24 + c[1].width / 2.0))

        top_row = VGroup(card_d1, card_d2).arrange(RIGHT, buff=0.34).move_to(UP * 1.92)
        self.play(FadeIn(card_d1, shift=DOWN * 0.12), run_time=0.65)
        self.wait(0.85)
        cap = _swap_caption(
            self,
            cap,
            r"由于 $T_p(S)$ 与 $T_{N(p)}(S^2)$ 都垂直于同一向量 $N(p)$，平行等同后 $dN_p$ 是 $T_p(S)$ 上的线性自同态！",
        )
        self.play(FadeIn(card_d2, shift=DOWN * 0.12), run_time=0.65)
        self.play(Indicate(d2_inner[1], color=C_GOLD, scale_factor=1.04), run_time=0.55)
        self.wait(0.95)

        # ---- Bottom 4 classic example cards with mini geometric cross-sections ----
        cap = _swap_caption(
            self,
            cap,
            r"立刻用四个经典曲面检验 $N$ 与 $dN_p$：注意球面的内外法向符号，以及马鞍面的正负反向伸缩！",
        )

        cw, ch = 2.98, 3.30
        ex_cards = VGroup()

        # Ex 1: Plane
        b1 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_BLUE, stroke_width=1.5)
        t1 = zh("例 1 · 平面", font_size=16, color=C_BLUE_LIGHT, weight="BOLD").move_to(b1.get_top() + DOWN * 0.28)
        g1_line = Line(LEFT * 1.05, RIGHT * 1.05, color=C_BLUE, stroke_width=3.2).move_to(b1.get_center() + UP * 0.24)
        g1_arrs = VGroup(*[
            Arrow(g1_line.point_from_proportion(p), g1_line.point_from_proportion(p) + UP * 0.62, buff=0, color=C_GREEN, stroke_width=2.6, tip_length=0.10)
            for p in (0.18, 0.50, 0.82)
        ])
        g1_eq = VGroup(
            MathTex(r"N(p) \equiv N_0", font_size=21, color=WHITE),
            MathTex(r"dN_p \equiv 0", font_size=23, color=C_BLUE_LIGHT),
            rich_zh(r"像：$S^2$ 上单点", font_size=13, color=C_MUTED),
        ).arrange(DOWN, buff=0.09).move_to(b1.get_bottom() + UP * 0.78)
        ex_cards.add(VGroup(b1, t1, g1_line, g1_arrs, g1_eq))

        # Ex 2: Sphere S^2_r (with R=5 check)
        b2 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_GREEN, stroke_width=1.5)
        t2 = rich_zh(r"例 2 · 球面 $S^2_r$", font_size=16, color=C_GREEN, weight="BOLD").move_to(b2.get_top() + DOWN * 0.28)
        c2_ctr = b2.get_center() + UP * 0.36
        g2_c = Circle(radius=0.50, color=C_GREEN, stroke_width=2.8, fill_color=C_GREEN, fill_opacity=0.12).move_to(c2_ctr)
        g2_arrs = VGroup(*[
            Arrow(
                c2_ctr + 0.50 * np.array([np.cos(a), np.sin(a), 0.0]),
                c2_ctr + 0.80 * np.array([np.cos(a), np.sin(a), 0.0]),
                buff=0, color=C_GOLD, stroke_width=2.3, tip_length=0.09,
            )
            for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)
        ])
        g2_eq = VGroup(
            MathTex(r"N(p) = \pm \tfrac{1}{r} p", font_size=21, color=WHITE),
            MathTex(r"dN_p(v) = \pm \tfrac{1}{r} v", font_size=22, color=C_GREEN),
            rich_zh(r"外 $+$ 内 $-$；$r=5\Rightarrow \pm\tfrac{1}{5}v$", font_size=12.6, color=C_GOLD),
        ).arrange(DOWN, buff=0.08).move_to(b2.get_bottom() + UP * 0.78)
        ex_cards.add(VGroup(b2, t2, g2_c, g2_arrs, g2_eq))

        # Ex 3: Cylinder x^2+y^2=R^2
        b3 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_TEAL, stroke_width=1.5)
        t3 = rich_zh(r"例 3 · 圆柱面 $R$", font_size=16, color=C_TEAL, weight="BOLD").move_to(b3.get_top() + DOWN * 0.28)
        c3_ctr = b3.get_center() + UP * 0.44
        g3_top = Ellipse(width=1.18, height=0.28, color=C_TEAL, stroke_width=2.2).move_to(c3_ctr + UP * 0.42)
        g3_bot = Ellipse(width=1.18, height=0.28, color=C_TEAL, stroke_width=2.2).move_to(c3_ctr + DOWN * 0.42)
        g3_l = Line(c3_ctr + LEFT * 0.59 + DOWN * 0.42, c3_ctr + LEFT * 0.59 + UP * 0.42, color=C_TEAL, stroke_width=2.4)
        g3_r = Line(c3_ctr + RIGHT * 0.59 + DOWN * 0.42, c3_ctr + RIGHT * 0.59 + UP * 0.42, color=C_TEAL, stroke_width=2.4)
        g3_arrs = VGroup(
            Arrow(c3_ctr + RIGHT * 0.59 + UP * 0.16, c3_ctr + RIGHT * 1.02 + UP * 0.16, buff=0, color=C_GREEN, stroke_width=2.4, tip_length=0.09),
            Arrow(c3_ctr + RIGHT * 0.59 + DOWN * 0.16, c3_ctr + RIGHT * 1.02 + DOWN * 0.16, buff=0, color=C_GREEN, stroke_width=2.4, tip_length=0.09),
            Arrow(c3_ctr + LEFT * 0.59, c3_ctr + LEFT * 1.02, buff=0, color=C_GREEN, stroke_width=2.4, tip_length=0.09),
        )
        g3_eq = VGroup(
            MathTex(r"dN(e_z) = \mathbf{0}", font_size=20.5, color=WHITE),
            MathTex(r"dN(e_\theta) = \pm \tfrac{1}{R} e_\theta", font_size=21, color=C_TEAL),
            rich_zh(r"像：$S^2$ 赤道圆 $S^1$", font_size=13, color=C_MUTED),
        ).arrange(DOWN, buff=0.08).move_to(b3.get_bottom() + UP * 0.78)
        ex_cards.add(VGroup(b3, t3, g3_top, g3_bot, g3_l, g3_r, g3_arrs, g3_eq))

        # Ex 4: Hyperbolic paraboloid z = y^2 - x^2 at origin
        b4 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_RED, stroke_width=1.5)
        t4 = rich_zh(r"例 4 · $z=y^2-x^2$", font_size=15.5, color=C_RED, weight="BOLD").move_to(b4.get_top() + DOWN * 0.28)
        c4_ctr = b4.get_center() + UP * 0.44
        g4_up = ParametricFunction(lambda s: c4_ctr + np.array([0.85 * s, 0.34 * s * s, 0.0]), t_range=[-1, 1], color=C_GREEN, stroke_width=2.8)
        g4_dn = ParametricFunction(lambda s: c4_ctr + np.array([0.85 * s, -0.34 * s * s, 0.0]), t_range=[-1, 1], color=C_RED, stroke_width=2.8)
        g4_n0 = Arrow(c4_ctr, c4_ctr + UP * 0.55, buff=0, color=WHITE, stroke_width=2.2, tip_length=0.08)
        g4_nr_up = Arrow(c4_ctr + np.array([0.62, 0.18, 0.0]), c4_ctr + np.array([0.34, 0.62, 0.0]), buff=0, color=C_GREEN, stroke_width=2.2, tip_length=0.08)
        g4_nr_dn = Arrow(c4_ctr + np.array([0.62, -0.18, 0.0]), c4_ctr + np.array([0.92, 0.26, 0.0]), buff=0, color=C_RED, stroke_width=2.2, tip_length=0.08)
        g4_eq = VGroup(
            MathTex(r"dN_0(e_1) = +2e_1", font_size=20, color=C_RED),
            MathTex(r"dN_0(e_2) = -2e_2", font_size=20, color=C_GREEN),
            rich_zh(r"原点 $(0,0,0)$ 向上法向", font_size=12.6, color=C_MUTED),
        ).arrange(DOWN, buff=0.08).move_to(b4.get_bottom() + UP * 0.78)
        ex_cards.add(VGroup(b4, t4, g4_up, g4_dn, g4_n0, g4_nr_up, g4_nr_dn, g4_eq))

        ex_cards.arrange(RIGHT, buff=0.31).move_to(DOWN * 1.18)

        for i in range(4):
            self.play(FadeIn(ex_cards[i], shift=UP * 0.16), run_time=0.48)
        self.wait(1.0)

        # Quick highlight on Example 4's opposite-sign twist
        cap = _swap_caption(
            self,
            cap,
            r"看例 4：沿 $y$ 轴上弯，法向朝内倾（$-2e_2$）；沿 $x$ 轴下弯，法向朝外倒（$+2e_1$）！下一幕 3D 亲眼看！",
        )
        self.play(Indicate(ex_cards[3][0], color=C_GOLD, scale_factor=1.02), run_time=0.65)
        self.wait(1.9)
        self.play(FadeOut(VGroup(top_row, ex_cards, header, cap)), run_time=0.45)


# ===========================================================================
# Act 5: 命题 1 严格证明（dN_p 自伴）+ 斜交基矩阵不对称反例（左图右算）
# ===========================================================================
class Act5SelfAdjointProof(Scene):
    def construct(self):
        header = make_header(r"五、命题 1：$dN_p$ 的自伴性证明与斜交基陷阱")
        self.play(FadeIn(header), run_time=0.35)

        # ---- PHASE 1: Rigorous proof of self-adjointness ----
        cap = _swap_caption(
            self,
            None,
            r"命题 1 是整个曲面曲率理论的代数基石：$dN_p$ 在切平面内积下永远是自伴线性算子！",
        )

        # Left visual: curved patch (u,v) loop closing x_uv = x_vu + normal N perpendicular to x_u, x_v
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.65, height=5.15,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(LEFT * 3.52 + UP * 0.02)
        l_title = rich_zh(r"几何机理：光滑曲面混合偏导闭环 $\mathbf{x}_{uv}=\mathbf{x}_{vu}$", font_size=14.6, color=C_BLUE_LIGHT, weight="BOLD")
        l_title.move_to(l_box.get_top() + DOWN * 0.30)

        o_pt = l_box.get_center() + LEFT * 1.45 + DOWN * 1.15
        du = np.array([2.45, 0.36, 0.0])
        dv = np.array([0.82, 1.82, 0.0])
        bend = np.array([0.16, 0.28, 0.0])

        def _patch_map(u: float, v: float) -> np.ndarray:
            return o_pt + u * du + v * dv - 0.18 * (u * u + v * v) * UP + u * v * bend

        grid_lines = VGroup()
        for t in np.linspace(0, 1, 5):
            grid_lines.add(ParametricFunction(lambda s, vv=t: _patch_map(s, vv), t_range=[0, 1], color=C_BLUE, stroke_width=1.2, stroke_opacity=0.45))
            grid_lines.add(ParametricFunction(lambda s, uu=t: _patch_map(uu, s), t_range=[0, 1], color=C_BLUE, stroke_width=1.2, stroke_opacity=0.45))

        path_uv_1 = ParametricFunction(lambda s: _patch_map(s, 0), t_range=[0, 1], color=C_RED, stroke_width=3.8)
        path_uv_2 = ParametricFunction(lambda s: _patch_map(1, s), t_range=[0, 1], color=C_RED, stroke_width=3.2)
        path_vu_1 = ParametricFunction(lambda s: _patch_map(0, s), t_range=[0, 1], color=C_GREEN, stroke_width=3.8)
        path_vu_2 = ParametricFunction(lambda s: _patch_map(s, 1), t_range=[0, 1], color=C_GREEN, stroke_width=3.2)

        p0_d = Dot(_patch_map(0, 0), radius=0.08, color=C_GOLD)
        p11_d = glowing_dot(_patch_map(1, 1), color=C_GOLD, radius=0.075)
        n_0 = Arrow(_patch_map(0, 0), _patch_map(0, 0) + np.array([-0.24, 1.04, 0.0]), buff=0, color=C_PURPLE, stroke_width=3.2, tip_length=0.11)
        n_u_a = Arrow(_patch_map(1, 0), _patch_map(1, 0) + np.array([0.08, 1.02, 0.0]), buff=0, color=C_PURPLE, stroke_width=2.8, tip_length=0.10)
        n_v_a = Arrow(_patch_map(0, 1), _patch_map(0, 1) + np.array([-0.42, 0.96, 0.0]), buff=0, color=C_PURPLE, stroke_width=2.8, tip_length=0.10)

        lbl_xu = _pill(MathTex(r"\mathbf{x}_u", font_size=21, color=C_RED), C_RED).move_to(_patch_map(0.54, 0) + DOWN * 0.34)
        lbl_xv = _pill(MathTex(r"\mathbf{x}_v", font_size=21, color=C_GREEN), C_GREEN).move_to(_patch_map(0, 0.52) + RIGHT * 0.42)
        lbl_n0 = MathTex(r"N", font_size=21, color=C_PURPLE).next_to(n_0.get_end(), UP, buff=0.06)
        lbl_nu = MathTex(r"N + N_u du", font_size=15, color=C_PURPLE).next_to(n_u_a.get_end(), LEFT, buff=0.07)
        lbl_nv = MathTex(r"N + N_v dv", font_size=15, color=C_PURPLE).next_to(n_v_a.get_end(), LEFT, buff=0.05)
        lbl_meet = _pill(MathTex(r"\mathbf{x}_{uv} = \mathbf{x}_{vu}", font_size=20, color=C_GOLD), C_GOLD).move_to(_patch_map(1, 1) + UP * 0.42 + LEFT * 0.15)
        ortho_badge = _pill(MathTex(r"\langle N, \mathbf{x}_u\rangle = \langle N, \mathbf{x}_v\rangle \equiv 0", font_size=17, color=C_BLUE_LIGHT), C_BLUE)
        ortho_badge.move_to(l_box.get_bottom() + UP * 0.42)

        # Right column: statement + step-by-step rigorous proof
        stmt_inner = VGroup(
            rich_zh(r"命题 1（$dN_p$ 的自伴性）", font_size=16, color=C_GOLD, weight="BOLD"),
            MathTex(r"\langle dN_p(w_1),\, w_2 \rangle = \langle w_1,\, dN_p(w_2) \rangle \quad (\forall\, w_1, w_2 \in T_p(S))", font_size=21.5, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        stmt_card = _fixed_w_card(stmt_inner, width=6.62, border_color=C_GOLD, pad_y=0.14)

        p_step1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 只需在局部坐标基 $\{\mathbf{x}_u, \mathbf{x}_v\}$ 上验证（由双线性）：", font_size=13.5, color=C_BLUE_LIGHT),
                MathTex(r"dN_p(\mathbf{x}_u) = N_u, \qquad dN_p(\mathbf{x}_v) = N_v", font_size=21, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_PANEL_BORDER, pad_y=0.10,
        )
        p_step2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 对正交恒等式 $\langle N, \mathbf{x}_u\rangle \equiv 0$ 关于 $v$ 求偏导：", font_size=13.5, color=C_RED),
                MathTex(r"\langle N_v, \mathbf{x}_u\rangle + \langle N, \mathbf{x}_{uv}\rangle = 0 \implies \langle N_v, \mathbf{x}_u\rangle = -\langle N, \mathbf{x}_{uv}\rangle", font_size=19.5, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_RED, pad_y=0.10,
        )
        p_step3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 对正交恒等式 $\langle N, \mathbf{x}_v\rangle \equiv 0$ 关于 $u$ 求偏导：", font_size=13.5, color=C_GREEN),
                MathTex(r"\langle N_u, \mathbf{x}_v\rangle + \langle N, \mathbf{x}_{vu}\rangle = 0 \implies \langle N_u, \mathbf{x}_v\rangle = -\langle N, \mathbf{x}_{vu}\rangle", font_size=19.5, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_GREEN, pad_y=0.10,
        )
        p_step4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 由 $C^\infty$ 光滑性（Schwarz 定理），$\mathbf{x}_{uv} = \mathbf{x}_{vu}$，立即得：", font_size=13.5, color=C_GOLD, weight="BOLD"),
                MathTex(r"\langle dN_p(\mathbf{x}_u),\, \mathbf{x}_v\rangle = \langle N_u, \mathbf{x}_v\rangle = \langle N_v, \mathbf{x}_u\rangle = \langle \mathbf{x}_u,\, dN_p(\mathbf{x}_v)\rangle \quad \square", font_size=18.8, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_GOLD, pad_y=0.11,
        )
        r_col = VGroup(stmt_card, p_step1, p_step2, p_step3, p_step4).arrange(DOWN, buff=0.14)
        r_col.move_to(RIGHT * 3.12 + UP * 0.02)

        self.play(FadeIn(l_box), FadeIn(l_title), FadeIn(stmt_card, shift=DOWN * 0.10), run_time=0.65)
        self.play(Create(grid_lines), FadeIn(p0_d, n_0, lbl_n0, ortho_badge), run_time=0.65)
        self.play(FadeIn(p_step1, shift=LEFT * 0.10), run_time=0.50)

        cap = _swap_caption(
            self,
            cap,
            r"先沿 $u$ 再沿 $v$：对 $\langle N,\mathbf{x}_u\rangle = 0$ 求 $v$ 偏导，把法向导数转移到二阶偏导 $\mathbf{x}_{uv}$ 上！",
        )
        self.play(Create(path_uv_1), FadeIn(lbl_xu, n_u_a, lbl_nu), run_time=0.60)
        self.play(Create(path_uv_2), FadeIn(p_step2, shift=LEFT * 0.10), run_time=0.60)
        self.wait(0.65)

        cap = _swap_caption(
            self,
            cap,
            r"交换次序：对 $\langle N,\mathbf{x}_v\rangle = 0$ 求 $u$ 偏导，得到 $-\langle N,\mathbf{x}_{vu}\rangle$。",
        )
        self.play(Create(path_vu_1), FadeIn(lbl_xv, n_v_a, lbl_nv), run_time=0.60)
        self.play(Create(path_vu_2), FadeIn(p_step3, shift=LEFT * 0.10), run_time=0.60)
        self.wait(0.65)

        cap = _swap_caption(
            self,
            cap,
            r"由于 $\mathbf{x}$ 光滑，$\mathbf{x}_{uv}=\mathbf{x}_{vu}$ 两条路径完美闭合——自伴性证毕！",
        )
        self.play(FadeIn(p11_d), FadeIn(lbl_meet), FadeIn(p_step4, shift=LEFT * 0.10), run_time=0.65)
        self.play(Indicate(lbl_meet, color=C_GOLD, scale_factor=1.08), run_time=0.55)
        self.wait(1.7)

        phase1_grp = VGroup(
            l_box, l_title, grid_lines, path_uv_1, path_uv_2, path_vu_1, path_vu_2,
            p0_d, p11_d, n_0, n_u_a, n_v_a, lbl_xu, lbl_xv, lbl_n0, lbl_nu, lbl_nv,
            lbl_meet, ortho_badge, r_col,
        )
        self.play(FadeOut(phase1_grp), run_time=0.42)

        # ---- PHASE 2: Crucial Trap! Self-adjoint != symmetric matrix in oblique basis ----
        cap = _swap_caption(
            self,
            cap,
            r"高频误区警告！“自伴”只在标准正交基下矩阵对称；换到斜交基，矩阵可以不对称！来手算验证！",
        )

        trap_l = RoundedRectangle(
            corner_radius=0.16, width=5.95, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_PURPLE, stroke_width=1.6,
        ).move_to(LEFT * 3.38 + UP * 0.02)
        tl_ttl = rich_zh(r"真实比例：$T_0(S)$ 上的正交基 vs 斜交基", font_size=15, color=C_PURPLE, weight="BOLD")
        tl_ttl.move_to(trap_l.get_top() + DOWN * 0.30)

        sc = 0.88
        orig = trap_l.get_center() + LEFT * 1.15 + DOWN * 1.65
        ax_x = Arrow(orig + LEFT * 0.5, orig + RIGHT * 3.4, buff=0, color=AXIS_COLOR, stroke_width=1.6, tip_length=0.10)
        ax_y = Arrow(orig + DOWN * 0.35, orig + UP * 3.25, buff=0, color=AXIS_COLOR, stroke_width=1.6, tip_length=0.10)
        sub_grid = VGroup()
        for k in range(1, 4):
            sub_grid.add(DashedLine(orig + RIGHT * k * sc, orig + RIGHT * k * sc + UP * 3.05 * sc, color=AXIS_COLOR, stroke_width=0.8, stroke_opacity=0.35))
            sub_grid.add(DashedLine(orig + UP * k * sc, orig + UP * k * sc + RIGHT * 3.15 * sc, color=AXIS_COLOR, stroke_width=0.8, stroke_opacity=0.35))

        # b1 = (1,0), b2 = (1,1), A b1 = (1,0), A b2 = (1,3) where A = -dN_0 = diag(1,3)
        vec_b1 = Arrow(orig, orig + sc * np.array([1.0, 0.0, 0.0]), buff=0, color=C_RED, stroke_width=4.2, tip_length=0.13)
        vec_b2 = Arrow(orig, orig + sc * np.array([1.0, 1.0, 0.0]), buff=0, color=C_GREEN, stroke_width=4.2, tip_length=0.13)
        vec_ab2 = Arrow(orig, orig + sc * np.array([1.0, 3.0, 0.0]), buff=0, color=C_GOLD, stroke_width=4.2, tip_length=0.13)
        # Decompose (1,3) = 3 b2 - 2 b1
        vec_3b2 = DashedLine(orig, orig + sc * np.array([3.0, 3.0, 0.0]), color=C_GREEN, stroke_width=2.0, dash_length=0.08)
        vec_m2b1 = Arrow(orig + sc * np.array([3.0, 3.0, 0.0]), orig + sc * np.array([1.0, 3.0, 0.0]), buff=0, color=C_RED, stroke_width=2.8, tip_length=0.11)
        # Shared x-projection = 1 for inner product with b1=(1,0)!
        proj_line = DashedLine(orig + sc * np.array([1.0, 3.0, 0.0]), orig + sc * np.array([1.0, 0.0, 0.0]), color=C_BLUE_LIGHT, stroke_width=2.2, dash_length=0.07)

        lb1 = _pill(MathTex(r"b_1=(1,0)", font_size=15, color=C_RED), C_RED).next_to(vec_b1, DOWN, buff=0.12)
        lb2 = _pill(MathTex(r"b_2=(1,1)", font_size=15, color=C_GREEN), C_GREEN).move_to(orig + sc * np.array([1.72, 0.92, 0.0]))
        lab2 = _pill(MathTex(r"A b_2=(1,3)", font_size=15, color=C_GOLD), C_GOLD).move_to(orig + sc * np.array([-0.68, 2.95, 0.0]))
        l3b2 = MathTex(r"3b_2=(3,3)", font_size=14, color=C_GREEN).move_to(orig + sc * np.array([3.02, 2.52, 0.0]))
        lm2b1 = MathTex(r"-2b_1", font_size=15, color=C_RED).next_to(vec_m2b1, UP, buff=0.06)
        l_proj = _pill(rich_zh(r"同在 $x=1$ 上！", font_size=12.5, color=C_BLUE_LIGHT), C_BLUE).move_to(orig + sc * np.array([1.72, 2.48, 0.0]))

        # Right column worked equations
        tr_c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"曲面 $z = \frac{1}{2}(x^2 + 3y^2)$ 在原点 $p=(0,0,0)$（记 $A=-dN_0$）", font_size=13.5, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"N(x,y) = \frac{(-x,-3y,1)}{\sqrt{1+x^2+9y^2}} \implies [A]_{\{e_1,e_2\}} = \begin{pmatrix} 1 & 0 \\ 0 & 3 \end{pmatrix}", font_size=19, color=WHITE),
                rich_zh(r"在标准正交基 $\{e_1, e_2\}$ 下，矩阵对称！", font_size=12.8, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
            width=6.35, border_color=C_BLUE, pad_y=0.12,
        )
        ab1_eq = MathTex(r"A b_1 = (1,0) = ", r"1", r"b_1 + ", r"0", r"b_2", font_size=20, color=WHITE)
        ab1_eq[1].set_color(C_RED)
        ab1_eq[3].set_color(C_GREEN)
        ab2_eq = MathTex(r"A b_2 = (1,3) = ", r"-2", r"b_1 + ", r"3", r"b_2 \implies M := [A]_{\{b_1,b_2\}} = \begin{pmatrix} 1 & -2 \\ 0 & 3 \end{pmatrix}", font_size=18.2, color=C_GOLD)
        ab2_eq[1].set_color(C_RED)
        ab2_eq[3].set_color(C_GREEN)
        tr_c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"改取斜交基 $b_1=(1,0)$、$b_2=(1,1)$（夹角 $45^\circ$）：", font_size=13.5, color=C_RED, weight="BOLD"),
                ab1_eq,
                ab2_eq,
                rich_zh(r"$M \neq M^T$！矩阵不再对称！", font_size=13.5, color=C_RED, weight="BOLD"),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            width=6.35, border_color=C_RED, pad_y=0.12,
        )
        tr_c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"但用真实内积（第一基本形式 $G$）一算，仍然严格自伴：", font_size=13.5, color=C_GREEN, weight="BOLD"),
                MathTex(r"\langle A b_1,\, b_2\rangle = (1,0)\cdot(1,1) = \mathbf{1}", font_size=20.5, color=C_BLUE_LIGHT),
                MathTex(r"\langle b_1,\, A b_2\rangle = (1,0)\cdot(1,3) = \mathbf{1}\quad\checkmark", font_size=20.5, color=C_GREEN),
                MathTex(r"G M = \begin{pmatrix}1&1\\1&2\end{pmatrix}\begin{pmatrix}1&-2\\0&3\end{pmatrix} = \begin{pmatrix}1&1\\1&4\end{pmatrix} = (GM)^T", font_size=18.5, color=C_PURPLE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.35, border_color=C_GREEN, pad_y=0.12,
        )
        tr_r = VGroup(tr_c1, tr_c2, tr_c3).arrange(DOWN, buff=0.16).move_to(RIGHT * 3.24 + UP * 0.02)

        self.play(FadeIn(trap_l, tl_ttl, ax_x, ax_y, sub_grid), FadeIn(tr_c1, shift=LEFT * 0.10), run_time=0.65)
        self.play(Create(vec_b1), FadeIn(lb1), Create(vec_b2), FadeIn(lb2), run_time=0.60)
        self.play(Create(vec_ab2), FadeIn(lab2), Create(vec_3b2), FadeIn(l3b2), Create(vec_m2b1), FadeIn(lm2b1), FadeIn(tr_c2, shift=LEFT * 0.10), run_time=0.80)
        self.wait(0.85)
        cap = _swap_caption(
            self,
            cap,
            r"看左图浅蓝虚线：$b_2=(1,1)$ 与 $Ab_2=(1,3)$ 在 $b_1$ 上投影同为 $1$！真正对称的是 $GM$（预告 §3-3 Weingarten 方程）！",
        )
        self.play(Create(proj_line), FadeIn(l_proj), FadeIn(tr_c3, shift=LEFT * 0.10), run_time=0.70)
        self.play(Indicate(tr_c3[1][2], color=C_GOLD, scale_factor=1.05), run_time=0.55)
        self.wait(2.0)

        self.play(
            FadeOut(VGroup(
                trap_l, tl_ttl, ax_x, ax_y, sub_grid, vec_b1, vec_b2, vec_ab2,
                vec_3b2, vec_m2b1, proj_line, lb1, lb2, lab2, l3b2, lm2b1, l_proj,
                tr_r, header, cap,
            )),
            run_time=0.45,
        )


# ===========================================================================
# Act 6: 第二基本形式 II_p(v)、法曲率 k_n 与 Meusnier 定理（3-4-5 勾股实算）
# ===========================================================================
class Act6SecondFormAndMeusnier(Scene):
    def construct(self):
        header = make_header(r"六、第二基本形式 $\mathrm{II}_p$ 与 Meusnier 定理")
        self.play(FadeIn(header), run_time=0.35)

        # ---- PHASE 1: Derive II_p(v) = kappa * cos(theta) = k_n ----
        cap = _swap_caption(
            self,
            None,
            r"由自伴算子 $dN_p$ 定义二次型 $\mathrm{II}_p(v)=-\langle dN_p(v),v\rangle$——为什么要带一个负号？",
        )

        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.65, height=4.95,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_GREEN, stroke_width=1.6,
        ).move_to(LEFT * 3.52 + UP * 0.04)
        l_ttl = rich_zh(r"为什么 $\mathrm{II}_p$ 带负号？看 $\alpha''(0)$ 的投影！", font_size=15, color=C_GREEN, weight="BOLD")
        l_ttl.move_to(l_box.get_top() + DOWN * 0.30)

        p_ctr = l_box.get_center() + DOWN * 0.85
        # Surface curve bending UP toward N (positive k_n)
        crv_pos = ParametricFunction(
            lambda s: p_ctr + np.array([1.75 * s, 0.72 * s * s, 0.0]),
            t_range=[-1.05, 1.05],
            color=C_BLUE_LIGHT,
            stroke_width=3.6,
        )
        t_line = Line(p_ctr + LEFT * 2.0, p_ctr + RIGHT * 2.0, color=C_MUTED, stroke_width=1.8)
        dot_p = glowing_dot(p_ctr, color=C_GOLD, radius=0.075)
        vec_v = Arrow(p_ctr, p_ctr + RIGHT * 1.45, buff=0, color=C_GOLD, stroke_width=3.6, tip_length=0.12)
        vec_N = Arrow(p_ctr, p_ctr + UP * 2.15, buff=0, color=C_GREEN, stroke_width=4.0, tip_length=0.13)
        # Normal tilts INWARD (LEFT) as we move right (+v), so dN_p(v) points LEFT (-v)!
        p_r = p_ctr + np.array([1.22, 0.72 * 0.70 * 0.70, 0.0])
        vec_Nr = Arrow(p_r, p_r + np.array([-0.68, 1.42, 0.0]), buff=0, color=C_GREEN, stroke_width=2.6, tip_length=0.10)
        vec_dN = Arrow(p_ctr + UP * 2.15, p_ctr + UP * 2.15 + LEFT * 0.92, buff=0, color=C_RED, stroke_width=3.4, tip_length=0.12)
        # Tilted curve principal normal kappa * n
        vec_kn_full = Arrow(p_ctr, p_ctr + np.array([1.15, 1.55, 0.0]), buff=0, color=C_PURPLE, stroke_width=3.6, tip_length=0.12)
        drop_kn = DashedLine(p_ctr + np.array([1.15, 1.55, 0.0]), p_ctr + np.array([0.0, 1.55, 0.0]), color=C_PURPLE, stroke_width=2.0, dash_length=0.07)
        proj_kn = Line(p_ctr + LEFT * 0.09, p_ctr + LEFT * 0.09 + UP * 1.55, color=C_GOLD, stroke_width=4.6)
        ang_th = Arc(radius=0.58, start_angle=np.arctan2(1.55, 1.15), angle=np.pi / 2 - np.arctan2(1.55, 1.15), arc_center=p_ctr, color=C_GOLD, stroke_width=2.5)

        l_v = MathTex(r"v=\alpha'(0)", font_size=18, color=C_GOLD).next_to(vec_v, DOWN, buff=0.07)
        l_N = MathTex(r"N(p)", font_size=19, color=C_GREEN).next_to(vec_N.get_end(), UP, buff=0.06)
        l_dN = _pill(rich_zh(r"$dN_p(v)$ 反向!", font_size=12.8, color=C_RED), C_RED).next_to(vec_dN, LEFT, buff=0.06)
        l_acc = MathTex(r"\alpha''(0)=\kappa\mathbf{n}", font_size=17.5, color=C_PURPLE).next_to(vec_kn_full.get_end(), RIGHT, buff=0.05)
        l_th = MathTex(r"\theta", font_size=18, color=C_GOLD).move_to(p_ctr + np.array([0.28, 0.78, 0.0]))
        l_kn = _pill(MathTex(r"k_n=\kappa\cos\theta", font_size=15.5, color=C_GOLD), C_GOLD).move_to(p_ctr + LEFT * 0.88 + UP * 0.88)
        sign_note = rich_zh(r"朝 $N$ 弯：$\langle dN_p(v),v\rangle < 0 \implies \mathrm{II}_p(v) > 0$", font_size=13.2, color=C_BLUE_LIGHT)
        sign_note.move_to(l_box.get_bottom() + UP * 0.36)

        # Right side derivation
        rc1 = _fixed_w_card(
            VGroup(
                rich_zh(r"定义 2 · 第二基本形式（Second Fundamental Form）", font_size=15.2, color=C_GOLD, weight="BOLD"),
                MathTex(r"\mathrm{II}_p(v) = -\langle dN_p(v),\, v \rangle, \qquad v \in T_p(S)", font_size=23, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
            width=6.62, border_color=C_GOLD, pad_y=0.13,
        )
        rc2 = _fixed_w_card(
            VGroup(
                rich_zh(r"任取弧长参数曲线 $\alpha(s)\subset S$，$\alpha(0)=p,\;\alpha'(0)=v$（$\|v\|=1$）：", font_size=13.2, color=C_BLUE_LIGHT),
                MathTex(r"\langle N(\alpha(s)),\, \alpha'(s) \rangle \equiv 0", font_size=21, color=WHITE),
                MathTex(r"\xrightarrow{\;\frac{d}{ds}\big|_{s=0}\;}\; \langle dN_p(v),\, v \rangle + \langle N(p),\, \alpha''(0) \rangle = 0", font_size=19.8, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            width=6.62, border_color=C_BLUE, pad_y=0.11,
        )
        rc3 = _fixed_w_card(
            VGroup(
                rich_zh(r"定义 3 · 法曲率 $k_n$（Normal Curvature）", font_size=15, color=C_GREEN, weight="BOLD"),
                MathTex(r"\mathrm{II}_p(v) = -\langle dN_p(v), v\rangle = \langle N(p), \kappa\mathbf{n}\rangle = \kappa\cos\theta =: k_n", font_size=19.2, color=C_GREEN),
                rich_zh(r"• 反转曲线方向 $v\mapsto -v$：$\mathrm{II}_p(-v)=\mathrm{II}_p(v)$ 不变", font_size=12.8, color=C_MUTED),
                rich_zh(r"• 反转曲面定向 $N\mapsto -N$：$k_n \mapsto -k_n$ 反号", font_size=12.8, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            width=6.62, border_color=C_GREEN, pad_y=0.11,
        )
        rc4 = _fixed_w_card(
            VGroup(
                rich_zh(r"Meusnier 定理（直接推论！）", font_size=15, color=C_PURPLE, weight="BOLD"),
                rich_zh(r"曲面上所有在 $p$ 点具有相同切线的正则曲线，有相同的法曲率 $k_n = \mathrm{II}_p(v)$！", font_size=13.4, color=WHITE),
                MathTex(r"\kappa_\theta = \frac{|k_n|}{\cos\theta} \;\Longleftrightarrow\; r_\theta = R_n \cos\theta", font_size=20.5, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            width=6.62, border_color=C_PURPLE, pad_y=0.11,
        )
        r_stack = VGroup(rc1, rc2, rc3, rc4).arrange(DOWN, buff=0.14).move_to(RIGHT * 3.12 + UP * 0.04)

        self.play(FadeIn(l_box, l_ttl, t_line), Create(crv_pos), FadeIn(dot_p, vec_v, l_v, vec_N, l_N), FadeIn(rc1, shift=LEFT * 0.10), run_time=0.75)
        self.play(Create(vec_Nr), Create(vec_dN), FadeIn(l_dN, sign_note), run_time=0.65)
        self.play(FadeIn(rc2, shift=LEFT * 0.10), run_time=0.60)
        cap = _swap_caption(
            self,
            cap,
            r"移项即得 $\mathrm{II}_p(v) = \langle N(p), \kappa\mathbf{n}\rangle = \kappa\cos\theta = k_n$：曲率向量 $\kappa\mathbf{n}$ 在法向 $N$ 上的带号投影！",
        )
        self.play(Create(vec_kn_full), FadeIn(l_acc), Create(drop_kn), Create(proj_kn), Create(ang_th), FadeIn(l_th, l_kn), FadeIn(rc3, shift=LEFT * 0.10), run_time=0.80)
        self.wait(0.80)
        cap = _swap_caption(
            self,
            cap,
            r"右端 $\mathrm{II}_p(v)$ 只依赖切方向 $v$，与曲线本身无关！这就是著名的 Meusnier 定理！",
        )
        self.play(FadeIn(rc4, shift=LEFT * 0.10), run_time=0.60)
        self.play(Indicate(rc4[1][2], color=C_GOLD, scale_factor=1.05), run_time=0.55)
        self.wait(1.6)

        self.play(
            FadeOut(VGroup(
                l_box, l_ttl, crv_pos, t_line, dot_p, vec_v, vec_N, vec_Nr, vec_dN,
                vec_kn_full, drop_kn, proj_kn, ang_th, l_v, l_N, l_dN, l_acc, l_th, l_kn,
                sign_note, r_stack,
            )),
            run_time=0.42,
        )

        # ---- PHASE 2: Left-Diagram-Right-Math 3-4-5 Sphere Meusnier Worked Calc ----
        cap = _swap_caption(
            self,
            cap,
            r"动手实算！半径 $R=5$ 的球面在 $p=(3,0,4)$ 处切平面垂直于 $(3,0,4)$，看精确 3-4-5 泰勒斯圆！",
        )

        ml_box = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(LEFT * 3.30 + UP * 0.02)
        ml_ttl = rich_zh(r"真实等距截面（$xz$ 平面）：$S^2_5$ 在 $p=(3,0,4)$", font_size=14.6, color=C_GOLD, weight="BOLD")
        ml_ttl.move_to(ml_box.get_top() + DOWN * 0.28)

        # True 1:1 scale: 1 math unit = 0.365 scene units (so R=5 -> 1.825 radius clears both ml_ttl and live_pill!)
        sc_m = 0.365
        o_s = ml_box.get_center() + LEFT * 0.10 + DOWN * 0.03
        sph_c = Circle(radius=5.0 * sc_m, color=C_BLUE, stroke_width=2.8, fill_color=C_BLUE, fill_opacity=0.09).move_to(o_s)
        z_ax = DashedLine(o_s + DOWN * 1.88, o_s + UP * 1.98, color=AXIS_COLOR, stroke_width=1.2)
        x_ax = DashedLine(o_s + LEFT * 2.02, o_s + RIGHT * 2.02, color=AXIS_COLOR, stroke_width=1.2)
        p_pt = o_s + sc_m * np.array([3.0, 4.0, 0.0])
        c_lat = o_s + sc_m * np.array([0.0, 4.0, 0.0])
        # Thales circle with diameter OP (center = (1.5, 2.0), radius = 2.5): all tilted osculating centers lie on it!
        thales_c = Circle(radius=2.5 * sc_m, color=C_PURPLE, stroke_width=2.2, stroke_opacity=0.85).move_to(o_s + sc_m * np.array([1.5, 2.0, 0.0]))

        # Live tilted section tracker theta from 0 to arccos(3/5) = 53.13 deg
        th_trk = ValueTracker(0.0)
        n_in = np.array([-3.0 / 5.0, -4.0 / 5.0, 0.0])  # unit inward normal
        # Orthogonal unit vector in xz-plane (tangent to meridian pointing up-left: (-4/5, +3/5))
        t_mer = np.array([-4.0 / 5.0, 3.0 / 5.0, 0.0])

        def _sec_dir(th: float) -> np.ndarray:
            return np.cos(th) * n_in + np.sin(th) * t_mer

        def _sec_center(th: float) -> np.ndarray:
            r_th = 5.0 * np.cos(th)
            return p_pt + sc_m * r_th * _sec_dir(th)

        def _sec_other(th: float) -> np.ndarray:
            r_th = 5.0 * np.cos(th)
            return p_pt + sc_m * (2.0 * r_th) * _sec_dir(th)

        dyn_chord = always_redraw(lambda: Line(p_pt, _sec_other(th_trk.get_value()), color=C_GOLD, stroke_width=3.2))
        dyn_rad = always_redraw(lambda: Line(p_pt, _sec_center(th_trk.get_value()), color=C_RED, stroke_width=3.8))
        dyn_ctr = always_redraw(lambda: Dot(_sec_center(th_trk.get_value()), radius=0.08, color=C_RED))
        dyn_oc = always_redraw(lambda: DashedLine(o_s, _sec_center(th_trk.get_value()), color=C_TEAL, stroke_width=2.0, dash_length=0.06))

        rad_OP = Line(o_s, p_pt, color=C_GREEN, stroke_width=3.0)
        n_arr = Arrow(p_pt, p_pt + 1.15 * n_in, buff=0, color=C_GREEN, stroke_width=3.8, tip_length=0.12)
        dot_o = Dot(o_s, radius=0.07, color=WHITE)
        dot_p2 = glowing_dot(p_pt, color=C_GOLD, radius=0.075)
        lbl_o = MathTex(r"O(0,0,0)", font_size=13.5, color=C_MUTED).move_to(o_s + sc_m * np.array([0.0, -0.82, 0.0]) + LEFT * 0.56)
        lbl_p2 = _pill(MathTex(r"p=(3,0,4)", font_size=13.5, color=C_GOLD), C_GOLD).next_to(dot_p2, UP + RIGHT, buff=0.06)
        lbl_R5 = MathTex(r"R=5", font_size=14.0, color=C_GREEN).move_to(o_s + sc_m * np.array([2.20, 1.80, 0.0]))
        lbl_thales = _pill(
            rich_zh(r"泰勒斯圆" + "\n" + r"直径 $OP=5$", font_size=11.4, color=C_PURPLE, aligned_edge=ORIGIN),
            border_color=C_PURPLE, pad_x=0.08, pad_y=0.04,
        ).move_to(o_s + sc_m * np.array([2.45, -1.78, 0.0]))
        lbl_z4 = MathTex(r"z=4", font_size=13.0, color=C_TEAL).move_to(c_lat + LEFT * 0.44 + UP * 0.22)
        lbl_r3 = MathTex(r"r=3", font_size=14.0, color=C_RED).move_to(o_s + sc_m * np.array([1.42, 3.46, 0.0]))

        # Live numeric badge (reserve 2-digit width + attach unit=^\circ so gold ° never collides!)
        th_deg_num = DecimalNumber(53.1, num_decimal_places=1, font_size=17.5, color=C_GOLD, unit=r"^\circ")
        r_th_num = DecimalNumber(5.00, num_decimal_places=2, font_size=17.5, color=C_RED)
        kn_num = DecimalNumber(0.200, num_decimal_places=3, font_size=17.5, color=C_GREEN)

        live_row = VGroup(
            MathTex(r"\theta=", font_size=17.5, color=C_GOLD), th_deg_num,
            MathTex(r",\;\;", font_size=17.5, color=C_MUTED),
            MathTex(r"r_\theta=", font_size=17.5, color=C_RED), r_th_num,
            MathTex(r",\;\;", font_size=17.5, color=C_MUTED),
            MathTex(r"k_n=\tfrac{\cos\theta}{r_\theta}=", font_size=17.5, color=C_GREEN), kn_num,
        ).arrange(RIGHT, buff=0.04)
        _fit_w(live_row, 5.50)
        live_pill = _pill(live_row, C_GOLD, pad_x=0.14, pad_y=0.055).move_to(ml_box.get_bottom() + UP * 0.28)
        th_deg_num.set_value(0.0)
        th_deg_num.add_updater(lambda d: d.set_value(np.degrees(th_trk.get_value())))
        r_th_num.add_updater(lambda d: d.set_value(5.0 * np.cos(th_trk.get_value())))
        kn_num.add_updater(lambda d: d.set_value(0.200))

        # Right side worked equations
        mc1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 球面 $S^2_5$（取内法向 $N = -\frac{p}{5}$）在 $p=(3,0,4)$：", font_size=13.4, color=C_GREEN, weight="BOLD"),
                MathTex(r"N(p) = \left(-\tfrac{3}{5},\, 0,\, -\tfrac{4}{5}\right), \qquad dN_p(v) = -\tfrac{1}{5} v", font_size=19.8, color=WHITE),
                rich_zh(r"大圆（$\theta=0^\circ$）：$r_0 = 5,\;\; k_n = \mathrm{II}_p(v) = \frac{1}{5} = 0.200$", font_size=13.6, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            width=6.28, border_color=C_GREEN, pad_y=0.11,
        )
        mc2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 中间勾股斜截圆（$\cos\theta = \frac{4}{5},\; \theta \approx 36.9^\circ$）：", font_size=13.4, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"r_\theta = 5 \cdot \tfrac{4}{5} = \mathbf{4}, \qquad \kappa = \tfrac{1}{4}", font_size=20.5, color=WHITE),
                MathTex(r"k_n = \kappa\cos\theta = \tfrac{1}{4} \cdot \tfrac{4}{5} = \mathbf{\tfrac{1}{5}} \quad\checkmark", font_size=20.5, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.28, border_color=C_BLUE, pad_y=0.11,
        )
        kn_eq = MathTex(r"k_n = \kappa\cos\theta = ", r"\tfrac{1}{3}", r" \cdot ", r"\tfrac{3}{5}", r" = ", r"\tfrac{1}{5}", r" \quad\checkmark", font_size=21, color=WHITE)
        kn_eq[1].set_color(C_RED)
        kn_eq[3].set_color(C_GOLD)
        kn_eq[5].set_color(C_GREEN)
        mc3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 水平纬圆 $z = 4$（$\cos\theta = \frac{3}{5},\; \theta \approx 53.1^\circ$）：", font_size=13.4, color=C_RED, weight="BOLD"),
                MathTex(r"r = \sqrt{5^2 - 4^2} = \mathbf{3}, \qquad \kappa = \tfrac{1}{3}, \qquad \mathbf{n}=(-1,0,0)", font_size=19.2, color=WHITE),
                MathTex(r"\cos\theta = \langle \mathbf{n}, N\rangle = (-1)\!\cdot\!\left(-\tfrac{3}{5}\right) = \mathbf{\tfrac{3}{5}}", font_size=19.5, color=C_GOLD),
                kn_eq,
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.28, border_color=C_RED, pad_y=0.11,
        )
        mc4 = _fixed_w_card(
            rich_zh(r"直角 $\angle O C_\theta p = 90^\circ \implies$ 所有斜截密切圆圆心 $C_\theta$ 精确落在紫色的泰勒斯圆上！", font_size=13.2, color=C_PURPLE, weight="BOLD"),
            width=6.28, border_color=C_PURPLE, pad_y=0.10,
        )
        mr_stack = VGroup(mc1, mc2, mc3, mc4).arrange(DOWN, buff=0.13).move_to(RIGHT * 3.24 + UP * 0.02)

        self.play(
            FadeIn(ml_box, ml_ttl, z_ax, x_ax),
            Create(sph_c),
            Create(thales_c),
            FadeIn(rad_OP, n_arr, dot_o, dot_p2, lbl_o, lbl_p2, lbl_R5, lbl_thales),
            FadeIn(dyn_chord, dyn_rad, dyn_ctr, dyn_oc, live_pill),
            FadeIn(mc1, shift=LEFT * 0.10),
            run_time=0.85,
        )
        self.wait(0.8)

        # Tilt to 36.87 deg (cos = 4/5, r = 4)
        self.play(th_trk.animate.set_value(float(np.arccos(0.8))), run_time=1.35, rate_func=smooth)
        self.play(FadeIn(mc2, shift=LEFT * 0.10), run_time=0.55)
        self.wait(1.0)

        # Tilt to 53.13 deg (cos = 3/5, r = 3, horizontal latitude z=4!)
        cap = _swap_caption(
            self,
            cap,
            r"继续倾斜到 $\theta\approx 53.1^\circ$（水平纬圆 $z=4$）：半径缩为 $r=3$、曲率增到 $\frac{1}{3}$，但乘上 $\cos\theta=\frac{3}{5}$ 仍恒为 $\frac{1}{5}$！",
        )
        self.play(th_trk.animate.set_value(float(np.arccos(0.6))), run_time=1.35, rate_func=smooth)
        self.play(FadeIn(lbl_z4, lbl_r3), FadeIn(mc3, shift=LEFT * 0.10), run_time=0.58)
        self.play(FadeIn(mc4, shift=LEFT * 0.10), run_time=0.45)
        self.play(Indicate(mc3[1][3], color=C_GOLD, scale_factor=1.05), run_time=0.55)
        self.wait(2.1)

        for m in (dyn_chord, dyn_rad, dyn_ctr, dyn_oc, th_deg_num, r_th_num, kn_num):
            m.clear_updaters()
        self.play(
            FadeOut(VGroup(
                ml_box, ml_ttl, z_ax, x_ax, sph_c, thales_c, rad_OP, n_arr,
                dot_o, dot_p2, lbl_o, lbl_p2, lbl_R5, lbl_thales, lbl_z4, lbl_r3,
                dyn_chord, dyn_rad, dyn_ctr, dyn_oc, live_pill, mr_stack, header, cap,
            )),
            run_time=0.45,
        )
