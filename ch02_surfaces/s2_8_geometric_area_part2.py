r"""
do Carmo《曲线与曲面的微分几何》 §2-8 面积的几何定义 — Part 2 (Manim CE 2D)
(A Geometric Definition of Area)

包含 4 幕：
- Act7DoCarmoMainThm:          do Carmo §2-8 主定理：切平面正交投影和 + 一致连续性 5 步严格证明 + 夹逼动画
- Act9WorkedCapCalc:           【左图右算手算幕】单位球冠 z >= 4/5 (勾股点 (3/5,0,4/5)) 夹逼不等式与缩冠极限实算
- Act10FixSchwarzAndMinkowski: 三大等价几何面积：法向收敛修复施瓦茨灯笼 + Minkowski 管状体积 (球面/环面) + Lebesgue 面积
- Act12Ch2FinaleOutro:         第二章《正则曲面》知识全景图 · §2-8 四卡总结 · 附录与第 3 章《高斯映射》预告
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
    ORIGIN,
    Polygon,
    RIGHT,
    Rectangle,
    RoundedRectangle,
    Scene,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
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
    make_info_card,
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
    pad_y: float = 0.115,
) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _top_aligned_card(
    lines: list,
    width: float,
    height: float,
    border_color: str,
    pad_x: float = 0.22,
    pad_y: float = 0.17,
    buff: float = 0.10,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=height,
        fill_color=C_PANEL_BG,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.6,
    )
    max_lw = width - pad_x * 2
    fitted = [_fit_w(m, max_lw) for m in lines]
    inn = VGroup(*fitted).arrange(DOWN, aligned_edge=LEFT, buff=buff)
    if inn.height > height - pad_y * 1.8:
        inn.scale_to_fit_height(height - pad_y * 1.8)
    inn.align_to(box, UP + LEFT).shift(DOWN * pad_y + RIGHT * pad_x)
    return VGroup(box, inn)


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.07, pad_y: float = 0.038) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.90,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 7: do Carmo §2-8 主定理 — 一致连续性 5 步严格证明 + 动态夹逼条
# ===========================================================================
class Act7DoCarmoMainThm(Scene):
    def construct(self):
        header = make_header("七、do Carmo 主定理：切平面投影和收敛于积分面积")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"把区域 $R$ 划成小块 $R_i$，向各自切平面 $T_{p_i}(S)$ 正交投影再求和——下面用一致连续性 4 步严证它精确收敛！",
        )

        # ---- Left (~46%): Top unit-normal chord diagram + Bottom animated squeeze gauge! ----
        l_top = RoundedRectangle(
            corner_radius=0.16, width=5.48, height=2.26,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.5,
        ).move_to(LEFT * 3.54 + UP * 1.18)
        ltt = rich_zh(r"单位球面 $S^2$ 上法向弦长恒等式", font_size=14.4, color="#DFB6FF", weight="BOLD").move_to(l_top.get_top() + DOWN * 0.28)

        uc = l_top.get_center() + LEFT * 0.95 + DOWN * 0.80
        ur = 1.06
        u_arc = Arc(radius=ur, start_angle=0.18, angle=1.32, arc_center=uc, color=C_MUTED, stroke_width=1.6)
        a_n0 = Arrow(uc, uc + ur * np.array([0.0, 1.0, 0.0]), buff=0, color=C_BLUE_LIGHT, stroke_width=3.0, tip_length=0.12)
        th_n = np.deg2rad(38.0)
        a_nq = Arrow(uc, uc + ur * np.array([np.sin(th_n), np.cos(th_n), 0.0]), buff=0, color=C_GOLD, stroke_width=3.0, tip_length=0.12)
        chord_n = Line(a_n0.get_end(), a_nq.get_end(), color=C_RED, stroke_width=3.2)
        n0_l = MathTex("N(p_i)", font_size=14.0, color=C_BLUE_LIGHT).next_to(a_n0.get_end(), LEFT, buff=0.10).shift(DOWN * 0.06)
        nq_l = MathTex("N(q)", font_size=14.0, color=C_GOLD).next_to(a_nq.get_end(), RIGHT, buff=0.07)
        th_arc = Arc(radius=0.38, start_angle=np.pi / 2 - th_n, angle=th_n, arc_center=uc, color=C_PURPLE, stroke_width=2.0)
        th_l = MathTex(r"\theta_i", font_size=15, color="#DFB6FF").move_to(uc + np.array([0.19, 0.54, 0.0]))
        id_box = VGroup(
            MathTex(r"|N(q)-N(p_i)|^2", font_size=15.0, color=C_RED),
            MathTex(r"= 2\big(1-\cos\theta_i\big)", font_size=15.0, color=WHITE),
            MathTex(r"\Rightarrow 1-\cos\theta_i < \varepsilon", font_size=14.6, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(l_top.get_center() + RIGHT * 1.48 + DOWN * 0.14)

        # Bottom-left box: Live squeeze inequality bar [(1-eps)A, A] closing in as eps -> 0!
        l_bot = RoundedRectangle(
            corner_radius=0.16, width=5.48, height=2.26,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.5,
        ).move_to(LEFT * 3.54 + DOWN * 1.28)
        lbt = rich_zh(r"动态夹逼：$(1-\varepsilon)A \le A(\mathcal{P}) \le A$", font_size=14.2, color=C_GOLD, weight="BOLD").move_to(l_bot.get_top() + DOWN * 0.28)

        bar_y = l_bot.get_center()[1] - 0.04
        bx0 = l_bot.get_center()[0] - 2.15  # corresponds to 0.50 * A
        bx1 = l_bot.get_center()[0] + 2.05  # corresponds to 1.00 * A
        track_line = Line(np.array([bx0, bar_y, 0.0]), np.array([bx1, bar_y, 0.0]), color=AXIS_COLOR, stroke_width=4.0)
        tick_a = Line(np.array([bx1, bar_y - 0.24, 0.0]), np.array([bx1, bar_y + 0.24, 0.0]), color=C_GREEN, stroke_width=3.6)
        lbl_a = MathTex(r"A_{\mathrm{int}}", font_size=15, color=C_GREEN).move_to(np.array([bx1, bar_y + 0.42, 0.0]))

        eps_trk = ValueTracker(0.40)

        def _val_to_x(frac: float) -> float:
            # Map frac in [0.50, 1.00] -> [bx0, bx1]
            return bx0 + (frac - 0.50) / 0.50 * (bx1 - bx0)

        def _build_squeeze() -> VGroup:
            ep = eps_trk.get_value()
            lo = 1.0 - ep
            sum_f = 1.0 - 0.48 * ep  # Sample sum strictly trapped in [(1-eps)A, A]
            x_lo = _val_to_x(lo)
            x_sm = _val_to_x(sum_f)
            band = Rectangle(
                width=max(0.03, bx1 - x_lo), height=0.34,
                fill_color=C_GOLD, fill_opacity=0.28, stroke_color=C_GOLD, stroke_width=1.6,
            ).move_to(np.array([0.5 * (x_lo + bx1), bar_y, 0.0]))
            t_lo = Line(np.array([x_lo, bar_y - 0.24, 0.0]), np.array([x_lo, bar_y + 0.24, 0.0]), color=C_BLUE_LIGHT, stroke_width=3.4)
            l_lo = MathTex(r"(1-\varepsilon)A", font_size=13.5, color=C_BLUE_LIGHT).move_to(np.array([min(x_lo, bx1 - 0.62), bar_y - 0.42, 0.0]))
            d_sm = Dot(np.array([x_sm, bar_y, 0.0]), radius=0.066, color=C_GOLD)
            l_sm = _pill(MathTex(r"A(\mathcal{P})", font_size=12.6, color=C_GOLD), C_GOLD, pad_x=0.045, pad_y=0.02).move_to(np.array([min(x_sm, bx1 - 0.55), bar_y + 0.42, 0.0]))
            return VGroup(band, t_lo, l_lo, d_sm, l_sm)

        sq_dyn = always_redraw(_build_squeeze)

        ep_nm = DecimalNumber(0.40, num_decimal_places=2, font_size=16.5, color=C_BLUE_LIGHT)
        rat_nm = DecimalNumber(0.81, num_decimal_places=2, font_size=16.5, color=C_GOLD)
        g_ep = VGroup(MathTex(r"\varepsilon=", font_size=16, color=C_BLUE_LIGHT), ep_nm).arrange(RIGHT, buff=0.04)
        g_rat = VGroup(MathTex(r"A(\mathcal{P})/A_{\mathrm{int}}\approx", font_size=15, color=C_GOLD), rat_nm).arrange(RIGHT, buff=0.05)
        b_read = VGroup(g_ep, MathTex(r"|", font_size=15.5, color=C_MUTED), g_rat).arrange(RIGHT, buff=0.16).move_to(l_bot.get_bottom() + UP * 0.26)
        ep_nm.add_updater(lambda d: d.set_value(eps_trk.get_value()))
        rat_nm.add_updater(lambda d: d.set_value(1.0 - 0.48 * eps_trk.get_value()))

        # ---- Right (~50%): Complete 5-step proof ----
        rw = 6.50
        rx = RIGHT * 3.04

        p_def = _fixed_w_card(
            VGroup(
                rich_zh(r"定理（do Carmo §2-8）：设 $R\subset\mathbf{x}(U)$ 为紧致正则区域，记 $\|\mathcal{P}\|=\max_i\mathrm{diam}(R_i)$", font_size=12.6, color=C_GOLD, weight="BOLD"),
                MathTex(r"A(\mathcal{P},\{p_i\}) := \sum_{i=1}^k \mathrm{Area}\big(\pi_i(R_i)\big) \;\xrightarrow{\;\|\mathcal{P}\|\to 0\;}\; A_{\mathrm{int}}(R) := \iint_{\mathbf{x}^{-1}(R)}\sqrt{EG-F^2}\,du\,dv", font_size=14.4, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GOLD, pad_y=0.09,
        )

        p1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 一致连续性：$R$ 紧致且 $N:R\to S^2$ 连续 $\Rightarrow N$ 在 $R$ 上一致连续！", font_size=12.7, color=C_BLUE_LIGHT, weight="BOLD"),
                rich_zh(r"　任给 $\varepsilon\in(0,1)$，取 $\delta>0$ 使 $|q-p|<\delta \Rightarrow |N(q)-N(p)|<\sqrt{2\varepsilon}$。", font_size=12.2, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.045),
            rw, C_BLUE_LIGHT, pad_y=0.08,
        )

        p2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 余弦下界与单射性：由 $1-\cos\theta_i = \tfrac{1}{2}|N(q)-N(p_i)|^2 < \varepsilon$，", font_size=12.7, color="#DFB6FF", weight="BOLD"),
                rich_zh(r"　当 $\|\mathcal{P}\|<\delta$ 时（缩紧 $\delta$ 使每块 $R_i$ 是 $T_{p_i}(S)$ 上局部图像，故 $\pi_i$ 单射）：", font_size=11.9, color=C_MUTED),
                MathTex(r"1 - \varepsilon \;<\; \cos\theta_i(q) \;\le\; 1 \qquad (\forall\, q\in R_i)", font_size=15.6, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.045),
            rw, C_PURPLE, pad_y=0.08,
        )

        p3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 乘 $\sqrt{EG-F^2}$ 积分并应用正交投影引理（对每块 $R_i=\mathbf{x}(Q_i)$）：", font_size=12.5, color=C_GREEN, weight="BOLD"),
                MathTex(r"(1-\varepsilon)\iint_{Q_i}\sqrt{EG-F^2}\,du\,dv \;\le\; \mathrm{Area}\big(\pi_i(R_i)\big) \;\le\; \iint_{Q_i}\sqrt{EG-F^2}\,du\,dv", font_size=13.4, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.045),
            rw, C_GREEN, pad_y=0.08,
        )

        p4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 对 $i=1,\dots,k$ 求和（内点不交、边界零测）得双边夹逼：", font_size=12.5, color=C_GOLD, weight="BOLD"),
                MathTex(r"0 \;\le\; A_{\mathrm{int}}(R) - A(\mathcal{P},\{p_i\}) \;\le\; \varepsilon\,A_{\mathrm{int}}(R) \;\xrightarrow{\;\varepsilon\to 0\;}\; 0 \quad\blacksquare", font_size=14.8, color=C_GOLD),
                rich_zh(r"推论：与划分、样本点 $p_i$ 及参数化 $\mathbf{x}$ 无关；且 $A(R)=\sup_{\mathcal{P}} A(\mathcal{P})$！", font_size=11.9, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.045),
            rw, C_TEAL, pad_y=0.08,
        )

        rhs = VGroup(p_def, p1, p2, p3, p4).arrange(DOWN, buff=0.085).move_to(rx + DOWN * 0.05)

        self.play(FadeIn(l_top, ltt, u_arc, a_n0, a_nq, chord_n, n0_l, nq_l, th_arc, th_l, id_box), FadeIn(p_def, shift=LEFT * 0.12), run_time=0.85)
        self.play(FadeIn(l_bot, lbt, track_line, tick_a, lbl_a, sq_dyn, b_read), FadeIn(p1, shift=LEFT * 0.12), run_time=0.75)
        self.play(FadeIn(p2, shift=LEFT * 0.12), eps_trk.animate.set_value(0.20), run_time=0.85, rate_func=smooth)
        self.play(FadeIn(p3, shift=LEFT * 0.12), eps_trk.animate.set_value(0.08), run_time=0.85, rate_func=smooth)
        cap = _swap_caption(
            self,
            cap,
            r"由于 $\cos\theta_i \le 1$，切平面投影和永远从下方逼近真面积——正如 1D 折线从下方逼近弧长一样，绝不会爆炸！",
        )
        self.play(FadeIn(p4, shift=LEFT * 0.12), eps_trk.animate.set_value(0.02), run_time=1.0, rate_func=smooth)
        self.play(Indicate(p4[1][1], color=C_GOLD, scale_factor=1.03), run_time=0.50)
        self.wait(1.5)

        ep_nm.clear_updaters()
        rat_nm.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 9: 【左图右算 · 数-色-形强绑定】单位球冠 z >= 4/5 夹逼不等式手算验算
# ===========================================================================
class Act9WorkedCapCalc(Scene):
    def construct(self):
        header = make_header(r"九、代入实算：单位球冠 $z\ge\tfrac{4}{5}$ 的夹逼检验")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"再次请出老熟人勾股点 $p=(\tfrac{3}{5},0,\tfrac{4}{5})$！把北极球冠 $z\ge\tfrac{4}{5}$ 投影到切平面 $z=1$，亲手验算双边不等式！",
        )

        # ---- Left (~51%): y=0 cross-section of upper hemisphere with dynamic shrinking cap h: 0.20 -> 0.02 ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.06, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.55,
        ).move_to(LEFT * 3.26 + DOWN * 0.04)
        lt = rich_zh(r"纵截面 $y=0$：球冠 $z\ge 1-h$ $\to$ 切平面 $z=1$", font_size=15.0, color=C_TEAL, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.32)

        oc = l_box.get_center() + DOWN * 1.48
        sc = 2.42  # math 1.0 -> 2.42 units (nice big bold upper cap!)

        def c2s(mx: float, mz: float) -> np.ndarray:
            return oc + np.array([mx * sc, mz * sc, 0.0])

        # Upper hemisphere base arc (slightly wider than pi/2)
        base_arc = Arc(radius=sc, start_angle=np.deg2rad(16), angle=np.deg2rad(148), arc_center=oc, color=C_MUTED, stroke_width=1.8)
        z_axis = Arrow(c2s(0, 0.05), c2s(0, 1.24), buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.10)
        zl = MathTex("z", font_size=15, color=C_MUTED).next_to(z_axis.get_end(), RIGHT, buff=0.05)
        tan_line = Line(c2s(-1.05, 1.0), c2s(1.05, 1.0), color=C_GOLD, stroke_width=1.6, stroke_opacity=0.65)
        tl_lbl = MathTex("z=1", font_size=14.5, color=C_GOLD).next_to(tan_line.get_right(), UP, buff=0.08).shift(LEFT * 0.14)
        np_dot = Dot(c2s(0, 1.0), radius=0.06, color=WHITE)

        h_trk = ValueTracker(0.20)  # Exact h = 1/5 -> z = 4/5, r = 3/5!

        def _build_cap_2d() -> VGroup:
            h = h_trk.get_value()
            z0 = 1.0 - h
            r0 = float(np.sqrt(max(0.0, 2.0 * h - h * h)))
            th_max = float(np.arcsin(min(1.0, r0)))
            cap_arc = Arc(radius=sc, start_angle=np.pi / 2 - th_max, angle=2.0 * th_max, arc_center=oc, color=C_BLUE_LIGHT, stroke_width=5.2)
            proj_seg = Line(c2s(-r0, 1.0), c2s(+r0, 1.0), color=C_GOLD, stroke_width=5.8)
            d_l = DashedLine(c2s(-r0, z0), c2s(-r0, 1.0), color=C_GREEN, stroke_width=1.8)
            d_r = DashedLine(c2s(+r0, z0), c2s(+r0, 1.0), color=C_GREEN, stroke_width=1.8)
            h_bar = Line(c2s(-r0, z0), c2s(+r0, z0), color=C_PURPLE, stroke_width=1.6, stroke_opacity=0.7)
            pts_arc = [c2s(np.sin(a), np.cos(a)) for a in np.linspace(-th_max, th_max, 24)]
            shade = Polygon(c2s(-r0, 1.0), c2s(+r0, 1.0), *pts_arc[::-1], fill_color=C_GOLD, fill_opacity=0.18, stroke_width=0)
            pr_dot = Dot(c2s(+r0, z0), radius=0.072, color=C_BLUE_LIGHT)
            return VGroup(shade, h_bar, d_l, d_r, cap_arc, proj_seg, pr_dot)

        cap_dyn = always_redraw(_build_cap_2d)

        # Static reference callouts for h = 1/5 — positioned strictly clear of z=1 and white circle arc!
        p_ref = c2s(0.6, 0.8)
        p_pill = _pill(MathTex(r"p=(\tfrac{3}{5},0,\tfrac{4}{5})", font_size=12.4, color=C_BLUE_LIGHT), C_BLUE_LIGHT).move_to(c2s(0.32, 0.46))
        p_lead = DashedLine(p_ref + DOWN * 0.04 + LEFT * 0.03, p_pill.get_top() + RIGHT * 0.14, color=C_BLUE_LIGHT, stroke_width=1.05)
        r_pill = _pill(MathTex(r"r=\tfrac{3}{5}", font_size=13.0, color=C_GOLD), C_GOLD).move_to(c2s(-0.34, 1.13))
        h_pill = _pill(MathTex(r"h=\tfrac{1}{5}", font_size=12.8, color=C_GREEN), C_GREEN).move_to(c2s(0.84, 0.87))
        ref_labels = VGroup(p_lead, p_pill, r_pill, h_pill)

        # Live bottom readout with airy padding around '|' separators
        h_nm = DecimalNumber(0.20, num_decimal_places=2, font_size=17.0, color=C_GREEN)
        r_nm = DecimalNumber(0.60, num_decimal_places=2, font_size=17.0, color=C_GOLD)
        rat_nm = DecimalNumber(0.90, num_decimal_places=3, font_size=17.0, color=C_BLUE_LIGHT)
        gh = VGroup(MathTex(r"h=", font_size=16.0, color=C_GREEN), h_nm).arrange(RIGHT, buff=0.04)
        gr = VGroup(MathTex(r"r=", font_size=16.0, color=C_GOLD), r_nm).arrange(RIGHT, buff=0.04)
        grat = VGroup(MathTex(r"\tfrac{A_{\mathrm{proj}}}{A_{\mathrm{cap}}}=1-\tfrac{h}{2}=", font_size=15.0, color=C_BLUE_LIGHT), rat_nm).arrange(RIGHT, buff=0.04)
        hud_row = VGroup(gh, MathTex(r"|", font_size=15.5, color=C_MUTED), gr, MathTex(r"|", font_size=15.5, color=C_MUTED), grat).arrange(RIGHT, buff=0.14).move_to(l_box.get_bottom() + UP * 0.28)
        _fit_w(hud_row, 5.68)

        h_nm.add_updater(lambda d: d.set_value(h_trk.get_value()))
        r_nm.add_updater(lambda d: d.set_value(float(np.sqrt(max(0.0, 2.0 * h_trk.get_value() - h_trk.get_value() ** 2)))))
        rat_nm.add_updater(lambda d: d.set_value(1.0 - 0.5 * h_trk.get_value()))

        # ---- Right (~45%): Color-locked exact hand calculations ----
        rw = 5.92
        rx = RIGHT * 3.34

        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 真实球冠面积（§2-5 阿基米德球带定理！）", font_size=14.0, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"h = 1 - \tfrac{4}{5} = \tfrac{1}{5} \;\Longrightarrow\; A_{\mathrm{cap}} = 2\pi R h = \frac{2\pi}{5} = \frac{10\pi}{25}", font_size=16.0, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_BLUE_LIGHT, pad_y=0.095,
        )

        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 正交投影到切平面 $z=1$：半径 $r=\tfrac{3}{5}$ 的圆盘", font_size=14.0, color=C_GOLD, weight="BOLD"),
                MathTex(r"A_{\mathrm{proj}} = \pi r^2 = \pi\big(\tfrac{3}{5}\big)^2 = \frac{9\pi}{25}", font_size=17.2, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GOLD, pad_y=0.095,
        )

        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 精确核对双边夹逼（球冠上 $\cos\theta = z \in [\tfrac{4}{5}, 1]$）", font_size=13.8, color=C_GREEN, weight="BOLD"),
                MathTex(r"\tfrac{4}{5}\,A_{\mathrm{cap}} \;\le\; A_{\mathrm{proj}} \;\le\; 1\cdot A_{\mathrm{cap}}", font_size=16.2, color=WHITE),
                MathTex(r"\frac{8\pi}{25} \;\le\; \frac{9\pi}{25} \;\le\; \frac{10\pi}{25},\qquad \frac{A_{\mathrm{proj}}}{A_{\mathrm{cap}}} = \frac{9}{10} = 0.90", font_size=16.2, color=C_GREEN),
                rich_zh(r"（恰为 $\cos\theta$ 端点 $\tfrac{4}{5}$ 与 $1$ 的算术平均 $\tfrac{9}{10}$！）", font_size=12.2, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GREEN, pad_y=0.095,
        )

        c4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 缩冠极限（一般 $h\in(0,1)$，$r^2=2h-h^2$）", font_size=13.8, color="#DFB6FF", weight="BOLD"),
                MathTex(r"\frac{A_{\mathrm{proj}}}{A_{\mathrm{cap}}} = \frac{\pi(2h-h^2)}{2\pi h} = 1 - \frac{h}{2} \;\xrightarrow{\;h\to 0^+\;}\; 1", font_size=16.0, color=WHITE),
                VGroup(
                    MathTex(r"h=\tfrac{1}{5}:\,0.90", font_size=14.4, color=C_GOLD),
                    MathTex(r"h=\tfrac{1}{10}:\,0.95", font_size=14.4, color=C_BLUE_LIGHT),
                    MathTex(r"h=\tfrac{1}{50}:\,0.99", font_size=14.4, color=C_GREEN),
                ).arrange(RIGHT, buff=0.30),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.058),
            rw, C_PURPLE, pad_y=0.095,
        )
        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.115).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, lt, base_arc, z_axis, zl, tan_line, tl_lbl, cap_dyn, np_dot, ref_labels, hud_row), run_time=0.80)
        self.play(FadeIn(c1, shift=LEFT * 0.12), run_time=0.72)
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.72)
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.80)
        self.play(Indicate(c3[1][2], color=C_GREEN, scale_factor=1.04), run_time=0.48)
        self.play(FadeIn(c4, shift=LEFT * 0.12), run_time=0.75)

        cap = _swap_caption(
            self,
            cap,
            r"把球冠高 $h$ 从 $\tfrac{1}{5}$ 缩小到 $\tfrac{1}{10}$ 再到 $\tfrac{1}{50}$：比值 $1-\tfrac{h}{2}$ 从 $0.90 \to 0.95 \to 0.99$ 丝滑逼近 $1$！",
        )
        self.play(FadeOut(ref_labels), h_trk.animate.set_value(0.10), run_time=1.0, rate_func=smooth)
        self.play(Indicate(c4[1][2][1], color=C_BLUE_LIGHT, scale_factor=1.10), run_time=0.42)
        self.play(h_trk.animate.set_value(0.02), run_time=1.0, rate_func=smooth)
        self.play(Indicate(c4[1][2][2], color=C_GREEN, scale_factor=1.10), run_time=0.45)
        self.wait(1.3)

        h_nm.clear_updaters()
        r_nm.clear_updaters()
        rat_nm.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 10: 如何修复内接多面体 + Minkowski 管状体积（衔接 §2-7！）+ Lebesgue 面积
# ===========================================================================
class Act10FixSchwarzAndMinkowski(Scene):
    def construct(self):
        header = make_header("十、修复施瓦茨灯笼与三大等价几何面积")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"除了 do Carmo 的切平面投影定义，还有三种经典的几何面积视角——它们在正则曲面上全部给出同一个数值！",
        )

        # ---- Three crisp side-by-side cards ----
        card1 = _top_aligned_card([
            rich_zh(r"1. 修复内接多面体", font_size=17.0, color=C_GREEN, weight="BOLD"),
            rich_zh(r"（给施瓦茨灯笼加上法向约束）", font_size=12.4, color=C_MUTED),
            Line(LEFT * 1.72, RIGHT * 1.72, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"要求内接三角剖分 $P_k$ 同时满足：", font_size=13.0, color=WHITE),
            MathTex(r"\text{(a) }\mathrm{mesh}(P_k)\to 0", font_size=16.8, color=C_BLUE_LIGHT),
            MathTex(r"\text{(b) }\max_{\Delta\in P_k}\angle(\nu_\Delta, N(p_\Delta))\to 0", font_size=15.0, color=C_GOLD),
            rich_zh(r"（充分条件：最大内角 $<\pi-\alpha_0$，", font_size=12.2, color=C_MUTED),
            rich_zh(r"禁止扁平钝角手风琴三角形！）", font_size=12.2, color=C_MUTED),
            MathTex(r"\mathrm{Area}(\Delta) = \frac{\mathrm{Area}(\pi_\Delta(\Delta))}{\cos\theta_\Delta}", font_size=16.5, color=C_GREEN),
            rich_zh(r"$\cos\theta_\Delta\to 1 \Rightarrow \mathrm{Area}(P_k)\to A(R)$", font_size=13.2, color=C_GREEN),
        ], 3.90, 4.02, C_GREEN, pad_x=0.22, pad_y=0.20, buff=0.125)

        card2 = _top_aligned_card([
            rich_zh(r"2. Minkowski 管状体积", font_size=17.0, color=C_GOLD, weight="BOLD"),
            rich_zh(r"（直接衔接 §2-7 管状邻域 $V_\varepsilon$）", font_size=12.4, color=C_MUTED),
            Line(LEFT * 1.84, RIGHT * 1.84, color=C_PANEL_BORDER, stroke_width=1.0),
            MathTex(r"A(S) = \lim_{\varepsilon\to 0^+}\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon}", font_size=19.0, color=C_GOLD),
            rich_zh(r"精确手算 1：球面 $S^2(R)$", font_size=13.0, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"\frac{\frac{4}{3}\pi[(R+\varepsilon)^3-(R-\varepsilon)^3]}{2\varepsilon} = 4\pi R^2 + \frac{4}{3}\pi\varepsilon^2", font_size=14.4, color=WHITE),
            rich_zh(r"（$R=1,\varepsilon=\tfrac{1}{2}\Rightarrow \tfrac{13\pi}{3}\to 4\pi$）", font_size=12.2, color=C_MUTED),
            rich_zh(r"精确手算 2：环面 $T^2(a,r)$", font_size=13.0, color=C_TEAL, weight="BOLD"),
            MathTex(r"\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon} \equiv 4\pi^2 a r\;\;(\varepsilon<\min(r,a-r))", font_size=14.4, color=C_TEAL),
            rich_zh(r"$\varepsilon^2$ 项系数为 $\tfrac{1}{3}\iint K\,dA = 0$（§4-5）", font_size=12.0, color=C_GOLD),
        ], 4.14, 4.02, C_GOLD, pad_x=0.22, pad_y=0.20, buff=0.11)

        card3 = _top_aligned_card([
            rich_zh(r"3. Lebesgue 面积", font_size=17.0, color="#DFB6FF", weight="BOLD"),
            rich_zh(r"（用下确界自动过滤褶皱）", font_size=12.4, color=C_MUTED),
            Line(LEFT * 1.72, RIGHT * 1.72, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"对一切一致收敛于 $R$ 的多面体列 $P_k$：", font_size=12.8, color=WHITE),
            MathTex(r"A_L(R) := \inf_{P_k\to R}\liminf_{k\to\infty}\mathrm{Area}(P_k)", font_size=15.6, color="#DFB6FF"),
            rich_zh(r"$\bullet$ 施瓦茨狂褶列 $\to +\infty$ 自动剔除", font_size=12.5, color=C_RED),
            rich_zh(r"$\bullet$ 良态剖分 $m=n \to 2\pi RH$ 达成下界", font_size=12.5, color=C_GREEN),
            rich_zh(r"$\bullet$ 在一切正则曲面上与积分一致：", font_size=12.6, color=WHITE),
            MathTex(r"A_L(R) = \iint_Q\sqrt{EG-F^2}\,du\,dv", font_size=15.0, color=C_GOLD),
        ], 3.90, 4.02, C_PURPLE, pad_x=0.22, pad_y=0.20, buff=0.14)

        row = VGroup(card1, card2, card3).arrange(RIGHT, buff=0.24).move_to(DOWN * 0.04)

        self.play(FadeIn(card1, shift=UP * 0.16), run_time=0.72)
        self.wait(0.45)
        cap = _swap_caption(
            self,
            cap,
            r"特别惊艳：环面 $T^2(a,r)$ 对任意充分小 $\varepsilon<\min(r,a-r)$，管状体积除以 $2\varepsilon$ 恒等于 $4\pi^2 ar$！",
        )
        self.play(FadeIn(card2, shift=UP * 0.16), run_time=0.78)
        self.play(Indicate(card2[1][8], color=C_TEAL, scale_factor=1.04), run_time=0.50)
        self.wait(0.45)
        cap = _swap_caption(
            self,
            cap,
            r"而 Lebesgue 面积用 $\inf\liminf$ 直接过滤掉施瓦茨狂褶，在所有正则曲面上与 $\iint\sqrt{EG-F^2}\,du\,dv$ 严格一致！",
        )
        self.play(FadeIn(card3, shift=UP * 0.16), run_time=0.72)
        self.wait(1.75)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 12: 第二章《正则曲面》知识全景图 · §2-8 总结与第 3 章预告
# ===========================================================================
class Act12Ch2FinaleOutro(Scene):
    def construct(self):
        header = make_header("十二、第二章全景收官 · 总结与第 3 章预告")
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Grand Chapter 2 visual roadmap (§2-2 -> §2-8!) ----
        cap = _swap_caption(
            self,
            None,
            r"恭喜通关 do Carmo 第二章《正则曲面》！回望 7 节层层递进的宏伟大厦——每一节都为下一节铺路！",
        )

        ch2_title = rich_zh(r"第 2 章《正则曲面》完整知识链（§2-2 $\longrightarrow$ §2-8）", font_size=21, color=C_GOLD, weight="BOLD").move_to(UP * 2.08)

        nodes_top = [
            ("§2-2", "正则曲面", r"d\mathbf{x}_q \text{ 单射},\; f^{-1}(a)", C_BLUE_LIGHT),
            ("§2-3", "参数变换", r"h=\mathbf{x}^{-1}\circ\bar{\mathbf{x}}\in C^\infty", C_TEAL),
            ("§2-4", "切平面与微分", r"T_p(S),\; d\varphi_p", C_GREEN),
            ("§2-5", "第一基本形式", r"ds^2=Edu^2+2Fdudv+Gdv^2", C_GOLD),
        ]
        nodes_bot = [
            ("§2-6", "曲面的定向", r"\det J_h>0 \Leftrightarrow \exists N", C_RED),
            ("§2-7", "紧致刻画", r"V_\varepsilon \Rightarrow S=g^{-1}(0)", C_PURPLE),
            ("§2-8", "几何面积", r"\sum\mathrm{Area}(\pi_i(R_i))\to A", C_GOLD),
        ]

        def _make_node(sec: str, name: str, eq: str, col: str, w: float = 2.66) -> VGroup:
            b = RoundedRectangle(corner_radius=0.14, width=w, height=1.38, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=col, stroke_width=1.7)
            s_m = zh(sec, font_size=14.5, color=col, weight="BOLD").move_to(b.get_top() + DOWN * 0.25)
            n_m = zh(name, font_size=16.5, color=WHITE, weight="BOLD").move_to(b.get_center() + UP * 0.04)
            e_m = _fit_w(
                rich_zh(r"$d\mathbf{x}_q$ 单射，$f^{-1}(a)$", font_size=12.0, color=C_MUTED)
                if "单射" in eq
                else MathTex(eq, font_size=14.2, color=C_MUTED),
                w - 0.30,
            ).move_to(b.get_bottom() + UP * 0.29)
            return VGroup(b, s_m, n_m, e_m)

        top_row = VGroup(*[_make_node(*x) for x in nodes_top]).arrange(RIGHT, buff=0.38).move_to(UP * 0.72)
        bot_row = VGroup(*[_make_node(*x, w=3.20) for x in nodes_bot]).arrange(RIGHT, buff=0.52).move_to(DOWN * 1.18)

        t_arrs = VGroup(*[Arrow(top_row[i].get_right(), top_row[i + 1].get_left(), buff=0.04, color=C_MUTED, stroke_width=2.2, tip_length=0.13) for i in range(3)])
        b_arrs = VGroup(*[Arrow(bot_row[i].get_right(), bot_row[i + 1].get_left(), buff=0.04, color=C_MUTED, stroke_width=2.2, tip_length=0.13) for i in range(2)])
        # Clean 3-segment stepped orthogonal dashed connector (§2-5 -> §2-6) with arrowhead & breathing buff
        b_p0 = top_row[3].get_bottom() + DOWN * 0.06
        b_ym = 0.5 * (top_row[3].get_bottom()[1] + bot_row[0].get_top()[1])
        b_p1 = np.array([b_p0[0], b_ym, 0.0])
        b_p3 = bot_row[0].get_top() + UP * 0.06
        b_p2 = np.array([b_p3[0], b_ym, 0.0])
        bridge = VGroup(
            DashedLine(b_p0, b_p1, color=C_GOLD, stroke_width=1.9),
            DashedLine(b_p1, b_p2, color=C_GOLD, stroke_width=1.9),
            Arrow(b_p2, b_p3, buff=0, color=C_GOLD, stroke_width=1.9, tip_length=0.12),
        )

        self.play(FadeIn(ch2_title, shift=DOWN * 0.08), run_time=0.50)
        for i, nd in enumerate(top_row):
            self.play(FadeIn(nd, shift=UP * 0.10), run_time=0.28)
            if i < 3:
                self.play(FadeIn(t_arrs[i]), run_time=0.10)
        self.play(Create(bridge), run_time=0.32)
        for i, nd in enumerate(bot_row):
            self.play(FadeIn(nd, shift=UP * 0.10), run_time=0.30)
            if i < 2:
                self.play(FadeIn(b_arrs[i]), run_time=0.10)
        self.wait(1.45)
        self.play(FadeOut(ch2_title, top_row, bot_row, t_arrs, b_arrs, bridge), run_time=0.45)

        # ---- PART B: 4-card summary of §2-8 + Chapter 3 teaser ----
        cards_data = [
            ("1. 施瓦茨灯笼", r"A_{m,n}\to 2\pi RH,\;L,\;+\infty", r"直径 $\to 0$ 但法向不收敛" + "\n" + r"$3\text{-}4\text{-}5$ 实算 $15\sqrt{3}>6\pi$", C_RED),
            ("2. 正交投影引理", r"\iint_Q \cos\theta\sqrt{EG-F^2}\,du\,dv", r"投影面积永远只缩不涨" + "\n" + r"斜面实算 $\frac{5}{4}\cdot\frac{4}{5}=1$", C_BLUE_LIGHT),
            ("3. 几何面积定理", r"(1-\varepsilon)A\le A(\mathcal{P})\le A", r"一致连续性 4 步严证" + "\n" + r"球冠 $z\ge\frac{4}{5}$ 比值 $\frac{9}{10}$", C_GOLD),
            ("4. 三大等价定义", r"\lim_{\varepsilon\to 0^+}\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon}", r"法向 · 管状体积 · Lebesgue" + "\n" + r"环面恒等于 $4\pi^2ar$", C_PURPLE),
        ]
        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=18.5, color=col, weight="BOLD")
            m_m = _fit_w(MathTex(math_s, font_size=18.0, color=WHITE), 2.72)
            d_m = _fit_w(rich_zh(desc_s, font_size=13.2, color=C_MUTED, aligned_edge=ORIGIN), 2.74)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=2.96,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_m.move_to(box.get_top() + DOWN * 0.50)
            m_m.move_to(box.get_center() + DOWN * 0.02)
            d_m.move_to(box.get_bottom() + UP * 0.62)
            cards.add(VGroup(box, t_m, m_m, d_m))
        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.86)

        cap = _swap_caption(
            self,
            cap,
            r"§2-8 为第一基本形式的面积积分提供了坚实无瑕的几何根基，也为第二章《正则曲面》画上圆满句号！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.36)
        self.wait(0.70)

        teaser_in = VGroup(
            zh("下一站：第 3 章《高斯映射的几何》（§3-2 高斯映射的定义与基本性质）", font_size=20.0, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"（可选附章：第 2 章附录·连续性与可微性简要回顾）　随后正式步入曲面的「弯曲」世界："
                + "\n"
                + r"微分法向量 $dN_p: T_p(S)\to T_p(S)$，引出第二基本形式 $II_p$、主曲率 $k_1,k_2$ 与高斯曲率 $K$！",
                font_size=14.8, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.15)
        _fit_w(teaser_in, 11.5)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.46)

        cap = _swap_caption(
            self,
            cap,
            r"下一章走进《高斯映射的几何》：看看法向量 $N(p)$ 的变化速率如何完全决定曲面的弯曲！",
        )
        self.play(Indicate(cards[2][2], color=C_GOLD, scale_factor=1.05), run_time=0.52)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.80)
        self.wait(2.15)
        self.play(FadeOut(*self.mobjects), run_time=0.72)
