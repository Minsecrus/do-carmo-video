"""
do Carmo《曲线与曲面的微分几何》 §1-7 平面曲线的整体性质 — Part 2 (Manim CE 2D)
(Global Properties of Plane Curves)

包含 4 幕：
- Act6FourVertexTheorem:          四顶点定理陈述 + Herglotz/do Carmo 完整反证法（凸曲线两弧符号矛盾）
- Act8FourVertexCounterexamples:  帕斯卡蚶线 r=1+2cosθ 完整手算（仅 2 顶点！）+ 抛物线(1) & 非凸(≥4)
- Act9CauchyCrofton:              Cauchy-Crofton 公式 + 动态扫描直线数交点 n(p,θ) + 4 步完整证明
- Act11BarbierAndCh1Outro:        Barbier 定理 + Reuleaux 勒洛三角形等宽滚动 + 第一章全景收官 & §2-2 预告
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arc,
    Arrow,
    Axes,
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
    ParametricFunction,
    Polygon,
    RIGHT,
    RoundedRectangle,
    Scene,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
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


# ===========================================================================
# Act 6: 定理二 — 四顶点定理陈述与 Herglotz / do Carmo 完整反证法
# ===========================================================================
class Act6FourVertexTheorem(Scene):
    def construct(self):
        header = make_header("六(上)、定理二：四顶点定理与力矩平衡")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"衔接 §1-6：顶点即曲率临界点 $k'(s)=0$——把 $k'(s)$ 想象成涂在曲线上的「正负电荷」，秒懂四顶点定理！",
        )

        # Top theorem banner
        thm_in = VGroup(
            zh("定理 2（四顶点定理，Four-Vertex Theorem — Mukhopadhyaya 1909）", font_size=19, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"任意平面简单闭凸曲线 $C$ 至少有 $4$ 个顶点（$k'(s)=0$）；注：Kneser (1912) 推广到任意简单闭曲线！",
                font_size=16, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.08)
        _fit_w(thm_in, 12.1)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.32, pad_y=0.12)
        thm_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(thm_card, shift=DOWN * 0.08), run_time=0.75)

        # Left diagram: Hypothetical convex egg curve cut by line L through p (k_max) and q (k_min)!
        d_box = RoundedRectangle(
            corner_radius=0.16, width=5.25, height=4.48,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.70 + DOWN * 0.30)
        cx, cy = d_box.get_center()[0], d_box.get_center()[1] + 0.06

        # Slightly tilted convex egg shape cut horizontally by L: ax+by+c=0
        def egg_pt(t: float) -> np.ndarray:
            return np.array([cx + 1.38 * np.cos(t), cy + (1.02 - 0.12 * np.cos(t)) * np.sin(t), 0.0])

        # Upper arc C1 (t: 0 -> pi, CCW from p at right to q at left): k decreases -> k' <= 0, L < 0
        arc_c1 = ParametricFunction(egg_pt, t_range=[0.0, np.pi], color=C_RED, stroke_width=4.6)
        # Lower arc C2 (t: pi -> 2*pi, CCW from q at left to p at right): k increases -> k' >= 0, L > 0
        arc_c2 = ParametricFunction(egg_pt, t_range=[np.pi, 2.0 * np.pi], color=C_GREEN, stroke_width=4.6)

        # Charge/torque markers along C1 (negative k', L<0 -> product >0) & C2 (positive k', L>0 -> product >0)!
        charges_c1 = VGroup(*[
            VGroup(
                Dot(egg_pt(t), radius=0.11, color=C_RED, fill_opacity=0.92),
                MathTex("-", font_size=16, color=WHITE).move_to(egg_pt(t)),
                Arrow(egg_pt(t) + UP * 0.08, egg_pt(t) + UP * 0.42, color=C_GOLD, buff=0.06, stroke_width=2.1, tip_length=0.10),
            )
            for t in np.linspace(0.24 * np.pi, 0.76 * np.pi, 4)
        ])
        charges_c2 = VGroup(*[
            VGroup(
                Dot(egg_pt(t), radius=0.11, color=C_GREEN, fill_opacity=0.92),
                MathTex("+", font_size=15, color=BG_COLOR).move_to(egg_pt(t)),
                Arrow(egg_pt(t) + DOWN * 0.08, egg_pt(t) + DOWN * 0.42, color=C_GOLD, buff=0.06, stroke_width=2.1, tip_length=0.10),
            )
            for t in np.linspace(1.24 * np.pi, 1.76 * np.pi, 4)
        ])

        p_pt = egg_pt(0.0)
        q_pt = egg_pt(np.pi)
        line_L = DashedLine(np.array([cx - 2.25, cy, 0]), np.array([cx + 2.25, cy, 0]), color=C_GOLD, stroke_width=2.4)
        L_lbl = MathTex(r"L:\;ax+by+c=0", font_size=16, color=C_GOLD).move_to(np.array([cx, cy + 0.23, 0]))
        v_arr = Arrow(np.array([cx, cy, 0]), np.array([cx, cy - 0.54, 0]), color=C_GOLD, buff=0, stroke_width=2.8, tip_length=0.14)
        v_lbl = MathTex(r"\mathbf{v}", font_size=18, color=C_GOLD).next_to(v_arr.get_end(), RIGHT, buff=0.06)

        dp = glowing_dot(p_pt, color=C_GOLD, radius=0.08)
        dq = glowing_dot(q_pt, color=C_BLUE_LIGHT, radius=0.08)
        # Place p_lbl / q_lbl cleanly OUTSIDE the egg curve so arc_c2 never intersects them!
        p_lbl = MathTex(r"p\;(k_{\max})", font_size=16, color=C_GOLD).move_to(p_pt + DOWN * 0.44 + RIGHT * 0.56)
        q_lbl = MathTex(r"q\;(k_{\min})", font_size=16, color=C_BLUE_LIGHT).move_to(q_pt + DOWN * 0.44 + LEFT * 0.56)

        c1_tag = rich_zh(r"$C_1$: 负电荷 $k'\le 0,\; L < 0 \Rightarrow k'L \ge 0$", font_size=14, color=C_RED, weight="BOLD").move_to(
            np.array([cx, d_box.get_top()[1] - 0.34, 0])
        )
        c2_tag = rich_zh(r"$C_2$: 正电荷 $k'\ge 0,\; L > 0 \Rightarrow k'L \ge 0$", font_size=14, color=C_GREEN, weight="BOLD").move_to(
            np.array([cx, d_box.get_bottom()[1] + 0.34, 0])
        )

        # Right card: Complete Herglotz proof by contradiction
        pt = rich_zh(r"反证法（假设仅有 $2$ 个变号顶点 $p, q$）", font_size=19, color=C_GOLD, weight="BOLD")
        p1 = rich_zh(r"1. 紧致性：$k(s)$ 在 $p$ 取最大、在 $q$ 取最小（若相等则是圆，处处为顶点）。", font_size=15, color=WHITE)
        p2 = rich_zh(r"2. 由凸性，直线 $L(s) = ax(s)+by(s)+c = 0$ 仅在 $p, q$ 交 $C$，切分 $C_1, C_2$：", font_size=15, color=C_MUTED)
        p3 = MathTex(
            r"k'(s)\,L(s) \ge 0\;\;(\not\equiv 0) \quad\Longrightarrow\quad \int_0^l k'(s)\,L(s)\,ds > 0",
            font_size=21, color=C_RED,
        )
        p4 = VGroup(
            rich_zh(r"3. 另一方面，由 $x'' = -k y',\; y'' = k x'$ 分部积分 + 周期性：", font_size=15, color=C_MUTED),
            MathTex(r"\int_0^l k' x\,ds = -\int_0^l k x'\,ds = -\int_0^l y''\,ds = -\bigl[y'\bigr]_0^l = 0", font_size=19, color=C_BLUE_LIGHT),
            MathTex(r"\int_0^l k' y\,ds = -\int_0^l k y'\,ds = +\int_0^l x''\,ds = +\bigl[x'\bigr]_0^l = 0", font_size=19, color=C_BLUE_LIGHT),
            MathTex(r"\int_0^l k'\cdot 1\,ds = \bigl[k\bigr]_0^l = 0 \;\;\Longrightarrow\;\; \int_0^l k'(s)\,L(s)\,ds \equiv 0", font_size=19, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        p5 = rich_zh(
            r"4. 矛盾（$0 > 0$）！故至少还有第 3 个变号顶点；因沿闭曲线变号必成对 $\Rightarrow$ 至少 $4$ 个！",
            font_size=15, color=C_GOLD, weight="BOLD",
        )
        p_in = VGroup(pt, p1, p2, p3, p4, p5).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(p_in, 6.65)
        p_card = make_info_card(p_in, border_color=C_BLUE, pad_x=0.25, pad_y=0.16)
        p_card.move_to(RIGHT * 2.85 + DOWN * 0.30)

        self.play(
            FadeIn(d_box), Create(arc_c1), Create(arc_c2),
            Create(line_L), FadeIn(L_lbl, v_arr, v_lbl, dp, dq, p_lbl, q_lbl),
            run_time=1.2,
        )
        self.play(FadeIn(charges_c1, charges_c2, c1_tag, c2_tag), run_time=0.9)
        cap = _swap_caption(
            self, cap,
            r"假如只有 $p, q$ 两个顶点：上弧红（$- \times - = +$）与下弧绿（$+ \times + = +$）绕轴 $L$ 同向推转，总力矩严格 $> 0$！",
        )
        self.play(FadeIn(p_card[0]), FadeIn(pt, p1), run_time=0.75)
        self.wait(0.8)
        self.play(FadeIn(p2, p3, shift=UP * 0.06), run_time=0.9)
        self.wait(1.3)

        cap = _swap_caption(
            self, cap,
            r"但用平面 Frenet 方程逐行分部积分：总电荷与绕任意轴 $L$ 的总力矩竟然恒等于 $0$（必须完美平衡）！",
        )
        self.play(FadeIn(p4[0], p4[1], shift=UP * 0.05), run_time=0.85)
        self.wait(0.85)
        self.play(FadeIn(p4[2], shift=UP * 0.05), run_time=0.75)
        self.wait(0.75)
        self.play(FadeIn(p4[3], shift=UP * 0.05), run_time=0.85)
        self.wait(1.1)

        cap = _swap_caption(
            self, cap,
            r"矛盾：$0 = \textstyle\int_0^l k' L\,ds > 0$！红绿电荷不可能只分两段，至少必须再变号——从而至少 $4$ 个顶点！",
        )
        self.play(FadeIn(p5, shift=UP * 0.06), run_time=0.75)
        self.play(Indicate(p3, color=C_RED, scale_factor=1.03), Indicate(p4[3], color=C_GREEN, scale_factor=1.03), run_time=0.85)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 8: 四顶点定理代数验算 — 帕斯卡蚶线 r = 1 + 2cosθ 反例 + 其他对比
# ===========================================================================
class Act8FourVertexCounterexamples(Scene):
    def construct(self):
        header = make_header("八、四顶点定理反例手算与边界条件")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"为什么刚才的 3D 帕斯卡蚶线 $r(\theta) = 1 + 2\cos\theta$ 只有 2 个顶点？直接用极坐标曲率公式严密算出来！",
        )

        # Left card: Full exact calculation of limacon r = 1 + 2cos(theta)
        lt = rich_zh(r"经典反例：帕斯卡蚶线 $r(\theta) = 1 + 2\cos\theta$", font_size=19, color=C_RED, weight="BOLD")
        l1 = MathTex(r"r' = -2\sin\theta, \qquad r'' = -2\cos\theta", font_size=21, color=C_MUTED)
        l2 = MathTex(r"r^2 + (r')^2 = 5 + 4\cos\theta \ge 1 > 0 \quad (\text{regular!})", font_size=20, color=WHITE)
        l3 = MathTex(r"r^2 + 2(r')^2 - r r'' = 9 + 6\cos\theta \ge 3 > 0", font_size=20, color=WHITE)
        l4 = MathTex(r"k(\theta) = \frac{9 + 6\cos\theta}{(5 + 4\cos\theta)^{3/2}} > 0 \quad (\text{everywhere!})", font_size=23, color=C_GOLD)
        l5 = VGroup(
            rich_zh(r"对 $\theta$ 求导（极值即顶点）：", font_size=15, color=C_MUTED),
            MathTex(r"\frac{dk}{d\theta} = \frac{12\,(2 + \cos\theta)\,\sin\theta}{(5 + 4\cos\theta)^{5/2}} = 0 \;\Longleftrightarrow\; \theta = 0,\;\pi", font_size=20, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        l6 = rich_zh(
            r"• $\theta = 0$（外环最右）：$k = \tfrac{5}{9}$（唯一极小）"
            + "\n"
            + r"• $\theta = \pi$（内环最右）：$k = 3$（唯一极大）",
            font_size=15, color=C_BLUE_LIGHT, aligned_edge=LEFT,
        )
        l_in = VGroup(lt, l1, l2, l3, l4, l5, l6).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(l_in, 6.20)
        l_card = make_info_card(l_in, border_color=C_RED, pad_x=0.25, pad_y=0.17)
        l_card.move_to(LEFT * 3.12 + UP * 0.08)

        # Right column: 3 crisp small visual boxes (Limacon 2, Parabola 1, Non-convex bean >=4)
        def mini_box(y_pos: float, title_s: str, sub_s: str, col: str) -> tuple[RoundedRectangle, VGroup]:
            box = RoundedRectangle(
                corner_radius=0.15, width=5.65, height=1.55,
                fill_color=C_PANEL_BG, fill_opacity=0.85, stroke_color=col, stroke_width=1.5,
            ).move_to(np.array([3.52, y_pos, 0.0]))
            t_m = rich_zh(title_s, font_size=16, color=col, weight="BOLD")
            s_m = rich_zh(sub_s, font_size=14, color=C_MUTED, aligned_edge=LEFT)
            txt = VGroup(t_m, s_m).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            _fit_w(txt, 3.25)
            txt.move_to(box.get_right() + LEFT * 1.85)
            return box, txt

        # 1) Limacon (self-intersecting -> only 2 vertices!)
        rb1, rt1 = mini_box(1.78, r"缺「简单」：仅 $2$ 个顶点", "自交闭合、处处 $k>0$\n不满足简单性假设", C_RED)
        c_lim = rb1.get_left() + RIGHT * 0.72
        lim_mob = ParametricFunction(
            lambda t: c_lim + 0.34 * (1.0 + 2.0 * np.cos(t)) * np.array([np.cos(t), np.sin(t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_RED, stroke_width=2.8,
        )
        lim_v1 = Dot(c_lim + np.array([0.34 * 3.0, 0, 0]), radius=0.055, color=C_BLUE_LIGHT)
        lim_v2 = Dot(c_lim + np.array([0.34 * 1.0, 0, 0]), radius=0.055, color=C_GOLD)

        # 2) Open parabola (not closed -> only 1 vertex!)
        rb2, rt2 = mini_box(0.05, r"缺「闭合」：仅 $1$ 个顶点", "开放抛物线 $y = x^2$\n仅原点 $(0,0)$ 为顶点", C_PURPLE)
        c_par = rb2.get_left() + RIGHT * 1.02 + DOWN * 0.44
        par_mob = ParametricFunction(
            lambda x: c_par + np.array([x, 1.35 * x**2, 0.0]),
            t_range=[-0.80, 0.80], color=C_PURPLE, stroke_width=2.8,
        )
        par_v = Dot(c_par, radius=0.055, color=C_GOLD)

        # 3) Non-convex simple closed bean (TRUE concave top dent via +0.38*cos(2t), centered cleanly inside rb3!)
        rb3, rt3 = mini_box(-1.68, r"非凸但简单闭：仍 $\ge 4$ 顶点", "Kneser (1912) 定理：\n凹陷处产生额外极小值！", C_GREEN)
        c_bn = rb3.get_left() + RIGHT * 1.02
        bn_fn = lambda t: c_bn + 0.30 * (1.44 - 0.48 * np.sin(t) + 0.38 * np.cos(2.0 * t)) * np.array([1.02 * np.cos(t), 0.96 * np.sin(t), 0.0])
        bn_mob = ParametricFunction(bn_fn, t_range=[0, 2 * np.pi], color=C_GREEN, stroke_width=2.8)
        bn_vs = VGroup(*[Dot(bn_fn(tt), radius=0.048, color=C_GOLD) for tt in (0.18, 0.5 * np.pi, np.pi - 0.18, 1.5 * np.pi)])
        bn_grp = VGroup(bn_mob, bn_vs).set_y(rb3.get_y())

        self.play(FadeIn(l_card[0]), FadeIn(lt, l1), run_time=0.75)
        self.wait(0.7)
        self.play(FadeIn(l2, l3, shift=UP * 0.05), run_time=0.95)
        self.wait(0.9)
        self.play(FadeIn(l4, shift=UP * 0.06), run_time=0.85)
        self.wait(1.0)
        self.play(FadeIn(l5, shift=UP * 0.06), run_time=0.95)
        self.wait(1.0)
        self.play(FadeIn(l6, shift=UP * 0.06), run_time=0.85)
        self.wait(1.1)

        cap = _swap_caption(
            self, cap,
            r"对照三大条件：「简单性」与「闭合性」缺一不可，而「凸性」只是为了简化证明（Kneser 定理对非凸也成立）！",
        )
        self.play(FadeIn(rb1, rt1), Create(lim_mob), FadeIn(lim_v1, lim_v2), run_time=0.85)
        self.wait(0.6)
        self.play(FadeIn(rb2, rt2), Create(par_mob), FadeIn(par_v), run_time=0.8)
        self.wait(0.6)
        self.play(FadeIn(rb3, rt3), Create(bn_mob), FadeIn(bn_vs), run_time=0.85)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 9: 定理三 — Cauchy-Crofton 公式 + 动态扫描直线数交点 + 4 步完整证明
# ===========================================================================
class Act9CauchyCrofton(Scene):
    def construct(self):
        header = make_header(r"九(下)、折线逼近、可加性与扫描测长")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"有了单线段 $2\Delta l$，把任意弯曲曲线用彩色内接折线 $P_m$ 加密逼近——交点数直接相加，总积分即 $2l$！",
        )

        # Top formula banner
        cc_eq = MathTex(
            r"\int_0^\pi \int_{-\infty}^{+\infty} n(p, \theta)\,dp\,d\theta \;=\; 2l",
            r"\qquad \Bigl(\text{equiv. } \iint_{p \ge 0,\; 0 \le \theta \le 2\pi} n(p,\theta)\,dp\,d\theta = 2l\Bigr)",
            font_size=24,
        )
        cc_eq[0].set_color(C_GOLD)
        cc_eq[1].set_color(C_MUTED)
        _fit_w(cc_eq, 12.2)
        top_card = make_info_card(cc_eq, border_color=C_GOLD, pad_x=0.30, pad_y=0.12)
        top_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(top_card, shift=DOWN * 0.08), run_time=0.8)

        # Left interactive panel: Smooth S-wave curve swept by oriented line L(p, theta): x cos θ + y sin θ = p
        s_box = RoundedRectangle(
            corner_radius=0.16, width=5.55, height=4.48,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.50 + DOWN * 0.30)
        ox, oy = s_box.get_center()[0], s_box.get_center()[1] + 0.14
        o_pt = np.array([ox, oy, 0.0])

        # Sample smooth curve C (S-wave yielding n = 0, 1, 2, 3 intersections!)
        ts = np.linspace(-1.0, 1.0, 360)
        pts_rel = np.column_stack([1.72 * ts, 0.88 * np.sin(3.35 * ts)])
        pts_world = np.column_stack([ox + pts_rel[:, 0], oy + pts_rel[:, 1], np.zeros_like(ts)])

        wave_curve = ParametricFunction(
            lambda t: np.array([ox + 1.72 * t, oy + 0.88 * np.sin(3.35 * t), 0.0]),
            t_range=[-1.0, 1.0], color=C_BLUE_LIGHT, stroke_width=4.0,
        )
        o_dot = Dot(o_pt, radius=0.045, color=C_MUTED)
        x_ref = DashedLine(o_pt + LEFT * 0.3, o_pt + RIGHT * 1.1, color=AXIS_COLOR, stroke_width=1.2)

        def _line_intersections(p_val: float, th: float) -> list[np.ndarray]:
            vals = pts_rel[:, 0] * np.cos(th) + pts_rel[:, 1] * np.sin(th) - p_val
            hits = []
            for i in range(len(vals) - 1):
                v0, v1 = vals[i], vals[i + 1]
                if v0 == 0.0:
                    hits.append(pts_world[i].copy())
                elif (v0 < 0.0 and v1 > 0.0) or (v0 > 0.0 and v1 < 0.0):
                    a = -v0 / (v1 - v0)
                    hits.append(pts_world[i] + a * (pts_world[i + 1] - pts_world[i]))
            return hits

        th_trk = ValueTracker(np.deg2rad(58.0))
        p_trk = ValueTracker(-0.55)

        def _clip_line(p_val: float, th: float) -> tuple[np.ndarray, np.ndarray]:
            u = np.array([np.cos(th), np.sin(th)])
            d = np.array([-np.sin(th), np.cos(th)])
            hw, hh = 2.45, 1.62
            t_lo, t_hi = -10.0, 10.0
            base = p_val * u
            for coord, lim in ((0, hw), (1, hh)):
                if abs(d[coord]) < 1e-6:
                    if abs(base[coord]) > lim:
                        return o_pt, o_pt
                else:
                    t1 = (-lim - base[coord]) / d[coord]
                    t2 = (lim - base[coord]) / d[coord]
                    t_lo = max(t_lo, min(t1, t2))
                    t_hi = min(t_hi, max(t1, t2))
            p_a = o_pt + np.array([base[0] + t_lo * d[0], base[1] + t_lo * d[1], 0.0])
            p_b = o_pt + np.array([base[0] + t_hi * d[0], base[1] + t_hi * d[1], 0.0])
            return p_a, p_b

        scan_line = always_redraw(lambda: Line(
            *_clip_line(p_trk.get_value(), th_trk.get_value()),
            color=C_GOLD, stroke_width=2.6,
        ))
        normal_seg = always_redraw(lambda: Line(
            o_pt,
            o_pt + p_trk.get_value() * np.array([np.cos(th_trk.get_value()), np.sin(th_trk.get_value()), 0.0]),
            color=C_RED, stroke_width=2.3,
        ))
        hit_dots = always_redraw(lambda: VGroup(*[
            glowing_dot(h, color=C_RED, radius=0.068)
            for h in _line_intersections(p_trk.get_value(), th_trk.get_value())
        ]))

        l_eq_tag = MathTex(r"L(p,\theta):\; x\cos\theta + y\sin\theta = p", font_size=17, color=C_GOLD).move_to(
            s_box.get_top() + DOWN * 0.29
        )
        n_pre = MathTex(r"n(p, \theta) =", font_size=22, color=C_RED)
        n_num = DecimalNumber(len(_line_intersections(-0.55, np.deg2rad(58.0))), num_decimal_places=0, font_size=24, color=C_RED)
        n_num.add_updater(lambda d: d.set_value(len(_line_intersections(p_trk.get_value(), th_trk.get_value()))))
        n_read = VGroup(n_pre, n_num).arrange(RIGHT, buff=0.08).move_to(s_box.get_bottom() + UP * 0.32 + LEFT * 1.15)

        p_pre = MathTex(r"p =", font_size=20, color=C_BLUE_LIGHT)
        p_num = DecimalNumber(-0.55, num_decimal_places=2, include_sign=True, font_size=21, color=C_BLUE_LIGHT)
        p_num.add_updater(lambda d: d.set_value(p_trk.get_value()))
        p_read = VGroup(p_pre, p_num).arrange(RIGHT, buff=0.07).move_to(s_box.get_bottom() + UP * 0.32 + RIGHT * 1.15)

        # Right card: 4-step do Carmo proof (invariance -> segment -> polygon -> smooth limit / Jacobian)
        rt = zh("完整证明（4 步：从线段到任意曲线）", font_size=19, color=C_BLUE_LIGHT, weight="BOLD")
        r1 = VGroup(
            rich_zh(r"1. 测度 $dp\,d\theta$ 具有刚体运动不变性：", font_size=15, color=C_MUTED),
            MathTex(r"\text{rot: } \theta'=\theta+\varphi \quad|\quad \text{shift: } p'=p+x_0\cos\theta+y_0\sin\theta \;\Rightarrow\; |\det J|=1", font_size=16, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r2 = VGroup(
            rich_zh(r"2. 单条线段 $[0, \Delta l]$（$p$ 落在 $0$ 与 $\Delta l\cos\theta$ 之间）：", font_size=15, color=C_MUTED),
            MathTex(r"\int_0^\pi \int_{-\infty}^{+\infty} n\,dp\,d\theta = \int_0^\pi \Delta l\,|\cos\theta|\,d\theta = 2\,\Delta l", font_size=20, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r3 = VGroup(
            rich_zh(r"3. 有限可加性 $\Rightarrow$ 对任意折线 $P = \bigcup S_i$ 精确成立：", font_size=15, color=C_MUTED),
            MathTex(r"\iint n_P\,dp\,d\theta = \sum_{i=1}^m \iint n_{S_i}\,dp\,d\theta = 2\sum \Delta l_i = 2\,\mathrm{len}(P)", font_size=19, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r4 = VGroup(
            rich_zh(r"4. 内接折线加密取极限（或光滑换元 $|\frac{\partial p}{\partial s}| = |\cos(\theta-\phi)|$）：", font_size=15, color=C_MUTED),
            MathTex(r"\int_0^l \int_0^\pi |\cos(\theta - \phi(s))|\,d\theta\,ds = \int_0^l 2\,ds = 2l", font_size=20, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r_in = VGroup(rt, r1, r2, r3, r4).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        _fit_w(r_in, 6.28)
        r_card = make_info_card(r_in, border_color=C_BLUE, pad_x=0.25, pad_y=0.17)
        r_card.move_to(RIGHT * 3.00 + DOWN * 0.30)

        # Build colored inscribed polylines P_3 -> P_6 -> P_12 approximating the smooth wave!
        seg_palette = [C_TEAL, C_GOLD, C_PURPLE, C_GREEN, C_RED, C_BLUE_LIGHT]

        def _make_polyline(m_segs: int) -> VGroup:
            tk = np.linspace(-1.0, 1.0, m_segs + 1)
            vs = [np.array([ox + 1.72 * t, oy + 0.88 * np.sin(3.35 * t), 0.0]) for t in tk]
            grp = VGroup()
            for j in range(m_segs):
                grp.add(Line(vs[j], vs[j + 1], color=seg_palette[j % len(seg_palette)], stroke_width=3.8))
            for v in vs:
                grp.add(Dot(v, radius=0.045, color=WHITE))
            return grp

        poly3 = _make_polyline(3)
        poly6 = _make_polyline(6)
        poly12 = _make_polyline(12)
        p_badge = MathTex(r"P_3", font_size=18, color=C_TEAL).move_to(s_box.get_corner(UP + LEFT) + RIGHT * 0.45 + DOWN * 0.68)

        self.play(FadeIn(s_box, l_eq_tag, o_dot, x_ref), Create(wave_curve.copy().set_stroke(opacity=0.25)), run_time=0.8)
        self.play(FadeIn(poly3, p_badge), run_time=0.6)
        self.wait(0.6)
        p_badge6 = MathTex(r"P_6", font_size=18, color=C_GOLD).move_to(p_badge)
        self.play(FadeOut(poly3, p_badge), FadeIn(poly6, p_badge6), run_time=0.65)
        self.wait(0.6)
        p_badge12 = MathTex(r"P_{12}", font_size=18, color=C_GREEN).move_to(p_badge)
        self.play(FadeOut(poly6, p_badge6), FadeIn(poly12, p_badge12), run_time=0.65)
        self.wait(0.6)
        self.play(FadeOut(poly12, p_badge12), Create(wave_curve), run_time=0.75)

        cap = _swap_caption(
            self, cap,
            r"现在实时扫描直线 $L(p, \theta)$：数出红色交点个数 $n(p, \theta)$，在所有 $(p, \theta)$ 上积分即得 $2l$！",
        )
        self.play(FadeIn(scan_line, normal_seg, hit_dots, n_read, p_read), run_time=0.5)
        self.play(p_trk.animate.set_value(0.55), run_time=2.2, rate_func=smooth)
        self.play(th_trk.animate.set_value(np.deg2rad(96.0)), p_trk.animate.set_value(0.15), run_time=1.9, rate_func=smooth)

        cap = _swap_caption(
            self, cap,
            r"四步严密证明：刚体不变性 $\to$ 单线段 $2\Delta l$ $\to$ 折线可加性 $\to$ 光滑极限（或直接雅可比换元）！",
        )
        self.play(FadeIn(r_card[0]), FadeIn(rt, r1), run_time=0.8)
        self.wait(0.85)
        self.play(FadeIn(r2, shift=UP * 0.05), run_time=0.8)
        self.wait(0.85)
        self.play(FadeIn(r3, shift=UP * 0.05), run_time=0.8)
        self.wait(0.85)
        # Split FadeIn and Indicate sequentially so r4[1] never stays at opacity=0!
        self.play(FadeIn(r4, shift=UP * 0.05), run_time=0.75)
        self.play(Indicate(r4[1], color=C_GOLD, scale_factor=1.03), run_time=0.65)
        self.wait(2.4)

        n_num.clear_updaters()
        p_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 11: Barbier 定理 (勒洛三角形等宽滚动) + 第一章全景收官 & §2-2 预告
# ===========================================================================
class Act11BarbierAndCh1Outro(Scene):
    def construct(self):
        # --- Part A: Barbier's Theorem & Reuleaux Triangle! ---
        header = make_header("十一、Barbier 定理与第一章收官")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"Cauchy-Crofton 公式的惊艳秒杀：所有恒定宽度为 $w$ 的凸闭曲线，周长竟然全部等于 $\pi w$（Barbier 定理）！",
        )

        # Left proof card + Reuleaux check
        bt = zh("推论：Barbier 定理（2 行秒杀！）", font_size=20, color=C_GOLD, weight="BOLD")
        b1 = rich_zh(r"设凸闭曲线 $C$ 在每个方向 $\theta \in [0, \pi]$ 宽度恒为 $w$：", font_size=15, color=C_MUTED)
        b2 = rich_zh(r"• 几乎对每个 $\theta$，交点数 $n(p,\theta)=2$ 恰在长 $w$ 的区间上", font_size=15, color=WHITE)
        b3 = MathTex(r"2l = \int_0^\pi 2w\,d\theta = 2\pi w \quad\Longrightarrow\quad l = \pi w", font_size=26, color=C_GOLD)
        b_div = Line(LEFT * 2.5, RIGHT * 2.5, color=AXIS_COLOR, stroke_width=1.2)
        b4 = zh("手算验证：Reuleaux 勒洛三角形", font_size=18, color=C_TEAL, weight="BOLD")
        b5 = rich_zh(r"由 $3$ 段半径 $w$、圆心角 $\tfrac{\pi}{3}$ 的圆弧拼成：", font_size=15, color=C_MUTED)
        b6 = MathTex(r"l = 3 \times \Bigl(w \cdot \frac{\pi}{3}\Bigr) = \pi w \quad \text{(same as a circle!)}", font_size=20, color=C_TEAL)
        b_in = VGroup(bt, b1, b2, b3, b_div, b4, b5, b6).arrange(DOWN, aligned_edge=LEFT, buff=0.17)
        _fit_w(b_in, 5.85)
        b_card = make_info_card(b_in, border_color=C_GOLD, pad_x=0.28, pad_y=0.22)
        b_card.move_to(LEFT * 3.28 + UP * 0.14)

        # Right live visual: Reuleaux triangle rotating smoothly between TWO FIXED horizontal lines y = ±w/2!
        r_box = RoundedRectangle(
            corner_radius=0.17, width=5.65, height=4.68,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_TEAL, stroke_width=1.5,
        ).move_to(RIGHT * 3.30 + UP * 0.14)
        rx, ry = r_box.get_center()[0], r_box.get_center()[1] + 0.02
        w_val = 2.24

        # Base Reuleaux triangle vertices (180 dense points) centered at origin
        rv = w_val / np.sqrt(3.0)
        base_verts = np.array([
            [rv * np.cos(np.pi / 2 + k * 2 * np.pi / 3), rv * np.sin(np.pi / 2 + k * 2 * np.pi / 3)]
            for k in range(3)
        ])
        arc_pts = []
        for k in range(3):
            ctr = base_verts[k]
            v_start = base_verts[(k + 1) % 3]
            v_end = base_verts[(k + 2) % 3]
            a0 = np.arctan2(v_start[1] - ctr[1], v_start[0] - ctr[0])
            a1 = np.arctan2(v_end[1] - ctr[1], v_end[0] - ctr[0])
            if a1 < a0:
                a1 += 2 * np.pi
            for ang in np.linspace(a0, a1, 60, endpoint=False):
                arc_pts.append([ctr[0] + w_val * np.cos(ang), ctr[1] + w_val * np.sin(ang)])
        base_reuleaux = np.array(arc_pts)

        phi_trk = ValueTracker(0.0)

        def _rot_reuleaux(phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            c, s = np.cos(phi), np.sin(phi)
            R = np.array([[c, -s], [s, c]])
            pts = base_reuleaux @ R.T
            verts = base_verts @ R.T
            y_mid = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))
            pts[:, 1] -= y_mid
            verts[:, 1] -= y_mid
            pts_3d = np.column_stack([rx + pts[:, 0], ry + pts[:, 1], np.zeros(len(pts))])
            verts_3d = np.column_stack([rx + verts[:, 0], ry + verts[:, 1], np.zeros(3)])
            top_hit = pts_3d[int(np.argmax(pts[:, 1]))]
            bot_hit = pts_3d[int(np.argmin(pts[:, 1]))]
            return pts_3d, verts_3d, top_hit, bot_hit

        top_jaw = Line(np.array([rx - 2.15, ry + 0.5 * w_val, 0]), np.array([rx + 2.15, ry + 0.5 * w_val, 0]), color=C_GOLD, stroke_width=3.0)
        bot_jaw = Line(np.array([rx - 2.15, ry - 0.5 * w_val, 0]), np.array([rx + 2.15, ry - 0.5 * w_val, 0]), color=C_GOLD, stroke_width=3.0)
        w_dim = Arrow(np.array([rx + 1.82, ry - 0.5 * w_val, 0]), np.array([rx + 1.82, ry + 0.5 * w_val, 0]), color=C_GOLD, buff=0.04, stroke_width=2.0, tip_length=0.12)
        w_dim2 = Arrow(np.array([rx + 1.82, ry + 0.5 * w_val, 0]), np.array([rx + 1.82, ry - 0.5 * w_val, 0]), color=C_GOLD, buff=0.04, stroke_width=2.0, tip_length=0.12)
        w_lbl = MathTex(r"w", font_size=22, color=C_GOLD).next_to(w_dim, RIGHT, buff=0.07)

        reul_mob = always_redraw(lambda: Polygon(
            *_rot_reuleaux(phi_trk.get_value())[0],
            color=C_TEAL, stroke_width=3.8, fill_color=C_TEAL, fill_opacity=0.22,
        ))
        inner_tri = always_redraw(lambda: Polygon(
            *_rot_reuleaux(phi_trk.get_value())[1],
            color=C_MUTED, stroke_width=1.4, stroke_opacity=0.6, fill_opacity=0.0,
        ))
        hit_top = always_redraw(lambda: Dot(_rot_reuleaux(phi_trk.get_value())[2], radius=0.065, color=C_GOLD))
        hit_bot = always_redraw(lambda: Dot(_rot_reuleaux(phi_trk.get_value())[3], radius=0.065, color=C_GOLD))

        r_tag = zh("恒宽滚动：两根金色夹线纹丝不动！", font_size=17, color=C_TEAL, weight="BOLD").move_to(r_box.get_top() + DOWN * 0.34)
        r_sub = rich_zh(r"任意转角下 $y_{\max} - y_{\min} \equiv w$", font_size=16, color=C_MUTED).move_to(r_box.get_bottom() + UP * 0.32)

        self.play(FadeIn(b_card, shift=RIGHT * 0.1), FadeIn(r_box, r_tag, r_sub), Create(top_jaw), Create(bot_jaw), FadeIn(w_dim, w_dim2, w_lbl), run_time=1.05)
        self.play(FadeIn(reul_mob, inner_tri, hit_top, hit_bot), run_time=0.55)
        self.play(phi_trk.animate.set_value(2.0 * np.pi / 3.0 * 2.0), run_time=4.8, rate_func=linear)
        self.wait(1.4)

        self.play(FadeOut(b_card, r_box, r_tag, r_sub, top_jaw, bot_jaw, w_dim, w_dim2, w_lbl, reul_mob, inner_tri, hit_top, hit_bot), run_time=0.55)

        # --- Part B: §1-7 & Chapter 1 Grand Finale Summary + Chapter 2 Teaser! ---
        cards_data = [
            ("1. 旋转指标与凸性", r"\int_0^l k\,ds = 2\pi I_\alpha", r"简单闭曲线 $I_\alpha=\pm 1$，" + "\n" + r"凸 $\iff k(s)\ge 0$", C_GREEN),
            ("2. 等周不等式", r"l^2 - 4\pi A \ge 0", "Schmidt 辅助圆证明，\n唯一极值是圆", C_GOLD),
            ("3. 四顶点定理", r"\#\{k'(s)=0\} \ge 4", "Herglotz 反证法；\n蚶线自交仅 2 顶点", C_RED),
            ("4. Cauchy-Crofton", r"\iint n\,dp\,d\theta = 2l", "数交点测弧长，\n" + r"秒杀 Barbier $l=\pi w$", C_BLUE_LIGHT),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=20, color=col, weight="BOLD")
            m_m = MathTex(math_s, font_size=20, color=WHITE)
            _fit_w(m_m, 2.66)
            d_m = rich_zh(desc_s, font_size=16, color=C_MUTED, aligned_edge=ORIGIN)
            _fit_w(d_m, 2.70)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=3.00,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_m.move_to(box.get_top() + DOWN * 0.54)
            m_m.move_to(box.get_center() + DOWN * 0.02)
            d_m.move_to(box.get_bottom() + UP * 0.64)
            cards.add(VGroup(box, t_m, m_m, d_m))

        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.86)

        cap = _swap_caption(
            self, cap,
            "恭喜通关第 1 章《曲线》！从参数曲线、弧长、向量积、Frenet 标架、规范形式到三大整体定理，体系圆满闭环！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.45)
        self.wait(0.8)

        teaser_in = VGroup(
            zh("全新篇章 · 第 2 章 §2-2：正则曲面（Regular Surfaces）", font_size=23, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"告别一维曲线，迈入二维曲面世界：局部参数化 $\mathbf{x}: U \subset \mathbb{R}^2 \to S \subset \mathbb{R}^3$ 与正则值原像定理！",
                font_size=19, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.19)
        _fit_w(teaser_in, 11.8)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.40, pad_y=0.24)
        teaser_card.next_to(cards, DOWN, buff=0.52)

        cap = _swap_caption(
            self, cap,
            "下一章我们将踏上高斯与黎曼开辟的壮丽舞台——正则曲面、第一基本形式、高斯曲率与 Gauss-Bonnet 定理！",
        )
        self.play(Indicate(cards[1][0], color=C_GOLD, scale_factor=1.04), run_time=0.6)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.85)
