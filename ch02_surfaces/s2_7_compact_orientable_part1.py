r"""
do Carmo《曲线与曲面的微分几何》 §2-7 紧致可定向曲面的刻画 — Part 1 (Manim CE 2D)
(A Characterization of Compact Orientable Surfaces)

包含 4 幕：
- Act1CompactIntro:            开篇主标题 + §2-6 命题 2 的逆问题 + 2D 闭曲线动态管状邻域动画 + 四步路线图
- Act2LocalTubeAndIFT:         步骤 1（命题 1 局部管状邻域）：F(u,v,t)=x+tN、det(dF)=|x_u∧x_v|>0、法线焦散相交演示
- Act3WorkedSphereJacobian:    【左图右算手算幕】单位球面 S^2(1) 在勾股点 p=(3/5,0,4/5) 逐行实算 J_F(0) 与 J_F(t)
- Act5GlobalTubeCompactProof:  步骤 2（命题 2 全局管状邻域）：揭穿 min(ε_i) 陷阱 + Bolzano-Weierstrass 序列反证法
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
    RoundedRectangle,
    Scene,
    UL,
    UP,
    UR,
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


def _pill_label(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.09, pad_y: float = 0.05) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.86,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 1: 开篇主标题 + §2-6 逆问题与 2D 管状邻域直觉 + 四步路线图
# ===========================================================================
class Act1CompactIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.50)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-7 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("紧致可定向曲面的刻画", font_size=52, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{A Characterization of Compact Orientable Surfaces}", font_size=26, color=C_MUTED)
        divider = Line(LEFT * 4.8, RIGHT * 4.8, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.24).move_to(UP * 0.50)
        hook = rich_zh(
            r"§2-6 证明了正则水平面 $f^{-1}(a)$ 必可定向；反过来，任意紧致可定向曲面 $S$ 都能写成某个 $g^{-1}(0)$ 吗？",
            font_size=21,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.44)
        _fit_w(hook, 12.2)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.9,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.86,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.25)
        self.play(FadeIn(en_title, shift=UP * 0.10), Create(divider), run_time=0.65)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.75)
        self.wait(1.45)
        self.play(FadeOut(backdrop, title_group, hook), run_time=0.55)

        # ---- PART B: Converse question + dynamic 2D tubular neighborhood growth ----
        header = make_header("一、核心问题：把 §2-6 命题 2 倒过来！")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"天才想法：沿着一致单位法向量 $N(p)$ 把紧致曲面 $S$ 双向「加厚」成管状邻域 $V_\varepsilon$，再令 $g(p+tN)=t$！",
        )

        # Left visual (~52%): smooth peanut closed curve thickening into tubular neighborhood V_eps!
        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.15, height=4.68,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE_LIGHT, stroke_width=1.55,
        ).move_to(LEFT * 3.22 + DOWN * 0.04)
        l_title = rich_zh(r"2D 剖面直觉：法向加厚出管状邻域 $V_\varepsilon$", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        oc = l_box.get_center() + DOWN * 0.14

        def curve_pt(th: float) -> np.ndarray:
            r = 1.18 + 0.34 * np.cos(2.0 * th)
            return oc + np.array([1.22 * r * np.cos(th), 0.92 * r * np.sin(th), 0.0])

        def curve_n(th: float) -> np.ndarray:
            eps = 1e-4
            t_vec = (curve_pt(th + eps) - curve_pt(th - eps)) / (2.0 * eps)
            n_raw = np.array([t_vec[1], -t_vec[0], 0.0])  # Outward for CCW curve
            return n_raw / np.linalg.norm(n_raw)

        base_curve = ParametricFunction(curve_pt, t_range=[0, 2 * np.pi, 0.04], color=WHITE, stroke_width=3.2)
        eps_trk = ValueTracker(0.02)

        def _build_tube() -> VGroup:
            ep = eps_trk.get_value()
            ths = np.linspace(0, 2 * np.pi, 97, endpoint=True)
            out_pts = [curve_pt(t) + ep * curve_n(t) for t in ths]
            in_pts = [curve_pt(t) - ep * curve_n(t) for t in ths]
            outer_c = ParametricFunction(lambda t: curve_pt(t) + ep * curve_n(t), t_range=[0, 2 * np.pi, 0.06], color=C_GOLD, stroke_width=2.0)
            inner_c = ParametricFunction(lambda t: curve_pt(t) - ep * curve_n(t), t_range=[0, 2 * np.pi, 0.06], color=C_BLUE_LIGHT, stroke_width=2.0)
            # Quad strips colored gold (+t outer) and cyan (-t inner); 96 intervals divisible by 3 -> seamless closure
            strips = VGroup()
            step = 3
            for i in range(0, len(ths) - 1, step):
                p0, p1 = curve_pt(ths[i]), curve_pt(ths[i + step])
                o0, o1 = out_pts[i], out_pts[i + step]
                i0, i1 = in_pts[i], in_pts[i + step]
                strips.add(Polygon(p0, p1, o1, o0, fill_color=C_GOLD, fill_opacity=0.22, stroke_width=0))
                strips.add(Polygon(p0, p1, i1, i0, fill_color=C_BLUE, fill_opacity=0.24, stroke_width=0))
            segs = VGroup()
            for tk in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                p = curve_pt(tk)
                nv = curve_n(tk)
                segs.add(Line(p - ep * nv, p + ep * nv, color=C_MUTED, stroke_width=1.2, stroke_opacity=0.65))
                if ep > 0.14:
                    segs.add(Arrow(p, p + ep * nv, buff=0, color=C_GREEN, stroke_width=2.2, tip_length=0.11))
            return VGroup(strips, segs, outer_c, inner_c)

        tube_dyn = always_redraw(_build_tube)

        ep_num = DecimalNumber(0.02, num_decimal_places=2, font_size=21, color=C_GOLD)
        ep_row = VGroup(
            rich_zh(r"管半径 $\varepsilon =$", font_size=15, color=WHITE),
            ep_num,
            rich_zh(r"（外侧 $g>0$，内侧 $g<0$）", font_size=13.5, color=C_MUTED),
        ).arrange(RIGHT, buff=0.08).move_to(l_box.get_bottom() + UP * 0.34)
        ep_num.add_updater(lambda d: d.set_value(eps_trk.get_value()))

        # Right side (~44%): Equivalence bridge cards
        rw = 5.85
        rx = RIGHT * 3.36
        c_known_zh = _fixed_w_card(
            VGroup(
                rich_zh(r"已知（§2-6 命题 2）", font_size=15.5, color=C_GREEN, weight="BOLD"),
                rich_zh(r"$S = f^{-1}(a)$（$a$ 为 $f: V\to\mathbb{R}$ 的正则值）", font_size=14.2, color=WHITE),
                rich_zh(r"$\Longrightarrow\; N = \frac{\nabla f}{|\nabla f|} \;\Longrightarrow\; S$ 必可定向！", font_size=14.5, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
            rw, C_GREEN, pad_y=0.13,
        )
        c_goal = _fixed_w_card(
            VGroup(
                rich_zh(r"本节主定理（§2-7 逆定理！）", font_size=16.0, color=C_GOLD, weight="BOLD"),
                rich_zh(r"设 $S\subset\mathbb{R}^3$ 为紧致、可定向正则曲面，则存在：", font_size=14.0, color=WHITE),
                rich_zh(r"$\bullet$ 开邻域 $V_\varepsilon \supset S$（统一半径 $\varepsilon > 0$ 的管状邻域）", font_size=13.6, color=C_BLUE_LIGHT),
                rich_zh(r"$\bullet$ 光滑有向距离函数 $g: V_\varepsilon \to (-\varepsilon, \varepsilon)$", font_size=13.6, color=C_GOLD),
                MathTex(r"g^{-1}(0) = S,\qquad \nabla g(p) = N(p) \neq \mathbf{0}\;\;(\forall\,p\in S)", font_size=18.0, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.085),
            rw, C_GOLD, pad_y=0.14,
        )
        c_why = _fixed_w_card(
            VGroup(
                rich_zh(r"两大假设各自负责什么？", font_size=15.0, color=C_PURPLE, weight="BOLD"),
                rich_zh(r"1. 可定向 $\Rightarrow$ 全局连续法向 $N(p)$，定出 $\pm t$ 符号！", font_size=13.4, color=WHITE),
                rich_zh(r"2. 紧致性 $\Rightarrow$ 存在统一 $\varepsilon > 0$，法线段互不相交！", font_size=13.4, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.075),
            rw, C_PURPLE, pad_y=0.12,
        )
        rhs = VGroup(c_known_zh, c_goal, c_why).arrange(DOWN, buff=0.20).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, l_title, tube_dyn, base_curve, ep_row), FadeIn(c_known_zh, shift=LEFT * 0.14), run_time=0.85)
        self.play(eps_trk.animate.set_value(0.36), FadeIn(c_goal, shift=LEFT * 0.14), run_time=1.8, rate_func=smooth)
        self.play(FadeIn(c_why, shift=LEFT * 0.14), run_time=0.75)

        s_lbl = _pill_label(MathTex(r"S:\,g=0", font_size=16, color=WHITE), WHITE).move_to(oc + UP * 0.04)
        self.play(FadeIn(s_lbl), run_time=0.40)
        self.wait(1.3)
        ep_num.clear_updaters()
        self.play(FadeOut(l_box, l_title, tube_dyn, base_curve, ep_row, s_lbl, rhs), run_time=0.48)

        # ---- PART C: 4-step roadmap ----
        cap = _swap_caption(
            self,
            cap,
            r"本节四步走：局部加厚（反函数定理）$\to$ 全局统一 $\varepsilon$（紧致性）$\to$ 有向距离 $g$ $\to$ 延拓到全空间 $\mathbb{R}^3$！",
        )
        steps_data = [
            ("STEP 1", "局部管状邻域", r"\det(dF)\big|_{t=0}=|\mathbf{x}_u\wedge\mathbf{x}_v|", r"法向映射 $F=\mathbf{x}+tN$" + "\n" + r"球面 $(\frac{3}{5},0,\frac{4}{5})$ 实算", C_BLUE_LIGHT),
            ("STEP 2", "紧致性全局化", r"p_n+t_nN(p_n) = q_n+s_nN(q_n)", r"序列反证法证统一 $\varepsilon>0$" + "\n" + r"非紧与莫比乌斯反例", C_GOLD),
            ("STEP 3", "有向距离函数", r"g(p+tN)=t,\;\;|\nabla g|\equiv 1", r"证 $0$ 为正则值与 $\nabla g=N$" + "\n" + r"球面与环面代入验算", C_GREEN),
            ("STEP 4", "延拓到全空间", r"G:\mathbb{R}^3\to[-1,1]", r"光滑平台函数 $\rho(t)$" + "\n" + r"四等价刻画定理收官", C_PURPLE),
        ]
        cards = VGroup()
        for tag_s, name_s, eq_s, desc_s, col in steps_data:
            box = RoundedRectangle(
                corner_radius=0.18, width=3.02, height=3.18,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            tag_m = MathTex(rf"\text{{{tag_s}}}", font_size=18, color=col).move_to(box.get_top() + DOWN * 0.38)
            name_m = _fit_w(zh(name_s, font_size=19, color=WHITE, weight="BOLD"), 2.66).next_to(tag_m, DOWN, buff=0.16)
            eq_m = _fit_w(MathTex(eq_s, font_size=19.5, color=col), 2.66).move_to(box.get_center() + DOWN * 0.12)
            desc_m = _fit_w(rich_zh(desc_s, font_size=13.5, color=C_MUTED, aligned_edge=ORIGIN), 2.66).move_to(box.get_bottom() + UP * 0.56)
            cards.add(VGroup(box, tag_m, name_m, eq_m, desc_m))
        cards.arrange(RIGHT, buff=0.28).move_to(UP * 0.14)

        for idx, card in enumerate(cards):
            self.play(FadeIn(card, shift=UP * 0.18), run_time=0.38)
            if idx < 3:
                arr = Arrow(
                    cards[idx].get_right(), cards[idx + 1].get_left(),
                    buff=0.05, color=C_MUTED, stroke_width=2.0, tip_length=0.14,
                )
                self.play(FadeIn(arr), run_time=0.12)

        self.wait(1.45)
        self.play(FadeOut(*self.mobjects), run_time=0.58)


# ===========================================================================
# Act 2: 步骤 1 — 局部管状邻域（命题 1）与法线焦散相交演示
# ===========================================================================
class Act2LocalTubeAndIFT(Scene):
    def construct(self):
        header = make_header("二、命题 1：局部管状邻域与反函数定理")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"先看局部：把二维参数域 $U$ 沿法向厚化成三维圆柱 $U\times(-\delta,\delta)$，用反函数定理保证法线段互不相交！",
        )

        # ---- Left (~52%): Parabolic arc z = x^2/2 normal rays growing until crossing at focal point (0, 1)! ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.12, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE_LIGHT, stroke_width=1.55,
        ).move_to(LEFT * 3.24 + DOWN * 0.04)
        lt = rich_zh(r"抛物线剖面 $z = \tfrac{1}{2}x^2$：法线何时开始相交？", font_size=16.0, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        # Origin (0,0) placed near bottom center of left box; scale = 1.65 units per math 1.0
        sc = 1.62
        o_pt = l_box.get_center() + DOWN * 1.10

        def m2s(mx: float, mz: float) -> np.ndarray:
            return o_pt + np.array([mx * sc, mz * sc, 0.0])

        def para_n(mx: float) -> np.ndarray:
            v = np.array([-mx, 1.0, 0.0])
            return v / np.linalg.norm(v)

        x_ax = Line(m2s(-1.55, 0.0), m2s(1.55, 0.0), color=AXIS_COLOR, stroke_width=1.1, stroke_opacity=0.5)
        z_ax = Line(m2s(0.0, -0.35), m2s(0.0, 1.65), color=AXIS_COLOR, stroke_width=1.1, stroke_opacity=0.5)
        para = ParametricFunction(lambda x: m2s(x, 0.5 * x * x), t_range=[-1.35, 1.35, 0.05], color=C_BLUE_LIGHT, stroke_width=3.2)

        # Center of curvature (0, 1) at vertex (0, 0), kappa = 1 (distinct from conic focus (0, 1/2)!)
        f_pt = m2s(0.0, 1.0)
        f_dot = glowing_dot(f_pt, C_RED, 0.065)
        f_lbl = _pill_label(rich_zh(r"曲率中心 $(0,1)$：$t=\tfrac{1}{\kappa}=1$", font_size=11.6, color=C_RED), C_RED).move_to(m2s(0.92, 1.56))
        f_leader = DashedLine(f_pt + UP * 0.06 + RIGHT * 0.06, f_lbl.get_bottom() + LEFT * 0.30, color=C_RED, stroke_width=1.3, stroke_opacity=0.8)
        v_dot = Dot(m2s(0.0, 0.0), radius=0.06, color=C_GOLD)
        v_lbl = _pill_label(MathTex(r"p=(0,0)", font_size=14.8, color=C_GOLD), C_GOLD).move_to(m2s(0.46, -0.20))

        t_len = ValueTracker(0.50)

        def _build_rays() -> VGroup:
            tl = t_len.get_value()
            xs = np.linspace(-1.10, 1.10, 11)
            safe = tl < 0.96
            ray_col = C_GREEN if safe else C_RED
            grp = VGroup()
            for mx in xs:
                p = m2s(mx, 0.5 * mx * mx)
                nv = para_n(mx)
                end_pos = p + (tl * sc) * nv
                end_neg = p - (min(tl, 0.32) * sc) * nv
                grp.add(Line(end_neg, end_pos, color=ray_col, stroke_width=1.9, stroke_opacity=0.82))
            # Offset parallel curve at +tl (keep bold bright GOLD so swallowtail cusp pops clearly against red rays!)
            off_c = ParametricFunction(
                lambda x: m2s(x, 0.5 * x * x) + (tl * sc) * para_n(x),
                t_range=[-1.15, 1.15, 0.04],
                color=C_GOLD,
                stroke_width=3.1 if not safe else 2.5,
            )
            grp.add(off_c)
            return grp

        rays_dyn = always_redraw(_build_rays)

        t_nm = DecimalNumber(0.50, num_decimal_places=2, font_size=20, color=C_GREEN)
        det_nm = DecimalNumber(0.25, num_decimal_places=2, font_size=20, color=C_GOLD)
        status_row = VGroup(
            MathTex(r"t =", font_size=19, color=WHITE),
            t_nm,
            MathTex(r",\;\;\det dF(0,0,t)=(1-t)^2 =", font_size=18, color=C_MUTED),
            det_nm,
        ).arrange(RIGHT, buff=0.06).move_to(l_box.get_bottom() + UP * 0.34)
        _fit_w(status_row, 5.72)

        def _upd_t(d: DecimalNumber):
            v = t_len.get_value()
            d.set_value(v)
            d.set_color(C_GREEN if v < 0.96 else C_RED)

        def _upd_det(d: DecimalNumber):
            v = t_len.get_value()
            d.set_value((1.0 - v) ** 2)
            d.set_color(C_GOLD if abs(1.0 - v) > 0.08 else C_RED)

        t_nm.add_updater(_upd_t)
        det_nm.add_updater(_upd_det)

        self.play(FadeIn(l_box, lt, x_ax, z_ax, rays_dyn, para, v_dot, v_lbl, f_dot, f_leader, f_lbl, status_row), run_time=0.85)

        # ---- Right (~44%): Rigorous derivation of Proposition 1 ----
        rw = 5.88
        rx = RIGHT * 3.36
        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"1. 构造法向加厚映射 $F: U\times(-\delta,\delta)\to\mathbb{R}^3$", font_size=14.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"F(u,v,t) := \mathbf{x}(u,v) + t\,N(u,v)", font_size=21, color=C_GOLD),
                rich_zh(r"其中 $\mathbf{x}(u_0,v_0)=p$，$N=\frac{\mathbf{x}_u\wedge\mathbf{x}_v}{|\mathbf{x}_u\wedge\mathbf{x}_v|}$ 为光滑单位法场。", font_size=13.0, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            rw, C_BLUE_LIGHT, pad_y=0.11,
        )
        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"2. 在 $t=0$ 处求三个偏导向量（$J_F$ 的三列）", font_size=14.8, color=C_GREEN, weight="BOLD"),
                MathTex(r"F_u\big|_{t=0}=\mathbf{x}_u,\quad F_v\big|_{t=0}=\mathbf{x}_v,\quad F_t\big|_{t=0}=N", font_size=19.5, color=WHITE),
                MathTex(
                    r"\det(dF)\big|_{t=0} = \langle \mathbf{x}_u\wedge\mathbf{x}_v,\, N\rangle = |\mathbf{x}_u\wedge\mathbf{x}_v| = \sqrt{EG-F^2} > 0!",
                    font_size=16.5, color=C_GREEN,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.075),
            rw, C_GREEN, pad_y=0.11,
        )
        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"3. 反函数定理 $\implies$ 局部微分同胚！", font_size=14.8, color=C_GOLD, weight="BOLD"),
                rich_zh(r"存在开邻域 $U_p\subset U$（记 $W_p=\mathbf{x}(U_p)$）及 $\varepsilon_p > 0$，使", font_size=13.2, color=WHITE),
                rich_zh(r"$F: U_p\times(-\varepsilon_p,\varepsilon_p) \xrightarrow{\;\sim\;} V_p \subset \mathbb{R}^3$（$V_p$ 为开集）", font_size=14.0, color=C_GOLD),
                rich_zh(r"为 $C^\infty$ 微分同胚 $\Rightarrow$ $W_p$ 上长 $2\varepsilon_p$ 法线段互不相交！", font_size=13.0, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            rw, C_GOLD, pad_y=0.11,
        )
        c4 = _fixed_w_card(
            VGroup(
                rich_zh(r"左图检验：抛物线剖面 $z=\tfrac{1}{2}x^2$ 在 $(0,0)$ 处", font_size=13.8, color=C_RED, weight="BOLD"),
                rich_zh(r"$t<1$ 时平行线光滑无交；$t=1$ 撞上曲率中心 $(0,1)$；", font_size=12.8, color=WHITE),
                rich_zh(r"$t>1$ 时法线交叉打结，等距线出现「燕尾尖点」！", font_size=12.8, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_RED, pad_y=0.10,
        )
        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.13).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(c1, shift=LEFT * 0.12), run_time=0.72)
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.78)
        self.play(Indicate(c2[1][2], color=C_GREEN, scale_factor=1.03), run_time=0.48)
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.78)
        self.wait(0.45)

        cap = _swap_caption(
            self,
            cap,
            r"注意 $\varepsilon_p$ 不能太大！看左图：当 $t$ 越过 $1/\kappa = 1$ 时，$\det dF$ 归零，法线交叉并在平行曲线上折出尖点！",
        )
        self.play(FadeIn(c4, shift=LEFT * 0.12), t_len.animate.set_value(1.00), run_time=1.35, rate_func=smooth)
        self.wait(0.45)
        self.play(t_len.animate.set_value(1.38), run_time=1.2, rate_func=smooth)
        self.wait(0.6)
        self.play(t_len.animate.set_value(0.55), run_time=1.0, rate_func=smooth)
        self.wait(0.95)
        t_nm.clear_updaters()
        det_nm.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 3: 【左图右算 · 数-色-形强绑定】单位球面 S^2(1) 勾股点 (3/5, 0, 4/5) 实算
# ===========================================================================
class Act3WorkedSphereJacobian(Scene):
    def construct(self):
        header = make_header(r"三、代入实算：$S^2(1)$ 在 $p=(\tfrac{3}{5},0,\tfrac{4}{5})$ 的 $J_F(t)$")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"老熟人登场！把单位球面 $S^2(1)$ 与勾股点 $p=(\tfrac{3}{5},0,\tfrac{4}{5})$ 代入 $F(u,v,t)$，每一步都能心算验算！",
        )

        # ---- Left (~52%): Exact y=0 cross-section x^2 + z^2 = (1+t)^2 ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.16, height=4.84,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(LEFT * 3.22 + DOWN * 0.04)
        lt = rich_zh(r"纵截面 $y=0$：单位圆与平行圆 $r = 1 + t$", font_size=16.0, color=C_TEAL, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.32)

        oc = l_box.get_center() + DOWN * 1.38 + LEFT * 0.92
        sc = 1.44  # Uniform scale so z_ax (<=1.72) stays well below card title and r=1.5 fits with margin!

        def p2s(mx: float, mz: float) -> np.ndarray:
            return oc + np.array([mx * sc, mz * sc, 0.0])

        x_ax = Arrow(p2s(-0.38, 0.0), p2s(2.42, 0.0), buff=0, color=AXIS_COLOR, stroke_width=1.4, tip_length=0.11)
        z_ax = Arrow(p2s(0.0, -0.32), p2s(0.0, 1.72), buff=0, color=AXIS_COLOR, stroke_width=1.4, tip_length=0.11)
        xl = MathTex("x", font_size=17, color=C_MUTED).next_to(x_ax.get_end(), RIGHT, buff=0.05)
        zl = MathTex("z", font_size=17, color=C_MUTED).next_to(z_ax.get_end(), RIGHT, buff=0.07)
        o_dot = Dot(oc, radius=0.055, color=C_RED)
        o_lbl = MathTex("(0,0)", font_size=14.5, color=C_RED).next_to(o_dot, DOWN + LEFT, buff=0.07)

        # Static reference unit quarter-arc x^2+z^2=1 (t=0)
        s2_arc = Arc(radius=1.0 * sc, start_angle=-0.06, angle=np.pi * 0.53, arc_center=oc, color=C_BLUE_LIGHT, stroke_width=3.2)
        s2_tag = _pill_label(MathTex(r"S^2(r=1)", font_size=12.8, color=C_BLUE_LIGHT), C_BLUE_LIGHT).move_to(p2s(1.06, -0.22))

        # Pythagorean point p = (3/5, 4/5) with dashed projection triangle (3/5, 4/5, 1)
        px, pz = 0.6, 0.8
        p_pos = p2s(px, pz)
        dash_x = DashedLine(p2s(px, 0), p_pos, color=C_MUTED, stroke_width=1.2)
        dash_z = DashedLine(p2s(0, pz), p_pos, color=C_MUTED, stroke_width=1.2)
        tx_lbl = MathTex(r"\tfrac{3}{5}", font_size=15, color=C_GOLD).next_to(p2s(px, 0), DOWN, buff=0.06)
        tz_lbl = MathTex(r"\tfrac{4}{5}", font_size=15, color=C_GOLD).next_to(p2s(0, pz), LEFT, buff=0.06)
        p_dot = glowing_dot(p_pos, C_GOLD, 0.065)
        p_lbl = _pill_label(MathTex(r"p=(\tfrac{3}{5},0,\tfrac{4}{5})", font_size=12.2, color=C_GOLD), C_GOLD).move_to(p2s(-0.62, 1.18))
        p_lbl.next_to(p2s(0.04, 1.16), RIGHT, buff=0.03)
        p_lbl_l = DashedLine(p_pos + UP * 0.05 + LEFT * 0.04, p_lbl.get_bottom() + RIGHT * 0.14, color=C_GOLD, stroke_width=1.1, stroke_opacity=0.75)

        # Color-locked basis arrows at p: x_u (BLUE_LIGHT), N (GREEN) — faithful proportional scale v_sc = 0.52
        v_sc = 0.52
        xu_end = p_pos + sc * v_sc * np.array([1.0, -0.75, 0.0])
        xu_vec = Arrow(p_pos, xu_end, buff=0, color=C_BLUE_LIGHT, stroke_width=3.3, tip_length=0.13)
        xu_lbl = _pill_label(MathTex(r"\mathbf{x}_u=(1,0,-\tfrac{3}{4})", font_size=12.2, color=C_BLUE_LIGHT), C_BLUE_LIGHT).move_to(p2s(1.98, 0.42))
        xu_leader = DashedLine(xu_end, xu_lbl.get_left(), color=C_BLUE_LIGHT, stroke_width=1.1, stroke_opacity=0.75)

        n_end = p_pos + sc * v_sc * np.array([0.6, 0.8, 0.0])
        n_vec = Arrow(p_pos, n_end, buff=0, color=C_GREEN, stroke_width=3.3, tip_length=0.13)
        n_lbl = _pill_label(MathTex(r"N=(\tfrac{3}{5},0,\tfrac{4}{5})", font_size=12.2, color=C_GREEN), C_GREEN).move_to(p2s(1.78, 1.28))
        n_leader = DashedLine(n_end, n_lbl.get_left(), color=C_GREEN, stroke_width=1.1, stroke_opacity=0.75)

        # Normal ray line from origin through p out to r=1.68
        n_ray = DashedLine(oc, p2s(1.68 * px, 1.68 * pz), color=C_GREEN, stroke_width=1.4, stroke_opacity=0.55)

        # Dynamic parallel circle r = 1 + t and moving q(t) = (1+t)p
        t_trk = ValueTracker(0.0)

        def _dyn_shell() -> VGroup:
            tv = t_trk.get_value()
            rr = max(0.0, 1.0 + tv)
            col = C_GOLD if tv > 0.04 else (C_BLUE_LIGHT if abs(tv) <= 0.04 else ("#DFB6FF" if rr > 0.06 else C_RED))
            g = VGroup()
            if rr > 0.04:
                arc_r = min(rr, 1.60)
                g.add(Arc(radius=arc_r * sc, start_angle=-0.04, angle=np.pi * 0.52, arc_center=oc, color=col, stroke_width=2.6))
                q_pt = p2s(rr * px, rr * pz)
                # Exact proportional tangent F_u(t) = (1+t) x_u (same base multiplier v_sc!)
                fu_end = q_pt + sc * v_sc * rr * np.array([1.0, -0.75, 0.0])
                if np.linalg.norm(fu_end - q_pt) > 0.14:
                    g.add(Arrow(q_pt, fu_end, buff=0, color=col, stroke_width=2.6, tip_length=0.11))
                g.add(Dot(q_pt, radius=0.070, color=col))
            else:
                g.add(glowing_dot(oc, C_RED, 0.095))
            return g

        shell_dyn = always_redraw(_dyn_shell)

        # Live readout inside bottom of left card with crisp '|' separators
        t_num = DecimalNumber(0.00, num_decimal_places=2, include_sign=True, font_size=17.5, color=C_GOLD)
        r_num = DecimalNumber(1.00, num_decimal_places=2, font_size=17.5, color=C_TEAL)
        d_num = DecimalNumber(1.25, num_decimal_places=2, font_size=17.5, color=C_GREEN)
        hud_row = VGroup(
            MathTex(r"t=", font_size=16.5, color=C_GOLD), t_num,
            MathTex(r"\;|\;", font_size=16.5, color=C_MUTED),
            MathTex(r"r=1+t=", font_size=15.8, color=C_TEAL), r_num,
            MathTex(r"\;|\;", font_size=16.5, color=C_MUTED),
            MathTex(r"\det J_F=\tfrac{5}{4}(1+t)^2=", font_size=15.4, color=C_GREEN), d_num,
        ).arrange(RIGHT, buff=0.06).move_to(l_box.get_bottom() + UP * 0.28)
        _fit_w(hud_row, 5.76)

        t_num.add_updater(lambda d: d.set_value(t_trk.get_value()))
        r_num.add_updater(lambda d: d.set_value(1.0 + t_trk.get_value()))
        d_num.add_updater(lambda d: (d.set_value(1.25 * (1.0 + t_trk.get_value()) ** 2), d.set_color(C_RED if abs(1.0 + t_trk.get_value()) < 0.08 else C_GREEN)))

        # ---- Right (~44%): Step-by-step color-locked hand calculation ----
        rw = 5.84
        rx = RIGHT * 3.38

        s1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 局部图卡与勾股点（$3\text{-}4\text{-}5$ 直角三角形）", font_size=14.2, color=C_GOLD, weight="BOLD"),
                MathTex(r"\mathbf{x}(u,v)=\big(u,\,v,\,\sqrt{1-u^2-v^2}\big),\quad (u_0,v_0)=\big(\tfrac{3}{5},0\big)", font_size=16.5, color=WHITE),
                MathTex(r"z_0 = \sqrt{1-\tfrac{9}{25}} = \tfrac{4}{5} \;\Longrightarrow\; p = \big(\tfrac{3}{5},\,0,\,\tfrac{4}{5}\big)", font_size=16.5, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GOLD, pad_y=0.095,
        )

        s2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 切向量（蓝）与单位法向量（绿）", font_size=14.2, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"z_u=-\tfrac{u}{z}=-\tfrac{3}{4},\;\; z_v=0 \;\Rightarrow\; \mathbf{x}_u=\big(1,0,-\tfrac{3}{4}\big),\;\; \mathbf{x}_v=(0,1,0)", font_size=15.4, color=C_BLUE_LIGHT),
                MathTex(r"\mathbf{x}_u\wedge\mathbf{x}_v=\big(\tfrac{3}{4},0,1\big),\quad |\mathbf{x}_u\wedge\mathbf{x}_v|=\sqrt{\tfrac{9}{16}+1}=\tfrac{5}{4}", font_size=16.0, color=WHITE),
                MathTex(r"N = \frac{(3/4,0,1)}{5/4} = \big(\tfrac{3}{5},\,0,\,\tfrac{4}{5}\big) = p", font_size=16.2, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_BLUE_LIGHT, pad_y=0.095,
        )

        s3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 直接展开 $3\times 3$ 行列式（按第 2 行展开！）", font_size=14.2, color=C_GREEN, weight="BOLD"),
                MathTex(
                    r"J_F(0) = \begin{pmatrix} 1 & 0 & 3/5 \\ 0 & 1 & 0 \\ -3/4 & 0 & 4/5 \end{pmatrix}"
                    r"\;\Rightarrow\; \det = \tfrac{4}{5}+\tfrac{9}{20} = \tfrac{25}{20} = \tfrac{5}{4}",
                    font_size=16.2, color=C_GREEN,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GREEN, pad_y=0.095,
        )

        s4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 任意 $t$：$F=(1+t)\mathbf{x} \Rightarrow \det J_F(t)=\tfrac{5}{4}(1+t)^2$", font_size=14.0, color=C_PURPLE, weight="BOLD"),
                VGroup(
                    MathTex(r"t=+\tfrac{1}{2}:\;\tfrac{45}{16}", font_size=15.0, color=C_GOLD),
                    MathTex(r"t=0:\;\tfrac{5}{4}", font_size=15.0, color=C_BLUE_LIGHT),
                    MathTex(r"t=-\tfrac{1}{2}:\;\tfrac{5}{16}", font_size=15.0, color="#DFB6FF"),
                    MathTex(r"t=-1:\;0", font_size=15.0, color=C_RED),
                ).arrange(RIGHT, buff=0.22),
                rich_zh(r"结论：$t=-1$ 时所有法线撞击原点 $\Rightarrow \varepsilon_{\max}(S^2)=1$！", font_size=12.6, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_PURPLE, pad_y=0.095,
        )

        rhs = VGroup(s1, s2, s3, s4).arrange(DOWN, buff=0.11).move_to(rx + DOWN * 0.04)

        # Synchronized beat-by-beat reveal ("同拍联动"!)
        self.play(FadeIn(l_box, lt, x_ax, z_ax, xl, zl, o_dot, o_lbl, s2_arc, s2_tag, n_ray), run_time=0.75)
        self.play(FadeIn(dash_x, dash_z, tx_lbl, tz_lbl, p_dot, p_lbl_l, p_lbl), FadeIn(s1, shift=LEFT * 0.12), run_time=0.85)
        self.play(Create(xu_vec), FadeIn(xu_leader, xu_lbl), Create(n_vec), FadeIn(n_leader, n_lbl), FadeIn(s2, shift=LEFT * 0.12), run_time=0.95)
        self.wait(0.45)

        cap = _swap_caption(
            self,
            cap,
            r"核对数字：$\frac{4}{5} + \frac{9}{20} = \frac{25}{20} = \frac{5}{4}$，与 $|\mathbf{x}_u\wedge\mathbf{x}_v| = \frac{5}{4}$ 严丝合缝！",
        )
        self.play(FadeIn(s3, shift=LEFT * 0.12), run_time=0.80)
        self.play(Indicate(s3[1][1], color=C_GREEN, scale_factor=1.04), run_time=0.50)

        # Animate t = +0.5 -> -0.5 -> -1.0 in sync with card s4!
        self.play(FadeIn(s4, shift=LEFT * 0.12), FadeIn(shell_dyn, hud_row), run_time=0.75)
        cap = _swap_caption(
            self,
            cap,
            r"拖动 $t$ 看同心球壳：$t=+\tfrac{1}{2}$ 膨胀，$t=-\tfrac{1}{2}$ 缩小，直到 $t=-1$ 瞬间塌缩为原点 $(0,0,0)$！",
        )
        self.play(t_trk.animate.set_value(0.50), run_time=1.0, rate_func=smooth)
        self.play(Indicate(s4[1][1][0], color=C_GOLD, scale_factor=1.10), run_time=0.45)
        self.play(t_trk.animate.set_value(-0.50), run_time=1.2, rate_func=smooth)
        self.play(Indicate(s4[1][1][2], color=C_PURPLE, scale_factor=1.10), run_time=0.45)
        self.play(t_trk.animate.set_value(-1.00), run_time=1.0, rate_func=smooth)
        self.play(Indicate(s4[1][1][3], color=C_RED, scale_factor=1.14), run_time=0.55)
        self.wait(1.35)

        t_num.clear_updaters()
        r_num.clear_updaters()
        d_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 5: 步骤 2 — 从局部到全局管状邻域（紧致性严格证明）
# ===========================================================================
class Act5GlobalTubeCompactProof(Scene):
    def construct(self):
        header = make_header("五、命题 2：紧致性保证全局统一半径 $\\varepsilon > 0$")
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Trap warning — why min_i(eps_i) is NOT enough! ----
        cap = _swap_caption(
            self,
            None,
            r"先避坑！紧致曲面有有限覆盖 $\{W_1,\dots,W_m\}$，直接取 $\varepsilon_0 = \min_i \varepsilon_i$ 行不行？——不行！",
        )

        trap_box = RoundedRectangle(
            corner_radius=0.17, width=11.8, height=4.25,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.6,
        ).move_to(DOWN * 0.04)
        tt = rich_zh(r"经典陷阱：为何 $\varepsilon_0 = \min(\varepsilon_1,\dots,\varepsilon_m)$ 不足以防止法线相交？", font_size=17.5, color=C_RED, weight="BOLD").move_to(trap_box.get_top() + DOWN * 0.38)

        # Two parallel flat patches at z = +1 and z = -1 (zero curvature -> eps_1 = eps_2 = inf, yet normals crash at z=0!)
        zc = trap_box.get_center() + LEFT * 2.55 + DOWN * 0.08
        top_plate = Line(zc + LEFT * 2.2 + UP * 0.88, zc + RIGHT * 2.2 + UP * 0.88, color=C_BLUE_LIGHT, stroke_width=4.5)
        bot_plate = Line(zc + LEFT * 2.2 + DOWN * 0.88, zc + RIGHT * 2.2 + DOWN * 0.88, color=C_PURPLE, stroke_width=4.5)
        top_lbl = rich_zh(r"$W_1$（$z=+1$，$\kappa=0 \Rightarrow \varepsilon_1=\infty$）", font_size=13.0, color=C_BLUE_LIGHT).next_to(top_plate, UP, buff=0.12)
        bot_lbl = rich_zh(r"$W_2$（$z=-1$，$\kappa=0 \Rightarrow \varepsilon_2=\infty$）", font_size=13.0, color=C_PURPLE).next_to(bot_plate, DOWN, buff=0.12)

        hit_pt = zc
        arr_top = Arrow(zc + UP * 0.88, hit_pt, buff=0, color=C_GREEN, stroke_width=3.2, tip_length=0.15)
        arr_bot = Arrow(zc + DOWN * 0.88, hit_pt, buff=0, color=C_GOLD, stroke_width=3.2, tip_length=0.15)
        clash = glowing_dot(hit_pt, C_RED, 0.09)
        clash_lbl = _pill_label(rich_zh(r"$t=1$ 跨图卡相撞！", font_size=12.5, color=C_RED, weight="BOLD"), C_RED).next_to(hit_pt, RIGHT, buff=0.22)

        exp_col = VGroup(
            rich_zh(r"$\bullet$ $\varepsilon_i$ 只保证同一块 $W_i$ 内不自交：", font_size=14.4, color=WHITE),
            rich_zh(r"　两块平直板 $z=\pm 1$ 各自曲率为 $0$，", font_size=13.6, color=C_MUTED),
            rich_zh(r"　单块内部法线平行永不相交（$\varepsilon_1=\varepsilon_2=\infty$）！", font_size=13.6, color=C_MUTED),
            rich_zh(r"$\bullet$ 但不同图卡 $W_1$ 与 $W_2$ 空间距离仅 $d=2$，", font_size=14.4, color=C_GOLD),
            rich_zh(r"　各自伸长 $t=1$ 就在 $z=0$ 处迎面撞车！", font_size=14.0, color=C_RED, weight="BOLD"),
            rich_zh(r"$\bullet$ 因此必须用紧致性排除「跨图卡碰撞」！", font_size=14.4, color=C_GREEN, weight="BOLD"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13).move_to(trap_box.get_center() + RIGHT * 2.85 + DOWN * 0.08)

        self.play(FadeIn(trap_box, tt, top_plate, bot_plate, top_lbl, bot_lbl), run_time=0.75)
        self.play(Create(arr_top), Create(arr_bot), run_time=0.75)
        self.play(FadeIn(clash, clash_lbl, exp_col), run_time=0.75)
        self.wait(1.4)
        self.play(FadeOut(trap_box, tt, top_plate, bot_plate, top_lbl, bot_lbl, arr_top, arr_bot, clash, clash_lbl, exp_col), run_time=0.45)

        # ---- PART B: Left animated sequence p_n, q_n -> p + Right airtight BW proof ----
        cap = _swap_caption(
            self,
            cap,
            r"严格证明（反证法 + Bolzano-Weierstrass）：若对每个 $\varepsilon=\tfrac{1}{n}$ 都有碰撞，子列极限 $p=q$ 立刻撞破局部单射！",
        )

        l_box = RoundedRectangle(
            corner_radius=0.17, width=5.62, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.55,
        ).move_to(LEFT * 3.48 + DOWN * 0.04)
        lt = rich_zh(r"反证法动画：$p_n, q_n \to p$ 跌入同一 $W_p$", font_size=15.5, color=C_GOLD, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        lc = l_box.get_center() + DOWN * 0.16

        def s_curve(x: float) -> np.ndarray:
            return lc + np.array([x, 0.38 * np.sin(1.25 * x) - 0.12 * x * x, 0.0])

        def s_norm(x: float) -> np.ndarray:
            eps = 1e-4
            tv = (s_curve(x + eps) - s_curve(x - eps)) / (2 * eps)
            nv = np.array([-tv[1], tv[0], 0.0])
            return nv / np.linalg.norm(nv)

        main_s = ParametricFunction(s_curve, t_range=[-2.25, 2.25, 0.05], color=C_BLUE_LIGHT, stroke_width=3.0)
        # Local tubular box W_p x (-eps_p, eps_p) around p = s_curve(0.0)
        wp_xs = np.linspace(-0.88, 0.88, 24)
        ep_vis = 0.72
        wp_poly = Polygon(
            *[s_curve(x) + ep_vis * s_norm(x) for x in wp_xs],
            *[s_curve(x) - ep_vis * s_norm(x) for x in wp_xs[::-1]],
            fill_color=C_GREEN, fill_opacity=0.18, stroke_color=C_GREEN, stroke_width=1.8,
        )
        wp_lbl = _pill_label(rich_zh(r"局部单射管 $V_p$", font_size=12.4, color=C_GREEN), C_GREEN).move_to(s_curve(0.0) + DOWN * 1.12)
        p_lim = glowing_dot(s_curve(0.0), C_GOLD, 0.072)
        p_lim_lbl = MathTex(r"p=q", font_size=16.5, color=C_GOLD).next_to(p_lim, DOWN, buff=0.10)

        # Sequence step tracker s in [0, 1]: p_n from x=-1.95 -> -0.42, q_n from x=+1.90 -> +0.42
        seq_trk = ValueTracker(0.0)

        def _dyn_pair() -> VGroup:
            k = seq_trk.get_value()
            xp = -1.88 * (1.0 - k) + (-0.42) * k
            xq = +1.85 * (1.0 - k) + (+0.42) * k
            pp = s_curve(xp)
            qq = s_curve(xq)
            # Hypothetical collision point converging to p as 1/n -> 0
            hit = 0.5 * (pp + qq) + UP * (0.95 * (1.0 - k) + 0.36 * k)
            inside = (abs(xp) < 0.85) and (abs(xq) < 0.85)
            col = C_RED if inside else C_PURPLE
            sp_line = DashedLine(pp, hit, color=col, stroke_width=2.2)
            sq_line = DashedLine(qq, hit, color=col, stroke_width=2.2)
            dp = Dot(pp, radius=0.075, color=C_BLUE_LIGHT)
            dq = Dot(qq, radius=0.075, color=C_GOLD)
            dh = Dot(hit, radius=0.078, color=col)
            lp = MathTex("p_n", font_size=18, color=C_BLUE_LIGHT).next_to(dp, DOWN, buff=0.08)
            lq = MathTex("q_n", font_size=18, color=C_GOLD).next_to(dq, DOWN, buff=0.08)
            lh_raw = MathTex(r"\Phi(p_n,t_n)=\Phi(q_n,s_n)", font_size=13.6, color=col)
            lh_y = max(hit[1] + 0.34, s_curve(0.0)[1] + 1.18)
            lh = _pill_label(lh_raw, col, pad_x=0.08, pad_y=0.04).move_to(np.array([hit[0], lh_y, 0.0]))
            lh_lead = DashedLine(hit + UP * 0.07, lh.get_bottom(), color=col, stroke_width=1.1, stroke_opacity=0.8)
            return VGroup(sp_line, sq_line, dp, dq, dh, lp, lq, lh_lead, lh)

        pair_dyn = always_redraw(_dyn_pair)
        l_foot = rich_zh(r"$n$ 足够大时，$p_n, q_n \in W_p$ 且 $|t_n|,|s_n| < \varepsilon_p$ $\Rightarrow$ 矛盾！", font_size=12.6, color=C_RED).move_to(l_box.get_bottom() + UP * 0.30)

        # Right: Step-by-step rigorous proof
        rw = 6.32
        rx = RIGHT * 3.12

        pf_lines = [
            _fixed_w_card(
                VGroup(
                    rich_zh(r"设 $\Phi: S\times\mathbb{R}\to\mathbb{R}^3,\;\; \Phi(p,t)=p+tN(p)$。", font_size=13.8, color=C_BLUE_LIGHT, weight="BOLD"),
                    rich_zh(r"① 反设不存在统一 $\varepsilon>0$：对每个 $n\ge 1$，取不同点对 $(p_n,t_n)\neq(q_n,s_n)$，", font_size=13.0, color=WHITE),
                    MathTex(r"|t_n|<\tfrac{1}{n},\;\;|s_n|<\tfrac{1}{n},\qquad p_n+t_nN(p_n)=q_n+s_nN(q_n)", font_size=15.8, color=C_GOLD),
                    rich_zh(r"　注：必有 $p_n\neq q_n$（否则 $(t_n-s_n)N(p_n)=\mathbf{0}\Rightarrow t_n=s_n$）。", font_size=12.2, color=C_MUTED),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
                rw, C_BLUE_LIGHT, pad_y=0.095,
            ),
            _fixed_w_card(
                VGroup(
                    rich_zh(r"② 由 $S$ 紧致（有界闭集），取收敛子列（仍记原标）：", font_size=13.2, color=C_GOLD, weight="BOLD"),
                    MathTex(r"p_n\to p\in S,\quad q_n\to q\in S,\quad t_n\to 0,\quad s_n\to 0", font_size=16.0, color=WHITE),
                    rich_zh(r"　因 $|N|\equiv 1$ 有界，令 $n\to\infty$ 得 $p = q \in S$！", font_size=13.0, color=C_GREEN),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
                rw, C_GOLD, pad_y=0.095,
            ),
            _fixed_w_card(
                VGroup(
                    rich_zh(r"③ 对极限点 $p$ 应用命题 1，取局部单射管 $W_p\times(-\varepsilon_p,\varepsilon_p)$：", font_size=13.0, color=C_RED, weight="BOLD"),
                    rich_zh(r"　当 $n$ 充分大时，$p_n,q_n\in W_p$ 且 $\tfrac{1}{n}<\varepsilon_p$，两不同点竟同像：", font_size=12.8, color=WHITE),
                    rich_zh(r"　$\Phi(p_n,t_n)=\Phi(q_n,s_n)$ 与局部单射性矛盾！", font_size=13.3, color=C_RED, weight="BOLD"),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
                rw, C_RED, pad_y=0.095,
            ),
            _fixed_w_card(
                VGroup(
                    rich_zh(r"④ 有限子覆盖证开集：缩紧 $\varepsilon \le \min_{1\le i\le m}\varepsilon_{p_i}$，则 $V_\varepsilon$ 为开集之并（开！），", font_size=12.8, color=C_GREEN, weight="BOLD"),
                    MathTex(r"\Phi: S\times(-\varepsilon,\varepsilon)\xrightarrow{\;\sim\;} V_\varepsilon = \bigcup_{i=1}^m \Phi\big(W_{p_i}\times(-\varepsilon,\varepsilon)\big)\quad\blacksquare", font_size=15.0, color=C_GREEN),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
                rw, C_GREEN, pad_y=0.09,
            ),
        ]
        r_grp = VGroup(*pf_lines).arrange(DOWN, buff=0.11).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, lt, main_s, wp_poly, wp_lbl, p_lim, p_lim_lbl, pair_dyn), run_time=0.80)
        self.play(FadeIn(pf_lines[0], shift=LEFT * 0.12), run_time=0.72)
        self.play(FadeIn(pf_lines[1], shift=LEFT * 0.12), seq_trk.animate.set_value(0.55), run_time=1.05, rate_func=smooth)
        self.play(FadeIn(pf_lines[2], shift=LEFT * 0.12), seq_trk.animate.set_value(1.0), run_time=1.05, rate_func=smooth)
        self.play(FadeIn(l_foot), Indicate(wp_poly, color=C_RED, scale_factor=1.03), run_time=0.55)
        self.play(FadeIn(pf_lines[3], shift=LEFT * 0.12), run_time=0.78)
        self.wait(1.65)
        self.play(FadeOut(*self.mobjects), run_time=0.58)
