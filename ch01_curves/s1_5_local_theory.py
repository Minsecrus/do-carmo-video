"""
do Carmo《曲线与曲面的微分几何》 §1-5 弧长参数化曲线的局部理论
(The Local Theory of Curves Parametrized by Arc Length)

Manim CE (Cairo CPU 2D) 幕（共 7 幕）：
- Act1CurvatureIntro:     开篇 + 曲率定义 + 直线(κ≡0)与圆(κ=1/R)完整证明 + 椭圆密切圆动态演示
- Act3TorsionProof:       挠率 τ(s) 的完整 5 步推导 + 平面曲线充要条件 (τ≡0) 完整证明
- Act4FrenetEquations:    主法向量导数 n'=-κt-τb 完整推导 + Frenet-Serret 反对称矩阵结构
- Act5HelixCalculation:   空间螺旋线 t, κ, n, b, τ 完整 5 步手算 + 极限退化与手性检验
- Act7GeneralFormulas:    任意参数曲线 κ(t), τ(t) 通用公式完整链式法则推导 + 三次挠曲线例题
- Act9FundamentalTheorem: 曲线论基本定理陈述 + 唯一性完整神奇消项证明 (f'(s) ≡ 0)
- Act11LocalTheoryOutro:  第 1 章核心架构 4 卡片总览 + §1-6 局部规范形式预告
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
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
# Act 1: 开篇 + 曲率定义 + 直线与圆的完整推导 + 椭圆上的动态密切圆
# ===========================================================================
class Act1CurvatureIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.6)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-5 节（核心大章）", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("弧长参数化曲线的局部理论", font_size=56, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Local Theory of Curves:\; Curvature, Torsion \& Frenet Frame}", font_size=29, color=C_MUTED)
        divider = Line(LEFT * 4.2, RIGHT * 4.2, color=C_BLUE, stroke_width=2.0)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.48)
        hook = rich_zh(
            r"只用两个函数——曲率 $\kappa(s)$ 与挠率 $\tau(s)$，如何完整刻画并唯一决定三维空间中的一条曲线？",
            font_size=24,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.5)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.6,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.82,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.3)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.7)

        # --- Part A: Curvature Definition + Straight Line & Circle Proofs ---
        header = make_header(r"一、曲率 $\kappa(s)$ 的定义、经典例子与密切圆")
        self.play(FadeIn(header), run_time=0.45)

        def_inner = VGroup(
            rich_zh(r"设 $\alpha(s)$ 为弧长参数化曲线（单位速率 $\|\alpha'(s)\| \equiv 1$）：", font_size=21, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"\mathbf{t}(s) = \alpha'(s), \qquad \kappa(s) = \|\mathbf{t}'(s)\| = \|\alpha''(s)\| \ge 0",
                font_size=31,
                color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, buff=0.14)
        def_card = make_info_card(def_inner, border_color=C_BLUE, pad_x=0.4, pad_y=0.18)
        def_card.to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self,
            None,
            r"因为 $\|\mathbf{t}(s)\| \equiv 1$，切向量导数 $\mathbf{t}'(s)$ 只反映方向转弯快慢，其模长就是「曲率 $\kappa(s)$」",
        )
        self.play(FadeIn(def_card, shift=DOWN * 0.12), run_time=0.9)
        self.wait(1.0)

        # Two rigorous concrete examples side-by-side: Straight line (kappa = 0) & Circle (kappa = 1/R)
        ex1_inner = VGroup(
            zh("例 1：直线（曲率恒为零）", font_size=21, color=C_GREEN, weight="BOLD"),
            MathTex(r"\alpha(s) = p + s\,v,\quad \|v\|=1", font_size=24, color=WHITE),
            MathTex(r"\alpha'(s) = v \;\Longrightarrow\; \alpha''(s) = \mathbf{0}", font_size=24, color=C_BLUE_LIGHT),
            MathTex(r"\kappa(s) \equiv 0 \iff \text{straight line}", font_size=24, color=C_GREEN),
            rich_zh(r"逆命题同样成立：$\alpha'' \equiv \mathbf{0}$ 积分两次必为直线！", font_size=18, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        ex1_card = make_info_card(ex1_inner, border_color=C_GREEN, pad_x=0.3, pad_y=0.2)

        ex2_inner = VGroup(
            rich_zh(r"例 2：半径为 $R$ 的圆（曲率恒为 $1/R$）", font_size=21, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\alpha(s) = \big(R\cos\tfrac{s}{R},\; R\sin\tfrac{s}{R}\big)", font_size=24, color=WHITE),
            MathTex(r"\alpha'(s) = \big(-\sin\tfrac{s}{R},\; \cos\tfrac{s}{R}\big)", font_size=23, color=C_BLUE_LIGHT),
            MathTex(r"\alpha''(s) = -\frac{1}{R}\big(\cos\tfrac{s}{R},\; \sin\tfrac{s}{R}\big)", font_size=23, color=C_RED),
            MathTex(r"\Longrightarrow\quad \kappa(s) = \|\alpha''(s)\| = \frac{1}{R}", font_size=26, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        ex2_card = make_info_card(ex2_inner, border_color=C_PURPLE, pad_x=0.3, pad_y=0.2)

        ex_row = VGroup(ex1_card, ex2_card).arrange(RIGHT, buff=0.45).next_to(def_card, DOWN, buff=0.42)

        cap = _swap_caption(
            self,
            cap,
            r"先验算两个最基本例子：直线完全不拐弯 $\kappa \equiv 0$；半径 $R$ 的圆越紧曲率越大，精确等于 $\kappa = 1/R$！",
        )
        self.play(FadeIn(ex1_card, shift=UP * 0.14), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(ex2_card, shift=UP * 0.14), run_time=1.0)
        self.wait(2.2)

        # --- Part B: Rolling Osculating Circle on an Ellipse ---
        self.play(FadeOut(ex_row, def_card), run_time=0.6)

        # Compact ellipse so even R_max = a^2/b ≈ 2.09 fits cleanly inside y ∈ [-3.05, +3.05]!
        a, b = 1.55, 1.15
        center_e = LEFT * 1.65 + UP * 0.02

        ell = ParametricFunction(
            lambda th: center_e + np.array([a * np.cos(th), b * np.sin(th), 0.0]),
            t_range=[0, 2 * np.pi, 0.02],
            color=C_BLUE,
            stroke_width=4.4,
        )
        th_trk = ValueTracker(0.0)

        def ell_geom(th: float):
            p = center_e + np.array([a * np.cos(th), b * np.sin(th), 0.0])
            g1 = np.array([-a * np.sin(th), b * np.cos(th), 0.0])
            sp2 = a**2 * np.sin(th) ** 2 + b**2 * np.cos(th) ** 2
            sp = np.sqrt(sp2)
            T = g1 / sp
            N = np.array([-b * np.cos(th), -a * np.sin(th), 0.0]) / sp
            kappa = (a * b) / (sp2**1.5)
            R = 1.0 / kappa
            osc_c = p + R * N
            return p, T, N, kappa, R, osc_c

        def make_osc_group():
            p, T, N, kappa, R, osc_c = ell_geom(th_trk.get_value())
            # Clamp huge circle display cleanly so it stays visually elegant
            R_vis = min(R, 6.5)
            c_vis = p + R_vis * N
            osc = Circle(radius=R_vis, color=C_GOLD, stroke_width=2.6, stroke_opacity=0.82).move_to(c_vis)
            rad_line = DashedLine(p, c_vis, color=C_GOLD, stroke_width=2.0, stroke_opacity=0.7)
            c_dot = Dot(c_vis, radius=0.055, color=C_GOLD)
            t_arr = Arrow(p, p + 0.92 * T, buff=0, color=C_RED, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
            n_arr = Arrow(p, p + max(0.48, min(1.30, 0.95 * kappa)) * N, buff=0, color=C_GREEN, stroke_width=4.0, max_tip_length_to_length_ratio=0.24)
            return VGroup(osc, rad_line, c_dot, t_arr, n_arr, glowing_dot(p, C_GOLD, 0.085))

        osc_dyn = always_redraw(make_osc_group)

        # Right-side live readout card (fast DecimalNumber!)
        k_pre = MathTex(r"\kappa =", font_size=28, color=C_GREEN)
        k_num = DecimalNumber(ell_geom(0.0)[3], num_decimal_places=2, font_size=28, color=C_GREEN)
        k_num.add_updater(lambda d: d.set_value(ell_geom(th_trk.get_value())[3]))
        k_row = VGroup(k_pre, k_num).arrange(RIGHT, buff=0.1)

        r_pre = MathTex(r"R = \frac{1}{\kappa} =", font_size=28, color=C_GOLD)
        r_num = DecimalNumber(ell_geom(0.0)[4], num_decimal_places=2, font_size=28, color=C_GOLD)
        r_num.add_updater(lambda d: d.set_value(ell_geom(th_trk.get_value())[4]))
        r_row = VGroup(r_pre, r_num).arrange(RIGHT, buff=0.1)

        osc_info = VGroup(
            zh("密切圆（最贴合该点的圆）", font_size=20, color=C_GOLD, weight="BOLD"),
            k_row,
            r_row,
            rich_zh(r"弯道越急 $\to$ $\kappa$ 越大 $\to$ 密切圆越小", font_size=18, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        osc_card = make_info_card(osc_info, border_color=C_GOLD, pad_x=0.3, pad_y=0.22)
        osc_card.move_to(RIGHT * 4.45 + DOWN * 0.45)

        cap = _swap_caption(
            self,
            cap,
            r"一般曲线在每一点的曲率 $\kappa$，正是「最贴合该点的密切圆」半径 $R = 1/\kappa$ 的倒数！",
        )
        self.play(Create(ell), FadeIn(osc_card), run_time=0.9)
        self.add(osc_dyn)
        self.play(th_trk.animate.set_value(2 * np.pi), run_time=6.0, rate_func=linear)
        self.wait(1.0)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 3: 挠率 τ(s) 的完整 5 步严格推导 + 平面曲线定理证明
# ===========================================================================
class Act3TorsionProof(Scene):
    def construct(self):
        header = make_header(r"三、挠率 $\tau(s)$ 的完整推导与平面曲线定理")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            r"在三维空间中，曲线不仅会弯曲，还会扭出密切平面——我们一步步严格推导副法向量 $\mathbf{b}(s)$ 的导数！",
        )

        # Left column: 5-step COMPLETE proof of b'(s) = tau(s) n(s)
        s_title = rich_zh(r"完整推导：$\mathbf{b}'(s)$ 为什么一定平行于 $\mathbf{n}(s)$？", font_size=21, color=C_GOLD, weight="BOLD")
        step1 = VGroup(
            rich_zh(r"1. 对 $\mathbf{b} = \mathbf{t} \wedge \mathbf{n}$ 用 §1-4 叉积求导：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{b}'(s) = \mathbf{t}'(s) \wedge \mathbf{n}(s) + \mathbf{t}(s) \wedge \mathbf{n}'(s)", font_size=24, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        step2 = VGroup(
            rich_zh(r"2. 代入 $\mathbf{t}' = \kappa\mathbf{n}$，因 $\mathbf{n} \wedge \mathbf{n} = \mathbf{0}$ 首项消去：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{b}'(s) = \underbrace{\kappa\,(\mathbf{n}\wedge\mathbf{n})}_{\mathbf{0}} + \mathbf{t}\wedge\mathbf{n}' = \mathbf{t}(s)\wedge\mathbf{n}'(s)", font_size=24, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        step3 = VGroup(
            rich_zh(r"3. 因此 $\mathbf{b}' \perp \mathbf{t}$，又因 $\|\mathbf{b}\| \equiv 1$：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{b}' \perp \mathbf{t} \quad \text{and} \quad \langle \mathbf{b}, \mathbf{b}\rangle = 1 \Rightarrow \mathbf{b}' \perp \mathbf{b}", font_size=23, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        step4 = VGroup(
            rich_zh(r"4. 在三维正交基中同时垂直 $\mathbf{t}$ 与 $\mathbf{b}$，必平行于 $\mathbf{n}$：", font_size=18, color=C_GOLD),
            MathTex(r"\exists\,\tau(s)\in\mathbb{R},\qquad \mathbf{b}'(s) = \tau(s)\,\mathbf{n}(s)", font_size=28, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        sign_note = rich_zh(r"注：do Carmo 约定 $\mathbf{b}' = +\tau\mathbf{n}$（部分教材取 $-\tau\mathbf{n}$）", font_size=17, color=C_MUTED)

        left_inner = VGroup(s_title, step1, step2, step3, step4, sign_note).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        left_card = make_info_card(left_inner, border_color=C_PURPLE, pad_x=0.28, pad_y=0.22)

        # Right column: Complete proof of Plane Curve Characterization Theorem!
        p_title = rich_zh(r"定理：平面曲线的充要条件（$\kappa > 0$）", font_size=20, color=C_TEAL, weight="BOLD")
        p_stmt = VGroup(
            zh("曲线落在某固定平面内", font_size=20, color=WHITE),
            MathTex(r"\iff \tau(s) \equiv 0", font_size=27, color=C_GOLD),
        ).arrange(RIGHT, buff=0.12)

        p_step1 = MathTex(r"\tau(s) \equiv 0 \iff \mathbf{b}'(s) \equiv \mathbf{0} \iff \mathbf{b}(s) \equiv \mathbf{b}_0", font_size=22, color=C_BLUE_LIGHT)
        p_step2 = rich_zh(r"构造函数衡量 $\alpha(s)$ 沿法向 $\mathbf{b}_0$ 的高度：", font_size=18, color=C_MUTED)
        p_step3 = MathTex(r"g(s) = \langle \alpha(s) - \alpha(s_0),\; \mathbf{b}_0 \rangle", font_size=23, color=WHITE)
        p_step4 = MathTex(r"g'(s) = \langle \alpha'(s),\; \mathbf{b}_0 \rangle = \langle \mathbf{t}(s),\; \mathbf{b}(s) \rangle \equiv 0", font_size=22, color=C_GREEN)
        p_step5 = MathTex(r"g(s_0)=0 \;\Longrightarrow\; \langle \alpha(s) - \alpha(s_0),\; \mathbf{b}_0 \rangle \equiv 0", font_size=22, color=C_GOLD)
        p_end = rich_zh(r"即整条曲线永远锁在过起点、以 $\mathbf{b}_0$ 为法向的平面内！", font_size=18, color=C_TEAL)

        right_inner = VGroup(p_title, p_stmt, p_step1, p_step2, p_step3, p_step4, p_step5, p_end).arrange(
            DOWN, aligned_edge=LEFT, buff=0.16
        )
        right_card = make_info_card(right_inner, border_color=C_TEAL, pad_x=0.28, pad_y=0.22)
        pair3 = VGroup(left_card, right_card).arrange(RIGHT, buff=0.35).move_to(DOWN * 0.12)
        if pair3.width > 13.3:
            pair3.scale_to_fit_width(13.3)

        self.play(FadeIn(left_card[0]), FadeIn(s_title, step1), run_time=0.9)
        self.wait(1.0)
        cap = _swap_caption(
            self,
            cap,
            r"代入 $\mathbf{t}'(s) = \kappa(s)\mathbf{n}(s)$ 后，第一项出现 $\mathbf{n} \wedge \mathbf{n} = \mathbf{0}$ 彻底消失，只剩 $\mathbf{b}' = \mathbf{t} \wedge \mathbf{n}'$！",
        )
        self.play(FadeIn(step2, shift=UP * 0.1), run_time=0.9)
        self.wait(1.1)
        self.play(FadeIn(step3, shift=UP * 0.1), run_time=0.9)
        self.wait(1.0)
        cap = _swap_caption(
            self,
            cap,
            r"既垂直于 $\mathbf{t}$ 又垂直于 $\mathbf{b}$，所以 $\mathbf{b}'(s)$ 必沿 $\mathbf{n}(s)$ 方向！比例系数 $\tau(s)$ 就定义为「挠率」",
        )
        self.play(FadeIn(step4, sign_note, shift=UP * 0.1), run_time=0.9)
        self.play(Indicate(step4[1], color=C_GOLD, scale_factor=1.06), run_time=0.8)
        self.wait(1.1)

        cap = _swap_caption(
            self,
            cap,
            r"挠率 $\tau$ 衡量曲线「逃离密切平面的快慢」：$\tau \equiv 0$ 等价于法向 $\mathbf{b}$ 恒定，整条曲线被锁死在平面内！",
        )
        self.play(FadeIn(right_card[0]), FadeIn(p_title, p_stmt, p_step1), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(p_step2, p_step3, p_step4), run_time=1.0)
        self.wait(1.0)
        self.play(FadeIn(p_step5, p_end), run_time=0.9)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 4: 完整推导 n'(s) = -κt - τb 与 Frenet-Serret 矩阵方程
# ===========================================================================
class Act4FrenetEquations(Scene):
    def construct(self):
        header = make_header("四、完整推导 Frenet-Serret 方程与矩阵形式")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            r"我们已经有了 $\mathbf{t}' = \kappa\mathbf{n}$ 和 $\mathbf{b}' = \tau\mathbf{n}$，只差最后一条 $\mathbf{n}'(s)$——用右手系叉积三行严格推出！",
        )

        # Left card: Complete derivation of n'(s) with crisp inline LaTeX!
        d_title = rich_zh(r"推导第三条方程：求 $\mathbf{n}'(s)$", font_size=22, color=C_GREEN, weight="BOLD")
        d1 = VGroup(
            rich_zh(r"1. 因 $\{\mathbf{t}, \mathbf{n}, \mathbf{b}\}$ 为右手正交基，有：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{n}(s) = \mathbf{b}(s) \wedge \mathbf{t}(s)", font_size=28, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        d2 = VGroup(
            rich_zh(r"2. 两边求导并代入 $\mathbf{b}' = \tau\mathbf{n}$、$\mathbf{t}' = \kappa\mathbf{n}$：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{n}' = \mathbf{b}'\wedge\mathbf{t} + \mathbf{b}\wedge\mathbf{t}' = (\tau\mathbf{n})\wedge\mathbf{t} + \mathbf{b}\wedge(\kappa\mathbf{n})", font_size=23, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        d3 = VGroup(
            rich_zh(r"3. 利用右手循环叉积 $\mathbf{n}\wedge\mathbf{t} = -\mathbf{b}$，$\mathbf{b}\wedge\mathbf{n} = -\mathbf{t}$：", font_size=18, color=C_MUTED),
            MathTex(r"\mathbf{n}'(s) = -\kappa(s)\,\mathbf{t}(s) - \tau(s)\,\mathbf{b}(s)", font_size=28, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        d4 = rich_zh(r"内积互验：$\langle\mathbf{n}',\mathbf{t}\rangle = -\kappa$，$\langle\mathbf{n}',\mathbf{b}\rangle = -\tau$，完全一致！", font_size=16, color=C_BLUE_LIGHT)

        left_inner = VGroup(d_title, d1, d2, d3, d4).arrange(DOWN, aligned_edge=LEFT, buff=0.20)
        left_card = make_info_card(left_inner, border_color=C_GREEN, pad_x=0.26, pad_y=0.22)

        # Right card: Full Frenet-Serret Matrix + teaser for next act
        m_title = zh("Frenet-Serret 方程（矩阵形式）", font_size=22, color=C_GOLD, weight="BOLD")
        mat_eq = MathTex(
            r"\begin{pmatrix} \mathbf{t}' \\ \mathbf{n}' \\ \mathbf{b}' \end{pmatrix}",
            r"=",
            r"\begin{pmatrix} 0 & \kappa & 0 \\ -\kappa & 0 & -\tau \\ 0 & \tau & 0 \end{pmatrix}",
            r"\begin{pmatrix} \mathbf{t} \\ \mathbf{n} \\ \mathbf{b} \end{pmatrix}",
            font_size=29,
        )
        mat_eq[0].set_color(C_BLUE_LIGHT)
        mat_eq[2].set_color(C_GOLD)
        mat_eq[3].set_color(C_BLUE_LIGHT)

        skew_note = VGroup(
            zh("惊人的结构：系数矩阵天然是反对称的！", font_size=20, color=C_PURPLE, weight="BOLD"),
            MathTex(r"A^T = -A", font_size=28, color=C_PURPLE),
            zh("它意味着标架绝不拉伸变形，只做纯刚体瞬时旋转：", font_size=18, color=WHITE),
            MathTex(r"\mathbf{e}_i'(s) = \boldsymbol{\omega}(s) \wedge \mathbf{e}_i(s),\quad \boldsymbol{\omega} = -\tau\mathbf{t} + \kappa\mathbf{b}", font_size=20, color=C_TEAL),
        ).arrange(DOWN, buff=0.14)

        right_inner = VGroup(m_title, mat_eq, skew_note).arrange(DOWN, buff=0.26)
        right_card = make_info_card(right_inner, border_color=C_GOLD, pad_x=0.28, pad_y=0.24)

        cards_pair = VGroup(left_card, right_card).arrange(RIGHT, buff=0.38).move_to(DOWN * 0.05)
        if cards_pair.width > 13.3:
            cards_pair.scale_to_fit_width(13.3)

        self.play(FadeIn(left_card[0]), FadeIn(d_title, d1), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(d2, shift=UP * 0.1), run_time=1.0)
        self.wait(1.2)
        cap = _swap_caption(
            self,
            cap,
            r"代入右手循环关系 $\mathbf{n}\wedge\mathbf{t} = -\mathbf{b}$ 和 $\mathbf{b}\wedge\mathbf{n} = -\mathbf{t}$，立刻得到 $\mathbf{n}'(s) = -\kappa\mathbf{t} - \tau\mathbf{b}$！",
        )
        self.play(FadeIn(d3, d4, shift=UP * 0.1), run_time=0.9)
        self.play(Indicate(d3[1], color=C_GOLD, scale_factor=1.06), run_time=0.8)
        self.wait(1.0)

        cap = _swap_caption(
            self,
            cap,
            r"写成矩阵后，系数矩阵满足反对称性 $A^T = -A$——下一幕我们彻底讲透：为什么反对称就不拉伸、$\boldsymbol{\omega}$ 怎么算！",
        )
        self.play(FadeIn(right_card[0]), FadeIn(m_title, mat_eq), run_time=1.0)
        self.wait(1.1)
        self.play(FadeIn(skew_note, shift=UP * 0.12), run_time=1.0)
        self.play(Indicate(mat_eq[2], color=C_GOLD, scale_factor=1.06), run_time=0.9)
        self.wait(2.0)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 4b (第五幕): 深层揭秘 — 反对称为何不拉长不歪斜 & 达布角速度 ω 完整推导
# ===========================================================================
class Act4bSkewAndDarboux(Scene):
    def construct(self):
        header = make_header(r"五、深层揭秘：反对称 $A^T = -A$ 与角速度 $\boldsymbol{\omega}$")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            r"为什么 $A^T = -A$ 就能锁死标架绝不拉长或歪斜？对正交基内积 $\langle\mathbf{e}_i, \mathbf{e}_j\rangle = \delta_{ij}$ 求一次导就真相大白！",
        )

        # Left card: Why skew-symmetry <=> rigid rotation (no stretching, no shearing!)
        l_title = rich_zh(r"为什么反对称 $A^T = -A$ 就绝不拉长、不歪斜？", font_size=20, color=C_PURPLE, weight="BOLD")
        l1 = VGroup(
            rich_zh(r"1. 记 $\mathbf{e}_1=\mathbf{t},\; \mathbf{e}_2=\mathbf{n},\; \mathbf{e}_3=\mathbf{b}$，标准正交性求导：", font_size=17, color=C_MUTED),
            MathTex(r"\langle\mathbf{e}_i, \mathbf{e}_j\rangle \equiv \delta_{ij} \;\xrightarrow{\;\frac{d}{ds}\;}\; \langle\mathbf{e}_i', \mathbf{e}_j\rangle + \langle\mathbf{e}_i, \mathbf{e}_j'\rangle = 0", font_size=21, color=WHITE),
            MathTex(r"\Longrightarrow\quad a_{ij} + a_{ji} = 0 \;\Longleftrightarrow\; A^T = -A", font_size=24, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        l2 = VGroup(
            rich_zh(r"2. 主对角线 $a_{ii} = 0$ $\Longrightarrow$ 绝不拉长或缩短：", font_size=18, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"a_{ii} = \langle\mathbf{e}_i', \mathbf{e}_i\rangle = \tfrac{1}{2}\tfrac{d}{ds}\|\mathbf{e}_i\|^2 = 0 \;\Rightarrow\; \|\mathbf{e}_i\| \equiv 1", font_size=21, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        l3 = VGroup(
            rich_zh(r"3. 对称项 $a_{ij} = -a_{ji}$ $\Longrightarrow$ 绝不歪斜（保持 $90^\circ$）：", font_size=18, color=C_GREEN, weight="BOLD"),
            rich_zh(r"$\mathbf{t}$ 朝 $\mathbf{n}$ 偏 $+\kappa$ 时，$\mathbf{n}$ 同步退 $-\kappa$，一进一退锁死直角！", font_size=17, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        l4 = rich_zh(r"结论：长度不变 $+$ 夹角不变 $=$ 纯刚体瞬时旋转（$SO(3)$ 切空间）", font_size=17, color=C_GOLD, weight="BOLD")

        left_card = make_info_card(
            VGroup(l_title, l1, l2, l3, l4).arrange(DOWN, aligned_edge=LEFT, buff=0.18),
            border_color=C_PURPLE,
            pad_x=0.26,
            pad_y=0.22,
        )

        # Right card: Complete derivation of Darboux angular velocity vector omega!
        r_title = rich_zh(r"角速度向量 $\boldsymbol{\omega}$ 是怎么算出来的？（待定系数法）", font_size=20, color=C_TEAL, weight="BOLD")
        r1 = VGroup(
            rich_zh(r"1. 设刚体旋转 $\mathbf{e}_i' = \boldsymbol{\omega}\wedge\mathbf{e}_i$，展开 $\boldsymbol{\omega} = \omega_1\mathbf{t}+\omega_2\mathbf{n}+\omega_3\mathbf{b}$：", font_size=17, color=C_MUTED),
            MathTex(r"\mathbf{t}' = \boldsymbol{\omega}\wedge\mathbf{t} = \omega_3\mathbf{n} - \omega_2\mathbf{b} = \kappa\mathbf{n}", font_size=22, color=WHITE),
            MathTex(r"\Longrightarrow\quad \omega_3 = \kappa,\qquad \omega_2 = 0", font_size=24, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        r2 = VGroup(
            rich_zh(r"2. 再代入 $\mathbf{b}' = \boldsymbol{\omega}\wedge\mathbf{b}$ 对比 $\mathbf{b}' = \tau\mathbf{n}$：", font_size=17, color=C_MUTED),
            MathTex(r"\mathbf{b}' = \boldsymbol{\omega}\wedge\mathbf{b} = -\omega_1\mathbf{n} = \tau\mathbf{n} \;\Longrightarrow\; \omega_1 = -\tau", font_size=22, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        r3 = VGroup(
            rich_zh(r"3. 验算 $\boldsymbol{\omega}\wedge\mathbf{n} = -\kappa\mathbf{t}-\tau\mathbf{b} = \mathbf{n}'$，得达布向量：", font_size=17, color=C_GREEN),
            MathTex(r"\boldsymbol{\omega}(s) = -\tau(s)\,\mathbf{t}(s) + \kappa(s)\,\mathbf{b}(s)", font_size=26, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        r4 = VGroup(
            rich_zh(r"飞机直觉：$\kappa\mathbf{b}$ 是密切平面内「转弯」，$-\tau\mathbf{t}$ 是绕机头「滚转翻面」！", font_size=17, color=C_GOLD),
        )

        right_card = make_info_card(
            VGroup(r_title, r1, r2, r3, r4).arrange(DOWN, aligned_edge=LEFT, buff=0.18),
            border_color=C_TEAL,
            pad_x=0.26,
            pad_y=0.22,
        )

        pair = VGroup(left_card, right_card).arrange(RIGHT, buff=0.34).move_to(DOWN * 0.08)
        if pair.width > 13.4:
            pair.scale_to_fit_width(13.4)

        self.play(FadeIn(left_card[0]), FadeIn(l_title, l1), run_time=1.0)
        self.wait(1.2)
        cap = _swap_caption(
            self,
            cap,
            r"对角线 $a_{ii}=0$ 锁死长度恒为 $1$；对称项 $a_{ij}=-a_{ji}$ 让两根轴一进一退完全同步，夹角锁死 $90^\circ$！",
        )
        self.play(FadeIn(l2, shift=UP * 0.08), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(l3, l4, shift=UP * 0.08), run_time=1.0)
        self.wait(1.3)

        cap = _swap_caption(
            self,
            cap,
            r"再看右边：用待定系数展开 $\boldsymbol{\omega}$ 并代入 $\mathbf{t}' = \boldsymbol{\omega}\wedge\mathbf{t}$ 与 $\mathbf{b}' = \boldsymbol{\omega}\wedge\mathbf{b}$，直接解出三个分量！",
        )
        self.play(FadeIn(right_card[0]), FadeIn(r_title, r1), run_time=1.0)
        self.wait(1.1)
        self.play(FadeIn(r2, shift=UP * 0.08), run_time=0.9)
        self.wait(1.0)
        cap = _swap_caption(
            self,
            cap,
            r"达布角速度 $\boldsymbol{\omega} = -\tau\mathbf{t} + \kappa\mathbf{b}$：就像飞行中的飞机，$\kappa\mathbf{b}$ 控制水平转弯，$-\tau\mathbf{t}$ 控制机身滚转！",
        )
        self.play(FadeIn(r3, r4, shift=UP * 0.08), run_time=1.0)
        self.play(Indicate(r3[1], color=C_GOLD, scale_factor=1.06), run_time=0.9)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 5 (第六幕): do Carmo 经典计算例 — 空间螺旋线的 κ 与 τ 完整 5 步手算
# ===========================================================================
class Act5HelixCalculation(Scene):
    def construct(self):
        header = make_header("六、do Carmo 经典计算：空间螺旋线的曲率与挠率")
        self.play(FadeIn(header), run_time=0.45)

        top_eq = MathTex(
            r"\alpha(s) = \left(a\cos\frac{s}{c},\; a\sin\frac{s}{c},\; b\frac{s}{c}\right),\qquad c = \sqrt{a^2 + b^2},\;\; a > 0",
            font_size=29,
            color=C_BLUE_LIGHT,
        )
        top_card = make_info_card(top_eq, border_color=C_BLUE, pad_x=0.38, pad_y=0.16)
        top_card.to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self,
            None,
            r"把 §1-3 算好的单位速率螺旋线拿来做一次完整的 Frenet 实战手算，亲眼看看 $\kappa$ 和 $\tau$ 是怎么出来的！",
        )
        self.play(FadeIn(top_card, shift=DOWN * 0.12), run_time=0.85)

        # Left column: Steps 1, 2, 3 (t, a'', kappa, n)
        l1 = VGroup(
            rich_zh(r"步骤 1：求单位切向量 $\mathbf{t}(s) = \alpha'(s)$", font_size=19, color=C_RED, weight="BOLD"),
            MathTex(r"\mathbf{t}(s) = \left(-\frac{a}{c}\sin\frac{s}{c},\; \frac{a}{c}\cos\frac{s}{c},\; \frac{b}{c}\right)", font_size=23, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        l2 = VGroup(
            rich_zh(r"步骤 2：再求导得 $\alpha''(s)$ 与曲率 $\kappa(s)$", font_size=19, color=C_GOLD, weight="BOLD"),
            MathTex(r"\alpha''(s) = \left(-\frac{a}{c^2}\cos\frac{s}{c},\; -\frac{a}{c^2}\sin\frac{s}{c},\; 0\right)", font_size=23, color=WHITE),
            MathTex(r"\kappa(s) = \|\alpha''(s)\| = \frac{a}{c^2} = \frac{a}{a^2 + b^2}", font_size=26, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        l3 = VGroup(
            rich_zh(r"步骤 3：归一化得主法向量 $\mathbf{n}(s) = \alpha''/\kappa$", font_size=19, color=C_GREEN, weight="BOLD"),
            MathTex(r"\mathbf{n}(s) = \left(-\cos\frac{s}{c},\; -\sin\frac{s}{c},\; 0\right)", font_size=24, color=C_GREEN),
            rich_zh(r"始终水平指向 $z$ 轴！", font_size=18, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        left_card = make_info_card(
            VGroup(l1, l2, l3).arrange(DOWN, aligned_edge=LEFT, buff=0.2),
            border_color=C_GOLD,
            pad_x=0.3,
            pad_y=0.2,
        )

        # Right column: Steps 4, 5 (b, b', tau) + geometric sanity checks!
        r4 = VGroup(
            rich_zh(r"步骤 4：叉积求副法向量 $\mathbf{b}(s) = \mathbf{t} \wedge \mathbf{n}$", font_size=19, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\mathbf{b}(s) = \left(\frac{b}{c}\sin\frac{s}{c},\; -\frac{b}{c}\cos\frac{s}{c},\; \frac{a}{c}\right)", font_size=23, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        r5 = VGroup(
            rich_zh(r"步骤 5：对 $\mathbf{b}$ 求导并与 $\mathbf{n}$ 对比读出挠率 $\tau$", font_size=19, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"\mathbf{b}'(s) = \left(\frac{b}{c^2}\cos\frac{s}{c},\; \frac{b}{c^2}\sin\frac{s}{c},\; 0\right) = -\frac{b}{c^2}\,\mathbf{n}(s)", font_size=22, color=WHITE),
            MathTex(r"\Longrightarrow\quad \tau(s) = -\frac{b}{a^2 + b^2}", font_size=26, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        r6 = VGroup(
            zh("几何检验（极值与手性）：", font_size=19, color=C_TEAL, weight="BOLD"),
            rich_zh(r"$b = 0$：退化为平面圆，$\kappa = 1/a,\; \tau = 0$", font_size=18, color=WHITE, math_color=C_GOLD),
            rich_zh(r"$b \to -b$：反向螺旋，$\kappa$ 不变但 $\tau$ 变号！", font_size=18, color=WHITE, math_color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        right_card = make_info_card(
            VGroup(r4, r5, r6).arrange(DOWN, aligned_edge=LEFT, buff=0.2),
            border_color=C_PURPLE,
            pad_x=0.3,
            pad_y=0.2,
        )
        pair5 = VGroup(left_card, right_card).arrange(RIGHT, buff=0.36).next_to(top_card, DOWN, buff=0.28)
        if pair5.width > 13.3:
            pair5.scale_to_fit_width(13.3)

        self.play(FadeIn(left_card[0]), FadeIn(l1), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(l2, shift=UP * 0.08), run_time=0.9)
        self.wait(0.9)
        cap = _swap_caption(
            self,
            cap,
            r"螺旋线的曲率 $\kappa = \frac{a}{a^2+b^2}$ 是常数，主法向量 $\mathbf{n}$ 的 $z$ 分量为 $0$，始终水平指向圆柱中心轴！",
        )
        self.play(FadeIn(l3, shift=UP * 0.08), run_time=0.85)
        self.wait(0.9)

        self.play(FadeIn(right_card[0]), FadeIn(r4), run_time=0.85)
        self.wait(0.8)
        cap = _swap_caption(
            self,
            cap,
            r"对 $\mathbf{b}(s)$ 求导恰好得到 $-\frac{b}{c^2}\mathbf{n}(s)$，所以挠率 $\tau = -\frac{b}{a^2+b^2}$ 也是常数，且正负号区分左右旋！",
        )
        self.play(FadeIn(r5, shift=UP * 0.08), run_time=0.95)
        self.play(Indicate(l2[2], color=C_GOLD, scale_factor=1.06), Indicate(r5[2], color=C_GOLD, scale_factor=1.06), run_time=0.8)
        self.play(FadeIn(r6, shift=UP * 0.08), run_time=0.85)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 7 (第八幕): 任意参数曲线的通用 κ(t), τ(t) 公式完整推导 + 三次挠曲线例题
# ===========================================================================
class Act7GeneralFormulas(Scene):
    def construct(self):
        header = make_header("八、实用武器：任意参数曲线的曲率与挠率公式")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            r"实战中大多数曲线很难显式求出弧长参数 $t(s)$——直接用链式法则，推出任意参数 $\beta(t)$ 的通用公式！",
        )

        # Left column: Complete chain-rule derivation
        c_title = rich_zh(r"设 $v(t) = \|\beta'(t)\| = ds/dt > 0$，连续求导三次：", font_size=19, color=C_GOLD, weight="BOLD")
        eq1 = MathTex(r"\beta'(t) = v\,\mathbf{t}", font_size=26, color=C_RED)
        eq2 = MathTex(r"\beta''(t) = v'\,\mathbf{t} + v^2\,\mathbf{t}'(s) = v'\,\mathbf{t} + \kappa v^2\,\mathbf{n}", font_size=24, color=C_GREEN)
        eq3 = MathTex(r"\beta' \wedge \beta'' = (v\mathbf{t}) \wedge (v'\mathbf{t} + \kappa v^2\mathbf{n}) = \kappa v^3\,\mathbf{b}", font_size=24, color=C_BLUE_LIGHT)
        eq4 = MathTex(r"\beta'''(t) = (\cdots)\mathbf{t} + (\cdots)\mathbf{n} - \kappa\tau v^3\,\mathbf{b}", font_size=23, color=C_PURPLE)
        eq5 = MathTex(r"\det(\beta', \beta'', \beta''') = \langle \beta'\wedge\beta'',\, \beta'''\rangle = -\kappa^2 \tau v^6", font_size=23, color=WHITE)

        left_inner = VGroup(c_title, eq1, eq2, eq3, eq4, eq5).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        left_card = make_info_card(left_inner, border_color=C_BLUE, pad_x=0.28, pad_y=0.22)

        # Right top: The two boxed universal formulas!
        f_inner = VGroup(
            zh("任意正则曲线通用公式", font_size=21, color=C_GOLD, weight="BOLD"),
            MathTex(r"\kappa(t) = \frac{\|\beta'(t) \wedge \beta''(t)\|}{\|\beta'(t)\|^3}", font_size=30, color=C_GOLD),
            MathTex(r"\tau(t) = -\frac{\det(\beta'(t),\; \beta''(t),\; \beta'''(t))}{\|\beta'(t) \wedge \beta''(t)\|^2}", font_size=27, color=C_PURPLE),
        ).arrange(DOWN, buff=0.18)
        f_card = make_info_card(f_inner, border_color=C_GOLD, pad_x=0.32, pad_y=0.2)

        # Right bottom: Concrete Twisted Cubic Example beta(t) = (t, t^2, t^3) at t = 0!
        ex_inner = VGroup(
            rich_zh(r"经典例题：三次挠曲线在 $t = 0$ 处", font_size=20, color=C_TEAL, weight="BOLD"),
            MathTex(r"\beta(t) = (t,\; t^2,\; t^3)", font_size=25, color=C_BLUE_LIGHT),
            MathTex(r"\beta'(0)=(1,0,0),\; \beta''(0)=(0,2,0),\; \beta'''(0)=(0,0,6)", font_size=20, color=WHITE),
            MathTex(r"\beta'(0)\wedge\beta''(0) = (0,0,2),\quad \det = 12", font_size=22, color=C_GREEN),
            MathTex(r"\Longrightarrow\quad \kappa(0) = \frac{2}{1^3} = 2,\qquad \tau(0) = -\frac{12}{2^2} = -3", font_size=24, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        ex_card = make_info_card(ex_inner, border_color=C_TEAL, pad_x=0.28, pad_y=0.18)

        right_col = VGroup(f_card, ex_card).arrange(DOWN, buff=0.28)
        layout7 = VGroup(left_card, right_col).arrange(RIGHT, buff=0.36).move_to(DOWN * 0.08)
        if layout7.width > 13.3:
            layout7.scale_to_fit_width(13.3)

        self.play(FadeIn(left_card[0]), FadeIn(c_title, eq1, eq2), run_time=1.0)
        self.wait(1.0)
        cap = _swap_caption(
            self,
            cap,
            r"把 $\beta'$ 与 $\beta''$ 做叉积，切向项 $v'\mathbf{t}$ 自动消去，直接分离出 $\kappa v^3\mathbf{b}$；再与 $\beta'''$ 做混合积分离出 $\tau$！",
        )
        self.play(FadeIn(eq3, shift=UP * 0.08), run_time=0.9)
        self.wait(0.9)
        self.play(FadeIn(eq4, eq5, shift=UP * 0.08), run_time=1.0)
        self.wait(1.0)

        cap = _swap_caption(
            self,
            cap,
            r"以三次挠曲线 $\beta(t) = (t, t^2, t^3)$ 为例，完全不用算弧长积分，三行导数立刻得出 $\kappa(0) = 2$，$\tau(0) = -3$！",
        )
        self.play(FadeIn(f_card, shift=LEFT * 0.15), run_time=0.9)
        self.wait(0.9)
        self.play(FadeIn(ex_card, shift=UP * 0.15), run_time=1.0)
        self.play(Indicate(ex_inner[4], color=C_GOLD, scale_factor=1.05), run_time=0.8)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 9 (第十幕): 曲线论基本定理 + 唯一性的神奇消项完整证明 (Fundamental Theorem)
# ===========================================================================
class Act9FundamentalTheorem(Scene):
    def construct(self):
        header = make_header("十、曲线论基本定理与唯一性完整证明")
        self.play(FadeIn(header), run_time=0.45)

        # Theorem box at top
        thm_inner = VGroup(
            zh("曲线论基本定理（Fundamental Theorem of the Local Theory of Curves）", font_size=21, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"给定光滑函数 $\kappa(s) > 0$ 与 $\tau(s)$，存在单位速率曲线使其曲率、挠率恰好为 $\kappa, \tau$，且在刚体运动下唯一！",
                font_size=20,
                color=WHITE,
                math_color=C_GREEN,
            ),
        ).arrange(DOWN, buff=0.14)
        thm_card = make_info_card(thm_inner, border_color=C_GOLD, pad_x=0.38, pad_y=0.18)
        thm_card.to_edge(UP, buff=0.84)

        cap = _swap_caption(
            self,
            None,
            r"这是第 1 章的巅峰定理：曲率 $\kappa(s) > 0$ 与挠率 $\tau(s)$ 就是空间曲线的「DNA」——唯一决定其形状！",
        )
        self.play(FadeIn(thm_card, shift=DOWN * 0.12), run_time=1.0)
        self.wait(1.2)

        # Complete Uniqueness Proof — do Carmo's unforgettable cancellation trick!
        p_title = zh("唯一性完整证明（do Carmo 经典消项法）：", font_size=21, color=C_BLUE_LIGHT, weight="BOLD")

        p1 = VGroup(
            rich_zh(
                r"1. 设两条曲线 $\alpha, \bar{\alpha}$ 有相同 $\kappa(s), \tau(s)$，先经刚体运动令起点与初始标架在 $s_0$ 重合：",
                font_size=19,
                color=C_MUTED,
                math_color=C_BLUE_LIGHT,
            ),
            MathTex(
                r"\alpha(s_0)=\bar{\alpha}(s_0),\quad \mathbf{t}(s_0)=\bar{\mathbf{t}}(s_0),\quad \mathbf{n}(s_0)=\bar{\mathbf{n}}(s_0),\quad \mathbf{b}(s_0)=\bar{\mathbf{b}}(s_0)",
                font_size=23,
                color=WHITE,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        p2 = VGroup(
            zh("2. 构造两套活动标架之间的「距离平方函数」：", font_size=19, color=C_MUTED),
            MathTex(
                r"f(s) = \|\mathbf{t}-\bar{\mathbf{t}}\|^2 + \|\mathbf{n}-\bar{\mathbf{n}}\|^2 + \|\mathbf{b}-\bar{\mathbf{b}}\|^2 \ge 0,\qquad f(s_0)=0",
                font_size=24,
                color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        p3 = VGroup(
            zh("3. 两边求导并代入 Frenet 方程，所有交叉项奇迹般两两抵消！", font_size=19, color=C_GREEN, weight="BOLD"),
            MathTex(
                r"\tfrac{1}{2}f'(s) = ",
                r"\kappa\langle \Delta\mathbf{t},\, \Delta\mathbf{n}\rangle",
                r" - ",
                r"\kappa\langle \Delta\mathbf{n},\, \Delta\mathbf{t}\rangle",
                r" - ",
                r"\tau\langle \Delta\mathbf{n},\, \Delta\mathbf{b}\rangle",
                r" + ",
                r"\tau\langle \Delta\mathbf{b},\, \Delta\mathbf{n}\rangle",
                r" \equiv 0",
                font_size=24,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        p3[1][1].set_color(C_RED)
        p3[1][3].set_color(C_RED)
        p3[1][5].set_color(C_PURPLE)
        p3[1][7].set_color(C_PURPLE)
        p3[1][8].set_color(C_GOLD)

        p4 = VGroup(
            rich_zh(r"4. 于是 $f(s) \equiv f(s_0) = 0$，切向量全程一致，积分一次即证两条曲线完全重合！", font_size=19, color=C_TEAL, math_color=C_GOLD, weight="BOLD"),
            MathTex(
                r"f(s)\equiv 0 \;\Longrightarrow\; \mathbf{t}(s)\equiv\bar{\mathbf{t}}(s) \;\Longrightarrow\; \big(\alpha-\bar{\alpha}\big)' \equiv \mathbf{0} \;\Longrightarrow\; \alpha(s)\equiv\bar{\alpha}(s)",
                font_size=24,
                color=C_TEAL,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        proof_inner = VGroup(p_title, p1, p2, p3, p4).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        proof_card = make_info_card(proof_inner, border_color=C_BLUE, pad_x=0.36, pad_y=0.22)
        proof_card.next_to(thm_card, DOWN, buff=0.26)

        self.play(FadeIn(proof_card[0]), FadeIn(p_title, p1), run_time=1.0)
        self.wait(1.1)
        cap = _swap_caption(
            self,
            cap,
            r"妙招在于构造标架距离平方 $f(s)$——因为 Frenet 矩阵反对称，求导后含 $\kappa$ 和含 $\tau$ 的项两两完美抵消！",
        )
        self.play(FadeIn(p2, shift=UP * 0.08), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(p3, shift=UP * 0.08), run_time=1.1)
        self.play(
            Indicate(p3[1][1], color=C_GOLD, scale_factor=1.08),
            Indicate(p3[1][3], color=C_GOLD, scale_factor=1.08),
            run_time=0.8,
        )
        self.play(
            Indicate(p3[1][5], color=C_GOLD, scale_factor=1.08),
            Indicate(p3[1][7], color=C_GOLD, scale_factor=1.08),
            run_time=0.8,
        )
        cap = _swap_caption(
            self,
            cap,
            r"导数恒为零且初值为零，故 $f(s) \equiv 0$，两条曲线必然处处重合！（存在性则由线性常微分方程解的存在定理保证）",
        )
        self.play(FadeIn(p4, shift=UP * 0.08), run_time=1.0)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 11 (第十二幕): §1-5 终极总结与 §1-6 局部规范形式预告
# ===========================================================================
class Act11LocalTheoryOutro(Scene):
    def construct(self):
        header = make_header("十二、全节总结与下节预告")
        self.play(FadeIn(header), run_time=0.45)

        cards_data = [
            (r"1. 曲率 $\kappa$", r"\kappa(s) = \|\alpha''(s)\|", "弯曲程度，\n密切圆半径倒数", C_GOLD),
            (r"2. 挠率 $\tau$", r"\mathbf{b}'(s) = \tau(s)\mathbf{n}(s)", "扭出密切平面快慢，\n" + r"$\tau \equiv 0$ 即平面曲线", C_PURPLE),
            ("3. Frenet 方程", r"(\mathbf{t},\mathbf{n},\mathbf{b})'=A(\mathbf{t},\mathbf{n},\mathbf{b})", r"反对称 $A^T=-A$，" + "\n" + r"$\boldsymbol{\omega}=-\tau\mathbf{t}+\kappa\mathbf{b}$", C_BLUE),
            ("4. 基本定理", r"(\kappa>0,\; \tau) \Rightarrow \alpha", "曲率与挠率在刚体\n运动下唯一决定曲线", C_GREEN),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_mob = rich_zh(title_s, font_size=22, color=col, weight="BOLD") if "$" in title_s else zh(title_s, font_size=22, color=col, weight="BOLD")
            m_mob = MathTex(math_s, font_size=21, color=WHITE)
            d_mob = rich_zh(desc_s, font_size=18, color=C_MUTED) if "$" in desc_s else zh(desc_s, font_size=18, color=C_MUTED)
            inner = VGroup(t_mob, m_mob, d_mob).arrange(DOWN, buff=0.24)
            box = RoundedRectangle(
                corner_radius=0.18,
                width=3.1,
                height=3.0,
                fill_color=C_PANEL_BG,
                fill_opacity=0.88,
                stroke_color=col,
                stroke_width=1.7,
            )
            inner.move_to(box.get_center())
            cards.add(VGroup(box, inner))

        cards.arrange(RIGHT, buff=0.28).move_to(UP * 0.85)

        cap = _swap_caption(
            self,
            None,
            "§1-5 是古典曲线论的核心高峰：曲率、挠率、Frenet 标架与基本定理构成了一座完整的几何大厦",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.18), run_time=0.5)
        self.wait(1.0)

        teaser_inner = VGroup(
            zh("下一节 §1-6：曲线的局部规范形式（Local Canonical Form）", font_size=23, color=C_GOLD, weight="BOLD"),
            VGroup(
                zh("用泰勒展开把曲线投影到 Frenet 三个基本平面：", font_size=20, color=WHITE),
                MathTex(
                    r"\alpha(s) \approx \Big(s - \tfrac{\kappa^2 s^3}{6},\;\; \tfrac{\kappa s^2}{2},\;\; -\tfrac{\kappa\tau s^3}{6}\Big)",
                    font_size=25,
                    color=C_BLUE_LIGHT,
                ),
            ).arrange(RIGHT, buff=0.14),
        ).arrange(DOWN, buff=0.2)
        teaser_card = make_info_card(teaser_inner, border_color=C_GOLD, pad_x=0.42, pad_y=0.24)
        teaser_card.next_to(cards, DOWN, buff=0.52)

        cap = _swap_caption(
            self,
            cap,
            "下一节 §1-6，我们将用 Frenet 标架当局部坐标系，一眼看清任意空间曲线在每一点附近的真实形状！",
        )
        self.play(Indicate(cards[3], color=C_GOLD, scale_factor=1.05), run_time=0.7)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.9)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.9)
