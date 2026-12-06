r"""
do Carmo《曲线与曲面的微分几何》 §2-4 切平面与映射的微分 — Part 1 (Manim CE 2D)
(The Tangent Plane; The Differential of a Map)

包含 3 幕：
- Act1TangentIntro:           开篇主标题 + 从 1D 切线到 2D 切平面/切映射的升维直觉 + 全节 4 步路线图
- Act3Prop1TangentProof:      切向量定义 + Proposition 1 (T_p(S) = dx_q(R^2)) 双向包含逐行严格证明
- Act4BasisAndNormalFormulas: 自然基换基公式（协变基/逆变分量）+ 单位法向量 N(q) + 切平面三大经典方程
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
    BackgroundRectangle,
    Circle,
    Create,
    DOWN,
    DashedLine,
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
    UP,
    VGroup,
    WHITE,
    Write,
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


def _fit_box(mob, max_w: float, max_h: float):
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    if mob.height > max_h:
        mob.scale_to_fit_height(max_h)
    return mob


def _fixed_w_card(inner: VGroup, width: float, border_color: str, pad_x: float = 0.26, pad_y: float = 0.14) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=0.86,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


# ===========================================================================
# Act 1: 开篇主标题 + 从 1D 切线到 2D 切平面/切映射 + 全节 4 步路线图
# ===========================================================================
class Act1TangentIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-4 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("切平面与映射的微分", font_size=54, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(
            r"\text{The Tangent Plane;\; The Differential of a Map}",
            font_size=28,
            color=C_MUTED,
        )
        divider = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.48)
        hook = rich_zh(
            r"微积分的灵魂是「以直代曲」：如何在弯曲曲面上构造最佳线性逼近 $T_p(S)$ 与切映射 $d\varphi_p$？",
            font_size=23,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.45)
        _fit_w(hook, 12.1)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.8,
            height=4.9,
            fill_color=BG_COLOR,
            fill_opacity=0.86,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.35)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.7)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.55)

        # --- Part B: Paradigm analogy (1D tangent line -> 2D tangent plane + pushforward) ---
        header = make_header("一、引言：微积分「局部线性化」的曲面升级")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"在一维微积分中，曲线用切线逼近，导数 $f'(x)$ 是缩放比例；到了正则曲面，它们升维为切平面 $T_p(S)$ 与线性映射 $d\varphi_p$！",
        )

        # Left card: 1D curve tangent line
        lb = RoundedRectangle(
            corner_radius=0.17, width=5.25, height=3.85,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(LEFT * 3.68 + UP * 0.18)
        lt = zh("1D 曲线：切线与导数", font_size=19, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.36)
        lc = lb.get_center() + DOWN * 0.12
        curve1 = ParametricFunction(
            lambda t: lc + np.array([t, 0.55 * np.sin(0.95 * t) + 0.12 * t * t - 0.18, 0]),
            t_range=[-1.75, 1.75], color=C_BLUE_LIGHT, stroke_width=3.2,
        )
        p1 = lc + np.array([0.0, -0.18, 0.0])
        # derivative at t=0: (1, 0.5225)
        tan_dir = np.array([1.0, 0.55 * 0.95, 0.0])
        tan_dir /= np.linalg.norm(tan_dir)
        tan_line = Line(p1 - 1.55 * tan_dir, p1 + 1.55 * tan_dir, color=C_GOLD, stroke_width=2.4)
        tan_vec = Arrow(p1, p1 + 0.98 * tan_dir, color=C_RED, buff=0, stroke_width=3.4, tip_length=0.15)
        tan_lbl = MathTex(r"\alpha'(0)", font_size=19, color=C_RED).move_to(p1 + 0.72 * tan_dir + UP * 0.34 + LEFT * 0.10)
        d1 = glowing_dot(p1, color=C_GOLD, radius=0.06)
        l_ft = rich_zh(r"一维切线 $p + \mathbb{R}\,\alpha'(0)$；导数是数 $f'(x)$", font_size=14, color=C_MUTED).move_to(lb.get_bottom() + UP * 0.30)

        # Bridge arrow
        br = Arrow(LEFT * 0.65, RIGHT * 0.65, color=C_GOLD, buff=0, stroke_width=3.8, tip_length=0.20).shift(UP * 0.18)
        br_t = zh("升维到\n正则曲面", font_size=14, color=C_GOLD, weight="BOLD", line_spacing=1.18).next_to(br, UP, buff=0.12)

        # Right card: 2D surface tangent plane + d\varphi_p
        rb = RoundedRectangle(
            corner_radius=0.17, width=5.25, height=3.85,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.65,
        ).move_to(RIGHT * 3.68 + UP * 0.18)
        rt = zh("2D 曲面：切平面与切映射", font_size=19, color=C_GOLD, weight="BOLD").move_to(rb.get_top() + DOWN * 0.36)
        rc = rb.get_center() + DOWN * 0.12
        # Left mini tangent plane T_p(S_1)
        tp1 = Polygon(
            rc + np.array([-2.15, -0.52, 0]),
            rc + np.array([-0.55, -0.34, 0]),
            rc + np.array([-0.15, 0.56, 0]),
            rc + np.array([-1.75, 0.38, 0]),
            color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.18, stroke_width=2.0,
        )
        tp1_c = tp1.get_center()
        w1 = Arrow(tp1_c, tp1_c + np.array([0.62, 0.18, 0]), color=C_RED, buff=0, stroke_width=2.8, tip_length=0.13)
        w1_l = MathTex(r"w", font_size=17, color=C_RED).next_to(w1, UP, buff=0.04)
        tp1_d = Dot(tp1_c, radius=0.05, color=C_GOLD)
        tp1_lb = MathTex(r"T_p(S_1)", font_size=17, color=C_GOLD).next_to(tp1, DOWN, buff=0.14)

        # Right mini tangent plane T_{\varphi(p)}(S_2)
        tp2 = Polygon(
            rc + np.array([0.52, -0.48, 0]),
            rc + np.array([2.05, -0.18, 0]),
            rc + np.array([2.25, 0.62, 0]),
            rc + np.array([0.72, 0.32, 0]),
            color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.18, stroke_width=2.0,
        )
        tp2_c = tp2.get_center()
        w2 = Arrow(tp2_c, tp2_c + np.array([0.58, 0.34, 0]), color=C_PURPLE, buff=0, stroke_width=2.8, tip_length=0.13)
        w2_l = MathTex(r"d\varphi_p(w)", font_size=15, color=C_PURPLE).move_to(tp2_c + np.array([0.16, 0.68, 0]))
        tp2_d = Dot(tp2_c, radius=0.05, color=C_GREEN)
        tp2_lb = MathTex(r"T_{\varphi(p)}(S_2)", font_size=16, color=C_GREEN).next_to(tp2, DOWN, buff=0.14)

        dphi_arr = Arrow(tp1.get_right() + LEFT * 0.08 + UP * 0.05, tp2.get_left() + RIGHT * 0.04 + UP * 0.05,
                         color=C_PURPLE, buff=0.04, stroke_width=2.8, tip_length=0.13)
        dphi_l = MathTex(r"d\varphi_p", font_size=18, color=C_PURPLE).next_to(dphi_arr, UP, buff=0.08)
        r_ft = rich_zh(r"线性映射 $d\varphi_p$ 逼近弯曲映射 $\varphi: S_1\to S_2$", font_size=14, color=C_GOLD).move_to(rb.get_bottom() + UP * 0.30)

        self.play(FadeIn(lb, lt, l_ft), Create(curve1), Create(tan_line), Create(tan_vec), FadeIn(d1, tan_lbl), run_time=1.05)
        self.play(Create(br), FadeIn(br_t), run_time=0.6)
        self.play(
            FadeIn(rb, rt, r_ft, tp1, tp1_d, tp1_lb, tp2, tp2_d, tp2_lb),
            Create(w1), FadeIn(w1_l), Create(dphi_arr), FadeIn(dphi_l), Create(w2), FadeIn(w2_l),
            run_time=1.1,
        )
        self.wait(1.6)

        # --- Part C: 4-step section roadmap ---
        self.play(
            FadeOut(lb, lt, l_ft, curve1, tan_line, tan_vec, d1, tan_lbl, br, br_t,
                    rb, rt, r_ft, tp1, tp1_d, tp1_lb, w1, w1_l, tp2, tp2_d, tp2_lb, w2, w2_l, dphi_arr, dphi_l),
            run_time=0.5,
        )

        road_title = zh("本节核心路线图", font_size=28, color=C_GOLD, weight="BOLD").move_to(UP * 2.08)
        steps = [
            ("01", "切平面 $T_p(S)$", r"T_p(S) = d\mathbf{x}_q(\mathbb{R}^2)", "曲线速度集合 = 2 维子空间\n命题 1 双向严格证明", C_GOLD),
            ("02", "方程与经典实例", r"(\nabla F(p))^\perp", "参数 / 图像 / 隐式三大方程\n球面、马鞍面与圆锥反例", C_BLUE_LIGHT),
            ("03", "映射的微分", r"d\varphi_p(w) = (\varphi\circ\alpha)'(0)", "命题 2 良定义性与矩阵\n旋转 / 高度 / 距离 / 投影", C_PURPLE),
            ("04", "反函数定理", r"\det(d\varphi_p) \neq 0", "局部微分同胚判定（命题 3）\n卷纸覆叠与赤道折叠反例", C_GREEN),
        ]
        cards = VGroup()
        for num, ttl, eq_s, desc, col in steps:
            box = RoundedRectangle(
                corner_radius=0.17, width=2.92, height=3.15,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            n_m = MathTex(num, font_size=34, color=col).move_to(box.get_top() + DOWN * 0.45)
            t_m = rich_zh(ttl, font_size=18, color=WHITE, weight="BOLD") if "$" in ttl else zh(ttl, font_size=18, color=WHITE, weight="BOLD")
            _fit_w(t_m, 2.55)
            t_m.next_to(n_m, DOWN, buff=0.18)
            e_m = MathTex(eq_s, font_size=19, color=col).move_to(box.get_center() + DOWN * 0.16)
            _fit_w(e_m, 2.56)
            d_m = rich_zh(desc, font_size=14, color=C_MUTED, aligned_edge=ORIGIN).move_to(box.get_bottom() + UP * 0.62)
            _fit_w(d_m, 2.60)
            cards.add(VGroup(box, n_m, t_m, e_m, d_m))
        cards.arrange(RIGHT, buff=0.38).move_to(DOWN * 0.12)

        arrows = VGroup(*[
            Arrow(cards[i].get_right() + RIGHT * 0.03, cards[i + 1].get_left() + LEFT * 0.03,
                  color=C_GOLD, buff=0, stroke_width=2.6, tip_length=0.14)
            for i in range(3)
        ])

        cap = _swap_caption(
            self, cap,
            r"先进入 3D 实景，亲眼看看过同一点 $p$ 的所有曲面曲线，它们的速度向量如何共同张出一张平坦的切平面！",
        )
        self.play(FadeIn(road_title, shift=DOWN * 0.10), run_time=0.45)
        for i, c in enumerate(cards):
            if i == 0:
                self.play(FadeIn(c, shift=UP * 0.16), run_time=0.44)
            else:
                self.play(Create(arrows[i - 1]), FadeIn(c, shift=UP * 0.16), run_time=0.44)
        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 3: 切向量定义 + Proposition 1 (T_p(S) = dx_q(R^2)) 双向严格证明
# ===========================================================================
class Act3Prop1TangentProof(Scene):
    def construct(self):
        header = make_header(r"三、命题 1：$T_p(S) = d\mathbf{x}_q(\mathbb{R}^2)$ 的严格证明")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"仅从「曲面曲线在 $p$ 处的速度向量集合」出发，甚至看不出两个切向量之和还是切向量——命题 1 一举解决！",
        )

        # Top statement card (2 neat lines)
        thm_in = VGroup(
            rich_zh(r"定义与命题 1（切平面定理 · do Carmo §2-4）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"切向量：$w \in T_p(S) \iff$ 存在可微曲线 $\alpha:(-\varepsilon,\varepsilon)\to S$ 使 $\alpha(0)=p,\; \alpha'(0)=w$。",
                font_size=15, color=WHITE,
            ),
            rich_zh(
                r"命题 1：对任意含 $p=\mathbf{x}(q)$ 的参数化 $\mathbf{x}: U\subset\mathbb{R}^2\to S$，恒有 $d\mathbf{x}_q(\mathbb{R}^2) = T_p(S)$！",
                font_size=15, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        _fit_w(thm_in, 11.8)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.32, pad_y=0.15).to_edge(UP, buff=0.88)
        self.play(FadeIn(thm_card, shift=DOWN * 0.10), run_time=0.85)

        # Left visual diagram: U subset R^2 <---> S subset R^3 (line beta(t)=q+tv and curved beta=x^{-1}∘alpha)
        l_box = RoundedRectangle(
            corner_radius=0.16, width=4.85, height=4.18,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 4.02 + DOWN * 0.62)
        lc = l_box.get_center()

        # Bottom sub-region: U (parameter plane)
        u_rect = RoundedRectangle(
            corner_radius=0.14, width=3.85, height=1.32,
            fill_color=C_BLUE, fill_opacity=0.14, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(lc + DOWN * 1.18)
        q_pos = u_rect.get_center() + LEFT * 0.25
        q_dot = Dot(q_pos, radius=0.055, color=C_GOLD)
        q_lbl = MathTex(r"q", font_size=16, color=C_GOLD).next_to(q_dot, DOWN, buff=0.05)
        u_tag = MathTex(r"U \subset \mathbb{R}^2", font_size=15, color=C_BLUE_LIGHT).move_to(u_rect.get_corner(DOWN + LEFT) + np.array([0.58, 0.22, 0]))

        # Straight line beta_1(t) = q + tv (cyan/green)
        b_line = Line(q_pos + np.array([-0.85, -0.34, 0]), q_pos + np.array([0.85, 0.34, 0]), color=C_GREEN, stroke_width=2.6)
        b_vec = Arrow(q_pos, q_pos + np.array([0.65, 0.26, 0]), color=C_GREEN, buff=0, stroke_width=3.2, tip_length=0.12)
        b_lbl = MathTex(r"v=(a,b)", font_size=13, color=C_GREEN).move_to(q_pos + np.array([0.78, 0.44, 0]))

        # Pulled-back curved beta_2(t) = x^{-1} ∘ alpha(t) (purple)
        b_curv = ParametricFunction(
            lambda t: q_pos + np.array([0.82 * t, -0.28 * t + 0.36 * t * t, 0]),
            t_range=[-0.95, 0.95], color=C_PURPLE, stroke_width=2.6,
        )
        b2_lbl = MathTex(r"\beta=\mathbf{x}^{-1}\circ\alpha", font_size=12, color=C_PURPLE).move_to(q_pos + np.array([1.22, -0.26, 0]))

        # Top sub-region: S (surface patch x(U))
        s_oval = ParametricFunction(
            lambda t: lc + UP * 1.05 + np.array([1.82 * np.cos(t), 0.72 * np.sin(t), 0]),
            t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.14, stroke_width=1.9,
        )
        p_pos = lc + UP * 1.05 + LEFT * 0.15
        p_dot = Dot(p_pos, radius=0.058, color=C_GOLD)
        p_lbl = MathTex(r"p", font_size=16, color=C_GOLD).next_to(p_dot, DOWN, buff=0.05)
        s_tag = MathTex(r"\mathbf{x}(U)\subset S", font_size=14, color=C_BLUE_LIGHT).move_to(lc + np.array([-1.32, 1.80, 0]))

        # Pushed-forward curve alpha_1 = x(q+tv)
        a_curv1 = ParametricFunction(
            lambda t: p_pos + np.array([0.85 * t, 0.30 * t - 0.18 * t * t, 0]),
            t_range=[-0.95, 0.95], color=C_GREEN, stroke_width=2.7,
        )
        w1_arr = Arrow(p_pos, p_pos + np.array([0.72, 0.26, 0]), color=C_GOLD, buff=0, stroke_width=3.2, tip_length=0.12)
        w1_txt = MathTex(r"w=d\mathbf{x}_q(v)", font_size=13, color=C_GOLD).move_to(p_pos + np.array([0.92, 0.44, 0]))

        # Arbitrary surface curve alpha_2(t)
        a_curv2 = ParametricFunction(
            lambda t: p_pos + np.array([0.86 * t, -0.32 * t + 0.16 * t * t, 0]),
            t_range=[-0.95, 0.95], color=C_PURPLE, stroke_width=2.7,
        )
        a2_txt = MathTex(r"\alpha(t)", font_size=13, color=C_PURPLE).move_to(p_pos + np.array([1.15, -0.24, 0]))

        # Bidirectional arrows x (up) and x^{-1} (down)
        ax_up = Arrow(u_rect.get_top() + LEFT * 0.72, s_oval.get_bottom() + LEFT * 0.72, color=C_GREEN, buff=0.08, stroke_width=2.6, tip_length=0.13)
        ax_up_l = MathTex(r"\mathbf{x}", font_size=19, color=C_GREEN).next_to(ax_up, LEFT, buff=0.08)
        ax_dn = Arrow(s_oval.get_bottom() + RIGHT * 0.72, u_rect.get_top() + RIGHT * 0.72, color=C_PURPLE, buff=0.08, stroke_width=2.6, tip_length=0.13)
        ax_dn_l = rich_zh(r"$\mathbf{x}^{-1}$（§2-3）", font_size=12, color=C_PURPLE).next_to(ax_dn, RIGHT, buff=0.06)

        self.play(FadeIn(l_box, u_rect, u_tag, q_dot, q_lbl, s_oval, s_tag, p_dot, p_lbl), run_time=0.8)

        # Right side: 3 uniform-width proof cards
        rx = 2.66
        rw = 7.45

        p1_in = VGroup(
            rich_zh(r"（一）证 $d\mathbf{x}_q(\mathbb{R}^2) \subseteq T_p(S)$：直线推前", font_size=15, color=C_GREEN, weight="BOLD"),
            rich_zh(r"任取 $v=(a,b)\in\mathbb{R}^2$，在开集 $U$ 中作线段 $\beta(t) = q + t v = (u_0+at,\,v_0+bt)$（$|t|<\varepsilon$）。", font_size=13, color=WHITE),
            MathTex(
                r"\alpha(t) := (\mathbf{x}\circ\beta)(t) \in S,\quad \alpha(0)=p,\quad"
                r"\alpha'(0) = d\mathbf{x}_q(\beta'(0)) = d\mathbf{x}_q(v) = a\,\mathbf{x}_u + b\,\mathbf{x}_v",
                font_size=16, color=C_GREEN,
            ),
            rich_zh(r"故 $w = d\mathbf{x}_q(v)$ 是曲面曲线 $\alpha$ 在 $p$ 处的速度 $\implies w \in T_p(S)$！", font_size=13, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c1 = _fixed_w_card(p1_in, rw, C_GREEN, pad_y=0.12)

        p2_in = VGroup(
            rich_zh(r"（二）证 $T_p(S) \subseteq d\mathbf{x}_q(\mathbb{R}^2)$：借助 §2-3 光滑拉回", font_size=15, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"任取 $w = \alpha'(0) \in T_p(S)$。由 $\alpha$ 连续，缩小 $\varepsilon$ 使 $\alpha((-\varepsilon,\varepsilon)) \subset \mathbf{x}(U)$。", font_size=13, color=WHITE),
            rich_zh(r"令 $\beta(t) := (\mathbf{x}^{-1}\circ\alpha)(t) = (u(t),v(t))$。由 §2-3 知 $\mathbf{x}^{-1} = \pi\circ F^{-1}|_S$ 可微 $\implies \beta\in C^\infty$！", font_size=13, color=C_GOLD),
            MathTex(
                r"w = \alpha'(0) = (\mathbf{x}\circ\beta)'(0) = d\mathbf{x}_q(\beta'(0)) = u'(0)\,\mathbf{x}_u(q) + v'(0)\,\mathbf{x}_v(q) \in d\mathbf{x}_q(\mathbb{R}^2)\;\;\blacksquare",
                font_size=15, color=C_PURPLE,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c2 = _fixed_w_card(p2_in, rw, C_PURPLE, pad_y=0.12)

        p3_in = VGroup(
            rich_zh(r"两大推论（为什么叫「切平面」？）", font_size=15, color=C_GOLD, weight="BOLD"),
            rich_zh(r"1. 线性与维数：因 $\mathbf{x}$ 正则（$d\mathbf{x}_q$ 单射），$T_p(S) = \mathrm{span}\{\mathbf{x}_u(q),\mathbf{x}_v(q)\}$ 是 2 维向量子空间！", font_size=13, color=WHITE),
            rich_zh(r"2. 坐标无关性：$T_p(S)$ 定义仅用曲面曲线，故 $d\mathbf{x}_q(\mathbb{R}^2)$ 不依赖参数化 $\mathbf{x}$ 的选择！", font_size=13, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c3 = _fixed_w_card(p3_in, rw, C_GOLD, pad_y=0.12)

        VGroup(c1, c2, c3).arrange(DOWN, buff=0.16).move_to(np.array([rx, -0.62, 0]))

        # Step 1: Forward inclusion (<=)
        cap = _swap_caption(
            self, cap,
            r"先证正向包含：在平面 $U$ 里沿方向 $v=(a,b)$ 走直线 $\beta(t)=q+tv$，经 $\mathbf{x}$ 推前到曲面，链式法则立刻给出速度 $d\mathbf{x}_q(v)$！",
        )
        self.play(
            Create(b_line), Create(b_vec), FadeIn(b_lbl),
            Create(ax_up), FadeIn(ax_up_l),
            Create(a_curv1), Create(w1_arr), FadeIn(w1_txt),
            FadeIn(c1, shift=LEFT * 0.12),
            run_time=1.05,
        )
        self.wait(1.2)

        # Step 2: Reverse inclusion (>=)
        cap = _swap_caption(
            self, cap,
            r"再证反向包含（关键细节！）：任取曲面曲线 $\alpha(t)$，必须先用 §2-3 的增维逆 $F^{-1}$ 保证 $\beta=\mathbf{x}^{-1}\circ\alpha$ 可微，才能用链式法则！",
        )
        self.play(
            Create(a_curv2), FadeIn(a2_txt),
            Create(ax_dn), FadeIn(ax_dn_l),
            Create(b_curv), FadeIn(b2_lbl),
            FadeIn(c2, shift=LEFT * 0.12),
            run_time=1.05,
        )
        self.play(Indicate(p2_in[2], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.wait(1.2)

        # Step 3: Two corollaries
        cap = _swap_caption(
            self, cap,
            r"双向相等证毕！$T_p(S)$ 既是内蕴的曲线速度集合，又是 $\{\mathbf{x}_u(q), \mathbf{x}_v(q)\}$ 张成的二维线性子空间！",
        )
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.85)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 4: 自然基换基公式 + 单位法向量 N(q) + 切平面三大经典方程
# ===========================================================================
class Act4BasisAndNormalFormulas(Scene):
    def construct(self):
        header = make_header(r"四、自然基、单位法向量与切平面三大方程")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"选定参数化 $\mathbf{x}(u,v)$ 后，坐标曲线的速度 $\{\mathbf{x}_u(q), \mathbf{x}_v(q)\}$ 构成 $T_p(S)$ 的一组「自然基」！",
        )

        # ---- Top Row: Left = Basis & Change of Basis; Right = Unit Normal Vector ----
        b_in = VGroup(
            rich_zh(r"自然基与换基公式（$h = \mathbf{x}^{-1}\circ\mathbf{y}: (\xi,\eta)\mapsto(u,v)$）", font_size=16, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"w = u'(0)\,\mathbf{x}_u + v'(0)\,\mathbf{x}_v = \xi'(0)\,\mathbf{y}_\xi + \eta'(0)\,\mathbf{y}_\eta",
                font_size=18, color=WHITE,
            ),
            MathTex(
                r"\begin{cases} \mathbf{y}_\xi = u_\xi\,\mathbf{x}_u + v_\xi\,\mathbf{x}_v \\ \mathbf{y}_\eta = u_\eta\,\mathbf{x}_u + v_\eta\,\mathbf{x}_v \end{cases}"
                r"\qquad"
                r"\begin{pmatrix} u'(0) \\ v'(0) \end{pmatrix} = \begin{pmatrix} u_\xi & u_\eta \\ v_\xi & v_\eta \end{pmatrix} \begin{pmatrix} \xi'(0) \\ \eta'(0) \end{pmatrix}",
                font_size=16, color=C_BLUE_LIGHT,
            ),
            rich_zh(r"基底按 $J_h^T$ 变换，向量分量按 $J_h$ 逆变，合成向量 $w$ 保持不变！", font_size=12, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        b_card = _fixed_w_card(b_in, 6.85, C_GOLD, pad_y=0.14).move_to(LEFT * 2.92 + UP * 1.44)

        n_in = VGroup(
            rich_zh(r"单位法向量与法线（Normal Vector）", font_size=16, color=C_RED, weight="BOLD"),
            MathTex(
                r"N(q) = \frac{\mathbf{x}_u(q) \wedge \mathbf{x}_v(q)}{|\mathbf{x}_u(q) \wedge \mathbf{x}_v(q)|} \;\perp\; T_p(S)",
                font_size=19, color=C_RED,
            ),
            MathTex(
                r"\mathbf{y}_\xi \wedge \mathbf{y}_\eta = \det(J_h)\,(\mathbf{x}_u \wedge \mathbf{x}_v)",
                font_size=17, color=C_PURPLE,
            ),
            rich_zh(r"若 $\det(J_h) < 0$，则 $N$ 反向（$\pm N$）——§2-6 定向伏笔！", font_size=12, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        n_card = _fixed_w_card(n_in, 5.25, C_RED, pad_y=0.14).move_to(RIGHT * 3.68 + UP * 1.44)
        # Match card heights cleanly
        target_h = max(b_card[0].height, n_card[0].height)
        b_card[0].stretch_to_fit_height(target_h)
        n_card[0].stretch_to_fit_height(target_h)
        b_card[1].move_to(b_card[0].get_left() + RIGHT * (0.26 + b_card[1].width / 2.0))
        n_card[1].move_to(n_card[0].get_left() + RIGHT * (0.26 + n_card[1].width / 2.0))

        self.play(FadeIn(b_card, shift=DOWN * 0.12), run_time=0.85)
        self.wait(0.8)
        cap = _swap_caption(
            self, cap,
            r"叉积 $\mathbf{x}_u \wedge \mathbf{x}_v \neq \mathbf{0}$ 单位化即得法向量 $N(q)$；换坐标时它乘以 $\det(J_h)$，负号会使法向量翻面！",
        )
        self.play(FadeIn(n_card, shift=DOWN * 0.12), run_time=0.85)
        self.wait(0.8)

        # ---- Bottom Row: Three classic ways to compute the Tangent Plane equation ----
        sec_lbl = rich_zh(r"切平面的三大经典计算方程（记 $X=(x,y,z)$，$p=(x_0,y_0,z_0)$）", font_size=16, color=C_GOLD, weight="BOLD").move_to(DOWN * 0.04)

        col_w = 3.96
        col_h = 2.40

        def _eq_card(num_ttl: str, badge_eq: str, deriv_lines: list, main_eq: str, col: str) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.15, width=col_w, height=col_h,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.6,
            )
            max_line_w = col_w - 0.48
            t_m = _fit_w(rich_zh(num_ttl, font_size=15, color=col, weight="BOLD"), max_line_w)
            b_m = _fit_w(MathTex(badge_eq, font_size=15, color=C_MUTED), max_line_w)
            fitted_d = [_fit_w(dl, max_line_w) for dl in deriv_lines]
            d_grp = VGroup(*fitted_d).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            m_m = _fit_w(MathTex(main_eq, font_size=15.5, color=WHITE), max_line_w)
            inn = VGroup(t_m, b_m, d_grp, m_m).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
            if inn.height > col_h - 0.32:
                inn.scale_to_fit_height(col_h - 0.32)
            inn.align_to(box, UP + LEFT).shift(DOWN * 0.22 + RIGHT * 0.24)
            return VGroup(box, inn)

        fc1 = _eq_card(
            r"1. 参数形式",
            r"\mathbf{x}(u,v)=\bigl(x,y,z\bigr)",
            [
                rich_zh(r"由 $X - p \in \mathrm{span}\{\mathbf{x}_u, \mathbf{x}_v\}$", font_size=12, color=C_MUTED),
                rich_zh(r"即 $\langle X - p,\; \mathbf{x}_u\wedge\mathbf{x}_v\rangle = 0$", font_size=12, color=C_BLUE_LIGHT),
            ],
            r"\det\begin{pmatrix} x-x_0 & y-y_0 & z-z_0 \\ x_u & y_u & z_u \\ x_v & y_v & z_v \end{pmatrix} = 0",
            C_BLUE_LIGHT,
        )

        fc2 = _eq_card(
            r"2. 显式图像（高数统一）",
            r"z = f(x, y)",
            [
                MathTex(r"\mathbf{x}_x=(1,0,f_x),\;\mathbf{x}_y=(0,1,f_y)", font_size=13.5, color=C_MUTED),
                MathTex(r"\mathbf{x}_x\wedge\mathbf{x}_y = (-f_x,\,-f_y,\,1)", font_size=13.5, color=C_GREEN),
            ],
            r"z - z_0 = f_x(p)(x-x_0) + f_y(p)(y-y_0)",
            C_GREEN,
        )

        fc3 = _eq_card(
            r"3. 隐式正则值原像",
            r"F(x,y,z) = c,\;\; \nabla F(p)\neq\mathbf{0}",
            [
                rich_zh(r"沿任意曲线 $F(\alpha(t))\equiv c$ 求导：", font_size=12.5, color=C_MUTED),
                MathTex(r"\langle \nabla F(p),\,\alpha'(0)\rangle = 0 \Rightarrow T_p(S) = (\nabla F)^\perp", font_size=13.5, color=C_PURPLE),
            ],
            r"F_x(p)(x-x_0)+F_y(p)(y-y_0)+F_z(p)(z-z_0)=0",
            C_PURPLE,
        )

        bot_row = VGroup(fc1, fc2, fc3).arrange(RIGHT, buff=0.25).move_to(DOWN * 1.54)

        cap = _swap_caption(
            self, cap,
            r"实战中最常用这三大方程：尤其是第 3 条——对 $F(\alpha(t))\equiv c$ 求导，一行证出梯度 $\nabla F(p)$ 处处垂直于切平面！",
        )
        self.play(FadeIn(sec_lbl, shift=UP * 0.08), run_time=0.4)
        for c in (fc1, fc2, fc3):
            self.play(FadeIn(c, shift=UP * 0.14), run_time=0.62)
        self.play(Indicate(fc3[1][3], color=C_GOLD, scale_factor=1.04), run_time=0.6)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)
