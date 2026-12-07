"""
do Carmo《曲线与曲面的微分几何》 §2-3 参数变换与曲面上的可微函数 — Part 1 (Manim CE 2D)
(Change of Parameters; Differentiable Functions on Surfaces)

包含 4 幕：
- Act1IntroMotivation:            开篇主标题 + 重叠地图衔接的灵魂拷问 + 全节 4 步路线图
- Act3TransitionDefAndTrap:       参数变换交换图 + Proposition 1 陈述 + 为什么不能直接复合求导 + 拓扑同胚先导
- Act5Prop1RigorousProof:         Proposition 1 (参数变换定理) 逐行严格证明（增维 F + 反函数定理 + h 连续性锁叶）
- Act7InversionCalcAndCounterex:  球极投影单位圆反演实时变形与 Jacobian 精确验算 + 退化非正则反例 y=(ξ³, η, 0)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arc,
    Arrow,
    BackgroundRectangle,
    Circle,
    Create,
    CurvedArrow,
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
    SurroundingRectangle,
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


# ===========================================================================
# Act 1: 开篇主标题 + 双地图灵魂拷问 + 全节 4 步路线图
# ===========================================================================
class Act1IntroMotivation(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-3 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("参数变换与曲面上的可微函数", font_size=50, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(
            r"\text{Change of Parameters;\; Differentiable Functions on Surfaces}",
            font_size=27,
            color=C_MUTED,
        )
        divider = Line(LEFT * 4.7, RIGHT * 4.7, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.48)
        hook = rich_zh(
            r"同一片曲面可以用无数张不同的地图来贴合——如何保证曲面上的「可微性」不随地图而改变？",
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
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.58)

        # --- Part B: Core Question (Two charts on the same surface) ---
        header = make_header("一、引言：换一张地图，微积分还算数吗？")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self,
            None,
            r"回顾 §2-2：正则曲面 $S$ 由多张重叠的局部参数片覆盖。想判断温度函数 $f: S \to \mathbb{R}$ 是否光滑，我们把它拉回平面！",
        )

        # Center stylized surface S with overlapping region W
        s_blob = ParametricFunction(
            lambda t: np.array([
                2.05 * np.cos(t) + 0.16 * np.sin(2 * t),
                1.16 * np.sin(t) + 0.11 * np.cos(3 * t),
                0.0,
            ]),
            t_range=[0, 2 * np.pi],
            color=C_BLUE_LIGHT,
            stroke_width=2.6,
            fill_color=C_BLUE,
            fill_opacity=0.12,
        ).move_to(UP * 1.28)
        s_lbl = MathTex(r"S \subset \mathbb{R}^3", font_size=22, color=C_BLUE_LIGHT).move_to(
            s_blob.get_top() + UP * 0.22
        )

        # Two overlapping regions inside S
        reg_x = Circle(radius=0.82, color=C_BLUE, fill_color=C_BLUE, fill_opacity=0.22, stroke_width=2.0).move_to(
            s_blob.get_center() + LEFT * 0.42
        )
        reg_y = Circle(radius=0.82, color=C_PURPLE, fill_color=C_PURPLE, fill_opacity=0.22, stroke_width=2.0).move_to(
            s_blob.get_center() + RIGHT * 0.42
        )
        # Overlap W lens
        w_pts = []
        c_l = reg_x.get_center()
        c_r = reg_y.get_center()
        a0 = np.arccos(0.42 / 0.82)
        for ang in np.linspace(-a0, a0, 24):
            w_pts.append(c_l + 0.82 * np.array([np.cos(ang), np.sin(ang), 0.0]))
        for ang in np.linspace(np.pi - a0, np.pi + a0, 24):
            w_pts.append(c_r + 0.82 * np.array([np.cos(ang), np.sin(ang), 0.0]))
        w_lens = Polygon(*w_pts, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.32, stroke_width=2.2)
        w_lbl = MathTex(r"W", font_size=20, color=C_GOLD).move_to(s_blob.get_center() + UP * 0.36)
        p_dot = glowing_dot(s_blob.get_center() + DOWN * 0.08, color=C_GOLD, radius=0.065)
        p_lbl = MathTex(r"p", font_size=20, color=C_GOLD).next_to(p_dot, DOWN, buff=0.06)

        # Left chart U (Alice) and Right chart V (Bob)
        u_box = RoundedRectangle(
            corner_radius=0.14, width=2.45, height=1.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.8,
        ).move_to(LEFT * 4.18 + DOWN * 1.02)
        u_grid = VGroup()
        for k in np.linspace(-0.78, 0.78, 5):
            u_grid.add(Line(u_box.get_center() + np.array([k, -0.58, 0]), u_box.get_center() + np.array([k, 0.58, 0]),
                            color=C_BLUE, stroke_width=1.0, stroke_opacity=0.42))
        for k in np.linspace(-0.52, 0.52, 4):
            u_grid.add(Line(u_box.get_center() + np.array([-0.85, k, 0]), u_box.get_center() + np.array([0.85, k, 0]),
                            color=C_BLUE, stroke_width=1.0, stroke_opacity=0.42))
        u_ttl = rich_zh(r"地图甲：$U\;(u,v)$", font_size=17, color=C_BLUE_LIGHT, weight="BOLD").next_to(u_box, UP, buff=0.10)
        q_dot = glowing_dot(u_box.get_center() + np.array([0.22, 0.12, 0]), color=C_GOLD, radius=0.055)
        u_eq = MathTex(r"f \circ \mathbf{x} \in C^\infty ?", font_size=20, color=C_BLUE_LIGHT).next_to(u_box, DOWN, buff=0.12)

        v_box = RoundedRectangle(
            corner_radius=0.14, width=2.45, height=1.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.8,
        ).move_to(RIGHT * 4.18 + DOWN * 1.02)
        v_grid = VGroup()
        for k in np.linspace(-0.62, 0.62, 5):
            v_grid.add(ParametricFunction(
                lambda s, kk=k: v_box.get_center() + np.array([kk + 0.16 * s, s * 0.56, 0]),
                t_range=[-1, 1], color=C_PURPLE, stroke_width=1.0, stroke_opacity=0.45,
            ))
            v_grid.add(ParametricFunction(
                lambda s, kk=k: v_box.get_center() + np.array([s * 0.78, kk * 0.76 - 0.14 * s**2, 0]),
                t_range=[-1, 1], color=C_PURPLE, stroke_width=1.0, stroke_opacity=0.45,
            ))
        v_ttl = rich_zh(r"地图乙：$V\;(\xi,\eta)$", font_size=17, color=C_PURPLE, weight="BOLD").next_to(v_box, UP, buff=0.10)
        r_dot = glowing_dot(v_box.get_center() + np.array([-0.22, 0.10, 0]), color=C_GOLD, radius=0.055)
        v_eq = MathTex(r"f \circ \mathbf{y} \in C^\infty ?", font_size=20, color=C_PURPLE).next_to(v_box, DOWN, buff=0.12)

        arr_x = Arrow(u_box.get_top() + RIGHT * 0.78, reg_x.get_bottom() + LEFT * 0.26, color=C_BLUE_LIGHT, buff=0.10, stroke_width=2.8, tip_length=0.15)
        arr_y = Arrow(v_box.get_top() + LEFT * 0.78, reg_y.get_bottom() + RIGHT * 0.26, color=C_PURPLE, buff=0.10, stroke_width=2.8, tip_length=0.15)
        lbl_x = MathTex(r"\mathbf{x}", font_size=25, color=C_BLUE_LIGHT).move_to(arr_x.get_center() + UP * 0.30 + LEFT * 0.14)
        lbl_y = MathTex(r"\mathbf{y}", font_size=25, color=C_PURPLE).move_to(arr_y.get_center() + UP * 0.30 + RIGHT * 0.14)

        # f: S -> R arrow to the right-top
        r_line = MathTex(r"\mathbb{R}", font_size=28, color=C_GREEN).move_to(RIGHT * 4.55 + UP * 1.28)
        arr_f = Arrow(s_blob.get_right() + RIGHT * 0.10, r_line.get_left() + LEFT * 0.10, color=C_GREEN, buff=0.06, stroke_width=2.8, tip_length=0.15)
        lbl_f = MathTex(r"f", font_size=24, color=C_GREEN).next_to(arr_f, UP, buff=0.06)

        self.play(
            Create(s_blob), FadeIn(s_lbl, reg_x, reg_y, w_lens, w_lbl, p_dot, p_lbl),
            Create(arr_f), FadeIn(lbl_f, r_line),
            run_time=1.05,
        )
        self.play(
            FadeIn(u_box, u_grid, u_ttl, q_dot, u_eq),
            FadeIn(v_box, v_grid, v_ttl, r_dot, v_eq),
            Create(arr_x), Create(arr_y), FadeIn(lbl_x, lbl_y),
            run_time=1.05,
        )
        self.wait(0.8)

        # Transition bridge arrow at bottom
        bridge = Arrow(v_box.get_left() + LEFT * 0.12, u_box.get_right() + RIGHT * 0.12, color=C_GOLD, buff=0.04, stroke_width=3.6, tip_length=0.18)
        bridge_top = MathTex(r"h = \mathbf{x}^{-1} \circ \mathbf{y}", font_size=24, color=C_GOLD).next_to(bridge, UP, buff=0.10)
        bridge_bot = MathTex(
            r"f \circ \mathbf{y} = (f \circ \mathbf{x}) \circ h",
            font_size=22,
            color=WHITE,
        ).next_to(bridge, DOWN, buff=0.14)
        q_badge = rich_zh(r"$h$ 自动是光滑微分同胚吗？", font_size=17, color=C_GOLD, weight="BOLD").next_to(bridge_bot, DOWN, buff=0.10)

        cap = _swap_caption(
            self,
            cap,
            r"两张地图之间通过转移映射 $h = \mathbf{x}^{-1}\circ\mathbf{y}$ 衔接：只要 $h$ 和 $h^{-1}$ 都 $C^\infty$ 可微，结论就完全一致！",
        )
        self.play(Create(bridge), FadeIn(bridge_top, shift=UP * 0.08), run_time=0.8)
        self.play(FadeIn(bridge_bot, q_badge, shift=UP * 0.08), run_time=0.75)
        self.play(Indicate(bridge_top, color=C_GOLD, scale_factor=1.08), run_time=0.65)
        self.wait(1.6)

        # --- Part C: 4-step section roadmap ---
        stage_mobs = VGroup(
            s_blob, s_lbl, reg_x, reg_y, w_lens, w_lbl, p_dot, p_lbl,
            r_line, arr_f, lbl_f, u_box, u_grid, u_ttl, q_dot, u_eq,
            v_box, v_grid, v_ttl, r_dot, v_eq, arr_x, arr_y, lbl_x, lbl_y,
            bridge, bridge_top, bridge_bot, q_badge,
        )
        self.play(FadeOut(stage_mobs), run_time=0.5)

        road_title = zh("本节核心路线图", font_size=28, color=C_GOLD, weight="BOLD").move_to(UP * 2.08)
        steps = [
            ("01", "参数变换定理", r"h = \mathbf{x}^{-1}\circ\mathbf{y}", "增维构造 + 反函数定理\n证 $h$ 自动是微分同胚", C_GOLD),
            ("02", "经典算例与反例", r"w = 1/\bar{z},\; \xi^3", "球极投影圆反演验算\n退化映射破坏相容性", C_BLUE_LIGHT),
            ("03", "曲面可微函数", r"f: S \to \mathbb{R}", "临界点坐标不变性\n高度函数 / 距离 / $|z|$", C_GREEN),
            ("04", "映射与微分同胚", r"\varphi: S_1 \to S_2", "曲面光滑等价标准\n球$\\leftrightarrow$椭球 / 柱$\\leftrightarrow$穿孔面", C_PURPLE),
        ]
        cards = VGroup()
        for num, ttl, eq_s, desc, col in steps:
            box = RoundedRectangle(
                corner_radius=0.17, width=2.92, height=3.15,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            n_m = MathTex(num, font_size=34, color=col).move_to(box.get_top() + DOWN * 0.45)
            t_m = zh(ttl, font_size=19, color=WHITE, weight="BOLD").next_to(n_m, DOWN, buff=0.18)
            e_m = MathTex(eq_s, font_size=20, color=col).move_to(box.get_center() + DOWN * 0.16)
            _fit_w(e_m, 2.52)
            d_m = rich_zh(desc, font_size=15, color=C_MUTED, aligned_edge=ORIGIN).move_to(box.get_bottom() + UP * 0.62)
            _fit_w(d_m, 2.58)
            cards.add(VGroup(box, n_m, t_m, e_m, d_m))
        cards.arrange(RIGHT, buff=0.38).move_to(DOWN * 0.12)

        arrows = VGroup()
        for i in range(3):
            arrows.add(Arrow(
                cards[i].get_right() + RIGHT * 0.03,
                cards[i + 1].get_left() + LEFT * 0.03,
                color=C_GOLD, buff=0, stroke_width=2.6, tip_length=0.14,
            ))

        cap = _swap_caption(
            self,
            cap,
            r"这是整本微分几何通往「现代微分流形」的门户：先看 3D 重叠坐标片的实景，再一步步完成严格证明！",
        )
        self.play(FadeIn(road_title, shift=DOWN * 0.10), run_time=0.45)
        for i, c in enumerate(cards):
            if i == 0:
                self.play(FadeIn(c, shift=UP * 0.16), run_time=0.45)
            else:
                self.play(Create(arrows[i - 1]), FadeIn(c, shift=UP * 0.16), run_time=0.45)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 3: 参数变换交换图 + Proposition 1 陈述 + 为什么不能直接复合求导
# ===========================================================================
class Act3TransitionDefAndTrap(Scene):
    def construct(self):
        header = make_header(r"三、命题 1（参数变换定理）与常见误区")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self,
            None,
            r"先画出精确的集合与映射关系：重叠区 $W = \mathbf{x}(U) \cap \mathbf{y}(V)$ 在两张参数平面中各自拉回一个子集。",
        )

        # Top theorem statement card
        thm_in = VGroup(
            rich_zh(r"命题 1（参数变换定理 · Change of Parameters）", font_size=19, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $\mathbf{x}: U \to S$ 与 $\mathbf{y}: V \to S$ 是正则曲面 $S$ 的参数化，且 $W = \mathbf{x}(U)\cap\mathbf{y}(V) \neq \varnothing$。",
                font_size=16,
                color=WHITE,
            ),
            rich_zh(
                r"则参数变换 $h = \mathbf{x}^{-1}\circ\mathbf{y} : \mathbf{y}^{-1}(W) \to \mathbf{x}^{-1}(W)$ 是 $C^\infty$ 微分同胚（$h$ 与 $h^{-1}$ 均可微）。",
                font_size=16,
                color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        _fit_w(thm_in, 11.7)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.34, pad_y=0.18)
        thm_card.to_edge(UP, buff=0.86)
        self.play(FadeIn(thm_card, shift=DOWN * 0.12), run_time=0.85)

        # Left half: Commutative diagram (x in [-6.3, 0.2], y in [-2.6, 1.0])
        dc = np.array([-3.05, -0.78, 0.0])

        # Surface W at top of diagram
        s_ring = ParametricFunction(
            lambda t: dc + UP * 1.18 + np.array([1.55 * np.cos(t), 0.56 * np.sin(t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=2.0,
            fill_color=C_BLUE, fill_opacity=0.10,
        )
        w_oval = ParametricFunction(
            lambda t: dc + UP * 1.18 + np.array([0.74 * np.cos(t), 0.36 * np.sin(t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_GOLD, stroke_width=2.4,
            fill_color=C_GOLD, fill_opacity=0.28,
        )
        w_txt = MathTex(r"W \subset S", font_size=18, color=C_GOLD).move_to(w_oval.get_center() + UP * 0.08)
        p_d = Dot(dc + UP * 1.02, radius=0.055, color=WHITE)
        p_t = MathTex(r"p", font_size=16, color=WHITE).next_to(p_d, RIGHT, buff=0.05)

        # Left open set U with x^{-1}(W) inside
        u_outer = RoundedRectangle(
            corner_radius=0.18, width=2.35, height=1.50,
            fill_color=C_BLUE, fill_opacity=0.11, stroke_color=C_BLUE, stroke_width=1.7,
        ).move_to(dc + LEFT * 1.90 + DOWN * 0.86)
        u_sub = Circle(radius=0.50, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.24, stroke_width=2.0).move_to(
            u_outer.get_center() + RIGHT * 0.44 + UP * 0.12
        )
        u_lbl = MathTex(r"U", font_size=18, color=C_BLUE_LIGHT).move_to(u_outer.get_corner(DOWN + LEFT) + np.array([0.28, 0.24, 0]))
        xw_lbl = MathTex(r"\mathbf{x}^{-1}(W)", font_size=15, color=C_GOLD).move_to(u_sub.get_center() + UP * 0.14)
        q_d = Dot(u_sub.get_center() + DOWN * 0.14, radius=0.05, color=WHITE)
        q_t = MathTex(r"q", font_size=15, color=WHITE).next_to(q_d, LEFT, buff=0.04)

        # Right open set V with y^{-1}(W) inside
        v_outer = RoundedRectangle(
            corner_radius=0.18, width=2.35, height=1.50,
            fill_color=C_PURPLE, fill_opacity=0.11, stroke_color=C_PURPLE, stroke_width=1.7,
        ).move_to(dc + RIGHT * 1.90 + DOWN * 0.86)
        v_sub = Circle(radius=0.50, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.24, stroke_width=2.0).move_to(
            v_outer.get_center() + LEFT * 0.44 + UP * 0.12
        )
        v_lbl = MathTex(r"V", font_size=18, color=C_PURPLE).move_to(v_outer.get_corner(DOWN + RIGHT) + np.array([-0.28, 0.24, 0]))
        yw_lbl = MathTex(r"\mathbf{y}^{-1}(W)", font_size=15, color=C_GOLD).move_to(v_sub.get_center() + UP * 0.14)
        r_d = Dot(v_sub.get_center() + DOWN * 0.14, radius=0.05, color=WHITE)
        r_t = MathTex(r"r", font_size=15, color=WHITE).next_to(r_d, RIGHT, buff=0.04)

        ax = Arrow(u_sub.get_top(), w_oval.get_bottom() + LEFT * 0.36, color=C_BLUE_LIGHT, buff=0.08, stroke_width=2.6, tip_length=0.14)
        ay = Arrow(v_sub.get_top(), w_oval.get_bottom() + RIGHT * 0.36, color=C_PURPLE, buff=0.08, stroke_width=2.6, tip_length=0.14)
        ax_l = MathTex(r"\mathbf{x}", font_size=21, color=C_BLUE_LIGHT).next_to(ax, LEFT, buff=0.08)
        ay_l = MathTex(r"\mathbf{y}", font_size=21, color=C_PURPLE).next_to(ay, RIGHT, buff=0.08)

        # Curved bidirectional h and h^{-1}
        ah = CurvedArrow(
            v_sub.get_left() + UP * 0.08, u_sub.get_right() + UP * 0.08,
            angle=0.22, color=C_GOLD, stroke_width=2.8, tip_length=0.14,
        )
        ah_l = MathTex(r"h = \mathbf{x}^{-1}\circ\mathbf{y}", font_size=16, color=C_GOLD).next_to(ah, UP, buff=0.05)
        ah_inv = CurvedArrow(
            u_sub.get_right() + DOWN * 0.20, v_sub.get_left() + DOWN * 0.20,
            angle=0.22, color=C_TEAL, stroke_width=2.4, tip_length=0.13,
        )
        ah_inv_l = MathTex(r"h^{-1} = \mathbf{y}^{-1}\circ\mathbf{x}", font_size=15, color=C_TEAL).next_to(ah_inv, DOWN, buff=0.05)

        self.play(
            Create(s_ring), FadeIn(w_oval, w_txt, p_d, p_t),
            FadeIn(u_outer, u_sub, u_lbl, xw_lbl, q_d, q_t),
            FadeIn(v_outer, v_sub, v_lbl, yw_lbl, r_d, r_t),
            Create(ax), Create(ay), FadeIn(ax_l, ay_l),
            run_time=1.05,
        )
        self.play(Create(ah), FadeIn(ah_l), Create(ah_inv), FadeIn(ah_inv_l), run_time=0.85)

        # Animate moving a dot r -> p -> q vs directly r -> q via h!
        traveler = glowing_dot(r_d.get_center(), color=C_GOLD, radius=0.06)
        self.play(FadeIn(traveler), run_time=0.25)
        self.play(traveler.animate.move_to(p_d.get_center()), run_time=0.75, rate_func=smooth)
        self.play(traveler.animate.move_to(q_d.get_center()), run_time=0.75, rate_func=smooth)
        self.play(FadeOut(traveler), run_time=0.25)

        # Right half: Two stacked diagnostic cards (Trap + Topology lemma)
        trap_in = VGroup(
            rich_zh(r"注意 · 常见误区：能直接用复合求导吗？", font_size=18, color=C_RED, weight="BOLD"),
            MathTex(r"h = \mathbf{x}^{-1} \circ \mathbf{y} \quad \stackrel{\text{?}}{\Longrightarrow} \quad h \in C^\infty", font_size=21, color=C_RED),
            rich_zh(r"错！$\mathbf{y}$ 可微，但 $\mathbf{x}^{-1}: W \to \mathbb{R}^2$ 呢？", font_size=15, color=WHITE),
            rich_zh(r"$W \subset S \subset \mathbb{R}^3$ 是薄曲面片，不是 $\mathbb{R}^3$ 开集！", font_size=15, color=C_MUTED),
            rich_zh(r"多元微积分的导数只对欧氏开集有定义。", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(trap_in, 5.15)
        trap_bg = RoundedRectangle(
            corner_radius=0.16, width=5.72, height=trap_in.height + 0.34,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.5,
        ).move_to(RIGHT * 3.55 + UP * 0.08)
        trap_in.move_to(trap_bg.get_left() + RIGHT * (0.28 + trap_in.width / 2.0))
        trap_card = VGroup(trap_bg, trap_in)

        # Cross out the naive arrow
        cap = _swap_caption(
            self,
            cap,
            r"初学者最容易掉进的陷阱：$\mathbf{x}^{-1}$ 定义在弯曲的薄片 $W$ 上而非 $\mathbb{R}^3$ 开集，此时甚至还没定义「$\mathbf{x}^{-1}$ 可微」！",
        )
        self.play(FadeIn(trap_card, shift=LEFT * 0.14), run_time=0.85)
        self.wait(1.3)

        # Step 0 topology card (what we DO know from Definition of regular surface)
        topo_in = VGroup(
            rich_zh(r"$\checkmark$ 先导事实：由同胚条件已知", font_size=18, color=C_GREEN, weight="BOLD"),
            rich_zh(r"1. $\mathbf{x}(U), \mathbf{y}(V)$ 在 $S$ 中开 $\Rightarrow W$ 在 $S$ 中开；", font_size=15, color=WHITE),
            rich_zh(r"2. $\mathbf{x}, \mathbf{y}$ 连续 $\Rightarrow \mathbf{x}^{-1}(W), \mathbf{y}^{-1}(W)$ 在 $\mathbb{R}^2$ 中开；", font_size=15, color=WHITE),
            rich_zh(r"3. $\mathbf{x}^{-1}, \mathbf{y}$ 均连续 $\Rightarrow h$ 是双射同胚（连续且逆连续）！", font_size=15, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(topo_in, 5.15)
        topo_bg = RoundedRectangle(
            corner_radius=0.16, width=5.72, height=topo_in.height + 0.34,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GREEN, stroke_width=1.5,
        ).move_to(RIGHT * 3.55 + DOWN * 1.72)
        topo_in.move_to(topo_bg.get_left() + RIGHT * (0.28 + topo_in.width / 2.0))
        topo_card = VGroup(topo_bg, topo_in)

        cap = _swap_caption(
            self,
            cap,
            r"但我们已知 $h$ 是 $\mathbb{R}^2$ 两个开集之间的「同胚」。如何把 $\mathbf{x}^{-1}$ 延拓到 $\mathbb{R}^3$ 开集？把曲面沿 $z$ 轴加厚！",
        )
        self.play(FadeIn(topo_card, shift=LEFT * 0.14), run_time=0.85)
        self.play(Indicate(topo_in[0], color=C_GREEN, scale_factor=1.03), run_time=0.6)
        self.wait(1.8)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 5: Proposition 1 逐行严格证明（do Carmo 增维 F + 反函数定理 + h 连续性）
# ===========================================================================
class Act5Prop1RigorousProof(Scene):
    def construct(self):
        header = make_header(r"五、命题 1 严格证明：增维映射 $F$ 与反函数定理")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self,
            None,
            r"刚才在 3D 中看到了把曲面片沿 $z$ 轴加厚成壳层的几何直觉；现在逐行写出 do Carmo 原书的严格证明！",
        )

        # Left side: 2D schematic cross-section of thickening F(u,v,t) & multi-sheet leaf trap!
        left_box = RoundedRectangle(
            corner_radius=0.16, width=4.62, height=5.34,
            fill_color=C_PANEL_BG, fill_opacity=0.82, stroke_color=C_PANEL_BORDER, stroke_width=1.4,
        ).move_to(LEFT * 4.25 + DOWN * 0.04)
        lt = zh("证明几何图解（纵剖面）", font_size=17, color=C_BLUE_LIGHT, weight="BOLD").move_to(
            left_box.get_top() + DOWN * 0.30
        )

        # Top diagram inside left_box: Thickened slab F(U x (-eps, eps)) and open ball N
        c1 = left_box.get_center() + UP * 0.92
        slab_top = ParametricFunction(
            lambda s: c1 + np.array([s, 0.24 * np.sin(1.2 * s) + 0.56, 0]),
            t_range=[-1.75, 1.75], color=C_TEAL, stroke_width=1.4, stroke_opacity=0.7,
        )
        slab_bot = ParametricFunction(
            lambda s: c1 + np.array([s, 0.24 * np.sin(1.2 * s) - 0.56, 0]),
            t_range=[-1.75, 1.75], color=C_TEAL, stroke_width=1.4, stroke_opacity=0.7,
        )
        slab_pts = (
            [c1 + np.array([s, 0.24 * np.sin(1.2 * s) + 0.56, 0]) for s in np.linspace(-1.75, 1.75, 30)]
            + [c1 + np.array([s, 0.24 * np.sin(1.2 * s) - 0.56, 0]) for s in np.linspace(1.75, -1.75, 30)]
        )
        slab_fill = Polygon(*slab_pts, color=C_TEAL, fill_color=C_TEAL, fill_opacity=0.14, stroke_width=0)
        surf_curve = ParametricFunction(
            lambda s: c1 + np.array([s, 0.24 * np.sin(1.2 * s), 0]),
            t_range=[-1.75, 1.75], color=C_BLUE_LIGHT, stroke_width=3.2,
        )
        y_arc = ParametricFunction(
            lambda s: c1 + np.array([s, 0.24 * np.sin(1.2 * s), 0]),
            t_range=[-0.62, 0.62], color=C_PURPLE, stroke_width=5.2,
        )
        t_arrows = VGroup(
            Arrow(c1 + np.array([-1.25, 0.24 * np.sin(-1.5), 0]), c1 + np.array([-1.25, 0.24 * np.sin(-1.5) + 0.52, 0]),
                  color=C_TEAL, buff=0.02, stroke_width=2.0, tip_length=0.11),
            Arrow(c1 + np.array([1.25, 0.24 * np.sin(1.5), 0]), c1 + np.array([1.25, 0.24 * np.sin(1.5) + 0.52, 0]),
                  color=C_TEAL, buff=0.02, stroke_width=2.0, tip_length=0.11),
        )
        t_lbl = MathTex(r"+t\mathbf{e}_3", font_size=16, color=C_TEAL).next_to(t_arrows[1], RIGHT, buff=0.04)
        n_ball = Circle(radius=0.72, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.13, stroke_width=2.0).move_to(c1)
        n_lbl = MathTex(r"N \subset \mathbb{R}^3", font_size=15, color=C_GOLD).move_to(c1 + np.array([0.85, 0.52, 0]))
        p_pt = Dot(c1, radius=0.06, color=C_GOLD)
        p_lb = MathTex(r"p", font_size=16, color=C_GOLD).next_to(p_pt, DOWN, buff=0.06)
        yc_txt = MathTex(r"\mathbf{y}(C)", font_size=15, color=C_PURPLE).move_to(c1 + np.array([-0.28, 0.30, 0]))
        yc_bg = BackgroundRectangle(yc_txt, color=C_PANEL_BG, fill_opacity=0.82, buff=0.035)
        yc_lb = VGroup(yc_bg, yc_txt)
        xu_lb = MathTex(r"\mathbf{x}(U)\;(t=0)", font_size=14, color=C_BLUE_LIGHT).move_to(c1 + np.array([0.85, -0.78, 0]))

        # Bottom diagram inside left_box: Why continuity of h is essential! (Extra sheet passing through N)
        sep_l = DashedLine(left_box.get_left() + RIGHT * 0.25 + DOWN * 0.44, left_box.get_right() + LEFT * 0.25 + DOWN * 0.44,
                           color=C_PANEL_BORDER, stroke_width=1.2)
        c2 = left_box.get_center() + DOWN * 1.48
        w_ttl = rich_zh(r"为什么必须用 $h$ 连续？", font_size=15, color=C_RED, weight="BOLD").move_to(c2 + UP * 0.78)
        f_dom = RoundedRectangle(corner_radius=0.10, width=1.48, height=0.92, fill_color=C_BLUE, fill_opacity=0.12, stroke_color=C_BLUE, stroke_width=1.5).move_to(c2 + LEFT * 1.18 + DOWN * 0.10)
        m_sub = RoundedRectangle(corner_radius=0.08, width=0.82, height=0.52, fill_color=C_GOLD, fill_opacity=0.22, stroke_color=C_GOLD, stroke_width=1.8).move_to(f_dom.get_center() + LEFT * 0.14)
        m_lbl = MathTex(r"M", font_size=15, color=C_GOLD).move_to(m_sub)
        q_bad = Dot(f_dom.get_center() + RIGHT * 0.50 + UP * 0.12, radius=0.048, color=C_RED)
        q_bad_l = MathTex(r"\notin M", font_size=14, color="#FF8E8E").next_to(q_bad, DOWN, buff=0.04)

        n2 = Circle(radius=0.48, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.12, stroke_width=1.6).move_to(c2 + RIGHT * 1.22 + DOWN * 0.10)
        n2_l = MathTex(r"N", font_size=14, color=C_GOLD).next_to(n2, UP, buff=0.04)
        s_main = Line(n2.get_left() + LEFT * 0.18, n2.get_right() + RIGHT * 0.18, color=C_BLUE_LIGHT, stroke_width=2.6)
        s_ghost = ParametricFunction(
            lambda s: n2.get_center() + np.array([s, 0.24 - 0.18 * s**2, 0]),
            t_range=[-0.55, 0.55], color=C_RED, stroke_width=2.0,
        )
        ghost_dot = Dot(n2.get_center() + UP * 0.24, radius=0.048, color=C_RED)
        f_inv_a = Arrow(n2.get_left(), f_dom.get_right(), color=C_TEAL, buff=0.08, stroke_width=2.2, tip_length=0.12)
        f_inv_l = MathTex(r"F^{-1}", font_size=14, color=C_TEAL).next_to(f_inv_a, UP, buff=0.04)
        w_note = rich_zh(r"$h(C)\times\{0\} \subset M$ 排除远处叶片！", font_size=14, color="#CBD5E1").move_to(c2 + DOWN * 0.84)
        _fit_w(w_note, 4.2)

        self.play(FadeIn(left_box, lt), Create(surf_curve), FadeIn(p_pt, p_lb, xu_lb), run_time=0.8)

        # Right side: 6 sequential rigorous proof step cards (clean, spacious, x in [-1.55, 6.62])
        rx = 2.52
        rw = 8.15

        def _step_row(badge_s: str, content: VGroup, col: str, y_pos: float, h_box: float) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.12, width=rw, height=h_box,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.45,
            ).move_to(np.array([rx, y_pos, 0.0]))
            bdg = RoundedRectangle(
                corner_radius=0.07, width=0.52, height=0.34,
                fill_color=col, fill_opacity=0.22, stroke_color=col, stroke_width=1.2,
            ).move_to(box.get_left() + RIGHT * 0.42)
            bt = MathTex(badge_s, font_size=16, color=col).move_to(bdg)
            _fit_box(content, rw - 1.08, h_box - 0.14)
            content.next_to(bdg, RIGHT, buff=0.20)
            return VGroup(box, bdg, bt, content)

        # Step 1
        s1_c = rich_zh(
            r"任取 $r \in \mathbf{y}^{-1}(W)$，令 $q = h(r) = (u_0, v_0)$，则 $\mathbf{x}(q) = \mathbf{y}(r) = p$。"
            + "\n"
            + r"因 $\mathbf{x}$ 正则（$d\mathbf{x}_q$ 秩为 $2$），不妨设 $\dfrac{\partial(x,y)}{\partial(u,v)}(q) \neq 0$。",
            font_size=14, color=WHITE, aligned_edge=LEFT,
        )
        r1 = _step_row("1", s1_c, C_BLUE_LIGHT, 2.26, 0.80)

        # Step 2
        s2_c = VGroup(
            rich_zh(r"增维延拓：定义 $F: U \times \mathbb{R} \to \mathbb{R}^3$，使 $F(u,v,0) = \mathbf{x}(u,v)$：", font_size=14, color=WHITE),
            MathTex(r"F(u, v, t) = \bigl(x(u,v),\; y(u,v),\; z(u,v) + t\bigr) \in C^\infty", font_size=20, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        r2 = _step_row("2", s2_c, C_TEAL, 1.38, 0.76)

        # Step 3
        s3_c = MathTex(
            r"dF_{(q,0)} = \begin{pmatrix} x_u & x_v & 0 \\ y_u & y_v & 0 \\ z_u & z_v & 1 \end{pmatrix},"
            r"\quad \det dF_{(q,0)} = 1 \cdot \frac{\partial(x,y)}{\partial(u,v)}(q) \neq 0",
            font_size=21, color=C_GOLD,
        )
        r3 = _step_row("3", s3_c, C_GOLD, 0.36, 1.04)

        # Step 4
        s4_c = rich_zh(
            r"由 $\mathbb{R}^3$ 反函数定理：存在 $(q,0)$ 的开邻域 $M \subset U\times\mathbb{R}$ 与 $p$ 的开邻域"
            + "\n"
            + r"$N \subset \mathbb{R}^3$，使 $F|_M : M \to N$ 为微分同胚（$F^{-1} \in C^\infty$）。",
            font_size=14, color=WHITE, aligned_edge=LEFT,
        )
        r4 = _step_row("4", s4_c, C_BLUE_LIGHT, -0.63, 0.74)

        # Step 5
        s5_c = rich_zh(
            r"由 $\mathbf{y}$ 与 $h$ 均连续，取开邻域 $C \ni r$ 使 $\mathbf{y}(C)\subset N$ 且 $h(C)\times\{0\}\subset M$。"
            + "\n"
            + r"对 $s \in C$，$F(h(s),0)=\mathbf{x}(h(s))=\mathbf{y}(s) \implies F^{-1}(\mathbf{y}(s))=(h(s),0)$。",
            font_size=14, color=WHITE, aligned_edge=LEFT,
        )
        r5 = _step_row("5", s5_c, C_PURPLE, -1.48, 0.74)

        # Step 6
        s6_c = VGroup(
            rich_zh(
                r"$h|_C = \pi \circ F^{-1} \circ \mathbf{y}|_C \in C^\infty$，其中 $\pi(u,v,t)=(u,v)$（三者皆 $C^\infty$）",
                font_size=15, color=C_GREEN,
            ),
            rich_zh(r"由 $r$ 任意得 $h \in C^\infty$；对称交换 $\mathbf{x}, \mathbf{y}$ 得 $h^{-1} \in C^\infty$，且 $\det(dh)\neq 0$。$\blacksquare$", font_size=14, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        r6 = _step_row("6", s6_c, C_GREEN, -2.38, 0.86)

        # Reveal step-by-step synced with left geometric cross-section!
        self.play(FadeIn(r1, shift=LEFT * 0.12), run_time=0.75)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"第 2 步是神来之笔：加上垂直平移参数 $t$，把 2D 曲面片 $\mathbf{x}(U)$ 延拓为 3D 开集上的光滑映射 $F(u,v,t)$！",
        )
        self.play(
            FadeIn(r2, shift=LEFT * 0.12),
            FadeIn(slab_fill), Create(slab_top), Create(slab_bot),
            Create(t_arrows), FadeIn(t_lbl),
            run_time=0.95,
        )
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"第 3 步按第 3 列展开 $3\times 3$ 行列式：末尾 $(0,0,1)^T$ 让它精确等于非零的 $2\times 2$ 子式 $\frac{\partial(x,y)}{\partial(u,v)}(q)$！",
        )
        self.play(FadeIn(r3, shift=LEFT * 0.12), run_time=0.85)
        self.play(Indicate(r3[3], color=C_GOLD, scale_factor=1.03), run_time=0.6)
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"第 4 步：现在可以合法召唤 $\mathbb{R}^3$ 反函数定理！在三维开球 $N$ 上拿到真正光滑的局部逆 $F^{-1}$！",
        )
        self.play(FadeIn(r4, shift=LEFT * 0.12), Create(n_ball), FadeIn(n_lbl), run_time=0.85)
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"第 5 步（极易漏掉的严谨细节！）：必须用 $h$ 连续保证 $h(C)\times\{0\}\subset M$，防止 $F^{-1}$ 误把另一叶片拉错位置！",
        )
        self.play(
            FadeIn(r5, shift=LEFT * 0.12),
            Create(y_arc), FadeIn(yc_lb),
            Create(sep_l),
            FadeIn(w_ttl, f_dom, m_sub, m_lbl, q_bad, q_bad_l, n2, n2_l, s_main, ghost_dot, f_inv_l, w_note),
            Create(s_ghost), Create(f_inv_a),
            run_time=1.15,
        )
        self.wait(1.3)

        cap = _swap_caption(
            self, cap,
            r"第 6 步：$h|_C = \pi \circ F^{-1} \circ \mathbf{y}|_C$ 是三个欧氏光滑映射的复合！对称地 $h^{-1}$ 也光滑，证毕！",
        )
        self.play(FadeIn(r6, shift=LEFT * 0.12), run_time=0.9)
        self.play(Indicate(r6[3], color=C_GOLD, scale_factor=1.02), run_time=0.65)
        self.wait(1.2)

        # Brief chain rule highlight popup caption
        cap = _swap_caption(
            self, cap,
            r"推论：由链式法则 $d(h^{-1})_q \circ dh_r = I_2 \implies \det(dh_r) = \frac{\partial(u,v)}{\partial(\xi,\eta)}(r) \neq 0$，坐标网格永不压扁！",
        )
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 7: 球极投影单位圆反演 2D 变形 + 逐行 Jacobian 验算 + 退化反例 (ξ³, η, 0)
# ===========================================================================
class Act7InversionCalcAndCounterex(Scene):
    def construct(self):
        header = make_header(r"七、经典算例：圆反演 $h(\xi,\eta)$ 与退化反例")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"让我们把刚才 3D 双球极投影的几何现象写成精确代数公式，并实时观看单位圆反演如何把直线网格变成圆族！",
        )

        # ---- PART A: Stereographic inversion deformation + exact Jacobian ----
        panel_l = RoundedRectangle(
            corner_radius=0.16, width=5.35, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.85 + DOWN * 0.04)
        pl_ttl = rich_zh(r"动态演示：$\mathrm{id} \longrightarrow h(\xi,\eta)=\dfrac{(\xi,\eta)}{\xi^2+\eta^2}$", font_size=15, color=C_BLUE_LIGHT, weight="BOLD").move_to(
            panel_l.get_top() + DOWN * 0.32
        )
        _fit_w(pl_ttl, 4.95)

        org = panel_l.get_center() + DOWN * 0.14
        sc = 0.68  # 1 math unit = 0.68 scene units so (2+0.4, 0) = 2.4 stays cleanly inside panel!
        ax_h = Line(org + LEFT * 2.25, org + RIGHT * 2.25, color=AXIS_COLOR, stroke_width=1.2)
        ax_v = Line(org + DOWN * 1.98, org + UP * 1.98, color=AXIS_COLOR, stroke_width=1.2)
        unit_c = Circle(radius=sc, color=C_GOLD, stroke_width=2.6).move_to(org)
        unit_txt = MathTex(r"r=1", font_size=15, color=C_GOLD).move_to(org + np.array([-sc * 0.82 - 0.18, sc * 0.82 + 0.14, 0]))
        unit_bg = BackgroundRectangle(unit_txt, color=C_PANEL_BG, fill_opacity=0.88, buff=0.04)
        unit_lbl = VGroup(unit_bg, unit_txt)
        hole = Dot(org, radius=0.055, color=BG_COLOR, stroke_color=C_RED, stroke_width=2.0)

        t_trk = ValueTracker(0.0)

        def _inv_pt(xi: float, eta: float, alpha: float) -> np.ndarray:
            r2 = max(xi * xi + eta * eta, 0.16)
            ux = float(np.clip((1.0 - alpha) * xi + alpha * (xi / r2), -2.55, 2.55))
            uy = float(np.clip((1.0 - alpha) * eta + alpha * (eta / r2), -2.25, 2.25))
            return org + np.array([ux * sc, uy * sc, 0.0])

        def _build_inv_grid() -> VGroup:
            a = t_trk.get_value()
            g = VGroup()
            vals = [-1.45, -0.95, -0.58, 0.58, 0.95, 1.45]
            for c0 in vals:
                g.add(ParametricFunction(
                    lambda s, cc=c0, aa=a: _inv_pt(cc, s, aa),
                    t_range=[-1.95, 1.95], dt=0.08,
                    color=C_BLUE_LIGHT if c0 > 0 else C_TEAL, stroke_width=1.9, stroke_opacity=0.82,
                ))
                g.add(ParametricFunction(
                    lambda s, cc=c0, aa=a: _inv_pt(s, cc, aa),
                    t_range=[-1.95, 1.95], dt=0.08,
                    color=C_PURPLE if c0 > 0 else C_GREEN, stroke_width=1.9, stroke_opacity=0.82,
                ))
            # Track clean sample point (2, 0) -> (1/2, 0) with bold oriented red/green frame (Δ=0.52)
            xi0, eta0 = 2.0, 0.0
            d_sz = 0.52
            p_src = org + np.array([xi0 * sc, eta0 * sc, 0.0])
            p_now = _inv_pt(xi0, eta0, a)
            p_rx = _inv_pt(xi0 + d_sz, eta0, a)
            p_gy = _inv_pt(xi0, eta0 + d_sz, a)
            p_xy = _inv_pt(xi0 + d_sz, eta0 + d_sz, a)
            # Bold source square at (2,0) with opaque red/green sides
            s_rx = org + np.array([(xi0 + d_sz) * sc, eta0 * sc, 0.0])
            s_gy = org + np.array([xi0 * sc, (eta0 + d_sz) * sc, 0.0])
            s_xy = org + np.array([(xi0 + d_sz) * sc, (eta0 + d_sz) * sc, 0.0])
            g.add(Polygon(p_src, s_rx, s_xy, s_gy, fill_color=C_PURPLE, fill_opacity=0.28, stroke_color=C_PURPLE, stroke_width=1.4))
            g.add(Line(p_src, s_rx, color=C_RED, stroke_width=3.6, stroke_opacity=0.95))
            g.add(Line(p_src, s_gy, color=C_GREEN, stroke_width=3.6, stroke_opacity=0.95))
            g.add(DashedLine(p_src, p_now, color=C_GOLD, stroke_width=1.5, stroke_opacity=0.70))
            g.add(Dot(p_src, radius=0.048, color=C_PURPLE))
            # Morphing image square drawn ABOVE tiny dot so flipped red edge is never buried!
            g.add(Dot(p_now, radius=0.036, color=C_GOLD))
            g.add(Polygon(p_now, p_rx, p_xy, p_gy, fill_color=C_GOLD, fill_opacity=0.52, stroke_color=C_GOLD, stroke_width=1.6))
            g.add(Line(p_now, p_rx, color=C_RED, stroke_width=3.8))
            g.add(Line(p_now, p_gy, color=C_GREEN, stroke_width=3.8))
            return g

        dyn_grid = always_redraw(_build_inv_grid)

        src_tag = MathTex(r"(2,0)", font_size=14, color=C_PURPLE).move_to(org + np.array([2.0 * sc, -0.32, 0]))
        src_tag.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.035)
        src_tag.set_z_index(12)
        img_tag = MathTex(r"(\tfrac{1}{2},0)", font_size=13.5, color=C_GOLD).move_to(org + np.array([0.82, -1.22, 0]))
        img_tag.add_background_rectangle(color=C_PANEL_BG, opacity=0.94, buff=0.035)
        img_tag.set_z_index(14)
        img_ldr = DashedLine(org + np.array([0.5 * sc, -0.05, 0]), img_tag.get_top(), color=C_GOLD, stroke_width=1.4).set_z_index(13)

        # Magnified 4× inset box in upper-right quiet space showing the flipped red (-1/4 left) & green (+1/4 up) frame at (1/2,0)!
        ins_c = panel_l.get_top() + DOWN * 1.18 + RIGHT * 1.62
        ins_box = RoundedRectangle(corner_radius=0.10, width=1.68, height=1.24, fill_color="#0F172A", fill_opacity=0.95, stroke_color=C_GOLD, stroke_width=1.4).move_to(ins_c)
        ins_ttl = rich_zh(r"$(\tfrac{1}{2},0)$ 放大 $4\times$", font_size=10.5, color=C_GOLD, weight="BOLD").move_to(ins_box.get_top() + DOWN * 0.17)
        io = ins_c + RIGHT * 0.24 + DOWN * 0.34
        is_sq = Polygon(io, io + LEFT * 0.52, io + LEFT * 0.52 + UP * 0.52, io + UP * 0.52, fill_color=C_GOLD, fill_opacity=0.32, stroke_color=C_GOLD, stroke_width=1.2)
        ia_r = Arrow(io, io + LEFT * 0.56, buff=0, color=C_RED, stroke_width=3.2, tip_length=0.10)
        ia_g = Arrow(io, io + UP * 0.56, buff=0, color=C_GREEN, stroke_width=3.2, tip_length=0.10)
        il_r = MathTex(r"-\tfrac{1}{4}", font_size=11, color=C_RED).next_to(ia_r, DOWN, buff=0.03)
        il_g = MathTex(r"+\tfrac{1}{4}", font_size=11, color=C_GREEN).next_to(ia_g, RIGHT, buff=0.03)
        ins_ldr = DashedLine(org + np.array([0.5 * sc, 0.08, 0]), ins_box.get_corner(DOWN + LEFT) + RIGHT * 0.15, color=C_RED, stroke_width=1.4)
        flip_tag = VGroup(ins_ldr, ins_box, ins_ttl, is_sq, ia_r, ia_g, il_r, il_g, Dot(io, radius=0.035, color=C_GOLD)).set_z_index(15)
        img_tag = VGroup(img_ldr, img_tag).set_z_index(14)

        pl_note = rich_zh(r"$(2,0)\mapsto(\tfrac{1}{2},0)$：边长缩 $\tfrac{1}{4}$、红边反向、面积缩 $\tfrac{1}{16}$", font_size=12, color=C_GOLD).move_to(
            panel_l.get_bottom() + UP * 0.24
        )
        _fit_w(pl_note, 5.05)

        # Right column: exact derivation card
        c_title = rich_zh(r"球面 $S^2$ 双球极投影的参数变换推导", font_size=18, color=C_GOLD, weight="BOLD")
        eq1 = MathTex(
            r"\mathbf{x}(u,v)=\frac{(2u,\,2v,\,u^2+v^2-1)}{u^2+v^2+1},\quad"
            r"\mathbf{x}^{-1}(x,y,z)=\left(\frac{x}{1-z},\,\frac{y}{1-z}\right)",
            font_size=18, color=C_BLUE_LIGHT,
        )
        eq2 = MathTex(
            r"\mathbf{y}(\xi,\eta)=\frac{(2\xi,\,2\eta,\,1-\xi^2-\eta^2)}{\xi^2+\eta^2+1},"
            r"\quad 1 - z = \frac{2(\xi^2+\eta^2)}{\xi^2+\eta^2+1}",
            font_size=18, color=C_PURPLE,
        )
        eq3 = MathTex(
            r"h(\xi,\eta) = \mathbf{x}^{-1}\!\bigl(\mathbf{y}(\xi,\eta)\bigr) = "
            r"\left(\frac{\xi}{\xi^2+\eta^2},\;\frac{\eta}{\xi^2+\eta^2}\right) = \frac{1}{\bar{\zeta}}",
            font_size=21, color=C_GOLD,
        )
        eq4_t = rich_zh(r"计算 Jacobian 矩阵（令 $\rho^2 = \xi^2 + \eta^2 > 0$）：", font_size=14, color=C_MUTED)
        eq4 = MathTex(
            r"dh = \frac{1}{\rho^4}\begin{pmatrix} \eta^2-\xi^2 & -2\xi\eta \\ -2\xi\eta & \xi^2-\eta^2 \end{pmatrix}",
            font_size=20, color=WHITE,
        )
        eq5 = MathTex(
            r"\det(dh) = \frac{-(\xi^2-\eta^2)^2 - 4\xi^2\eta^2}{\rho^8} = -\frac{(\xi^2+\eta^2)^2}{\rho^8} = -\frac{1}{\rho^4} < 0",
            font_size=20, color=C_GREEN,
        )
        eq6 = VGroup(
            rich_zh(r"代入左图紫点 $(\xi,\eta)=(2,0)$（$\rho^2=4,\,\rho^4=16$）：", font_size=13, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"(2,0)\xrightarrow{\mathbf{y}}\bigl(\tfrac{4}{5},0,-\tfrac{3}{5}\bigr)\xrightarrow{\mathbf{x}^{-1}}\bigl(\tfrac{1}{2},0\bigr),\quad "
                r"dh(2,0)=\begin{pmatrix}-\tfrac{1}{4} & 0\\ 0 & \tfrac{1}{4}\end{pmatrix}",
                font_size=16, color=C_GOLD,
            ),
            rich_zh(r"• 红边乘 $-\tfrac{1}{4}$（朝左翻转！）、绿边乘 $+\tfrac{1}{4}$，$\det=-\tfrac{1}{16}<0$（反定向）", font_size=12, color=C_TEAL),
            rich_zh(r"• 再验 $(1,1)\mapsto(\tfrac{1}{2},\tfrac{1}{2})$：$dh=\begin{pmatrix}0&-1/2\\-1/2&0\end{pmatrix},\;\det=-\tfrac{1}{4}$", font_size=12, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        der_rows = [c_title, eq1, eq2, eq3, eq4_t, eq4, eq5, eq6]
        for row in der_rows:
            _fit_w(row, 6.75)
        der_grp = VGroup(*der_rows).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        if der_grp.height > 4.72:
            der_grp.scale_to_fit_height(4.72)
        der_card_box = RoundedRectangle(
            corner_radius=0.16, width=7.25, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.5,
        ).move_to(RIGHT * 2.90 + DOWN * 0.04)
        der_grp.move_to(der_card_box.get_center())

        self.play(
            FadeIn(panel_l, pl_ttl, ax_h, ax_v, dyn_grid, unit_c, unit_lbl, hole, src_tag, pl_note),
            FadeIn(der_card_box, c_title),
            run_time=0.85,
        )
        self.bring_to_front(unit_c, unit_lbl, hole, src_tag)
        self.play(FadeIn(eq1, shift=UP * 0.08), run_time=0.65)
        self.play(FadeIn(eq2, shift=UP * 0.08), run_time=0.65)
        self.play(FadeIn(eq3, shift=UP * 0.08), run_time=0.75)

        cap = _swap_caption(
            self, cap,
            r"盯住 $(2,0)$ 处带红/绿边的小方格！经圆反演后它落到 $(\tfrac{1}{2},0)$，边长缩成 $\tfrac{1}{4}$，而且红边反向朝左！",
        )
        self.play(t_trk.animate.set_value(1.0), run_time=2.8, rate_func=smooth)
        self.play(FadeIn(img_tag, flip_tag), run_time=0.45)
        self.bring_to_front(img_tag, flip_tag)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"代入算出 $dh(2,0)=\mathrm{diag}(-\tfrac{1}{4},+\tfrac{1}{4})$：负号正好对应左图红边反向，$\det=-\tfrac{1}{16}$ 就是面积缩 $16$ 倍并反定向！",
        )
        self.play(FadeIn(eq4_t, eq4, shift=UP * 0.08), run_time=0.75)
        self.play(FadeIn(eq5, shift=UP * 0.08), run_time=0.75)
        self.play(FadeIn(eq6, shift=UP * 0.08), run_time=0.85)
        self.play(Indicate(eq6[1], color=C_GOLD, scale_factor=1.03), Indicate(ia_r, color=C_RED, scale_factor=1.18), run_time=0.7)
        self.wait(2.4)

        # ---- PART B: Non-regular counterexample y(ξ, η) = (ξ³, η, 0) ----
        part_a = VGroup(panel_l, pl_ttl, ax_h, ax_v, unit_c, unit_lbl, dyn_grid, hole, src_tag, img_tag, flip_tag, pl_note, der_card_box, der_grp)
        self.play(FadeOut(part_a), run_time=0.5)

        ce_banner_in = rich_zh(
            r"反例警示：若去掉「正则性」（允许 $d\mathbf{y}$ 退化），命题 1 与可微性相容性瞬间崩塌！",
            font_size=19, color=C_RED, weight="BOLD",
        )
        _fit_w(ce_banner_in, 11.8)
        ce_banner = make_info_card(ce_banner_in, border_color=C_RED, pad_x=0.35, pad_y=0.14).to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self, cap,
            r"在平面 $S = \{z=0\}$ 上取 $\mathbf{x}(u,v)=(u,v,0)$ 与退化映射 $\mathbf{y}(\xi,\eta)=(\xi^3,\eta,0)$：它光滑且是同胚，却在 $\xi=0$ 失去正则性！",
        )
        self.play(FadeIn(ce_banner, shift=DOWN * 0.1), run_time=0.6)

        # Left card: h(ξ)=ξ³ (smooth) vs h⁻¹(u)=u^{1/3} (vertical tangent!)
        g_box = RoundedRectangle(
            corner_radius=0.16, width=6.15, height=4.18,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.5,
        ).move_to(LEFT * 3.30 + DOWN * 0.56)

        # Sub-plot 1: u = ξ³
        o1 = g_box.get_center() + LEFT * 1.48 + DOWN * 0.10
        a1x = Arrow(o1 + LEFT * 1.18, o1 + RIGHT * 1.24, color=AXIS_COLOR, buff=0, stroke_width=1.5, tip_length=0.11)
        a1y = Arrow(o1 + DOWN * 1.18, o1 + UP * 1.24, color=AXIS_COLOR, buff=0, stroke_width=1.5, tip_length=0.11)
        a1xl = MathTex(r"\xi", font_size=14, color=C_MUTED).next_to(a1x, RIGHT, buff=0.03)
        a1yl = MathTex(r"u", font_size=14, color=C_MUTED).next_to(a1y, UP, buff=0.03)
        c_cube = ParametricFunction(
            lambda s: o1 + np.array([s * 0.96, (s ** 3) * 0.96, 0]),
            t_range=[-1.03, 1.03], color=C_BLUE_LIGHT, stroke_width=3.2,
        )
        tan1 = Line(o1 + LEFT * 0.65, o1 + RIGHT * 0.65, color=C_GOLD, stroke_width=2.2)
        t1_hd = MathTex(r"u = \xi^3 \; (C^\infty)", font_size=18, color=C_BLUE_LIGHT).move_to(o1 + UP * 1.56)
        t1_ft = rich_zh(r"$h'(0) = 0$（水平压扁）", font_size=13, color=C_GOLD).move_to(o1 + DOWN * 1.50)

        # Sub-plot 2: ξ = u^{1/3}
        o2 = g_box.get_center() + RIGHT * 1.48 + DOWN * 0.10
        a2x = Arrow(o2 + LEFT * 1.18, o2 + RIGHT * 1.24, color=AXIS_COLOR, buff=0, stroke_width=1.5, tip_length=0.11)
        a2y = Arrow(o2 + DOWN * 1.18, o2 + UP * 1.24, color=AXIS_COLOR, buff=0, stroke_width=1.5, tip_length=0.11)
        a2xl = MathTex(r"u", font_size=14, color=C_MUTED).next_to(a2x, RIGHT, buff=0.03)
        a2yl = MathTex(r"\xi", font_size=14, color=C_MUTED).next_to(a2y, UP, buff=0.03)
        c_cbrt = ParametricFunction(
            lambda s: o2 + np.array([(s ** 3) * 0.96, s * 0.96, 0]),
            t_range=[-1.03, 1.03], color=C_RED, stroke_width=3.2,
        )
        tan2 = DashedLine(o2 + DOWN * 0.85, o2 + UP * 0.85, color=C_RED, stroke_width=2.4)
        o2_dot = glowing_dot(o2, color=C_RED, radius=0.06)
        t2_hd = MathTex(r"\xi = u^{1/3} \; (\notin C^1!)", font_size=18, color=C_RED).move_to(o2 + UP * 1.56)
        t2_ft = rich_zh(r"$u=0.001\Rightarrow \frac{u^{1/3}}{u}=\frac{0.1}{0.001}=100\to\infty$", font_size=11, color=C_RED).move_to(o2 + DOWN * 1.50)

        mid_sep = DashedLine(g_box.get_top() + DOWN * 0.35, g_box.get_bottom() + UP * 0.35, color=C_PANEL_BORDER, stroke_width=1.2)

        # Right card: Disaster for test function g(x,y,0) = x^{1/3}
        r_in = VGroup(
            rich_zh(r"在 $S = \{z=0\}$ 上比较两张坐标片：", font_size=17, color=C_GOLD, weight="BOLD"),
            MathTex(r"\mathbf{x}(u,v) = (u,\,v,\,0), \qquad \mathbf{y}(\xi,\eta) = (\xi^3,\,\eta,\,0)", font_size=19, color=WHITE),
            rich_zh(r"• $\mathbf{y}$ 是 $C^\infty$ 且同胚，但在 $\xi=0$ 处 $\mathbf{y}_\xi = (0,0,0)$！", font_size=14, color=C_MUTED),
            MathTex(r"h(\xi,\eta)=(\xi^3,\eta)\in C^\infty,\quad h^{-1}(u,v)=(u^{1/3},v)\notin C^1", font_size=18, color=C_RED),
            Line(LEFT * 2.5, RIGHT * 2.5, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"取测试函数 $g(x,y,0) = x^{1/3}$：", font_size=16, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"• 用 $\mathbf{y}$ 看：$(g\circ\mathbf{y})(\xi,\eta) = (\xi^3)^{1/3} = \xi$  $\longrightarrow$ 居然 $C^\infty$！", font_size=15, color=C_GREEN),
            rich_zh(r"• 用 $\mathbf{x}$ 看：$(g\circ\mathbf{x})(u,v) = u^{1/3}$  $\longrightarrow$ 在 $u=0$ 不可微！", font_size=15, color=C_RED),
            rich_zh(r"结论：正则条件 $d\mathbf{x}_q$ 单射是坐标相容性的生命线！", font_size=15, color=C_GOLD, weight="BOLD"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_box(r_in, 5.72, 3.80)
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.18, height=4.18,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.5,
        ).move_to(RIGHT * 3.30 + DOWN * 0.56)
        r_in.move_to(r_box.get_center())

        self.play(
            FadeIn(g_box, mid_sep, a1x, a1y, a1xl, a1yl, t1_hd, t1_ft, a2x, a2y, a2xl, a2yl, t2_hd, t2_ft),
            Create(c_cube), Create(tan1),
            run_time=0.95,
        )
        self.play(Create(c_cbrt), Create(tan2), FadeIn(o2_dot), run_time=0.85)
        self.play(FadeIn(r_box, r_in, shift=LEFT * 0.12), run_time=0.95)
        self.play(Indicate(o2_dot, color=C_RED, scale_factor=1.35), run_time=0.55)

        cap = _swap_caption(
            self, cap,
            r"同一个函数 $g(x,y,0)=x^{1/3}$，在退化地图 $\mathbf{y}$ 下看似光滑，在标准地图 $\mathbf{x}$ 下却不可微——正则性缺一不可！",
        )
        self.wait(2.3)
        self.play(FadeOut(*self.mobjects), run_time=0.55)
