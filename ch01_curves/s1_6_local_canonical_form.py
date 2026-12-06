"""
do Carmo《曲线与曲面的微分几何》 §1-6 局部规范形式
(The Local Canonical Form)

Manim CE (Cairo CPU 2D) 幕（共 6 幕）：
- Act1CanonicalIntro:               开篇主标题 + 显微镜局部问题引入 + Frenet 局部坐标系归一化
- Act2TaylorDerivation:             完整三阶 Taylor 展开推导 + 局部规范形式框图 + 弧长守恒验算
- Act4ThreeProjections2D:           三大基本平面投影消参推导 (do Carmo Fig. 1-23) + 同步动点三图联动
- Act5GeometricCorollaries:         三大局部几何推论（挠率符号穿越、主法向凹侧、密切平面 3 阶接触证明）
- Act7ExamplesAndOsculatingCircle:  圆柱螺旋线数值逐项验算 + 变曲率 κ'(0)≠0 偏斜与椭圆密切圆穿切演示
- Act9CanonicalOutro:               全节 4 卡片总结 + §1-7 平面曲线整体性质预告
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
    NumberPlane,
    ORIGIN,
    ParametricFunction,
    Polygon,
    RIGHT,
    RoundedRectangle,
    Scene,
    SurroundingRectangle,
    UL,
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


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.35) -> VGroup:
    """Sequential caption swap to avoid overlapping text in mid-transition frames."""
    new_cap = make_caption(text)
    if current is not None:
        scene.play(FadeOut(current, shift=DOWN * 0.06), run_time=0.18)
    scene.play(FadeIn(new_cap, shift=UP * 0.08), run_time=run_time)
    return new_cap


def _fit_width(mob, max_w: float):
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    return mob


# ===========================================================================
# Act 1: 开篇 + 问题引入 + 用 Frenet 标架建立局部直角坐标系
# ===========================================================================
class Act1CanonicalIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.6)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-6 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("局部规范形式", font_size=60, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{The Local Canonical Form of a Space Curve}", font_size=30, color=C_MUTED)
        divider = Line(LEFT * 4.0, RIGHT * 4.0, color=C_BLUE, stroke_width=2.0)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.48)
        hook = rich_zh(
            r"把显微镜对准任意空间曲线的一点 $s=0$：在 Frenet 标架眼里，它究竟长什么样？",
            font_size=24,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.48)
        _fit_width(hook, 12.0)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.6,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.84,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.3)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.7)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.65)

        # --- Part B: Motivation & Rigid Normalization to Frenet Frame ---
        header = make_header("一、问题引入：用「几何显微镜」看曲线")
        self.play(FadeIn(header), run_time=0.4)

        cap = _swap_caption(
            self,
            None,
            r"在 §1-5 我们知道 $\kappa(s)$ 与 $\tau(s)$ 唯一决定曲线；现在把相机移到 $\alpha(0)$，用泰勒展开直接看清它的局部形状",
        )

        # Left visual: arbitrary curve in global (e1, e2, e3) frame with magnifier circle
        left_title = zh("全局坐标系（杂乱倾斜）", font_size=20, color=C_MUTED, weight="BOLD")
        left_box = RoundedRectangle(
            corner_radius=0.18, width=5.05, height=3.85,
            fill_color=C_PANEL_BG, fill_opacity=0.82, stroke_color=C_PANEL_BORDER, stroke_width=1.5,
        )
        left_title.next_to(left_box, UP, buff=0.14)
        left_panel = VGroup(left_box, left_title).move_to(LEFT * 3.72 + UP * 0.05)

        o_l = left_box.get_center() + LEFT * 1.75 + DOWN * 1.32
        gx = Arrow(o_l, o_l + RIGHT * 0.92, color=AXIS_COLOR, buff=0, stroke_width=2.5, tip_length=0.15)
        gy = Arrow(o_l, o_l + UP * 0.88, color=AXIS_COLOR, buff=0, stroke_width=2.5, tip_length=0.15)
        gx_lbl = MathTex(r"\mathbf{e}_1", font_size=19, color=C_MUTED).next_to(gx.get_end(), RIGHT, buff=0.06)
        gy_lbl = MathTex(r"\mathbf{e}_2", font_size=19, color=C_MUTED).next_to(gy.get_end(), LEFT, buff=0.07)

        def global_curve_fn(u: float) -> np.ndarray:
            cx, cy = left_box.get_center()[0] + 0.30, left_box.get_center()[1] + 0.22
            return np.array([
                cx + 1.35 * u - 0.16 * u**2,
                cy + 0.56 * u + 0.34 * u**2 - 0.14 * u**3,
                0.0,
            ])

        g_curve = ParametricFunction(global_curve_fn, t_range=[-1.22, 1.22], color=C_BLUE, stroke_width=4.0)
        p0_l = global_curve_fn(0.0)
        t_dir = np.array([1.35, 0.56, 0.0])
        t_dir /= np.linalg.norm(t_dir)
        n_dir = np.array([-t_dir[1], t_dir[0], 0.0])

        lt_arr = Arrow(p0_l, p0_l + 1.00 * t_dir, color=C_RED, buff=0, stroke_width=3.6, tip_length=0.18)
        ln_arr = Arrow(p0_l, p0_l + 0.90 * n_dir, color=C_GREEN, buff=0, stroke_width=3.6, tip_length=0.18)
        lt_lbl = MathTex(r"\mathbf{t}(0)", font_size=20, color=C_RED).next_to(lt_arr.get_end(), RIGHT, buff=0.06)
        ln_lbl = MathTex(r"\mathbf{n}(0)", font_size=20, color=C_GREEN).next_to(ln_arr.get_end(), UP, buff=0.05)
        mag_circle = Circle(radius=0.78, color=C_GOLD, stroke_width=2.2, stroke_opacity=0.9).move_to(p0_l)
        dot_l = glowing_dot(p0_l, color=C_GOLD, radius=0.08)
        p0_lbl = MathTex(r"\alpha(0)", font_size=20, color=C_GOLD).next_to(p0_l, DOWN * 1.05 + RIGHT * 0.38, buff=0.06)

        left_art = VGroup(gx, gy, gx_lbl, gy_lbl, g_curve, mag_circle, lt_arr, ln_arr, lt_lbl, ln_lbl, dot_l, p0_lbl)

        # Bridge arrow in center (wide clear gap = 2.39 units!)
        bridge_arr = Arrow(LEFT * 0.62, RIGHT * 0.62, color=C_GOLD, buff=0, stroke_width=4.0, tip_length=0.22).shift(UP * 0.05)
        bridge_top = zh("保定向\n刚体运动", font_size=16, color=C_GOLD, weight="BOLD", line_spacing=1.18).next_to(bridge_arr, UP, buff=0.12)
        bridge_bot = zh("平移 + 旋转", font_size=15, color=C_MUTED).next_to(bridge_arr, DOWN, buff=0.12)

        # Right visual: normalized Frenet local frame
        right_title = zh("Frenet 局部坐标系（规范摆正）", font_size=20, color=C_GOLD, weight="BOLD")
        right_box = RoundedRectangle(
            corner_radius=0.18, width=5.05, height=3.85,
            fill_color=C_PANEL_BG, fill_opacity=0.82, stroke_color=C_GOLD, stroke_width=1.6,
        )
        right_title.next_to(right_box, UP, buff=0.14)
        right_panel = VGroup(right_box, right_title).move_to(RIGHT * 3.72 + UP * 0.05)

        o_r = right_box.get_center() + DOWN * 0.65
        rx_axis = DashedLine(o_r + LEFT * 2.02, o_r + RIGHT * 2.02, color=AXIS_COLOR, stroke_width=1.4)
        ry_axis = DashedLine(o_r + DOWN * 0.58, o_r + UP * 2.00, color=AXIS_COLOR, stroke_width=1.4)
        rt_arr = Arrow(o_r, o_r + RIGHT * 1.28, color=C_RED, buff=0, stroke_width=3.8, tip_length=0.18)
        rn_arr = Arrow(o_r, o_r + UP * 1.28, color=C_GREEN, buff=0, stroke_width=3.8, tip_length=0.18)
        rt_lbl = MathTex(r"x\;(\mathbf{t})", font_size=20, color=C_RED).next_to(rt_arr.get_end(), DOWN, buff=0.08)
        rn_lbl = MathTex(r"y\;(\mathbf{n})", font_size=20, color=C_GREEN).next_to(rn_arr.get_end(), LEFT, buff=0.08)
        rb_lbl = rich_zh(r"$z\;(\mathbf{b})$ 垂直向外", font_size=15, color=C_PURPLE).move_to(
            right_box.get_corner(UL) + RIGHT * 1.18 + DOWN * 0.34
        )
        r_curve = ParametricFunction(
            lambda s: o_r + np.array([s - 0.14 * s**3, 0.56 * s**2 + 0.05 * s**3, 0.0]),
            t_range=[-1.60, 1.60], color=C_BLUE_LIGHT, stroke_width=4.2,
        )
        dot_r = glowing_dot(o_r, color=C_GOLD, radius=0.08)
        o_lbl = MathTex(r"(0,0,0)", font_size=18, color=C_GOLD).next_to(o_r, DOWN * 0.7 + LEFT * 0.5, buff=0.07).shift(LEFT * 0.18 + DOWN * 0.04)

        right_art = VGroup(rx_axis, ry_axis, r_curve, rt_arr, rn_arr, rt_lbl, rn_lbl, rb_lbl, dot_r, o_lbl)

        # Top hypothesis banner
        hyp_inner = rich_zh(
            r"前提：$\alpha: I \to \mathbb{R}^3$ 为弧长参数化正则曲线（$\|\alpha'\| \equiv 1$），取 $0 \in I$ 且 $\kappa(0) > 0$（使 Frenet 标架良定义）",
            font_size=20, color=WHITE,
        )
        _fit_width(hyp_inner, 12.2)
        hyp_card = make_info_card(hyp_inner, border_color=C_BLUE, pad_x=0.32, pad_y=0.14)
        hyp_card.to_edge(UP, buff=0.86)

        # Bottom normalization mapping card
        norm_inner = MathTex(
            r"\alpha(0) = (0,0,0), \qquad \mathbf{t}(0) = \mathbf{e}_1, \qquad \mathbf{n}(0) = \mathbf{e}_2, \qquad \mathbf{b}(0) = \mathbf{e}_3",
            font_size=27, color=C_BLUE_LIGHT,
        )
        norm_card = make_info_card(norm_inner, border_color=C_TEAL, pad_x=0.36, pad_y=0.14)
        norm_card.move_to(DOWN * 2.48)

        # Slightly lift panels to give room above norm_card and below hyp_card
        for grp in (left_panel, left_art, bridge_arr, bridge_top, bridge_bot, right_panel, right_art):
            grp.shift(UP * 0.22)

        self.play(FadeIn(hyp_card, shift=DOWN * 0.1), run_time=0.65)
        self.play(FadeIn(left_panel), FadeIn(gx, gy, gx_lbl, gy_lbl), Create(g_curve), run_time=1.0)
        self.play(FadeIn(dot_l, p0_lbl, lt_arr, ln_arr, lt_lbl, ln_lbl), Create(mag_circle), run_time=0.9)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"刚体运动不改变曲线的几何形状（§1-5）：把 $\alpha(0)$ 移到原点，把 $\{\mathbf{t},\mathbf{n},\mathbf{b}\}$ 对齐标准坐标轴！",
        )
        self.play(Create(bridge_arr), FadeIn(bridge_top, bridge_bot), run_time=0.7)
        self.play(
            FadeIn(right_panel), FadeIn(rx_axis, ry_axis, rb_lbl),
            Create(r_curve), FadeIn(rt_arr, rn_arr, rt_lbl, rn_lbl, dot_r, o_lbl),
            run_time=1.2,
        )
        self.play(FadeIn(norm_card, shift=UP * 0.12), run_time=0.7)
        self.wait(1.9)

        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 2: 三阶 Taylor 展开完整推导 + 局部规范形式 + 弧长守恒验算
# ===========================================================================
class Act2TaylorDerivation(Scene):
    def construct(self):
        header = make_header(r"二、三阶 Taylor 展开与局部规范形式")
        self.play(FadeIn(header), run_time=0.4)

        cap = _swap_caption(
            self, None,
            r"把 $\alpha(s)$ 在 $s = 0$ 处做三阶 Taylor 展开（简记 $\kappa = \kappa(0),\; \kappa' = \kappa'(0),\; \tau = \tau(0)$）",
        )

        # Top Taylor formula banner
        taylor_eq = MathTex(
            r"\alpha(s) - \alpha(0) \;=\; s\,\alpha'(0) \;+\; \frac{s^2}{2}\,\alpha''(0) \;+\; \frac{s^3}{6}\,\alpha'''(0) \;+\; \mathbf{R}(s),",
            r"\qquad \lim_{s\to 0}\frac{\mathbf{R}(s)}{s^3} = \mathbf{0}",
            font_size=26,
        )
        taylor_eq[0].set_color(WHITE)
        taylor_eq[1].set_color(C_MUTED)
        _fit_width(taylor_eq, 12.2)
        top_card = make_info_card(taylor_eq, border_color=C_BLUE, pad_x=0.34, pad_y=0.14)
        top_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(top_card, shift=DOWN * 0.1), run_time=0.8)

        # Left card: Compute α'(0), α''(0), α'''(0) using Frenet-Serret
        l_title = zh("步骤 1：用 Frenet 方程逐阶求导", font_size=21, color=C_GOLD, weight="BOLD")
        d1 = VGroup(
            rich_zh(r"• 一阶导数（单位切向量）：", font_size=17, color=C_MUTED),
            MathTex(r"\alpha'(0) = \mathbf{t}", font_size=26, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        d2 = VGroup(
            rich_zh(r"• 二阶导数（代入 $\mathbf{t}' = \kappa\mathbf{n}$）：", font_size=17, color=C_MUTED),
            MathTex(r"\alpha''(0) = \mathbf{t}'(0) = \kappa\,\mathbf{n}", font_size=26, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        d3 = VGroup(
            rich_zh(r"• 三阶导数（乘积求导 + $\mathbf{n}' = -\kappa\mathbf{t} - \tau\mathbf{b}$）：", font_size=17, color=C_MUTED),
            MathTex(r"\alpha'''(s) = (\kappa\mathbf{n})' = \kappa'\mathbf{n} + \kappa\,\mathbf{n}'", font_size=23, color=WHITE),
            MathTex(r"\alpha'''(0) = -\kappa^2\,\mathbf{t} + \kappa'\,\mathbf{n} - \kappa\tau\,\mathbf{b}", font_size=25, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        frenet_rem = rich_zh(
            r"（沿用 do Carmo 符号约定：$\mathbf{b}' = \tau\mathbf{n},\; \mathbf{n}' = -\kappa\mathbf{t} - \tau\mathbf{b}$）",
            font_size=15, color=C_BLUE_LIGHT,
        )
        left_inner = VGroup(l_title, d1, d2, d3, frenet_rem).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        _fit_width(left_inner, 5.75)
        left_card = make_info_card(left_inner, border_color=C_BLUE, pad_x=0.28, pad_y=0.20)
        left_card.move_to(LEFT * 3.32 + DOWN * 0.04)

        self.play(FadeIn(left_card[0]), FadeIn(l_title), run_time=0.45)
        self.play(FadeIn(d1, shift=RIGHT * 0.1), run_time=0.6)
        self.play(FadeIn(d2, shift=RIGHT * 0.1), run_time=0.65)
        self.wait(0.4)
        cap = _swap_caption(
            self, cap,
            r"关键一步：对 $\alpha'' = \kappa\mathbf{n}$ 再求导并代入 $\mathbf{n}' = -\kappa\mathbf{t} - \tau\mathbf{b}$，挠率 $\tau$ 首次在三阶项登场！",
        )
        self.play(FadeIn(d3, shift=RIGHT * 0.1), FadeIn(frenet_rem), run_time=0.95)
        self.wait(0.8)

        # Right card: Local Canonical Form (final boxed coordinates)
        r_title = zh("步骤 2：按基向量合并 → 局部规范形式", font_size=21, color=C_GOLD, weight="BOLD")
        eq_x = MathTex(r"x(s) &= s - \frac{\kappa^2 s^3}{6} + R_x(s)", font_size=27, color=C_RED)
        eq_y = MathTex(r"y(s) &= \frac{\kappa s^2}{2} + \frac{\kappa' s^3}{6} + R_y(s)", font_size=27, color=C_GREEN)
        eq_z = MathTex(r"z(s) &= -\frac{\kappa\tau s^3}{6} + R_z(s)", font_size=27, color=C_PURPLE)

        tag_x = zh("沿切向：三阶缩短", font_size=15, color=C_RED)
        tag_y = zh("沿主法向：抛物弯曲", font_size=15, color=C_GREEN)
        tag_z = zh("沿副法向：三次扭转", font_size=15, color=C_PURPLE)

        row_x = VGroup(eq_x, tag_x).arrange(RIGHT, buff=0.22)
        row_y = VGroup(eq_y, tag_y).arrange(RIGHT, buff=0.22)
        row_z = VGroup(eq_z, tag_z).arrange(RIGHT, buff=0.22)
        canon_rows = VGroup(row_x, row_y, row_z).arrange(DOWN, aligned_edge=LEFT, buff=0.18)

        rem_note = rich_zh(
            r"其中余项 $R_x, R_y, R_z$ 均为 $o(s^3)$ 高阶无穷小。",
            font_size=16, color=C_MUTED,
        )
        right_inner = VGroup(r_title, canon_rows, rem_note).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        _fit_width(right_inner, 6.0)
        right_card = make_info_card(right_inner, border_color=C_GOLD, pad_x=0.28, pad_y=0.17)
        right_card.move_to(RIGHT * 3.22 + UP * 0.56)

        cap = _swap_caption(
            self, cap,
            r"代入 Taylor 公式并按 $\mathbf{t}, \mathbf{n}, \mathbf{b}$ 分组，就得到 do Carmo §1-6 的核心公式——局部规范形式！",
        )
        self.play(FadeIn(right_card[0]), FadeIn(r_title), run_time=0.5)
        self.play(FadeIn(row_x, shift=UP * 0.08), run_time=0.55)
        self.play(FadeIn(row_y, shift=UP * 0.08), run_time=0.55)
        self.play(FadeIn(row_z, shift=UP * 0.08), FadeIn(rem_note), run_time=0.6)
        self.wait(0.8)

        # Bottom-right bonus card: Why -κ²s³/6? Arc-length conservation check!
        chk_title = rich_zh(r"直觉彩蛋：为何 $x(s)$ 有一项 $-\frac{\kappa^2 s^3}{6}$？", font_size=17, color=C_TEAL, weight="BOLD")
        chk_eq = MathTex(
            r"(x')^2 + (y')^2 + (z')^2 = \bigl(1 - \tfrac{\kappa^2 s^2}{2}\bigr)^2 + (\kappa s)^2 + o(s^2) = 1 + o(s^2)",
            font_size=20, color=C_BLUE_LIGHT,
        )
        chk_sub = rich_zh(r"弧长守恒：向 $\mathbf{n}$ 方向弯曲，就必须在 $\mathbf{t}$ 方向“回缩”！", font_size=15, color=WHITE)
        chk_inner = VGroup(chk_title, chk_eq, chk_sub).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        _fit_width(chk_inner, 6.0)
        chk_card = make_info_card(chk_inner, border_color=C_TEAL, pad_x=0.26, pad_y=0.17)
        chk_card.next_to(right_card, DOWN, buff=0.17)

        cap = _swap_caption(
            self, cap,
            r"弧长守恒一眼看穿 $-\tfrac{\kappa^2 s^3}{6}$：求导平方后 $-\kappa^2 s^2$ 与法向 $+\kappa^2 s^2$ 完美抵消，保证速率恒为 $1$！",
        )
        self.play(FadeIn(chk_card, shift=UP * 0.1), run_time=0.85)
        self.play(Indicate(right_card[0], color=C_GOLD, scale_factor=1.02), run_time=0.7)
        self.wait(2.1)

        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 4: 三大基本平面投影精确消参推导 (do Carmo Fig. 1-23) + 同步动点联动
# ===========================================================================
class Act4ThreeProjections2D(Scene):
    def construct(self):
        header = make_header("四、三面投影的精确消参与尖点之谜")
        self.play(FadeIn(header), run_time=0.4)

        cap = _swap_caption(
            self, None,
            r"保留局部规范形式各分量的最低阶主项（以 $\kappa > 0,\; \tau < 0$ 右旋为例），分别消去参数 $s$！",
        )

        # Top main-terms strip
        strip = MathTex(
            r"x(s) \approx s, \qquad y(s) \approx \frac{\kappa}{2}\,s^2, \qquad z(s) \approx -\frac{\kappa\tau}{6}\,s^3",
            r"\qquad (\kappa > 0,\; \tau < 0 \Rightarrow -\tfrac{\kappa\tau}{6} > 0)",
            font_size=24,
        )
        strip[0].set_color(C_BLUE_LIGHT)
        strip[1].set_color(C_MUTED)
        _fit_width(strip, 12.2)
        top_card = make_info_card(strip, border_color=C_BLUE, pad_x=0.30, pad_y=0.12)
        top_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(top_card, shift=DOWN * 0.08), run_time=0.65)

        kappa = 1.15
        tau = -1.65
        c_z = -kappa * tau / 6.0  # > 0 for right-handed (tau < 0)

        # Shared parameter tracker for synchronized moving dots across all 3 projections!
        s_trk = ValueTracker(-1.25)

        def make_panel_box(title_txt: str, sub_tex: str, elim_tex: str, shape_txt: str, col: str, x_pos: float):
            box = RoundedRectangle(
                corner_radius=0.16, width=4.15, height=4.42,
                fill_color=C_PANEL_BG, fill_opacity=0.85, stroke_color=col, stroke_width=1.6,
            ).move_to(np.array([x_pos, -0.35, 0.0]))
            t_lbl = zh(title_txt, font_size=20, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.30)
            s_lbl = MathTex(sub_tex, font_size=19, color=C_MUTED).next_to(t_lbl, DOWN, buff=0.06)
            eq_lbl = MathTex(elim_tex, font_size=23, color=WHITE).move_to(box.get_bottom() + UP * 0.66)
            sh_lbl = zh(shape_txt, font_size=17, color=col, weight="BOLD").move_to(box.get_bottom() + UP * 0.25)
            return box, t_lbl, s_lbl, eq_lbl, sh_lbl

        # --- Panel 1: Osculating plane (x, y) -> Parabola ---
        axis_cfg = {
            "color": AXIS_COLOR, "stroke_width": 1.6, "include_ticks": False,
            "tip_width": 0.13, "tip_height": 0.15,
        }
        b1, t1, s1, eq1, sh1 = make_panel_box(
            "1. 密切平面投影", r"xy\text{-plane } (\mathbf{t},\mathbf{n})",
            r"y \approx \frac{\kappa}{2}\,x^2", "抛物线（不穿过切线）", C_GOLD, -4.42,
        )
        ax1 = Axes(
            x_range=[-1.55, 1.55, 0.5], y_range=[-0.4, 1.4, 0.5],
            x_length=3.35, y_length=2.25, axis_config=axis_cfg,
        ).move_to(b1.get_center() + UP * 0.12)
        ax1_xl = MathTex("x", font_size=19, color=C_RED).next_to(ax1.x_axis.get_end(), DOWN, buff=0.08)
        ax1_yl = MathTex("y", font_size=19, color=C_GREEN).next_to(ax1.y_axis.get_end(), LEFT, buff=0.08)
        c1 = ax1.plot(lambda x: 0.5 * kappa * x**2, x_range=[-1.32, 1.32], color=C_GOLD, stroke_width=3.6)
        d1 = glowing_dot(ax1.c2p(-1.25, 0.5 * kappa * 1.25**2), color=C_GOLD, radius=0.07)
        d1.add_updater(lambda m: m.move_to(ax1.c2p(s_trk.get_value(), 0.5 * kappa * s_trk.get_value() ** 2)))

        # --- Panel 2: Normal plane (y, z) -> Semicubical parabola (CUSP!) ---
        b2, t2, s2, eq2, sh2 = make_panel_box(
            "2. 法平面投影", r"yz\text{-plane } (\mathbf{n},\mathbf{b})",
            r"z^2 \approx \frac{2\tau^2}{9\kappa}\,y^3", "半立方抛物线（尖点！）", C_GREEN, 0.0,
        )
        ax2 = Axes(
            x_range=[-0.3, 1.35, 0.5], y_range=[-0.95, 0.95, 0.5],
            x_length=3.35, y_length=2.25, axis_config=axis_cfg,
        ).move_to(b2.get_center() + UP * 0.12)
        ax2_xl = MathTex("y", font_size=19, color=C_GREEN).next_to(ax2.x_axis.get_end(), DOWN, buff=0.08)
        ax2_yl = MathTex("z", font_size=19, color=C_PURPLE).next_to(ax2.y_axis.get_end(), LEFT, buff=0.08)
        c2 = ParametricFunction(
            lambda s: ax2.c2p(0.5 * kappa * s**2, c_z * s**3),
            t_range=[-1.32, 1.32], color=C_GREEN, stroke_width=3.6,
        )
        cusp_lbl = MathTex(r"v_{\mathrm{proj}}(0)=\mathbf{0}", font_size=17, color=C_RED).move_to(ax2.c2p(0.60, 0.74))
        cusp_ptr = Arrow(
            cusp_lbl.get_bottom() + LEFT * 0.18, ax2.c2p(0.03, 0.07),
            color=C_RED, buff=0.04, stroke_width=1.8, tip_length=0.11,
        )
        cusp_tag = VGroup(cusp_lbl, cusp_ptr)
        d2 = glowing_dot(ax2.c2p(0.5 * kappa * 1.25**2, c_z * (-1.25) ** 3), color=C_GOLD, radius=0.07)
        d2.add_updater(lambda m: m.move_to(ax2.c2p(0.5 * kappa * s_trk.get_value() ** 2, c_z * s_trk.get_value() ** 3)))

        # --- Panel 3: Rectifying plane (x, z) -> Cubic inflection ---
        b3, t3, s3, eq3, sh3 = make_panel_box(
            "3. 从切平面投影", r"xz\text{-plane } (\mathbf{t},\mathbf{b})",
            r"z \approx -\frac{\kappa\tau}{6}\,x^3", "三次曲线（拐点穿越）", C_BLUE_LIGHT, 4.42,
        )
        ax3 = Axes(
            x_range=[-1.55, 1.55, 0.5], y_range=[-0.95, 0.95, 0.5],
            x_length=3.35, y_length=2.25, axis_config=axis_cfg,
        ).move_to(b3.get_center() + UP * 0.12)
        ax3_xl = MathTex("x", font_size=19, color=C_RED).next_to(ax3.x_axis.get_end(), DOWN, buff=0.08)
        ax3_yl = MathTex("z", font_size=19, color=C_PURPLE).next_to(ax3.y_axis.get_end(), LEFT, buff=0.08)
        c3 = ax3.plot(lambda x: c_z * x**3, x_range=[-1.32, 1.32], color=C_BLUE_LIGHT, stroke_width=3.6)
        c3_alt = ax3.plot(lambda x: -c_z * x**3, x_range=[-1.22, 1.22], color=C_PURPLE, stroke_width=1.8, stroke_opacity=0.45)
        c3_r_lbl = MathTex(r"\tau<0", font_size=16, color=C_BLUE_LIGHT).move_to(ax3.c2p(0.66, 0.72))
        c3_l_lbl = MathTex(r"\tau>0", font_size=16, color=C_PURPLE).move_to(ax3.c2p(-0.66, 0.72))
        d3 = glowing_dot(ax3.c2p(-1.25, c_z * (-1.25) ** 3), color=C_GOLD, radius=0.07)
        d3.add_updater(lambda m: m.move_to(ax3.c2p(s_trk.get_value(), c_z * s_trk.get_value() ** 3)))

        # Reveal the 3 panels sequentially
        self.play(FadeIn(b1, t1, s1, ax1, ax1_xl, ax1_yl), Create(c1), FadeIn(eq1, sh1), run_time=0.9)
        self.play(FadeIn(b2, t2, s2, ax2, ax2_xl, ax2_yl), Create(c2), FadeIn(eq2, sh2), run_time=0.9)
        self.play(FadeIn(b3, t3, s3, ax3, ax3_xl, ax3_yl), Create(c3), FadeIn(c3_alt, c3_r_lbl, c3_l_lbl, eq3, sh3), run_time=0.9)

        # Live parameter badge s = ... (top-left clear area? Put smoothly between top_card and panels!)
        s_pre = MathTex(r"s =", font_size=24, color=C_GOLD)
        s_num = DecimalNumber(-1.25, num_decimal_places=2, include_sign=True, font_size=25, color=C_GOLD)
        s_num.add_updater(lambda d: d.set_value(s_trk.get_value()))
        s_badge = VGroup(s_pre, s_num).arrange(RIGHT, buff=0.08).move_to(UP * 2.08 + LEFT * 5.25)

        cap = _swap_caption(
            self, cap,
            r"观察同一个动点 $s$ 从负走到正：密切平面 U 形反弹、法平面在原点急停折返、从切平面从下往上穿过 $z=0$！",
        )
        self.play(FadeIn(d1, d2, d3, s_badge), run_time=0.45)
        self.play(s_trk.animate.set_value(1.25), run_time=3.6, rate_func=smooth)
        self.wait(0.6)

        # Highlight the cusp mystery
        cusp_box = SurroundingRectangle(b2, color=C_RED, buff=0.06, corner_radius=0.18, stroke_width=2.6)
        cap = _swap_caption(
            self, cap,
            r"为何光滑 3D 正则曲线在法平面会投出尖点？因为视线沿 $\mathbf{t}(0)$ 方向，投影速度 $(y'(0), z'(0))=(0,0)$ 退化为零！",
        )
        self.play(Create(cusp_box), FadeIn(cusp_tag, shift=UP * 0.06), run_time=0.7)
        self.play(s_trk.animate.set_value(0.0), run_time=1.3, rate_func=smooth)
        self.wait(0.5)
        self.play(s_trk.animate.set_value(-0.9), run_time=0.9, rate_func=smooth)
        self.play(s_trk.animate.set_value(0.9), run_time=1.2, rate_func=smooth)
        self.wait(1.2)

        for d in (d1, d2, d3, s_num):
            d.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 5: 三大核心局部几何推论（挠率符号、主法向凹侧、密切平面 3 阶接触证明）
# ===========================================================================
class Act5GeometricCorollaries(Scene):
    def construct(self):
        header = make_header("五、局部规范形式的三大几何推论")
        self.play(FadeIn(header), run_time=0.4)

        cap = _swap_caption(
            self, None,
            r"从规范形式的前三阶主项，立刻可以严格读出 do Carmo §1-6 的三条核心局部几何结论！",
        )

        # Left column: Corollary 1 (Torsion sign & crossing) + Corollary 2 (Normal points to concave side)
        c1_title = zh("推论 1：挠率符号与穿越密切平面", font_size=20, color=C_PURPLE, weight="BOLD")
        c1_eq = MathTex(r"z(s) = -\frac{\kappa\tau}{6}\,s^3 + o(s^3) \qquad (\kappa > 0,\; \tau \neq 0)", font_size=22, color=WHITE)
        c1_p1 = rich_zh(r"• $s^3$ 为奇函数 $\Rightarrow$ 在 $s=0$ 两侧 $z(s)$ 必然变号！", font_size=16, color=C_BLUE_LIGHT)
        c1_p2 = rich_zh(r"• $\tau(0) < 0$（右旋）：$s$ 增大时沿 $+\mathbf{b}$ 自下而上穿出", font_size=16, color=C_GOLD)
        c1_p3 = rich_zh(r"• $\tau(0) > 0$（左旋）：$s$ 增大时沿 $-\mathbf{b}$ 自上而下穿入", font_size=16, color=C_RED)
        c1_inner = VGroup(c1_title, c1_eq, c1_p1, c1_p2, c1_p3).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        _fit_width(c1_inner, 5.75)
        c2_title = zh("推论 2：主法向指向凹侧（单边性）", font_size=20, color=C_GREEN, weight="BOLD")
        c2_eq = MathTex(r"y(s) = \frac{\kappa}{2}\,s^2 + o(s^2) > 0 \qquad (0 < |s| \ll 1)", font_size=22, color=WHITE)
        c2_p1 = rich_zh(r"• 因 $\kappa(0) > 0$ 且 $s^2 > 0$，曲线局部完全留在 $y \ge 0$ 一侧", font_size=16, color=C_GREEN)
        c2_p2 = rich_zh(r"• 绝不穿过从切平面 $y=0$，始终朝 $+\mathbf{n}$ 方向弯曲", font_size=16, color=C_MUTED)
        c2_inner = VGroup(c2_title, c2_eq, c2_p1, c2_p2).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        _fit_width(c2_inner, 5.75)

        left_w = max(c1_inner.width, c2_inner.width) + 0.52
        c1_box = RoundedRectangle(
            corner_radius=0.18, width=left_w, height=c1_inner.height + 0.36,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_PURPLE, stroke_width=1.5,
        )
        c1_inner.move_to(c1_box.get_center()).align_to(c1_box.get_left() + RIGHT * 0.26, LEFT)
        c1_card = VGroup(c1_box, c1_inner)

        c2_box = RoundedRectangle(
            corner_radius=0.18, width=left_w, height=c2_inner.height + 0.36,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.5,
        )
        c2_inner.move_to(c2_box.get_center()).align_to(c2_box.get_left() + RIGHT * 0.26, LEFT)
        c2_card = VGroup(c2_box, c2_inner)

        left_col = VGroup(c1_card, c2_card).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        left_col.move_to(LEFT * 3.28 + UP * 0.05)

        # Ensure uniform width for c1_card and c2_card visually
        self.play(FadeIn(c1_card, shift=RIGHT * 0.14), run_time=0.85)
        self.wait(0.9)
        cap = _swap_caption(
            self, cap,
            r"而法向分量 $y(s) = \frac{\kappa}{2}s^2 + o(s^2)$ 由偶次项主导，故曲线绝不穿过从切平面，稳稳凹向 $+\mathbf{n}$！",
        )
        self.play(FadeIn(c2_card, shift=RIGHT * 0.14), run_time=0.85)
        self.wait(0.9)

        # Right card: Corollary 3 — Osculating plane is the UNIQUE best-fitting plane (order >= 3 contact)
        c3_title = zh("推论 3：密切平面是唯一 3 阶接触平面", font_size=20, color=C_GOLD, weight="BOLD")
        c3_s1 = rich_zh(r"任取过原点的平面 $ax + by + cz = 0$（$a^2+b^2+c^2=1$），", font_size=16, color=C_MUTED)
        c3_s2 = rich_zh(r"点 $\alpha(s)$ 到该平面的有向距离 $d(s) = ax(s)+by(s)+cz(s)$：", font_size=16, color=WHITE)
        c3_dist = MathTex(
            r"d(s) = a\,s + b\,\frac{\kappa s^2}{2} + \frac{-a\kappa^2 + b\kappa' - c\kappa\tau}{6}\,s^3 + o(s^3)",
            font_size=21, color=C_BLUE_LIGHT,
        )
        _fit_width(c3_dist, 5.75)

        # Contact order ladder table (3 clean rows)
        def ladder_row(cond: str, order: str, name: str, col: str) -> VGroup:
            m_cond = MathTex(cond, font_size=19, color=col)
            m_ord = MathTex(order, font_size=19, color=WHITE)
            t_name = zh(name, font_size=15, color=col, weight="BOLD")
            row = VGroup(m_cond, m_ord, t_name).arrange(RIGHT, buff=0.22)
            bg = RoundedRectangle(
                corner_radius=0.10, width=5.65, height=0.52,
                fill_color=BG_COLOR, fill_opacity=0.65, stroke_color=col, stroke_width=1.2,
            )
            m_cond.move_to(bg.get_left() + RIGHT * 1.15)
            m_ord.move_to(bg.get_center() + RIGHT * 0.15)
            t_name.move_to(bg.get_right() + LEFT * 1.05)
            return VGroup(bg, m_cond, m_ord, t_name)

        r_gen = ladder_row(r"a \neq 0", r"d(s) = O(s)", "一般平面（1 阶）", C_MUTED)
        r_tan = ladder_row(r"a = 0,\; b \neq 0", r"d(s) = O(s^2)", "含切线平面（2 阶）", C_BLUE_LIGHT)
        r_osc = ladder_row(r"a = b = 0", r"d(s) = O(s^3)", "密切平面（3 阶！）", C_GOLD)
        ladder = VGroup(r_gen, r_tan, r_osc).arrange(DOWN, buff=0.11)

        c3_lim = rich_zh(
            r"等价几何刻画：过 $\alpha(0), \alpha(s_1), \alpha(s_2)$ 的唯一平面在 $s_1, s_2 \to 0$ 时的极限即 $z = 0$！",
            font_size=15, color=C_GOLD,
        )
        _fit_width(c3_lim, 5.70)

        c3_inner = VGroup(c3_title, c3_s1, c3_s2, c3_dist, ladder, c3_lim).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        c3_card = make_info_card(c3_inner, border_color=C_GOLD, pad_x=0.26, pad_y=0.20)
        c3_card.move_to(RIGHT * 3.25 + UP * 0.05)

        cap = _swap_caption(
            self, cap,
            r"为什么把 $z=0$ 叫「密切（osculating，拉丁语“亲吻”）」平面？因为它是唯一让距离以 $O(s^3)$ 飞速趋零的平面！",
        )
        self.play(FadeIn(c3_card[0]), FadeIn(c3_title, c3_s1, c3_s2, c3_dist), run_time=0.95)
        self.wait(0.6)
        self.play(FadeIn(r_gen, shift=UP * 0.06), run_time=0.45)
        self.play(FadeIn(r_tan, shift=UP * 0.06), run_time=0.45)
        self.play(FadeIn(r_osc, shift=UP * 0.06), run_time=0.55)
        self.play(Indicate(r_osc, color=C_GOLD, scale_factor=1.03), FadeIn(c3_lim), run_time=0.8)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 7: 具体计算正例（螺旋线逐项核对）+ 变曲率 κ'(0)≠0 与椭圆密切圆穿切
# ===========================================================================
class Act7ExamplesAndOsculatingCircle(Scene):
    def construct(self):
        # --- Part A: Concrete Calculation — Circular Helix (a=3, b=4, c=5) ---
        header = make_header("七、经典例题：螺旋线验算与密切圆穿切")
        self.play(FadeIn(header), run_time=0.4)

        cap = _swap_caption(
            self, None,
            r"例 1（具体计算）：取圆柱螺旋线 $a=3,\; b=4,\; c=\sqrt{a^2+b^2}=5$，用麦克劳林展开直接检验局部规范形式！",
        )

        # Top formula
        h_top = MathTex(
            r"\alpha(s) = \Bigl(a\cos\tfrac{s}{c},\; a\sin\tfrac{s}{c},\; \tfrac{b}{c}s\Bigr),",
            r"\qquad a=3,\; b=4,\; c=5 \;\Longrightarrow\; \kappa = \tfrac{a}{c^2} = \tfrac{3}{25},\;\; \tau = -\tfrac{b}{c^2} = -\tfrac{4}{25},\;\; \kappa' \equiv 0",
            font_size=22,
        )
        h_top[0].set_color(C_BLUE_LIGHT)
        h_top[1].set_color(C_GOLD)
        _fit_width(h_top, 12.4)
        h_card = make_info_card(h_top, border_color=C_BLUE, pad_x=0.28, pad_y=0.14)
        h_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(h_card, shift=DOWN * 0.08), run_time=0.75)

        # Left card: Direct inner product projection onto {t(0), n(0), b(0)}
        lt = zh("方法 A：直接投影到 Frenet 基展开", font_size=19, color=C_BLUE_LIGHT, weight="BOLD")
        l_basis = MathTex(
            r"\mathbf{t}(0)=(0,\tfrac{a}{c},\tfrac{b}{c}),\;\; \mathbf{n}(0)=(-1,0,0),\;\; \mathbf{b}(0)=(0,-\tfrac{b}{c},\tfrac{a}{c})",
            font_size=19, color=C_MUTED,
        )
        lx = MathTex(
            r"x(s) &= \tfrac{a^2}{c}\sin\tfrac{s}{c} + \tfrac{b^2}{c^2}s = s - \tfrac{a^2}{6c^4}s^3 + O(s^5)",
            font_size=21, color=C_RED,
        )
        ly = MathTex(
            r"y(s) &= a\bigl(1 - \cos\tfrac{s}{c}\bigr) = \tfrac{a}{2c^2}s^2 + 0\cdot s^3 + O(s^4)",
            font_size=21, color=C_GREEN,
        )
        lz = MathTex(
            r"z(s) &= \tfrac{ab}{c}\bigl(\tfrac{s}{c} - \sin\tfrac{s}{c}\bigr) = +\tfrac{ab}{6c^4}s^3 + O(s^5)",
            font_size=21, color=C_PURPLE,
        )
        l_in = VGroup(lt, l_basis, lx, ly, lz).arrange(DOWN, aligned_edge=LEFT, buff=0.20)
        _fit_width(l_in, 5.85)
        l_box = make_info_card(l_in, border_color=C_BLUE, pad_x=0.26, pad_y=0.22)
        l_box.move_to(LEFT * 3.25 + DOWN * 0.15)

        # Right card: Plug κ=3/25, τ=-4/25 into canonical form
        rt = zh("方法 B：代入规范形式（逐项精确一致！）", font_size=19, color=C_GOLD, weight="BOLD")
        r_sub = rich_zh(r"代入 $\kappa = \frac{3}{25},\; \tau = -\frac{4}{25},\; \kappa' = 0$：", font_size=16, color=C_MUTED)
        rx = MathTex(
            r"s - \frac{\kappa^2}{6}s^3 = s - \frac{3}{1250}s^3 \quad \Bigl(\tfrac{9}{6\cdot 625}\Bigr)",
            font_size=22, color=C_RED,
        )
        ry = VGroup(
            MathTex(r"\frac{\kappa}{2}s^2 + \frac{\kappa'}{6}s^3 = \frac{3}{50}s^2", font_size=22, color=C_GREEN),
            rich_zh(r"（无 $s^3$ 项）", font_size=15, color=C_MUTED),
        ).arrange(RIGHT, buff=0.10)
        rz = VGroup(
            MathTex(r"-\frac{\kappa\tau}{6}s^3 = +\frac{2}{625}s^3", font_size=22, color=C_PURPLE),
            rich_zh(r"（$\tau<0 \Rightarrow$ 正号上穿！）", font_size=15, color=C_GOLD),
        ).arrange(RIGHT, buff=0.10)
        r_ok = rich_zh(r"检验：$-\frac{\kappa\tau}{6} = \frac{ab}{6c^4} = \frac{12}{3750} = \frac{2}{625}$，三项全中！", font_size=16, color=C_TEAL, weight="BOLD")
        r_in = VGroup(rt, r_sub, rx, ry, rz, r_ok).arrange(DOWN, aligned_edge=LEFT, buff=0.19)
        _fit_width(r_in, 5.85)
        r_box = make_info_card(r_in, border_color=C_GOLD, pad_x=0.26, pad_y=0.22)
        r_box.move_to(RIGHT * 3.25 + DOWN * 0.15)

        self.play(FadeIn(l_box, shift=RIGHT * 0.12), run_time=0.95)
        self.wait(0.8)
        cap = _swap_caption(
            self, cap,
            r"注意正负号：右旋螺旋线 $\tau = -\frac{4}{25} < 0$，所以 $z(s) \approx +\frac{2}{625}s^3$，与直接展开完全吻合！",
        )
        self.play(FadeIn(r_box, shift=LEFT * 0.12), run_time=0.95)
        self.play(Indicate(r_ok, color=C_GOLD, scale_factor=1.04), run_time=0.7)
        self.wait(1.7)

        self.play(FadeOut(h_card, l_box, r_box), run_time=0.55)

        # --- Part B: Non-constant curvature κ'(0) ≠ 0 -> Crossing the Osculating Circle! ---
        cap = _swap_caption(
            self, cap,
            r"例 2（几何惊喜）：螺旋线 $\kappa' \equiv 0$ 所以左右对称；若 $\kappa'(0) \neq 0$，曲线在密切平面里会「一刀穿过」密切圆！",
        )

        # Left derivation card: compare curve projection y_curve(x) vs osculating circle y_circ(x)
        ot = rich_zh(r"为什么 $\kappa'(0) \neq 0$ 会穿切密切圆？", font_size=19, color=C_GOLD, weight="BOLD")
        o1 = VGroup(
            rich_zh(r"1. 密切平面投影（反解 $s = x + \frac{\kappa^2}{6}x^3 + o(x^3)$）：", font_size=15, color=C_MUTED),
            MathTex(r"y_{\mathrm{curve}}(x) = \frac{\kappa}{2}x^2 + \frac{\kappa'}{6}x^3 + o(x^3)", font_size=22, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        o2 = VGroup(
            rich_zh(r"2. 密切圆 $x^2 + (y - R)^2 = R^2$（$R = 1/\kappa$）：", font_size=15, color=C_MUTED),
            MathTex(r"y_{\mathrm{circ}}(x) = R - \sqrt{R^2 - x^2} = \frac{\kappa}{2}x^2 + 0\cdot x^3 + \frac{\kappa^3}{8}x^4 + \cdots", font_size=20, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        o3 = VGroup(
            rich_zh(r"3. 两式作差（三阶项决定穿不穿圆！）：", font_size=15, color=C_MUTED),
            MathTex(r"y_{\mathrm{curve}}(x) - y_{\mathrm{circ}}(x) = \frac{\kappa'(0)}{6}\,x^3 + o(x^3)", font_size=23, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        o4 = rich_zh(
            r"• $\kappa'(0) \neq 0$（非顶点）：$x^3$ 变号 $\Rightarrow$ 曲线穿过密切圆！"
            + "\n"
            + r"• $\kappa'(0) = 0$（顶点）：至少 4 阶接触 $\Rightarrow$ 同侧贴合！",
            font_size=15, color=C_GREEN, aligned_edge=LEFT,
        )
        o_inner = VGroup(ot, o1, o2, o3, o4).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        _fit_width(o_inner, 5.75)
        o_card = make_info_card(o_inner, border_color=C_GOLD, pad_x=0.25, pad_y=0.18)
        o_card.move_to(LEFT * 3.35 + UP * 0.12)

        # Right interactive visual: Ellipse with moving osculating circle!
        # Ellipse a=1.85, b=1.18 scaled slightly so both t=0 and t=pi/4 circles fit cleanly inside panel
        a_e, b_e = 1.85, 1.18
        stage_center = np.array([3.20, 0.18, 0.0])
        scale_e = 0.80

        r_frame = RoundedRectangle(
            corner_radius=0.18, width=5.95, height=4.85,
            fill_color=C_PANEL_BG, fill_opacity=0.80, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(stage_center)
        r_tag = rich_zh(r"椭圆 $\gamma(t)=(a\cos t,\; b\sin t)$ 上的密切圆", font_size=17, color=C_BLUE_LIGHT).move_to(
            r_frame.get_top() + DOWN * 0.28
        )

        # Offset ellipse center slightly up so t=pi/4 circle bottom fits inside r_frame!
        e_origin = stage_center + UP * 0.30

        def ell_pt(t: float) -> np.ndarray:
            return e_origin + scale_e * np.array([a_e * np.cos(t), b_e * np.sin(t), 0.0])

        def osc_center_radius(t: float) -> tuple[np.ndarray, float]:
            s_t, c_t = np.sin(t), np.cos(t)
            denom = (a_e * s_t) ** 2 + (b_e * c_t) ** 2
            R = (denom ** 1.5) / (a_e * b_e)
            cx = ((a_e**2 - b_e**2) / a_e) * (c_t**3)
            cy = -((a_e**2 - b_e**2) / b_e) * (s_t**3)
            return e_origin + scale_e * np.array([cx, cy, 0.0]), scale_e * R

        def k_prime_val(t: float) -> float:
            s_t, c_t = np.sin(t), np.cos(t)
            denom = (a_e * s_t) ** 2 + (b_e * c_t) ** 2
            # dκ/dt divided by ||γ'(t)|| = dκ/ds
            dk_dt = -1.5 * a_e * b_e * (a_e**2 - b_e**2) * np.sin(2.0 * t) / (denom ** 2.5)
            return float(dk_dt / np.sqrt(denom))

        ellipse_mob = ParametricFunction(ell_pt, t_range=[0, 2 * np.pi], color=C_BLUE, stroke_width=4.0)
        # Mark the 4 vertices subtly
        v_dots = VGroup(*[Dot(ell_pt(k * np.pi / 2), radius=0.05, color=C_GREEN) for k in range(4)])

        t_trk = ValueTracker(0.0)
        osc_circ = always_redraw(
            lambda: Circle(
                radius=osc_center_radius(t_trk.get_value())[1],
                color=C_GOLD, stroke_width=2.8, fill_color=C_GOLD, fill_opacity=0.09,
            ).move_to(osc_center_radius(t_trk.get_value())[0])
        )
        rad_line = always_redraw(
            lambda: DashedLine(
                osc_center_radius(t_trk.get_value())[0],
                ell_pt(t_trk.get_value()),
                color=C_GOLD, stroke_width=1.8, stroke_opacity=0.8,
            )
        )
        c_dot = Dot(osc_center_radius(0.0)[0], radius=0.045, color=C_GOLD)
        c_dot.add_updater(lambda m: m.move_to(osc_center_radius(t_trk.get_value())[0]))
        p_dot = glowing_dot(ell_pt(0.0), color=C_RED, radius=0.07)
        p_dot.add_updater(lambda m: m.move_to(ell_pt(t_trk.get_value())))

        kp_pre = MathTex(r"\kappa'(s) =", font_size=21, color=C_GOLD)
        kp_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=22, color=C_GOLD)
        kp_num.add_updater(lambda d: d.set_value(k_prime_val(t_trk.get_value())))
        kp_row = VGroup(kp_pre, kp_num).arrange(RIGHT, buff=0.08).move_to(r_frame.get_bottom() + UP * 0.32 + LEFT * 1.35)

        state_vertex = zh("顶点：完全内切！", font_size=17, color=C_GREEN, weight="BOLD").move_to(
            r_frame.get_bottom() + UP * 0.32 + RIGHT * 1.25
        )
        state_cross = zh("非顶点：穿过密切圆！", font_size=17, color=C_RED, weight="BOLD").move_to(
            r_frame.get_bottom() + UP * 0.32 + RIGHT * 1.25
        )

        self.play(FadeIn(o_card, shift=RIGHT * 0.1), FadeIn(r_frame, r_tag), Create(ellipse_mob), FadeIn(v_dots), run_time=1.0)
        self.play(FadeIn(osc_circ, rad_line, c_dot, p_dot, kp_row, state_vertex), run_time=0.75)
        self.wait(1.0)

        # Move to non-vertex t = pi/4 where the ellipse visibly slices right through the circle!
        cap = _swap_caption(
            self, cap,
            r"移到非顶点 $t = \pi/4$，此时 $\kappa'(s) < 0$：下方曲率更大落入圆内，上方曲率更小跑出圆外——曲线穿过密切圆！",
        )
        self.play(FadeOut(state_vertex), run_time=0.25)
        self.play(t_trk.animate.set_value(np.pi / 4.0), run_time=2.1, rate_func=smooth)
        self.play(FadeIn(state_cross), run_time=0.35)

        in_lbl = zh("圆内", font_size=15, color=C_GREEN, weight="BOLD").move_to(ell_pt(0.22) + LEFT * 0.35 + DOWN * 0.05)
        out_lbl = zh("圆外", font_size=15, color=C_RED, weight="BOLD").move_to(ell_pt(1.22) + UP * 0.28 + RIGHT * 0.12)
        self.play(FadeIn(in_lbl, out_lbl), run_time=0.5)
        self.wait(1.7)

        # Move back smoothly to vertex t = 0 to reinforce contrast (and tease Four-Vertex Theorem!)
        cap = _swap_caption(
            self, cap,
            r"回到长轴顶点 $t=0$，$\kappa'(0)=0$，密切圆恢复同侧 4 阶贴合——这正是 §1-7「四顶点定理」的伏笔！",
        )
        self.play(FadeOut(in_lbl, out_lbl, state_cross), run_time=0.3)
        self.play(t_trk.animate.set_value(0.0), run_time=1.6, rate_func=smooth)
        self.play(FadeIn(state_vertex), run_time=0.35)
        self.wait(1.4)

        for m in (c_dot, p_dot, kp_num):
            m.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 9: 全节总结与 §1-7 平面曲线的整体性质预告
# ===========================================================================
class Act9CanonicalOutro(Scene):
    def construct(self):
        header = make_header("九、全节总结与下节预告")
        self.play(FadeIn(header), run_time=0.4)

        cards_data = [
            (
                "1. 局部规范形式",
                r"\Bigl(s-\tfrac{\kappa^2 s^3}{6},\;\tfrac{\kappa s^2}{2}+\tfrac{\kappa' s^3}{6},\;-\tfrac{\kappa\tau s^3}{6}\Bigr)",
                "Frenet 标架下\n三阶 Taylor 展开",
                C_GOLD,
            ),
            (
                "2. 三面投影指纹",
                "",
                r"$xy$ / $yz$ / $xz$" + "\n三正交平面投影",
                C_BLUE,
            ),
            (
                "3. 三大几何推论",
                r"d_{\mathrm{osc}}(s) = O(s^3)",
                r"$\tau$ 符号定穿越方向，" + "\n密切平面 3 阶接触",
                C_PURPLE,
            ),
            (
                "4. 例题与退化边界",
                r"\kappa'(0)\neq 0,\;\tau(0)=0,\;\kappa(0)=0",
                "穿切密切圆；条件\n缺失须看更高阶项",
                C_GREEN,
            ),
        ]

        cards = VGroup()
        for idx, (title_s, math_s, desc_s, col) in enumerate(cards_data):
            t_mob = zh(title_s, font_size=21, color=col, weight="BOLD")
            if idx == 1:
                # Pure Chinese label row without putting Chinese inside MathTex!
                m_mob = VGroup(
                    zh("抛物线", font_size=16, color=C_GOLD),
                    zh("|", font_size=16, color=C_MUTED),
                    zh("尖点", font_size=16, color=C_GREEN),
                    zh("|", font_size=16, color=C_MUTED),
                    zh("拐点", font_size=16, color=C_BLUE_LIGHT),
                ).arrange(RIGHT, buff=0.08)
            else:
                m_mob = MathTex(math_s, font_size=19, color=WHITE)
                _fit_width(m_mob, 2.58 if idx == 0 else 2.75)
            d_mob = rich_zh(desc_s, font_size=17, color=C_MUTED) if "$" in desc_s else zh(desc_s, font_size=17, color=C_MUTED)
            _fit_width(d_mob, 2.72)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=3.02,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_mob.move_to(box.get_top() + DOWN * 0.54)
            m_mob.move_to(box.get_center() + DOWN * 0.02)
            d_mob.move_to(box.get_bottom() + UP * 0.64)
            cards.add(VGroup(box, t_mob, m_mob, d_mob))

        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.85)

        cap = _swap_caption(
            self, None,
            r"§1-6 把抽象的 Frenet 方程化成了肉眼可见的局部几何图像：抛物弯曲、法面尖点、三次穿越与密切接触！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.48)
        self.wait(1.0)

        teaser_inner = VGroup(
            zh("下一节 §1-7：平面曲线的整体性质（Global Properties of Plane Curves）", font_size=23, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"从「局部微分」跃迁到「整体拓扑」：等周不等式 $L^2 \ge 4\pi A$、四顶点定理（至少 4 个 $\kappa'=0$ 顶点）与 Cauchy-Crofton 公式！",
                font_size=19, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.20)
        _fit_width(teaser_inner, 11.6)
        teaser_card = make_info_card(teaser_inner, border_color=C_GOLD, pad_x=0.40, pad_y=0.24)
        teaser_card.next_to(cards, DOWN, buff=0.52)

        cap = _swap_caption(
            self, cap,
            "第一章的压轴好戏即将登场——下一节 §1-7，看局部曲率如何统治整条闭曲线的宏观命运！",
        )
        self.play(Indicate(cards[0], color=C_GOLD, scale_factor=1.04), run_time=0.65)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.85)
