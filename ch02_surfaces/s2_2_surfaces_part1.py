"""
do Carmo《曲线与曲面的微分几何》 §2-2 正则曲面与正则值的原像 — Part 1 (Manim CE 2D)
(Regular Surfaces; Inverse Images of Regular Values — integrating §2-1 Introduction)

包含 4 幕：
- Act1SurfacesIntro:        开篇主标题（融合 §2-1 引言）+ 1D 映射到 2D 子集范式跃迁 + 第 2 章路线图
- Act3RegularSurfaceDef:    Definition 1 三条黄金条件 + 3×2 Jacobian 等价刻画推导 + 面积微元可视化
- Act5Figure8Tear2D:        8 字形开曲线 α(t)=(sin t, sin 2t) 同胚失效撕裂动画 + 极坐标平面警告
- Act7SphereAndGraphProofs: Proposition 1 (函数图像定理) 证明 + 球极投影相似三角形推导与验算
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


# ===========================================================================
# Act 1: 开篇（融合 §2-1 引言）+ 范式跃迁 + 第 2 章路线图
# ===========================================================================
class Act1SurfacesIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-1 / 2-2 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("正则曲面与正则值的原像", font_size=54, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Regular Surfaces;\; Inverse Images of Regular Values}", font_size=29, color=C_MUTED)
        divider = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.50)
        hook = rich_zh(
            r"如何用弯曲的二维平面片拼出三维空间里的「光滑曲面」，让微积分自然生长在球面与环面上？",
            font_size=23, color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.46)
        _fit_w(hook, 12.1)

        backdrop = RoundedRectangle(
            corner_radius=0.25, width=12.7, height=4.9,
            fill_color=BG_COLOR, fill_opacity=0.85, stroke_color=C_PANEL_BORDER, stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.35)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.6)

        # --- Part B (§2-1 Core Idea): Mapping -> Subset Paradigm Shift ---
        header = make_header("一、§2-1 引言：从「单个映射」到「拼片子集」")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"第 2 章第一个关键转变：曲面不再定义为「单个映射」，而是定义为 $\mathbb{R}^3$ 中能被多张局部平面片覆盖的「子集 $S$」！",
        )

        # Left panel: Chapter 1 curve (single mapping α: I -> R^3, allows self-intersection)
        lb = RoundedRectangle(corner_radius=0.17, width=5.15, height=3.55, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5).move_to(LEFT * 3.68 + UP * 0.42)
        lt = zh("第 1 章：参数曲线（映射）", font_size=19, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.34)
        lc = lb.get_center() + DOWN * 0.04
        seg_i = Line(lc + LEFT * 2.05 + DOWN * 0.3, lc + LEFT * 0.95 + DOWN * 0.3, color=C_GOLD, stroke_width=4.0)
        seg_lbl = MathTex(r"I \subset \mathbb{R}", font_size=18, color=C_GOLD).next_to(seg_i, DOWN, buff=0.14)
        m_arr = Arrow(lc + LEFT * 0.78 + DOWN * 0.3, lc + RIGHT * 0.02 + DOWN * 0.3, color=C_BLUE_LIGHT, buff=0, stroke_width=2.8, tip_length=0.14)
        m_lbl = MathTex(r"\alpha", font_size=19, color=C_BLUE_LIGHT).next_to(m_arr, UP, buff=0.06)
        fig8 = ParametricFunction(
            lambda t: lc + RIGHT * 1.15 + DOWN * 0.15 + np.array([0.88 * np.sin(t), 0.72 * np.sin(t) * np.cos(t), 0.0]),
            t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=3.4,
        )
        l_sub = rich_zh(r"单个 $\alpha(t)$，允许自交与重走", font_size=15, color=C_MUTED).move_to(lb.get_bottom() + UP * 0.28)

        # Center bridge arrow (wide 2.21u clear gap!)
        br_arr = Arrow(LEFT * 0.58, RIGHT * 0.58, color=C_GOLD, buff=0, stroke_width=3.8, tip_length=0.20).shift(UP * 0.42)
        br_top = zh("升维到\n二维曲面", font_size=15, color=C_GOLD, weight="BOLD", line_spacing=1.18).next_to(br_arr, UP, buff=0.12)

        # Right panel: Chapter 2 regular surface (subset S covered by overlapping patches U_1, U_2 -> S)
        rb = RoundedRectangle(corner_radius=0.17, width=5.15, height=3.55, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.6).move_to(RIGHT * 3.68 + UP * 0.42)
        rt = zh("第 2 章：正则曲面（子集）", font_size=19, color=C_GOLD, weight="BOLD").move_to(rb.get_top() + DOWN * 0.34)
        rc = rb.get_center() + DOWN * 0.04
        # Stylized globe with two overlapping patches (green + purple)
        globe = Circle(radius=0.92, color=C_BLUE_LIGHT, stroke_width=2.2, fill_color=C_BLUE, fill_opacity=0.14).move_to(rc + RIGHT * 0.92)
        # Concentric offset radii so the green & purple overlapping zone is unmistakably visible!
        patch1 = Arc(radius=0.92, start_angle=-0.10 * np.pi, angle=1.20 * np.pi, arc_center=globe.get_center(), color=C_GREEN, stroke_width=5.2, stroke_opacity=0.90)
        patch2 = Arc(radius=1.00, start_angle=0.84 * np.pi, angle=1.28 * np.pi, arc_center=globe.get_center(), color=C_PURPLE, stroke_width=5.2, stroke_opacity=0.90)
        s_lbl = MathTex(r"S \subset \mathbb{R}^3", font_size=18, color=WHITE).move_to(globe.get_center())

        u1 = RoundedRectangle(corner_radius=0.08, width=0.76, height=0.58, fill_color=C_GREEN, fill_opacity=0.28, stroke_color=C_GREEN, stroke_width=1.8).move_to(rc + LEFT * 1.50 + UP * 0.44)
        u2 = RoundedRectangle(corner_radius=0.08, width=0.76, height=0.58, fill_color=C_PURPLE, fill_opacity=0.28, stroke_color=C_PURPLE, stroke_width=1.8).move_to(rc + LEFT * 1.50 + DOWN * 0.44)
        u1_lbl = MathTex(r"U_1", font_size=18, color=WHITE).move_to(u1)
        u2_lbl = MathTex(r"U_2", font_size=18, color=WHITE).move_to(u2)
        pa1 = Arrow(u1.get_right(), globe.get_left() + UP * 0.44, color=C_GREEN, buff=0.08, stroke_width=2.5, tip_length=0.13)
        pa2 = Arrow(u2.get_right(), globe.get_left() + DOWN * 0.46, color=C_PURPLE, buff=0.08, stroke_width=2.5, tip_length=0.13)
        pa1_l = MathTex(r"\mathbf{x}_1", font_size=18, color=C_GREEN).next_to(pa1, UP, buff=0.04)
        pa2_l = MathTex(r"\mathbf{x}_2", font_size=18, color=C_PURPLE).next_to(pa2, DOWN, buff=0.04)
        r_sub = rich_zh(r"局部同胚于 $\mathbb{R}^2$，无自交、无尖点", font_size=15, color=C_GOLD).move_to(rb.get_bottom() + UP * 0.28)

        self.play(FadeIn(lb, lt, l_sub, seg_i, seg_lbl, m_arr, m_lbl), Create(fig8), run_time=1.0)
        self.wait(0.6)
        self.play(Create(br_arr), FadeIn(br_top), run_time=0.65)
        self.play(FadeIn(rb, rt, r_sub, globe, s_lbl, u1, u2, u1_lbl, u2_lbl), Create(pa1), Create(pa2), FadeIn(pa1_l, pa2_l), Create(patch1), Create(patch2), run_time=1.2)
        self.wait(1.0)

        # Bottom Chapter 2 roadmap strip (5 steps)
        steps_data = [
            ("§2-2", "正则曲面", C_GOLD),
            ("§2-3", "参数变换", C_BLUE_LIGHT),
            ("§2-4", "切平面与微分", C_GREEN),
            ("§2-5", "第一基本形式", C_PURPLE),
            ("§2-6", "曲面定向", C_TEAL),
        ]
        road_items = VGroup()
        for i, (sec, nm, col) in enumerate(steps_data):
            pill_in = VGroup(zh(sec, font_size=14, color=col, weight="BOLD"), zh(nm, font_size=15, color=WHITE)).arrange(DOWN, buff=0.04)
            pill = RoundedRectangle(
                corner_radius=0.12, width=2.02, height=0.82,
                fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=col, stroke_width=2.2 if i == 0 else 1.2,
            )
            pill_in.move_to(pill.get_center())
            road_items.add(VGroup(pill, pill_in))
            if i < len(steps_data) - 1:
                road_items.add(Arrow(LEFT * 0.20, RIGHT * 0.20, color=AXIS_COLOR, buff=0, stroke_width=2.0, tip_length=0.10))
        road_items.arrange(RIGHT, buff=0.10).move_to(DOWN * 2.22)
        road_title = zh("第 2 章知识路线图", font_size=14, color=C_MUTED).next_to(road_items, UP, buff=0.12)

        cap = _swap_caption(
            self, cap,
            r"就像地球仪需要多张地图拼成地图集（atlas），我们先在本节打牢 §2-2 的基石——再在曲面上建立整套微积分！",
        )
        self.play(FadeIn(road_title), FadeIn(road_items, shift=UP * 0.12), run_time=0.95)
        self.play(Indicate(road_items[0][0], color=C_GOLD, scale_factor=1.06), run_time=0.65)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 3: Definition 1 三条黄金条件 + 3×2 Jacobian 等价刻画 + 面积微元
# ===========================================================================
class Act3RegularSurfaceDef(Scene):
    def construct(self):
        header = make_header("三、正则曲面的严格定义与正则性推导")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"把刚才的 3D 坐标片翻译成严密数学：对每点 $p \in S$，存在开邻域 $V \subset \mathbb{R}^3$ 与 $\mathbf{x}: U \subset \mathbb{R}^2 \to V \cap S$ 满足三条条件！",
        )

        # Left column: 3 golden conditions (uniform width!)
        def _cond_card(num: str, title_s: str, math_s: str, desc_s: str, col: str) -> VGroup:
            hd = zh(f"{num}. {title_s}", font_size=18, color=col, weight="BOLD")
            mm = MathTex(math_s, font_size=20, color=WHITE)
            _fit_w(mm, 5.45)
            dd = rich_zh(desc_s, font_size=14, color=C_MUTED)
            _fit_w(dd, 5.45)
            inn = VGroup(hd, mm, dd).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
            box = RoundedRectangle(
                corner_radius=0.14, width=6.02, height=1.42,
                fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=col, stroke_width=1.6,
            )
            inn.move_to(box.get_center()).align_to(box.get_left() + RIGHT * 0.26, LEFT)
            return VGroup(box, inn)

        c1 = _cond_card(
            "1", "可微性（Differentiable）",
            r"\mathbf{x}(u,v) = \bigl(x(u,v),\; y(u,v),\; z(u,v)\bigr) \in C^\infty(U)",
            r"三个分量函数均有任意阶连续偏导数（排除尖棱折痕）",
            C_BLUE_LIGHT,
        )
        c2 = _cond_card(
            "2", "同胚性（Homeomorphism）",
            r"\mathbf{x}: U \xrightarrow{\;\approx\;} V \cap S, \quad \mathbf{x}\;\text{and}\;\mathbf{x}^{-1}\;\text{continuous}",
            r"双射且逆映射在子空间拓扑下连续（排除自交撕裂！）",
            C_GREEN,
        )
        c3 = _cond_card(
            "3", "正则性（Regularity）",
            r"d\mathbf{x}_q: \mathbb{R}^2 \to \mathbb{R}^3 \;\text{is injective}\;\;(\forall q \in U)",
            r"切映射把二维小矩形映成不退化的平行四边形（排除尖点！）",
            C_GOLD,
        )
        left_col = VGroup(c1, c2, c3).arrange(DOWN, buff=0.20).move_to(LEFT * 3.30 + UP * 0.14)

        self.play(FadeIn(c1, shift=RIGHT * 0.12), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(c2, shift=RIGHT * 0.12), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(c3, shift=RIGHT * 0.12), run_time=0.8)
        self.wait(0.8)

        # Right card: Complete algebraic equivalence of condition 3 + animated parallelogram degeneration!
        rt = rich_zh(r"条件 3 的 $3\times 2$ Jacobian 等价刻画", font_size=18, color=C_GOLD, weight="BOLD")
        j_mat = MathTex(
            r"d\mathbf{x}_q = \begin{pmatrix} x_u & x_v \\ y_u & y_v \\ z_u & z_v \end{pmatrix} = \bigl(\,\mathbf{x}_u \;\; \mathbf{x}_v\,\bigr)",
            font_size=22, color=WHITE,
        )
        eq_chain = VGroup(
            rich_zh(r"$\iff \operatorname{rank}(d\mathbf{x}_q) = 2$（$\mathbf{x}_u, \mathbf{x}_v$ 线性无关）", font_size=15, color=C_BLUE_LIGHT),
            MathTex(
                r"\iff \mathbf{x}_u \wedge \mathbf{x}_v = \left(\frac{\partial(y,z)}{\partial(u,v)},\;\frac{\partial(z,x)}{\partial(u,v)},\;\frac{\partial(x,y)}{\partial(u,v)}\right) \neq \mathbf{0}",
                font_size=18, color=C_GOLD,
            ),
            rich_zh(r"$\iff$ 三个 $2\times 2$ 子行列式不同时为零！", font_size=15, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(eq_chain, 5.55)

        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.08, height=4.66,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.25 + UP * 0.14)
        top_grp = VGroup(rt, j_mat, eq_chain).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        top_grp.move_to(r_box.get_top() + DOWN * 1.42).align_to(r_box.get_left() + RIGHT * 0.26, LEFT)

        # Bottom mini live animation inside r_box: unit square (1×1) -> parallelogram (|x_u|=1, |x_v|=1) collapsing when θ -> 0°!
        ang_trk = ValueTracker(np.deg2rad(60.0))
        po = r_box.get_bottom() + UP * 0.68 + RIGHT * 0.22
        sq_o = r_box.get_bottom() + UP * 0.68 + LEFT * 2.15
        unit_vis = 0.86  # identical visual scale for 1×1 square AND |x_u|=1, |x_v|=1!

        u_sq = Polygon(
            sq_o,
            sq_o + RIGHT * unit_vis,
            sq_o + RIGHT * unit_vis + UP * unit_vis,
            sq_o + UP * unit_vis,
            fill_color=C_BLUE, fill_opacity=0.25, stroke_color=C_BLUE_LIGHT, stroke_width=2.0,
        )
        sq_lbl = MathTex(r"1\times 1", font_size=15, color=C_BLUE_LIGHT).move_to(u_sq)
        sq_area = rich_zh(r"面积 $=1$", font_size=12, color=C_BLUE_LIGHT).next_to(u_sq, DOWN, buff=0.06)
        map_a = Arrow(sq_o + RIGHT * (unit_vis + 0.16) + UP * 0.43, po + LEFT * 0.22 + UP * 0.43, color=C_GOLD, buff=0, stroke_width=2.4, tip_length=0.12)
        map_l = MathTex(r"d\mathbf{x}_q", font_size=16, color=C_GOLD).next_to(map_a, UP, buff=0.05)

        def _para_mob():
            a = ang_trk.get_value()
            vu = np.array([unit_vis, 0.0, 0.0])
            vv = unit_vis * np.array([np.cos(a), np.sin(a), 0.0])
            is_deg = a < 0.14
            col = C_RED if is_deg else C_GOLD
            poly = Polygon(po, po + vu, po + vu + vv, po + vv, fill_color=col, fill_opacity=0.28, stroke_color=col, stroke_width=1.8)
            arc = Arc(radius=0.26, start_angle=0.0, angle=max(0.02, a), arc_center=po, color=C_GOLD, stroke_width=2.0)
            au = Arrow(po, po + vu, color=C_RED, buff=0, stroke_width=3.0, tip_length=0.12)
            av = Arrow(po, po + vv, color=C_GREEN, buff=0, stroke_width=3.0, tip_length=0.12)
            lu = MathTex(r"1", font_size=14, color=C_RED).next_to(po + 0.5 * vu, DOWN, buff=0.04)
            lv_off = np.array([-np.sin(a), np.cos(a), 0.0]) * 0.14
            lv = MathTex(r"1", font_size=14, color=C_GREEN).move_to(po + 0.5 * vv + lv_off)
            return VGroup(poly, arc, au, av, lu, lv)

        para_mob = always_redraw(_para_mob)
        theta_pre = MathTex(r"\theta=", font_size=15, color=C_MUTED)
        theta_num = DecimalNumber(60.0, num_decimal_places=0, font_size=15, color=C_GOLD)
        theta_deg = MathTex(r"^\circ,\;", font_size=15, color=C_GOLD)
        theta_num.add_updater(lambda d: d.set_value(np.rad2deg(ang_trk.get_value())))
        area_pre = MathTex(r"\|\mathbf{x}_u \wedge \mathbf{x}_v\| = 1\cdot 1\cdot\sin\theta =", font_size=15, color=C_GOLD)
        area_num = DecimalNumber(np.sin(np.deg2rad(60.0)), num_decimal_places=2, font_size=16, color=C_GOLD)
        area_num.add_updater(lambda d: d.set_value(abs(np.sin(ang_trk.get_value()))))
        area_row = VGroup(theta_pre, theta_num, theta_deg, area_pre, area_num).arrange(RIGHT, buff=0.04)
        _fit_w(area_row, 5.45)
        area_row.move_to(r_box.get_bottom() + UP * 0.24)

        cap = _swap_caption(
            self, cap,
            r"当 $\|\mathbf{x}_u\|=\|\mathbf{x}_v\|=1$ 时，平行四边形面积就是 $1\cdot 1\cdot\sin\theta$：$\theta=60^\circ$ 得 $0.87$，$\theta\to 0^\circ$ 压扁归零！",
        )
        self.play(FadeIn(r_box, rt, j_mat), run_time=0.85)
        self.play(FadeIn(eq_chain[0], shift=UP * 0.05), run_time=0.65)
        self.play(FadeIn(eq_chain[1], shift=UP * 0.05), run_time=0.8)
        self.play(FadeIn(eq_chain[2], shift=UP * 0.05), run_time=0.65)
        self.play(FadeIn(u_sq, sq_lbl, sq_area, map_a, map_l, para_mob, area_row), run_time=0.75)
        self.wait(0.8)
        # Collapse parallelogram to ~2° -> show singular warning -> bounce back to 60°!
        self.play(ang_trk.animate.set_value(0.03), run_time=2.0, rate_func=smooth)
        self.wait(0.9)
        self.play(ang_trk.animate.set_value(np.deg2rad(60.0)), run_time=1.5, rate_func=smooth)
        self.wait(1.8)

        theta_num.clear_updaters()
        area_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 5: 8 字形开曲线同胚失效 2D 显微镜动画 + 极坐标平面警告
# ===========================================================================
class Act5Figure8Tear2D(Scene):
    def construct(self):
        header = make_header(r"五、细看条件 2：为何 $\mathbf{x}^{-1}$ 必须连续？")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"解剖刚才 3D 8 字柱面的横截面：$\alpha(t) = (\sin t,\; \sin 2t)$ 在开区间 $(-\pi, \pi)$ 上光滑、正则、甚至严格双射！",
        )

        # Left: Open interval (-π, π) with sequence t_k -> π^- approaching right endpoint!
        lb = RoundedRectangle(corner_radius=0.16, width=5.45, height=3.85, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5).move_to(LEFT * 3.55 + UP * 0.36)
        lt = rich_zh(r"参数区间 $t \in (-\pi, \pi)$", font_size=18, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.32)
        lc = lb.get_center() + UP * 0.05

        bar_w = 4.10
        int_line = Line(lc + LEFT * (0.5 * bar_w), lc + RIGHT * (0.5 * bar_w), color=C_BLUE_LIGHT, stroke_width=4.5)
        end_l = Circle(radius=0.085, color=C_BLUE_LIGHT, fill_color=C_PANEL_BG, fill_opacity=1.0, stroke_width=2.6).move_to(int_line.get_left())
        end_r = Circle(radius=0.085, color=C_RED, fill_color=C_PANEL_BG, fill_opacity=1.0, stroke_width=2.6).move_to(int_line.get_right())
        lbl_ml = MathTex(r"-\pi", font_size=18, color=C_MUTED).next_to(end_l, DOWN, buff=0.16)
        lbl_0 = MathTex(r"0", font_size=18, color=C_GOLD).next_to(lc, DOWN, buff=0.16)
        lbl_pr = MathTex(r"+\pi", font_size=18, color=C_RED).next_to(end_r, DOWN, buff=0.16)
        dot_0_l = Dot(lc, radius=0.075, color=C_GOLD)

        # Green small open neighborhood around t=0
        nbhd_0 = Line(lc + LEFT * 0.48, lc + RIGHT * 0.48, color=C_GREEN, stroke_width=8.0, stroke_opacity=0.45)

        t_trk = ValueTracker(0.55 * np.pi)

        def _t_to_l(t: float) -> np.ndarray:
            return lc + RIGHT * (0.5 * bar_w * (t / np.pi))

        # Live red distance segment from 0 to t_k in the interval!
        dist_bar_l = always_redraw(lambda: Line(
            lc + UP * 0.26, _t_to_l(t_trk.get_value()) + UP * 0.26,
            color=C_RED, stroke_width=4.0,
        ))
        dist_tick_l0 = Line(lc + UP * 0.16, lc + UP * 0.36, color=C_GOLD, stroke_width=2.2)
        dist_tick_lk = always_redraw(lambda: Line(
            _t_to_l(t_trk.get_value()) + UP * 0.16, _t_to_l(t_trk.get_value()) + UP * 0.36,
            color=C_RED, stroke_width=2.2,
        ))

        dot_tk_l = glowing_dot(_t_to_l(0.55 * np.pi), color=C_RED, radius=0.07)
        dot_tk_l.add_updater(lambda m: m.move_to(_t_to_l(t_trk.get_value())))
        tk_pre = MathTex(r"t_k =", font_size=17, color=C_RED)
        tk_num = DecimalNumber(0.55 * np.pi, num_decimal_places=2, font_size=17, color=C_RED)
        tk_num.add_updater(lambda d: d.set_value(t_trk.get_value()))
        tk_sep = MathTex(r",\;\; |t_k - 0| =", font_size=17, color=C_GOLD)
        dt_num = DecimalNumber(0.55 * np.pi, num_decimal_places=2, font_size=17, color=C_RED)
        dt_num.add_updater(lambda d: d.set_value(abs(t_trk.get_value())))
        tk_lbl = VGroup(tk_pre, tk_num, tk_sep, dt_num).arrange(RIGHT, buff=0.05).move_to(lb.get_top() + DOWN * 0.88)

        l_bot = rich_zh(r"在 $t=3.10$：原像离 $0$ 远达 $3.10$（$\to \pi\approx 3.14$）！", font_size=14, color=C_RED, weight="BOLD").move_to(lb.get_bottom() + UP * 0.34)

        # Center mapping arrow
        mid_a = Arrow(LEFT * 0.56, RIGHT * 0.56, color=C_GOLD, buff=0, stroke_width=3.6, tip_length=0.18).shift(UP * 0.36)
        mid_t = MathTex(r"\alpha", font_size=20, color=C_GOLD).next_to(mid_a, UP, buff=0.08)
        mid_b = rich_zh(r"$\alpha^{-1}$ 断裂！", font_size=14, color=C_RED, weight="BOLD").next_to(mid_a, DOWN, buff=0.10)

        # Right: Figure-8 curve α(t) = (sin t, sin 2t) with glowing yellow open ball V around origin!
        rb = RoundedRectangle(corner_radius=0.16, width=5.45, height=3.85, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_RED, stroke_width=1.6).move_to(RIGHT * 3.55 + UP * 0.36)
        rt = rich_zh(r"8 字形像 $\alpha(t)=(\sin t,\; \sin 2t)$", font_size=18, color=C_RED, weight="BOLD").move_to(rb.get_top() + DOWN * 0.32)
        rc = rb.get_center() + DOWN * 0.14

        def f8_pt(t: float) -> np.ndarray:
            return rc + np.array([1.72 * np.sin(t), 0.90 * np.sin(2.0 * t), 0.0])

        f8_mob = ParametricFunction(f8_pt, t_range=[-np.pi + 0.02, np.pi - 0.02], color=C_BLUE_LIGHT, stroke_width=3.6)
        ball_v = Circle(radius=0.48, color=C_GOLD, stroke_width=2.2, fill_color=C_GOLD, fill_opacity=0.14).move_to(rc)
        v_lbl = MathTex(r"V", font_size=17, color=C_GOLD).move_to(rc + UP * 0.64 + RIGHT * 0.18)
        dot_0_r = Dot(rc, radius=0.075, color=C_GOLD)
        chord_r = always_redraw(lambda: Line(rc, f8_pt(t_trk.get_value()), color=C_GOLD, stroke_width=3.6))
        dot_tk_r = glowing_dot(f8_pt(0.55 * np.pi), color=C_RED, radius=0.07)
        dot_tk_r.add_updater(lambda m: m.move_to(f8_pt(t_trk.get_value())))

        ax_pre = MathTex(r"\alpha=(", font_size=15, color=C_BLUE_LIGHT)
        ax_num = DecimalNumber(np.sin(0.55 * np.pi), num_decimal_places=2, include_sign=False, font_size=15, color=C_BLUE_LIGHT)
        ax_com = MathTex(r",", font_size=15, color=C_BLUE_LIGHT)
        ay_num = DecimalNumber(np.sin(1.10 * np.pi), num_decimal_places=2, include_sign=True, font_size=15, color=C_BLUE_LIGHT)
        ad_pre = MathTex(r"),\;\|\alpha\|=", font_size=15, color=C_GOLD)
        ad_num = DecimalNumber(
            float(np.hypot(np.sin(0.55 * np.pi), np.sin(1.10 * np.pi))),
            num_decimal_places=2, font_size=15, color=C_GOLD,
        )
        ax_num.add_updater(lambda d: d.set_value(float(np.sin(t_trk.get_value()))))
        ay_num.add_updater(lambda d: d.set_value(float(np.sin(2.0 * t_trk.get_value()))))
        ad_num.add_updater(lambda d: d.set_value(float(np.hypot(np.sin(t_trk.get_value()), np.sin(2.0 * t_trk.get_value())))))
        r_readout = VGroup(ax_pre, ax_num, ax_com, ay_num, ad_pre, ad_num).arrange(RIGHT, buff=0.06)
        ax_com.align_to(ax_num, DOWN).shift(DOWN * 0.03 + LEFT * 0.02)
        ay_num.shift(RIGHT * 0.04)
        _fit_w(r_readout, 5.05)
        r_readout.move_to(rb.get_top() + DOWN * 0.84)

        r_bot = rich_zh(r"在 $t=3.10$：像离原点仅 $0.09$，钻进 $V$！", font_size=14, color=C_GOLD, weight="BOLD").move_to(rb.get_bottom() + UP * 0.34)

        # Bottom algebraic injectivity check + polar plane subtle warning!
        warn_in = VGroup(
            rich_zh(
                r"严格验证：$\sin t_1=\sin t_2,\; \sin 2t_1=\sin 2t_2 \Rightarrow t_1=t_2$（在 $(-\pi,\pi)$ 上单射！），且 $\|\alpha'(t)\|^2 = \cos^2 t + 4\cos^2 2t > 0$（正则！）",
                font_size=14, color=WHITE,
            ),
            rich_zh(
                r"重要区分：极坐标 $(r,\theta)\mapsto(r\cos\theta, r\sin\theta, 0)$ 在 $r=0$ 也不正则，但平面本身仍是正则曲面——只需换 $(x,y)\mapsto(x,y,0)$！",
                font_size=14, color=C_TEAL,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(warn_in, 12.1)
        warn_card = make_info_card(warn_in, border_color=C_TEAL, pad_x=0.30, pad_y=0.14)
        warn_card.move_to(DOWN * 2.30)

        self.play(
            FadeIn(lb, lt, int_line, nbhd_0, end_l, end_r, lbl_ml, lbl_0, lbl_pr, dot_0_l),
            Create(mid_a), FadeIn(mid_t),
            FadeIn(rb, rt), Create(f8_mob), FadeIn(ball_v, v_lbl, dot_0_r),
            run_time=1.15,
        )
        self.play(FadeIn(dist_bar_l, dist_tick_l0, dist_tick_lk, chord_r, dot_tk_l, dot_tk_r, tk_lbl, r_readout), run_time=0.55)

        cap = _swap_caption(
            self, cap,
            r"盯住两边的红线与金线！当 $t_k$ 滑到 $3.10$ 时，左图距离拉长到 $3.10$，右图 $\alpha(3.10)\approx(0.04,-0.08)$ 却贴到原点 $0.09$ 内！",
        )
        self.play(t_trk.animate.set_value(3.10), run_time=4.0, rate_func=smooth)
        self.play(FadeIn(l_bot, r_bot, mid_b), run_time=0.65)
        self.play(Indicate(dt_num, color=C_RED, scale_factor=1.15), Indicate(ad_num, color=C_GOLD, scale_factor=1.15), run_time=0.7)
        self.wait(2.2)

        cap = _swap_caption(
            self, cap,
            r"另注意：定义说的是「存在」好参数化！单个参数化（如极坐标在原点）失效，并不代表曲面本身不是正则曲面！",
        )
        self.play(FadeIn(warn_card, shift=UP * 0.12), run_time=0.85)
        self.wait(2.8)

        for m in (dot_tk_l, dot_tk_r, tk_num, dt_num, ax_num, ay_num, ad_num):
            m.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 7: Proposition 1 (函数图像定理) 证明 + 球极投影相似三角形推导与验算
# ===========================================================================
class Act7SphereAndGraphProofs(Scene):
    def construct(self):
        header = make_header("七、函数图像定理与球极投影严格推导")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"如何不必每次都从头验证三条定义？第一个神器：任意光滑二元函数 $z = f(x, y)$ 的图像自动是正则曲面！",
        )

        # Top card: Proposition 1 (Monge patch) complete 3-line proof!
        p1_t = zh("命题 1（函数图像定理 — Monge Patch）", font_size=19, color=C_GREEN, weight="BOLD")
        p1_s = rich_zh(r"设 $f: U \subset \mathbb{R}^2 \to \mathbb{R}$ 光滑，则图像 $S = \{(x,y,f(x,y))\}$ 为正则曲面。取 $\mathbf{x}(u,v) = (u,\; v,\; f(u,v))$：", font_size=15, color=WHITE)
        p1_row = VGroup(
            rich_zh(r"① 分量 $C^\infty$", font_size=14, color=C_BLUE_LIGHT),
            rich_zh(r"② $\mathbf{x}^{-1}(x,y,z)=(x,y)$ 连续双射", font_size=14, color=C_GREEN),
            VGroup(
                zh("③", font_size=15, color=C_GOLD),
                MathTex(
                    r"\mathbf{x}_u=(1,0,f_u),\;\mathbf{x}_v=(0,1,f_v)\Rightarrow \mathbf{x}_u\wedge\mathbf{x}_v=(-f_u,-f_v,1)\neq\mathbf{0}",
                    font_size=17, color=C_GOLD,
                ),
            ).arrange(RIGHT, buff=0.05),
        ).arrange(RIGHT, buff=0.28)
        _fit_w(p1_row, 12.1)
        p1_ex = rich_zh(
            r"例：抛物面 $f(u,v)=u^2+v^2$ 在 $(1,1)$：$f_u=f_v=2 \;\Rightarrow\; \mathbf{x}_u\wedge\mathbf{x}_v=(-2,-2,1)$，第 3 分量恒为 $1\neq 0$！",
            font_size=13, color=C_TEAL,
        )
        p1_in = VGroup(p1_t, p1_s, p1_row, p1_ex).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(p1_in, 12.1)
        p1_card = make_info_card(p1_in, border_color=C_GREEN, pad_x=0.30, pad_y=0.11)
        p1_card.to_edge(UP, buff=0.80)

        self.play(FadeIn(p1_card[0]), FadeIn(p1_t, p1_s), run_time=0.75)
        self.play(FadeIn(p1_row[0]), run_time=0.45)
        self.play(FadeIn(p1_row[1]), run_time=0.45)
        self.play(FadeIn(p1_row[2]), run_time=0.6)
        self.play(FadeIn(p1_ex, shift=UP * 0.04), run_time=0.55)
        self.wait(1.4)

        # Lower half: Interactive 2D cross-section of Stereographic Projection (left) + Exact Derivation & Numeric Check (right)!
        lb = RoundedRectangle(corner_radius=0.16, width=5.65, height=3.86, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5).move_to(LEFT * 3.45 + DOWN * 0.80)
        lt = rich_zh(r"纵截面（$y=0$）：大小相似直角三角形", font_size=16, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.25)
        oc = lb.get_center() + DOWN * 0.02 + LEFT * 0.65
        rad = 1.02

        circ = Circle(radius=rad, color=C_BLUE_LIGHT, stroke_width=3.0).move_to(oc)
        eq_line = Line(oc + LEFT * 1.32, oc + RIGHT * 2.58, color=AXIS_COLOR, stroke_width=1.8)
        z_line = DashedLine(oc + DOWN * 1.15, oc + UP * 1.24, color=AXIS_COLOR, stroke_width=1.4)
        n_pt = oc + UP * rad
        n_dot = Dot(n_pt, radius=0.06, color=C_RED)
        n_lbl = MathTex(r"N(0,0,1)", font_size=14, color=C_RED).next_to(n_pt, UP + LEFT, buff=0.09)

        rho_trk = ValueTracker(2.00)  # start right at clean Q = (2, 0, 0) <-> P = (4/5, 0, 3/5)!

        def _stereo_pq(r_p: float):
            denom = r_p**2 + 1.0
            px = 2.0 * r_p / denom
            pz = (r_p**2 - 1.0) / denom
            return oc + rad * np.array([px, pz, 0.0]), oc + rad * np.array([r_p, 0.0, 0.0]), pz

        def _stereo_geom():
            P, Q, pz = _stereo_pq(rho_trk.get_value())
            tri_big = Polygon(n_pt, oc, Q, fill_color=C_GOLD, fill_opacity=0.10, stroke_color=C_GOLD, stroke_width=1.4)
            tri_small = Polygon(n_pt, oc + rad * np.array([0.0, pz, 0.0]), P, fill_color=C_GREEN, fill_opacity=0.28, stroke_color=C_GREEN, stroke_width=1.8)
            ray = Line(n_pt, P if pz < 0 else Q, color=C_GOLD, stroke_width=2.6)
            dp = Dot(P, radius=0.065, color=C_GREEN)
            dq = Dot(Q, radius=0.065, color=C_GOLD)
            return VGroup(tri_big, tri_small, ray, dp, dq)

        st_mob = always_redraw(_stereo_geom)
        pl = MathTex(r"P", font_size=14, color=C_GREEN)
        pl.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.03)
        pl.set_z_index(10)
        ql = MathTex(r"Q", font_size=14, color=C_GOLD)
        ql.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.03)
        ql.set_z_index(10)

        def _upd_pl(m):
            P, _, pz = _stereo_pq(rho_trk.get_value())
            if pz < 0:
                m.next_to(P, RIGHT, buff=0.08).shift(DOWN * 0.10)
            else:
                m.next_to(P, UP + RIGHT, buff=0.06)

        def _upd_ql(m):
            _, Q, pz = _stereo_pq(rho_trk.get_value())
            if pz < 0:
                m.next_to(Q, UP + RIGHT, buff=0.06)
            else:
                m.next_to(Q, DOWN, buff=0.07)

        pl.add_updater(_upd_pl)
        ql.add_updater(_upd_ql)
        pl.update()
        ql.update()

        # On-edge exact numeric labels for Q=(2,0,0) <-> P=(4/5,0,3/5)!
        p_ex, q_ex, pz_ex = _stereo_pq(2.0)
        h_ex = oc + rad * np.array([0.0, pz_ex, 0.0])
        lbl_sh = MathTex(r"\tfrac{2}{5}", font_size=14, color=C_GREEN).next_to(0.5 * (n_pt + h_ex), LEFT, buff=0.06)
        lbl_sb = MathTex(r"\tfrac{4}{5}", font_size=14, color=C_GREEN).next_to(0.5 * (h_ex + p_ex), DOWN, buff=0.04)
        lbl_bh = MathTex(r"1", font_size=14, color=C_GOLD).next_to(0.5 * (oc + h_ex), LEFT, buff=0.07)
        lbl_bb = MathTex(r"u=2", font_size=14, color=C_GOLD).move_to(oc + rad * np.array([1.52, 0.0, 0.0]) + DOWN * 0.22)
        lbl_bb.add_background_rectangle(color=C_PANEL_BG, opacity=0.90, buff=0.025)
        lbl_pex = MathTex(r"(\tfrac{4}{5},0,\tfrac{3}{5})", font_size=13, color=C_GREEN).next_to(p_ex, UP + RIGHT, buff=0.05)
        lbl_pex.add_background_rectangle(color=C_PANEL_BG, opacity=0.90, buff=0.025)
        lbl_qex = MathTex(r"(2,0,0)", font_size=13, color=C_GOLD).next_to(q_ex, UP + RIGHT, buff=0.04)
        lbl_qex.add_background_rectangle(color=C_PANEL_BG, opacity=0.90, buff=0.025)
        ex_edge_tags = VGroup(lbl_sh, lbl_sb, lbl_bh, lbl_bb, lbl_pex, lbl_qex).set_z_index(12)

        # Live numeric readout bar at bottom of left box
        st_u_pre = MathTex(r"u=", font_size=14, color=C_GOLD)
        st_u = DecimalNumber(2.0, num_decimal_places=2, font_size=14, color=C_GOLD)
        st_x_pre = MathTex(r"\;\leftrightarrow\;x=", font_size=14, color=C_GREEN)
        st_x = DecimalNumber(0.8, num_decimal_places=2, font_size=14, color=C_GREEN)
        st_z_pre = MathTex(r",\;z=", font_size=14, color=C_GREEN)
        st_z = DecimalNumber(0.6, num_decimal_places=2, include_sign=True, font_size=14, color=C_GREEN)
        st_s_pre = MathTex(r",\;x^2+z^2=", font_size=14, color=C_TEAL)
        st_s = DecimalNumber(1.0, num_decimal_places=2, font_size=14, color=C_TEAL)
        st_u.add_updater(lambda d: d.set_value(rho_trk.get_value()))
        st_x.add_updater(lambda d: d.set_value(2.0 * rho_trk.get_value() / (rho_trk.get_value() ** 2 + 1.0)))
        st_z.add_updater(lambda d: d.set_value((rho_trk.get_value() ** 2 - 1.0) / (rho_trk.get_value() ** 2 + 1.0)))
        st_s.add_updater(lambda d: d.set_value(1.0))
        st_bar = VGroup(st_u_pre, st_u, st_x_pre, st_x, st_z_pre, st_z, st_s_pre, st_s).arrange(RIGHT, buff=0.03)
        _fit_w(st_bar, 5.25)
        st_bar.move_to(lb.get_bottom() + UP * 0.25)

        # Right card: Complete stereographic algebra + numeric round-trip verification!
        rt = rich_zh(r"球极投影仅需 $2$ 张片盖满 $S^2$", font_size=17, color=C_GOLD, weight="BOLD")
        s1 = MathTex(r"\frac{u}{x} = \frac{v}{y} = \frac{1}{1 - z} \;\Longrightarrow\; \pi_N(x,y,z) = \Bigl(\frac{x}{1-z},\;\frac{y}{1-z}\Bigr)", font_size=17, color=WHITE)
        s2 = VGroup(
            rich_zh(r"记 $r^2 = u^2 + v^2 = \frac{x^2+y^2}{(1-z)^2} = \frac{1+z}{1-z}$，反解 $z$：", font_size=13, color=C_MUTED),
            MathTex(r"\mathbf{x}_N(u,v) = \left(\frac{2u}{r^2+1},\;\frac{2v}{r^2+1},\;\frac{r^2-1}{r^2+1}\right)", font_size=20, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        s3 = MathTex(
            r"x^2+y^2+z^2 = \frac{4r^2 + (r^2-1)^2}{(r^2+1)^2} = 1",
            font_size=16, color=C_TEAL,
        )
        # Concrete color-locked numeric verification block!
        num_chk = VGroup(
            rich_zh(r"代入验算 1（看左图边长！）：$Q=(2,0)$，$r^2=4$", font_size=13, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"\mathbf{x}_N(2,0)=\Bigl(\tfrac{4}{5},\,0,\,\tfrac{3}{5}\Bigr),\quad \bigl(\tfrac{4}{5}\bigr)^2+\bigl(\tfrac{3}{5}\bigr)^2=\tfrac{16+9}{25}=1",
                font_size=16, color=C_GREEN,
            ),
            MathTex(
                r"\pi_N\bigl(\tfrac{4}{5},0,\tfrac{3}{5}\bigr)=\Bigl(\frac{4/5}{1-3/5},\,0\Bigr)=\Bigl(\frac{4/5}{2/5},\,0\Bigr)=(2,0)\;\checkmark",
                font_size=16, color=C_GOLD,
            ),
            rich_zh(r"验算 2：$(1,1)\;(r^2=2) \;\leftrightarrow\; \bigl(\tfrac{2}{3},\,\tfrac{2}{3},\,\tfrac{1}{3}\bigr)\;\;(\tfrac{4+4+1}{9}=1)\;\checkmark$", font_size=13, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        r_in = VGroup(rt, s1, s2, s3, num_chk).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        _fit_w(r_in, 6.02)
        if r_in.height > 3.36:
            r_in.scale_to_fit_height(3.36)
        r_box_eq = RoundedRectangle(
            corner_radius=0.16, width=6.55, height=3.86,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.5,
        ).move_to(RIGHT * 3.04 + DOWN * 0.80)
        r_in.move_to(r_box_eq.get_center()).align_to(r_box_eq.get_left() + RIGHT * 0.24, LEFT)
        r_card = VGroup(r_box_eq, r_in)

        cap = _swap_caption(
            self, cap,
            r"看左图绿/金相似直角三角形：当 $Q=(2,0,0)$ 时，绿三角高 $\tfrac{2}{5}$、底 $\tfrac{4}{5}$，金三角高 $1$、底 $2$，比例正好一致！",
        )
        self.play(FadeIn(lb, lt, eq_line, z_line), Create(circ), FadeIn(n_dot, n_lbl, st_mob, st_bar), run_time=1.05)
        self.play(FadeIn(r_card[0]), FadeIn(rt, s1), run_time=0.8)
        self.play(FadeIn(s2, shift=UP * 0.06), run_time=0.85)
        self.play(FadeIn(s3, shift=UP * 0.05), run_time=0.65)
        # Lock on Q=(2,0,0) <-> P=(4/5,0,3/5) with on-edge numeric labels synchronized with arithmetic!
        self.play(FadeIn(ex_edge_tags), FadeIn(num_chk[0], shift=UP * 0.04), run_time=0.75)
        self.play(FadeIn(num_chk[1], shift=UP * 0.04), Indicate(lbl_sb, color=C_GREEN, scale_factor=1.18), run_time=0.75)
        self.play(FadeIn(num_chk[2], shift=UP * 0.04), Indicate(lbl_bb, color=C_GOLD, scale_factor=1.18), run_time=0.75)
        self.wait(1.6)
        self.play(FadeIn(num_chk[3], shift=UP * 0.04), run_time=0.65)
        self.wait(1.0)
        # Then glide dynamically into Southern hemisphere (u=0.50 -> P=(0.80,0,-0.60)) and back to u=2.00!
        cap = _swap_caption(
            self, cap,
            r"拖动 $u$ 实时验算：$u=0.50$ 时落到南半球 $(0.80, 0, -0.60)$，底栏 $x^2+z^2$ 恒等于 $1.00$！补上南极片 $\mathbf{x}_S$ 即盖满 $S^2$。",
        )
        self.play(FadeOut(ex_edge_tags), FadeIn(pl, ql), run_time=0.35)
        self.play(rho_trk.animate.set_value(0.50), run_time=2.2, rate_func=smooth)
        self.wait(1.1)
        self.play(rho_trk.animate.set_value(2.00), run_time=1.8, rate_func=smooth)
        self.wait(1.6)

        for m in (pl, ql, st_u, st_x, st_z, st_s):
            m.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)
