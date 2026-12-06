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

        # Bottom mini live animation inside r_box: unit square (du, dv) -> parallelogram (x_u, x_v) collapsing when angle -> 0!
        ang_trk = ValueTracker(np.deg2rad(68.0))
        po = r_box.get_bottom() + UP * 0.62 + RIGHT * 0.25
        sq_o = r_box.get_bottom() + UP * 0.62 + LEFT * 2.05

        u_sq = Polygon(sq_o, sq_o + RIGHT * 0.72, sq_o + RIGHT * 0.72 + UP * 0.72, sq_o + UP * 0.72,
                       fill_color=C_BLUE, fill_opacity=0.25, stroke_color=C_BLUE_LIGHT, stroke_width=2.0)
        sq_lbl = MathTex(r"du\,dv", font_size=15, color=C_BLUE_LIGHT).move_to(u_sq)
        map_a = Arrow(sq_o + RIGHT * 0.90 + UP * 0.36, po + LEFT * 0.22 + UP * 0.36, color=C_GOLD, buff=0, stroke_width=2.4, tip_length=0.12)
        map_l = MathTex(r"d\mathbf{x}_q", font_size=16, color=C_GOLD).next_to(map_a, UP, buff=0.05)

        def _para_mob():
            a = ang_trk.get_value()
            vu = np.array([1.05, 0.0, 0.0])
            vv = 0.88 * np.array([np.cos(a), np.sin(a), 0.0])
            is_deg = a < 0.14
            col = C_RED if is_deg else C_GREEN
            poly = Polygon(po, po + vu, po + vu + vv, po + vv, fill_color=col, fill_opacity=0.30, stroke_color=col, stroke_width=1.8)
            au = Arrow(po, po + vu, color=C_RED, buff=0, stroke_width=3.0, tip_length=0.12)
            av = Arrow(po, po + vv, color=C_GREEN, buff=0, stroke_width=3.0, tip_length=0.12)
            return VGroup(poly, au, av)

        para_mob = always_redraw(_para_mob)
        area_pre = MathTex(r"\|\mathbf{x}_u \wedge \mathbf{x}_v\| =", font_size=16, color=C_GOLD)
        area_num = DecimalNumber(np.sin(np.deg2rad(68.0)), num_decimal_places=2, font_size=17, color=C_GOLD)
        area_num.add_updater(lambda d: d.set_value(abs(np.sin(ang_trk.get_value()))))
        area_row = VGroup(area_pre, area_num).arrange(RIGHT, buff=0.06).move_to(r_box.get_bottom() + UP * 0.24 + RIGHT * 1.15)

        cap = _swap_caption(
            self, cap,
            r"几何上，$d\mathbf{x}_q$ 单射就是 $\mathbf{x}_u$ 与 $\mathbf{x}_v$ 张成的平行四边形面积 $\|\mathbf{x}_u \wedge \mathbf{x}_v\| > 0$，绝不压扁成一条线！",
        )
        self.play(FadeIn(r_box, rt, j_mat), run_time=0.85)
        self.play(FadeIn(eq_chain[0], shift=UP * 0.05), run_time=0.65)
        self.play(FadeIn(eq_chain[1], shift=UP * 0.05), run_time=0.8)
        self.play(FadeIn(eq_chain[2], shift=UP * 0.05), run_time=0.65)
        self.play(FadeIn(u_sq, sq_lbl, map_a, map_l, para_mob, area_row), run_time=0.75)
        # Collapse parallelogram to 0° -> show singular warning -> bounce back to 68°!
        self.play(ang_trk.animate.set_value(0.04), run_time=1.8, rate_func=smooth)
        self.wait(0.6)
        self.play(ang_trk.animate.set_value(np.deg2rad(68.0)), run_time=1.4, rate_func=smooth)
        self.wait(1.6)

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

        dot_tk_l = glowing_dot(_t_to_l(0.55 * np.pi), color=C_RED, radius=0.07)
        dot_tk_l.add_updater(lambda m: m.move_to(_t_to_l(t_trk.get_value())))
        tk_lbl = MathTex(r"t_k \to \pi^-", font_size=18, color=C_RED).move_to(lc + RIGHT * 1.25 + UP * 0.46)

        l_bot = rich_zh(r"在区间里，$t_k$ 远离 $0$（距离 $\to \pi$）！", font_size=15, color=C_RED, weight="BOLD").move_to(lb.get_bottom() + UP * 0.34)

        # Center mapping arrow
        mid_a = Arrow(LEFT * 0.56, RIGHT * 0.56, color=C_GOLD, buff=0, stroke_width=3.6, tip_length=0.18).shift(UP * 0.36)
        mid_t = MathTex(r"\alpha", font_size=20, color=C_GOLD).next_to(mid_a, UP, buff=0.08)
        mid_b = rich_zh(r"$\alpha^{-1}$ 断裂！", font_size=14, color=C_RED, weight="BOLD").next_to(mid_a, DOWN, buff=0.10)

        # Right: Figure-8 curve α(t) = (sin t, sin 2t) with glowing yellow open ball V around origin!
        rb = RoundedRectangle(corner_radius=0.16, width=5.45, height=3.85, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_RED, stroke_width=1.6).move_to(RIGHT * 3.55 + UP * 0.36)
        rt = rich_zh(r"8 字形像 $\alpha(t)=(\sin t,\; \sin 2t)$", font_size=18, color=C_RED, weight="BOLD").move_to(rb.get_top() + DOWN * 0.32)
        rc = rb.get_center() + UP * 0.02

        def f8_pt(t: float) -> np.ndarray:
            return rc + np.array([1.75 * np.sin(t), 1.02 * np.sin(2.0 * t), 0.0])

        f8_mob = ParametricFunction(f8_pt, t_range=[-np.pi + 0.02, np.pi - 0.02], color=C_BLUE_LIGHT, stroke_width=3.6)
        ball_v = Circle(radius=0.52, color=C_GOLD, stroke_width=2.2, fill_color=C_GOLD, fill_opacity=0.14).move_to(rc)
        v_lbl = MathTex(r"V", font_size=18, color=C_GOLD).move_to(rc + UP * 0.70 + RIGHT * 0.20)
        dot_0_r = Dot(rc, radius=0.075, color=C_GOLD)
        dot_tk_r = glowing_dot(f8_pt(0.55 * np.pi), color=C_RED, radius=0.07)
        dot_tk_r.add_updater(lambda m: m.move_to(f8_pt(t_trk.get_value())))
        r_bot = rich_zh(r"但在 $\mathbb{R}^2$ 中，$\alpha(t_k) \to \alpha(0)$ 钻进 $V$！", font_size=15, color=C_GOLD, weight="BOLD").move_to(rb.get_bottom() + UP * 0.34)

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
        self.play(FadeIn(dot_tk_l, dot_tk_r, tk_lbl), run_time=0.45)

        cap = _swap_caption(
            self, cap,
            r"盯住红点！当 $t_k \to \pi^-$ 滑向区间最右端时，右图 $\alpha(t_k)$ 却一头扎回原点 $\alpha(0)$ —— 逆映射把原点邻域生生撕成两截！",
        )
        self.play(t_trk.animate.set_value(0.985 * np.pi), run_time=3.6, rate_func=smooth)
        self.play(FadeIn(l_bot, r_bot, mid_b), run_time=0.65)
        self.wait(1.1)

        cap = _swap_caption(
            self, cap,
            r"另注意：定义说的是「存在」好参数化！单个参数化（如极坐标在原点）失效，并不代表曲面本身不是正则曲面！",
        )
        self.play(FadeIn(warn_card, shift=UP * 0.12), run_time=0.85)
        self.wait(2.5)

        dot_tk_l.clear_updaters()
        dot_tk_r.clear_updaters()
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
            rich_zh(r"① 分量显然 $C^\infty$", font_size=15, color=C_BLUE_LIGHT),
            rich_zh(r"② $\mathbf{x}^{-1}(x,y,z)=(x,y)$ 连续双射", font_size=15, color=C_GREEN),
            VGroup(
                zh("③", font_size=16, color=C_GOLD),
                MathTex(r"\mathbf{x}_u \wedge \mathbf{x}_v = (-f_u,\; -f_v,\; 1) \neq \mathbf{0}\;\;\blacksquare", font_size=19, color=C_GOLD),
            ).arrange(RIGHT, buff=0.06),
        ).arrange(RIGHT, buff=0.36)
        _fit_w(p1_row, 11.9)
        p1_in = VGroup(p1_t, p1_s, p1_row).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(p1_in, 12.1)
        p1_card = make_info_card(p1_in, border_color=C_GREEN, pad_x=0.30, pad_y=0.13)
        p1_card.to_edge(UP, buff=0.84)

        self.play(FadeIn(p1_card[0]), FadeIn(p1_t, p1_s), run_time=0.75)
        self.play(FadeIn(p1_row[0]), run_time=0.45)
        self.play(FadeIn(p1_row[1]), run_time=0.45)
        self.play(FadeIn(p1_row[2]), run_time=0.55)
        self.wait(1.0)

        # Lower half: Interactive 2D cross-section of Stereographic Projection (left) + Exact Derivation (right)!
        lb = RoundedRectangle(corner_radius=0.16, width=5.40, height=3.88, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5).move_to(LEFT * 3.55 + DOWN * 0.72)
        lt = zh("球极投影纵截面（相似三角形！）", font_size=17, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.28)
        oc = lb.get_center() + DOWN * 0.14 + LEFT * 0.42
        rad = 1.15

        circ = Circle(radius=rad, color=C_BLUE_LIGHT, stroke_width=3.2).move_to(oc)
        eq_line = Line(oc + LEFT * 1.55, oc + RIGHT * 2.55, color=AXIS_COLOR, stroke_width=1.8)
        z_line = DashedLine(oc + DOWN * 1.32, oc + UP * 1.42, color=AXIS_COLOR, stroke_width=1.4)
        n_pt = oc + UP * rad
        n_dot = Dot(n_pt, radius=0.065, color=C_RED)
        n_lbl = MathTex(r"N(0,0,1)", font_size=15, color=C_RED).next_to(n_pt, UL := UP + LEFT, buff=0.06)

        rho_trk = ValueTracker(1.65)  # planar radius r = sqrt(u^2 + v^2)

        def _stereo_pq(r_p: float):
            denom = r_p**2 + 1.0
            px = 2.0 * r_p / denom
            pz = (r_p**2 - 1.0) / denom
            return oc + rad * np.array([px, pz, 0.0]), oc + rad * np.array([r_p, 0.0, 0.0]), pz

        def _stereo_geom():
            P, Q, pz = _stereo_pq(rho_trk.get_value())
            tri_small = Polygon(n_pt, oc + rad * np.array([0.0, pz, 0.0]), P, fill_color=C_GREEN, fill_opacity=0.22, stroke_color=C_GREEN, stroke_width=1.4)
            # Extend golden ray through whichever of P, Q is further from North Pole N!
            ray = Line(n_pt, P if pz < 0 else Q, color=C_GOLD, stroke_width=2.6)
            dp = Dot(P, radius=0.065, color=C_GREEN)
            dq = Dot(Q, radius=0.065, color=C_GOLD)
            return VGroup(tri_small, ray, dp, dq)

        st_mob = always_redraw(_stereo_geom)
        pl = MathTex(r"P(x,y,z)", font_size=14, color=C_GREEN)
        pl.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.035)
        pl.set_z_index(10)
        ql = MathTex(r"Q(u,v,0)", font_size=14, color=C_GOLD)
        ql.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.035)
        ql.set_z_index(10)

        def _upd_pl(m):
            P, _, pz = _stereo_pq(rho_trk.get_value())
            if pz < 0:
                m.next_to(P, RIGHT, buff=0.10).shift(DOWN * 0.13)
            else:
                m.next_to(P, RIGHT, buff=0.08).shift(UP * 0.12)

        def _upd_ql(m):
            _, Q, pz = _stereo_pq(rho_trk.get_value())
            if pz < 0:
                # Southern hemisphere: ray extends downward-right to P, so place Q label ABOVE equator line!
                m.next_to(Q, UP + RIGHT, buff=0.07)
            else:
                m.next_to(Q, DOWN, buff=0.09)

        pl.add_updater(_upd_pl)
        ql.add_updater(_upd_ql)
        pl.update()
        ql.update()

        # Right card: Complete stereographic algebra + check x²+y²+z² = 1!
        rt = rich_zh(r"球极投影仅需 $2$ 张片盖满 $S^2$！", font_size=18, color=C_GOLD, weight="BOLD")
        s1 = MathTex(r"\frac{u}{x} = \frac{v}{y} = \frac{1}{1 - z} \quad\Longrightarrow\quad \pi_N(x,y,z) = \Bigl(\frac{x}{1-z},\;\frac{y}{1-z}\Bigr)", font_size=18, color=WHITE)
        s2 = VGroup(
            rich_zh(r"记 $r^2 = u^2 + v^2 = \frac{x^2+y^2}{(1-z)^2} = \frac{1-z^2}{(1-z)^2} = \frac{1+z}{1-z}$，反解 $z$：", font_size=14, color=C_MUTED),
            MathTex(r"\mathbf{x}_N(u,v) = \left(\frac{2u}{r^2+1},\;\frac{2v}{r^2+1},\;\frac{r^2-1}{r^2+1}\right)", font_size=21, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        s3 = MathTex(
            r"x^2+y^2+z^2 = \frac{4r^2 + (r^2-1)^2}{(r^2+1)^2} = \frac{(r^2+1)^2}{(r^2+1)^2} = 1",
            font_size=18, color=C_TEAL,
        )
        s4 = rich_zh(r"• 补上南极投影 $\mathbf{x}_S$（盖 $S^2\setminus\{S\}$），两张 $C^\infty$ 同胚完美覆盖 $S^2$！", font_size=14, color=C_GREEN)
        r_in = VGroup(rt, s1, s2, s3, s4).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        _fit_w(r_in, 6.20)
        r_box_eq = RoundedRectangle(
            corner_radius=0.16, width=6.72, height=3.88,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.5,
        ).move_to(RIGHT * 2.98 + DOWN * 0.72)
        r_in.move_to(r_box_eq.get_center()).align_to(r_box_eq.get_left() + RIGHT * 0.26, LEFT)
        r_card = VGroup(r_box_eq, r_in)

        cap = _swap_caption(
            self, cap,
            r"顺手推完刚才的球极投影公式：从北极 $N$ 拉一条光线，由绿/大直角三角形相似，三行反解出 $\mathbf{x}_N(u, v)$！",
        )
        self.play(FadeIn(lb, lt, eq_line, z_line), Create(circ), FadeIn(n_dot, n_lbl, st_mob, pl, ql), run_time=1.05)
        self.play(FadeIn(r_card[0]), FadeIn(rt, s1), run_time=0.8)
        self.play(rho_trk.animate.set_value(0.52), run_time=1.8, rate_func=smooth)
        self.play(FadeIn(s2, shift=UP * 0.06), run_time=0.85)
        self.play(rho_trk.animate.set_value(1.85), run_time=1.7, rate_func=smooth)
        self.play(FadeIn(s3, shift=UP * 0.05), run_time=0.75)
        self.play(FadeIn(s4, shift=UP * 0.05), run_time=0.65)
        self.play(Indicate(s2[1], color=C_GOLD, scale_factor=1.03), run_time=0.65)
        self.wait(2.1)

        pl.clear_updaters()
        ql.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)
