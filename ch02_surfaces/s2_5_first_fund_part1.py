r"""
do Carmo《曲线与曲面的微分几何》 §2-5 第一基本形式与面积 — Part 1 (Manim CE 2D)
(The First Fundamental Form; Area)

包含 4 幕：
- Act1IntroMetric:             开篇主标题 + 二维蚂蚁「内蕴尺子」三合一 + 全节 4 步路线图
- Act2DefAndEFG:               定义 1 (第一基本形式 I_p) + 极化恒等式 + E,F,G 展开 + Lagrange 恒等式 + 换坐标变换律
- Act4ClassicEFGPart1:         经典算例（上）：平面笛卡尔 vs 极坐标、圆柱面 (1,0,1)、正螺面 (Helicoid) 逐行求导
- Act6ClassicEFGPart2AndWarn:  经典算例（下）：球面双坐标（球坐标 vs 球极保角）、图像、旋转面/环面 + 三大反例警示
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


def _fixed_w_card(inner: VGroup, width: float, border_color: str, pad_x: float = 0.25, pad_y: float = 0.13) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=0.87,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _top_aligned_card(lines: list, width: float, height: float, border_color: str, pad_x: float = 0.24, pad_y: float = 0.20, buff: float = 0.11) -> VGroup:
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


# ===========================================================================
# Act 1: 开篇主标题 + 二维蚂蚁「内蕴尺子」三合一 + 全节 4 步路线图
# ===========================================================================
class Act1IntroMetric(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-5 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("第一基本形式与面积", font_size=54, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(
            r"\text{The First Fundamental Form;\; Area}",
            font_size=28,
            color=C_MUTED,
        )
        divider = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.48)
        hook = rich_zh(
            r"如果一只二维蚂蚁永远无法离开曲面，它只凭切平面上的内积 $E, F, G$，就能测出弧长、夹角与面积！",
            font_size=22,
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

        # --- Part B: The Intrinsic Ruler Hub (ds^2 -> Arc length / Angle / Area) ---
        header = make_header("一、引言：装在切平面上的「内蕴尺子」")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"§2-4 给曲面每一点配上了切平面 $T_p(S)$；现在把 $\mathbb{R}^3$ 的点积放进去，立刻解锁全部内蕴度量几何！",
        )

        # Top hub card
        hub_in = VGroup(
            rich_zh(r"切平面内积 $\longrightarrow$ 第一基本形式 $I_p(w) = \langle w, w \rangle_p$", font_size=19, color=C_GOLD, weight="BOLD"),
            MathTex(r"ds^2 = E\,du^2 + 2F\,du\,dv + G\,dv^2", font_size=28, color=WHITE),
        ).arrange(DOWN, buff=0.14)
        hub = make_info_card(hub_in, border_color=C_GOLD, pad_x=0.45, pad_y=0.22).move_to(UP * 1.66)

        # Three pillar visual cards below hub
        pw, ph = 3.72, 2.75
        p_specs = [
            ("1. 曲线弧长", r"L = \int \sqrt{E(u')^2+2Fu'v'+G(v')^2}\,dt", C_BLUE_LIGHT, "arc"),
            ("2. 曲线交角", r"\cos\theta = \frac{\langle \alpha', \beta'\rangle}{|\alpha'|\,|\beta'|}", C_GREEN, "angle"),
            ("3. 区域面积", r"A(R) = \iint_Q \sqrt{EG - F^2}\,du\,dv", C_PURPLE, "area"),
        ]
        pillars = VGroup()
        for ttl, eq_s, col, kind in p_specs:
            box = RoundedRectangle(
                corner_radius=0.16, width=pw, height=ph,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.65,
            )
            tm = zh(ttl, font_size=19, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.36)
            ic_c = box.get_center() + UP * 0.08
            if kind == "arc":
                cv = ParametricFunction(
                    lambda t: ic_c + np.array([t, 0.36 * np.sin(1.7 * t), 0]),
                    t_range=[-1.15, 1.15], color=C_BLUE_LIGHT, stroke_width=3.5,
                )
                pts = VGroup(
                    glowing_dot(ic_c + np.array([-1.15, 0.36 * np.sin(-1.955), 0]), C_GOLD, 0.05),
                    glowing_dot(ic_c + np.array([1.15, 0.36 * np.sin(1.955), 0]), C_GOLD, 0.05),
                )
                icon = VGroup(cv, pts)
            elif kind == "angle":
                o_a = ic_c + np.array([-0.55, -0.32, 0])
                v1 = Arrow(o_a, o_a + np.array([1.45, 0.14, 0]), color=C_BLUE_LIGHT, buff=0, stroke_width=3.0, tip_length=0.14)
                v2 = Arrow(o_a, o_a + np.array([0.85, 0.92, 0]), color=C_GREEN, buff=0, stroke_width=3.0, tip_length=0.14)
                arc_m = Arc(radius=0.48, start_angle=np.arctan2(0.14, 1.45), angle=np.arctan2(0.92, 0.85) - np.arctan2(0.14, 1.45),
                            arc_center=o_a, color=C_GOLD, stroke_width=2.6)
                th_l = MathTex(r"\theta", font_size=18, color=C_GOLD).move_to(o_a + np.array([0.62, 0.34, 0]))
                icon = VGroup(v1, v2, arc_m, th_l, Dot(o_a, radius=0.05, color=WHITE))
            else:
                o_p = ic_c + np.array([-0.75, -0.36, 0])
                u_s = np.array([1.22, 0.12, 0])
                v_s = np.array([0.46, 0.72, 0])
                pg = Polygon(o_p, o_p + u_s, o_p + u_s + v_s, o_p + v_s,
                             color=C_PURPLE, fill_color=C_PURPLE, fill_opacity=0.28, stroke_width=2.2)
                au = Arrow(o_p, o_p + u_s, color=C_BLUE_LIGHT, buff=0, stroke_width=2.6, tip_length=0.12)
                av = Arrow(o_p, o_p + v_s, color=C_GREEN, buff=0, stroke_width=2.6, tip_length=0.12)
                da_l = MathTex(r"dA", font_size=17, color=C_GOLD).move_to(pg.get_center())
                icon = VGroup(pg, au, av, da_l)

            eq_m = _fit_w(MathTex(eq_s, font_size=17, color=WHITE), pw - 0.36).move_to(box.get_bottom() + UP * 0.44)
            pillars.add(VGroup(box, tm, icon, eq_m))

        pillars.arrange(RIGHT, buff=0.38).move_to(DOWN * 1.12)
        spokes = VGroup(*[
            Arrow(hub.get_bottom() + np.array([(i - 1) * 1.45, 0, 0]), pillars[i].get_top(),
                  color=C_GOLD, buff=0.10, stroke_width=2.8, tip_length=0.15)
            for i in range(3)
        ])

        self.play(FadeIn(hub, shift=DOWN * 0.12), run_time=0.85)
        for i in range(3):
            self.play(Create(spokes[i]), FadeIn(pillars[i], shift=UP * 0.14), run_time=0.62)
        self.wait(1.5)

        # --- Part C: 4-step section roadmap ---
        self.play(FadeOut(hub, spokes, pillars), run_time=0.48)

        road_title = zh("本节核心路线图", font_size=28, color=C_GOLD, weight="BOLD").move_to(UP * 2.08)
        steps = [
            ("01", "定义与 $E,F,G$", r"EG - F^2 = |\mathbf{x}_u\wedge\mathbf{x}_v|^2", "极化恒等式与正定性\n换坐标合同变换律", C_GOLD),
            ("02", "经典曲面图谱", r"\text{Plane / Cyl / Helicoid}", "正螺面、球面双坐标\n旋转面、环面与反例", C_BLUE_LIGHT),
            ("03", "弧长、交角与航线", r"L = \frac{\pi}{\cos\beta} < \infty", "等角航线严格积分\n无穷多圈却有限航程", C_GREEN),
            ("04", "面积与阿基米德", r"4\pi^2 a r,\;\; 2\pi R\Delta z", "坐标无关性严格证明\n环面与球柱等积定理", C_PURPLE),
        ]
        cards = VGroup()
        for num, ttl, eq_s, desc, col in steps:
            box = RoundedRectangle(
                corner_radius=0.17, width=2.92, height=3.15,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            n_m = MathTex(num, font_size=34, color=col).move_to(box.get_top() + DOWN * 0.45)
            t_m = _fit_w(rich_zh(ttl, font_size=18, color=WHITE, weight="BOLD") if "$" in ttl else zh(ttl, font_size=18, color=WHITE, weight="BOLD"), 2.55)
            t_m.next_to(n_m, DOWN, buff=0.18)
            e_m = _fit_w(MathTex(eq_s, font_size=18, color=col), 2.58).move_to(box.get_center() + DOWN * 0.16)
            d_m = _fit_w(rich_zh(desc, font_size=14, color=C_MUTED, aligned_edge=ORIGIN), 2.60).move_to(box.get_bottom() + UP * 0.62)
            cards.add(VGroup(box, n_m, t_m, e_m, d_m))
        cards.arrange(RIGHT, buff=0.38).move_to(DOWN * 0.12)
        arrows = VGroup(*[
            Arrow(cards[i].get_right() + RIGHT * 0.03, cards[i + 1].get_left() + LEFT * 0.03,
                  color=C_GOLD, buff=0, stroke_width=2.6, tip_length=0.14)
            for i in range(3)
        ])

        cap = _swap_caption(
            self, cap,
            r"这是整本微分几何中「黎曼度量」的正式起点：先从严格定义与 $E, F, G$ 的代数性质讲起！",
        )
        self.play(FadeIn(road_title, shift=DOWN * 0.10), run_time=0.42)
        for i, c in enumerate(cards):
            if i == 0:
                self.play(FadeIn(c, shift=UP * 0.16), run_time=0.42)
            else:
                self.play(Create(arrows[i - 1]), FadeIn(c, shift=UP * 0.16), run_time=0.42)
        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 2: 定义 1 (第一基本形式 I_p) + E,F,G 展开 + Lagrange 恒等式 + 换坐标
# ===========================================================================
class Act2DefAndEFG(Scene):
    def construct(self):
        header = make_header(r"二、定义 1：第一基本形式 $I_p$ 与高斯系数 $E,F,G$")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"把 $\mathbb{R}^3$ 的标准欧氏内积限制到切平面 $T_p(S)$ 上，它对应的正定二次型就是第一基本形式 $I_p$！",
        )

        # Top Definition 1 card
        def_in = VGroup(
            rich_zh(r"定义 1（第一基本形式 · First Fundamental Form，do Carmo §2-5）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"二次型 $I_p: T_p(S) \to \mathbb{R}$ 定义为 $I_p(w) := \langle w, w \rangle_p = |w|^2 \ge 0$（且 $I_p(w)=0 \iff w=\mathbf{0}$）。",
                font_size=15, color=WHITE,
            ),
            rich_zh(
                r"由极化恒等式 $\langle w_1, w_2\rangle_p = \frac{1}{4}\bigl(I_p(w_1+w_2) - I_p(w_1-w_2)\bigr)$，$I_p$ 与内积 $\langle\cdot,\cdot\rangle_p$ 互相唯一决定！",
                font_size=14, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(def_in, 11.8)
        def_card = make_info_card(def_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.14).to_edge(UP, buff=0.88)
        self.play(FadeIn(def_card, shift=DOWN * 0.10), run_time=0.85)

        # Left column: Step-by-step bilinear expansion into E, F, G + classical ds^2
        lw = 6.18
        exp_lines = [
            rich_zh(r"局部坐标展开（自然基 $\{\mathbf{x}_u, \mathbf{x}_v\}$）", font_size=16, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"设 $w = \alpha'(0) = u'\,\mathbf{x}_u(q) + v'\,\mathbf{x}_v(q) \in T_p(S)$：", font_size=13.5, color=C_MUTED),
            MathTex(
                r"I_p(w) = \langle u'\mathbf{x}_u + v'\mathbf{x}_v,\; u'\mathbf{x}_u + v'\mathbf{x}_v \rangle_p",
                font_size=18, color=WHITE,
            ),
            MathTex(
                r"= \underbrace{\langle \mathbf{x}_u, \mathbf{x}_u \rangle}_{E}\,(u')^2"
                r" + 2\underbrace{\langle \mathbf{x}_u, \mathbf{x}_v \rangle}_{F}\,u'v'"
                r" + \underbrace{\langle \mathbf{x}_v, \mathbf{x}_v \rangle}_{G}\,(v')^2",
                font_size=18.5, color=C_GOLD,
            ),
            Line(LEFT * 2.6, RIGHT * 2.6, color=C_PANEL_BORDER, stroke_width=1.0),
            MathTex(
                r"E = |\mathbf{x}_u|^2,\qquad F = \langle \mathbf{x}_u,\mathbf{x}_v\rangle,\qquad G = |\mathbf{x}_v|^2",
                font_size=18, color=C_BLUE_LIGHT,
            ),
            MathTex(
                r"I_p(w) = \begin{pmatrix} u' & v' \end{pmatrix} \begin{pmatrix} E & F \\ F & G \end{pmatrix} \begin{pmatrix} u' \\ v' \end{pmatrix},"
                r"\quad ds^2 = E\,du^2 + 2F\,du\,dv + G\,dv^2",
                font_size=15.5, color=C_GREEN,
            ),
            rich_zh(r"• $E, F, G \in C^\infty(U)$；特别地，$F \equiv 0 \iff$ 坐标网处处正交！", font_size=13, color="#CBD5E1"),
        ]
        l_card = _top_aligned_card(exp_lines, lw, 4.18, C_BLUE_LIGHT, pad_x=0.26, pad_y=0.20, buff=0.14).move_to(LEFT * 3.28 + DOWN * 0.62)

        # Right column: Two stacked equal-width cards (Lagrange identity + Tensor transformation law)
        rw = 6.02
        lag_in = VGroup(
            rich_zh(r"核心恒等式：正定性与 §1-4 Lagrange 恒等式", font_size=15.5, color=C_GREEN, weight="BOLD"),
            MathTex(
                r"EG - F^2 = |\mathbf{x}_u|^2|\mathbf{x}_v|^2 - \langle \mathbf{x}_u,\mathbf{x}_v\rangle^2 = |\mathbf{x}_u \wedge \mathbf{x}_v|^2 > 0",
                font_size=17, color=C_GREEN,
            ),
            rich_zh(r"由正则性 $\mathbf{x}_u\wedge\mathbf{x}_v \neq \mathbf{0}$ 立刻得：", font_size=13, color=WHITE),
            MathTex(r"E > 0,\qquad G > 0,\qquad \det g = EG - F^2 > 0", font_size=17, color=C_GOLD),
            rich_zh(r"故对称矩阵 $g = \begin{pmatrix}E&F\\F&G\end{pmatrix}$ 在每点严格正定！", font_size=13, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        r_top = _fixed_w_card(lag_in, rw, C_GREEN, pad_y=0.14)

        tr_in = VGroup(
            rich_zh(r"换坐标变换律（$h = \mathbf{x}^{-1}\circ\mathbf{y}: (\xi,\eta)\mapsto(u,v)$）", font_size=15.5, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"由 $\begin{pmatrix}u'\\v'\end{pmatrix} = J_h\begin{pmatrix}\xi'\\\eta'\end{pmatrix}$ 代入 $I_p(w) = [w]^T g [w]$：", font_size=12.5, color=WHITE),
            MathTex(
                r"\tilde{g} = \begin{pmatrix}\tilde{E}&\tilde{F}\\\tilde{F}&\tilde{G}\end{pmatrix} = J_h^T \begin{pmatrix}E&F\\F&G\end{pmatrix} J_h",
                font_size=18, color="#E9D5FF",
            ),
            MathTex(
                r"\det\tilde{g} = (\det J_h)^2 \det g \;\Longrightarrow\; \sqrt{\tilde{E}\tilde{G}-\tilde{F}^2} = |\det J_h|\,\sqrt{EG-F^2}",
                font_size=15, color=C_TEAL,
            ),
            rich_zh(r"$E,F,G$ 随坐标改变，但 $I_p(w)$ 本身与坐标无关！", font_size=12.5, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        r_bot = _fixed_w_card(tr_in, rw, C_PURPLE, pad_y=0.14)

        VGroup(r_top, r_bot).arrange(DOWN, buff=0.20).move_to(RIGHT * 3.22 + DOWN * 0.62)

        self.play(FadeIn(l_card[0]), FadeIn(l_card[1][0]), FadeIn(l_card[1][1]), FadeIn(l_card[1][2]), run_time=0.85)
        self.play(FadeIn(l_card[1][3], shift=UP * 0.06), run_time=0.85)
        self.play(Indicate(l_card[1][3], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.play(FadeIn(l_card[1][4], l_card[1][5], l_card[1][6], l_card[1][7], shift=UP * 0.06), run_time=0.85)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"由 §1-4 的 Lagrange 恒等式，$EG - F^2$ 恰好等于 $|\mathbf{x}_u\wedge\mathbf{x}_v|^2 > 0$——正则性直接保证了度量矩阵严格正定！",
        )
        self.play(FadeIn(r_top, shift=LEFT * 0.12), run_time=0.9)
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"换坐标时矩阵按合同变换 $\tilde{g} = J_h^T g J_h$ 改变，取行列式开根号立刻多出 $|\det J_h|$——正是面积换元因子！",
        )
        self.play(FadeIn(r_bot, shift=LEFT * 0.12), run_time=0.95)
        self.play(Indicate(tr_in[3], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 4: 经典算例（上）— 平面(笛卡尔/极坐标)、圆柱面、正螺面 (Helicoid)
# ===========================================================================
class Act4ClassicEFGPart1(Scene):
    def construct(self):
        header = make_header(r"四、经典 $E, F, G$ 算例（上）：平面、圆柱与正螺面")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"亲手计算 do Carmo 原书前三组最经典的曲面！特别留意「同一曲面换坐标」与「不同曲面同度量」的强烈对比！",
        )

        cw, ch = 4.02, 4.92

        # Card 1: Plane (Cartesian vs Polar)
        c1_lines = [
            rich_zh(r"例 1：平面 $\mathbb{R}^2$（两套坐标）", font_size=16, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"(a) 笛卡尔坐标（标准正交 $\mathbf{w}_1,\mathbf{w}_2$）：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}(u,v)=p_0+u\mathbf{w}_1+v\mathbf{w}_2", font_size=15, color=WHITE),
            MathTex(r"\mathbf{x}_u=\mathbf{w}_1,\;\;\mathbf{x}_v=\mathbf{w}_2", font_size=15, color=C_BLUE_LIGHT),
            MathTex(r"E=1,\;\;F=0,\;\;G=1", font_size=17, color=C_GOLD),
            MathTex(r"ds^2 = du^2 + dv^2", font_size=16, color=WHITE),
            Line(LEFT * 1.65, RIGHT * 1.65, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"(b) 极坐标（$r > 0$）：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{y}(r,\theta)=(r\cos\theta,\,r\sin\theta,\,0)", font_size=14.5, color=WHITE),
            MathTex(r"\mathbf{y}_r=(\cos\theta,\sin\theta,0)", font_size=13.5, color=C_BLUE_LIGHT),
            MathTex(r"\mathbf{y}_\theta=(-r\sin\theta,r\cos\theta,0)", font_size=13.5, color=C_GREEN),
            MathTex(r"E=1,\;\;F=0,\;\;G=r^2", font_size=17, color=C_GOLD),
            MathTex(r"ds^2 = dr^2 + r^2\,d\theta^2", font_size=16, color=C_TEAL),
            rich_zh(r"例：$r=2\Rightarrow G=4$，$d\theta$ 拉长 $2$ 倍！", font_size=12, color=C_GOLD),
        ]
        card1 = _top_aligned_card(c1_lines, cw, ch, C_BLUE_LIGHT, pad_x=0.22, pad_y=0.20, buff=0.105)

        # Card 2: Circular Cylinder C
        c2_lines = [
            rich_zh(r"例 2：单位圆柱面 $C$", font_size=16, color=C_GREEN, weight="BOLD"),
            rich_zh(r"标准参数化（$u\in(0,2\pi),\; v\in\mathbb{R}$）：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}(u,v)=(\cos u,\,\sin u,\,v)", font_size=15.5, color=WHITE),
            rich_zh(r"求一阶偏导：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}_u=(-\sin u,\,\cos u,\,0)", font_size=15, color=C_BLUE_LIGHT),
            MathTex(r"\mathbf{x}_v=(0,\,0,\,1)", font_size=15, color=C_GREEN),
            rich_zh(r"计算点积 $E, F, G$：", font_size=12.5, color=C_MUTED),
            MathTex(r"E = \sin^2 u + \cos^2 u = 1", font_size=15.5, color=WHITE),
            MathTex(r"F = 0 + 0 + 0 = 0", font_size=15.5, color=WHITE),
            MathTex(r"G = 0 + 0 + 1 = 1", font_size=15.5, color=WHITE),
            MathTex(r"ds^2 = du^2 + dv^2\;\;(!)", font_size=18, color=C_GOLD),
            Line(LEFT * 1.65, RIGHT * 1.65, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"震撼发现：与平面拥有完全相同的 $I_p$！" + "\n" + r"二维蚂蚁在局部无法区分圆柱与平面！", font_size=12.5, color=C_GREEN, aligned_edge=LEFT),
        ]
        card2 = _top_aligned_card(c2_lines, cw, ch, C_GREEN, pad_x=0.22, pad_y=0.20, buff=0.115)

        # Card 3: Helicoid (do Carmo Example 3)
        c3_lines = [
            rich_zh(r"例 3：正螺面（Helicoid）", font_size=16, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"螺旋楼梯面（常数 $a \neq 0$）：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}(u,v)=(v\cos u,\,v\sin u,\,au)", font_size=15, color=WHITE),
            rich_zh(r"求一阶偏导：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}_u=(-v\sin u,\,v\cos u,\,a)", font_size=14.8, color="#FF8E8E"),
            MathTex(r"\mathbf{x}_v=(\cos u,\,\sin u,\,0)", font_size=14.8, color=C_GREEN),
            rich_zh(r"逐项点积验算：", font_size=12.5, color=C_MUTED),
            MathTex(r"E = v^2(\sin^2 u+\cos^2 u)+a^2 = v^2+a^2", font_size=14.2, color=WHITE),
            MathTex(r"F = -v\sin u\cos u + v\cos u\sin u = 0", font_size=14.2, color="#5EEAD4"),
            MathTex(r"G = \cos^2 u + \sin^2 u = 1", font_size=15, color=WHITE),
            MathTex(r"ds^2 = (v^2+a^2)\,du^2 + dv^2", font_size=16.5, color=C_GOLD),
            MathTex(r"EG - F^2 = v^2 + a^2 \ge a^2 > 0", font_size=14.5, color="#E9D5FF"),
            rich_zh(r"例 $a=1$：$v=0\Rightarrow E=1$；$v=3\Rightarrow E=10$（一圈长 $2\pi\sqrt{10}\approx 19.9$）", font_size=11.2, color=C_GOLD),
        ]
        card3 = _top_aligned_card(c3_lines, cw, ch, C_PURPLE, pad_x=0.22, pad_y=0.20, buff=0.105)

        row = VGroup(card1, card2, card3).arrange(RIGHT, buff=0.28).move_to(DOWN * 0.14)

        self.play(FadeIn(card1[0]), FadeIn(*card1[1][:6]), run_time=0.8)
        self.play(FadeIn(*card1[1][6:], shift=UP * 0.04), run_time=0.8)
        self.wait(1.3)

        cap = _swap_caption(
            self, cap,
            r"例 2 太惊人了：圆柱面算出的 $ds^2 = du^2 + dv^2$ 与平坦平面一模一样——因为纸张卷成圆柱时「只弯不拉」！",
        )
        self.play(FadeIn(card2[0]), FadeIn(*card2[1][:6]), run_time=0.8)
        self.play(FadeIn(*card2[1][6:], shift=UP * 0.04), run_time=0.85)
        self.play(Indicate(card2[1][10], color=C_GOLD, scale_factor=1.06), run_time=0.55)
        self.wait(1.3)

        cap = _swap_caption(
            self, cap,
            r"例 3（正螺面）：取 $a=1$，中心轴 $v=0$ 时 $E=1$，外缘 $v=3$ 时 $E=10$，一圈螺线长 $2\pi\sqrt{10}\approx 19.9$！",
        )
        self.play(FadeIn(card3[0]), FadeIn(*card3[1][:6]), run_time=0.8)
        self.play(FadeIn(*card3[1][6:], shift=UP * 0.04), run_time=0.85)
        self.play(Indicate(card3[1][10], color=C_GOLD, scale_factor=1.05), run_time=0.55)
        self.wait(2.2)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 6: 经典算例（下）：球面双坐标、图像、旋转面/环面 + 三大警示/反例
# ===========================================================================
class Act6ClassicEFGPart2AndWarn(Scene):
    def construct(self):
        header = make_header(r"六、经典 $E,F,G$ 算例（下）与三大反例警示")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"再看球面 $S^2$ 的两套坐标、显式函数图像与旋转面/环面——它们都是后续计算弧长、面积与曲率的黄金公式！",
        )

        # ---- Top Row: 3 equal-height cards ----
        tw, th = 4.02, 3.30

        s_lines = [
            rich_zh(r"例 4：单位球面 $S^2$（双坐标）", font_size=15, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"\mathbf{x}=(\sin\theta\cos\varphi,\,\sin\theta\sin\varphi,\,\cos\theta)", font_size=12.0, color=WHITE),
            MathTex(r"\mathbf{x}_\theta=(\cos\theta\cos\varphi,\cos\theta\sin\varphi,-\sin\theta)", font_size=10.8, color=C_MUTED),
            MathTex(r"\mathbf{x}_\varphi=(-\sin\theta\sin\varphi,\sin\theta\cos\varphi,0)", font_size=11.0, color=C_MUTED),
            MathTex(r"E=1,\;\;F=0,\;\;G=\sin^2\theta", font_size=14.8, color=C_GOLD),
            rich_zh(r"例 $\theta=30^\circ$：$G=\tfrac{1}{4}$，纬圈长 $=2\pi\cdot\tfrac{1}{2}=\pi$", font_size=11.2, color=C_BLUE_LIGHT),
            Line(LEFT * 1.6, RIGHT * 1.6, color=C_PANEL_BORDER, stroke_width=1.0),
            MathTex(r"\mathbf{x}_N=\tfrac{(2u,\,2v,\,r^2-1)}{r^2+1}\;\Rightarrow\;E=G=\tfrac{4}{(r^2+1)^2},\;F=0", font_size=12.0, color=C_TEAL),
        ]
        tc1 = _top_aligned_card(s_lines, tw, th, C_BLUE_LIGHT, pad_x=0.20, pad_y=0.14, buff=0.075)

        g_lines = [
            rich_zh(r"例 5：函数图像 $z = f(x, y)$", font_size=15.5, color=C_GREEN, weight="BOLD"),
            MathTex(r"\mathbf{x}_x=(1,0,f_x),\;\;\mathbf{x}_y=(0,1,f_y)", font_size=14, color=WHITE),
            MathTex(r"E = 1 + f_x^2,\quad F = f_x f_y,\quad G = 1 + f_y^2", font_size=13.5, color=C_GREEN),
            rich_zh(r"计算行列式 $EG - F^2$（交叉项消掉！）：", font_size=12, color=C_MUTED),
            MathTex(r"(1+f_x^2)(1+f_y^2) - f_x^2 f_y^2", font_size=14.5, color=WHITE),
            MathTex(r"= 1 + f_x^2 + f_y^2", font_size=18, color=C_GOLD),
            MathTex(r"\sqrt{EG-F^2} = \sqrt{1+f_x^2+f_y^2}", font_size=15.5, color=C_GOLD),
        ]
        tc2 = _top_aligned_card(g_lines, tw, th, C_GREEN, pad_x=0.22, pad_y=0.18, buff=0.115)

        r_lines = [
            rich_zh(r"例 6：旋转面与环面 $T^2$", font_size=15, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\mathbf{x}=\bigl(f(v)\cos u,\,f(v)\sin u,\,g(v)\bigr)", font_size=12.5, color=WHITE),
            MathTex(r"\mathbf{x}_u=(-f\sin u,f\cos u,0),\;\mathbf{x}_v=(f'\cos u,f'\sin u,g')", font_size=10.5, color=C_MUTED),
            MathTex(r"E = f(v)^2,\;\; F = 0,\;\; G = (f')^2+(g')^2", font_size=12.8, color="#E9D5FF"),
            Line(LEFT * 1.6, RIGHT * 1.6, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"环面（$f=a+r\cos v,\,g=r\sin v$）：", font_size=11.5, color=C_MUTED),
            MathTex(r"E=(a+r\cos v)^2,\;\; F=0,\;\; G=r^2", font_size=13.5, color=C_GOLD),
            MathTex(r"\sqrt{EG-F^2} = r(a+r\cos v)", font_size=14.2, color=C_TEAL),
            rich_zh(r"例 $a=3,r=1,v=0$：$E=16,G=1,\sqrt{EG}=4$", font_size=11.0, color=C_GOLD),
        ]
        tc3 = _top_aligned_card(r_lines, tw, th, C_PURPLE, pad_x=0.20, pad_y=0.14, buff=0.072)

        top_row = VGroup(tc1, tc2, tc3).arrange(RIGHT, buff=0.28).move_to(UP * 0.88)

        self.play(FadeIn(tc1, shift=UP * 0.14), run_time=0.85)
        self.play(FadeIn(tc2, shift=UP * 0.14), run_time=0.85)
        self.play(FadeIn(tc3, shift=UP * 0.14), run_time=0.85)
        self.wait(1.0)

        # ---- Bottom Banner: 3 Warnings / Counterexamples ----
        bw = 12.62
        warn_ttl = zh("三大必记反例与概念警示", font_size=16, color=C_RED, weight="BOLD")
        w_cols = VGroup(
            rich_zh(r"1. 退化奇点（$EG-F^2=0$）：" + "\n" + r"极坐标 $r=0$ 或球面 $\theta=0,\pi$ 处 $G=0$，矩阵奇异，非正则参数点！", font_size=12.5, color=WHITE, aligned_edge=LEFT),
            rich_zh(r"2. 不定二次型（非欧氏曲面）：" + "\n" + r"如狭义相对论 $du^2 - dv^2$，$EG-F^2=-1<0$，绝非 $\mathbb{R}^3$ 曲面的 $I_p$！", font_size=12.5, color=WHITE, aligned_edge=LEFT),
            rich_zh(r"3. 同 $I_p \not\Rightarrow$ 刚体全等：" + "\n" + r"平面与圆柱同为 $du^2+dv^2$；外蕴弯曲需第 3 章第二基本形式 $II_p$！", font_size=12.5, color=C_GOLD, aligned_edge=LEFT),
        )
        for wc in w_cols:
            _fit_w(wc, 3.85)
        w_cols.arrange(RIGHT, buff=0.28, aligned_edge=UP)
        warn_in = VGroup(warn_ttl, w_cols).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        warn_card = _fixed_w_card(warn_in, bw, C_RED, pad_x=0.26, pad_y=0.16).move_to(DOWN * 1.76)

        cap = _swap_caption(
            self, cap,
            r"特别注意：球极投影满足 $E = G,\; F = 0$（保角！）；函数图像的 $f_x^2 f_y^2$ 完美消去，直接还原了高数面积微元！",
        )
        self.play(Indicate(tc2[1][6], color=C_GOLD, scale_factor=1.05), run_time=0.6)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"反例警示：$EG-F^2=0$ 是参数奇点，$du^2-dv^2$ 非欧氏曲面，且相同 $I_p$ 未必刚体全等（外蕴弯曲需第 3 章 $II_p$）！",
        )
        self.play(FadeIn(warn_card, shift=UP * 0.14), run_time=0.9)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)
