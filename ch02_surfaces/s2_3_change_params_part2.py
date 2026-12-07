"""
do Carmo《曲线与曲面的微分几何》 §2-3 参数变换与曲面上的可微函数 — Part 2 (Manim CE 2D)
(Change of Parameters; Differentiable Functions on Surfaces)

包含 4 幕：
- Act8DiffFuncAndInvariance:  Definition 1 (曲面可微函数) + 良定义性证明 + 临界点坐标不变性 + 外围限制原则
- Act10DistAndAbsZCalc:       球面北极距离 |p-N|² vs |p-N| 精确验算与截面对比 + 神例 f=|z| 在 S² 与抛物面上的命运
- Act11SurfaceMapsAndDiffeo:  Definition 2 & 3 (曲面间可微映射与微分同胚) + 双换图 + 外围限制 F₂⁻¹ + 四层等价阶梯
- Act13OutroAndManifold:      通向抽象微分流形的桥梁 + 全节 4 卡片核心总结 + §2-4 切平面与映射的微分预告
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
    Circle,
    Create,
    CubicBezier,
    CurvedArrow,
    DOWN,
    DashedLine,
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
# Act 8: Definition 1 (曲面上的可微函数) + 良定义性 + 临界点坐标不变性
# ===========================================================================
class Act8DiffFuncAndInvariance(Scene):
    def construct(self):
        header = make_header(r"八、定义 1：曲面上的可微函数与坐标无关性")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"有了命题 1 的保驾护航，我们终于可以把整个多元微积分正式搬到弯曲的正则曲面 $S$ 上了！",
        )

        # Top definition card
        def_in = VGroup(
            rich_zh(r"定义 1（曲面上的可微函数 · do Carmo §2-3）", font_size=19, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $f: V \subset S \to \mathbb{R}$ 定义在 $S$ 的开子集 $V$ 上。称 $f$ 在 $p \in V$ 处可微（$C^\infty$），",
                font_size=16, color=WHITE,
            ),
            rich_zh(
                r"若存在含 $p$ 的参数化 $\mathbf{x}: U \subset \mathbb{R}^2 \to S$（$\mathbf{x}(U)\subset V$），使拉回函数 $f \circ \mathbf{x}: U \to \mathbb{R}$ 在 $\mathbf{x}^{-1}(p)$ 处可微。",
                font_size=16, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(def_in, 11.8)
        def_card = make_info_card(def_in, border_color=C_GOLD, pad_x=0.34, pad_y=0.17).to_edge(UP, buff=0.86)
        self.play(FadeIn(def_card, shift=DOWN * 0.12), run_time=0.85)

        # Left side: Pullback commutative triangle/diamond diagram
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.65, height=4.15,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.55 + DOWN * 0.62)
        lc = l_box.get_center()

        # Nodes: V \subset S (top-center), R (right), U (bottom-left), \tilde{U} (bottom-mid)
        s_node = ParametricFunction(
            lambda t: lc + np.array([-0.55 + 1.05 * np.cos(t), 1.02 + 0.46 * np.sin(t), 0]),
            t_range=[0, 2 * np.pi], color=C_GOLD, stroke_width=2.2,
            fill_color=C_GOLD, fill_opacity=0.18,
        )
        s_txt = MathTex(r"W \subset V \subset S", font_size=17, color=C_GOLD).move_to(s_node)

        r_node = RoundedRectangle(
            corner_radius=0.12, width=1.10, height=0.72,
            fill_color=C_GREEN, fill_opacity=0.20, stroke_color=C_GREEN, stroke_width=1.8,
        ).move_to(lc + np.array([1.88, 1.02, 0]))
        r_txt = MathTex(r"\mathbb{R}", font_size=26, color=C_GREEN).move_to(r_node)

        u_node = RoundedRectangle(
            corner_radius=0.12, width=1.45, height=0.80,
            fill_color=C_BLUE, fill_opacity=0.20, stroke_color=C_BLUE, stroke_width=1.8,
        ).move_to(lc + np.array([-1.75, -0.50, 0]))
        u_txt = MathTex(r"U\;(u,v)", font_size=17, color=C_BLUE_LIGHT).move_to(u_node)

        ut_node = RoundedRectangle(
            corner_radius=0.12, width=1.52, height=0.80,
            fill_color=C_PURPLE, fill_opacity=0.22, stroke_color=C_PURPLE, stroke_width=1.8,
        ).move_to(lc + np.array([0.82, -0.50, 0]))
        ut_txt = MathTex(r"\tilde{U}\;(\xi,\eta)", font_size=17, color="#E9D5FF").move_to(ut_node)

        af = Arrow(s_node.get_right(), r_node.get_left(), color=C_GREEN, buff=0.08, stroke_width=2.6, tip_length=0.14)
        af_l = MathTex(r"f", font_size=21, color=C_GREEN).next_to(af, UP, buff=0.05)

        ax = Arrow(u_node.get_top(), s_node.get_bottom() + LEFT * 0.36, color=C_BLUE_LIGHT, buff=0.08, stroke_width=2.6, tip_length=0.14)
        ax_l = MathTex(r"\mathbf{x}", font_size=21, color=C_BLUE_LIGHT).next_to(ax, LEFT, buff=0.06)

        ay = Arrow(ut_node.get_top() + LEFT * 0.22, s_node.get_bottom() + RIGHT * 0.30, color=C_PURPLE, buff=0.08, stroke_width=2.6, tip_length=0.14)
        ay_l = MathTex(r"\mathbf{y}", font_size=21, color=C_PURPLE).next_to(ay, LEFT, buff=0.05)

        ah = Arrow(ut_node.get_left(), u_node.get_right(), color=C_GOLD, buff=0.08, stroke_width=2.8, tip_length=0.14)
        ah_l = MathTex(r"h = \mathbf{x}^{-1}\circ\mathbf{y}", font_size=14, color=C_GOLD).next_to(ah, DOWN, buff=0.06)

        afy = Arrow(ut_node.get_top() + RIGHT * 0.30, r_node.get_bottom() + LEFT * 0.12, color=C_TEAL, buff=0.08, stroke_width=2.2, tip_length=0.13)
        afy_l = MathTex(r"f\circ\mathbf{y}", font_size=16, color="#5EEAD4").move_to(afy.get_center() + LEFT * 0.44 + UP * 0.14)

        p0_fx = u_node.get_bottom() + DOWN * 0.04
        p1_fx = lc + np.array([-1.35, -1.84, 0])
        p2_fx = lc + np.array([2.44, -1.84, 0])
        p3_fx = r_node.get_bottom() + RIGHT * 0.30 + DOWN * 0.06
        fx_curve = CubicBezier(p0_fx, p1_fx, p2_fx, p3_fx, color=C_BLUE_LIGHT, stroke_width=2.2)
        fx_dir = p3_fx - p2_fx
        fx_dir = fx_dir / np.linalg.norm(fx_dir)
        fx_tip = Arrow(
            p3_fx - 0.18 * fx_dir, p3_fx,
            buff=0, color=C_BLUE_LIGHT, stroke_width=2.2, tip_length=0.14,
            max_tip_length_to_length_ratio=1.0,
        )
        afx = VGroup(fx_curve, fx_tip)
        afx_l = MathTex(r"f\circ\mathbf{x}", font_size=16, color=C_BLUE_LIGHT).move_to(lc + np.array([0.45, -1.78, 0]))

        self.play(
            FadeIn(l_box, s_node, s_txt, r_node, r_txt, u_node, u_txt),
            Create(af), FadeIn(af_l), Create(ax), FadeIn(ax_l),
            Create(afx), FadeIn(afx_l),
            run_time=0.95,
        )

        # Right side: 3 stacked clean proof/consequence cards
        rx = 3.12
        rw = 6.55

        def _fixed_w_card(inner_grp: VGroup, col: str, pad_y: float = 0.13) -> VGroup:
            _fit_w(inner_grp, rw - 0.50)
            box = RoundedRectangle(
                corner_radius=0.15, width=rw, height=inner_grp.height + pad_y * 2,
                fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=col, stroke_width=1.55,
            )
            inner_grp.move_to(box.get_left() + RIGHT * (0.26 + inner_grp.width / 2.0))
            return VGroup(box, inner_grp)

        # Card 1: Well-definedness
        c1_in = VGroup(
            rich_zh(r"1. 良定义性（与参数化选取无关）", font_size=16, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"f \circ \mathbf{y} = \underbrace{(f \circ \mathbf{x})}_{\in\, C^\infty(\mathbb{R}^2)} \circ \underbrace{(\mathbf{x}^{-1}\circ\mathbf{y})}_{h \,\in\, \mathrm{Diff}^\infty}",
                font_size=19, color=WHITE,
            ),
            rich_zh(r"由命题 1，$h, h^{-1} \in C^\infty \implies f\circ\mathbf{x} \in C^\infty \iff f\circ\mathbf{y} \in C^\infty$！", font_size=13, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c1 = _fixed_w_card(c1_in, C_GOLD, pad_y=0.12)

        # Card 2: Critical point invariance via chain rule + concrete numeric double-check!
        c2_in = VGroup(
            rich_zh(r"2. 威力：临界点与极值条件的坐标不变性", font_size=15, color=C_PURPLE, weight="BOLD"),
            MathTex(
                r"\begin{pmatrix} f_\xi & f_\eta \end{pmatrix}"
                r"="
                r"\begin{pmatrix} f_u & f_v \end{pmatrix}"
                r"\underbrace{\begin{pmatrix} u_\xi & u_\eta \\ v_\xi & v_\eta \end{pmatrix}}_{J_h,\;\det\neq 0}",
                font_size=16, color=WHITE,
            ),
            rich_zh(r"代入抛物面 $f=z$ 于 $p=(1,1,2)$（$h=(\xi+\eta,\xi-\eta)$）：", font_size=12, color=C_GOLD),
            MathTex(
                r"(2u,2v)\big|_{(1,1)} J_h = (2,2)\!\begin{pmatrix}1&1\\1&-1\end{pmatrix}=(4,0) = (4\xi,4\eta)\big|_{(1,0)}\;\checkmark",
                font_size=15, color=C_GOLD,
            ),
            rich_zh(r"因 $\det J_h=-2\neq 0$：$(f_u, f_v) = (0,0) \iff (f_\xi, f_\eta) = (0,0)$！", font_size=12, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        c2 = _fixed_w_card(c2_in, C_PURPLE, pad_y=0.10)

        # Card 3: Ambient restriction principle (do Carmo Example 1)
        c3_in = VGroup(
            rich_zh(r"3. 快捷判别法（外围函数的限制）", font_size=16, color=C_GREEN, weight="BOLD"),
            rich_zh(
                r"若 $F: \Omega \subset \mathbb{R}^3 \to \mathbb{R}$ 可微（$\Omega$ 开且 $S\subset \Omega$），则限制 $f = F|_S$ 自动可微！",
                font_size=13, color=WHITE,
            ),
            rich_zh(
                r"证：$f \circ \mathbf{x} = F \circ \mathbf{x} : U \xrightarrow{C^\infty} \Omega \xrightarrow{C^\infty} \mathbb{R} \implies f\circ\mathbf{x}\in C^\infty$",
                font_size=13, color=C_TEAL,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c3 = _fixed_w_card(c3_in, C_GREEN, pad_y=0.12)

        VGroup(c1, c2, c3).arrange(DOWN, buff=0.18).move_to(np.array([rx, -0.62, 0]))

        cap = _swap_caption(
            self, cap,
            r"若换另一张地图 $\mathbf{y}$，只需多走一步光滑微分同胚 $h = \mathbf{x}^{-1}\circ\mathbf{y}$；因此定义完全不依赖地图选择！",
        )
        self.play(
            FadeIn(ut_node, ut_txt), Create(ay), FadeIn(ay_l),
            Create(ah), FadeIn(ah_l), Create(afy), FadeIn(afy_l),
            FadeIn(c1, shift=LEFT * 0.12),
            run_time=1.0,
        )
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"不仅如此：链式法则右乘可逆的 Jacobian 矩阵 $J_h$，所以「偏导全为零（临界点）」是曲面函数的内蕴几何性质！",
        )
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.9)
        self.play(Indicate(c2_in[1], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.wait(1.1)

        cap = _swap_caption(
            self, cap,
            r"最常用的构造法：$\mathbb{R}^3$ 上光滑函数（如高度 $z$、平方距离 $|p-p_0|^2$）限制到 $S$ 自动可微；但外围不光滑时限制仍可能光滑！",
        )
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.9)
        self.wait(1.8)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 10: 球面距离函数 |p-N|² vs |p-N| 精确验算 + 神例 f(x,y,z)=|z|
# ===========================================================================
class Act10DistAndAbsZCalc(Scene):
    def construct(self):
        header = make_header(r"十、符号验算：$|p-N|^2$ vs $|p-N|$ 与神例 $|z|$")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"让我们在单位球面 $S^2$ 的北极参数片上，亲手把平方距离 $g(p)=|p-N|^2$ 与距离 $d(p)=|p-N|$ 算到底！",
        )

        # ---- PART A: Squared distance vs distance on S^2 at north pole N=(0,0,1) ----
        top_in = rich_zh(
            r"例 2（do Carmo §2-3）：在 $S^2$ 北极 $N=(0,0,1)$ 附近取坐标片 $\mathbf{x}(u,v)=\bigl(u,\,v,\,\sqrt{1-u^2-v^2}\bigr)$（$r^2=u^2+v^2<1$）",
            font_size=16, color=C_BLUE_LIGHT,
        )
        _fit_w(top_in, 12.1)
        top_bar = make_info_card(top_in, border_color=C_BLUE, pad_x=0.30, pad_y=0.12).to_edge(UP, buff=0.86)
        self.play(FadeIn(top_bar, shift=DOWN * 0.10), run_time=0.65)

        # Left column: g(p) = |p - N|^2 (SMOOTH)
        lb = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=4.22,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GREEN, stroke_width=1.6,
        ).move_to(LEFT * 3.30 + DOWN * 0.56)
        l_ttl = rich_zh(r"平方距离 $g(p) = |p - N|^2$（处处光滑）", font_size=17, color=C_GREEN, weight="BOLD").move_to(
            lb.get_top() + DOWN * 0.34
        )
        l_eq1 = MathTex(
            r"(g\circ\mathbf{x})(u,v) = u^2 + v^2 + \bigl(\sqrt{1-r^2}-1\bigr)^2",
            font_size=18, color=WHITE,
        ).next_to(l_ttl, DOWN, buff=0.16)
        l_eq2 = MathTex(
            r"= r^2 + (1-r^2) - 2\sqrt{1-r^2} + 1 = 2 - 2\sqrt{1-u^2-v^2}",
            font_size=17, color=C_GREEN,
        ).next_to(l_eq1, DOWN, buff=0.11)
        l_eq3 = MathTex(
            r"\approx u^2 + v^2 + \frac{1}{4}(u^2+v^2)^2 + \cdots \in C^\infty",
            font_size=17, color=C_BLUE_LIGHT,
        ).next_to(l_eq2, DOWN, buff=0.10)
        for m in (l_eq1, l_eq2, l_eq3):
            _fit_w(m, 5.65)

        # Mini cross-section plot v=0 for g(u,0) = 2 - 2*sqrt(1-u^2)
        go = lb.get_center() + DOWN * 1.36
        g_ax = Arrow(go + LEFT * 2.1, go + RIGHT * 2.15, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        g_ay = Arrow(go + DOWN * 0.18, go + UP * 0.96, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        g_ul = MathTex(r"u", font_size=15, color=C_MUTED).next_to(g_ax, RIGHT, buff=0.05)
        g_yl = MathTex(r"g", font_size=14, color=C_GREEN).next_to(g_ay, RIGHT, buff=0.04).align_to(g_ay, UP)
        g_curve = ParametricFunction(
            lambda u: go + np.array([u * 1.85, (2.0 - 2.0 * np.sqrt(max(1e-6, 1.0 - u * u))) * 0.78, 0]),
            t_range=[-0.86, 0.86], color=C_GREEN, stroke_width=3.2,
        )
        g_tan = Line(go + LEFT * 0.95, go + RIGHT * 0.95, color=C_GOLD, stroke_width=2.0)
        g_dot = glowing_dot(go, color=C_GREEN, radius=0.052)
        g_tag = rich_zh(r"$r^2=0$ 时 $1-r^2=1>0$，碗底光滑！", font_size=13, color=C_GREEN).move_to(lb.get_bottom() + UP * 0.24)

        # Right column: d(p) = |p - N| (NON-DIFFERENTIABLE AT N)
        rb = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=4.22,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.6,
        ).move_to(RIGHT * 3.30 + DOWN * 0.56)
        r_ttl = rich_zh(r"欧氏距离 $d(p) = |p - N|$（在 $N$ 不可微！）", font_size=17, color=C_RED, weight="BOLD").move_to(
            rb.get_top() + DOWN * 0.34
        )
        r_eq1 = MathTex(
            r"(d\circ\mathbf{x})(u,v) = \sqrt{2 - 2\sqrt{1-r^2}}",
            font_size=18, color=WHITE,
        ).next_to(r_ttl, DOWN, buff=0.16)
        r_eq2 = MathTex(
            r"= \sqrt{\frac{2r^2}{1+\sqrt{1-r^2}}} = \sqrt{u^2+v^2}\cdot\sqrt{\frac{2}{1+\sqrt{1-r^2}}}",
            font_size=16, color=C_RED,
        ).next_to(r_eq1, DOWN, buff=0.11)
        r_eq3 = MathTex(
            r"v=0 \implies d(\mathbf{x}(u,0)) = |u|\cdot\sqrt{\frac{2}{1+\sqrt{1-u^2}}} \;\approx\; |u|",
            font_size=16, color=C_GOLD,
        ).next_to(r_eq2, DOWN, buff=0.10)
        for m in (r_eq1, r_eq2, r_eq3):
            _fit_w(m, 5.65)

        do = rb.get_center() + DOWN * 1.36
        d_ax = Arrow(do + LEFT * 2.1, do + RIGHT * 2.15, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        d_ay = Arrow(do + DOWN * 0.18, do + UP * 0.96, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        d_ul = MathTex(r"u", font_size=15, color=C_MUTED).next_to(d_ax, RIGHT, buff=0.05)
        d_yl = MathTex(r"d", font_size=14, color=C_RED).next_to(d_ay, RIGHT, buff=0.04).align_to(d_ay, UP)
        d_curve = ParametricFunction(
            lambda u: do + np.array([u * 1.85, np.sqrt(2.0 - 2.0 * np.sqrt(max(1e-6, 1.0 - u * u))) * 0.78, 0]),
            t_range=[-0.86, 0.86], dt=0.02, color=C_RED, stroke_width=3.2,
        )
        d_sl_l = DashedLine(do, do + np.array([-0.82, 0.82 * (0.78 / 1.85), 0]), color=C_GOLD, stroke_width=1.8)
        d_sl_r = DashedLine(do, do + np.array([0.82, 0.82 * (0.78 / 1.85), 0]), color=C_GOLD, stroke_width=1.8)
        d_dot = glowing_dot(do, color=C_RED, radius=0.055)
        d_tag = rich_zh(r"$u=0.01\Rightarrow d\approx 0.01$（对比 $g\approx 0.0001$），左右导 $\pm 1$！", font_size=12, color=C_RED).move_to(rb.get_bottom() + UP * 0.24)
        _fit_w(d_tag, 5.75)

        self.play(FadeIn(lb, l_ttl, l_eq1, g_ax, g_ay, g_ul, g_yl), run_time=0.75)
        self.play(FadeIn(l_eq2, shift=UP * 0.06), run_time=0.65)
        self.play(FadeIn(l_eq3, shift=UP * 0.06), Create(g_curve), Create(g_tan), FadeIn(g_dot, g_tag), run_time=0.95)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"分子有理化一秒现形：$d\circ\mathbf{x}$ 含因子 $\sqrt{u^2+v^2}$，沿 $v=0$ 截面就是 $|u|$ 的尖角（左导 $-1$，右导 $+1$）！",
        )
        self.play(FadeIn(rb, r_ttl, r_eq1, d_ax, d_ay, d_ul, d_yl), run_time=0.75)
        self.play(FadeIn(r_eq2, shift=UP * 0.06), run_time=0.7)
        self.play(FadeIn(r_eq3, shift=UP * 0.06), Create(d_curve), Create(d_sl_l), Create(d_sl_r), FadeIn(d_dot, d_tag), run_time=0.95)
        self.play(Indicate(d_dot, color=C_RED, scale_factor=1.35), run_time=0.55)
        self.wait(1.4)

        # ---- PART B: Surprising contrast f(x,y,z) = |z| on S^2 vs Paraboloid z = x^2 + y^2 ----
        part_a = VGroup(
            top_bar, lb, l_ttl, l_eq1, l_eq2, l_eq3, g_ax, g_ay, g_ul, g_yl, g_curve, g_tan, g_dot, g_tag,
            rb, r_ttl, r_eq1, r_eq2, r_eq3, d_ax, d_ay, d_ul, d_yl, d_curve, d_sl_l, d_sl_r, d_dot, d_tag,
        )
        self.play(FadeOut(part_a), run_time=0.5)

        b_in = rich_zh(
            r"反直觉对比：外围函数 $F(x,y,z) = |z|$ 在整个平面 $z=0$ 上都不可微——限制到不同曲面上会怎样？",
            font_size=17, color=C_GOLD, weight="BOLD",
        )
        _fit_w(b_in, 12.1)
        b_bar = make_info_card(b_in, border_color=C_GOLD, pad_x=0.32, pad_y=0.14).to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self, cap,
            r"外围函数 $F$ 不可微，限制 $F|_S$ 一定不可微吗？不一定！要看曲面 $S$ 是「横穿」还是「相切停留在」不可微平面 $z=0$ 上！",
        )
        self.play(FadeIn(b_bar, shift=DOWN * 0.1), run_time=0.6)

        # Left: S^2 crosses z=0 transversely -> NOT differentiable on equator!
        sl = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=4.15,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.6,
        ).move_to(LEFT * 3.30 + DOWN * 0.56)
        sl_t = rich_zh(r"曲面 $S_1$：单位球面 $x^2+y^2+z^2=1$", font_size=17, color=C_RED, weight="BOLD").move_to(sl.get_top() + DOWN * 0.34)
        sc1 = sl.get_center() + LEFT * 1.48 + DOWN * 0.12
        circ1 = Circle(radius=1.05, color=C_BLUE_LIGHT, stroke_width=2.8).move_to(sc1)
        z0_1 = DashedLine(sc1 + LEFT * 1.35, sc1 + RIGHT * 1.35, color=C_RED, stroke_width=2.2)
        z0_1_l = MathTex(r"z=0", font_size=15, color=C_RED).next_to(z0_1, DOWN, buff=0.10)
        eq_dots = VGroup(glowing_dot(sc1 + LEFT * 1.05, C_RED, 0.05), glowing_dot(sc1 + RIGHT * 1.05, C_RED, 0.05))
        s1_info = VGroup(
            rich_zh(r"赤道 $p=(1,0,0)$ 坐标片：", font_size=14, color=C_MUTED),
            MathTex(r"\mathbf{x}(y,z)=\bigl(\sqrt{1-y^2-z^2},\,y,\,z\bigr)", font_size=15, color=WHITE),
            MathTex(r"(f\circ\mathbf{x})(y,z) = |z|", font_size=21, color=C_RED),
            rich_zh(r"沿赤道 $z=0$ 横穿变号", font_size=14, color=WHITE),
            rich_zh(r"$\implies$ 在赤道上不可微！", font_size=15, color=C_RED, weight="BOLD"),
            rich_zh(r"（而在 $z \neq 0$ 处光滑）", font_size=13, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(sl.get_center() + RIGHT * 1.25 + DOWN * 0.10)
        _fit_w(s1_info, 2.85)

        # Right: Paraboloid z = x^2 + y^2 stays in z >= 0 -> SMOOTH everywhere!
        sr = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=4.15,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GREEN, stroke_width=1.6,
        ).move_to(RIGHT * 3.30 + DOWN * 0.56)
        sr_t = rich_zh(r"曲面 $S_2$：旋转抛物面 $z = x^2+y^2$", font_size=17, color=C_GREEN, weight="BOLD").move_to(sr.get_top() + DOWN * 0.34)
        sc2 = sr.get_center() + LEFT * 1.48 + DOWN * 0.72
        para = ParametricFunction(
            lambda x: sc2 + np.array([x * 1.02, (x * x) * 1.38, 0]),
            t_range=[-1.12, 1.12], color=C_GREEN, stroke_width=3.0,
        )
        z0_2 = DashedLine(sc2 + LEFT * 1.35, sc2 + RIGHT * 1.35, color=C_GOLD, stroke_width=2.2)
        z0_2_l = MathTex(r"z=0", font_size=14, color=C_GOLD).next_to(z0_2, DOWN, buff=0.05).shift(RIGHT * 0.92)
        orig_dot = glowing_dot(sc2, C_GREEN, 0.055)
        s2_info = VGroup(
            rich_zh(r"全局坐标片：", font_size=14, color=C_MUTED),
            MathTex(r"\mathbf{x}(u,v)=\bigl(u,\,v,\,u^2+v^2\bigr)", font_size=16, color=WHITE),
            MathTex(r"(f\circ\mathbf{x})(u,v) = |u^2+v^2| = u^2+v^2", font_size=16, color=C_GREEN),
            rich_zh(r"在 $S_2$ 上恒有 $z \ge 0$！", font_size=14, color=WHITE),
            rich_zh(r"$\implies$ 处处 $C^\infty$ 光滑！", font_size=15, color=C_GREEN, weight="BOLD"),
            rich_zh(r"（连原点 $(0,0,0)$ 也光滑！）", font_size=13, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(sr.get_center() + RIGHT * 1.25 + DOWN * 0.10)
        _fit_w(s2_info, 2.85)

        self.play(
            FadeIn(sl, sl_t, z0_1, z0_1_l, eq_dots, s1_info), Create(circ1),
            run_time=0.95,
        )
        self.wait(0.7)
        self.play(
            FadeIn(sr, sr_t, z0_2, z0_2_l, orig_dot, s2_info), Create(para),
            run_time=0.95,
        )
        self.play(Indicate(s2_info[2], color=C_GOLD, scale_factor=1.05), run_time=0.6)

        cap = _swap_caption(
            self, cap,
            r"金科玉律：判断 $f: S \to \mathbb{R}$ 是否可微，永远回到定义——检查局部坐标拉回 $f \circ \mathbf{x}(u,v)$！",
        )
        self.wait(2.2)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 11: Definition 2 & 3 (曲面间可微映射与微分同胚) + 四层几何等价阶梯
# ===========================================================================
class Act11SurfaceMapsAndDiffeo(Scene):
    def construct(self):
        header = make_header(r"十一、定义 2 & 3：曲面间的可微映射与微分同胚")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"接下来把目标空间从 $\mathbb{R}$ 升级为另一张正则曲面 $S_2$：如何定义连续映射 $\varphi: V_1 \subset S_1 \to S_2$ 可微？",
        )

        # ---- PART A: Definition 2 + 6-node double chart transition diagram ----
        d2_in = VGroup(
            rich_zh(r"定义 2（曲面间的可微映射）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $\varphi: V_1 \subset S_1 \to S_2$ 连续。称 $\varphi$ 在 $p\in V_1$ 可微，若对 $p$ 的参数化 $\mathbf{x}_1: U_1\to S_1$ 与 $\varphi(p)$ 的参数化 $\mathbf{x}_2: U_2\to S_2$",
                font_size=15, color=WHITE,
            ),
            rich_zh(
                r"（满足 $\varphi(\mathbf{x}_1(U_1))\subset\mathbf{x}_2(U_2)$），局部坐标表示 $\tilde{\varphi} = \mathbf{x}_2^{-1}\circ\varphi\circ\mathbf{x}_1 : U_1 \to U_2$ 在 $\mathbf{x}_1^{-1}(p)$ 处可微。",
                font_size=15, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        _fit_w(d2_in, 11.7)
        d2_card = make_info_card(d2_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.14).to_edge(UP, buff=0.88)
        self.play(FadeIn(d2_card, shift=DOWN * 0.10), run_time=0.8)

        # 6-node commutative diagram on the left (x in [-6.45, 0.25], y in [-2.6, 1.3])
        db = RoundedRectangle(
            corner_radius=0.16, width=6.55, height=4.12,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.12 + DOWN * 0.56)
        dc = db.get_center()

        # Top row: S1 -> S2
        s1_ov = ParametricFunction(
            lambda t: dc + np.array([-1.75 + 0.88 * np.cos(t), 1.24 + 0.42 * np.sin(t), 0]),
            t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.20, stroke_width=2.2,
        )
        s1_t = MathTex(r"S_1\;(p)", font_size=17, color=C_BLUE_LIGHT).move_to(s1_ov)

        s2_ov = ParametricFunction(
            lambda t: dc + np.array([1.75 + 0.88 * np.cos(t), 1.24 + 0.42 * np.sin(t), 0]),
            t_range=[0, 2 * np.pi], color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.20, stroke_width=2.2,
        )
        s2_t = MathTex(r"S_2\;(\varphi(p))", font_size=16, color=C_GREEN).move_to(s2_ov)

        phi_a = Arrow(s1_ov.get_right(), s2_ov.get_left(), color=C_GOLD, buff=0.10, stroke_width=3.0, tip_length=0.15)
        phi_l = MathTex(r"\varphi", font_size=22, color=C_GOLD).next_to(phi_a, UP, buff=0.05)

        # Middle row: U1 -> U2 (primary charts x1, x2)
        u1_r = RoundedRectangle(corner_radius=0.10, width=1.42, height=0.66, fill_color=C_BLUE, fill_opacity=0.18, stroke_color=C_BLUE, stroke_width=1.7).move_to(dc + np.array([-1.75, -0.05, 0]))
        u1_t = MathTex(r"U_1 \subset \mathbb{R}^2", font_size=15, color=C_BLUE_LIGHT).move_to(u1_r)

        u2_r = RoundedRectangle(corner_radius=0.10, width=1.42, height=0.66, fill_color=C_GREEN, fill_opacity=0.18, stroke_color=C_GREEN, stroke_width=1.7).move_to(dc + np.array([1.75, -0.05, 0]))
        u2_t = MathTex(r"U_2 \subset \mathbb{R}^2", font_size=15, color=C_GREEN).move_to(u2_r)

        x1_a = Arrow(u1_r.get_top(), s1_ov.get_bottom(), color=C_BLUE_LIGHT, buff=0.06, stroke_width=2.4, tip_length=0.13)
        x1_l = MathTex(r"\mathbf{x}_1", font_size=18, color=C_BLUE_LIGHT).next_to(x1_a, LEFT, buff=0.05)

        x2_a = Arrow(s2_ov.get_bottom(), u2_r.get_top(), color=C_GREEN, buff=0.06, stroke_width=2.4, tip_length=0.13)
        x2_l = MathTex(r"\mathbf{x}_2^{-1}", font_size=18, color=C_GREEN).next_to(x2_a, RIGHT, buff=0.05)

        tphi_a = Arrow(u1_r.get_right(), u2_r.get_left(), color=WHITE, buff=0.10, stroke_width=2.6, tip_length=0.14)
        tphi_l = MathTex(r"\tilde{\varphi} = \mathbf{x}_2^{-1}\circ\varphi\circ\mathbf{x}_1", font_size=15, color=WHITE).next_to(tphi_a, UP, buff=0.04)

        # Bottom row: V1 -> V2 (alternative charts y1, y2) for double change of parameters!
        v1_r = RoundedRectangle(corner_radius=0.10, width=1.42, height=0.62, fill_color=C_PURPLE, fill_opacity=0.22, stroke_color=C_PURPLE, stroke_width=1.6).move_to(dc + np.array([-1.75, -1.36, 0]))
        v1_t = MathTex(r"\tilde{U}_1\;(\mathbf{y}_1)", font_size=15, color="#E9D5FF").move_to(v1_r)

        v2_r = RoundedRectangle(corner_radius=0.10, width=1.42, height=0.62, fill_color=C_TEAL, fill_opacity=0.22, stroke_color=C_TEAL, stroke_width=1.6).move_to(dc + np.array([1.75, -1.36, 0]))
        v2_t = MathTex(r"\tilde{U}_2\;(\mathbf{y}_2)", font_size=15, color="#99F6E4").move_to(v2_r)

        h1_a = Arrow(v1_r.get_top(), u1_r.get_bottom(), color=C_GOLD, buff=0.06, stroke_width=2.4, tip_length=0.12)
        h1_l = MathTex(r"h_1 = \mathbf{x}_1^{-1}\circ\mathbf{y}_1", font_size=13, color=C_GOLD).next_to(h1_a, LEFT, buff=0.04)

        h2_a = Arrow(u2_r.get_bottom(), v2_r.get_top(), color=C_GOLD, buff=0.06, stroke_width=2.4, tip_length=0.12)
        h2_l = MathTex(r"h_2 = \mathbf{y}_2^{-1}\circ\mathbf{x}_2", font_size=13, color=C_GOLD).next_to(h2_a, RIGHT, buff=0.04)

        bphi_a = Arrow(v1_r.get_right(), v2_r.get_left(), color=C_PURPLE, buff=0.10, stroke_width=2.4, tip_length=0.13)
        bphi_l = MathTex(r"\mathbf{y}_2^{-1}\circ\varphi\circ\mathbf{y}_1 = h_2\circ\tilde{\varphi}\circ h_1", font_size=14, color=C_PURPLE).next_to(bphi_a, DOWN, buff=0.05)

        self.play(
            FadeIn(db, s1_ov, s1_t, s2_ov, s2_t, u1_r, u1_t, u2_r, u2_t),
            Create(phi_a), FadeIn(phi_l), Create(x1_a), FadeIn(x1_l),
            Create(x2_a), FadeIn(x2_l), Create(tphi_a), FadeIn(tphi_l),
            run_time=1.05,
        )

        # Right side: 3 rigorous remark cards
        rx = 3.55
        rw = 5.75
        n1_in = VGroup(
            rich_zh(r"为什么先要求 $\varphi$ 连续？", font_size=15, color=C_GOLD, weight="BOLD"),
            rich_zh(r"因为需要缩小 $U_1$ 保证 $\varphi(\mathbf{x}_1(U_1))\subset\mathbf{x}_2(U_2)$，否则 $\mathbf{x}_2^{-1}$ 根本无定义！", font_size=13, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        _fit_w(n1_in, rw - 0.40)
        n1 = make_info_card(n1_in, border_color=C_GOLD, pad_x=0.22, pad_y=0.13).move_to(np.array([rx, 0.86, 0]))

        n2_in = VGroup(
            rich_zh(r"双侧换坐标良定义性", font_size=15, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\mathbf{y}_2^{-1}\circ\varphi\circ\mathbf{y}_1 = h_2 \circ \tilde{\varphi} \circ h_1", font_size=18, color=C_PURPLE),
            rich_zh(r"由命题 1，$h_1, h_2$ 均为 $C^\infty$ 微分同胚，故与两张地图选取无关！", font_size=13, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        _fit_w(n2_in, rw - 0.40)
        n2 = make_info_card(n2_in, border_color=C_PURPLE, pad_x=0.22, pad_y=0.13).move_to(np.array([rx, -0.52, 0]))

        n3_in = VGroup(
            rich_zh(r"精妙注记：外围映射的限制（例 3）", font_size=15, color=C_TEAL, weight="BOLD"),
            rich_zh(r"若 $\Phi: \Omega\subset\mathbb{R}^3\to\mathbb{R}^3$ 可微且 $\Phi(S_1)\subset S_2$，则 $\varphi=\Phi|_{S_1}$ 可微：", font_size=13, color=WHITE),
            MathTex(r"\mathbf{x}_2^{-1}\circ\Phi\circ\mathbf{x}_1 = \pi \circ F_2^{-1} \circ \Phi \circ \mathbf{x}_1 \in C^\infty", font_size=16, color=C_TEAL),
            rich_zh(r"（再次动用 $\mathbf{x}_2$ 的增维逆 $F_2^{-1}$！）", font_size=12, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        _fit_w(n3_in, rw - 0.40)
        n3 = make_info_card(n3_in, border_color=C_TEAL, pad_x=0.22, pad_y=0.12).move_to(np.array([rx, -1.96, 0]))

        self.play(FadeIn(n1, shift=LEFT * 0.12), run_time=0.75)
        self.wait(0.7)

        cap = _swap_caption(
            self, cap,
            r"同时更换 $S_1$ 与 $S_2$ 的地图，两边各套一个光滑微分同胚 $h_1, h_2$，可微性纹丝不动！",
        )
        self.play(
            FadeIn(v1_r, v1_t, v2_r, v2_t),
            Create(h1_a), FadeIn(h1_l), Create(h2_a), FadeIn(h2_l),
            Create(bphi_a), FadeIn(bphi_l),
            FadeIn(n2, shift=LEFT * 0.12),
            run_time=1.05,
        )
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"特别注意：$\mathbb{R}^3$ 光滑映射 $\Phi$ 限制到 $S_1 \to S_2$ 时，证明 $\mathbf{x}_2^{-1}\circ\Phi\circ\mathbf{x}_1$ 可微也要借用 $\mathbf{x}_2$ 的增维逆 $F_2^{-1}$！",
        )
        self.play(FadeIn(n3, shift=LEFT * 0.12), run_time=0.85)
        self.wait(1.5)

        # ---- PART B: Definition 3 (Diffeomorphism) + Hierarchy of Equivalences ----
        part_a = VGroup(
            d2_card, db, s1_ov, s1_t, s2_ov, s2_t, phi_a, phi_l,
            u1_r, u1_t, u2_r, u2_t, x1_a, x1_l, x2_a, x2_l, tphi_a, tphi_l,
            v1_r, v1_t, v2_r, v2_t, h1_a, h1_l, h2_a, h2_l, bphi_a, bphi_l,
            n1, n2, n3,
        )
        self.play(FadeOut(part_a), run_time=0.5)

        d3_in = VGroup(
            rich_zh(r"定义 3（微分同胚 · Diffeomorphism）", font_size=19, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"若 $\varphi: S_1 \to S_2$ 是可微双射，且其逆映射 $\varphi^{-1}: S_2 \to S_1$ 也可微，则称 $\varphi$ 为微分同胚（$S_1$ 与 $S_2$ 光滑等价）。",
                font_size=15, color=WHITE,
            ),
            rich_zh(
                r"特别地：任一参数化 $\mathbf{x}: U \to \mathbf{x}(U)\subset S$ 都是局部微分同胚（坐标表示为 $\mathrm{id}_U$），即正则曲面局部光滑等价于 $\mathbb{R}^2$！",
                font_size=14, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        _fit_w(d3_in, 12.0)
        d3_card = make_info_card(d3_in, border_color=C_GOLD, pad_x=0.32, pad_y=0.15).to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self, cap,
            r"微分同胚是微分几何中最基础的等价关系：双向光滑，绝不能省略「$\varphi^{-1}$ 也可微」这一条！",
        )
        self.play(FadeIn(d3_card, shift=DOWN * 0.1), run_time=0.8)

        # Left panel: 4-tier nested equivalence hierarchy ladder (staggered bottoms so strokes never overlap!)
        tiers = [
            ("拓扑等价 · 同胚", r"\varphi, \varphi^{-1} \in C^0", "允许捏尖折痕（圆锥 $\\approx$ 平面）", C_MUTED, 5.95, 3.84),
            ("光滑等价 · 微分同胚", r"\varphi, \varphi^{-1} \in C^\infty", "允许光滑拉伸（球面 $\\cong$ 椭球面）", C_GOLD, 5.10, 2.86),
            ("内蕴等距（§4-2）", r"I_p(\mathbf{w}) = \langle \mathbf{w},\mathbf{w}\rangle", "保弧长，只弯不拉（圆柱局部 $\\equiv$ 平面）", C_BLUE_LIGHT, 4.25, 1.88),
            ("刚体全等", r"SO(3)\ltimes \mathbb{R}^3", "平移 + 旋转", C_GREEN, 3.40, 0.92),
        ]
        ladder = VGroup()
        base_y = -2.54
        for idx, (ttl, eq_s, note, col, w, h) in enumerate(tiers):
            bot_i = base_y + idx * 0.14
            rect = RoundedRectangle(
                corner_radius=0.14, width=w, height=h,
                fill_color=col, fill_opacity=0.10 if col != C_GOLD else 0.17,
                stroke_color=col, stroke_width=2.1 if col == C_GOLD else 1.45,
            ).move_to(np.array([-3.32, bot_i + h / 2.0, 0]))
            lbl = rich_zh(f"{ttl}  —  ${eq_s}$", font_size=13, color=col, weight="BOLD").move_to(
                rect.get_top() + DOWN * 0.27
            )
            _fit_w(lbl, w - 0.30)
            sub_col = WHITE if col == C_GOLD else ("#E2E8F0" if idx == 3 else C_MUTED)
            sub = rich_zh(note, font_size=12, color=sub_col).next_to(lbl, DOWN, buff=0.06)
            _fit_w(sub, w - 0.30)
            ladder.add(VGroup(rect, lbl, sub))

        # Right panel: Classic diffeomorphism summary + crucial counterexample
        ex_in = VGroup(
            rich_zh(r"经典微分同胚与往返验算（下一幕 3D 实景）", font_size=15, color=C_GREEN, weight="BOLD"),
            rich_zh(r"1. 球面 $\leftrightarrow$ 椭球：$(x,y,z)\mapsto(ax,by,cz)$，逆 $(x/a,y/b,z/c)$", font_size=13, color=WHITE),
            rich_zh(r"2. 抛物面 $\leftrightarrow \mathbb{R}^2$：$(1,1,2)\leftrightarrow(1,1)$", font_size=13, color=WHITE),
            rich_zh(r"3. 圆柱 $\leftrightarrow \mathbb{R}^2\setminus\{0\}$：$e^z(x,y)$，验 $(1,0,\ln 2)\leftrightarrow(2,0)$", font_size=13, color=C_GOLD),
            rich_zh(r"4. $S^2\setminus\{N\} \leftrightarrow \mathbb{R}^2$：球极投影 $(\tfrac{4}{5},0,\tfrac{3}{5})\leftrightarrow(2,0)$", font_size=13, color=WHITE),
            rich_zh(r"5. $S^2\setminus\{N,S\}\leftrightarrow C_0$：阿基米德 $(\tfrac{3}{5},0,\tfrac{4}{5})\leftrightarrow(1,0,\tfrac{4}{5})$", font_size=13, color=C_GOLD),
            rich_zh(r"6. 对径映射 $A(p)=-p$：$S^2 \to S^2$（$A^{-1}=A$）", font_size=13, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w(ex_in, 5.75)
        ex_card = make_info_card(ex_in, border_color=C_GREEN, pad_x=0.25, pad_y=0.16).move_to(RIGHT * 3.32 + UP * 0.08)

        warn_in = VGroup(
            rich_zh(r"警钟：可微双射 $\not\Rightarrow$ 微分同胚！", font_size=16, color=C_RED, weight="BOLD"),
            MathTex(r"\varphi: \mathbb{R}^2 \to \mathbb{R}^2,\quad \varphi(x,y) = (x^3,\, y)", font_size=18, color=WHITE),
            rich_zh(r"$\varphi$ 是 $C^\infty$ 双射且同胚，但 $\varphi^{-1}(u,v)=(u^{1/3},v)$ 不可微！", font_size=13, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(warn_in, 5.75)
        warn_card = make_info_card(warn_in, border_color=C_RED, pad_x=0.25, pad_y=0.14).move_to(RIGHT * 3.32 + DOWN * 1.92)

        for t_mob in ladder:
            self.play(FadeIn(t_mob, shift=UP * 0.10), run_time=0.45)
        self.play(FadeIn(ex_card, shift=LEFT * 0.12), run_time=0.85)
        self.play(FadeIn(warn_card, shift=LEFT * 0.12), run_time=0.75)
        self.play(Indicate(ladder[1][1], color=C_GOLD, scale_factor=1.04), run_time=0.55)

        cap = _swap_caption(
            self, cap,
            r"记住四层等价阶梯：刚体全等 $\subset$ 内蕴等距 $\subset$ 微分同胚 $\subset$ 同胚！下一幕用 3D GPU 实时观看三大微分同胚形变！",
        )
        self.wait(2.1)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 13: 抽象微分流形桥梁 + 全节 4 卡片核心总结 + §2-4 预告
# ===========================================================================
class Act13OutroAndManifold(Scene):
    def construct(self):
        header = make_header("十三、通向微分流形 · 全节总结与预告")
        self.play(FadeIn(header), run_time=0.36)

        # ---- PART A: From Regular Surfaces to Abstract Smooth Manifolds ----
        cap = _swap_caption(
            self, None,
            r"站在 §2-3 的制高点回头看：定义曲面上的可微函数与映射时，我们真正用到的只有转移映射 $h_{\beta\alpha}$ 是微分同胚！",
        )

        ml = RoundedRectangle(
            corner_radius=0.16, width=5.25, height=3.35,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(LEFT * 3.62 + UP * 0.25)
        ml_in = VGroup(
            zh("古典正则曲面（do Carmo 第 2 章）", font_size=18, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"S \subset \mathbb{R}^3", font_size=28, color=WHITE),
            rich_zh(r"依赖外围 $\mathbb{R}^3$ 空间与增维 $F$", font_size=14, color=C_MUTED),
            rich_zh(r"$\Downarrow$ 命题 1", font_size=17, color=C_GOLD, weight="BOLD"),
            rich_zh(r"$h_{\beta\alpha} = \mathbf{x}_\beta^{-1}\circ\mathbf{x}_\alpha$ 自动为微分同胚", font_size=14, color=C_GOLD),
        ).arrange(DOWN, buff=0.18).move_to(ml)
        _fit_w(ml_in, 4.75)

        mid_a = Arrow(LEFT * 0.72, RIGHT * 0.72, color=C_GOLD, buff=0, stroke_width=3.8, tip_length=0.20).shift(UP * 0.25)
        mid_l = zh("忘掉外围\n直接公理化", font_size=14, color=C_GOLD, weight="BOLD", line_spacing=1.18).next_to(mid_a, UP, buff=0.10)

        mr = RoundedRectangle(
            corner_radius=0.16, width=5.25, height=3.35,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.7,
        ).move_to(RIGHT * 3.62 + UP * 0.25)
        mr_in = VGroup(
            zh("现代抽象光滑流形（黎曼 / 爱因斯坦）", font_size=18, color=C_PURPLE, weight="BOLD"),
            MathTex(r"(M^n,\; \{(U_\alpha, \mathbf{x}_\alpha)\})", font_size=26, color=WHITE),
            rich_zh(r"无需嵌入任何高维欧氏空间！", font_size=14, color=C_GREEN),
            rich_zh(r"公理：图册重叠处的转移映射", font_size=14, color=C_MUTED),
            MathTex(r"h_{\beta\alpha} = \mathbf{x}_\beta^{-1}\circ\mathbf{x}_\alpha \in \mathrm{Diff}^\infty", font_size=18, color=C_GOLD),
        ).arrange(DOWN, buff=0.18).move_to(mr)
        _fit_w(mr_in, 4.75)

        foot = rich_zh(
            r"（四维弯曲时空、实射影平面 $\mathbb{R}P^2$、克莱因瓶、李群……全都诞生于这一步抽象！）",
            font_size=16, color=C_TEAL,
        ).move_to(DOWN * 2.02)
        _fit_w(foot, 11.8)

        self.play(FadeIn(ml, ml_in, shift=RIGHT * 0.14), run_time=0.85)
        self.play(Create(mid_a), FadeIn(mid_l), run_time=0.65)
        self.play(FadeIn(mr, mr_in, shift=LEFT * 0.14), run_time=0.85)
        self.play(FadeIn(foot, shift=UP * 0.08), run_time=0.65)
        self.wait(1.9)

        self.play(FadeOut(ml, ml_in, mid_a, mid_l, mr, mr_in, foot), run_time=0.5)

        # ---- PART B: 4-card summary + §2-4 teaser ----
        cards_data = [
            ("1. 参数变换定理", r"h = \mathbf{x}^{-1}\circ\mathbf{y}", "增维 $F(u,v,t)$ + 反函数定理\n+ $h$ 连续性锁叶 $\\Rightarrow$ 微分同胚", C_GOLD),
            ("2. 圆反演与反例", r"\det(dh) = -\rho^{-4}", "球极投影转移为圆反演\n退化 $(\\xi^3,\\eta,0)$ 破坏相容性", C_BLUE_LIGHT),
            ("3. 曲面可微函数", r"f\circ\mathbf{x} \in C^\infty", "临界点坐标不变\n$|p-N|^2$ 光滑，$|p-N|$ 尖点", C_GREEN),
            ("4. 映射与微分同胚", r"\mathbf{x}_2^{-1}\circ\varphi\circ\mathbf{x}_1", "双向光滑等价标准\n球$\\cong$椭球，柱$\\cong\\mathbb{R}^2\\setminus\\{0\\}$", C_PURPLE),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=19, color=col, weight="BOLD")
            m_m = MathTex(math_s, font_size=20, color=WHITE)
            _fit_w(m_m, 2.66)
            d_m = rich_zh(desc_s, font_size=14, color=C_MUTED, aligned_edge=ORIGIN)
            _fit_w(d_m, 2.74)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=3.02,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_m.move_to(box.get_top() + DOWN * 0.52)
            m_m.move_to(box.get_center() + DOWN * 0.02)
            d_m.move_to(box.get_bottom() + UP * 0.64)
            cards.add(VGroup(box, t_m, m_m, d_m))
        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.86)

        cap = _swap_caption(
            self, cap,
            r"§2-3 完整建立了曲面上的光滑结构：转移映射、可微函数、可微映射与微分同胚四块拼图严丝合缝！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.45)
        self.wait(0.85)

        teaser_in = VGroup(
            zh("下一节 §2-4：切平面与映射的微分", font_size=23, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"在点 $p\in S$ 处，所有曲面曲线的速度向量如何张成二维切平面 $T_p(S)$？"
                + "\n"
                + r"可微映射 $\varphi: S_1\to S_2$ 的微分 $d\varphi_p: T_p(S_1)\to T_{\varphi(p)}(S_2)$ 如何线性逼近弯曲映射？",
                font_size=17, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.16)
        _fit_w(teaser_in, 11.4)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.44)

        cap = _swap_caption(
            self, cap,
            r"下一节 §2-4，我们正式构造切平面 $T_p(S)$ 与切映射 $d\varphi_p$，把微积分的「局部线性化」带到曲面上！",
        )
        self.play(Indicate(cards[0][2], color=C_GOLD, scale_factor=1.06), run_time=0.55)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
