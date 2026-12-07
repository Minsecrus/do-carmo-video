r"""
do Carmo《曲线与曲面的微分几何》 §2-6 曲面的定向 — Part 2 (Manim CE 2D)
(Orientation of Surfaces)

包含 5 幕：
- Act7MobiusGluingAndCalc:      莫比乌斯带显式参数方程 + 双图卡重叠区 W_1 ⊔ W_2 逐行计算 det J = +1 vs -1 + 中心圆法向求导
- Act8MobiusRigorousProof:      破除「只试了一组图卡」误区 + 两种严格不可定向证明（任意图册反证法 & 命题 1 法场反证法）
- Act10Prop2RegularValue:       命题 2（正则值原像必可定向）证明 + 四大经典水平面 + 莫比乌斯带全局不可隐式化推论
- Act12DiffeoAntipodalAndClosed: 微分同胚不变性 + S^2 对径映射反定向（对比 S^1）+ 环面/克莱因瓶/RP^2 多边形粘合与内嵌莫比乌斯带
- Act14OrientationOutro:        内蕴 vs 外蕴对照 · 为何定向至关重要 · 四卡总结与 §2-7 预告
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
    ORIGIN,
    Polygon,
    RIGHT,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    UP,
    VGroup,
    WHITE,
    config,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.style import (  # noqa: E402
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


def _fixed_w_card(
    inner: VGroup,
    width: float,
    border_color: str,
    pad_x: float = 0.25,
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


def _top_aligned_card(
    lines: list,
    width: float,
    height: float,
    border_color: str,
    pad_x: float = 0.24,
    pad_y: float = 0.19,
    buff: float = 0.11,
) -> VGroup:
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


def _edge_arrow(p0: np.ndarray, p1: np.ndarray, color: str, double: bool = False) -> VGroup:
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    d = d / np.linalg.norm(d)
    line = Line(p0, p1, color=color, stroke_width=2.8)
    if not double:
        tip = Arrow(mid - d * 0.16, mid + d * 0.18, buff=0, color=color, stroke_width=2.8, tip_length=0.17)
        return VGroup(line, tip)
    t1 = Arrow(mid - d * 0.28, mid - d * 0.03, buff=0, color=color, stroke_width=2.8, tip_length=0.15)
    t2 = Arrow(mid + d * 0.03, mid + d * 0.28, buff=0, color=color, stroke_width=2.8, tip_length=0.15)
    return VGroup(line, t1, t2)


# ===========================================================================
# Act 7: 莫比乌斯带显式方程 + 双图卡重叠区 W_1 ⊔ W_2 计算 + 正则性与法向
# ===========================================================================
class Act7MobiusGluingAndCalc(Scene):
    def construct(self):
        header = make_header(r"七、莫比乌斯带：双图卡覆盖与 $\det J = \pm 1$ 计算")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"把刚才 3D 里震撼的法向量翻转写进严格公式：用两张参数图卡覆盖整条莫比乌斯带 $M$！",
        )

        # ---- Top parametrization card ----
        eq_card = _fixed_w_card(
            VGroup(
                rich_zh(r"莫比乌斯带 $M$（半径 $2$ 中心圆 + 长度 $2$ 开线段绕半角 $u/2$ 旋转，do Carmo 例 3）", font_size=15.0, color=C_GOLD, weight="BOLD"),
                MathTex(
                    r"\mathbf{x}(u,v)=\Big(\big(2+v\cos\tfrac{u}{2}\big)\cos u,\;\big(2+v\cos\tfrac{u}{2}\big)\sin u,\;v\sin\tfrac{u}{2}\Big),"
                    r"\quad U=(0,2\pi)\times(-1,1)",
                    font_size=19.5, color=WHITE,
                ),
                rich_zh(
                    r"第二张图卡 $\bar{\mathbf{x}}(\bar{u},\bar{v})$ 取完全相同的表达式，定义域移位为 $\bar{U}=(-\pi,\pi)\times(-1,1)$（补上接缝 $u=0$）。",
                    font_size=13.5, color=C_BLUE_LIGHT,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            12.3, C_GOLD, pad_x=0.28, pad_y=0.12,
        ).to_edge(UP, buff=0.84)
        self.play(FadeIn(eq_card, shift=DOWN * 0.10), run_time=0.8)

        # ---- Left visual: Parameter ring U, U_bar & disconnected overlap W = W_1 ⊔ W_2 ----
        vis = RoundedRectangle(
            corner_radius=0.16, width=5.45, height=3.85,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_PANEL_BORDER, stroke_width=1.5,
        ).move_to(LEFT * 3.42 + DOWN * 0.78)
        vt = rich_zh(r"俯视中心圆：两块不连通重叠区 $W_1 \sqcup W_2$", font_size=15.0, color=C_BLUE_LIGHT, weight="BOLD").move_to(vis.get_top() + DOWN * 0.32)

        rc = vis.get_center() + DOWN * 0.08
        r_mid = 1.06
        # W_1 upper half (0, pi) in GREEN
        arc_w1 = Arc(radius=r_mid, start_angle=0.09, angle=np.pi - 0.18, arc_center=rc, color=C_GREEN, stroke_width=18, stroke_opacity=0.45)
        # W_2 lower half (pi, 2pi) in RED
        arc_w2 = Arc(radius=r_mid, start_angle=np.pi + 0.09, angle=np.pi - 0.18, arc_center=rc, color=C_RED, stroke_width=18, stroke_opacity=0.45)
        base_c = Circle(radius=r_mid, color=C_MUTED, stroke_width=1.4).move_to(rc)

        # Missing cuts: u=0 (right, missed by x) and u=pi (left, missed by x_bar)
        cut_0 = Line(rc + RIGHT * (r_mid - 0.24), rc + RIGHT * (r_mid + 0.24), color=C_BLUE_LIGHT, stroke_width=3.2)
        cut_pi = Line(rc + LEFT * (r_mid - 0.24), rc + LEFT * (r_mid + 0.24), color=C_PURPLE, stroke_width=3.2)
        lbl_c0 = rich_zh(r"$u=0$" + "\n" + r"($\mathbf{x}$ 缺口)", font_size=11.5, color=C_BLUE_LIGHT, aligned_edge=ORIGIN).next_to(cut_0, RIGHT, buff=0.08)
        lbl_cpi = rich_zh(r"$u=\pi$" + "\n" + r"($\bar{\mathbf{x}}$ 缺口)", font_size=11.5, color=C_PURPLE, aligned_edge=ORIGIN).next_to(cut_pi, LEFT, buff=0.08)

        lbl_w1 = MathTex(r"W_1:\; \det J = +1", font_size=18, color=C_GREEN).move_to(rc + UP * (r_mid + 0.34))
        lbl_w2 = MathTex(r"W_2:\; \det J = -1", font_size=18, color=C_RED).move_to(rc + DOWN * (r_mid + 0.34))

        # Contrast badge inside ring
        in_txt = rich_zh(r"对比圆柱面：" + "\n" + r"两块均 $\det J=+1$", font_size=11.5, color=C_MUTED, aligned_edge=ORIGIN).move_to(rc)

        self.play(
            FadeIn(vis, vt, base_c, arc_w1, arc_w2, cut_0, cut_pi, lbl_c0, lbl_cpi, lbl_w1, lbl_w2, in_txt),
            run_time=0.85,
        )

        # ---- Right calculations: W_1, W_2 + regularity & normal on v=0 ----
        rw = 6.58
        rx = RIGHT * 2.86

        cw1 = _fixed_w_card(
            VGroup(
                rich_zh(r"上半带 $W_1$：$u\in(0,\pi)$ 与 $\bar{u}\in(0,\pi)$（$y>0$）", font_size=14.2, color=C_GREEN, weight="BOLD"),
                MathTex(
                    r"\bar{u}=u,\;\;\bar{v}=v \;\Longrightarrow\; J_{W_1}=\begin{pmatrix}1 & 0\\ 0 & 1\end{pmatrix},\quad \det J_{W_1}=+1 > 0",
                    font_size=17.5, color=WHITE,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GREEN, pad_y=0.10,
        )

        cnorm = _fixed_w_card(
            VGroup(
                rich_zh(r"正则性与中心圆 $v=0$ 单位法向显式验算（右手法则 $\mathbf{e}_r,\mathbf{e}_\theta,\mathbf{e}_z$）", font_size=13.5, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(
                    r"|\mathbf{x}_u\wedge\mathbf{x}_v|^2 = \big(2+v\cos\tfrac{u}{2}\big)^2 + \tfrac{v^2}{4} > 1 > 0\;\;(\forall\,|v|<1)",
                    font_size=16.5, color=C_TEAL,
                ),
                MathTex(
                    r"N(u,0) = \big(\sin\tfrac{u}{2}\cos u,\;\sin\tfrac{u}{2}\sin u,\;-\cos\tfrac{u}{2}\big)",
                    font_size=16.8, color=WHITE,
                ),
                MathTex(
                    r"\lim_{u\to 0^+}N(u,0)=(0,0,-1),\qquad \lim_{u\to 2\pi^-}N(u,0)=(0,0,+1)!",
                    font_size=16.0, color=C_GOLD,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_BLUE_LIGHT, pad_y=0.10,
        )

        cw2_fixed = _fixed_w_card(
            VGroup(
                rich_zh(r"下半带 $W_2$：$u\in(\pi,2\pi)$ 与 $\bar{u}\in(-\pi,0)$（$y<0$）", font_size=14.2, color=C_RED, weight="BOLD"),
                MathTex(
                    r"\bar{u}=u-2\pi \;\Rightarrow\; \cos\tfrac{\bar{u}}{2}=-\cos\tfrac{u}{2},\;\; \sin\tfrac{\bar{u}}{2}=-\sin\tfrac{u}{2}",
                    font_size=16.8, color=C_GOLD,
                ),
                rich_zh(
                    r"为使 $\bar{\mathbf{x}}=\mathbf{x}$ 必须 $\bar{v}=-v \Rightarrow J_{W_2}=\begin{pmatrix}1 & 0\\ 0 & -1\end{pmatrix}$，$\det J_{W_2}=-1<0$！",
                    font_size=13.0, color=C_RED,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_RED, pad_y=0.10,
        )

        rcol = VGroup(cw1, cw2_fixed, cnorm).arrange(DOWN, buff=0.14).move_to(rx + DOWN * 0.78)

        self.play(FadeIn(cw1, shift=LEFT * 0.12), run_time=0.75)
        self.play(Indicate(arc_w1, color=C_GREEN, scale_factor=1.03), run_time=0.45)

        cap = _swap_caption(
            self,
            cap,
            r"关键就在半角 $u/2$！在 $W_2$ 上 $\bar{u}=u-2\pi$ 使 $\cos(\bar{u}/2),\sin(\bar{u}/2)$ 同时变号，迫使 $\bar{v}=-v$！",
        )
        self.play(FadeIn(cw2_fixed, shift=LEFT * 0.12), run_time=0.85)
        self.play(Indicate(arc_w2, color=C_RED, scale_factor=1.03), run_time=0.45)

        cap = _swap_caption(
            self,
            cap,
            r"并且 $|\mathbf{x}_u\wedge\mathbf{x}_v| > 1$ 处处正则；沿中心圆 $v=0$，$N(u,0)$ 从 $(0,0,-1)$ 连续翻成 $(0,0,+1)$！",
        )
        self.play(FadeIn(cnorm, shift=LEFT * 0.12), run_time=0.85)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 8: 破除误区 + 莫比乌斯带不可定向的两种严格证明
# ===========================================================================
class Act8MobiusRigorousProof(Scene):
    def construct(self):
        header = make_header("八、严格证明：为何任何图册都救不了莫比乌斯带？")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"初学者最常见的质疑：你只证明了 $\{\mathbf{x},\bar{\mathbf{x}}\}$ 这两张图卡失败——万一有人造出 100 张更聪明的图卡呢？",
        )

        # Top warning banner addressing the exact trap!
        trap = _fixed_w_card(
            VGroup(
                rich_zh(r"警钟：经典逻辑陷阱", font_size=16.5, color=C_RED, weight="BOLD"),
                rich_zh(
                    r"仅发现某一组图卡出现 $\det J_{W_1}=+1,\;\det J_{W_2}=-1$，还不够！必须证明：不存在任何相容定向图册 $\mathcal{A}$！",
                    font_size=14.6, color=WHITE,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            12.2, C_RED, pad_x=0.30, pad_y=0.13,
        ).to_edge(UP, buff=0.86)
        self.play(FadeIn(trap, shift=DOWN * 0.10), run_time=0.75)

        # ---- Two independent, airtight rigorous proofs side by side ----
        p1 = _top_aligned_card([
            rich_zh(r"证法一：do Carmo 任意图册反证法（纯内蕴）", font_size=16.0, color=C_GOLD, weight="BOLD"),
            rich_zh(r"反设 $M$ 存在定向图册 $\mathcal{A}=\{(\mathbf{y}_\alpha,V_\alpha)\}$（全 $\det>0$）。", font_size=13.2, color=WHITE),
            rich_zh(r"① 对任意 $q\in\mathbf{x}(U)$，选 $\mathbf{y}_\alpha$ 覆盖 $q$，定义符号：", font_size=13.0, color=WHITE),
            MathTex(r"\sigma_{\mathbf{x}}(q):=\operatorname{sgn}\det(\mathbf{y}_\alpha^{-1}\circ\mathbf{x})\big|_{\mathbf{x}^{-1}(q)}\in\{\pm 1\}", font_size=16.0, color=C_BLUE_LIGHT),
            rich_zh(r"　由 $\det(\mathbf{y}_\beta^{-1}\circ\mathbf{y}_\alpha)>0$，$\sigma_{\mathbf{x}}(q)$ 与 $\alpha$ 无关！", font_size=12.6, color=C_MUTED),
            rich_zh(r"② $U,\bar{U}$ 均连通且 $\sigma$ 连续，故必为常数：", font_size=13.0, color=WHITE),
            MathTex(r"\sigma_{\mathbf{x}}(p)\equiv c_1\in\{\pm 1\},\qquad \sigma_{\bar{\mathbf{x}}}(p)\equiv c_2\in\{\pm 1\}", font_size=16.5, color=C_GOLD),
            rich_zh(r"③ 在重叠点 $p\in W$ 用链式法则过桥 $\mathbf{y}_\alpha$：", font_size=13.0, color=WHITE),
            MathTex(r"\operatorname{sgn}\det(\bar{\mathbf{x}}^{-1}\circ\mathbf{x})(p) = c_2^{-1} c_1 = c_1 c_2 = \mathrm{const}!", font_size=16.0, color=C_PURPLE),
            rich_zh(r"④ 取 $p_1\in W_1,\; p_2\in W_2$：", font_size=13.0, color=WHITE),
            rich_zh(r"$+1 = \det J(p_1) = c_1 c_2 = \det J(p_2) = -1$　矛盾！", font_size=13.8, color=C_RED, weight="BOLD"),
        ], 5.90, 4.18, C_GOLD, pad_x=0.22, pad_y=0.16, buff=0.088).move_to(LEFT * 3.12 + DOWN * 0.56)

        p2 = _top_aligned_card([
            rich_zh(r"证法二：命题 1 单位法向量场反证法（几何最速）", font_size=16.0, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"反设 $M$ 可定向。由命题 1，存在全局连续单位法场：", font_size=13.2, color=WHITE),
            MathTex(r"\mathcal{N}: M \longrightarrow S^2 \subset \mathbb{R}^3,\qquad |\mathcal{N}(p)|\equiv 1", font_size=16.8, color=C_BLUE_LIGHT),
            rich_zh(r"① 沿中心圆 $\gamma(u)=\mathbf{x}(u,0)$（$u\in(0,2\pi)$）定义：", font_size=13.0, color=WHITE),
            MathTex(r"g(u) := \big\langle \mathcal{N}(\gamma(u)),\; N(u,0)\big\rangle \in \{+1,-1\}", font_size=16.5, color=C_GOLD),
            rich_zh(r"② $g$ 在连通开区间 $(0,2\pi)$ 上连续，故必为常数 $\varepsilon\in\{\pm 1\}$：", font_size=12.9, color=WHITE),
            MathTex(r"\mathcal{N}(\gamma(u)) \equiv \varepsilon\,N(u,0),\qquad \forall\,u\in(0,2\pi)", font_size=16.5, color=C_GREEN),
            rich_zh(r"③ 令 $p_0=(2,0,0),\; N_0=(0,0,-1)$，取 $u\to 0^+$ 与 $u\to 2\pi^-$：", font_size=12.7, color=WHITE),
            rich_zh(r"$\mathcal{N}(p_0) = \varepsilon N_0$　与　$\mathcal{N}(p_0) = -\varepsilon N_0$", font_size=14.0, color=C_PURPLE),
            rich_zh(r"④ 由 $\mathcal{N}$ 在 $p_0$ 处连续，两极限必相等：", font_size=13.0, color=WHITE),
            MathTex(r"\mathcal{N}(p_0) = -\mathcal{N}(p_0) \;\Rightarrow\; \mathcal{N}(p_0)=\mathbf{0}\;\;(|\mathcal{N}|=1!)", font_size=16.0, color=C_RED),
        ], 5.90, 4.18, C_BLUE_LIGHT, pad_x=0.22, pad_y=0.16, buff=0.088).move_to(RIGHT * 3.12 + DOWN * 0.56)

        # Clean reveal of Proof 1
        self.play(FadeIn(p1[0]), FadeIn(p1[1][0], p1[1][1]), run_time=0.65)
        self.play(FadeIn(p1[1][2], p1[1][3], p1[1][4]), run_time=0.8)
        self.play(FadeIn(p1[1][5], p1[1][6]), run_time=0.75)
        self.play(FadeIn(p1[1][7], p1[1][8]), run_time=0.75)
        self.play(FadeIn(p1[1][9], p1[1][10]), run_time=0.70)
        self.play(Indicate(p1[1][10], color=C_RED, scale_factor=1.05), run_time=0.55)

        # Clean reveal of Proof 2
        cap = _swap_caption(
            self,
            cap,
            r"再看证法二：借助命题 1 只需沿着中心圆取左右极限，立刻推出 $\mathcal{N}(p_0)=-\mathcal{N}(p_0)=\mathbf{0}$ 的矛盾！",
        )
        self.play(FadeIn(p2[0]), FadeIn(p2[1][0], p2[1][1], p2[1][2]), run_time=0.7)
        self.play(FadeIn(p2[1][3], p2[1][4]), run_time=0.75)
        self.play(FadeIn(p2[1][5], p2[1][6]), run_time=0.75)
        self.play(FadeIn(p2[1][7], p2[1][8]), run_time=0.75)
        self.play(FadeIn(p2[1][9], p2[1][10]), run_time=0.70)
        self.play(Indicate(p2[1][10], color=C_RED, scale_factor=1.05), run_time=0.55)

        # Verdict pill
        cap = _swap_caption(
            self,
            cap,
            r"定理得证：莫比乌斯带 $M$ 是不可定向正则曲面！无论换用多少张图卡，都无法消除这个整体拓扑障碍！",
        )
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 10: 命题 2（正则值原像必可定向）+ 经典水平面 + 惊人推论
# ===========================================================================
class Act10Prop2RegularValue(Scene):
    def construct(self):
        header = make_header("十、命题 2：正则值的原像必可定向")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"结合 §2-2 的正则值定理与命题 1，我们立刻收获一台「批量生产可定向曲面」的超级引擎——两行证毕！",
        )

        # Top theorem + 2-line proof card
        prop2 = _fixed_w_card(
            VGroup(
                rich_zh(r"命题 2（do Carmo §2-6）：设 $f: U\subset\mathbb{R}^3\to\mathbb{R}$ 可微（$U$ 开），$a\in\mathbb{R}$ 为正则值，则 $S=f^{-1}(a)$ 必可定向！", font_size=15.0, color=C_GOLD, weight="BOLD"),
                rich_zh(r"证明：在每点 $p\in S$，因 $a$ 是正则值故 $\nabla f(p)=(f_x,f_y,f_z)\neq\mathbf{0}$；对任一过 $p$ 曲线 $\alpha(t)\subset S$，", font_size=13.6, color=WHITE),
                MathTex(
                    r"\frac{d}{dt}f(\alpha(t))\Big|_{t=0}=\langle\nabla f(p),\alpha'(0)\rangle=0 \;\Longrightarrow\; \nabla f(p)\perp T_p(S)"
                    r"\;\Longrightarrow\; N(p):=\frac{\nabla f(p)}{|\nabla f(p)|}\;\;(C^\infty,\;|N|=1)\quad\blacksquare",
                    font_size=17.4, color=C_GREEN,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.09),
            12.3, C_GOLD, pad_x=0.28, pad_y=0.14,
        ).to_edge(UP, buff=0.84)
        self.play(FadeIn(prop2, shift=DOWN * 0.10), run_time=0.85)
        self.play(Indicate(prop2[1][2], color=C_GREEN, scale_factor=1.03), run_time=0.55)

        # ---- 4 classic examples grid ----
        ex_data = [
            ("球面 $S^2(R)$", r"f = x^2+y^2+z^2 - R^2", r"N = \frac{(x,y,z)}{R}", "1 连通支 $\\Rightarrow$ 2 种定向", C_BLUE_LIGHT),
            ("椭球面", r"f = \frac{x^2}{a^2}+\frac{y^2}{b^2}+\frac{z^2}{c^2}-1", r"\nabla f = 2\big(\frac{x}{a^2},\frac{y}{b^2},\frac{z}{c^2}\big)", "处处 $\\nabla f\\neq\\mathbf{0}$，2 种定向", C_TEAL),
            ("环面 $T^2$", r"f = \big(\sqrt{x^2+y^2}-a\big)^2+z^2-r^2", r"U = \mathbb{R}^3\setminus\{z\text{-axis}\}", "$a>r>0$，开集 $U$ 上光滑", C_GREEN),
            ("双叶双曲面", r"f = z^2-x^2-y^2-1", r"\nabla f = (-2x,-2y,2z)", "2 连通支 $\\Rightarrow$ $2^2=4$ 种定向！", C_PURPLE),
        ]
        ex_cards = VGroup()
        for t_s, f_s, n_s, note_s, col in ex_data:
            c = _top_aligned_card([
                rich_zh(t_s, font_size=15.8, color=col, weight="BOLD"),
                MathTex(f_s, font_size=16.5, color=WHITE),
                MathTex(n_s, font_size=16.2, color=C_GOLD),
                rich_zh(note_s, font_size=12.6, color=C_MUTED),
            ], 2.90, 2.28, col, pad_x=0.18, pad_y=0.16, buff=0.11)
            ex_cards.add(c)
        ex_cards.arrange(RIGHT, buff=0.22).move_to(DOWN * 0.44)

        cap = _swap_caption(
            self,
            cap,
            r"球面、椭球面、环面、双曲面一行秒杀！特别注意：双叶双曲面有两片不连通分支，所以共有 $2^2=4$ 种定向！",
        )
        for c in ex_cards:
            self.play(FadeIn(c, shift=UP * 0.14), run_time=0.40)
        self.wait(0.85)

        # ---- Mind-blowing Corollary (contrapositive!) ----
        cor = _fixed_w_card(
            VGroup(
                rich_zh(r"惊人推论（逆否命题）：莫比乌斯带 $M$ 绝不是任何光滑函数的正则水平面！", font_size=15.6, color=C_RED, weight="BOLD"),
                rich_zh(
                    r"不存在任何开集 $U\subset\mathbb{R}^3$（哪怕只包住 $M$ 的极薄管状邻域！）及可微函数 $f: U\to\mathbb{R}$ 与正则值 $a$，使 $M=f^{-1}(a)$。",
                    font_size=13.3, color=WHITE,
                ),
                rich_zh(
                    r"对照：局部可以（每点小邻域都是某 $f^{-1}(a)$），全局不行！这正是「局部几何 vs 整体拓扑」的本质鸿沟。",
                    font_size=13.0, color=C_GOLD,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            12.3, C_RED, pad_x=0.28, pad_y=0.13,
        ).move_to(DOWN * 2.26)

        cap = _swap_caption(
            self,
            cap,
            r"反过来用命题 2：莫比乌斯带局部能写成隐式方程，但全局绝不可能写成 $f(x,y,z)=a$ 且 $\nabla f\neq\mathbf{0}$！",
        )
        self.play(FadeIn(cor, shift=UP * 0.14), run_time=0.85)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 12: 微分同胚不变性 + 对径映射反定向 + 闭不可定向曲面多边形粘合
# ===========================================================================
class Act12DiffeoAntipodalAndClosed(Scene):
    def construct(self):
        header = make_header(r"十二、微分同胚不变性 · 对径映射与闭曲面粘合")
        self.play(FadeIn(header), run_time=0.35)

        # ---- PART A: Diffeomorphism invariance & Antipodal map on S^1 vs S^2 ----
        cap = _swap_caption(
            self,
            None,
            r"可定向性是微分拓扑不变量：微分同胚必保持可定向性；但同一个曲面上的自微分同胚却可能「反转」定向！",
        )

        left_card = _top_aligned_card([
            rich_zh(r"1. 微分同胚保持可定向性（3 行证明）", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"设 $\varphi: S_1\to S_2$ 为微分同胚，$S_1$ 有定向图册 $\{\mathbf{x}_\alpha\}$。", font_size=13.5, color=WHITE),
            rich_zh(r"令 $\mathbf{y}_\alpha := \varphi\circ\mathbf{x}_\alpha$ 构成 $S_2$ 的图册，计算过渡映射：", font_size=13.3, color=C_MUTED),
            MathTex(
                r"\mathbf{y}_\alpha^{-1}\circ\mathbf{y}_\beta = \mathbf{x}_\alpha^{-1}\circ\varphi^{-1}\circ\varphi\circ\mathbf{x}_\beta = \mathbf{x}_\alpha^{-1}\circ\mathbf{x}_\beta!",
                font_size=16.2, color=C_GOLD,
            ),
            rich_zh(r"过渡函数一模一样，$\det J>0$ 自动继承 $\Rightarrow S_2$ 可定向！", font_size=13.4, color=C_GREEN),
            Line(LEFT * 2.5, RIGHT * 2.5, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"2. 遗传推论（开子集与内嵌莫比乌斯带）", font_size=15.5, color=C_TEAL, weight="BOLD"),
            rich_zh(r"$\bullet$ 可定向曲面的任何开子集必可定向（限制图册）。", font_size=13.1, color=WHITE),
            rich_zh(r"$\bullet$ 逆否：只要 $S$ 包含一个莫比乌斯带开子集，", font_size=13.1, color=C_RED),
            rich_zh(r"　$S$ 就立刻不可定向！（最强大的判别利器！）", font_size=13.1, color=C_GOLD),
        ], 5.88, 4.38, C_BLUE_LIGHT, pad_x=0.24, pad_y=0.20, buff=0.11).move_to(LEFT * 3.12 + DOWN * 0.04)

        right_card = _top_aligned_card([
            rich_zh(r"3. 经典例：对径映射 $A(p)=-p$ 的手性对比", font_size=16.5, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"在 $S^1\subset\mathbb{R}^2$ 上：$A(x,y)=(-x,-y)$ 是旋转 $\pi$，", font_size=13.4, color=WHITE),
            rich_zh(r"$\det(-I_2)=(-1)^2=+1 \;\Longrightarrow\;$ 保持定向！", font_size=14.0, color=C_GREEN, weight="BOLD"),
            Line(LEFT * 2.5, RIGHT * 2.5, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"在 $S^2\subset\mathbb{R}^3$ 上：取正定向外法向 $N(p)=p$，", font_size=13.4, color=WHITE),
            rich_zh(r"取 $T_p(S^2)$ 正定向标准正交基 $\{e_1,e_2\}$，满足 $e_1\wedge e_2=p$：", font_size=13.1, color=C_MUTED),
            MathTex(r"dA_p(v)=-v \implies dA_p(e_1)\wedge dA_p(e_2)=(-e_1)\wedge(-e_2)", font_size=15.6, color=WHITE),
            MathTex(r"= +\,e_1\wedge e_2 = +p = -(-p) = -N\big(A(p)\big)!", font_size=16.8, color=C_RED),
            rich_zh(r"$\det(-I_3)=-1$：$S^2$ 上对径映射严格反转定向！", font_size=13.5, color=C_RED, weight="BOLD"),
            rich_zh(r"这正是把 $p\sim -p$ 粘合得到 $\mathbb{R}P^2$ 后定向崩塌的根源！", font_size=12.8, color=C_GOLD),
        ], 5.88, 4.38, C_PURPLE, pad_x=0.24, pad_y=0.20, buff=0.105).move_to(RIGHT * 3.12 + DOWN * 0.04)

        self.play(FadeIn(left_card, shift=RIGHT * 0.14), run_time=0.85)
        self.wait(0.6)
        self.play(FadeIn(right_card, shift=LEFT * 0.14), run_time=0.85)
        self.play(Indicate(right_card[1][7], color=C_RED, scale_factor=1.04), run_time=0.55)
        self.wait(1.4)
        self.play(FadeOut(left_card, right_card), run_time=0.48)

        # ---- PART B: Polygon gluing diagrams (Torus vs Klein Bottle vs RP^2) ----
        cap = _swap_caption(
            self,
            cap,
            r"莫比乌斯带不是紧致的（有缺口边界）；若把正方形四条边两两粘合，就能造出无边紧致曲面！",
        )

        specs = [
            ("环面 $T^2$", "可定向 · 可嵌入 $\\mathbb{R}^3$", C_GREEN, "torus", "无反扭边，无莫比乌斯带"),
            ("克莱因瓶 $K$", "不可定向 · $\\mathbb{R}^3$ 中必自交", C_RED, "klein", "金带 = 内嵌莫比乌斯带！"),
            ("实射影平面 $\\mathbb{R}P^2$", "不可定向 · $S^2/\\{p\\sim -p\\}$", C_PURPLE, "rp2", "金带 = 内嵌莫比乌斯带！"),
        ]
        panels = VGroup()
        mobius_bands = []
        s_len = 2.08

        for title_s, sub_s, col, kind, foot_s in specs:
            pbox = RoundedRectangle(
                corner_radius=0.16, width=3.92, height=4.42,
                fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=col, stroke_width=1.6,
            )
            pt = rich_zh(title_s, font_size=17.5, color=col, weight="BOLD").move_to(pbox.get_top() + DOWN * 0.36)
            ps = rich_zh(sub_s, font_size=12.4, color=C_MUTED).next_to(pt, DOWN, buff=0.06)

            sq_c = pbox.get_center() + DOWN * 0.12
            sq = Square(side_length=s_len, fill_color=col, fill_opacity=0.10, stroke_width=0).move_to(sq_c)
            bl = sq.get_corner(DOWN + LEFT)
            br = sq.get_corner(DOWN + RIGHT)
            tl = sq.get_corner(UP + LEFT)
            tr = sq.get_corner(UP + RIGHT)

            if kind == "torus":
                e_top = _edge_arrow(tl, tr, C_BLUE_LIGHT, double=False)
                e_bot = _edge_arrow(bl, br, C_BLUE_LIGHT, double=False)
                e_lft = _edge_arrow(bl, tl, C_GREEN, double=True)
                e_rgt = _edge_arrow(br, tr, C_GREEN, double=True)
                band = Rectangle(width=s_len, height=0.58, fill_color=C_GREEN, fill_opacity=0.28, stroke_color=C_GREEN, stroke_width=1.6).move_to(sq_c)
                b_lbl = rich_zh(r"圆柱带", font_size=12.5, color=C_GREEN).move_to(sq_c)
            elif kind == "klein":
                e_top = _edge_arrow(tl, tr, C_BLUE_LIGHT, double=False)
                e_bot = _edge_arrow(bl, br, C_BLUE_LIGHT, double=False)
                e_lft = _edge_arrow(bl, tl, C_RED, double=True)
                e_rgt = _edge_arrow(tr, br, C_RED, double=True)  # Reversed!
                band = Rectangle(width=s_len, height=0.58, fill_color=C_GOLD, fill_opacity=0.34, stroke_color=C_GOLD, stroke_width=2.0).move_to(sq_c)
                b_lbl = rich_zh(r"莫比乌斯带 $M$", font_size=12.2, color=C_GOLD, weight="BOLD").move_to(sq_c)
            else:
                e_top = _edge_arrow(tl, tr, C_BLUE_LIGHT, double=False)
                e_bot = _edge_arrow(br, bl, C_BLUE_LIGHT, double=False)  # Reversed!
                e_lft = _edge_arrow(bl, tl, C_RED, double=True)
                e_rgt = _edge_arrow(tr, br, C_RED, double=True)  # Reversed!
                band = Rectangle(width=s_len, height=0.58, fill_color=C_GOLD, fill_opacity=0.34, stroke_color=C_GOLD, stroke_width=2.0).move_to(sq_c)
                b_lbl = rich_zh(r"莫比乌斯带 $M$", font_size=12.2, color=C_GOLD, weight="BOLD").move_to(sq_c)

            a_top = MathTex("a", font_size=19, color=C_BLUE_LIGHT).next_to(e_top, UP, buff=0.14)
            a_bot = MathTex("a", font_size=19, color=C_BLUE_LIGHT).next_to(e_bot, DOWN, buff=0.14)
            b_lft = MathTex("b", font_size=19, color=C_GREEN if kind == "torus" else C_RED).next_to(e_lft, LEFT, buff=0.16)
            b_rgt = MathTex("b", font_size=19, color=C_GREEN if kind == "torus" else C_RED).next_to(e_rgt, RIGHT, buff=0.16)

            pf = rich_zh(foot_s, font_size=12.5, color=C_GOLD if kind != "torus" else C_GREEN).move_to(pbox.get_bottom() + UP * 0.30)
            mob_grp = VGroup(band, b_lbl, pf) if kind != "torus" else VGroup(band, b_lbl)
            mobius_bands.append((kind, mob_grp))
            if kind == "torus":
                panels.add(VGroup(pbox, pt, ps, sq, e_top, e_bot, e_lft, e_rgt, a_top, a_bot, b_lft, b_rgt, pf, mob_grp))
            else:
                panels.add(VGroup(pbox, pt, ps, sq, e_top, e_bot, e_lft, e_rgt, a_top, a_bot, b_lft, b_rgt, mob_grp))

        panels.arrange(RIGHT, buff=0.26).move_to(DOWN * 0.04)

        for p in panels:
            base_items = p[:-1]
            self.play(FadeIn(base_items, shift=UP * 0.14), run_time=0.55)
        self.wait(0.5)

        cap = _swap_caption(
            self,
            cap,
            r"一秒秒杀不可定向性：克莱因瓶和 $\mathbb{R}P^2$ 中央横向切出一条带子，左右反向粘合——正是一条内嵌莫比乌斯带！",
        )
        self.play(*[FadeIn(mg) for _, mg in mobius_bands], run_time=0.8)
        self.play(
            Indicate(mobius_bands[1][1], color=C_GOLD, scale_factor=1.06),
            Indicate(mobius_bands[2][1], color=C_GOLD, scale_factor=1.06),
            run_time=0.65,
        )
        self.wait(1.8)
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 14: 内蕴 vs 外蕴对照 · 为何定向重要 · 四卡总结与 §2-7 预告
# ===========================================================================
class Act14OrientationOutro(Scene):
    def construct(self):
        header = make_header("十四、几何深意 · 全节总结与下节预告")
        self.play(FadeIn(header), run_time=0.35)

        # ---- PART A: Intrinsic vs Extrinsic + Why Orientation Matters ----
        cap = _swap_caption(
            self,
            None,
            r"区分「内蕴可定向」与「外蕴双侧性」，再看定向如何为后续第三、四章奠定根基！",
        )

        cmp_l = _top_aligned_card([
            rich_zh(r"内蕴 vs 外蕴（重要辨析）", font_size=17.5, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"$\bullet$ 可定向（orientable）：纯内蕴概念，", font_size=13.8, color=WHITE),
            rich_zh(r"　仅依赖过渡映射 $\det(J_h)>0$（蚂蚁自己能测！）。", font_size=13.3, color=C_MUTED),
            rich_zh(r"$\bullet$ 双侧（two-sided）：依赖环境空间 $\mathbb{R}^3$，", font_size=13.8, color=WHITE),
            rich_zh(r"　由全局单位法场 $\pm N$ 区分正面与反面。", font_size=13.3, color=C_MUTED),
            rich_zh(r"$\bullet$ 在可定向的 $\mathbb{R}^3$ 中，命题 1 保证了：", font_size=13.8, color=C_GOLD),
            rich_zh(r"　正则曲面可定向 $\iff$ 存在全局法场（双侧）！", font_size=13.6, color=C_GREEN, weight="BOLD"),
        ], 5.82, 3.16, C_BLUE_LIGHT, pad_x=0.26, pad_y=0.22, buff=0.13).move_to(LEFT * 3.10 + UP * 0.24)

        cmp_r = _top_aligned_card([
            rich_zh(r"为什么定向如此重要？", font_size=17.5, color=C_GOLD, weight="BOLD"),
            rich_zh(r"1. 第 3 章高斯映射 $N: S\to S^2$：", font_size=13.8, color=WHITE),
            rich_zh(r"　决定主曲率 $k_1,k_2$ 与平均曲率 $H$ 的符号", font_size=13.2, color=C_MUTED),
            rich_zh(r"　（注：高斯曲率 $K=k_1 k_2$ 与 $N\to -N$ 无关！）。", font_size=12.8, color=C_TEAL),
            rich_zh(r"2. 向量场通量与 Stokes / Gauss 定理：", font_size=13.8, color=WHITE),
            rich_zh(r"　$\iint_S \langle F, N\rangle\,dA$ 必须有连续一致的 $N$。", font_size=13.2, color=C_MUTED),
            rich_zh(r"3. 第 4 章有向测地曲率 $k_g$ 与 Gauss-Bonnet！", font_size=13.8, color=C_PURPLE, weight="BOLD"),
        ], 5.82, 3.16, C_GOLD, pad_x=0.26, pad_y=0.22, buff=0.13).move_to(RIGHT * 3.10 + UP * 0.24)

        foot = rich_zh(
            r"经典整体事实：$\mathbb{R}^3$ 中任何紧致（无边闭）正则曲面必可定向（Jordan-Brouwer 分离定理）！",
            font_size=15.0, color=C_GREEN,
        ).move_to(DOWN * 1.92)
        _fit_w(foot, 11.9)

        self.play(FadeIn(cmp_l, shift=RIGHT * 0.14), FadeIn(cmp_r, shift=LEFT * 0.14), run_time=0.85)
        self.play(FadeIn(foot, shift=UP * 0.08), run_time=0.6)
        self.wait(1.65)
        self.play(FadeOut(cmp_l, cmp_r, foot), run_time=0.45)

        # ---- PART B: 4-card summary + §2-7 teaser ----
        cards_data = [
            ("1. 定义与双图卡", r"\det\!\left(\frac{\partial(u,v)}{\partial(\bar{u},\bar{v})}\right)>0", "连通曲面恰 2 种定向\n双图卡连通交必可定向", C_BLUE_LIGHT),
            ("2. 命题 1 法场", "RICH:$S$ 可定向 $\\Leftrightarrow \\exists\\,N$", r"$\bar{N}=\operatorname{sgn}(\det J)N$" + "\n" + r"连续即光滑单位法场", C_GOLD),
            ("3. 莫比乌斯带", r"\det J_{W_1}=+1,\; \det J_{W_2}=-1", "两种严格反证法\n半扭次数奇偶决定定向", C_RED),
            ("4. 命题 2 与拓扑", r"N = \frac{\nabla f}{|\nabla f|}", r"正则水平面必可定向" + "\n" + r"$A(p)=-p$ 反转 $S^2$", C_PURPLE),
        ]
        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=18.5, color=col, weight="BOLD")
            m_m = _fit_w(
                rich_zh(math_s[5:], font_size=18.0, color=WHITE) if math_s.startswith("RICH:") else MathTex(math_s, font_size=18.5, color=WHITE),
                2.70,
            )
            d_m = _fit_w(rich_zh(desc_s, font_size=13.6, color=C_MUTED, aligned_edge=ORIGIN), 2.74)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=3.02,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_m.move_to(box.get_top() + DOWN * 0.50)
            m_m.move_to(box.get_center() + DOWN * 0.02)
            d_m.move_to(box.get_bottom() + UP * 0.62)
            cards.add(VGroup(box, t_m, m_m, d_m))
        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.86)

        cap = _swap_caption(
            self,
            cap,
            r"§2-6 完整收官：从局部 Jacobian 符号到全局法场与拓扑障碍，我们彻底掌握了曲面的「正面与反面」！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.40)
        self.wait(0.75)

        teaser_in = VGroup(
            zh("下一节 §2-7：紧致可定向曲面的刻画（Characterization of Compact Orientable Surfaces）", font_size=20.5, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"既然 $\mathbb{R}^3$ 中所有紧致正则曲面都可定向，那紧致连通曲面在拓扑上到底有多少种形状？"
                + "\n"
                + r"答案惊人简洁：全部同胚于球面 $S^2$ 或 $g$ 个环面的连通和（亏格 $g$ 与欧拉示性数 $\chi=2-2g$）！",
                font_size=15.5, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.15)
        _fit_w(teaser_in, 11.4)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.46)

        cap = _swap_caption(
            self,
            cap,
            r"下一节 §2-7，走进紧致可定向曲面的拓扑分类：球面、环面、双环面……一切由亏格 $g$ 唯一决定！",
        )
        self.play(Indicate(cards[2][2], color=C_RED, scale_factor=1.05), run_time=0.55)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.80)
        self.wait(2.2)
        self.play(FadeOut(*self.mobjects), run_time=0.75)
