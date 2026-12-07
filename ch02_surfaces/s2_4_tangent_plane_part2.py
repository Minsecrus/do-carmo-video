r"""
do Carmo《曲线与曲面的微分几何》 §2-4 切平面与映射的微分 — Part 2 (Manim CE 2D)
(The Tangent Plane; The Differential of a Map)

包含 4 幕：
- Act7Prop2DiffProof:       映射微分定义 dφ_p(w)=(φ∘α)'(0) + Proposition 2 (良定义性/线性性/Jacobian 矩阵) + 链式法则
- Act8ClassicDiffExamples:  do Carmo 四大经典微分算例（旋转限制 / 高度函数 / 平方距离 / 阿基米德投影面积彩蛋）
- Act10InverseFuncThm:      定义 2 (局部微分同胚) + Proposition 3 (曲面反函数定理) 3 步严格证明 + 双反例辨析
- Act12TangentOutro:        全节 4 卡片核心总结 + §2-5 第一基本形式与面积预告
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
    WHITE,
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


def _fixed_w_card(inner: VGroup, width: float, border_color: str, pad_x: float = 0.25, pad_y: float = 0.13) -> VGroup:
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
# Act 7: 映射微分定义 + Proposition 2 (良定义性、线性性、Jacobian 矩阵) + 链式法则
# ===========================================================================
class Act7Prop2DiffProof(Scene):
    def construct(self):
        header = make_header(r"七、命题 2：映射的微分 $d\varphi_p$ 与 Jacobian 矩阵")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"刚才在 3D 中看到：两条在 $p$ 处同速的曲线，推前之后在 $\varphi(p)$ 处依然同速！现在用坐标链式法则严格证明命题 2！",
        )

        # Top statement card
        thm_in = VGroup(
            rich_zh(r"命题 2（映射微分的良定义性与线性性 · do Carmo §2-4）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $\varphi: V_1\subset S_1\to S_2$ 在 $p$ 可微。对 $w\in T_p(S_1)$，取曲线 $\alpha:(-\varepsilon,\varepsilon)\to V_1$ 使 $\alpha(0)=p,\;\alpha'(0)=w$，",
                font_size=14, color=WHITE,
            ),
            rich_zh(
                r"定义 $d\varphi_p(w) := (\varphi\circ\alpha)'(0) \in T_{\varphi(p)}(S_2)$。则 $d\varphi_p(w)$ 与曲线 $\alpha$ 选取无关，且 $d\varphi_p$ 是线性映射！",
                font_size=14, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(thm_in, 11.8)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.14).to_edge(UP, buff=0.88)
        self.play(FadeIn(thm_card, shift=DOWN * 0.10), run_time=0.85)

        # Left diagram: Tangent space pushforward commutative square + chain rule
        l_box = RoundedRectangle(
            corner_radius=0.16, width=4.80, height=4.16,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_PURPLE, stroke_width=1.5,
        ).move_to(LEFT * 4.04 + DOWN * 0.62)
        lc = l_box.get_center()

        # Top: T_p(S_1) -> T_{\varphi(p)}(S_2)
        t1_r = RoundedRectangle(corner_radius=0.11, width=1.62, height=0.72, fill_color=C_BLUE, fill_opacity=0.20, stroke_color=C_BLUE_LIGHT, stroke_width=1.7).move_to(lc + np.array([-1.28, 1.16, 0]))
        t1_l = MathTex(r"T_p(S_1)", font_size=17, color=C_BLUE_LIGHT).move_to(t1_r)

        t2_r = RoundedRectangle(corner_radius=0.11, width=1.68, height=0.72, fill_color=C_GREEN, fill_opacity=0.20, stroke_color=C_GREEN, stroke_width=1.7).move_to(lc + np.array([1.28, 1.16, 0]))
        t2_l = MathTex(r"T_{\varphi(p)}(S_2)", font_size=16, color=C_GREEN).move_to(t2_r)

        top_a = Arrow(t1_r.get_right(), t2_r.get_left(), color=C_GOLD, buff=0.06, stroke_width=2.8, tip_length=0.13)
        top_al = MathTex(r"d\varphi_p", font_size=18, color=C_GOLD).next_to(top_a, UP, buff=0.06)

        # Middle: R^2 -> R^2 via J_{\tilde\varphi}(q)
        r1_r = RoundedRectangle(corner_radius=0.11, width=1.62, height=0.68, fill_color=C_BLUE, fill_opacity=0.12, stroke_color=C_BLUE, stroke_width=1.5).move_to(lc + np.array([-1.28, -0.32, 0]))
        r1_l = MathTex(r"\mathbb{R}^2\;(\mathcal{B}_1)", font_size=16, color=C_BLUE_LIGHT).move_to(r1_r)

        r2_r = RoundedRectangle(corner_radius=0.11, width=1.68, height=0.68, fill_color=C_GREEN, fill_opacity=0.12, stroke_color=C_GREEN, stroke_width=1.5).move_to(lc + np.array([1.28, -0.32, 0]))
        r2_l = MathTex(r"\mathbb{R}^2\;(\mathcal{B}_2)", font_size=16, color=C_GREEN).move_to(r2_r)

        mid_a = Arrow(r1_r.get_right(), r2_r.get_left(), color=C_PURPLE, buff=0.06, stroke_width=2.6, tip_length=0.13)
        mid_al = MathTex(r"J_{\tilde{\varphi}}(q)", font_size=16, color="#E9D5FF").next_to(mid_a, DOWN, buff=0.06)

        up_l = Arrow(r1_r.get_top(), t1_r.get_bottom(), color=C_BLUE_LIGHT, buff=0.06, stroke_width=2.3, tip_length=0.12)
        up_ll = MathTex(r"d\mathbf{x}_{1,q}", font_size=15, color=C_BLUE_LIGHT).next_to(up_l, LEFT, buff=0.05)

        up_r = Arrow(r2_r.get_top(), t2_r.get_bottom(), color=C_GREEN, buff=0.06, stroke_width=2.3, tip_length=0.12)
        up_rl = MathTex(r"d\mathbf{x}_{2,\tilde{q}}", font_size=15, color=C_GREEN).next_to(up_r, RIGHT, buff=0.04)

        sep = DashedLine(lc + np.array([-2.05, -0.98, 0]), lc + np.array([2.05, -0.98, 0]), color=C_PANEL_BORDER, stroke_width=1.2)
        chain_grp = VGroup(
            rich_zh(r"链式法则（Chain Rule）", font_size=14, color=C_TEAL, weight="BOLD"),
            MathTex(r"S_1 \xrightarrow{\;\varphi\;} S_2 \xrightarrow{\;\psi\;} S_3", font_size=15, color=C_MUTED),
            MathTex(r"d(\psi\circ\varphi)_p = d\psi_{\varphi(p)} \circ d\varphi_p", font_size=17, color=C_TEAL),
        ).arrange(DOWN, buff=0.08).move_to(lc + DOWN * 1.50)

        self.play(
            FadeIn(l_box, t1_r, t1_l, t2_r, t2_l, r1_r, r1_l, r2_r, r2_l),
            Create(top_a), FadeIn(top_al), Create(mid_a), FadeIn(mid_al),
            Create(up_l), FadeIn(up_ll), Create(up_r), FadeIn(up_rl),
            run_time=1.0,
        )

        # Right side: 4 uniform-width step-by-step derivation cards
        rx = 2.66
        rw = 7.48

        s1_in = VGroup(
            rich_zh(r"1. 局部坐标展开：取 $\mathbf{x}_1(u_1,u_2)$ 与 $\mathbf{x}_2(v_1,v_2)$，设 $\tilde{\varphi}(u_1,u_2)=(\varphi_1,\varphi_2)$", font_size=13, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(
                r"曲线 $\alpha(t)=\mathbf{x}_1(u_1(t),u_2(t))$ $\implies$ 像曲线 $\gamma(t)=\mathbf{x}_2\bigl(\varphi_1(u_1(t),u_2(t)),\;\varphi_2(u_1(t),u_2(t))\bigr)$。",
                font_size=12, color=WHITE,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        c1 = _fixed_w_card(s1_in, rw, C_BLUE_LIGHT, pad_y=0.10)

        s2_in = VGroup(
            rich_zh(r"2. 对 $t=0$ 用多元链式法则求导：", font_size=13, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"\gamma'(0) = \left(\frac{\partial\varphi_1}{\partial u_1}u_1'(0) + \frac{\partial\varphi_1}{\partial u_2}u_2'(0)\right)\mathbf{x}_{2,v_1}"
                r" + \left(\frac{\partial\varphi_2}{\partial u_1}u_1'(0) + \frac{\partial\varphi_2}{\partial u_2}u_2'(0)\right)\mathbf{x}_{2,v_2}",
                font_size=15, color=WHITE,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        c2 = _fixed_w_card(s2_in, rw, C_GOLD, pad_y=0.10)

        s3_in = VGroup(
            rich_zh(r"3. 写成 $2\times 2$ Jacobian 矩阵乘法（一箭双雕！）：", font_size=13, color=C_PURPLE, weight="BOLD"),
            MathTex(
                r"\bigl[d\varphi_p(w)\bigr]_{\mathcal{B}_2} = "
                r"\begin{pmatrix} \frac{\partial\varphi_1}{\partial u_1} & \frac{\partial\varphi_1}{\partial u_2} \\[4pt]"
                r"\frac{\partial\varphi_2}{\partial u_1} & \frac{\partial\varphi_2}{\partial u_2} \end{pmatrix}_{q}"
                r"\begin{pmatrix} u_1'(0) \\ u_2'(0) \end{pmatrix}",
                font_size=17, color="#E9D5FF",
            ),
            rich_zh(r"仅依赖 $w$ 的坐标 $(u_1'(0),u_2'(0))$（与 $\alpha''(0)$ 等无关）$\Rightarrow$ 良定义且线性！$\blacksquare$", font_size=12, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        c3 = _fixed_w_card(s3_in, rw, C_PURPLE, pad_y=0.10)

        s4_in = VGroup(
            rich_zh(r"4. 标量函数特例（$f: S\to\mathbb{R}$）与全微分形式：", font_size=13, color=C_TEAL, weight="BOLD"),
            MathTex(
                r"df_p(w) = (f\circ\alpha)'(0) = f_u\,u'(0) + f_v\,v'(0) = (f_u\,du + f_v\,dv)(w)",
                font_size=16, color=C_TEAL,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        c4 = _fixed_w_card(s4_in, rw, C_TEAL, pad_y=0.09)

        stack = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.14).move_to(np.array([rx, -0.62, 0]))

        self.play(FadeIn(c1, shift=LEFT * 0.12), run_time=0.75)
        self.wait(0.75)

        cap = _swap_caption(
            self, cap,
            r"对像曲线坐标 $\varphi_i(u_1(t),u_2(t))$ 施加多元链式法则，结果中只出现一阶导数 $u_1'(0), u_2'(0)$！",
        )
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.85)
        self.wait(0.85)

        cap = _swap_caption(
            self, cap,
            r"在自然基 $\mathcal{B}_1=\{\mathbf{x}_{1,u_1},\mathbf{x}_{1,u_2}\}$ 与 $\mathcal{B}_2$ 下，$d\varphi_p$ 的矩阵正是熟悉的 Jacobian 矩阵 $J_{\tilde{\varphi}}(q)$！",
        )
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.9)
        self.play(Indicate(s3_in[1], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"特别地，$f: S\to\mathbb{R}$ 的微分 $df_p = f_u\,du + f_v\,dv$ 是线性泛函；若 $\varphi$ 为微分同胚，由链式法则 $d\varphi_p$ 必可逆！",
        )
        self.play(FadeIn(c4, shift=LEFT * 0.12), Create(sep), FadeIn(chain_grp, shift=UP * 0.08), run_time=0.9)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 8: do Carmo 四大经典微分算例（2×2 卡片）
# ===========================================================================
class Act8ClassicDiffExamples(Scene):
    def construct(self):
        header = make_header(r"八、do Carmo 四大经典微分计算例")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"定义 $d\varphi_p(w) = (\varphi\circ\alpha)'(0)$ 好算得惊人！常常根本不用展开复杂局部坐标，直接用曲线求导一秒出答案！",
        )

        cw, ch = 6.08, 2.52

        def _grid_card(title_s: str, setup_s: str, eq_s: str, takeaway_s: str, col: str) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.16, width=cw, height=ch,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.6,
            )
            t_m = rich_zh(title_s, font_size=16, color=col, weight="BOLD")
            st_m = rich_zh(setup_s, font_size=13, color=WHITE, aligned_edge=LEFT)
            eq_m = MathTex(eq_s, font_size=18, color=col)
            tk_m = rich_zh(takeaway_s, font_size=13, color=C_GOLD if col != C_GOLD else C_BLUE_LIGHT, aligned_edge=LEFT)
            inn = VGroup(t_m, st_m, eq_m, tk_m).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            _fit_box(inn, cw - 0.50, ch - 0.30)
            inn.move_to(box.get_left() + RIGHT * (0.26 + inn.width / 2.0))
            return VGroup(box, inn)

        e1 = _grid_card(
            r"例 1：绕 $z$ 轴旋转 $R_\theta: S^2 \to S^2$（线性映射限制）",
            r"若 $L: \mathbb{R}^3\to\mathbb{R}^3$ 线性且 $L(S_1)\subset S_2$，取 $\alpha(0)=p,\,\alpha'(0)=w$：",
            r"d(L|_{S_1})_p(w) = \bigl(L(\alpha(t))\bigr)'\Big|_{t=0} = L\bigl(\alpha'(0)\bigr) = L(w)",
            r"几何：绕 $z$ 轴旋转把切向量 $w\in T_p S^2$ 直接旋转到 $R_\theta(w)\in T_{R_\theta p} S^2$！",
            C_BLUE_LIGHT,
        )

        e2 = _grid_card(
            r"例 2：高度函数 $h_v(p) = \langle p, v \rangle$（$|v|=1$）",
            r"沿曲面曲线 $\alpha(t)$ 对内积求导（$v$ 为常向量）：",
            r"d(h_v)_p(w) = \langle \alpha(t),\, v \rangle'\Big|_{t=0} = \langle w,\, v \rangle",
            r"临界点 $dh_v = 0 \iff v \perp T_p S \iff$ 切平面水平！（回扣 §2-3 环面 4 点）",
            C_GOLD,
        )

        e3 = _grid_card(
            r"例 3：平方距离函数 $g(p) = |p - p_0|^2$（固定 $p_0\in\mathbb{R}^3$）",
            r"乘积法则：$\langle\alpha',\,\alpha-p_0\rangle + \langle\alpha-p_0,\,\alpha'\rangle\big|_{t=0}$：",
            r"dg_p(w) = 2\langle p - p_0,\; w \rangle",
            r"极值点 $dg_p = 0 \iff (p-p_0) \perp T_p S$：最近/最远连线必沿法线！",
            C_GREEN,
        )

        e4 = _grid_card(
            r"例 4：阿基米德投影 $\varphi: S^2\setminus\{N,S\} \to C_0$",
            r"球坐标 $(\theta,\phi)$ 与柱坐标 $(\theta, z)$ 下 $\tilde{\varphi}(\theta,\phi)=(\theta,\sin\phi)$：",
            r"J_{\tilde{\varphi}} = \begin{pmatrix} 1 & 0 \\ 0 & \cos\phi \end{pmatrix},\quad"
            r"\|\mathbf{x}_\theta\|=\cos\phi\to 1:\;\; \frac{1}{\cos\phi}\cdot\cos\phi = 1",
            r"纬线拉长 $1/\cos\phi$ 倍，经线压缩 $\cos\phi$ 倍 $\implies$ 面积守恒！（§2-5 彩蛋）",
            C_PURPLE,
        )

        grid = VGroup(
            VGroup(e1, e2).arrange(RIGHT, buff=0.32),
            VGroup(e3, e4).arrange(RIGHT, buff=0.32),
        ).arrange(DOWN, buff=0.28).move_to(DOWN * 0.08)

        # Reveal one by one with pacing & highlights
        self.play(FadeIn(e1, shift=UP * 0.14), run_time=0.85)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"例 2：高度函数 $h_v(p)=\langle p,v\rangle$ 的微分就是与 $v$ 做内积——临界点恰好是切平面与 $v$ 垂直（水平）的点！",
        )
        self.play(FadeIn(e2, shift=UP * 0.14), run_time=0.85)
        self.wait(0.85)

        cap = _swap_caption(
            self, cap,
            r"例 3：点 $p_0$ 到曲面的最近点与最远点满足 $dg_p = 0$，即连线向量 $p - p_0$ 必须正交于切平面 $T_p(S)$！",
        )
        self.play(FadeIn(e3, shift=UP * 0.14), run_time=0.85)
        self.wait(0.85)

        cap = _swap_caption(
            self, cap,
            r"例 4（惊艳彩蛋！）：阿基米德投影在纬度 $\phi$ 处把纬线拉长 $1/\cos\phi$、经线压短 $\cos\phi$，乘积恰好为 $1$！",
        )
        self.play(FadeIn(e4, shift=UP * 0.14), run_time=0.9)
        self.play(Indicate(e4[1][2], color=C_GOLD, scale_factor=1.03), run_time=0.6)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 10: 定义 2 (局部微分同胚) + Proposition 3 (曲面反函数定理) + 双反例
# ===========================================================================
class Act10InverseFuncThm(Scene):
    def construct(self):
        header = make_header(r"十、命题 3：曲面上的反函数定理")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"若 $\varphi$ 是微分同胚，则 $d\varphi_p$ 必为线性同构；反过来，只要某点 $d\varphi_p$ 可逆，$\varphi$ 在该点附近就可逆吗？",
        )

        # Top statement card (2 crisp lines)
        thm_in = VGroup(
            rich_zh(r"命题 3（曲面上的反函数定理 · Inverse Function Theorem）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $\varphi: U\subset S_1 \to S_2$ 在 $p\in U$ 可微。若 $d\varphi_p: T_p(S_1)\to T_{\varphi(p)}(S_2)$ 是线性同构（即 $\det J_{\tilde{\varphi}}(q)\neq 0$），",
                font_size=14, color=WHITE,
            ),
            rich_zh(
                r"则 $\varphi$ 在 $p$ 是局部微分同胚：存在开邻域 $V_1\ni p$ 与 $V_2\ni\varphi(p)$，使 $\varphi|_{V_1}: V_1 \to V_2$ 为微分同胚！",
                font_size=14, color=C_GREEN,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(thm_in, 11.8)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.14).to_edge(UP, buff=0.88)
        self.play(FadeIn(thm_card, shift=DOWN * 0.10), run_time=0.85)

        # Left diagram: Lifting R^2 Inverse Function Theorem up to S_1 -> S_2
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.45, height=4.16,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.5,
        ).move_to(LEFT * 3.72 + DOWN * 0.62)
        lc = l_box.get_center()

        # Top row: S_1 with open V_1 -> S_2 with open V_2
        s1_c = Circle(radius=0.86, color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.12, stroke_width=1.8).move_to(lc + np.array([-1.46, 0.96, 0]))
        v1_c = Circle(radius=0.46, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.25, stroke_width=2.1).move_to(s1_c.get_center())
        v1_l = MathTex(r"V_1", font_size=17, color=C_GOLD).move_to(v1_c)
        s1_l = MathTex(r"S_1", font_size=14, color=C_BLUE_LIGHT).move_to(s1_c.get_top() + UP * 0.17)

        s2_c = Circle(radius=0.86, color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.12, stroke_width=1.8).move_to(lc + np.array([1.46, 0.96, 0]))
        v2_c = Circle(radius=0.46, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.25, stroke_width=2.1).move_to(s2_c.get_center())
        v2_l = MathTex(r"V_2", font_size=17, color=C_GOLD).move_to(v2_c)
        s2_l = MathTex(r"S_2", font_size=14, color=C_GREEN).move_to(s2_c.get_top() + UP * 0.17)

        pa_top = Arrow(v1_c.get_right(), v2_c.get_left(), color=C_GOLD, buff=0.06, stroke_width=2.9, tip_length=0.14)
        pa_tl = MathTex(r"\varphi|_{V_1}\;(\cong)", font_size=16, color=C_GOLD).next_to(pa_top, UP, buff=0.06)

        # Bottom row: W_1 with A_1 -> W_2 with A_2
        w1_r = RoundedRectangle(corner_radius=0.14, width=1.85, height=1.22, fill_color=C_BLUE, fill_opacity=0.12, stroke_color=C_BLUE, stroke_width=1.6).move_to(lc + np.array([-1.46, -1.06, 0]))
        a1_c = Circle(radius=0.38, color=C_TEAL, fill_color=C_TEAL, fill_opacity=0.26, stroke_width=2.0).move_to(w1_r.get_center())
        a1_l = MathTex(r"A_1", font_size=16, color="#99F6E4").move_to(a1_c)
        w1_l = MathTex(r"W_1\subset\mathbb{R}^2", font_size=13, color=C_BLUE_LIGHT).next_to(w1_r, DOWN, buff=0.06)

        w2_r = RoundedRectangle(corner_radius=0.14, width=1.85, height=1.22, fill_color=C_GREEN, fill_opacity=0.12, stroke_color=C_GREEN, stroke_width=1.6).move_to(lc + np.array([1.46, -1.06, 0]))
        a2_c = Circle(radius=0.38, color=C_TEAL, fill_color=C_TEAL, fill_opacity=0.26, stroke_width=2.0).move_to(w2_r.get_center())
        a2_l = MathTex(r"A_2", font_size=16, color="#99F6E4").move_to(a2_c)
        w2_l = MathTex(r"W_2\subset\mathbb{R}^2", font_size=13, color=C_GREEN).next_to(w2_r, DOWN, buff=0.06)

        pa_bot = Arrow(a1_c.get_right(), a2_c.get_left(), color=C_TEAL, buff=0.06, stroke_width=2.7, tip_length=0.13)
        pa_bl = MathTex(r"\tilde{\varphi}|_{A_1}\;(\cong)", font_size=15, color=C_TEAL).next_to(pa_bot, DOWN, buff=0.06)

        vl = Arrow(s1_c.get_bottom() + UP * 0.08, w1_r.get_top() + DOWN * 0.04, color=C_BLUE_LIGHT, buff=0.08, stroke_width=2.4, tip_length=0.12)
        vl_l = MathTex(r"\mathbf{x}_1^{-1}", font_size=16, color=C_BLUE_LIGHT).next_to(vl, LEFT, buff=0.05)

        vr = Arrow(w2_r.get_top() + DOWN * 0.04, s2_c.get_bottom() + UP * 0.08, color=C_GREEN, buff=0.08, stroke_width=2.4, tip_length=0.12)
        vr_l = MathTex(r"\mathbf{x}_2", font_size=16, color=C_GREEN).next_to(vr, RIGHT, buff=0.05)

        self.play(
            FadeIn(l_box, s1_c, s1_l, s2_c, s2_l, w1_r, w1_l, w2_r, w2_l),
            Create(vl), FadeIn(vl_l), Create(vr), FadeIn(vr_l),
            run_time=0.95,
        )

        # Right side: 3-step proof card + 2 crucial counterexamples card (uniform width!)
        rx = 2.98
        rw = 6.85

        prf_in = VGroup(
            rich_zh(r"3 步严格证明（将 $\mathbb{R}^2$ 反函数定理搬上曲面）", font_size=15, color=C_GREEN, weight="BOLD"),
            rich_zh(r"1. 取坐标片 $\mathbf{x}_1: W_1\to S_1$ 与 $\mathbf{x}_2: W_2\to S_2$，令 $\tilde{\varphi}=\mathbf{x}_2^{-1}\circ\varphi\circ\mathbf{x}_1$。", font_size=13, color=WHITE),
            rich_zh(r"$d\tilde{\varphi}_q = (d\mathbf{x}_{2,\tilde{q}})^{-1} \circ d\varphi_p \circ d\mathbf{x}_{1,q} \implies d\tilde{\varphi}_q$ 可逆！", font_size=13, color=C_TEAL),
            rich_zh(r"2. 由 $\mathbb{R}^2$ 反函数定理：存在开集 $A_1\ni q,\; A_2\ni\tilde{q}$ 使 $\tilde{\varphi}|_{A_1}: A_1\to A_2$ 微分同胚。", font_size=13, color=WHITE),
            rich_zh(r"3. 令 $V_1=\mathbf{x}_1(A_1),\; V_2=\mathbf{x}_2(A_2)$，则 $\varphi|_{V_1} = \mathbf{x}_2\circ\tilde{\varphi}|_{A_1}\circ\mathbf{x}_1^{-1}$ 为微分同胚！$\blacksquare$", font_size=13, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        c_prf = _fixed_w_card(prf_in, rw, C_GREEN, pad_y=0.14)

        ce_in = VGroup(
            rich_zh(r"两大必看反例（下一幕 3D 实景）", font_size=15, color=C_RED, weight="BOLD"),
            rich_zh(r"1. 局部 $\not\Rightarrow$ 全局：卷纸 $\varphi(u,v)=(\cos u,\sin u,v): \mathbb{R}^2\to C$", font_size=13, color=WHITE),
            rich_zh(r"   $\det(d\varphi)=1\neq 0$，但 $\varphi(0,0)=\varphi(2\pi,0)=(1,0,0)$（无穷对一）！", font_size=12, color=C_GOLD),
            rich_zh(r"2. 导数退化：球面垂直投影 $\pi(x,y,z)=(x,y)$ 在赤道 $z=0$ 处", font_size=13, color=WHITE),
            rich_zh(r"   $d\pi_p(0,0,1)=(0,0)$（$\det=0$ 折叠；$(x^3,y)$ 亦在 $x=0$ 退化）！", font_size=12, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c_ce = _fixed_w_card(ce_in, rw, C_RED, pad_y=0.13)

        VGroup(c_prf, c_ce).arrange(DOWN, buff=0.22).move_to(np.array([rx, -0.62, 0]))

        cap = _swap_caption(
            self, cap,
            r"答案是肯定的（局部！）：在坐标平面里直接召唤 $\mathbb{R}^2$ 反函数定理拿到 $A_1 \cong A_2$，再经 $\mathbf{x}_1,\mathbf{x}_2$ 抬回曲面！",
        )
        self.play(
            FadeIn(a1_c, a1_l, a2_c, a2_l), Create(pa_bot), FadeIn(pa_bl),
            FadeIn(c_prf, shift=LEFT * 0.12),
            run_time=1.05,
        )
        self.play(FadeIn(v1_c, v1_l, v2_c, v2_l), Create(pa_top), FadeIn(pa_tl), run_time=0.85)
        self.play(Indicate(prf_in[4], color=C_GOLD, scale_factor=1.02), run_time=0.55)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"但千万警惕两件事：局部可逆未必全局单射（卷纸覆叠），而一旦 $\det(d\varphi_p)=0$ 就会在临界线上折叠压扁！",
        )
        self.play(FadeIn(c_ce, shift=LEFT * 0.12), run_time=0.9)
        self.wait(1.9)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 12: 全节 4 卡片核心总结 + §2-5 第一基本形式与面积预告
# ===========================================================================
class Act12TangentOutro(Scene):
    def construct(self):
        header = make_header("十二、全节总结与下节预告")
        self.play(FadeIn(header), run_time=0.36)

        cards_data = [
            ("1. 切平面定理", r"T_p(S)=d\mathbf{x}_q(\mathbb{R}^2)", "曲线速度集合 = 2 维子空间\n自然基 $\\{\\mathbf{x}_u,\\mathbf{x}_v\\}$ 坐标无关", C_GOLD),
            ("2. 方程与法线", r"T_p(S) = (\nabla F(p))^\perp", "参数 / 图像 / 隐式三大方程\n马鞍面切平面可横穿曲面", C_BLUE_LIGHT),
            ("3. 映射的微分", r"d\varphi_p(w)=(\varphi\circ\alpha)'(0)", "与曲线选取无关且线性\n矩阵即 Jacobian $J_{\\tilde{\\varphi}}(q)$", C_PURPLE),
            ("4. 反函数定理", r"\det(d\varphi_p)\neq 0", "线性同构 $\\Rightarrow$ 局部微分同胚\n卷纸覆叠与赤道折叠反例", C_GREEN),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=19, color=col, weight="BOLD")
            m_m = MathTex(math_s, font_size=19, color=WHITE)
            _fit_w(m_m, 2.70)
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
            self, None,
            r"§2-4 把微积分的「局部线性化」完整搬上了曲面：每一点都有切平面 $T_p(S)$，每个光滑映射都有切映射 $d\varphi_p$！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.45)
        self.wait(0.85)

        teaser_in = VGroup(
            zh("下一节 §2-5：第一基本形式与面积", font_size=23, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"在每个切平面 $T_p(S)$ 上装入 $\mathbb{R}^3$ 诱导的内积 $I_p(w) = \langle w, w\rangle = E\,(u')^2 + 2F\,u'v' + G\,(v')^2$："
                + "\n"
                + r"不必离开曲面，就能精确测量曲线弧长、交角与曲面面积——并严格证明阿基米德球柱等面积定理！",
                font_size=16, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.16)
        _fit_w(teaser_in, 11.4)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.46)

        cap = _swap_caption(
            self, cap,
            r"下一节 §2-5，我们给切平面装上一把「内蕴尺子」（$E, F, G$），正式开启黎曼度量的奇妙世界！",
        )
        self.play(Indicate(cards[2][2], color=C_GOLD, scale_factor=1.06), run_time=0.55)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
