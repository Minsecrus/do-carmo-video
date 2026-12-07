r"""
do Carmo《曲线与曲面的微分几何》 §2-7 紧致可定向曲面的刻画 — Part 2 (Manim CE 2D)
(A Characterization of Compact Orientable Surfaces)

包含 4 幕：
- Act7SignedDistAndRegularVal: 步骤 3（有向距离函数 g: V_ε -> R）：光滑性、唯一最近点、严格证 ∇g(p+tN)=N (|∇g|≡1)
- Act9WorkedSignedDistCalc:    【左图右算手算幕】球面 S^2(1) 与环面 T^2(3,1) 具体代入验算 g、∇g 及奇点边界
- Act10ExtendToR3AndBump:      进阶升级：Jordan-Brouwer 分离 + 揭穿 χ·g 假零点陷阱 + 光滑平台函数 ρ(t) 延拓至全空间 R^3
- Act12CompactOutro:           终极四等价刻画定理 + 非紧与 Samelson 备注 + 四卡总结与 §2-8 预告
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


def _fixed_w_card(
    inner: VGroup,
    width: float,
    border_color: str,
    pad_x: float = 0.24,
    pad_y: float = 0.12,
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
    pad_x: float = 0.22,
    pad_y: float = 0.18,
    buff: float = 0.10,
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


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.08, pad_y: float = 0.045) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 7: 步骤 3 — 有向距离函数 g: V_ε -> R 与 ∇g(p+tN)=N 严格证明
# ===========================================================================
class Act7SignedDistAndRegularVal(Scene):
    def construct(self):
        header = make_header(r"七、有向距离函数 $g$：严格证明 $\nabla g \equiv N$")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"有了全局管状邻域 $V_\varepsilon$，每点 $q$ 对应唯一 $(p,t)$：直接令 $g(q):=t$，就能证明 $0$ 是正则值！",
        )

        # ---- Left (~50%): Orthogonal decomposition diagram (normal ray alpha(t) vs parallel surface beta_tilde(s)) ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=5.92, height=4.76,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.55,
        ).move_to(LEFT * 3.32 + DOWN * 0.04)
        lt = rich_zh(r"平行等值面 $S_t=g^{-1}(t)$ 与法线正交", font_size=15.8, color=C_GREEN, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        oc = l_box.get_center() + DOWN * 1.98

        def arc_p(th: float, rad: float) -> np.ndarray:
            return oc + rad * np.array([np.cos(th), np.sin(th), 0.0])

        th0 = np.deg2rad(90.0)
        r_base = 2.05
        # Parallel bands: t = -0.70, -0.35, 0 (S), +0.45, +0.90
        tube_poly = Polygon(
            *[arc_p(th, r_base + 0.92) for th in np.linspace(1.06, 2.08, 30)],
            *[arc_p(th, r_base - 0.72) for th in np.linspace(2.08, 1.06, 30)],
            fill_color=C_BLUE, fill_opacity=0.11, stroke_width=0,
        )
        c_neg = Arc(radius=r_base - 0.55, start_angle=1.08, angle=0.98, arc_center=oc, color=C_BLUE_LIGHT, stroke_width=1.8)
        c_s = Arc(radius=r_base, start_angle=1.06, angle=1.02, arc_center=oc, color=WHITE, stroke_width=3.3)
        c_pos = Arc(radius=r_base + 0.68, start_angle=1.08, angle=0.98, arc_center=oc, color=C_GOLD, stroke_width=2.6)

        lbl_neg = MathTex(r"g<0", font_size=15.5, color=C_BLUE_LIGHT).move_to(arc_p(1.10, r_base - 0.55) + RIGHT * 0.50)
        lbl_s = MathTex(r"S:\,g=0", font_size=15.5, color=WHITE).move_to(arc_p(1.06, r_base) + RIGHT * 0.66)
        lbl_pos = MathTex(r"S_t:\,g=t", font_size=15.5, color=C_GOLD).move_to(arc_p(1.08, r_base + 0.68) + RIGHT * 0.68)

        p_pt = arc_p(th0, r_base)
        q_pt = arc_p(th0, r_base + 0.68)
        p_dot = glowing_dot(p_pt, C_BLUE_LIGHT, 0.065)
        q_dot = glowing_dot(q_pt, C_GOLD, 0.072)
        p_lbl = MathTex("p", font_size=19, color=C_BLUE_LIGHT).next_to(p_dot, DOWN + LEFT, buff=0.06)
        q_lbl = _pill(MathTex(r"q = p + tN(p)", font_size=15, color=C_GOLD), C_GOLD).next_to(q_dot, LEFT, buff=0.18).shift(UP * 0.24)

        # Normal curve alpha(t) = p + t N(p) (GREEN)
        alpha_line = DashedLine(arc_p(th0, r_base - 0.72), arc_p(th0, r_base + 1.05), color=C_GREEN, stroke_width=2.1)
        grad_arr = Arrow(q_pt, q_pt + UP * 0.78, buff=0, color=C_GREEN, stroke_width=3.8, tip_length=0.15)
        grad_lbl = _pill(MathTex(r"\nabla g(q)=N(p)", font_size=14.5, color=C_GREEN), C_GREEN).next_to(grad_arr.get_end(), RIGHT, buff=0.09)

        # Tangent curve beta'(0)=v at p (boxed pill below-left to stay completely clear of S and S:g=0!)
        tp_arr = Arrow(p_pt, p_pt + RIGHT * 0.85, buff=0, color=C_PURPLE, stroke_width=3.0, tip_length=0.13)
        tp_lbl = _pill(MathTex(r"\beta'(0)=v\in T_p(S)", font_size=12.8, color="#DFB6FF"), C_PURPLE).move_to(p_pt + LEFT * 0.96 + DOWN * 0.48)
        tp_lead = DashedLine(p_pt + RIGHT * 0.38, tp_lbl.get_top() + RIGHT * 0.28, color=C_PURPLE, stroke_width=1.0, stroke_opacity=0.7)

        tq_arr = Arrow(q_pt, q_pt + RIGHT * 1.12, buff=0, color=C_PURPLE, stroke_width=3.2, tip_length=0.14)
        tq_lbl = _pill(MathTex(r"\tilde{\beta}'(0)\in T_p(S)", font_size=13.5, color=C_PURPLE), C_PURPLE).next_to(tq_arr.get_end(), UP, buff=0.08)

        # Right-angle square marker at q showing grad g perp T_p(S)
        ra = VGroup(
            Line(q_pt + RIGHT * 0.16, q_pt + RIGHT * 0.16 + UP * 0.16, color=C_GOLD, stroke_width=1.8),
            Line(q_pt + UP * 0.16, q_pt + RIGHT * 0.16 + UP * 0.16, color=C_GOLD, stroke_width=1.8),
        )

        # Moving point tracker demonstrating g(alpha(t)) = t
        t_anim = ValueTracker(0.0)
        q_runner = always_redraw(lambda: Dot(arc_p(th0, r_base + t_anim.get_value()), radius=0.07, color=C_GREEN))

        l_foot = rich_zh(r"法向导数 $=1$，切向导数 $=0 \;\Rightarrow\; \nabla g(q) = N(p)$！", font_size=13.2, color=C_GOLD, weight="BOLD").move_to(l_box.get_bottom() + UP * 0.30)

        # ---- Right (~46%): 4-step rigorous proof cards ----
        rw = 6.14
        rx = RIGHT * 3.22

        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"1. 定义有向距离函数 $g: V_\varepsilon \to (-\varepsilon, \varepsilon)$", font_size=14.4, color=C_GOLD, weight="BOLD"),
                MathTex(r"g := \pi_2 \circ \Phi^{-1},\qquad q = p + t\,N(p) \;\longmapsto\; g(q) = t", font_size=17.0, color=WHITE),
                rich_zh(r"$\bullet$ 零点集精确为 $S$：$g(q)=0 \iff t=0 \iff q=p\in S$！", font_size=12.8, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GOLD, pad_y=0.095,
        )

        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"2. 光滑性与唯一最近点性质", font_size=14.4, color=C_BLUE_LIGHT, weight="BOLD"),
                rich_zh(r"$\bullet$ 局部 $g|_{V_i}=\pi_3\circ F_i^{-1}$ 为 $C^\infty$ 复合，重叠区一致 $\Rightarrow g\in C^\infty(V_\varepsilon)$。", font_size=12.6, color=WHITE),
                rich_zh(r"$\bullet$ 最近点 $p^*\in S$ 满足 $q-p^*\perp T_{p^*}(S)$ 且 $|q-p^*|\le|t|<\varepsilon$，", font_size=12.5, color=C_MUTED),
                rich_zh(r"　由唯一性必有 $p^*=p$，故 $|g(q)|=|t|=\mathrm{dist}(q,S)$！", font_size=12.6, color=C_TEAL),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            rw, C_BLUE_LIGHT, pad_y=0.095,
        )

        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"3. 沿法线 $\alpha(t)=p+tN(p)$（绿）与平行曲线 $\tilde{\beta}(s)$（紫，$\beta'(0)=v$）", font_size=13.2, color=C_GREEN, weight="BOLD"),
                MathTex(r"g(\alpha(t))\equiv t \;\xrightarrow{\;d/dt\;}\; \big\langle \nabla g(q),\; N(p)\big\rangle = 1!", font_size=16.5, color=C_GREEN),
                MathTex(r"g\big(\beta(s)+tN(\beta(s))\big)\equiv t \;\xrightarrow{\;d/ds\;}\; \big\langle \nabla g(q),\; v + t\,dN_p(v)\big\rangle = 0", font_size=14.8, color=C_PURPLE),
                rich_zh(r"　由 $|N|^2\equiv 1 \Rightarrow dN_p(v)\in T_p(S)$；因 $F$ 微分同胚，张满整个 $T_p(S)$！", font_size=12.2, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GREEN, pad_y=0.095,
        )

        c4 = _fixed_w_card(
            VGroup(
                rich_zh(r"4. 结论（Eikonal 方程 $|\nabla g|\equiv 1$ & 正则值！）", font_size=14.2, color=C_PURPLE, weight="BOLD"),
                MathTex(r"\nabla g(p+tN(p)) = N(p),\qquad |\nabla g(q)| \equiv 1 \neq 0\;\;(\forall\,q\in V_\varepsilon)\;\;\blacksquare", font_size=15.0, color=C_GOLD),
                rich_zh(r"特别地，$0$（乃至每个 $t\in(-\varepsilon,\varepsilon)$）都是 $g$ 的正则值！", font_size=12.6, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_PURPLE, pad_y=0.09,
        )

        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.11).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, lt, tube_poly, c_neg, c_s, c_pos, lbl_neg, lbl_s, lbl_pos, alpha_line, p_dot, p_lbl), run_time=0.80)
        self.play(FadeIn(c1, shift=LEFT * 0.12), FadeIn(q_runner), run_time=0.70)
        self.play(t_anim.animate.set_value(0.68), run_time=0.85, rate_func=smooth)
        self.remove(q_runner)
        self.play(FadeIn(q_dot, q_lbl), FadeIn(c2, shift=LEFT * 0.12), run_time=0.75)

        cap = _swap_caption(
            self,
            cap,
            r"两行链式法则定乾坤：法向导数为 $1$，切向导数为 $0$，立刻锁定 $\nabla g(q) = N(p)$ 且处处单位长！",
        )
        self.play(Create(grad_arr), FadeIn(grad_lbl), Create(tp_arr), FadeIn(tp_lead, tp_lbl), Create(tq_arr), FadeIn(tq_lbl), Create(ra), FadeIn(c3, shift=LEFT * 0.12), run_time=1.0)
        self.play(FadeIn(c4, shift=LEFT * 0.12), FadeIn(l_foot), run_time=0.78)
        self.play(Indicate(c4[1][1], color=C_GOLD, scale_factor=1.03), run_time=0.52)
        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 9: 【左图右算 · 数-色-形强绑定】球面 S^2(1) 与环面 T^2(3,1) 代入验算 g
# ===========================================================================
class Act9WorkedSignedDistCalc(Scene):
    def construct(self):
        header = make_header(r"九、代入实算：$S^2(1)$ 与环面 $T^2(3,1)$ 的有向距离 $g$")
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Unit sphere S^2(1) comparison g = r - 1 vs f = r^2 - 1 ----
        cap = _swap_caption(
            self,
            None,
            r"先算单位球面 $S^2(1)$：对比有向距离 $g = r - 1$ 与多项式 $f = r^2 - 1$，二者零点相同，但梯度长度截然不同！",
        )

        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.12, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE_LIGHT, stroke_width=1.55,
        ).move_to(LEFT * 3.24 + DOWN * 0.04)
        lt1 = rich_zh(r"球面 $y=0$ 截面：$q_-, p, q_+$ 沿勾股射线 $(3,0,4)$", font_size=15.2, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.32)

        oc = l_box.get_center() + DOWN * 1.38 + LEFT * 0.85
        sc = 1.92

        def s2p(mx: float, mz: float) -> np.ndarray:
            return oc + np.array([mx * sc, mz * sc, 0.0])

        ax_x = Arrow(s2p(-0.25, 0), s2p(1.88, 0), buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.11)
        ax_z = Arrow(s2p(0, -0.22), s2p(0, 1.66), buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.11)
        ax_xl = MathTex("x", font_size=16, color=C_MUTED).next_to(ax_x.get_end(), RIGHT, buff=0.05)
        ax_zl = MathTex("z", font_size=16, color=C_MUTED).next_to(ax_z.get_end(), RIGHT, buff=0.06)
        a_in = Arc(radius=0.5 * sc, start_angle=-0.05, angle=np.pi * 0.54, arc_center=oc, color=C_PURPLE, stroke_width=2.2)
        a_mid = Arc(radius=1.0 * sc, start_angle=-0.05, angle=np.pi * 0.54, arc_center=oc, color=WHITE, stroke_width=3.2)
        a_out = Arc(radius=1.5 * sc, start_angle=-0.05, angle=np.pi * 0.54, arc_center=oc, color=C_GOLD, stroke_width=2.4)
        ray = DashedLine(oc, s2p(1.75 * 0.6, 1.75 * 0.8), color=C_GREEN, stroke_width=1.6, stroke_opacity=0.7)

        q_in = s2p(0.3, 0.4)
        p_mid = s2p(0.6, 0.8)
        q_out = s2p(0.9, 1.2)
        d_in = Dot(q_in, radius=0.075, color=C_PURPLE)
        d_mid = Dot(p_mid, radius=0.080, color=WHITE)
        d_out = Dot(q_out, radius=0.075, color=C_GOLD)

        l_in = _pill(MathTex(r"q_-=(\tfrac{3}{10},0,\tfrac{2}{5})", font_size=11.6, color="#DFB6FF"), C_PURPLE, pad_x=0.06, pad_y=0.035).move_to(s2p(0.56, 0.24))
        l_mid = _pill(MathTex(r"p=(\tfrac{3}{5},0,\tfrac{4}{5})", font_size=12.6, color=WHITE), WHITE).next_to(d_mid, RIGHT, buff=0.14).shift(DOWN * 0.02)
        l_out = _pill(MathTex(r"q_+=(\tfrac{9}{10},0,\tfrac{6}{5})", font_size=12.6, color=C_GOLD), C_GOLD).next_to(d_out, RIGHT, buff=0.14).shift(UP * 0.04)

        # Unit gradient arrows at all three points (identical length 1.0 scaled by 0.34!)
        u_dir = np.array([0.6, 0.8, 0.0])
        g_in = Arrow(q_in, q_in + 0.62 * u_dir, buff=0, color=C_GREEN, stroke_width=3.0, tip_length=0.12)
        g_mid = Arrow(p_mid, p_mid + 0.62 * u_dir, buff=0, color=C_GREEN, stroke_width=3.0, tip_length=0.12)
        g_out = Arrow(q_out, q_out + 0.62 * u_dir, buff=0, color=C_GREEN, stroke_width=3.0, tip_length=0.12)
        g_tag = rich_zh(r"绿箭 $\nabla g = (\tfrac{3}{5},0,\tfrac{4}{5})$，三处等长 $=1$！", font_size=12.6, color=C_GREEN, weight="BOLD").move_to(l_box.get_bottom() + UP * 0.30)

        rw = 5.86
        rx = RIGHT * 3.38
        rs1 = _fixed_w_card(
            VGroup(
                rich_zh(r"球面 $S^2(1)$ 的有向距离（$V_1 = \{0 < r < 2\}$）", font_size=14.4, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"g(x,y,z) = \sqrt{x^2+y^2+z^2} - 1,\qquad g^{-1}(0) = S^2", font_size=17.2, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_BLUE_LIGHT, pad_y=0.10,
        )
        rs2 = _fixed_w_card(
            VGroup(
                rich_zh(r"代入三点（全部精确勾股分数！）", font_size=14.2, color=C_GOLD, weight="BOLD"),
                MathTex(r"q_-=\tfrac{1}{2}p=\big(\tfrac{3}{10},0,\tfrac{2}{5}\big) \;\Rightarrow\; g(q_-)=\tfrac{1}{2}-1=-\tfrac{1}{2}", font_size=15.6, color=C_PURPLE),
                MathTex(r"p=\big(\tfrac{3}{5},0,\tfrac{4}{5}\big) \;\Rightarrow\; g(p)=1-1=0", font_size=15.6, color=WHITE),
                MathTex(r"q_+=\tfrac{3}{2}p=\big(\tfrac{9}{10},0,\tfrac{6}{5}\big) \;\Rightarrow\; g(q_+)=\tfrac{3}{2}-1=+\tfrac{1}{2}", font_size=15.6, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.065),
            rw, C_GOLD, pad_y=0.10,
        )
        rs3 = _fixed_w_card(
            VGroup(
                rich_zh(r"梯度验算（对比 $f=x^2+y^2+z^2-1$）", font_size=14.2, color=C_GREEN, weight="BOLD"),
                MathTex(r"\nabla g(q_+) = \frac{(9/10,\,0,\,6/5)}{3/2} = \big(\tfrac{3}{5},\,0,\,\tfrac{4}{5}\big) = N(p),\;\; |\nabla g|=1", font_size=15.4, color=C_GREEN),
                MathTex(r"\nabla f(q_+) = 2q_+ = \big(\tfrac{9}{5},\,0,\,\tfrac{12}{5}\big),\;\; |\nabla f|=2r=3 \neq 1", font_size=15.4, color=C_RED),
                rich_zh(r"注：$f$ 与 $g$ 零点同为 $S^2$，唯独有向距离满足 $|\nabla g|\equiv 1$！", font_size=12.4, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GREEN, pad_y=0.10,
        )
        rhs1 = VGroup(rs1, rs2, rs3).arrange(DOWN, buff=0.16).move_to(rx + DOWN * 0.04)

        part_a = VGroup(l_box, lt1, ax_x, ax_z, ax_xl, ax_zl, a_in, a_mid, a_out, ray, d_in, d_mid, d_out, l_in, l_mid, l_out, g_in, g_mid, g_out, g_tag, rhs1)
        self.play(FadeIn(l_box, lt1, ax_x, ax_z, ax_xl, ax_zl, a_in, a_mid, a_out, ray, rs1), run_time=0.75)
        self.play(FadeIn(d_in, l_in, d_mid, l_mid, d_out, l_out, rs2), run_time=0.85)
        self.play(Create(g_in), Create(g_mid), Create(g_out), FadeIn(g_tag, rs3), run_time=0.85)
        self.wait(1.45)
        self.play(FadeOut(part_a), run_time=0.45)

        # ---- PART B: Torus T^2(a=3, r=1) cross-section y=0, x>0! ----
        cap = _swap_caption(
            self,
            cap,
            r"再算环面 $T^2(a=3, r=1)$ 的 $y=0$ 右半截面：内腰 $(2,0,0)$、勾股点 $(\tfrac{18}{5},0,\tfrac{4}{5})$ 与奇点心圆 $(3,0,0)$！",
        )

        lb2 = RoundedRectangle(
            corner_radius=0.17, width=6.12, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.55,
        ).move_to(LEFT * 3.24 + DOWN * 0.04)
        lt2 = rich_zh(r"环面 $T^2(3,1)$ 截面 $y=0$：以 $(3,0)$ 为心", font_size=15.4, color=C_TEAL, weight="BOLD").move_to(lb2.get_top() + DOWN * 0.32)

        tc = lb2.get_center() + LEFT * 0.02 + DOWN * 0.04
        tsc = 0.90  # x in [-0.38, 6.42] fits z-axis on left & clear pill callouts outside r=1.5 circle on right!

        def t2s(mx: float, mz: float) -> np.ndarray:
            return tc + np.array([(mx - 3.0) * tsc, mz * tsc, 0.0])

        z_axis_line = DashedLine(t2s(0.0, -1.78), t2s(0.0, 1.72), color=C_MUTED, stroke_width=1.4)
        z_ax_tag = rich_zh(r"$z$ 轴", font_size=13.0, color=C_MUTED).next_to(z_axis_line.get_top(), RIGHT, buff=0.06)
        x_axis_line = Line(t2s(-0.18, 0.0), t2s(5.45, 0.0), color=AXIS_COLOR, stroke_width=1.2, stroke_opacity=0.6)

        c_t_in = Circle(radius=0.5 * tsc, color=C_PURPLE, stroke_width=2.1).move_to(tc)
        c_t_0 = Circle(radius=1.0 * tsc, color=WHITE, stroke_width=3.2).move_to(tc)
        c_t_out = Circle(radius=1.5 * tsc, color=C_GOLD, stroke_width=2.2).move_to(tc)

        # Core singularity (3,0,0) at t = -1 — pill placed below core outside inner arc with leader line!
        core_dot = glowing_dot(t2s(3.0, 0.0), C_RED, 0.065)
        core_lbl = _pill(MathTex("(3,0,0)", font_size=11.4, color=C_RED), C_RED, pad_x=0.055, pad_y=0.03).move_to(t2s(3.05, -0.74))
        core_lead = DashedLine(t2s(3.0, -0.07), core_lbl.get_top(), color=C_RED, stroke_width=1.0, stroke_opacity=0.75)

        # Inner waist p_w=(2,0,0), q_+=(3/2,0,0), q_-=(5/2,0,0) — every label boxed cleanly in open space!
        pw = Dot(t2s(2.0, 0.0), radius=0.070, color=WHITE)
        qp = Dot(t2s(1.5, 0.0), radius=0.066, color=C_GOLD)
        qm = Dot(t2s(2.5, 0.0), radius=0.066, color=C_PURPLE)
        nw_arr = Arrow(t2s(2.0, 0.0), t2s(1.26, 0.0), buff=0, color=C_GREEN, stroke_width=2.9, tip_length=0.11)
        pw_lbl = _pill(MathTex(r"p_w=(2,0,0)", font_size=11.6, color=WHITE), WHITE, pad_x=0.06, pad_y=0.03).move_to(t2s(1.06, -1.16))
        pw_lead = DashedLine(t2s(2.0, -0.06), pw_lbl.get_top() + RIGHT * 0.16, color=WHITE, stroke_width=1.0, stroke_opacity=0.7)
        qp_lbl = _pill(MathTex(r"x=\tfrac{3}{2}", font_size=11.5, color=C_GOLD), C_GOLD, pad_x=0.055, pad_y=0.03).move_to(t2s(0.92, 0.56))
        qp_lead = DashedLine(t2s(1.5, 0.06), qp_lbl.get_bottom() + RIGHT * 0.12, color=C_GOLD, stroke_width=1.0, stroke_opacity=0.75)
        qm_lbl = _pill(MathTex(r"x=\tfrac{5}{2}", font_size=11.5, color="#DFB6FF"), C_PURPLE, pad_x=0.055, pad_y=0.03).move_to(t2s(2.02, 1.38))
        qm_lead = DashedLine(t2s(2.5, 0.06), qm_lbl.get_bottom() + RIGHT * 0.10, color=C_PURPLE, stroke_width=1.0, stroke_opacity=0.75)

        # Pythagorean point p_2=(18/5,0,4/5) and q_2=(39/10,0,6/5) — boxed outside r=1.5 circle on right!
        p2 = Dot(t2s(3.6, 0.8), radius=0.070, color=C_BLUE_LIGHT)
        q2 = Dot(t2s(3.9, 1.2), radius=0.070, color=C_GOLD)
        p2_ray = DashedLine(t2s(3.0, 0.0), t2s(4.05, 1.4), color=C_GREEN, stroke_width=1.35)
        q2_lbl = _pill(MathTex(r"q_2=(\tfrac{39}{10},0,\tfrac{6}{5})", font_size=11.2, color=C_GOLD), C_GOLD, pad_x=0.055, pad_y=0.03).move_to(t2s(5.16, 1.44))
        q2_lead = DashedLine(t2s(3.96, 1.23), q2_lbl.get_left(), color=C_GOLD, stroke_width=1.0, stroke_opacity=0.75)
        p2_lbl = _pill(MathTex(r"p_2=(\tfrac{18}{5},0,\tfrac{4}{5})", font_size=11.2, color=C_BLUE_LIGHT), C_BLUE_LIGHT, pad_x=0.055, pad_y=0.03).move_to(t2s(5.26, 0.72))
        p2_lead = DashedLine(t2s(3.66, 0.79), p2_lbl.get_left(), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.75)

        lt_foot = rich_zh(r"核心圆 $(3,0)$ 处 $t=-1$，内孔距 $z$ 轴 $=2 \Rightarrow \varepsilon_{\max}=\min(1,2)=1$！", font_size=12.2, color=C_GOLD).move_to(lb2.get_bottom() + UP * 0.28)

        rt1 = _fixed_w_card(
            VGroup(
                rich_zh(r"环面 $T^2(a=3, r=1)$ 的有向距离（$|g|<1$）", font_size=14.2, color=C_TEAL, weight="BOLD"),
                MathTex(r"g(x,y,z)=\sqrt{\big(\sqrt{x^2+y^2}-3\big)^2+z^2}-1", font_size=16.8, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_TEAL, pad_y=0.10,
        )
        rt2 = _fixed_w_card(
            VGroup(
                rich_zh(r"内腰点 $p_w=(2,0,0)$，外法向 $N=(-1,0,0)$（指向孔心！）", font_size=13.5, color=C_GREEN, weight="BOLD"),
                MathTex(r"t=+\tfrac{1}{2}:\; q_+=\big(\tfrac{3}{2},0,0\big) \;\Rightarrow\; g=\big|\tfrac{3}{2}-3\big|-1=+\tfrac{1}{2}", font_size=15.0, color=C_GOLD),
                MathTex(r"t=-\tfrac{1}{2}:\; q_-=\big(\tfrac{5}{2},0,0\big) \;\Rightarrow\; g=\big|\tfrac{5}{2}-3\big|-1=-\tfrac{1}{2}", font_size=15.0, color=C_PURPLE),
                rich_zh(r"$t=-1$：$q=(3,0,0)$ 撞上心圆，$\sqrt{0+0}$ 不可微（边界！）", font_size=12.6, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GREEN, pad_y=0.10,
        )
        rt3 = _fixed_w_card(
            VGroup(
                rich_zh(r"勾股点 $p_2=(3+\tfrac{3}{5},0,\tfrac{4}{5})=(\tfrac{18}{5},0,\tfrac{4}{5})$", font_size=13.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"t=+\tfrac{1}{2}:\; q_2=\big(\tfrac{39}{10},0,\tfrac{6}{5}\big) \;\Rightarrow\; \rho-3=\tfrac{9}{10},\; z=\tfrac{6}{5}", font_size=15.0, color=WHITE),
                MathTex(r"g(q_2)=\sqrt{\big(\tfrac{9}{10}\big)^2+\big(\tfrac{6}{5}\big)^2}-1=\tfrac{3}{2}-1=+\tfrac{1}{2}!", font_size=15.5, color=C_GOLD),
                rich_zh(r"若改取 $T^2(3,2)$：管半径 $2$、内孔半径 $1 \Rightarrow \varepsilon_{\max}=1$ 由内孔决定！", font_size=12.0, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.058),
            rw, C_BLUE_LIGHT, pad_y=0.10,
        )
        rhs2 = VGroup(rt1, rt2, rt3).arrange(DOWN, buff=0.15).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(lb2, lt2, z_axis_line, z_ax_tag, x_axis_line, c_t_in, c_t_0, c_t_out, core_dot, core_lead, core_lbl, rt1), run_time=0.80)
        self.play(FadeIn(pw, qp, qm, pw_lead, pw_lbl, qp_lead, qp_lbl, qm_lead, qm_lbl), Create(nw_arr), FadeIn(rt2), run_time=0.85)
        self.play(Create(p2_ray), FadeIn(p2, q2, p2_lead, p2_lbl, q2_lead, q2_lbl, lt_foot, rt3), run_time=0.85)
        self.wait(1.65)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 10: 从管状邻域 V_ε 延拓到全空间 R^3（Jordan-Brouwer + 光滑平台函数）
# ===========================================================================
class Act10ExtendToR3AndBump(Scene):
    def construct(self):
        header = make_header(r"十、进阶延拓：从管状邻域 $V_\varepsilon$ 推广到整个 $\mathbb{R}^3$")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"目前 $g$ 只定义在管状邻域 $V_\varepsilon$ 上；能把 $g$ 光滑延拓到整个 $\mathbb{R}^3$ 且不增添任何假零点吗？",
        )

        # ---- Left (~52%): Smooth plateau function rho(t) graph vs naive bad bump chi(t)*t ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=6.12, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.55,
        ).move_to(LEFT * 3.24 + DOWN * 0.04)
        lt = rich_zh(r"光滑奇单调平台函数 $\rho(t)$（vs 错误乘鼓包）", font_size=15.4, color=C_PURPLE, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.32)

        gc = l_box.get_center() + DOWN * 0.08
        sx, sy = 2.05, 1.32

        def g2s(t: float, y: float) -> np.ndarray:
            return gc + np.array([t * sx, y * sy, 0.0])

        t_ax = Arrow(g2s(-1.28, 0), g2s(1.28, 0), buff=0, color=AXIS_COLOR, stroke_width=1.4, tip_length=0.11)
        y_ax = Arrow(g2s(0, -1.25), g2s(0, 1.28), buff=0, color=AXIS_COLOR, stroke_width=1.4, tip_length=0.11)
        tl = MathTex("t", font_size=17, color=C_MUTED).next_to(t_ax.get_end(), RIGHT, buff=0.05)
        yl = MathTex(r"\rho(t)", font_size=17, color=C_GOLD).next_to(y_ax.get_end(), UP, buff=0.04)

        # Guides at y = ±1 and t = ±eps (1.0), ±2eps/3 (0.67), ±eps/3 (0.33)
        y_p1 = DashedLine(g2s(-1.22, 1.0), g2s(1.22, 1.0), color=C_GOLD, stroke_width=1.0, stroke_opacity=0.45)
        y_m1 = DashedLine(g2s(-1.22, -1.0), g2s(1.22, -1.0), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.45)
        lbl_p1 = MathTex("+1", font_size=15, color=C_GOLD).next_to(g2s(0, 1.0), LEFT, buff=0.06).shift(UP * 0.06)
        lbl_m1 = MathTex("-1", font_size=15, color=C_BLUE_LIGHT).next_to(g2s(0, -1.0), RIGHT, buff=0.06).shift(DOWN * 0.06)

        v_m = DashedLine(g2s(-0.67, -1.12), g2s(-0.67, 1.12), color=C_MUTED, stroke_width=1.0, stroke_opacity=0.45)
        v_p = DashedLine(g2s(0.67, -1.12), g2s(0.67, 1.12), color=C_MUTED, stroke_width=1.0, stroke_opacity=0.45)
        tm_lbl = MathTex(r"-\tfrac{2\varepsilon}{3}", font_size=13.2, color=C_MUTED).next_to(g2s(-0.67, 0), UP + LEFT, buff=0.06)
        tp_lbl = MathTex(r"+\tfrac{2\varepsilon}{3}", font_size=13.2, color=C_MUTED).next_to(g2s(0.67, 0), DOWN + RIGHT, buff=0.06)

        # C^inf smooth step psi(s) = exp(-1/s)
        def _psi(s: float) -> float:
            return float(np.exp(-1.0 / s)) if s > 1e-6 else 0.0

        def _smooth01(x: float) -> float:
            if x <= 0.0:
                return 0.0
            if x >= 1.0:
                return 1.0
            a = _psi(x)
            return a / (a + _psi(1.0 - x))

        def _bad_bump(t: float) -> float:
            at = abs(t)
            if at >= 0.67:
                return 0.0
            if at <= 0.25:
                return 1.2 * t
            w = 1.0 - _smooth01((at - 0.25) / 0.42)
            return 1.2 * t * w

        def _good_rho(t: float) -> float:
            at = abs(t)
            sg = 1.0 if t >= 0 else -1.0
            if at <= 0.30:
                return sg * at * 1.35
            if at >= 0.67:
                return sg * 1.0
            u = (at - 0.30) / 0.37
            s = _smooth01(u)
            lin = at * 1.35
            return sg * ((1.0 - s) * lin + s * 1.0)

        bad_curve = ParametricFunction(lambda t: g2s(t, _bad_bump(t)), t_range=[-1.20, 1.20, 0.02], color=C_RED, stroke_width=2.6)
        bad_tag = _pill(rich_zh(r"错：$\chi(t)\cdot t$ 外部全是假零点！", font_size=12.0, color=C_RED), C_RED).move_to(g2s(0.55, -0.58))

        good_curve = ParametricFunction(lambda t: g2s(t, _good_rho(t)), t_range=[-1.20, 1.20, 0.02], color=C_GOLD, stroke_width=3.5)
        good_tag = _pill(rich_zh(r"对：$\rho(t)$ 唯一零点 $t=0$！", font_size=12.2, color=C_GOLD), C_GOLD).move_to(g2s(-0.48, 0.70))

        zero_dot = glowing_dot(g2s(0, 0), C_GREEN, 0.068)
        foot_l = rich_zh(r"$\Omega_-$（内）取 $-1$，$S$ 取 $0$，$\Omega_+$（外）取 $+1$", font_size=12.6, color=C_BLUE_LIGHT).move_to(l_box.get_bottom() + UP * 0.28)

        # ---- Right (~44%): Piecewise global G(q) construction ----
        rw = 5.86
        rx = RIGHT * 3.38

        c_bad = _fixed_w_card(
            VGroup(
                rich_zh(r"错误尝试：乘截断函数 $G=\chi(g)\cdot g$？", font_size=14.4, color=C_RED, weight="BOLD"),
                rich_zh(r"若令 $\chi\equiv 0$ 在 $V_\varepsilon$ 之外，则外部处处 $G\equiv 0$！", font_size=13.0, color=WHITE),
                rich_zh(r"$G^{-1}(0) \supseteq S \cup (\mathbb{R}^3\setminus V_\varepsilon)$，外部满屏假零点！", font_size=12.8, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_RED, pad_y=0.095,
        )

        c_jb = _fixed_w_card(
            VGroup(
                rich_zh(r"关键拓扑武器：Jordan-Brouwer 分离定理", font_size=14.4, color=C_BLUE_LIGHT, weight="BOLD"),
                rich_zh(r"紧致连通正则曲面 $S\subset\mathbb{R}^3$ 把空间一分为二：", font_size=13.0, color=WHITE),
                MathTex(r"\mathbb{R}^3 \setminus S = \Omega_- \sqcup \Omega_+\quad(\partial\Omega_-=\partial\Omega_+=S)", font_size=16.0, color=C_BLUE_LIGHT),
                rich_zh(r"取外法向 $N$：$\Omega_-$ 有界（内侧 $t<0$），$\Omega_+$ 无界（外侧 $t>0$）。", font_size=12.4, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_BLUE_LIGHT, pad_y=0.095,
        )

        c_g = _fixed_w_card(
            VGroup(
                rich_zh(r"正确延拓：拼出全局 $C^\infty$ 函数 $G: \mathbb{R}^3\to[-1,1]$", font_size=14.2, color=C_GOLD, weight="BOLD"),
                MathTex(
                    r"G(q) := \begin{cases} \rho(g(q)), & q\in V_\varepsilon, \\ +1, & q\in\Omega_+\setminus V_\varepsilon, \\ -1, & q\in\Omega_-\setminus V_\varepsilon. \end{cases}",
                    font_size=17.0, color=WHITE,
                ),
                rich_zh(r"检验：① 在 $|g|\in(\tfrac{2\varepsilon}{3},\varepsilon)$ 恒为 $\pm 1 \Rightarrow G\in C^\infty(\mathbb{R}^3)$；", font_size=12.5, color=C_GREEN),
                rich_zh(r"　　　② $|t|<\tfrac{2\varepsilon}{3}$ 上 $\rho'(t)>0 \Rightarrow G^{-1}(0)=S$，$\nabla G|_S=\rho'(0)N\neq\mathbf{0}$！", font_size=12.1, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GOLD, pad_y=0.10,
        )

        rhs = VGroup(c_bad, c_jb, c_g).arrange(DOWN, buff=0.15).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, lt, t_ax, y_ax, tl, yl, y_p1, y_m1, lbl_p1, lbl_m1, v_m, v_p, tm_lbl, tp_lbl), run_time=0.75)
        self.play(Create(bad_curve), FadeIn(bad_tag), FadeIn(c_bad, shift=LEFT * 0.12), run_time=0.85)
        self.wait(0.6)

        cap = _swap_caption(
            self,
            cap,
            r"借助 Jordan-Brouwer 分离出内区 $\Omega_-$ 与外区 $\Omega_+$，用平台函数 $\rho(t)$ 平滑托平到 $\pm 1$，零点严格锁定在 $S$！",
        )
        self.play(
            bad_curve.animate.set_stroke(opacity=0.34),
            bad_tag.animate.set_opacity(0.46),
            FadeIn(c_jb, shift=LEFT * 0.12),
            run_time=0.75,
        )
        self.play(Create(good_curve), FadeIn(good_tag, zero_dot, foot_l), FadeIn(c_g, shift=LEFT * 0.12), run_time=0.95)
        self.play(Indicate(c_g[1][1], color=C_GOLD, scale_factor=1.03), run_time=0.52)
        self.wait(1.65)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 12: 终极四等价刻画定理 · 四卡总结与 §2-8 预告
# ===========================================================================
class Act12CompactOutro(Scene):
    def construct(self):
        header = make_header("十二、终极刻画定理 · 总结与下节预告")
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Master 4-way equivalence theorem + deep remarks ----
        cap = _swap_caption(
            self,
            None,
            r"把 §2-2、§2-6 与 §2-7 三节贯通，得到 $\mathbb{R}^3$ 中紧致可定向曲面的「四位一体」等价刻画定理！",
        )

        eq_card = _fixed_w_card(
            VGroup(
                rich_zh(r"定理（紧致可定向曲面的等价刻画，do Carmo §2-7）", font_size=17.5, color=C_GOLD, weight="BOLD"),
                rich_zh(r"设 $S\subset\mathbb{R}^3$ 为非空紧致子集，则以下四个命题两两等价：", font_size=14.4, color=WHITE),
                rich_zh(r"(1) $S$ 是可定向的正则曲面（存在全 $\det J > 0$ 的图册，§2-6 定义 1）；", font_size=13.8, color=C_BLUE_LIGHT),
                rich_zh(r"(2) $S$ 是正则曲面，且存在全局可微单位法向量场 $N: S\to S^2$（§2-6 命题 1）；", font_size=13.8, color=C_GREEN),
                rich_zh(r"(3) 存在开邻域 $V\supset S$ 及 $g\in C^\infty(V,\mathbb{R})$，使 $0$ 为正则值且 $S=g^{-1}(0)$（§2-7 主定理）；", font_size=13.8, color=C_GOLD),
                rich_zh(r"(4) 存在全空间 $G\in C^\infty(\mathbb{R}^3,\mathbb{R})$，使 $0$ 为正则值且 $S=G^{-1}(0)$（加 Jordan-Brouwer 延拓）。", font_size=13.8, color=C_PURPLE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.11),
            12.1, C_GOLD, pad_x=0.32, pad_y=0.20,
        ).move_to(UP * 0.72)

        rem_l = _top_aligned_card([
            rich_zh(r"备注 1：非紧可定向曲面", font_size=15.5, color=C_TEAL, weight="BOLD"),
            rich_zh(r"没有统一常数 $\varepsilon > 0$（如去顶圆锥、小号），", font_size=13.0, color=WHITE),
            rich_zh(r"但仍可构造变半径管状邻域 $|t|<\varepsilon(p)$", font_size=13.0, color=C_BLUE_LIGHT),
            rich_zh(r"（$\varepsilon: S\to\mathbb{R}_+$ 连续），故仍满足 (3)！", font_size=12.8, color=C_MUTED),
        ], 5.88, 1.85, C_TEAL, pad_x=0.24, pad_y=0.16, buff=0.08).move_to(LEFT * 3.11 + DOWN * 1.62)

        rem_r = _top_aligned_card([
            rich_zh(r"备注 2：紧致即自动可定向！", font_size=15.5, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"由 Samelson / Jordan-Brouwer 整体定理：", font_size=13.0, color=WHITE),
            rich_zh(r"$\mathbb{R}^3$ 中任何紧致正则曲面自动可定向！", font_size=13.2, color=C_GOLD, weight="BOLD"),
            rich_zh(r"（克莱因瓶与 $\mathbb{R}P^2$ 无法无自交嵌入 $\mathbb{R}^3$。）", font_size=12.6, color=C_MUTED),
        ], 5.88, 1.85, C_PURPLE, pad_x=0.24, pad_y=0.16, buff=0.08).move_to(RIGHT * 3.11 + DOWN * 1.62)

        self.play(FadeIn(eq_card, shift=DOWN * 0.12), run_time=0.85)
        self.play(FadeIn(rem_l, shift=RIGHT * 0.12), FadeIn(rem_r, shift=LEFT * 0.12), run_time=0.75)
        self.wait(1.75)
        self.play(FadeOut(eq_card, rem_l, rem_r), run_time=0.45)

        # ---- PART B: 4-card summary + §2-8 teaser ----
        cards_data = [
            ("1. 局部管状邻域", r"\det(dF)\big|_{t=0}=|\mathbf{x}_u\wedge\mathbf{x}_v|", r"反函数定理保局部单射" + "\n" + r"$S^2$ 勾股点实算 $\frac{5}{4}$", C_BLUE_LIGHT),
            ("2. 紧致全局化", r"\Phi: S\times(-\varepsilon,\varepsilon)\xrightarrow{\sim}V_\varepsilon", r"序列反证排除跨片碰撞" + "\n" + r"$\varepsilon_{\max}=\min(r,a-r)$", C_GOLD),
            ("3. 有向距离函数", r"g(p+tN)=t,\;\nabla g=N", r"Eikonal 方程 $|\nabla g|\equiv 1$" + "\n" + r"$0$ 与平行面 $S_t$ 皆正则", C_GREEN),
            ("4. 全空间延拓", r"G\in C^\infty(\mathbb{R}^3),\;G^{-1}(0)=S", r"光滑奇单调平台 $\rho(t)$" + "\n" + r"四等价刻画圆满闭环", C_PURPLE),
        ]
        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=18.5, color=col, weight="BOLD")
            m_m = _fit_w(MathTex(math_s, font_size=18.0, color=WHITE), 2.72)
            d_m = _fit_w(rich_zh(desc_s, font_size=13.4, color=C_MUTED, aligned_edge=ORIGIN), 2.74)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=2.98,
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
            r"§2-7 圆满收官：紧致可定向曲面与光滑正则零点集 $g^{-1}(0)$ 之间画上了完美的双向等号！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.38)
        self.wait(0.75)

        teaser_in = VGroup(
            zh("下一节 §2-8：面积的几何定义（A Geometric Definition of Area）", font_size=21, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"曲线弧长可以用内接折线长度的上确界定义；那曲面面积能用内接多面体三角剖分的极限定义吗？"
                + "\n"
                + r"当心「施瓦茨灯笼（Schwarz Lantern）」悖论：内接于单位圆柱的折纸面积竟能趋于 $+\infty$！",
                font_size=15.5, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.15)
        _fit_w(teaser_in, 11.4)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.46)

        cap = _swap_caption(
            self,
            cap,
            r"下一节 §2-8，走进震撼的「施瓦茨灯笼」悖论，看清为何内接三角形的法向也必须收敛！",
        )
        self.play(Indicate(cards[2][2], color=C_GREEN, scale_factor=1.05), run_time=0.52)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.80)
        self.wait(2.15)
        self.play(FadeOut(*self.mobjects), run_time=0.72)
