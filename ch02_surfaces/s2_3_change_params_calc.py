"""
do Carmo《曲线与曲面的微分几何》 §2-3 具体数值手算实战幕 (Manim CE 2D)
- Act5bThickeningWorked2D: 用老熟人抛物面 z=x²+y² 在 p=(1,1,2) 把增厚映射 F(u,v,t)、3×3 矩阵 dF、显式逆 F⁻¹ 与 h=π∘F⁻¹∘y 完整跑通一遍！
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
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
    C_PURPLE,
    C_RED,
    C_TEAL,
    glowing_dot,
    make_caption,
    make_header,
    rich_zh,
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


class Act5bThickeningWorked2D(Scene):
    """数-色-形强绑定：用抛物面 z=x²+y² 在 p=(1,1,2) 亲手走一遍 r₀ → p → (u,v,0) → q！"""

    def construct(self):
        header = make_header(r"五（续）、代入实算：把增厚映射 $F$ 跑通一遍")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"请出老熟人抛物面 $z=x^2+y^2$ 与整数点 $p=(1,1,2)$！把刚才抽象的 $F,\,dF,\,F^{-1},\,\pi$ 全部换成具体数字！",
        )

        # ---- Left visual panel (~49%): Thickened slab slice + live point round-trip + bottom chart grids ----
        l_box = RoundedRectangle(
            corner_radius=0.16, width=6.05, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(LEFT * 3.36 + UP * 0.04)

        lt = rich_zh(r"剖面 $x=y$：把曲面 $S$ 竖直增厚成透明薄饼 $N$", font_size=15, color=C_TEAL, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.27)
        _fit_w(lt, 5.65)

        # Upper half of left panel: cross-section along diagonal u=v=s (lowered & scaled so slab clears title lt comfortably!)
        oc = l_box.get_center() + DOWN * 0.14 + LEFT * 0.25
        ss, sz = 1.50, 0.42
        s_min, s_max = -0.98, 1.15

        def _slab_pt(s: float, t_off: float) -> np.ndarray:
            return oc + np.array([ss * s, sz * (2.0 * s * s + t_off), 0.0])

        # Shaded thickened slab t ∈ [-0.45, +0.72] (max y = oc_y + 0.42*(2*1.32+0.72) = oc_y + 1.41, well below lt at +2.34!)
        s_vals = np.linspace(s_min, s_max, 32)
        top_pts = [_slab_pt(sv, 0.72) for sv in s_vals]
        bot_pts = [_slab_pt(sv, -0.45) for sv in s_vals[::-1]]
        slab_poly = Polygon(*(top_pts + bot_pts), fill_color=C_TEAL, fill_opacity=0.18, stroke_color=C_TEAL, stroke_width=1.1, stroke_opacity=0.45)

        crv_s = ParametricFunction(lambda s: _slab_pt(s, 0.0), t_range=[s_min, s_max, 0.04], color=C_BLUE_LIGHT, stroke_width=3.6)
        crv_top = ParametricFunction(lambda s: _slab_pt(s, 0.50), t_range=[s_min, s_max, 0.04], color=C_TEAL, stroke_width=1.6, stroke_opacity=0.75)
        s_lbl = MathTex(r"S:\,t=0", font_size=12.5, color=C_BLUE_LIGHT).next_to(_slab_pt(s_min, 0.0), LEFT, buff=0.10)
        t_lbl = MathTex(r"t=+0.5", font_size=11.5, color=C_TEAL).next_to(_slab_pt(s_min, 0.50), LEFT, buff=0.10).shift(UP * 0.12)

        ax_s = Arrow(oc + LEFT * 1.95, oc + RIGHT * 2.45, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        ax_z = Arrow(oc + DOWN * 0.36, oc + UP * 1.78, color=AXIS_COLOR, buff=0, stroke_width=1.4, tip_length=0.10)
        ax_zl = MathTex(r"Z", font_size=13, color=AXIS_COLOR).next_to(ax_z.get_top(), LEFT, buff=0.05)

        # Sample points on line x=y=1 (s=1): p = (1,1,2) [t=0] and p_off = (1,1,2.5) [t=+0.5]
        P_surf = _slab_pt(1.0, 0.0)
        P_off = _slab_pt(1.0, 0.50)
        P_base = oc + np.array([ss * 1.0, 0.0, 0.0])

        t_seg = Arrow(P_surf, P_off, color=C_RED, buff=0, stroke_width=3.2, tip_length=0.09)
        p_surf_dot = glowing_dot(P_surf, color=C_GOLD, radius=0.068).set_z_index(12)
        p_off_dot = Dot(P_off, radius=0.06, color=C_RED).set_z_index(12)
        p_surf_lbl = MathTex(r"p(1,1,2)", font_size=12.5, color=C_GOLD).next_to(P_surf, RIGHT, buff=0.16).shift(DOWN * 0.22)
        p_surf_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.025)
        p_surf_lbl.set_z_index(14)
        p_off_lbl = MathTex(r"(1,1,2.5)", font_size=12, color=C_RED).next_to(P_off, LEFT, buff=0.14).shift(UP * 0.10)
        p_off_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.025)
        p_off_lbl.set_z_index(14)
        t_drop = DashedLine(P_surf, P_base, color=C_GOLD, stroke_width=1.8, dash_length=0.07)
        base_lbl = MathTex(r"q=(1,1)", font_size=12.5, color=C_BLUE_LIGHT).next_to(P_base, DOWN, buff=0.05)

        # Lower half of left panel: Visual 4-node numeric pipeline tracing r₀=(1,0) -> p=(1,1,2) -> (1,1,0) -> (1,1)!
        sep_l = DashedLine(l_box.get_left() + RIGHT * 0.25 + DOWN * 0.72, l_box.get_right() + LEFT * 0.25 + DOWN * 0.72, color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.55)
        pipe_y = l_box.get_bottom()[1] + 1.12

        def _node(xp: float, top_s: str, val_s: str, col: str) -> VGroup:
            bx = RoundedRectangle(corner_radius=0.10, width=1.10, height=0.86, fill_color="#182238", fill_opacity=0.92, stroke_color=col, stroke_width=1.6).move_to(np.array([xp, pipe_y, 0.0]))
            t1 = rich_zh(top_s, font_size=10.5, color=C_MUTED).move_to(bx.get_top() + DOWN * 0.22)
            t2 = MathTex(val_s, font_size=13.5, color=col).move_to(bx.get_bottom() + UP * 0.28)
            _fit_w(t2, 0.98)
            return VGroup(bx, t1, t2)

        nx = [l_box.get_center()[0] + dx for dx in (-2.26, -0.75, 0.75, 2.26)]
        nd0 = _node(nx[0], r"卡 $\mathbf{y}$", r"(1,0)", C_PURPLE)
        nd1 = _node(nx[1], r"曲面 $S$", r"(1,1,2)", C_GOLD)
        nd2 = _node(nx[2], r"原像 $M$", r"(1,1,0)", C_TEAL)
        nd3 = _node(nx[3], r"卡 $\mathbf{x}$", r"(1,1)", C_BLUE_LIGHT)

        ar01 = Arrow(nd0[0].get_right(), nd1[0].get_left(), buff=0.05, color=C_PURPLE, stroke_width=2.3, tip_length=0.09)
        ar12 = Arrow(nd1[0].get_right(), nd2[0].get_left(), buff=0.05, color=C_TEAL, stroke_width=2.3, tip_length=0.09)
        ar23 = Arrow(nd2[0].get_right(), nd3[0].get_left(), buff=0.05, color=C_BLUE_LIGHT, stroke_width=2.3, tip_length=0.09)
        al01 = MathTex(r"\mathbf{y}", font_size=12, color=C_PURPLE).next_to(ar01, UP, buff=0.04)
        al12 = MathTex(r"F^{-1}", font_size=10.5, color=C_TEAL).next_to(ar12, UP, buff=0.04)
        al23 = MathTex(r"\pi", font_size=12, color=C_BLUE_LIGHT).next_to(ar23, UP, buff=0.04)

        # Curved bottom shortcut arrow h = π ∘ F⁻¹ ∘ y
        h_line = Line(nd0[0].get_bottom() + DOWN * 0.14, nd3[0].get_bottom() + DOWN * 0.14, color=C_GOLD, stroke_width=2.2)
        h_tip = Arrow(nd3[0].get_bottom() + DOWN * 0.14 + LEFT * 0.25, nd3[0].get_bottom() + DOWN * 0.14, buff=0, color=C_GOLD, stroke_width=2.2, tip_length=0.10)
        h_tick_l = Line(nd0[0].get_bottom(), nd0[0].get_bottom() + DOWN * 0.14, color=C_GOLD, stroke_width=2.0)
        h_tick_r = Line(nd3[0].get_bottom(), nd3[0].get_bottom() + DOWN * 0.14, color=C_GOLD, stroke_width=2.0)
        h_lbl = MathTex(r"h(1,0) = (1+0,\,1-0) = (1,1)\;\checkmark", font_size=14, color=C_GOLD).next_to(h_line, DOWN, buff=0.06)
        pipe_h = VGroup(h_tick_l, h_line, h_tip, h_tick_r, h_lbl)

        runner = glowing_dot(nd0[0].get_center(), color=C_GOLD, radius=0.065)

        # ---- Right calculation panel (~46%): progressive color-locked steps ----
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.22, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.28 + UP * 0.04)

        rt = rich_zh(r"两张整数坐标片覆盖 $S:\, z=x^2+y^2$", font_size=16, color=C_GOLD, weight="BOLD")
        s1 = VGroup(
            MathTex(r"\mathbf{x}(u,v)=(u,\;v,\;u^2+v^2),\quad \mathbf{x}(1,1)=(1,1,2)", font_size=16, color=C_BLUE_LIGHT),
            MathTex(r"\mathbf{y}(\xi,\eta)=(\xi+\eta,\;\xi-\eta,\;2\xi^2+2\eta^2),\quad \mathbf{y}(1,0)=(1,1,2)", font_size=15, color=C_PURPLE),
            rich_zh(r"验算：$(\xi+\eta)^2+(\xi-\eta)^2 = 2\xi^2+2\eta^2$（确实在 $S$ 上！）", font_size=12, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        s2 = VGroup(
            rich_zh(r"① 为何加 $+t$？把 $2\to 3$ 补成可逆的 $3\to 3$：", font_size=13, color=WHITE, weight="BOLD"),
            MathTex(r"F(u,v,t) = \bigl(u,\; v,\; u^2+v^2 + t\bigr)", font_size=18, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        s3_eq = MathTex(
            r"dF_{(1,1,0)} = \begin{pmatrix}1 & 0 & 0\\0 & 1 & 0\\2 & 2 & 1\end{pmatrix},\quad \det = ",
            r"1",
            r" \neq 0",
            font_size=17, color=WHITE,
        )
        s3_eq[1].set_color(C_GREEN)
        s3 = VGroup(
            rich_zh(r"② 在 $(q,0)=(1,1,0)$ 算 $3\times 3$ 雅可比：", font_size=13, color=WHITE, weight="BOLD"),
            s3_eq,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        s4 = VGroup(
            rich_zh(r"③ 显式求逆 $F^{-1}(X,Y,Z)=(X,\;Y,\;Z-X^2-Y^2)$：", font_size=13, color=WHITE, weight="BOLD"),
            rich_zh(r"• 离面红点：$(1,1,2.5)\mapsto(1,1,+0.5)$（高度 $t=0.5$）", font_size=12, color=C_RED),
            rich_zh(r"• 贴面金点：$(1,1,2)\mapsto(1,1,\,2-1-1)=(1,1,0)$！", font_size=12, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        s5 = VGroup(
            rich_zh(r"④ 投影 $\pi(u,v,t)=(u,v)$ 扔掉 $t=0$，得 $h\in C^\infty$：", font_size=13, color=WHITE, weight="BOLD"),
            MathTex(r"h(\xi,\eta) = \pi\bigl(F^{-1}(\mathbf{y}(\xi,\eta))\bigr) = (\xi+\eta,\;\xi-\eta)", font_size=17, color=C_GOLD),
            rich_zh(r"再验一点：$(2,1)\xrightarrow{\mathbf{y}}(3,1,10)\xrightarrow{F^{-1}}(3,1,0)\xrightarrow{\pi}(3,1)\;\checkmark$", font_size=12, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r_in = VGroup(rt, s1, s2, s3, s4, s5).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(r_in, 5.72)
        if r_in.height > 4.74:
            r_in.scale_to_fit_height(4.74)
        r_in.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.25, LEFT)

        # ---- Synchronized Reveal ----
        self.play(FadeIn(l_box, lt, ax_s, ax_z, ax_zl), Create(crv_s), FadeIn(s_lbl, p_surf_dot, p_surf_lbl), run_time=1.0)
        self.play(FadeIn(r_box, rt, s1), run_time=0.95)
        self.wait(1.2)

        # Step 1: Thicken into teal slab!
        cap = _swap_caption(
            self, cap,
            r"第一步：把二维抛物面沿 $Z$ 方向上下加厚 $+t$ 变成青绿薄饼 $N$，让映射变成维度相等的 $3\to 3$！",
        )
        self.play(FadeIn(slab_poly, crv_top, t_lbl, s2, shift=UP * 0.05), run_time=1.0)
        self.wait(0.9)

        # Step 2: 3×3 Jacobian determinant = 1
        self.play(FadeIn(s3, shift=UP * 0.05), run_time=0.85)
        self.wait(1.0)

        # Step 3: Compare off-surface red dot (t=+0.5) vs on-surface gold dot (t=0)!
        cap = _swap_caption(
            self, cap,
            r"求逆 $F^{-1}$ 就是「读出离曲面的竖直高度 $t=Z-X^2-Y^2$」：红点 $(1,1,2.5)$ 得 $t=+0.5$，曲面金点 $(1,1,2)$ 必得 $t=0$！",
        )
        self.play(FadeIn(p_off_dot, p_off_lbl), Create(t_seg), FadeIn(s4, shift=UP * 0.05), run_time=1.0)
        self.play(Indicate(t_seg, color=C_RED, scale_factor=1.18), run_time=0.6)
        self.wait(1.2)

        # Step 4: Drop t=0 via π + animate runner through the 4-node numeric pipeline!
        cap = _swap_caption(
            self, cap,
            r"最后看左下四步接力：$(1,0)\xrightarrow{\mathbf{y}}(1,1,2)\xrightarrow{F^{-1}}(1,1,0)\xrightarrow{\pi}(1,1)$，复合起来就是光滑的 $h(\xi,\eta)=(\xi+\eta,\xi-\eta)$！",
        )
        self.play(Create(t_drop), FadeIn(base_lbl, sep_l, nd0, nd1, nd2, nd3, ar01, ar12, ar23, al01, al12, al23), run_time=0.95)
        self.play(FadeIn(runner), run_time=0.25)
        self.play(runner.animate.move_to(nd1[0].get_center()), run_time=0.65, rate_func=smooth)
        self.play(runner.animate.move_to(nd2[0].get_center()), run_time=0.65, rate_func=smooth)
        self.play(runner.animate.move_to(nd3[0].get_center()), run_time=0.65, rate_func=smooth)
        self.play(FadeOut(runner), FadeIn(pipe_h, s5, shift=UP * 0.05), run_time=0.9)
        self.play(Indicate(s5[1], color=C_GOLD, scale_factor=1.04), run_time=0.7)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=0.6)
