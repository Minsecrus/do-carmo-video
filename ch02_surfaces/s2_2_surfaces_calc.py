"""
do Carmo《曲线与曲面的微分几何》 §2-2 具体数值手算实战幕 (Manim CE 2D)
- Act8bIFTWorked2D: 用单位球面 f(x,y,z)=x²+y²+z²=1 在 p=(3/5,0,4/5) 与赤道 (1,0,0) 完整实算命题 2（隐函数定理）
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
    C_PURPLE,
    C_RED,
    C_TEAL,
    glowing_dot,
    make_caption,
    make_header,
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


class Act8bIFTWorked2D(Scene):
    """数-色-形强绑定：把单位球面 f=x²+y²+z²=1 真正代进 F, dF, F⁻¹ 跑通一次！"""

    def construct(self):
        header = make_header(r"八（续）、代入实算：把 $S^2$ 拉直再解出 $z=h(x,y)$")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"别被抽象符号吓到！把单位球面 $f(x,y,z)=x^2+y^2+z^2=1$ 和勾股点 $p=(\tfrac{3}{5},0,\tfrac{4}{5})$ 真正代进去算一遍！",
        )

        # Left visual stage (~51% width): y=0 cross-section with 3 real level curves f = 0.64, 1.00, 1.44!
        l_box = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(LEFT * 3.32 + UP * 0.04)
        l_t_raw = rich_zh(r"纵截面 $y=0$：等值圆 $x^2+z^2=c$", font_size=16, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.28)
        l_t_flat = rich_zh(r"经 $F$ 拉直后：水平线 $t=c$（$u=x$ 不动）", font_size=16, color=C_TEAL, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.28)
        l_t_eq = rich_zh(r"对比赤道 $p_2=(1,0,0)$：$f_z=0$，改解 $x$！", font_size=16, color=C_PURPLE, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.28)

        oc = l_box.get_center() + DOWN * 1.42 + LEFT * 0.35
        sx, sz = 2.45, 2.00

        ax_x = Arrow(oc + LEFT * 2.15, oc + RIGHT * 3.05, color=AXIS_COLOR, buff=0, stroke_width=1.6, tip_length=0.11)
        ax_z = Arrow(oc + DOWN * 0.45, oc + UP * 3.28, color=AXIS_COLOR, buff=0, stroke_width=1.6, tip_length=0.11)
        ax_xl = MathTex(r"x=u", font_size=15, color=AXIS_COLOR).next_to(ax_x, DOWN, buff=0.05)
        ax_zl = MathTex(r"z / t", font_size=14, color=AXIS_COLOR).next_to(ax_z.get_top(), LEFT, buff=0.06).shift(DOWN * 0.08)

        morph = ValueTracker(0.0)  # 0 = (x, z) circle space, 1 = (u, t) flattened space

        def _arc_pt(x_val: float, c_val: float, m: float) -> np.ndarray:
            z_raw = float(np.sqrt(max(0.0, c_val - x_val**2)))
            y_draw = (1.0 - m) * z_raw + m * c_val
            return oc + np.array([sx * x_val, sz * y_draw, 0.0])

        levels_spec = [
            (0.64, C_BLUE, 2.1, r"0.64"),
            (1.00, C_GOLD, 3.6, r"1.00"),
            (1.44, C_TEAL, 2.1, r"1.44"),
        ]

        def _build_arcs():
            m = morph.get_value()
            g = VGroup()
            for c_val, col, sw, tag in levels_spec:
                xmax = min(0.79, np.sqrt(c_val) - 0.01)
                xmin = -xmax * 0.85
                crv = ParametricFunction(
                    lambda xx, c=c_val, mv=m: _arc_pt(xx, c, mv),
                    t_range=[xmin, xmax, 0.02],
                    color=col, stroke_width=sw,
                )
                lbl_pos = _arc_pt(xmin, c_val, m)
                prefix = "t=" if m > 0.5 else "f="
                lb = MathTex(rf"{prefix}{tag}", font_size=12, color=col).next_to(lbl_pos, LEFT, buff=0.05)
                g.add(crv, lb)
            return g

        arcs_mob = always_redraw(_build_arcs)

        # Vertical guide line x = 3/5 = 0.60 showing x=u stays fixed during F!
        x0, z0 = 0.60, 0.80
        vline_x0 = DashedLine(
            oc + np.array([sx * x0, 0.0, 0.0]),
            oc + np.array([sx * x0, sz * 1.48, 0.0]),
            color=C_GOLD, stroke_width=1.8, dash_length=0.08,
        )
        tick_x0 = MathTex(r"\tfrac{3}{5}", font_size=15, color=C_GOLD).next_to(oc + np.array([sx * x0, 0.0, 0.0]), DOWN, buff=0.06)

        # Moving sample point p = (3/5, 0, 4/5) -> (3/5, 0, 1.00)
        p_raw = oc + np.array([sx * x0, sz * z0, 0.0])
        p_flat = oc + np.array([sx * x0, sz * 1.00, 0.0])
        p_dot = glowing_dot(p_raw, color=C_GOLD, radius=0.075)
        p_dot.add_updater(lambda mob: mob.move_to(oc + np.array([sx * x0, sz * ((1.0 - morph.get_value()) * z0 + morph.get_value() * 1.00), 0.0])))

        # On-object height ruler z = 4/5 (raw) — background rect + z_index so curves never cut through!
        z_hline = DashedLine(oc + np.array([0.0, sz * z0, 0.0]), p_raw, color=C_GREEN, stroke_width=1.6, dash_length=0.07)
        tick_z0 = MathTex(r"\tfrac{4}{5}", font_size=14, color=C_GREEN).next_to(oc + np.array([0.0, sz * z0, 0.0]), LEFT, buff=0.09).shift(UP * 0.14)
        tick_z0.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.03)
        tick_z0.set_z_index(12)
        p_tag_raw = MathTex(r"p=(\tfrac{3}{5},0,\tfrac{4}{5})", font_size=13, color=C_GOLD).next_to(p_raw, LEFT + DOWN, buff=0.10).shift(DOWN * 0.06)
        p_tag_raw.add_background_rectangle(color=C_PANEL_BG, opacity=0.94, buff=0.03)
        p_tag_raw.set_z_index(15)
        p_tag_flat = MathTex(r"F(p)=(\tfrac{3}{5},0,1)", font_size=13, color=C_TEAL).next_to(p_flat, RIGHT, buff=0.10).shift(UP * 0.08)
        p_tag_flat.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.03)
        p_tag_flat.set_z_index(15)

        # Color-locked gradient arrow ∇f(p) = (6/5, 0, 8/5) scaled cleanly (0.33× for generous box margins!)
        g_sc = 0.33
        g_tip = p_raw + np.array([sx * 1.2 * g_sc, sz * 1.6 * g_sc, 0.0])
        g_mid = p_raw + np.array([sx * 1.2 * g_sc, 0.0, 0.0])
        grad_arr = Arrow(p_raw, g_tip, color=C_RED, buff=0, stroke_width=3.6, tip_length=0.13)
        grad_fx = Line(p_raw, g_mid, color=C_PURPLE, stroke_width=2.8)
        grad_fz = Line(g_mid, g_tip, color=C_GREEN, stroke_width=3.2)
        lbl_grad = MathTex(r"\nabla f=(\tfrac{6}{5},0,\tfrac{8}{5})", font_size=12.5, color=C_RED).next_to(g_tip, UP, buff=0.04)
        lbl_grad.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.02)
        lbl_fx = MathTex(r"f_x=\tfrac{6}{5}", font_size=12, color=C_PURPLE).next_to(0.5 * (p_raw + g_mid), DOWN, buff=0.06)
        lbl_fx.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.02)
        lbl_fz = MathTex(r"f_z=\tfrac{8}{5}", font_size=12, color=C_GREEN).next_to(0.5 * (g_mid + g_tip), RIGHT, buff=0.05)
        lbl_fz.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.02)
        grad_grp = VGroup(grad_fx, grad_fz, grad_arr, lbl_grad, lbl_fx, lbl_fz).set_z_index(13)

        # Vertical stretch indicator between f=1.00 and f=1.44 along x=3/5:
        # raw z(1.44) = sqrt(1.44 - 0.36) = sqrt(1.08) ≈ 1.039 -> Δz ≈ 0.239, while Δt = 0.44 -> ratio Δt/Δz ≈ 1.84 (≈ f_z=1.60 locally!)
        z_hi_raw = float(np.sqrt(1.44 - x0**2))
        gap_brace_raw = Line(
            oc + np.array([sx * x0 + 0.08, sz * z0, 0.0]),
            oc + np.array([sx * x0 + 0.08, sz * z_hi_raw, 0.0]),
            color=C_GREEN, stroke_width=4.0,
        )
        gap_brace_flat = Line(
            oc + np.array([sx * x0 + 0.08, sz * 1.00, 0.0]),
            oc + np.array([sx * x0 + 0.08, sz * 1.44, 0.0]),
            color=C_GREEN, stroke_width=4.0,
        )
        gap_lbl_flat = rich_zh(r"竖向拉伸 $\times\frac{8}{5}$", font_size=12, color=C_GREEN).next_to(gap_brace_flat, RIGHT, buff=0.06)

        # Right side (~45% width): progressive, color-locked worked calculation!
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.15, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.30 + UP * 0.04)

        rt = rich_zh(r"逐步代入：$f(x,y,z)=x^2+y^2+z^2=1$", font_size=16, color=C_GOLD, weight="BOLD")
        st1_eq = MathTex(
            r"\nabla f = (2x,2y,2z)\big|_p = \Bigl(",
            r"\tfrac{6}{5}",
            r",\;0,\;",
            r"\tfrac{8}{5}",
            r"\Bigr)\neq\mathbf{0}",
            font_size=18, color=C_RED,
        )
        st1_eq[1].set_color(C_PURPLE)
        st1_eq[3].set_color(C_GREEN)
        st1 = VGroup(
            rich_zh(r"① 选勾股点 $p=(\tfrac{3}{5},\,0,\,\tfrac{4}{5})$，算红箭梯度：", font_size=13, color=WHITE),
            st1_eq,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        st2 = VGroup(
            rich_zh(r"② 构造增广映射 $F$（把球面拉平为 $t=1$）：", font_size=13, color=WHITE),
            MathTex(r"F(x,y,z) = (x,\; y,\; x^2+y^2+z^2)", font_size=18, color=C_TEAL),
            MathTex(r"F\bigl(\tfrac{3}{5},0,\tfrac{4}{5}\bigr)=\Bigl(\tfrac{3}{5},\,0,\,\tfrac{9}{25}+\tfrac{16}{25}\Bigr)=\bigl(\tfrac{3}{5},\,0,\,1\bigr)", font_size=16, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        st3_eq = MathTex(
            r"\det dF_p = \det\begin{pmatrix}1 & 0 & 0\\0 & 1 & 0\\6/5 & 0 & 8/5\end{pmatrix} = ",
            r"\frac{8}{5} = 1.6",
            r" \neq 0",
            font_size=18, color=WHITE,
        )
        st3_eq[1].set_color(C_GREEN)
        st3 = VGroup(
            rich_zh(r"③ 算 $3\times 3$ 雅可比行列式（对照绿边拉伸！）：", font_size=13, color=WHITE),
            st3_eq,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        st4_chk = MathTex(
            r"h\bigl(\tfrac{3}{5},0\bigr)=\sqrt{1-\tfrac{9}{25}}=\sqrt{\tfrac{16}{25}}=",
            r"\tfrac{4}{5}",
            r"\;\checkmark",
            font_size=17, color=C_GOLD,
        )
        st4_chk[1].set_color(C_GREEN)
        st4 = VGroup(
            rich_zh(r"④ 显式求逆 $F^{-1}$，钉死 $t=1$ 解出 $z$：", font_size=13, color=WHITE),
            MathTex(r"F^{-1}(u,v,t) = \bigl(u,\;v,\;\sqrt{t - u^2 - v^2}\bigr)", font_size=17, color=C_BLUE_LIGHT),
            MathTex(r"t=1 \;\Rightarrow\; z = h(x,y) = \sqrt{1-x^2-y^2}", font_size=17, color=C_GREEN),
            st4_chk,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        st5_eq = rich_zh(
            r"$\nabla f(1,0,0)=(2,0,0)\Rightarrow f_z=0$，改解 $x=\sqrt{1-y^2-z^2}$",
            font_size=13, color=C_PURPLE,
        )
        st5 = VGroup(
            rich_zh(r"⑤ 若在赤道 $p_2=(1,0,0)$：切线竖直！", font_size=13, color=C_PURPLE, weight="BOLD"),
            st5_eq,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r_in = VGroup(rt, st1, st2, st3, st4, st5).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(r_in, 5.65)
        if r_in.height > 4.72:
            r_in.scale_to_fit_height(4.72)
        r_in.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.25, LEFT)

        # --- Sequence: synchronized geometry + arithmetic ---
        self.play(FadeIn(l_box, l_t_raw, ax_x, ax_z, ax_xl, ax_zl, arcs_mob), run_time=1.0)
        self.play(FadeIn(r_box, rt), run_time=0.55)

        # Step 1: point p + gradient legs synced with st1
        self.play(Create(vline_x0), Create(z_hline), FadeIn(tick_x0, tick_z0, p_dot, p_tag_raw), run_time=0.8)
        self.play(FadeIn(grad_grp), FadeIn(st1, shift=UP * 0.05), run_time=0.9)
        self.play(Indicate(grad_fz, color=C_GREEN, scale_factor=1.18), Indicate(lbl_fz, color=C_GREEN, scale_factor=1.18), run_time=0.65)
        self.wait(1.3)

        # Step 2: flatten arcs via F!
        cap = _swap_caption(
            self, cap,
            r"施加 $F$：保持 $x=u=\tfrac{3}{5}$ 竖线不动，把 $p$ 的高度从 $z=\tfrac{4}{5}$ 推到 $t=\tfrac{9}{25}+\tfrac{16}{25}=1$，整条金弧瞬间拉平！",
        )
        self.play(FadeOut(grad_grp, z_hline, tick_z0, p_tag_raw, l_t_raw), FadeIn(gap_brace_raw, st2, shift=UP * 0.05), run_time=0.75)
        self.play(
            morph.animate.set_value(1.0),
            FadeIn(l_t_flat),
            FadeOut(gap_brace_raw),
            run_time=2.5, rate_func=smooth,
        )
        self.play(FadeIn(p_tag_flat, gap_brace_flat, gap_lbl_flat), run_time=0.6)
        self.wait(0.9)

        # Step 3: 3×3 Jacobian determinant = 8/5
        self.play(FadeIn(st3, shift=UP * 0.05), Indicate(gap_brace_flat, color=C_GREEN, scale_factor=1.12), run_time=0.9)
        self.wait(1.4)

        # Step 4: explicit inverse F⁻¹ un-flattens back to z = 4/5!
        cap = _swap_caption(
            self, cap,
            r"因为 $\det dF_p = \tfrac{8}{5} \neq 0$，可显式倒推出 $F^{-1}$；钉死 $t=1$ 代入 $x=\tfrac{3}{5}$，正好算回绿色高度 $z=\tfrac{4}{5}$！",
        )
        self.play(FadeIn(st4[0], st4[1], shift=UP * 0.05), run_time=0.8)
        self.play(FadeOut(p_tag_flat, gap_brace_flat, gap_lbl_flat, l_t_flat), run_time=0.25)
        self.play(morph.animate.set_value(0.0), FadeIn(l_t_raw), run_time=2.1, rate_func=smooth)
        self.play(FadeIn(z_hline, tick_z0, p_tag_raw, st4[2], st4[3], shift=UP * 0.04), run_time=0.85)
        self.play(Indicate(tick_z0, color=C_GREEN, scale_factor=1.3), Indicate(st4[3], color=C_GOLD, scale_factor=1.04), run_time=0.75)
        self.wait(1.6)

        # Step 5: Contrast with equator point p_2 = (1, 0, 0) where f_z = 0!
        cap = _swap_caption(
            self, cap,
            r"那赤道点 $p_2=(1,0,0)$ 呢？此处 $f_z=0$（切线竖直），不能解成 $z=h(x,y)$，但 $f_x=2\neq 0$，换 $x$ 当因变量立刻搞定！",
        )
        eq_circ = ParametricFunction(
            lambda th: oc + np.array([sx * np.cos(th), sz * np.sin(th), 0.0]),
            t_range=[-0.04, 0.55 * np.pi, 0.02],
            color=C_GOLD, stroke_width=3.4,
        ).set_z_index(2)
        p2_pos = oc + np.array([sx * 1.0, 0.0, 0.0])
        p2_dot = glowing_dot(p2_pos, color=C_PURPLE, radius=0.075).set_z_index(14)
        p2_tan = DashedLine(p2_pos + DOWN * 0.36, p2_pos + UP * 0.85, color=C_RED, stroke_width=2.2).set_z_index(5)
        p2_grad = Arrow(p2_pos, p2_pos + RIGHT * 0.65, color=C_PURPLE, buff=0, stroke_width=3.6, tip_length=0.12).set_z_index(12)
        p2_lbl = MathTex(r"p_2(1,0,0)", font_size=12.5, color=C_PURPLE).next_to(p2_pos, DOWN + LEFT, buff=0.09).shift(LEFT * 0.04)
        p2_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.94, buff=0.025)
        p2_lbl.set_z_index(15)
        p2_glbl = MathTex(r"f_x=2", font_size=12.5, color=C_PURPLE).next_to(p2_grad, UP, buff=0.05).set_z_index(15)
        p2_fzlbl = MathTex(r"f_z=0", font_size=12, color=C_RED).next_to(p2_tan.get_top(), RIGHT, buff=0.04).set_z_index(15)

        self.play(FadeOut(l_t_raw), FadeIn(l_t_eq, eq_circ, p2_dot, p2_tan, p2_grad, p2_lbl, p2_glbl, p2_fzlbl), run_time=0.85)
        self.bring_to_front(p_tag_raw, tick_z0, p_dot, p2_dot, p2_lbl)
        self.play(FadeIn(st5, shift=UP * 0.05), run_time=0.8)
        self.play(Indicate(p2_grad, color=C_PURPLE, scale_factor=1.18), run_time=0.7)
        self.wait(2.8)

        p_dot.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)
