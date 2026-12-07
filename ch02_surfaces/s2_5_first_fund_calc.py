"""
do Carmo《曲线与曲面的微分几何》 §2-5 具体数值手算实战幕 (Manim CE 2D)
- Act2bParaboloidMetricWorked2D:
    老熟人抛物面 z=x²+y² 在 q=(1,1) -> p=(1,1,2) 全整数手算（100% 等距真实比例！）：
    Phase 1: E=5, F=4, G=5, √(EG-F²)=3（回扣 §2-2！）, ω=arccos(4/5)≈36.9°
    Phase 2: 参数等长 √2 的两向量 (1,-1)→√2 (×1) vs (1,1)→3√2 (×3)，正交 90°，以及合同变换 g̃ = J_hᵀ g J_h = diag(18, 2)！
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
    DashedVMobject,
    Dot,
    Ellipse,
    FadeIn,
    FadeOut,
    Indicate,
    LEFT,
    Line,
    MathTex,
    ORIGIN,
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
    C_PURPLE,
    C_RED,
    C_TEAL,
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


class Act2bParaboloidMetricWorked2D(Scene):
    """数-色-形强绑定：抛物面 p=(1,1,2) 全整数手算 E=5, F=4, G=5 与真实比例切圆→切椭圆！"""

    def construct(self):
        header = make_header(r"二（续）、全整数实算：$E=5,\,F=4,\,G=5$ 的几何意义")
        self.play(FadeIn(header), run_time=0.38)

        # ===================================================================
        # PHASE 1: 1×1 square -> true-to-scale √5 × √5 rhombus (ω=36.9°, area=3)
        # ===================================================================
        cap = _swap_caption(
            self, None,
            r"请回我们的老熟人抛物面 $z=x^2+y^2$ 与整数点 $p=(1,1,2)$！下面左图严格按 $1:1$ 等距真实比例画出！",
        )

        l_box = RoundedRectangle(
            corner_radius=0.16, width=6.18, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(LEFT * 3.30 + UP * 0.04)
        lt1 = rich_zh(r"真实等距比例：$1\times 1$ 方格 $\longrightarrow$ 切平面菱形", font_size=14.5, color=C_GOLD, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.27)

        # Shared Euclidean scale: 1 math length unit = 1.02 scene units (so 1 -> 1.02, sqrt(5)=2.236 -> 2.28, proj+base = 4.10 fits inside 6.18!)
        sc1 = 1.00
        sq_o = l_box.get_center() + LEFT * 2.38 + UP * 0.65
        u_sq = Polygon(
            sq_o,
            sq_o + RIGHT * sc1,
            sq_o + RIGHT * sc1 + UP * sc1,
            sq_o + UP * sc1,
            fill_color=C_BLUE, fill_opacity=0.28, stroke_color=C_BLUE_LIGHT, stroke_width=2.0,
        )
        sq_eu = Arrow(sq_o, sq_o + RIGHT * sc1, buff=0, color=C_RED, stroke_width=3.2, tip_length=0.11)
        sq_ev = Arrow(sq_o, sq_o + UP * sc1, buff=0, color=C_GREEN, stroke_width=3.2, tip_length=0.11)
        sq_area = MathTex(r"S=1", font_size=15, color=C_BLUE_LIGHT).move_to(u_sq)
        sq_ttl = rich_zh(r"参数面 $(u,v)$", font_size=13, color=C_BLUE_LIGHT).next_to(u_sq, UP, buff=0.08)
        sq_1a = MathTex(r"1", font_size=13, color=C_RED).next_to(sq_eu, DOWN, buff=0.04)
        sq_1b = MathTex(r"1", font_size=13, color=C_GREEN).next_to(sq_ev, LEFT, buff=0.05)

        map_a1 = Arrow(sq_o + RIGHT * 1.32 + UP * 0.48, sq_o + RIGHT * 2.48 + DOWN * 0.35, buff=0, color=C_GOLD, stroke_width=3.0, tip_length=0.13)
        map_l1 = MathTex(r"d\mathbf{x}_{(1,1)}", font_size=15, color=C_GOLD).next_to(map_a1.get_center(), UP + RIGHT, buff=0.04)

        # TRUE isometric rhombus inside T_p(S):
        # x_u = (sqrt(5), 0), x_v = (4/sqrt(5), 3/sqrt(5)) -> |x_u|=sqrt(5), |x_v|=sqrt(5), x_u·x_v=4, height=3/sqrt(5), area=3!
        s5 = float(np.sqrt(5.0))
        vu = sc1 * np.array([s5, 0.0, 0.0])
        vv = sc1 * np.array([4.0 / s5, 3.0 / s5, 0.0])
        ro = l_box.get_center() + LEFT * 2.15 + DOWN * 1.65

        rhom = Polygon(ro, ro + vu, ro + vu + vv, ro + vv, fill_color=C_GOLD, fill_opacity=0.26, stroke_color=C_GOLD, stroke_width=2.0)
        au = Arrow(ro, ro + vu, buff=0, color=C_RED, stroke_width=4.0, tip_length=0.14)
        av = Arrow(ro, ro + vv, buff=0, color=C_GREEN, stroke_width=4.0, tip_length=0.14)

        omega_rad = float(np.arccos(0.8))  # 36.87 deg exact!
        ang_arc = Arc(radius=0.58, start_angle=0.0, angle=omega_rad, arc_center=ro, color=C_PURPLE, stroke_width=2.8)
        ang_lbl = MathTex(r"36.9^\circ", font_size=13, color=C_PURPLE).move_to(ro + np.array([0.92, 0.28, 0.0]))

        # Perpendicular projection of x_v onto x_u: proj = 4/√5 ≈ 1.79, height = 3/√5 ≈ 1.34!
        foot_pt = ro + np.array([sc1 * 4.0 / s5, 0.0, 0.0])
        h_drop = DashedLine(ro + vv, foot_pt, color=C_TEAL, stroke_width=2.0, dash_length=0.07)
        proj_bar = Line(ro + DOWN * 0.14, foot_pt + DOWN * 0.14, color=C_PURPLE, stroke_width=3.6)
        lbl_proj = MathTex(r"\tfrac{4}{\sqrt{5}}", font_size=12, color=C_PURPLE).next_to(proj_bar, DOWN, buff=0.04)
        lbl_h = MathTex(r"h=\tfrac{3}{\sqrt{5}}", font_size=12, color=C_TEAL).next_to(h_drop, LEFT, buff=0.06).shift(DOWN * 0.04)
        lbl_h.add_background_rectangle(color=C_PANEL_BG, opacity=0.78, buff=0.02)

        lbl_u = MathTex(r"|\mathbf{x}_u|=\sqrt{5}\approx 2.24", font_size=13, color=C_RED).next_to(ro + vu, DOWN, buff=0.22).shift(LEFT * 0.25)
        lbl_v = MathTex(r"|\mathbf{x}_v|=\sqrt{5}", font_size=13, color=C_GREEN).next_to(ro + 0.52 * vv, UP + LEFT, buff=0.05)
        lbl_r_area = rich_zh(r"面积 $=3$（$\times 3$）", font_size=12.5, color=C_GOLD, weight="BOLD").move_to(ro + 0.80 * vu + 0.48 * vv)
        lbl_r_area.add_background_rectangle(color=C_PANEL_BG, opacity=0.82, buff=0.03)
        rhom_ttl = rich_zh(r"切平面 $T_p(S)$（实测 $90^\circ\to 36.9^\circ$）", font_size=12.5, color=C_GOLD).move_to(l_box.get_bottom() + UP * 0.24)

        # Right card (Phase 1)
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=5.12,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(RIGHT * 3.32 + UP * 0.04)

        rt1 = rich_zh(r"抛物面 $\mathbf{x}(u,v)=(u,v,u^2+v^2)$", font_size=16, color=C_GOLD, weight="BOLD")
        rp1 = rich_zh(r"点 $q=(1,1) \;\mapsto\; p=(1,1,2)$（全整数！）", font_size=13.5, color=C_BLUE_LIGHT)
        p1_b = VGroup(
            MathTex(r"\mathbf{x}_u = (1,\,0,\,2u)\big|_{(1,1)} = (1,\,0,\,2)", font_size=18, color=C_RED),
            MathTex(r"\mathbf{x}_v = (0,\,1,\,2v)\big|_{(1,1)} = (0,\,1,\,2)", font_size=18, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        p1_efg = VGroup(
            MathTex(r"E = \mathbf{x}_u\cdot\mathbf{x}_u = 1^2+0^2+2^2 = 5", font_size=18, color=C_RED),
            MathTex(r"F = \mathbf{x}_u\cdot\mathbf{x}_v = 0+0+2\cdot 2 = 4 \neq 0", font_size=18, color=C_PURPLE),
            MathTex(r"G = \mathbf{x}_v\cdot\mathbf{x}_v = 0^2+1^2+2^2 = 5", font_size=18, color=C_GREEN),
            MathTex(r"g = \begin{pmatrix} 5 & 4 \\ 4 & 5 \end{pmatrix},\quad ds^2 = 5\,du^2 + 8\,du\,dv + 5\,dv^2", font_size=17, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        p1_geo = VGroup(
            MathTex(r"\cos\omega = \frac{F}{\sqrt{EG}} = \frac{4}{\sqrt{25}} = \frac{4}{5} \;\Longrightarrow\; \omega \approx 36.9^\circ", font_size=17, color=C_PURPLE),
            MathTex(r"\sqrt{EG - F^2} = \sqrt{25 - 16} = \sqrt{9} = 3", font_size=19, color=C_GOLD),
            rich_zh(r"验证面积：底 $\sqrt{5}\times$ 高 $\tfrac{3}{\sqrt{5}} = 3$！（正是 §2-2 的 $\|\mathbf{x}_u\wedge\mathbf{x}_v\|=3$！）", font_size=12.5, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        r_in1 = VGroup(rt1, rp1, p1_b, p1_efg, p1_geo).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        _fit_w(r_in1, 5.64)
        r_in1.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.24, LEFT)

        self.play(FadeIn(l_box, lt1, u_sq, sq_eu, sq_ev, sq_area, sq_ttl, sq_1a, sq_1b), FadeIn(r_box, rt1, rp1), run_time=1.0)
        self.play(Create(map_a1), FadeIn(map_l1, p1_b, shift=UP * 0.05), run_time=0.85)
        self.play(FadeIn(au, lbl_u, p1_efg[0], shift=UP * 0.04), run_time=0.75)
        self.play(FadeIn(av, lbl_v, p1_efg[2], shift=UP * 0.04), run_time=0.75)

        cap = _swap_caption(
            self, cap,
            r"交叉项 $F=4\neq 0$ 说明坐标网不再正交：参数面里 $90^\circ$ 的方格，贴到抛物面上被压斜成 $36.9^\circ$ 的菱形！",
        )
        self.play(Create(ang_arc), FadeIn(ang_lbl, h_drop, proj_bar, lbl_proj, p1_efg[1], p1_efg[3], p1_geo[0], shift=UP * 0.04), run_time=1.05)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"算面积系数 $\sqrt{EG-F^2}=\sqrt{25-16}=3$：底 $\sqrt{5}\times$ 高 $\tfrac{3}{\sqrt{5}}=3$，正好对上 §2-2 的 $\|\mathbf{x}_u\wedge\mathbf{x}_v\|=3$！",
        )
        self.play(FadeIn(rhom, lbl_h, lbl_r_area, rhom_ttl, p1_geo[1], p1_geo[2], shift=UP * 0.04), run_time=0.95)
        self.play(Indicate(lbl_r_area, color=C_GOLD, scale_factor=1.12), Indicate(p1_geo[1], color=C_GOLD, scale_factor=1.06), run_time=0.7)
        self.wait(2.2)

        p1_all = VGroup(
            lt1, u_sq, sq_eu, sq_ev, sq_area, sq_ttl, sq_1a, sq_1b, map_a1, map_l1,
            rhom, au, av, ang_arc, ang_lbl, h_drop, proj_bar, lbl_proj, lbl_h, lbl_u, lbl_v, lbl_r_area, rhom_ttl, r_in1,
        )
        self.play(FadeOut(p1_all), run_time=0.5)

        # ===================================================================
        # PHASE 2: Equal-length √2 vectors -> ×1 (contour) vs ×3 (steepest) + g̃ = J_hᵀ g J_h!
        # ===================================================================
        cap = _swap_caption(
            self, cap,
            r"再用 $g=\begin{pmatrix}5&4\\4&5\end{pmatrix}$ 测两个在参数面里「同样长 $\sqrt{2}$」的箭头：一个完全没拉伸，另一个拉长整整 $3$ 倍！",
        )

        lt2 = rich_zh(r"真实等距比例：半径 $\sqrt{2}$ 圆 $\longrightarrow$ 切椭圆", font_size=14.5, color=C_GOLD, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.27)

        # Uniform Euclidean scale: 1 math unit = 0.44 scene units -> r=sqrt(2)=1.41 -> 0.62, 3*sqrt(2)=4.24 -> 1.87!
        sc2 = 0.44
        r_par = sc2 * np.sqrt(2.0)      # 0.622
        r_maj = sc2 * 3.0 * np.sqrt(2.0) # 1.867
        r_min = sc2 * np.sqrt(2.0)      # 0.622

        c_l = l_box.get_center() + UP * 1.15
        circ_p = Circle(radius=r_par, color=C_BLUE_LIGHT, stroke_width=2.4, fill_color=C_BLUE, fill_opacity=0.14).move_to(c_l)
        c_ax_x = Line(c_l + LEFT * 0.85, c_l + RIGHT * 0.85, color=AXIS_COLOR, stroke_width=1.1)
        c_ax_y = Line(c_l + DOWN * 0.82, c_l + UP * 0.82, color=AXIS_COLOR, stroke_width=1.1)
        pw1 = Arrow(c_l, c_l + sc2 * np.array([1.0, -1.0, 0.0]), buff=0, color=C_GREEN, stroke_width=3.6, tip_length=0.10)
        pw2 = Arrow(c_l, c_l + sc2 * np.array([1.0, 1.0, 0.0]), buff=0, color=C_RED, stroke_width=3.6, tip_length=0.10)
        pl_w1 = MathTex(r"(1,-1)", font_size=12, color=C_GREEN).next_to(pw1.get_end(), RIGHT, buff=0.06).shift(DOWN * 0.08)
        pl_w2 = MathTex(r"(1,1)", font_size=12, color=C_RED).next_to(pw2.get_end(), RIGHT, buff=0.06).shift(UP * 0.08)
        pl_r = rich_zh(r"参数面：两箭等长 $\sqrt{2}$", font_size=12.5, color=C_BLUE_LIGHT).next_to(c_ax_x, LEFT, buff=0.12)

        down_a = Arrow(c_l + DOWN * 0.86, c_l + DOWN * 1.46, buff=0, color=C_GOLD, stroke_width=3.0, tip_length=0.12)
        down_l = MathTex(r"d\mathbf{x}_{(1,1)}", font_size=14, color=C_GOLD).next_to(down_a, RIGHT, buff=0.06)

        # Tangent plane true-to-scale ellipse: horizontal semi-axis = 3√2 (red), vertical semi-axis = √2 (green)!
        c_e = l_box.get_center() + DOWN * 1.25
        ell_t = Ellipse(width=2.0 * r_maj, height=2.0 * r_min, color=C_GOLD, stroke_width=2.8, fill_color=C_GOLD, fill_opacity=0.18).move_to(c_e)
        e_ghost = DashedVMobject(
            Circle(radius=r_par, color=C_BLUE_LIGHT, stroke_width=1.4, stroke_opacity=0.58).move_to(c_e),
            num_dashes=28, dashed_ratio=0.55,
        )
        ew2 = Arrow(c_e, c_e + RIGHT * r_maj, buff=0, color=C_RED, stroke_width=4.0, tip_length=0.14)
        ew1 = Arrow(c_e, c_e + UP * r_min, buff=0, color=C_GREEN, stroke_width=3.6, tip_length=0.11)
        rt_mk = VGroup(
            Line(c_e + RIGHT * 0.18, c_e + RIGHT * 0.18 + UP * 0.18, color=WHITE, stroke_width=1.8),
            Line(c_e + UP * 0.18, c_e + RIGHT * 0.18 + UP * 0.18, color=WHITE, stroke_width=1.8),
        )
        el_w2 = rich_zh(r"$3\sqrt{2}$（$\times 3$ 最陡坡）", font_size=12.2, color=C_RED, weight="BOLD").next_to(ew2, DOWN, buff=0.07).shift(LEFT * 0.14)
        el_w1 = rich_zh(r"$\sqrt{2}$（$\times 1$ 等高线）", font_size=12.5, color=C_GREEN, weight="BOLD").next_to(ew1.get_end(), UP + LEFT, buff=0.06)
        el_90 = MathTex(r"90^\circ", font_size=12, color=WHITE).move_to(c_e + np.array([0.38, 0.28, 0.0]))
        el_ft = rich_zh(r"虚线圆为原长 $\sqrt{2}$ 对照：红轴拉长整整 $3$ 倍！", font_size=12, color=C_MUTED).move_to(l_box.get_bottom() + UP * 0.24)

        # Right card (Phase 2)
        rt2 = rich_zh(r"实算长度、夹角与合同变换对账", font_size=16, color=C_GOLD, weight="BOLD")
        q1 = VGroup(
            rich_zh(r"① 绿箭（等高线）$(u',v')=(1,-1)$，参数长 $\sqrt{2}$：", font_size=12.5, color=C_GREEN, weight="BOLD"),
            MathTex(r"I_p(w_1)=5(1)^2+2(4)(1)(-1)+5(-1)^2 = 5-8+5 = 2", font_size=15, color=WHITE),
            rich_zh(r"$\Rightarrow |w_1|=\sqrt{2}$（$\times 1$）；对账 3D：$(1,-1,0)$ 模长平方 $=2\;\checkmark$", font_size=12, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        q2 = VGroup(
            rich_zh(r"② 红箭（最陡坡）$(u',v')=(1,+1)$，参数长亦为 $\sqrt{2}$：", font_size=12.5, color=C_RED, weight="BOLD"),
            MathTex(r"I_p(w_2)=5(1)^2+2(4)(1)(1)+5(1)^2 = 5+8+5 = 18", font_size=15, color=WHITE),
            rich_zh(r"$\Rightarrow |w_2|=\sqrt{18}=3\sqrt{2}$（$\times 3$）；3D：$(1,1,4)$ 模方 $=18\;\checkmark$", font_size=12, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        q3 = rich_zh(r"③ 夹角：$\langle w_1,w_2\rangle_p = 5(1)+4(0)+5(-1) = 0 \Rightarrow 90^\circ\;\checkmark$", font_size=12.5, color=C_BLUE_LIGHT)

        div2 = Line(LEFT * 2.7, RIGHT * 2.7, color=AXIS_COLOR, stroke_width=1.0)

        q4 = VGroup(
            rich_zh(r"④ 换用 §2-3 的卡 $h(\xi,\eta)=(\xi+\eta,\xi-\eta)$，验 $\tilde{g}=J_h^T g J_h$：", font_size=12.2, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"\begin{pmatrix}1&1\\1&-1\end{pmatrix}\begin{pmatrix}5&4\\4&5\end{pmatrix}\begin{pmatrix}1&1\\1&-1\end{pmatrix}"
                r"=\begin{pmatrix}18 & 0\\ 0 & 2\end{pmatrix}",
                font_size=16, color=C_GOLD,
            ),
            rich_zh(r"直接对角化！且 $\sqrt{18\times 2}=6 = |\det J_h|\sqrt{EG-F^2} = 2\times 3\;\checkmark$", font_size=12, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r_in2 = VGroup(rt2, q1, q2, q3, div2, q4).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(r_in2, 5.66)
        if r_in2.height > 4.74:
            r_in2.scale_to_fit_height(4.74)
        r_in2.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.24, LEFT)

        self.play(FadeIn(lt2, c_ax_x, c_ax_y, circ_p, pw1, pw2, pl_w1, pl_w2, pl_r, rt2), run_time=0.95)
        self.play(Create(down_a), FadeIn(down_l, ell_t, e_ghost, el_ft), run_time=0.85)
        self.play(FadeIn(ew1, el_w1, q1, shift=UP * 0.04), run_time=0.9)
        self.play(FadeIn(ew2, el_w2, q2, shift=UP * 0.04), run_time=0.9)
        self.play(Create(rt_mk), FadeIn(el_90, q3, shift=UP * 0.04), run_time=0.8)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"更妙的是：换成 §2-3 的坐标卡 $h(\xi,\eta)=(\xi+\eta,\xi-\eta)$ 后，$J_h^T g J_h=\mathrm{diag}(18,2)$ 正好是红绿两轴的模长平方！",
        )
        self.play(FadeIn(div2, q4, shift=UP * 0.04), run_time=0.95)
        self.play(Indicate(q4[1], color=C_GOLD, scale_factor=1.04), run_time=0.7)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=0.6)
