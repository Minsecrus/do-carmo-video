"""
do Carmo《曲线与曲面的微分几何》 §2-4 具体数值手算实战幕 (Manim CE 2D)
- Act4bTangentPlaneWorked2D:  （已由 s2_4_tangent_plane_gl.py 中的 Act4bTangentPlaneWorked3DGL 替代）抛物面 z=x²+y² 在 p=(1,2,5) 2D 旧版
- Act8bArchimedesWorked2D:    阿基米德投影在北纬 φ=60° 完整拆解：为何矩阵系数 1 反而把东西边拉长 2 倍（基底长度变化！）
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


class Act4bTangentPlaneWorked2D(Scene):
    """数-色-形强绑定：三种公式在 p=(1,2,5) 算出同一个切平面 2x+4y-z=5，并用曲线速度平行四边形对账！"""

    def construct(self):
        header = make_header(r"四（续）、代入实算：三路同算切平面 $2x+4y-z=5$")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"请出抛物面 $z=x^2+y^2$，这次取非对称点 $p=(1,2,5)$（让 $f_x=2\neq f_y=4$ 更好区分），三条路亲手算出同一个切平面！",
        )

        # ---- Left visual panel: Clean tangent-plane geometric schematic with exact vector decomposition ----
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.95, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(LEFT * 3.40 + UP * 0.04)
        lt = rich_zh(r"$p=(1,2,5)$ 处切平面与速度分解", font_size=16, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.28)

        # Express local basis inside the drawn tangent plane nicely in 2D screen coordinates
        po = l_box.get_center() + DOWN * 0.25 + LEFT * 0.34
        eu = np.array([1.48, 0.17, 0.0])     # visual direction of x_u = (1, 0, 2)
        ev = np.array([-0.64, 0.70, 0.0])    # visual direction of x_v = (0, 1, 4)
        en = np.array([-0.14, 1.66, 0.0])    # normal n = (2, 4, -1) pointing straight up-out of plane

        plane_poly = Polygon(
            po - 1.00 * eu - 1.22 * ev,
            po + 1.28 * eu - 1.22 * ev,
            po + 1.28 * eu + 1.22 * ev,
            po - 1.00 * eu + 1.22 * ev,
            fill_color=C_BLUE, fill_opacity=0.18, stroke_color=C_BLUE_LIGHT, stroke_width=2.0,
        )
        plane_lbl = MathTex(r"T_p(S):\, 2x+4y-z=5", font_size=13.5, color=C_BLUE_LIGHT).move_to(po + 0.90 * eu + 0.96 * ev)
        plane_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.82, buff=0.03)
        plane_lbl.set_z_index(12)

        # Subtle parabolic curve α(t) passing through p with tangent w = x_u - x_v
        ew = eu - ev
        crv_alpha = ParametricFunction(
            lambda t: po + t * ew + (t * t) * np.array([0.0, 0.42, 0.0]),
            t_range=[-0.82, 0.85, 0.03], color=C_GOLD, stroke_width=2.4, stroke_opacity=0.72,
        )
        alpha_lbl = MathTex(r"\alpha(t)", font_size=13.5, color=C_GOLD).next_to(po - 0.78 * ew + UP * 0.34, UP + LEFT, buff=0.07)
        alpha_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)
        alpha_lbl.set_z_index(12)

        p_dot = glowing_dot(po, color=C_GOLD, radius=0.075)
        p_lbl = MathTex(r"p(1,2,5)", font_size=14, color=C_GOLD).next_to(po, LEFT, buff=0.10).shift(DOWN * 0.14)
        p_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)

        # Red x_u = (1, 0, 2)
        arr_u = Arrow(po, po + eu, buff=0, color=C_RED, stroke_width=3.8, tip_length=0.14)
        lbl_u = MathTex(r"\mathbf{x}_u=(1,0,2)", font_size=14, color=C_RED).next_to(po + eu, RIGHT, buff=0.05).shift(UP * 0.12)
        lbl_u.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)

        # Green x_v = (0, 1, 4) and dashed -x_v = (0, -1, -4)
        arr_v = Arrow(po, po + ev, buff=0, color=C_GREEN, stroke_width=3.8, tip_length=0.14)
        lbl_v = MathTex(r"\mathbf{x}_v=(0,1,4)", font_size=14, color=C_GREEN).next_to(po + ev, LEFT, buff=0.05).shift(UP * 0.10)
        lbl_v.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)

        arr_mv = DashedLine(po + eu, po + eu - ev, color=C_GREEN, stroke_width=2.8, dash_length=0.08)
        arr_mv0 = DashedLine(po, po - ev, color=C_GREEN, stroke_width=2.2, dash_length=0.08)
        arr_u_sh = DashedLine(po - ev, po + eu - ev, color=C_RED, stroke_width=2.0, dash_length=0.08)
        lbl_mv = MathTex(r"-\mathbf{x}_v", font_size=13, color=C_GREEN).next_to(po + eu - 0.5 * ev, RIGHT, buff=0.09).shift(DOWN * 0.08)
        lbl_mv.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)
        lbl_mv.set_z_index(12)

        # Parallelogram fill & gold curve velocity α'(0) = 1·x_u - 1·x_v = (1, -1, -2)!
        para_w = Polygon(po, po + eu, po + ew, po - ev, fill_color=C_GOLD, fill_opacity=0.22, stroke_width=0)
        arr_w = Arrow(po, po + ew, buff=0, color=C_GOLD, stroke_width=4.0, tip_length=0.15)
        lbl_w = MathTex(r"\alpha'(0)=(1,-1,-2)", font_size=13, color=C_GOLD).next_to(po + ew, DOWN, buff=0.07)
        lbl_w.add_background_rectangle(color=C_PANEL_BG, opacity=0.90, buff=0.025)

        # Purple normal n = (2, 4, -1) + crisp right-angle symbol with α'(0) (dot = 0!)
        arr_n = Arrow(po, po + en, buff=0, color=C_PURPLE, stroke_width=4.0, tip_length=0.15)
        lbl_n = MathTex(r"\mathbf{n}=(2,4,-1)", font_size=14, color=C_PURPLE).next_to(po + en, UP, buff=0.05)
        lbl_n.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.025)

        # Right-angle marker between en and ew
        dn = en / np.linalg.norm(en) * 0.24
        dw = ew / np.linalg.norm(ew) * 0.24
        rt_ang = VGroup(
            Line(po + dn, po + dn + dw, color=C_PURPLE, stroke_width=2.2),
            Line(po + dw, po + dn + dw, color=C_PURPLE, stroke_width=2.2),
        )
        rt_lbl = MathTex(r"\mathbf{n}\cdot\alpha'=0", font_size=12, color=C_PURPLE).next_to(rt_ang, UP + RIGHT, buff=0.07)
        rt_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.92, buff=0.025)
        rt_lbl.set_z_index(14)

        l_foot = rich_zh(r"（同理，在老熟人点 $(1,1,2)$ 得 $2x+2y-z=2$）", font_size=12, color=C_MUTED).move_to(l_box.get_bottom() + UP * 0.24)

        # ---- Right calculation panel: 3 methods converge to 2x+4y-z=5 + curve check ----
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.32, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.24 + UP * 0.04)

        rt = rich_zh(r"抛物面 $z=x^2+y^2$，点 $p=(1,2,5)$", font_size=16, color=C_GOLD, weight="BOLD")

        m1 = VGroup(
            rich_zh(r"① 参数式（$\mathbf{x}(u,v)=(u,v,u^2+v^2)$）：", font_size=13, color=C_RED, weight="BOLD"),
            MathTex(r"\mathbf{x}_u=(1,0,2),\;\;\mathbf{x}_v=(0,1,4)\;\Rightarrow\;\mathbf{x}_u\wedge\mathbf{x}_v=(-2,-4,1)", font_size=15, color=WHITE),
            MathTex(r"-2(x-1)-4(y-2)+(z-5)=0 \;\Rightarrow\; 2x+4y-z=5", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        m2 = VGroup(
            rich_zh(r"② 图形式（$z-z_0 = f_x(x-x_0)+f_y(y-y_0)$）：", font_size=13, color=C_GREEN, weight="BOLD"),
            MathTex(r"f_x(1,2)=2,\;\;f_y(1,2)=4\;\Rightarrow\; z-5=2(x-1)+4(y-2)", font_size=15, color=WHITE),
            MathTex(r"\Longrightarrow\;\; 2x+4y-z=5", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        m3 = VGroup(
            rich_zh(r"③ 隐函数式（$F=x^2+y^2-z=0$）：", font_size=13, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\nabla F(1,2,5)=(2x,2y,-1)\big|_p=(2,\,4,\,-1)", font_size=16, color=C_PURPLE),
            MathTex(r"2(x-1)+4(y-2)-(z-5)=0 \;\Rightarrow\; 2x+4y-z=5", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        div = Line(LEFT * 2.8, RIGHT * 2.8, color=AXIS_COLOR, stroke_width=1.0)

        m4 = VGroup(
            rich_zh(r"④ 塞一条真实曲线 $\alpha(t)$ 对账：", font_size=13, color=C_GOLD, weight="BOLD"),
            MathTex(r"\alpha(t)=\bigl(1+t,\;2-t,\;(1+t)^2+(2-t)^2\bigr)=(1+t,\,2-t,\,5-2t+2t^2)", font_size=14, color=WHITE),
            MathTex(r"\alpha'(0)=(1,-1,-2) = 1\cdot\mathbf{x}_u + (-1)\cdot\mathbf{x}_v\;\checkmark", font_size=16, color=C_GOLD),
            MathTex(r"\mathbf{n}\cdot\alpha'(0) = 2(1)+4(-1)+(-1)(-2) = 2-4+2 = 0\;\checkmark", font_size=15, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r_in = VGroup(rt, m1, m2, m3, div, m4).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(r_in, 5.82)
        if r_in.height > 4.74:
            r_in.scale_to_fit_height(4.74)
        r_in.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.25, LEFT)

        # ---- Synchronized animation ----
        self.play(FadeIn(l_box, lt, plane_poly, plane_lbl, p_dot, p_lbl, l_foot), FadeIn(r_box, rt), run_time=0.95)
        self.play(FadeIn(arr_u, lbl_u, arr_v, lbl_v), FadeIn(m1, shift=UP * 0.05), run_time=1.0)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"参数式、图形式、隐函数式只是三种写法——代入 $p=(1,2,5)$ 后，紫箭法向 $(2,4,-1)$ 给出同一个平面 $2x+4y-z=5$！",
        )
        self.play(FadeIn(m2, shift=UP * 0.05), run_time=0.85)
        self.wait(0.8)
        self.play(FadeIn(arr_n, lbl_n), FadeIn(m3, shift=UP * 0.05), run_time=0.9)
        self.play(
            Indicate(m1[2], color=C_GOLD, scale_factor=1.03),
            Indicate(m2[2], color=C_GOLD, scale_factor=1.03),
            Indicate(m3[2], color=C_GOLD, scale_factor=1.03),
            run_time=0.75,
        )
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"再塞进曲线 $\alpha(t)$：左图红 $\mathbf{x}_u$ 与绿 $-\mathbf{x}_v$ 拼出金箭 $\alpha'(0)=(1,-1,-2)$，与紫法向点积 $2-4+2=0$！",
        )
        self.play(FadeIn(div), Create(crv_alpha), FadeIn(alpha_lbl, m4[0], m4[1], shift=UP * 0.04), run_time=0.95)
        self.play(FadeIn(para_w, arr_mv, arr_mv0, arr_u_sh, lbl_mv), FadeIn(arr_w, lbl_w, m4[2], shift=UP * 0.04), run_time=0.95)
        self.play(Create(rt_ang), FadeIn(rt_lbl, m4[3], shift=UP * 0.04), run_time=0.85)
        self.play(Indicate(m4[3], color=C_PURPLE, scale_factor=1.04), Indicate(rt_lbl, color=C_GOLD, scale_factor=1.18), run_time=0.7)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


class Act8bArchimedesWorked2D(Scene):
    """数-色-形强绑定：北纬 φ=60° 拆解阿基米德投影的“矩阵系数 1 vs 物理拉长 2 倍”！"""

    def construct(self):
        header = make_header(r"八（续）、代入实算：阿基米德投影（$\phi=60^\circ$）")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"刚才例 4 最容易卡壳的问题：雅可比矩阵第一项明明是 $1$，为什么东西方向反而拉长了 $2$ 倍？代入北纬 $\phi=60^\circ$ 一眼看穿！",
        )

        # ---- Left panel: Top side-view cross-section (φ=60°) + Bottom TRUE-TO-SCALE patch comparison! ----
        l_box = RoundedRectangle(
            corner_radius=0.16, width=6.12, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.6,
        ).move_to(LEFT * 3.32 + UP * 0.04)

        # Top mini cross-section: unit sphere + tangent cylinder at φ = 60° (cos 60° = 0.50, sin 60° ≈ 0.866)
        oc = l_box.get_top() + DOWN * 1.45 + LEFT * 0.10
        R = 0.88
        t_lbl = rich_zh(r"纵截面：北纬 $\phi=60^\circ$ 水平射到外切圆柱", font_size=14, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.25)
        sph_c = Circle(radius=R, color=C_BLUE_LIGHT, stroke_width=2.6).move_to(oc)
        cyl_l = Line(oc + np.array([-R, -R, 0]), oc + np.array([-R, R, 0]), color=C_PURPLE, stroke_width=2.4)
        cyl_r = Line(oc + np.array([R, -R, 0]), oc + np.array([R, R, 0]), color=C_PURPLE, stroke_width=2.4)
        eq_l = DashedLine(oc + LEFT * (R + 0.22), oc + RIGHT * (R + 0.22), color=AXIS_COLOR, stroke_width=1.2)
        z_ax = DashedLine(oc + DOWN * (R + 0.12), oc + UP * (R + 0.16), color=AXIS_COLOR, stroke_width=1.2)

        ph_rad = np.deg2rad(60.0)
        cp, sp = np.cos(ph_rad), np.sin(ph_rad)  # 0.5, 0.866
        p_sph = oc + R * np.array([cp, sp, 0.0])
        p_cyl = oc + R * np.array([1.0, sp, 0.0])
        p_axis = oc + R * np.array([0.0, sp, 0.0])

        rad_line = Line(oc, p_sph, color=C_GOLD, stroke_width=2.0)
        ang_arc = Arc(radius=0.28, start_angle=0.0, angle=ph_rad, arc_center=oc, color=C_GOLD, stroke_width=2.0)
        ang_txt = MathTex(r"60^\circ", font_size=12, color=C_GOLD).move_to(oc + np.array([0.36, 0.24, 0.0]))
        r_sph_seg = Line(p_axis, p_sph, color=C_BLUE_LIGHT, stroke_width=3.6)
        r_cyl_ray = Arrow(p_sph, p_cyl, buff=0, color=C_GOLD, stroke_width=3.0, tip_length=0.10)
        dp_s = Dot(p_sph, radius=0.055, color=C_GOLD)
        dp_c = Dot(p_cyl, radius=0.055, color=C_GREEN)
        lbl_r_s = MathTex(r"r=\tfrac{1}{2}", font_size=12, color=C_BLUE_LIGHT).next_to(r_sph_seg, DOWN, buff=0.07)
        lbl_r_s.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.02)
        lbl_r_c = MathTex(r"R=1", font_size=12, color=C_GREEN).next_to(p_cyl, RIGHT, buff=0.06)
        lbl_z = MathTex(r"z=\tfrac{\sqrt{3}}{2}", font_size=12, color=C_MUTED).next_to(oc + R * np.array([-1.0, sp, 0.0]), LEFT, buff=0.07)
        lbl_z.add_background_rectangle(color=C_PANEL_BG, opacity=0.88, buff=0.02)

        sep = DashedLine(l_box.get_left() + RIGHT * 0.28 + DOWN * 0.04, l_box.get_right() + LEFT * 0.28 + DOWN * 0.04, color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.55)

        # Bottom TRUE-TO-SCALE patch comparison! (1 math unit = 1.50 scene units for generous vertical breathing room!)
        u_vis = 1.50
        bt_lbl = rich_zh(r"按真实比例画出单位参数步（$\Delta\theta=1,\,\Delta\phi=1$）", font_size=13, color=C_GOLD, weight="BOLD").move_to(l_box.get_center() + DOWN * 0.25)

        # Sphere tangent patch: width = cos 60° = 0.50, height = 1.00 -> area = 0.50!
        sc_pos = l_box.get_center() + LEFT * 1.62 + DOWN * 1.54
        w_s, h_s = 0.50 * u_vis, 1.00 * u_vis
        rect_s = Polygon(
            sc_pos + np.array([-w_s / 2, -h_s / 2, 0]),
            sc_pos + np.array([+w_s / 2, -h_s / 2, 0]),
            sc_pos + np.array([+w_s / 2, +h_s / 2, 0]),
            sc_pos + np.array([-w_s / 2, +h_s / 2, 0]),
            fill_color=C_GOLD, fill_opacity=0.28, stroke_color=C_GOLD, stroke_width=1.5,
        )
        se_ew = Line(rect_s.get_vertices()[0], rect_s.get_vertices()[1], color=C_BLUE_LIGHT, stroke_width=4.5)
        se_ns = Line(rect_s.get_vertices()[0], rect_s.get_vertices()[3], color=C_GREEN, stroke_width=4.5)
        sl_ew = MathTex(r"0.50", font_size=14, color=C_BLUE_LIGHT).next_to(se_ew, DOWN, buff=0.06)
        sl_ns = MathTex(r"1.00", font_size=14, color=C_GREEN).next_to(se_ns, LEFT, buff=0.06)
        sl_ar = MathTex(r"0.50", font_size=15, color=C_GOLD).move_to(sc_pos)
        sl_hd = rich_zh(r"球面 $S^2$ 微元", font_size=13, color=C_GOLD).next_to(rect_s, UP, buff=0.08)

        # Cylinder image patch: width = 1.00 (×2!), height = 0.50 (×1/2!) -> area = 0.50!
        cc_pos = l_box.get_center() + RIGHT * 1.55 + DOWN * 1.54
        w_c, h_c = 1.00 * u_vis, 0.50 * u_vis
        rect_c = Polygon(
            cc_pos + np.array([-w_c / 2, -h_c / 2, 0]),
            cc_pos + np.array([+w_c / 2, -h_c / 2, 0]),
            cc_pos + np.array([+w_c / 2, +h_c / 2, 0]),
            cc_pos + np.array([-w_c / 2, +h_c / 2, 0]),
            fill_color=C_GREEN, fill_opacity=0.28, stroke_color=C_GREEN, stroke_width=1.5,
        )
        ce_ew = Line(rect_c.get_vertices()[0], rect_c.get_vertices()[1], color=C_BLUE_LIGHT, stroke_width=4.5)
        ce_ns = Line(rect_c.get_vertices()[0], rect_c.get_vertices()[3], color=C_GREEN, stroke_width=4.5)
        cl_ew = rich_zh(r"$1.00$（$\times 2$）", font_size=13, color=C_BLUE_LIGHT).next_to(ce_ew, DOWN, buff=0.06)
        cl_ns = rich_zh(r"$0.50$（$\times\tfrac{1}{2}$）", font_size=12, color=C_RED).next_to(ce_ns, LEFT, buff=0.05)
        cl_ar = MathTex(r"0.50", font_size=15, color=C_GREEN).move_to(cc_pos)
        cl_hd = rich_zh(r"圆柱 $C_0$ 像微元", font_size=13, color=C_GREEN).next_to(rect_c, UP, buff=0.08)

        mid_arr = Arrow(
            np.array([l_box.get_center()[0] - 0.62, sc_pos[1] + 0.56, 0.0]),
            np.array([l_box.get_center()[0] + 0.42, sc_pos[1] + 0.56, 0.0]),
            buff=0, color=C_PURPLE, stroke_width=3.0, tip_length=0.12,
        )
        mid_lbl = MathTex(r"d\varphi_p", font_size=15, color=C_PURPLE).next_to(mid_arr, UP, buff=0.04)

        # ---- Right calculation panel: explicit basis-norm change explanation! ----
        r_box = RoundedRectangle(
            corner_radius=0.16, width=6.18, height=5.14,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.30 + UP * 0.04)

        rt = rich_zh(r"完整拆解：矩阵系数 $\neq$ 物理拉伸比！", font_size=16, color=C_GOLD, weight="BOLD")
        r1 = VGroup(
            rich_zh(r"① 显式写出两张参数化（纬度 $\phi$）：", font_size=13, color=WHITE, weight="BOLD"),
            MathTex(r"\mathbf{x}_1(\theta,\phi)=(\cos\phi\cos\theta,\;\cos\phi\sin\theta,\;\sin\phi)", font_size=15, color=C_BLUE_LIGHT),
            MathTex(r"\mathbf{x}_2(\theta,z)=(\cos\theta,\;\sin\theta,\;z)", font_size=15, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r2 = VGroup(
            rich_zh(r"② 坐标表示 $\tilde{\varphi}(\theta,\phi)=(\theta,\sin\phi)$，代入 $\phi=60^\circ$：", font_size=13, color=WHITE, weight="BOLD"),
            MathTex(
                r"J_{\tilde{\varphi}}=\begin{pmatrix}1 & 0\\ 0 & \cos\phi\end{pmatrix}\Big|_{60^\circ}"
                r"=\begin{pmatrix}1 & 0\\ 0 & 1/2\end{pmatrix}",
                font_size=17, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r3 = VGroup(
            rich_zh(r"③ 青边（东西纬向）：矩阵系数 $=1$，但基底变长！", font_size=13, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"d\varphi_p(\mathbf{x}_{1,\theta}) = 1\cdot\mathbf{x}_{2,\theta},\quad \|\mathbf{x}_{1,\theta}\|=\cos 60^\circ=\tfrac{1}{2}\;\longrightarrow\;\|\mathbf{x}_{2,\theta}\|=1", font_size=14, color=WHITE),
            rich_zh(r"$\Longrightarrow$ 物理长度：$0.50 \to 1.00$（拉长 $\mathbf{\times 2}$ 倍！）", font_size=13, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r4 = VGroup(
            rich_zh(r"④ 绿边（南北经向）：基底等长（均为 $1$），系数 $=\tfrac{1}{2}$！", font_size=13, color=C_GREEN, weight="BOLD"),
            MathTex(r"d\varphi_p(\mathbf{x}_{1,\phi}) = \tfrac{1}{2}\cdot\mathbf{x}_{2,z},\quad \|\mathbf{x}_{1,\phi}\|=1,\;\|\mathbf{x}_{2,z}\|=1", font_size=14, color=WHITE),
            rich_zh(r"$\Longrightarrow$ 物理长度：$1.00 \to 0.50$（压短 $\mathbf{\times \tfrac{1}{2}}$ 倍！）", font_size=13, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r5 = VGroup(
            MathTex(r"\text{Area:}\quad 0.50\times 1.00 = 0.50 = 1.00\times 0.50\quad\bigl(2\times\tfrac{1}{2}=1\bigr)\;\checkmark", font_size=16, color=C_GOLD),
            rich_zh(r"附·例 3 验算：$g(p)=|p-(3,0,0)|^2$ 在 $S^2$ 上", font_size=12, color=C_MUTED),
            rich_zh(r"$p=(0,1,0),\,w=(1,0,0)\Rightarrow dg_p(w)=2\langle(-3,1,0),(1,0,0)\rangle=-6$", font_size=12, color=C_TEAL),
            rich_zh(r"最近点 $p=(1,0,0),\,w=(0,a,b)\Rightarrow dg_p(w)=2\langle(-2,0,0),(0,a,b)\rangle=0\;\checkmark$", font_size=12, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)

        r_in = VGroup(rt, r1, r2, r3, r4, r5).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        _fit_w(r_in, 5.70)
        if r_in.height > 4.74:
            r_in.scale_to_fit_height(4.74)
        r_in.move_to(r_box.get_center()).align_to(r_box.get_left() + RIGHT * 0.24, LEFT)

        # ---- Synchronized animation ----
        self.play(
            FadeIn(l_box, t_lbl, eq_l, z_ax, cyl_l, cyl_r), Create(sph_c),
            Create(rad_line), Create(ang_arc), FadeIn(ang_txt, r_sph_seg, r_cyl_ray, dp_s, dp_c, lbl_r_s, lbl_r_c, lbl_z),
            FadeIn(r_box, rt, r1),
            run_time=1.2,
        )
        self.wait(1.0)

        self.play(FadeIn(r2, shift=UP * 0.05), FadeIn(sep, bt_lbl, rect_s, se_ew, se_ns, sl_ew, sl_ns, sl_ar, sl_hd), run_time=1.0)
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"盯住青边！球面北纬 $60^\circ$ 纬圈半径只有 $\tfrac{1}{2}$，圆柱半径是 $1$——所以基底本身就拉长了 $2$ 倍（$0.50\to 1.00$）！",
        )
        self.play(Create(mid_arr), FadeIn(mid_lbl, rect_c, ce_ew, cl_ew, cl_hd, r3, shift=UP * 0.04), run_time=1.05)
        self.play(Indicate(se_ew, color=C_BLUE_LIGHT, scale_factor=1.18), Indicate(ce_ew, color=C_BLUE_LIGHT, scale_factor=1.12), run_time=0.7)
        self.wait(1.1)

        cap = _swap_caption(
            self, cap,
            r"再盯绿边！南北基底都是 $1$，矩阵里的 $\cos 60^\circ=\tfrac{1}{2}$ 把高度压成 $0.50$——两块矩形面积都是 $0.50$！",
        )
        self.play(FadeIn(ce_ns, cl_ns, cl_ar, r4, shift=UP * 0.04), run_time=1.0)
        self.play(Indicate(se_ns, color=C_GREEN, scale_factor=1.12), Indicate(ce_ns, color=C_RED, scale_factor=1.18), run_time=0.7)
        self.wait(1.0)

        self.play(FadeIn(r5, shift=UP * 0.05), Indicate(sl_ar, color=C_GOLD, scale_factor=1.25), Indicate(cl_ar, color=C_GREEN, scale_factor=1.25), run_time=0.95)
        self.wait(2.8)

        self.play(FadeOut(*self.mobjects), run_time=0.6)
