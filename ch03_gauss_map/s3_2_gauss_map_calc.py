r"""
do Carmo《曲线与曲面的微分几何》 §3-2 具体数值手算与 Dupin 标线幕 (Manim CE 2D)

包含 2 幕：
- Act9ParaboloidWorked2D:     【左图右算重磅手算幕】老熟人抛物面 z=x^2+y^2 在 p=(1,1,2) 全精确有理数手算：
                              W=3, N=(-2/3,-2/3,1/3), N_u=(-10,8,-4)/27, N_v=(8,-10,-4)/27,
                              主方向 e1=(1,-1,0)/√2 -> k1=2/3, e2=(1,1,4)/(3√2) -> k2=2/27,
                              K=4/81, H=10/27, 并用 Meusnier 定理独立验算 + 对比原点脐点 k1=k2=2！
- Act13AsymptoticAndDupin2D:  【推导 + 等比手算幕】二阶高度展开 d(s) = 1/2 II_p(v) s^2 + o(s^2) -> Dupin 标线
                              k1 x1^2 + k2 x2^2 = ±1，三联真实等比图（椭圆 4x1^2+x2^2=1 / 抛物 4x1^2=1 / 双曲 2x1^2-2x2^2=±1）
                              + 渐近方向与共轭方向总结！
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
    Ellipse,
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


def _fixed_w_card(
    inner: VGroup,
    width: float,
    border_color: str,
    pad_x: float = 0.22,
    pad_y: float = 0.11,
    fill_opacity: float = 0.88,
) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=fill_opacity,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.068, pad_y: float = 0.034) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.92,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 9: 【左图右算】老熟人抛物面 z = x^2 + y^2 在 p=(1,1,2) 全精确有理数手算
# ===========================================================================
class Act9ParaboloidWorked2D(Scene):
    def construct(self):
        header = make_header(r"九、手算实战：抛物面 $z=x^2+y^2$ 在 $p=(1,1,2)$")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"请回贯穿第 2 章的老熟人抛物面 $z=x^2+y^2$ 与点 $p=(1,1,2)$！今天全精确有理数算出 $N, dN_p, k_1, k_2, K, H$！",
        )

        # ---- PHASE 1: Meridian vertical cross-section (rho, z) showing EXACT N=(-2√2/3, 1/3), e2=(1, 2√2)/3, Meusnier angle! ----
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.95, height=5.15,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(LEFT * 3.38 + UP * 0.02)
        l_ttl = rich_zh(r"真实 1:1 经线截面（$\rho = \sqrt{x^2+y^2}$）与主方向", font_size=14.0, color=C_GOLD, weight="BOLD")
        l_ttl.move_to(l_box.get_top() + DOWN * 0.28)

        # True 1:1 isotropic scale: 1 unit = 1.04 scene units; plot rho in [-1.85, 1.85], z in [0, 3.25]
        sc = 0.92
        o_m = l_box.get_center() + DOWN * 1.82
        z_ax = Arrow(o_m + DOWN * 0.25, o_m + UP * 3.62, buff=0, color=AXIS_COLOR, stroke_width=1.5, tip_length=0.09)
        r_ax = Arrow(o_m + LEFT * 2.15, o_m + RIGHT * 2.18, buff=0, color=AXIS_COLOR, stroke_width=1.5, tip_length=0.09)
        lz = MathTex(r"z", font_size=15, color=C_MUTED).next_to(z_ax.get_end(), UP, buff=0.03)
        lr = MathTex(r"\rho", font_size=15, color=C_MUTED).next_to(r_ax.get_end(), RIGHT, buff=0.03)

        parab = ParametricFunction(
            lambda rho: o_m + sc * np.array([rho, rho * rho, 0.0]),
            t_range=[-1.78, 1.78],
            color=C_BLUE_LIGHT,
            stroke_width=3.6,
        )
        # Origin umbilical point p0=(0,0,0) with osculating circle R=1/2 (k1=k2=2!)
        dot_p0 = Dot(o_m, radius=0.075, color=C_TEAL)
        osc_p0 = Circle(radius=0.5 * sc, color=C_TEAL, stroke_width=1.8, stroke_opacity=0.75).move_to(o_m + UP * 0.5 * sc)
        lbl_p0 = _pill(MathTex(r"p_0:\,k_1=k_2=2", font_size=12.5, color=C_TEAL), C_TEAL).move_to(o_m + LEFT * 1.48 + UP * 0.22)

        # Exact point p = (1,1,2) -> rho = sqrt(2) ≈ 1.4142, z = 2.0
        s2 = float(np.sqrt(2.0))
        p_pt = o_m + sc * np.array([s2, 2.0, 0.0])
        lat_line = DashedLine(o_m + sc * np.array([-s2, 2.0, 0.0]), p_pt, color=C_RED, stroke_width=2.2, dash_length=0.07)
        lat_ctr = Dot(o_m + sc * np.array([0.0, 2.0, 0.0]), radius=0.06, color=C_RED)
        lbl_lat = MathTex(r"r=\sqrt{2},\;z=2", font_size=13, color=C_RED).move_to(o_m + sc * np.array([-0.82, 2.22, 0.0]))

        # Exact unit vectors in (rho, z) plane at rho = sqrt(2):
        # e2 (meridian unit tangent) = (1, 2√2) / 3 = (1/3, 2√2/3)
        # N (upward unit normal) = (-2√2, 1) / 3
        # n_lat (horizontal latitude principal normal) = (-1, 0)
        e2_vec = np.array([1.0 / 3.0, 2.0 * s2 / 3.0, 0.0])
        n_vec = np.array([-2.0 * s2 / 3.0, 1.0 / 3.0, 0.0])
        nlat_vec = np.array([-1.0, 0.0, 0.0])

        arr_e2 = Arrow(p_pt, p_pt + 1.22 * sc * e2_vec, buff=0, color=C_GREEN, stroke_width=3.8, tip_length=0.12)
        arr_N = Arrow(p_pt, p_pt + 1.22 * sc * n_vec, buff=0, color=C_PURPLE, stroke_width=4.0, tip_length=0.13)
        arr_nlat = Arrow(p_pt, p_pt + 1.22 * sc * nlat_vec, buff=0, color=C_RED, stroke_width=3.2, tip_length=0.11)
        # Angle theta between n_lat=(-1,0) and N=(-2√2/3, 1/3): cos(theta) = 2√2/3 ≈ 0.9428 (theta ≈ 19.47 deg)
        th_lat = float(np.arccos(2.0 * s2 / 3.0))
        ang_meus = Arc(radius=0.58 * sc, start_angle=np.pi - th_lat, angle=th_lat, arc_center=p_pt, color=C_GOLD, stroke_width=2.6)

        dot_p = glowing_dot(p_pt, color=C_GOLD, radius=0.078)
        lbl_p = _pill(MathTex(r"p=(1,1,2)", font_size=13.5, color=C_GOLD), C_GOLD).move_to(p_pt + RIGHT * 0.72 + DOWN * 0.25)
        lbl_e2 = _pill(MathTex(r"e_2\,(k_2=\tfrac{2}{27})", font_size=12.8, color=C_GREEN), C_GREEN).next_to(arr_e2.get_end(), UP + RIGHT, buff=0.03)
        lbl_N = _pill(MathTex(r"N=(-\tfrac{2}{3},-\tfrac{2}{3},\tfrac{1}{3})", font_size=12.0, color=C_PURPLE), C_PURPLE).move_to(arr_N.get_end() + LEFT * 0.20 + UP * 0.34)
        lbl_N[0].set_fill(opacity=1.0)
        lbl_N.set_z_index(10)
        lbl_nlat = MathTex(r"\mathbf{n}", font_size=15, color=C_RED).next_to(arr_nlat.get_end(), DOWN, buff=0.05)
        lbl_th = MathTex(r"\theta\approx 19.5^\circ", font_size=12.0, color=C_GOLD).move_to(p_pt + LEFT * 0.42 + UP * 0.48)
        e1_badge = _pill(rich_zh(r"$e_1 = \frac{1}{\sqrt{2}}(1,-1,0)$ 垂直穿出纸面（纬圆切向）", font_size=11.6, color=C_RED), C_RED)
        e1_badge.move_to(l_box.get_bottom() + UP * 0.26)

        # Right column: 4 crisp exact rational cards (no decimals except optional sanity check)
        rc1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 衔接 §2-2 / §2-5：$\mathbf{x}(u,v)=(u,v,u^2+v^2)$ 在 $(1,1)$", font_size=12.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"\mathbf{x}_u=(1,0,2),\;\; \mathbf{x}_v=(0,1,2),\;\; W=\sqrt{1+4u^2+4v^2}\Big|_{(1,1)}=\mathbf{3}", font_size=16.8, color=WHITE),
                MathTex(r"N(u,v)=\frac{(-2u,-2v,1)}{W} \implies N(1,1)=\left(-\tfrac{2}{3},\,-\tfrac{2}{3},\,\tfrac{1}{3}\right)", font_size=17.8, color=C_PURPLE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.38, border_color=C_PURPLE, pad_y=0.095,
        )
        rc2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 直接求偏导算 $dN_p$（用 $W_u=W_v=\frac{4}{3}$）：", font_size=12.8, color=C_GOLD, weight="BOLD"),
                MathTex(r"N_u = \tfrac{(-2,0,0)}{3} - \tfrac{(-2,-2,1)}{9}\cdot\tfrac{4}{3} = \mathbf{\tfrac{1}{27}(-10,\,8,\,-4)}", font_size=17.4, color=WHITE),
                MathTex(r"N_v = \mathbf{\tfrac{1}{27}(8,\,-10,\,-4)} \quad\Big(\text{check: }\langle N_u,\mathbf{x}_v\rangle = \tfrac{8-8}{27} = 0 = \langle N_v,\mathbf{x}_u\rangle\Big)", font_size=16.0, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.38, border_color=C_GOLD, pad_y=0.095,
        )
        rc3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 代入正交主方向 $\{e_1, e_2\}$（来自 §2-5 的菱形对角线！）：", font_size=12.8, color=C_GREEN, weight="BOLD"),
                MathTex(r"e_1=\tfrac{\mathbf{x}_u-\mathbf{x}_v}{\sqrt{2}}=\tfrac{(1,-1,0)}{\sqrt{2}}:\;\; dN_p(e_1)=\tfrac{(-18,18,0)}{27\sqrt{2}}=-\mathbf{\tfrac{2}{3}}\,e_1", font_size=16.6, color=C_RED),
                MathTex(r"e_2=\tfrac{\mathbf{x}_u+\mathbf{x}_v}{3\sqrt{2}}=\tfrac{(1,1,4)}{3\sqrt{2}}:\;\; dN_p(e_2)=\tfrac{(-2,-2,-8)}{81\sqrt{2}}=-\mathbf{\tfrac{2}{27}}\,e_2", font_size=16.6, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.38, border_color=C_GREEN, pad_y=0.095,
        )
        rc4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 主曲率、$K, H$ 与双重独立交叉验算！", font_size=12.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"k_1 = \tfrac{2}{3},\;\; k_2 = \tfrac{2}{27} \implies K = k_1k_2 = \mathbf{\tfrac{4}{81}},\;\; H = \tfrac{k_1+k_2}{2} = \mathbf{\tfrac{10}{27}}", font_size=17.4, color=C_GOLD),
                MathTex(r"\text{Meusnier: } \kappa_{\text{lat}}\cos\theta = \tfrac{1}{\sqrt{2}}\cdot\tfrac{2\sqrt{2}}{3} = \tfrac{2}{3}=k_1;\quad \tfrac{z''}{(1+z'^2)^{3/2}}=\tfrac{2}{27}=k_2\;\checkmark", font_size=15.0, color=C_TEAL),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.38, border_color=C_BLUE, pad_y=0.095,
        )
        r_stack = VGroup(rc1, rc2, rc3, rc4).arrange(DOWN, buff=0.115).move_to(RIGHT * 3.20 + UP * 0.02)

        self.play(
            FadeIn(l_box, l_ttl, z_ax, r_ax, lz, lr),
            Create(parab),
            FadeIn(dot_p0, osc_p0, lbl_p0),
            FadeIn(dot_p, lbl_p),
            run_time=0.80,
        )
        self.play(Create(arr_N), FadeIn(lbl_N), FadeIn(rc1, shift=LEFT * 0.10), run_time=0.68)
        self.wait(0.85)

        cap = _swap_caption(
            self,
            cap,
            r"按商的求导法则直接算出 $N_u, N_v$，顺手验证自伴性：$\langle N_u, \mathbf{x}_v\rangle = 0 = \langle N_v, \mathbf{x}_u\rangle$！",
        )
        self.play(FadeIn(rc2, shift=LEFT * 0.10), run_time=0.68)
        self.wait(0.95)

        cap = _swap_caption(
            self,
            cap,
            r"代入 §2-5 里菱形的两条正交对角线：$e_1$ 沿纬圆，$e_2$ 沿经线——恰好就是两个主方向！",
        )
        self.play(
            Create(lat_line), FadeIn(lat_ctr, lbl_lat, e1_badge),
            Create(arr_e2), FadeIn(lbl_e2),
            FadeIn(rc3, shift=LEFT * 0.10),
            run_time=0.85,
        )
        self.wait(1.0)

        cap = _swap_caption(
            self,
            cap,
            r"双重独立验算！纬圆 Meusnier 投影得 $k_1=\frac{2}{3}$，经线抛物线曲率得 $k_2=\frac{2}{27}$——比原点 $2$ 暴跌了 $27$ 倍（$W^{-3}$）！",
        )
        self.play(Create(arr_nlat), FadeIn(lbl_nlat), Create(ang_meus), FadeIn(lbl_th), FadeIn(rc4, shift=LEFT * 0.10), run_time=0.82)
        self.play(Indicate(rc4[1][1], color=C_GOLD, scale_factor=1.04), run_time=0.58)
        self.wait(2.2)

        self.play(
            FadeOut(VGroup(
                l_box, l_ttl, z_ax, r_ax, lz, lr, parab, dot_p0, osc_p0, lbl_p0,
                lat_line, lat_ctr, lbl_lat, arr_e2, arr_N, arr_nlat, ang_meus,
                dot_p, lbl_p, lbl_e2, lbl_N, lbl_nlat, lbl_th, e1_badge,
                r_stack, header, cap,
            )),
            run_time=0.45,
        )


# ===========================================================================
# Act 13: 渐近方向、共轭方向与 Dupin 标线（二阶高度展开 + 三联等比手算图）
# ===========================================================================
class Act13AsymptoticAndDupin2D(Scene):
    def construct(self):
        header = make_header(r"十三、渐近方向、共轭方向与 Dupin 标线")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"把曲面到切平面 $T_p(S)$ 的带号高度 $d(s)$ 做二阶泰勒展开，就能看见 $\mathrm{II}_p$ 的精确几何形状！",
        )

        # ---- Top strip: Height Taylor derivation -> Dupin indicatrix definition ----
        top_l = _fixed_w_card(
            VGroup(
                rich_zh(r"切平面高度的二阶泰勒展开（$\alpha(0)=p,\;\alpha'(0)=v$）", font_size=14.0, color=C_GOLD, weight="BOLD"),
                MathTex(r"d(s) = \langle \alpha(s) - p,\, N(p) \rangle = \tfrac{1}{2}\langle \alpha''(0), N(p)\rangle s^2 + o(s^2) = \mathbf{\tfrac{1}{2}\mathrm{II}_p(v)\,s^2} + o(s^2)", font_size=17.4, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=7.52, border_color=C_GOLD, pad_y=0.11,
        )
        top_r = _fixed_w_card(
            VGroup(
                rich_zh(r"Dupin 标线（令 $w = \frac{s\,v}{\sqrt{2\varepsilon}}$）", font_size=14.0, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"\mathrm{II}_p(w) = k_1 x_1^2 + k_2 x_2^2 = \pm 1", font_size=21.0, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=5.06, border_color=C_BLUE, pad_y=0.11,
        )
        mh = max(top_l[0].height, top_r[0].height)
        for c in (top_l, top_r):
            c[0].stretch_to_fit_height(mh)
            c[1].move_to(c[0].get_left() + RIGHT * (0.22 + c[1].width / 2.0))
        top_row = VGroup(top_l, top_r).arrange(RIGHT, buff=0.30).move_to(UP * 2.26)
        self.play(FadeIn(top_l, shift=DOWN * 0.10), FadeIn(top_r, shift=DOWN * 0.10), run_time=0.70)
        self.wait(0.95)

        # ---- Middle 3 true-to-scale Dupin indicatrix cards ----
        cap = _swap_caption(
            self,
            cap,
            r"用平行于 $T_p(S)$ 的平面 $z=\pm\varepsilon$ 切曲面再缩放 $\frac{1}{\sqrt{2\varepsilon}}$，三类非平点截出三种经典圆锥曲线！",
        )

        cw, ch = 4.08, 3.36
        sc_d = 0.88  # Shared 1:1 math scale across ALL 3 panels!

        # Card 1: Elliptic k1=4, k2=1 -> 4 x1^2 + x2^2 = 1 (semi-axes 1/2 along x1, 1 along x2!)
        b1 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_GREEN, stroke_width=1.6)
        t1 = rich_zh(r"① 椭圆点：$k_1=4,\; k_2=1$", font_size=14.6, color=C_GREEN, weight="BOLD").move_to(b1.get_top() + DOWN * 0.27)
        o1 = b1.get_center() + UP * 0.10
        ax1_x = Arrow(o1 + LEFT * 1.28, o1 + RIGHT * 1.32, buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.07)
        ax1_y = Arrow(o1 + DOWN * 1.05, o1 + UP * 1.12, buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.07)
        el1 = Ellipse(width=2.0 * 0.5 * sc_d, height=2.0 * 1.0 * sc_d, color=C_GREEN, stroke_width=3.2, fill_color=C_GREEN, fill_opacity=0.18).move_to(o1)
        seg_a = Line(o1, o1 + RIGHT * 0.5 * sc_d, color=C_RED, stroke_width=3.4)
        seg_b = Line(o1, o1 + UP * 1.0 * sc_d, color=C_GOLD, stroke_width=3.4)
        la1 = MathTex(r"\tfrac{1}{2}", font_size=14, color=C_RED).move_to(o1 + RIGHT * 0.68 + DOWN * 0.18)
        lb1 = MathTex(r"1", font_size=14, color=C_GOLD).move_to(o1 + LEFT * 0.20 + UP * 0.68)
        eq1 = VGroup(
            MathTex(r"4x_1^2 + x_2^2 = 1\;\;(\text{ellipse})", font_size=17.5, color=WHITE),
            rich_zh(r"半轴 $\frac{1}{\sqrt{k_i}}$：越弯越窄！· $0$ 条渐近方向", font_size=11.6, color=C_MUTED),
        ).arrange(DOWN, buff=0.05).move_to(b1.get_bottom() + UP * 0.42)
        d1 = VGroup(b1, t1, ax1_x, ax1_y, el1, seg_a, seg_b, la1, lb1, eq1)

        # Card 2: Parabolic k1=4, k2=0 -> 4 x1^2 = 1 -> x1 = ±1/2
        b2 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_BLUE_LIGHT, stroke_width=1.6)
        t2 = rich_zh(r"② 抛物点：$k_1=4,\; k_2=0$", font_size=14.6, color=C_BLUE_LIGHT, weight="BOLD").move_to(b2.get_top() + DOWN * 0.27)
        o2 = b2.get_center() + UP * 0.10
        ax2_x = Arrow(o2 + LEFT * 1.28, o2 + RIGHT * 1.32, buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.07)
        ax2_y = Arrow(o2 + DOWN * 1.05, o2 + UP * 1.12, buff=0, color=C_GOLD, stroke_width=2.6, tip_length=0.08)
        strip2 = Polygon(
            o2 + np.array([-0.5 * sc_d, -0.92, 0.0]),
            o2 + np.array([0.5 * sc_d, -0.92, 0.0]),
            o2 + np.array([0.5 * sc_d, 0.92, 0.0]),
            o2 + np.array([-0.5 * sc_d, 0.92, 0.0]),
            fill_color=C_BLUE_LIGHT, fill_opacity=0.14, stroke_width=0,
        )
        pl_l = Line(o2 + np.array([-0.5 * sc_d, -0.92, 0.0]), o2 + np.array([-0.5 * sc_d, 0.92, 0.0]), color=C_BLUE_LIGHT, stroke_width=3.2)
        pl_r = Line(o2 + np.array([0.5 * sc_d, -0.92, 0.0]), o2 + np.array([0.5 * sc_d, 0.92, 0.0]), color=C_BLUE_LIGHT, stroke_width=3.2)
        l2_r = MathTex(r"x_1=\tfrac{1}{2}", font_size=13, color=C_BLUE_LIGHT).move_to(o2 + RIGHT * 0.92 + UP * 0.56)
        l2_a = MathTex(r"k_n=0", font_size=12.5, color=C_GOLD).move_to(o2 + LEFT * 0.0 + UP * 1.02 + RIGHT * 0.36)
        eq2 = VGroup(
            MathTex(r"4x_1^2 = 1 \implies x_1 = \pm \tfrac{1}{2}", font_size=17.5, color=WHITE),
            rich_zh(r"平行双线 · $1$ 条渐近方向（母线 $x_2$）", font_size=11.6, color=C_MUTED),
        ).arrange(DOWN, buff=0.05).move_to(b2.get_bottom() + UP * 0.42)
        d2 = VGroup(b2, t2, strip2, ax2_x, ax2_y, pl_l, pl_r, l2_r, l2_a, eq2)

        # Card 3: Hyperbolic k1=2, k2=-2 (z=y^2-x^2) -> 2 x1^2 - 2 x2^2 = ±1 (a = 1/√2 ≈ 0.707)
        b3 = RoundedRectangle(corner_radius=0.14, width=cw, height=ch, fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=C_RED, stroke_width=1.6)
        t3 = rich_zh(r"③ 双曲点：$k_1=2,\; k_2=-2$", font_size=14.6, color=C_RED, weight="BOLD").move_to(b3.get_top() + DOWN * 0.27)
        o3 = b3.get_center() + UP * 0.10
        ax3_x = Arrow(o3 + LEFT * 1.28, o3 + RIGHT * 1.32, buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.07)
        ax3_y = Arrow(o3 + DOWN * 1.05, o3 + UP * 1.12, buff=0, color=AXIS_COLOR, stroke_width=1.3, tip_length=0.07)
        asym1 = DashedLine(o3 + np.array([-0.94, -0.94, 0.0]), o3 + np.array([0.94, 0.94, 0.0]), color=C_GOLD, stroke_width=2.3, dash_length=0.07)
        asym2 = DashedLine(o3 + np.array([-0.94, 0.94, 0.0]), o3 + np.array([0.94, -0.94, 0.0]), color=C_GOLD, stroke_width=2.3, dash_length=0.07)
        ah = 1.0 / np.sqrt(2.0) * sc_d * 0.80  # scaled slightly so branches clearly curve inside card
        t_lim = 0.96
        h_r = ParametricFunction(lambda t: o3 + np.array([ah * np.cosh(t), ah * np.sinh(t), 0.0]), t_range=[-t_lim, t_lim], color=C_RED, stroke_width=3.0)
        h_l = ParametricFunction(lambda t: o3 + np.array([-ah * np.cosh(t), ah * np.sinh(t), 0.0]), t_range=[-t_lim, t_lim], color=C_RED, stroke_width=3.0)
        h_u = ParametricFunction(lambda t: o3 + np.array([ah * np.sinh(t), ah * np.cosh(t), 0.0]), t_range=[-t_lim, t_lim], color=C_BLUE_LIGHT, stroke_width=3.0)
        h_d = ParametricFunction(lambda t: o3 + np.array([ah * np.sinh(t), -ah * np.cosh(t), 0.0]), t_range=[-t_lim, t_lim], color=C_BLUE_LIGHT, stroke_width=3.0)
        l3_p = MathTex(r"+1", font_size=12.5, color=C_RED).move_to(o3 + RIGHT * 1.04 + UP * 0.18)
        l3_m = MathTex(r"-1", font_size=12.5, color=C_BLUE_LIGHT).move_to(o3 + UP * 0.92 + RIGHT * 0.20)
        l3_as = MathTex(r"x_2=\pm x_1", font_size=11.5, color=C_GOLD).move_to(o3 + RIGHT * 1.28 + DOWN * 0.72)
        eq3 = VGroup(
            MathTex(r"2x_1^2 - 2x_2^2 = \pm 1", font_size=17.5, color=WHITE),
            rich_zh(r"共轭双曲线 · $2$ 条渐近线（$\tan\theta=\pm\sqrt{-k_1/k_2}$）", font_size=11.0, color=C_GOLD),
        ).arrange(DOWN, buff=0.05).move_to(b3.get_bottom() + UP * 0.42)
        d3 = VGroup(b3, t3, ax3_x, ax3_y, asym1, asym2, h_r, h_l, h_u, h_d, l3_p, l3_m, l3_as, eq3)

        mid_row = VGroup(d1, d2, d3).arrange(RIGHT, buff=0.32).move_to(DOWN * 0.22)

        # Bottom summary strip: Asymptotic vs Conjugate directions + Minimal surface H=0 teaser!
        bot_inner = rich_zh(
            r"渐近方向：$\mathrm{II}_p(v)=0$（正交 $\iff k_1=-k_2 \iff H=0$，极小曲面 §3-5！）   ·   共轭方向：$\langle dN_p(w_1), w_2\rangle = 0$（主方向既正交又共轭）",
            font_size=13.0,
            color=WHITE,
            math_color=C_PURPLE,
        )
        bot_card = _fixed_w_card(VGroup(bot_inner), width=12.88, border_color=C_PURPLE, pad_y=0.11)
        bot_card[1].move_to(bot_card[0].get_center())
        bot_card.move_to(DOWN * 2.38)

        self.play(FadeIn(d1, shift=UP * 0.14), run_time=0.62)
        self.wait(0.55)
        self.play(FadeIn(d2, shift=UP * 0.14), run_time=0.62)
        self.wait(0.55)
        cap = _swap_caption(
            self,
            cap,
            r"看双曲点：两支共轭双曲线的公共渐近线，正是法曲率 $k_n=0$ 的渐近方向！当 $k_1=-k_2$（$H=0$）时两渐近线垂直！",
        )
        self.play(FadeIn(d3, shift=UP * 0.14), run_time=0.68)
        self.play(Indicate(asym1, color=C_GOLD), Indicate(asym2, color=C_GOLD), run_time=0.60)
        self.play(FadeIn(bot_card, shift=UP * 0.10), run_time=0.52)
        self.wait(2.1)

        self.play(FadeOut(VGroup(top_row, mid_row, bot_card, header, cap)), run_time=0.45)
