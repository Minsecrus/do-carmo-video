r"""
do Carmo《曲线与曲面的微分几何》 §3-2 高斯映射的定义及其基本性质 — Part 2 (Manim CE 2D)
(The Definition of the Gauss Map and Its Fundamental Properties)

包含 4 幕：
- Act8PrincipalAndEuler:   谱定理 -> 主曲率/主方向 + Euler 公式逐行推导与动态联动（k1=3, k2=1, θ=60°）+ Olinde Rodrigues 判别法
- Act10GaussMeanAndPoints: 高斯曲率 K（定向无关）与平均曲率 H + (H, K) 抛物线判别图 + 四类点分类与猴鞍面预警
- Act12UmbilicTheorem:     脐点定义 + 全脐点连通曲面分类定理严格证明（法线汇交动画 + 非连通反例）
- Act15GaussMapOutro:      §3-2 全景知识图谱 + §3-3 预告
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
    DecimalNumber,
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


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.07, pad_y: float = 0.036) -> VGroup:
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
# Act 8: 谱定理 -> 主曲率/主方向 + Euler 公式动态联动 + Olinde Rodrigues 公式
# ===========================================================================
class Act8PrincipalAndEuler(Scene):
    def construct(self):
        header = make_header(r"八、主曲率、Euler 公式与 Rodrigues 判别法")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"因为 $-dN_p$ 在二维内积空间 $T_p(S)$ 上自伴，谱定理立刻送给我们一对正交规范特征基 $\{e_1, e_2\}$！",
        )

        # Left panel: top = unit circle in T_p(S) with rotating v(theta) and v_perp(theta+90); bottom = k_n(theta) wave!
        l_box = RoundedRectangle(
            corner_radius=0.16, width=6.05, height=5.15,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(LEFT * 3.34 + UP * 0.02)
        l_ttl = rich_zh(r"实时联动：$k_1 = 3,\; k_2 = 1$（正交方向和恒为 $4$！）", font_size=14.4, color=C_GOLD, weight="BOLD")
        l_ttl.move_to(l_box.get_top() + DOWN * 0.28)

        k1, k2 = 3.0, 1.0
        th_trk = ValueTracker(0.0)

        # Sub-diagram A: Unit circle on top half of l_box
        c_ctr = l_box.get_center() + LEFT * 1.72 + UP * 0.98
        rad_u = 0.86
        u_circ = Circle(radius=rad_u, color=C_BLUE, stroke_width=2.0, stroke_opacity=0.75).move_to(c_ctr)
        ax_e1 = Arrow(c_ctr + LEFT * 1.02, c_ctr + RIGHT * 1.10, buff=0, color=C_RED, stroke_width=2.2, tip_length=0.10)
        ax_e2 = Arrow(c_ctr + DOWN * 0.98, c_ctr + UP * 1.04, buff=0, color=C_GREEN, stroke_width=2.2, tip_length=0.10)
        le1 = MathTex(r"e_1\,(k_1=3)", font_size=13.0, color=C_RED).next_to(ax_e1.get_end(), DOWN, buff=0.07)
        le1.align_to(u_circ.get_right() + RIGHT * 0.10, LEFT)
        le2 = MathTex(r"e_2\,(k_2=1)", font_size=13.0, color=C_GREEN).next_to(ax_e2.get_end(), RIGHT, buff=0.06)

        v_arr = always_redraw(
            lambda: Arrow(
                c_ctr,
                c_ctr + rad_u * np.array([np.cos(th_trk.get_value()), np.sin(th_trk.get_value()), 0.0]),
                buff=0, color=C_GOLD, stroke_width=4.0, tip_length=0.12,
            )
        )
        vp_arr = always_redraw(
            lambda: Arrow(
                c_ctr,
                c_ctr + rad_u * np.array([-np.sin(th_trk.get_value()), np.cos(th_trk.get_value()), 0.0]),
                buff=0, color=C_PURPLE, stroke_width=3.2, tip_length=0.11,
            )
        )
        # Live -dN_p(v) = (k1 cos, k2 sin) scaled by 0.36 so it fits neatly
        an_arr = always_redraw(
            lambda: Arrow(
                c_ctr,
                c_ctr + 0.36 * np.array([k1 * np.cos(th_trk.get_value()), k2 * np.sin(th_trk.get_value()), 0.0]),
                buff=0, color=C_BLUE_LIGHT, stroke_width=2.8, tip_length=0.10,
            )
        )
        th_arc = always_redraw(
            lambda: Arc(
                radius=0.38, start_angle=0.0, angle=max(0.01, th_trk.get_value()),
                arc_center=c_ctr, color=C_GOLD, stroke_width=2.4,
            )
        )

        # Mini legend beside circle (right half of upper l_box)
        leg_grp = VGroup(
            rich_zh(r"$v(\theta)$：单位切向量", font_size=12.2, color=C_GOLD),
            rich_zh(r"$v_\perp(\theta+90^\circ)$：正交向量", font_size=12.2, color=C_PURPLE),
            rich_zh(r"$-dN_p(v)$：仅沿 $e_1,e_2$ 共线!", font_size=12.2, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w(leg_grp, 2.52)
        leg_grp.move_to(l_box.get_center() + RIGHT * 1.62 + UP * 0.98)

        # Sub-diagram B: k_n(theta) wave for theta in [0, pi]
        w_o = l_box.get_center() + LEFT * 2.25 + DOWN * 1.62
        wx_len = 4.68
        wy_sc = 0.44  # y from 0 to 3.4 -> 1.50 height
        w_xax = Arrow(w_o + LEFT * 0.1, w_o + RIGHT * (wx_len + 0.18), buff=0, color=AXIS_COLOR, stroke_width=1.6, tip_length=0.09)
        w_yax = Arrow(w_o + DOWN * 0.1, w_o + UP * (3.55 * wy_sc), buff=0, color=AXIS_COLOR, stroke_width=1.6, tip_length=0.09)
        y_ticks = VGroup()
        for val, col_t in ((1.0, C_GREEN), (2.0, C_TEAL), (3.0, C_RED)):
            yy = w_o + UP * val * wy_sc
            y_ticks.add(DashedLine(yy, yy + RIGHT * wx_len, color=col_t, stroke_width=1.0, stroke_opacity=0.45))
            y_ticks.add(MathTex(f"{int(val)}", font_size=13, color=col_t).next_to(yy, LEFT, buff=0.06))
        x_ticks = VGroup()
        for deg, lbl in ((0, r"0^\circ"), (60, r"60^\circ"), (90, r"90^\circ"), (150, r"150^\circ"), (180, r"180^\circ")):
            xx = w_o + RIGHT * (wx_len * deg / 180.0)
            x_ticks.add(Line(xx + DOWN * 0.05, xx + UP * 0.05, color=AXIS_COLOR, stroke_width=1.4))
            x_ticks.add(MathTex(lbl, font_size=11.5, color=C_MUTED).next_to(xx, DOWN, buff=0.06))

        def _wave_pt(rad: float) -> np.ndarray:
            rad_mod = rad % np.pi
            kv = k1 * np.cos(rad_mod) ** 2 + k2 * np.sin(rad_mod) ** 2
            return w_o + RIGHT * (wx_len * rad_mod / np.pi) + UP * (kv * wy_sc)

        wave_crv = ParametricFunction(_wave_pt, t_range=[0.0, np.pi - 0.001], color=C_BLUE_LIGHT, stroke_width=3.2)
        dot_w1 = always_redraw(lambda: Dot(_wave_pt(th_trk.get_value()), radius=0.08, color=C_GOLD))
        dot_w2 = always_redraw(lambda: Dot(_wave_pt(th_trk.get_value() + np.pi / 2.0), radius=0.08, color=C_PURPLE))
        lbl_wave_y = MathTex(r"k_n(\theta)", font_size=13.5, color=C_BLUE_LIGHT).next_to(w_yax.get_end(), LEFT, buff=0.08)
        lbl_H_line = MathTex(r"H=2", font_size=12, color=C_TEAL).next_to(w_o + RIGHT * wx_len + UP * 2.0 * wy_sc, RIGHT, buff=0.04)

        # Live numeric readout paired with explicit inputs! (Use 3-digit width reservation so ° never overlaps!)
        n_th = DecimalNumber(180, num_decimal_places=0, font_size=16.5, color=C_GOLD, unit=r"^\circ")
        n_k1 = DecimalNumber(3.00, num_decimal_places=2, font_size=16.5, color=C_GOLD)
        n_k2 = DecimalNumber(1.00, num_decimal_places=2, font_size=16.5, color=C_PURPLE)
        n_sum = DecimalNumber(4.00, num_decimal_places=2, font_size=16.5, color=C_TEAL)

        read_row = VGroup(
            MathTex(r"\theta=", font_size=16.5, color=C_GOLD), n_th, MathTex(r",\;\; k_n=", font_size=16.5, color=C_GOLD),
            n_k1, MathTex(r",\; k_n^\perp=", font_size=16.5, color=C_PURPLE), n_k2,
            MathTex(r",\; \text{sum}=", font_size=16.5, color=C_TEAL), n_sum,
        ).arrange(RIGHT, buff=0.04)
        _fit_w(read_row, 5.50)
        read_pill = _pill(read_row, C_GOLD, pad_x=0.14, pad_y=0.05).move_to(l_box.get_bottom() + UP * 0.28)
        n_th.set_value(0)
        n_th.add_updater(lambda d: d.set_value(np.degrees(th_trk.get_value())))
        n_k1.add_updater(lambda d: d.set_value(k1 * np.cos(th_trk.get_value()) ** 2 + k2 * np.sin(th_trk.get_value()) ** 2))
        n_k2.add_updater(lambda d: d.set_value(k1 * np.sin(th_trk.get_value()) ** 2 + k2 * np.cos(th_trk.get_value()) ** 2))
        n_sum.add_updater(lambda d: d.set_value(4.00))

        # Right column: Spectral theorem -> Euler proof -> θ=60° worked check -> Rodrigues
        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"定义 4 · 主曲率与主方向（由谱定理）", font_size=14.6, color=C_GOLD, weight="BOLD"),
                MathTex(r"dN_p(e_1) = -k_1 e_1,\quad dN_p(e_2) = -k_2 e_2 \quad (k_1 \ge k_2,\; e_1\perp e_2)", font_size=18.2, color=WHITE),
                rich_zh(r"$k_1, k_2$ 是单位圆上 $k_n(v)=\mathrm{II}_p(v)$ 的最大与最小值！", font_size=12.6, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.32, border_color=C_GOLD, pad_y=0.10,
        )
        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"Euler 公式（三行严格推导）", font_size=14.6, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"v = \cos\theta\, e_1 + \sin\theta\, e_2 \implies -dN_p(v) = k_1\cos\theta\,e_1 + k_2\sin\theta\,e_2", font_size=16.8, color=WHITE),
                MathTex(r"k_n(\theta) = \langle -dN_p(v),\, v\rangle = ", r"k_1\cos^2\theta", r" + ", r"k_2\sin^2\theta", font_size=20.0, color=C_BLUE_LIGHT).set_color_by_tex_to_color_map({r"k_1\cos^2\theta": C_RED, r"k_2\sin^2\theta": C_GREEN}),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.32, border_color=C_BLUE, pad_y=0.10,
        )
        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"手算验算：$k_1=3,\; k_2=1,\; \theta=60^\circ$（$\cos=\frac{1}{2},\;\sin=\frac{\sqrt{3}}{2}$）", font_size=13.0, color=C_GREEN, weight="BOLD"),
                MathTex(r"k_n(60^\circ) = 3\cdot\tfrac{1}{4} + 1\cdot\tfrac{3}{4} = \mathbf{\tfrac{3}{2} = 1.50}", font_size=19.0, color=C_GOLD),
                MathTex(r"k_n(150^\circ) = 3\cdot\tfrac{3}{4} + 1\cdot\tfrac{1}{4} = \mathbf{\tfrac{5}{2} = 2.50},\;\; \tfrac{3}{2}+\tfrac{5}{2}=4=k_1+k_2", font_size=17.4, color=C_PURPLE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.32, border_color=C_GREEN, pad_y=0.10,
        )
        c4 = _fixed_w_card(
            VGroup(
                rich_zh(r"定义 5 与 Olinde Rodrigues 公式（1815）", font_size=14.4, color=C_PURPLE, weight="BOLD"),
                rich_zh(r"正则连通曲线 $C$ 为曲率线（每点切线均为主方向），当且仅当：", font_size=12.6, color=WHITE),
                MathTex(r"N'(t) = \lambda(t)\,\alpha'(t) \qquad (\text{proof: } N'(t) = dN_{\alpha(t)}(\alpha'(t)))", font_size=18.2, color=C_PURPLE),
                rich_zh(r"此时 $-\lambda(t)$ 正是沿 $\alpha'(t)$ 的主曲率（例：旋转面的经线与纬圆）！", font_size=12.2, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.32, border_color=C_PURPLE, pad_y=0.10,
        )
        r_col = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.12).move_to(RIGHT * 3.22 + UP * 0.02)

        self.play(
            FadeIn(l_box, l_ttl, u_circ, ax_e1, ax_e2, le1, le2, leg_grp),
            FadeIn(w_xax, w_yax, y_ticks, x_ticks, lbl_wave_y, lbl_H_line),
            Create(wave_crv),
            FadeIn(v_arr, vp_arr, an_arr, th_arc, dot_w1, dot_w2, read_pill),
            FadeIn(c1, shift=LEFT * 0.10),
            run_time=0.88,
        )
        self.wait(0.65)
        cap = _swap_caption(
            self,
            cap,
            r"将任意单位向量 $v$ 按 $\{e_1, e_2\}$ 分解，立即推出 Euler 公式：$k_n(\theta)=k_1\cos^2\theta+k_2\sin^2\theta$！",
        )
        self.play(FadeIn(c2, shift=LEFT * 0.10), run_time=0.58)
        self.play(th_trk.animate.set_value(np.deg2rad(60.0)), run_time=1.45, rate_func=smooth)
        self.play(FadeIn(c3, shift=LEFT * 0.10), run_time=0.55)
        self.wait(1.1)

        cap = _swap_caption(
            self,
            cap,
            r"定格 $\theta=60^\circ$：$k_n=1.50$、正交 $k_n^\perp=2.50$，两者之和恒为 $k_1+k_2=4$！注意仅当 $\theta=0^\circ,90^\circ$ 时 $-dN_p(v)\parallel v$！",
        )
        self.play(th_trk.animate.set_value(np.deg2rad(90.0)), run_time=0.95, rate_func=smooth)
        self.wait(0.45)
        self.play(th_trk.animate.set_value(np.deg2rad(60.0)), run_time=0.75, rate_func=smooth)
        self.play(FadeIn(c4, shift=LEFT * 0.10), run_time=0.58)
        self.play(Indicate(c4[1][2], color=C_GOLD, scale_factor=1.04), run_time=0.55)
        self.wait(1.85)

        for m in (v_arr, vp_arr, an_arr, th_arc, dot_w1, dot_w2, n_th, n_k1, n_k2, n_sum):
            m.clear_updaters()
        self.play(
            FadeOut(VGroup(
                l_box, l_ttl, u_circ, ax_e1, ax_e2, le1, le2, leg_grp,
                w_xax, w_yax, y_ticks, x_ticks, lbl_wave_y, lbl_H_line, wave_crv,
                v_arr, vp_arr, an_arr, th_arc, dot_w1, dot_w2, read_pill,
                r_col, header, cap,
            )),
            run_time=0.45,
        )


# ===========================================================================
# Act 10: 高斯曲率 K、平均曲率 H 与曲面点的四类分类（含 (H,K) 判别图）
# ===========================================================================
class Act10GaussMeanAndPoints(Scene):
    def construct(self):
        header = make_header(r"十、高斯曲率 $K$、平均曲率 $H$ 与四类点")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"主曲率的乘积与平均定义了微分几何最核心的两个不变量：高斯曲率 $K$ 与平均曲率 $H$！",
        )

        # ---- Top two definition cards: K (orientation-independent!) and H (flips sign!) ----
        k_card = _fixed_w_card(
            VGroup(
                rich_zh(r"高斯曲率 $K$（Gaussian Curvature）", font_size=15.8, color=C_GOLD, weight="BOLD"),
                MathTex(r"K = \det(dN_p) = \det(-dN_p) = k_1 k_2", font_size=23.5, color=C_GOLD),
                rich_zh(r"二维空间 $(-1)^2=+1 \implies$ $K$ 与定向 $N\mapsto -N$ 无关！", font_size=13.0, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.075),
            width=6.26, border_color=C_GOLD, pad_y=0.12,
        )
        h_card = _fixed_w_card(
            VGroup(
                rich_zh(r"平均曲率 $H$（Mean Curvature）", font_size=15.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"H = -\tfrac{1}{2}\operatorname{tr}(dN_p) = \tfrac{1}{2}(k_1 + k_2)", font_size=23.5, color=C_BLUE_LIGHT),
                rich_zh(r"反转定向 $N\mapsto -N \implies H \mapsto -H$（符号翻转；$|H|$ 不变）", font_size=13.0, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.075),
            width=6.26, border_color=C_BLUE, pad_y=0.12,
        )
        mh = max(k_card[0].height, h_card[0].height)
        for c in (k_card, h_card):
            c[0].stretch_to_fit_height(mh)
            c[1].move_to(c[0].get_left() + RIGHT * (0.24 + c[1].width / 2.0))
        top_row = VGroup(k_card, h_card).arrange(RIGHT, buff=0.34).move_to(UP * 2.15)
        self.play(FadeIn(k_card, shift=DOWN * 0.10), FadeIn(h_card, shift=DOWN * 0.10), run_time=0.68)
        self.wait(0.85)

        # ---- Bottom left: (H, K) phase diagram with parabola K = H^2! ----
        cap = _swap_caption(
            self,
            cap,
            r"由于 $k_1, k_2$ 是二次方程 $k^2 - 2Hk + K = 0$ 的实根，恒有 $H^2 \ge K$，等号恰对应脐点！",
        )
        hk_box = RoundedRectangle(
            corner_radius=0.15, width=4.68, height=3.86,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_TEAL, stroke_width=1.55,
        ).move_to(LEFT * 4.10 + DOWN * 0.88)
        hk_ttl = rich_zh(r"$(H, K)$ 相平面（$k = H \pm \sqrt{H^2-K}$）", font_size=13.4, color=C_TEAL, weight="BOLD")
        hk_ttl.move_to(hk_box.get_top() + DOWN * 0.24)

        ho = hk_box.get_center() + DOWN * 0.25
        h_sc, k_sc = 0.90, 0.44  # H in [-2, 2], K in [-2.6, 3.2]
        h_ax = Arrow(ho + LEFT * 2.02, ho + RIGHT * 2.08, buff=0, color=C_BLUE_LIGHT, stroke_width=2.4, tip_length=0.09)
        k_ax = Arrow(ho + DOWN * 1.18, ho + UP * 1.56, buff=0, color=AXIS_COLOR, stroke_width=1.6, tip_length=0.09)
        lh_ax = MathTex(r"H", font_size=16, color=C_BLUE_LIGHT).next_to(h_ax.get_end(), RIGHT, buff=0.03)
        lk_ax = MathTex(r"K", font_size=16, color=C_GOLD).next_to(k_ax.get_end(), UP, buff=0.03)

        # Forbidden region K > H^2
        forb_pts = [ho + np.array([h * h_sc, (h * h) * k_sc, 0.0]) for h in np.linspace(-1.75, 1.75, 45)]
        forb_poly = Polygon(*forb_pts, fill_color="#334155", fill_opacity=0.55, stroke_width=0)
        # Elliptic region 0 < K <= H^2 (left and right wings)
        ell_r = Polygon(
            *[ho + np.array([h * h_sc, (h * h) * k_sc, 0.0]) for h in np.linspace(0, 1.75, 25)],
            ho + np.array([1.75 * h_sc, 0.0, 0.0]),
            fill_color=C_GREEN, fill_opacity=0.22, stroke_width=0,
        )
        ell_l = Polygon(
            *[ho + np.array([h * h_sc, (h * h) * k_sc, 0.0]) for h in np.linspace(-1.75, 0, 25)],
            ho + np.array([-1.75 * h_sc, 0.0, 0.0]),
            fill_color=C_GREEN, fill_opacity=0.22, stroke_width=0,
        )
        # Hyperbolic region K < 0
        hyp_poly = Polygon(
            ho + np.array([-1.85 * h_sc, 0.0, 0.0]),
            ho + np.array([1.85 * h_sc, 0.0, 0.0]),
            ho + np.array([1.85 * h_sc, -1.08, 0.0]),
            ho + np.array([-1.85 * h_sc, -1.08, 0.0]),
            fill_color=C_RED, fill_opacity=0.18, stroke_width=0,
        )
        para_crv = ParametricFunction(
            lambda h: ho + np.array([h * h_sc, (h * h) * k_sc, 0.0]),
            t_range=[-1.75, 1.75],
            color=C_GOLD,
            stroke_width=2.8,
        )
        # Minimal surface line H=0, K<0
        min_line = Line(ho, ho + DOWN * 1.08, color=C_PURPLE, stroke_width=3.2)
        orig_dot = Dot(ho, radius=0.075, color=WHITE)

        txt_forb = _pill(rich_zh(r"禁区 $K>H^2$", font_size=11.0, color=C_MUTED), border_color="#334155", pad_x=0.06, pad_y=0.025).move_to(ho + UP * 1.02)
        txt_umb = MathTex(r"K=H^2", font_size=12, color=C_GOLD).move_to(ho + RIGHT * 0.90 + UP * 1.24)
        txt_ell = rich_zh(r"椭圆 $K>0$", font_size=9.4, color=C_GREEN)
        _fit_w(txt_ell, 0.84)
        txt_ell.move_to(ho + RIGHT * 1.13 + UP * 0.17)
        txt_par = rich_zh(r"抛物 $K=0$", font_size=10.5, color=C_BLUE_LIGHT).move_to(ho + LEFT * 1.28 + DOWN * 0.20)
        txt_hyp = rich_zh(r"双曲 $K<0$", font_size=11.5, color=C_RED).move_to(ho + RIGHT * 1.15 + DOWN * 0.68)
        txt_min = rich_zh(r"极小 $H=0$", font_size=10.5, color=C_PURPLE).move_to(ho + LEFT * 0.62 + DOWN * 0.78)
        hk_foot = rich_zh(r"原点 $(0,0)$ 为平点（$dN_p=0$）", font_size=11.4, color=WHITE).move_to(hk_box.get_bottom() + UP * 0.22)

        # ---- Bottom right: 2x2 grid of the 4 point types ----
        grid_specs = [
            ("1. 椭圆点 (Elliptic)", r"K > 0\;(\text{same sign})", r"局部完全位于 $T_p(S)$ 同侧" + "\n例：球面、抛物面、环面外侧", C_GREEN),
            ("2. 双曲点 (Hyperbolic)", r"K < 0\;(\text{opp. signs})", r"局部像马鞍穿过 $T_p(S)$" + "\n例：$z=y^2-x^2$、环面内侧", C_RED),
            ("3. 抛物点 (Parabolic)", r"K = 0,\;\; dN_p \neq 0", r"恰有一个主曲率为 $0$" + "\n例：圆柱、圆锥、环面顶圆", C_BLUE_LIGHT),
            ("4. 平点 (Planar)", r"dN_p = 0\;(k_1=k_2=0)", r"所有法曲率为 $0$，未必平坦！" + "\n反例：猴鞍面 $z=x^3-3xy^2$", C_PURPLE),
        ]
        tw, th_c = 3.84, 1.82
        p_cards = VGroup()
        for t_s, eq_s, b_s, col in grid_specs:
            inn = VGroup(
                zh(t_s, font_size=14.6, color=col, weight="BOLD"),
                MathTex(eq_s, font_size=18.5, color=WHITE),
                rich_zh(b_s, font_size=12.4, color=C_MUTED, aligned_edge=LEFT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.075)
            _fit_w(inn, tw - 0.36)
            bx = RoundedRectangle(
                corner_radius=0.14, width=tw, height=th_c,
                fill_color=C_PANEL_BG, fill_opacity=0.90, stroke_color=col, stroke_width=1.55,
            )
            inn.move_to(bx.get_left() + RIGHT * (0.18 + inn.width / 2.0))
            p_cards.add(VGroup(bx, inn))
        p_grid = VGroup(
            VGroup(p_cards[0], p_cards[1]).arrange(RIGHT, buff=0.22),
            VGroup(p_cards[2], p_cards[3]).arrange(RIGHT, buff=0.22),
        ).arrange(DOWN, buff=0.22).move_to(RIGHT * 2.48 + DOWN * 0.88)

        self.play(
            FadeIn(hk_box, hk_ttl, forb_poly, ell_l, ell_r, hyp_poly),
            Create(h_ax), Create(k_ax), FadeIn(lh_ax, lk_ax),
            Create(para_crv), Create(min_line), FadeIn(orig_dot),
            FadeIn(txt_forb, txt_umb, txt_ell, txt_par, txt_hyp, txt_min, hk_foot),
            run_time=0.95,
        )
        cap = _swap_caption(
            self,
            cap,
            r"按 $\det(dN_p)=K$ 与 $dN_p$ 是否为零，曲面上的每一点严格落入这四类之一！",
        )
        for i in range(4):
            self.play(FadeIn(p_cards[i], shift=UP * 0.12), run_time=0.45)

        cap = _swap_caption(
            self,
            cap,
            r"特别警惕第 4 类平点：猴鞍面 $z=x^3-3xy^2$ 在原点 $dN_0=0$，却有三条脊三条谷穿过切平面！下一幕 3D 亲眼看！",
        )
        self.play(Indicate(p_cards[3][0], color=C_GOLD, scale_factor=1.03), run_time=0.60)
        self.wait(1.9)

        self.play(
            FadeOut(VGroup(
                top_row, hk_box, hk_ttl, forb_poly, ell_l, ell_r, hyp_poly,
                h_ax, k_ax, lh_ax, lk_ax, para_crv, min_line, orig_dot,
                txt_forb, txt_umb, txt_ell, txt_par, txt_hyp, txt_min, hk_foot,
                p_grid, header, cap,
            )),
            run_time=0.45,
        )


# ===========================================================================
# Act 12: 脐点与全脐点曲面分类定理（严格完整证明 + 法线汇交动画 + 反例）
# ===========================================================================
class Act12UmbilicTheorem(Scene):
    def construct(self):
        header = make_header(r"十二、全脐点曲面分类定理（严格证明）")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"若一点处 $k_1=k_2=k$（所有方向都是主方向），称为脐点。如果整张连通曲面处处都是脐点呢？",
        )

        # Left panel: animated visual of Case 1 (parallel normals -> plane) & Case 2 (concurrent normals -> sphere) + disconnected counterexample!
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.65, height=5.15,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(LEFT * 3.52 + UP * 0.02)
        l_ttl = rich_zh(r"几何直觉：法线要么全部平行，要么汇交一点！", font_size=14.0, color=C_GOLD, weight="BOLD")
        l_ttl.move_to(l_box.get_top() + DOWN * 0.28)

        # Sub-box A: lambda = 0 -> Plane
        pa_ctr = l_box.get_center() + LEFT * 1.38 + UP * 0.72
        plane_seg = Line(pa_ctr + LEFT * 1.05 + DOWN * 0.45, pa_ctr + RIGHT * 1.05 + DOWN * 0.45, color=C_BLUE_LIGHT, stroke_width=3.8)
        pa_arrs = VGroup(*[
            Arrow(plane_seg.point_from_proportion(t), plane_seg.point_from_proportion(t) + UP * 1.05, buff=0, color=C_GREEN, stroke_width=2.6, tip_length=0.09)
            for t in (0.12, 0.37, 0.63, 0.88)
        ])
        pa_lbl = VGroup(
            MathTex(r"\lambda = 0 \implies N \equiv N_0", font_size=15, color=C_BLUE_LIGHT),
            rich_zh(r"落在一张平面内", font_size=12.5, color=C_MUTED),
        ).arrange(DOWN, buff=0.04).next_to(plane_seg, DOWN, buff=0.14)

        # Sub-box B: lambda != 0 -> Sphere, all normals meet at p_0 = x - (1/lambda) N!
        sp_p0 = l_box.get_center() + RIGHT * 1.36 + UP * 0.08
        sp_r = 1.25
        sp_arc = Arc(radius=sp_r, start_angle=np.deg2rad(32), angle=np.deg2rad(116), arc_center=sp_p0, color=C_GOLD, stroke_width=4.0)
        sp_rays = VGroup()
        sp_dots = VGroup()
        for deg in (42, 66, 90, 114, 138):
            ang = np.deg2rad(deg)
            q = sp_p0 + sp_r * np.array([np.cos(ang), np.sin(ang), 0.0])
            sp_dots.add(Dot(q, radius=0.055, color=C_BLUE_LIGHT))
            sp_rays.add(Arrow(q, sp_p0, buff=0.06, color=C_GREEN, stroke_width=2.3, tip_length=0.085))
        p0_glow = glowing_dot(sp_p0, color=C_RED, radius=0.075)
        p0_lbl = _pill(MathTex(r"p_0 = \mathbf{x} - \tfrac{1}{\lambda} N", font_size=14, color=C_RED), C_RED).next_to(sp_p0, DOWN, buff=0.14)
        sp_lbl = MathTex(r"\lambda \neq 0 \implies R = \tfrac{1}{|\lambda|}", font_size=14.5, color=C_GOLD).move_to(sp_p0 + UP * 1.56)

        # Bottom sub-strip: Disconnected counterexample (plane U sphere!)
        sep_l = DashedLine(l_box.get_left() + RIGHT * 0.25 + DOWN * 0.92, l_box.get_right() + LEFT * 0.25 + DOWN * 0.92, color=C_PANEL_BORDER, stroke_width=1.4)
        cx_ttl = rich_zh(r"反例：缺“连通性”结论失效！", font_size=13.0, color=C_RED, weight="BOLD").move_to(l_box.get_center() + DOWN * 1.18)
        cx_pl = Line(l_box.get_center() + LEFT * 2.10 + DOWN * 1.72, l_box.get_center() + LEFT * 0.45 + DOWN * 1.72, color=C_BLUE_LIGHT, stroke_width=3.2)
        cx_cup = MathTex(r"\sqcup", font_size=24, color=C_RED).move_to(l_box.get_center() + DOWN * 1.72)
        cx_sp = Circle(radius=0.31, color=C_GOLD, stroke_width=3.0, fill_color=C_GOLD, fill_opacity=0.12).move_to(l_box.get_center() + RIGHT * 1.26 + DOWN * 1.72)
        cx_note = rich_zh(r"平面($\lambda=0$) $\sqcup$ 球面($\lambda=1$)：每点都是脐点，却不共面也不共球！", font_size=11.4, color=C_MUTED)
        _fit_w(cx_note, 5.15)
        cx_note.move_to(l_box.get_bottom() + UP * 0.22)

        # Right column: Complete rigorous proof
        th_card = _fixed_w_card(
            VGroup(
                rich_zh(r"定理（全脐点曲面分类）", font_size=15.0, color=C_GOLD, weight="BOLD"),
                rich_zh(r"若连通正则曲面 $S$ 的每一点均为脐点，则 $S$ 必包含于某球面或某平面内。", font_size=13.4, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_GOLD, pad_y=0.10,
        )
        s1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 局部脐点条件：在任一连通坐标邻域 $\mathbf{x}(U)$ 上，$dN_p = \lambda(p)\,\mathrm{id}$：", font_size=12.8, color=C_BLUE_LIGHT),
                MathTex(r"N_u = \lambda \mathbf{x}_u, \qquad N_v = \lambda \mathbf{x}_v \qquad \left(\lambda = \tfrac{\langle N_u,\mathbf{x}_u\rangle}{E} \in C^\infty\right)", font_size=18.2, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            width=6.62, border_color=C_BLUE, pad_y=0.085,
        )
        s2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 分别对 $v, u$ 求偏导并相减（利用 $N_{uv}=N_{vu}$ 与 $\mathbf{x}_{uv}=\mathbf{x}_{vu}$！）：", font_size=12.8, color=C_GREEN),
                MathTex(r"N_{uv} = \lambda_v \mathbf{x}_u + \lambda \mathbf{x}_{uv}, \qquad N_{vu} = \lambda_u \mathbf{x}_v + \lambda \mathbf{x}_{vu}", font_size=17.8, color=WHITE),
                MathTex(r"\implies \lambda_v \mathbf{x}_u - \lambda_u \mathbf{x}_v = \mathbf{0} \;\xrightarrow{\;\mathbf{x}_u,\mathbf{x}_v\text{ indep.}\;}\; \lambda_u = \lambda_v = 0 \implies \lambda \equiv \text{const}!", font_size=16.5, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
            width=6.62, border_color=C_GREEN, pad_y=0.085,
        )
        s3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 分两种情形求积分：", font_size=12.8, color=C_GOLD, weight="BOLD"),
                MathTex(r"\bullet\;\lambda = 0:\; N \equiv N_0 \implies \langle \mathbf{x}, N_0\rangle_u = \langle \mathbf{x}, N_0\rangle_v = 0 \implies \langle \mathbf{x}, N_0\rangle = c\;\text{(plane)}", font_size=15.6, color=C_BLUE_LIGHT),
                MathTex(r"\bullet\;\lambda \neq 0:\; y := \mathbf{x} - \tfrac{1}{\lambda} N \implies y_u = y_v = \mathbf{0} \implies \|\mathbf{x} - p_0\|^2 = \tfrac{1}{\lambda^2}\;\text{(sphere)}", font_size=15.5, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            width=6.62, border_color=C_GOLD, pad_y=0.085,
        )
        s4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 由连通性拼成整体：相邻坐标片在非空交集上共享相同的常数 $\lambda$，", font_size=12.6, color=C_PURPLE),
                rich_zh(r"从而确定同一平面（或同一球心 $p_0$ 与半径 $1/|\lambda|$），故整张 $S$ 落入唯一平面或球面！ $\square$", font_size=12.6, color=C_PURPLE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            width=6.62, border_color=C_PURPLE, pad_y=0.095,
        )
        r_col = VGroup(th_card, s1, s2, s3, s4).arrange(DOWN, buff=0.115).move_to(RIGHT * 3.12 + UP * 0.02)

        self.play(FadeIn(l_box, l_ttl), FadeIn(th_card, shift=DOWN * 0.10), run_time=0.60)
        self.play(FadeIn(s1, shift=LEFT * 0.10), run_time=0.55)
        cap = _swap_caption(
            self,
            cap,
            r"核心神来之笔：对 $N_u=\lambda\mathbf{x}_u$ 与 $N_v=\lambda\mathbf{x}_v$ 交叉求导相减，混合偏导对消，立刻迫使 $\lambda$ 为常数！",
        )
        self.play(FadeIn(s2, shift=LEFT * 0.10), run_time=0.65)
        self.play(Indicate(s2[1][2], color=C_GOLD, scale_factor=1.03), run_time=0.55)

        cap = _swap_caption(
            self,
            cap,
            r"当 $\lambda=0$，法线全部平行（平面）；当 $\lambda\neq 0$，构造 $y=\mathbf{x}-\frac{1}{\lambda}N$ 导数为零——所有法线精准汇交于球心 $p_0$！",
        )
        self.play(Create(plane_seg), Create(pa_arrs), FadeIn(pa_lbl), run_time=0.65)
        self.play(Create(sp_arc), FadeIn(sp_dots, sp_lbl), run_time=0.50)
        self.play(Create(sp_rays), FadeIn(p0_glow, p0_lbl), FadeIn(s3, shift=LEFT * 0.10), run_time=0.80)
        self.wait(0.95)

        cap = _swap_caption(
            self,
            cap,
            r"最后用连通性沿重叠坐标片粘合为整体！左下角提醒：若不连通，平面并上球面就是反例！",
        )
        self.play(Create(sep_l), FadeIn(cx_ttl, cx_pl, cx_cup, cx_sp, cx_note), FadeIn(s4, shift=LEFT * 0.10), run_time=0.70)
        self.wait(2.0)

        self.play(
            FadeOut(VGroup(
                l_box, l_ttl, plane_seg, pa_arrs, pa_lbl, sp_arc, sp_dots, sp_rays,
                p0_glow, p0_lbl, sp_lbl, sep_l, cx_ttl, cx_pl, cx_cup, cx_sp, cx_note,
                r_col, header, cap,
            )),
            run_time=0.45,
        )


# ===========================================================================
# Act 15: §3-2 全景知识图谱与 §3-3 预告
# ===========================================================================
class Act15GaussMapOutro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.40},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.1, "stroke_opacity": 0.40},
        )
        header = make_header(r"十五、§3-2 全景总结与 §3-3 预告")
        self.play(FadeIn(plane, header), run_time=0.42)

        cap = _swap_caption(
            self,
            None,
            r"一图收束 §3-2：所有曲率概念，全都从同一个核心映射——高斯映射 $N: S \to S^2$ 自然长出！",
        )

        # Chain of 5 sleek nodes in 2 clean rows
        def _node(tag: str, eq: str, sub: str, col: str, w: float = 3.62, h: float = 1.62) -> VGroup:
            inn = VGroup(
                rich_zh(tag, font_size=14.6, color=col, weight="BOLD") if "$" in tag else zh(tag, font_size=14.6, color=col, weight="BOLD"),
                MathTex(eq, font_size=20.0, color=WHITE),
                rich_zh(sub, font_size=12.0, color=C_MUTED),
            ).arrange(DOWN, buff=0.08)
            _fit_w(inn, w - 0.30)
            bx = RoundedRectangle(
                corner_radius=0.15, width=w, height=h,
                fill_color=C_PANEL_BG, fill_opacity=0.92, stroke_color=col, stroke_width=1.8,
            )
            inn.move_to(bx.get_center())
            return VGroup(bx, inn)

        n1 = _node("① 高斯映射", r"N: S \to S^2", r"局部恒有；整体 $\iff$ 可定向", C_BLUE)
        n2 = _node("② 自伴微分（命题 1）", r"dN_p: T_p(S)\to T_p(S)", r"$\mathbf{x}_{uv}=\mathbf{x}_{vu}\implies$ 内积对称", C_GREEN)
        n3 = _node("③ 第二基本形式", r"\mathrm{II}_p(v)=-\langle dN_p(v),v\rangle", r"Meusnier：$k_n=\kappa\cos\theta$", C_GOLD)
        row1 = VGroup(n1, n2, n3).arrange(RIGHT, buff=0.56).move_to(UP * 1.48)

        n4 = _node("④ 主曲率与公式", r"k_n = k_1\cos^2\theta + k_2\sin^2\theta", r"Euler · Rodrigues：$N'=\lambda\alpha'$", C_TEAL)
        n5 = _node("⑤ 曲率不变量", r"K=k_1k_2,\;\; H=\tfrac{k_1+k_2}{2}", r"$K$ 定向无关；$H^2\ge K$", C_RED)
        n6 = _node("⑥ 点分类与几何", r"k_1 x_1^2 + k_2 x_2^2 = \pm 1", r"四类点 · 全脐点定理 · Dupin", C_PURPLE)
        row2 = VGroup(n4, n5, n6).arrange(RIGHT, buff=0.56).move_to(DOWN * 0.62)

        a12 = Arrow(n1.get_right(), n2.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.5, tip_length=0.11)
        a23 = Arrow(n2.get_right(), n3.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.5, tip_length=0.11)
        a45 = Arrow(n4.get_right(), n5.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.5, tip_length=0.11)
        a56 = Arrow(n5.get_right(), n6.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.5, tip_length=0.11)
        mid_y = 0.5 * (row1.get_bottom()[1] + row2.get_top()[1])
        elbow = VGroup(
            Line(n3.get_bottom() + DOWN * 0.04, np.array([n3.get_center()[0], mid_y, 0.0]), color=C_GOLD, stroke_width=2.5),
            Line(np.array([n3.get_center()[0], mid_y, 0.0]), np.array([n4.get_center()[0], mid_y, 0.0]), color=C_GOLD, stroke_width=2.5),
            Arrow(np.array([n4.get_center()[0], mid_y, 0.0]), n4.get_top() + UP * 0.04, buff=0, color=C_GOLD, stroke_width=2.5, tip_length=0.11),
        )

        # Next episode teaser banner
        teaser_inner = VGroup(
            rich_zh(r"下一节预告 · §3-3 局部坐标下的高斯映射", font_size=16.5, color=C_GOLD, weight="BOLD"),
            rich_zh(r"如何用第一基本形式 $(E,F,G)$ 与第二基本形式 $(e,f,g)$ 直接写出 $dN_p$ 矩阵（Weingarten 方程）、$K=\frac{eg-f^2}{EG-F^2}$ 与 $H$？", font_size=13.5, color=WHITE),
        ).arrange(DOWN, buff=0.09)
        teaser = _fixed_w_card(teaser_inner, width=11.98, border_color=C_GOLD, pad_y=0.16, fill_opacity=0.92)
        teaser[1].move_to(teaser[0].get_center())
        teaser.move_to(DOWN * 2.24)

        self.play(FadeIn(n1, shift=UP * 0.10), run_time=0.38)
        self.play(Create(a12), FadeIn(n2, shift=UP * 0.10), run_time=0.38)
        self.play(Create(a23), FadeIn(n3, shift=UP * 0.10), run_time=0.38)
        self.play(Create(elbow), FadeIn(n4, shift=UP * 0.10), run_time=0.48)
        self.play(Create(a45), FadeIn(n5, shift=UP * 0.10), run_time=0.38)
        self.play(Create(a56), FadeIn(n6, shift=UP * 0.10), run_time=0.38)
        self.wait(1.0)

        cap = _swap_caption(
            self,
            cap,
            r"下一节 §3-3，我们把抽象算子 $dN_p$ 彻底翻译成可一键计算的局部坐标公式 $(e,f,g)$ 与 Weingarten 方程！",
        )
        self.play(FadeIn(teaser, shift=UP * 0.14), run_time=0.60)
        self.play(Indicate(teaser[0], color=C_GOLD, scale_factor=1.015), run_time=0.55)
        self.wait(2.2)
        self.play(FadeOut(VGroup(row1, row2, a12, a23, elbow, a45, a56, teaser, header, cap, plane)), run_time=0.55)
