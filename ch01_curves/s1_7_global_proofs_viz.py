"""
do Carmo《曲线与曲面的微分几何》 §1-7 核心证明几何可视化专幕 (Manim CE 2D)
把每个定理证明中最关键的直觉直接做成动态几何动画，而非静态公式堆叠：

- Act5aGreenStripsAndAuxCircle:    Green 公式水平/竖直条带扫面积 + Schmidt 双支撑线与同 x(s) 辅助圆
- Act5bCauchySchwarzAndEquality:   Cauchy-Schwarz 实时双向量夹角 φ(s) & 点积条 + 形变成圆 + 90° 卡尺旋转
- Act6bCurvatureWaveAnd3Vertex:    四顶点定理周期曲率波形 k(s)/k'(s) 联动（3 顶点拐点反证 vs 椭圆 4 顶点）
- Act9aCroftonSegmentProjection:   Cauchy-Crofton 旋转平行光束阴影带宽 Δl|cosθ| 同步积分 + 面积元剪切 |det J|=1
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Angle,
    Arc,
    Arrow,
    Axes,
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
    ORIGIN,
    ParametricFunction,
    Polygon,
    RIGHT,
    Rectangle,
    RoundedRectangle,
    Scene,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
    always_redraw,
    config,
    linear,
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
    make_info_card,
    rich_zh,
    zh,
)

config.background_color = BG_COLOR

AXIS_CFG = {
    "color": AXIS_COLOR,
    "stroke_width": 1.6,
    "include_ticks": False,
    "tip_width": 0.13,
    "tip_height": 0.15,
}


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


# ===========================================================================
# Act 5a: Green 公式条带扫面积 + Schmidt 辅助圆同 x(s) 构造
# ===========================================================================
class Act5aGreenStripsAndAuxCircle(Scene):
    def construct(self):
        header = make_header("五(上)、Schmidt 证明可视化：Green 条带与辅助圆")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"先亲眼看懂 Green 面积公式：用水平细条带 $x\,dy$ 扫过曲线 $C$，再用竖直细条带 $-\bar{y}\,dx$ 扫过辅助圆！",
        )

        # Two equal side-by-side panels
        lb = RoundedRectangle(
            corner_radius=0.17, width=5.95, height=4.32,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(LEFT * 3.28 + UP * 0.38)
        rb = RoundedRectangle(
            corner_radius=0.17, width=5.95, height=4.32,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(RIGHT * 3.28 + UP * 0.38)

        lt = rich_zh(r"曲线 $C$：水平条带 $x\,y'\,ds = x\,dy$", font_size=18, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.34)
        rt = rich_zh(r"辅助圆 $S^1_r$：竖直条带 $-\bar{y}\,x'\,ds = -\bar{y}\,dx$", font_size=18, color=C_TEAL, weight="BOLD").move_to(rb.get_top() + DOWN * 0.34)

        lc = lb.get_center() + DOWN * 0.05
        rc = rb.get_center() + DOWN * 0.05
        r_vis = 1.28

        # Support lines x = -r and x = +r in both panels
        l_sup1 = DashedLine(lc + np.array([-r_vis, -1.45, 0]), lc + np.array([-r_vis, 1.45, 0]), color=C_GOLD, stroke_width=1.8)
        l_sup2 = DashedLine(lc + np.array([r_vis, -1.45, 0]), lc + np.array([r_vis, 1.45, 0]), color=C_GOLD, stroke_width=1.8)
        r_sup1 = DashedLine(rc + np.array([-r_vis, -1.45, 0]), rc + np.array([-r_vis, 1.45, 0]), color=C_GOLD, stroke_width=1.8)
        r_sup2 = DashedLine(rc + np.array([r_vis, -1.45, 0]), rc + np.array([r_vis, 1.45, 0]), color=C_GOLD, stroke_width=1.8)

        # Reference axes (x=0 on left for horizontal strips from y-axis; y=0 on right for vertical strips from x-axis)
        l_yaxis = Line(lc + DOWN * 1.42, lc + UP * 1.42, color=AXIS_COLOR, stroke_width=1.4)
        l_xaxis = Line(lc + LEFT * 2.1, lc + RIGHT * 2.1, color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.45)
        r_xaxis = Line(rc + LEFT * 2.1, rc + RIGHT * 2.1, color=AXIS_COLOR, stroke_width=1.4)
        r_yaxis = Line(rc + DOWN * 1.42, rc + UP * 1.42, color=AXIS_COLOR, stroke_width=1.0, stroke_opacity=0.45)

        def c_xy(t: float) -> tuple[float, float]:
            # Smooth CCW egg curve strictly between x = -r_vis and x = +r_vis
            x = -r_vis * np.cos(t)
            y = -0.92 * np.sin(t) + 0.11 * np.sin(2.0 * t)
            return float(x), float(y)

        def s_xy(t: float) -> tuple[float, float]:
            # CCW auxiliary circle sharing the EXACT same x(t) = -r_vis * cos(t)!
            return float(-r_vis * np.cos(t)), float(-r_vis * np.sin(t))

        c_mob = ParametricFunction(lambda t: lc + np.array([*c_xy(t), 0.0]), t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=3.8)
        s_mob = ParametricFunction(lambda t: rc + np.array([*s_xy(t), 0.0]), t_range=[0, 2 * np.pi], color=C_TEAL, stroke_width=3.8)

        # Pre-generate 32 horizontal strips inside C and 32 vertical strips inside S^1_r
        N_st = 36
        t_trk = ValueTracker(0.0)

        def _horiz_strips():
            t_cur = t_trk.get_value()
            grp = VGroup()
            if t_cur <= 0.02:
                return grp
            dt = (2.0 * np.pi) / N_st
            k_max = int(t_cur / dt)
            for k in range(k_max + 1):
                ta = k * dt
                tb = min((k + 1) * dt, t_cur)
                if tb - ta < 1e-3:
                    continue
                xa, ya = c_xy(ta)
                xb, yb = c_xy(tb)
                dy = yb - ya
                if abs(dy) < 1e-4:
                    continue
                xm = 0.5 * (xa + xb)
                contrib = xm * dy  # positive = adds area!
                col = C_BLUE if contrib >= 0 else C_RED
                poly = Polygon(
                    lc + np.array([0.0, ya, 0.0]),
                    lc + np.array([xa, ya, 0.0]),
                    lc + np.array([xb, yb, 0.0]),
                    lc + np.array([0.0, yb, 0.0]),
                    fill_color=col, fill_opacity=0.38, stroke_color=col, stroke_width=0.6, stroke_opacity=0.65,
                )
                grp.add(poly)
            return grp

        def _vert_strips():
            t_cur = t_trk.get_value()
            grp = VGroup()
            if t_cur <= 0.02:
                return grp
            dt = (2.0 * np.pi) / N_st
            k_max = int(t_cur / dt)
            for k in range(k_max + 1):
                ta = k * dt
                tb = min((k + 1) * dt, t_cur)
                if tb - ta < 1e-3:
                    continue
                xa, ya = s_xy(ta)
                xb, yb = s_xy(tb)
                dx = xb - xa
                if abs(dx) < 1e-4:
                    continue
                poly = Polygon(
                    rc + np.array([xa, 0.0, 0.0]),
                    rc + np.array([xa, ya, 0.0]),
                    rc + np.array([xb, yb, 0.0]),
                    rc + np.array([xb, 0.0, 0.0]),
                    fill_color=C_TEAL, fill_opacity=0.38, stroke_color=C_TEAL, stroke_width=0.6, stroke_opacity=0.65,
                )
                grp.add(poly)
            return grp

        h_strips = always_redraw(_horiz_strips)
        v_strips = always_redraw(_vert_strips)

        # Highlight current active strip edge + glowing dots + shared x(s) marker!
        l_dot = glowing_dot(lc + np.array([*c_xy(0), 0.0]), color=C_GOLD, radius=0.07)
        r_dot = glowing_dot(rc + np.array([*s_xy(0), 0.0]), color=C_GOLD, radius=0.07)
        l_dot.add_updater(lambda m: m.move_to(lc + np.array([*c_xy(t_trk.get_value()), 0.0])))
        r_dot.add_updater(lambda m: m.move_to(rc + np.array([*s_xy(t_trk.get_value()), 0.0])))

        l_bar = always_redraw(lambda: Line(
            lc + np.array([0.0, c_xy(t_trk.get_value())[1], 0.0]),
            lc + np.array([*c_xy(t_trk.get_value()), 0.0]),
            color=C_GOLD, stroke_width=3.2,
        ))
        r_bar = always_redraw(lambda: Line(
            rc + np.array([s_xy(t_trk.get_value())[0], 0.0, 0.0]),
            rc + np.array([*s_xy(t_trk.get_value()), 0.0]),
            color=C_GOLD, stroke_width=3.2,
        ))

        l_eq = MathTex(r"A = \int_0^l x(s)\,y'(s)\,ds", font_size=22, color=C_BLUE_LIGHT).move_to(lb.get_bottom() + UP * 0.34)
        r_eq = MathTex(r"\pi r^2 = -\int_0^l \bar{y}(s)\,x'(s)\,ds", font_size=22, color=C_TEAL).move_to(rb.get_bottom() + UP * 0.34)

        l_s_lbl = MathTex(r"x=\pm r", font_size=15, color=C_GOLD).move_to(lb.get_corner(UP + RIGHT) + LEFT * 0.62 + DOWN * 0.72)
        r_s_lbl = MathTex(r"x=\pm r", font_size=15, color=C_GOLD).move_to(rb.get_corner(UP + RIGHT) + LEFT * 0.62 + DOWN * 0.72)

        # Bottom summary sum card
        sum_eq = MathTex(
            r"A + \pi r^2 \;=\; \int_0^l \bigl(\,x\,y' - \bar{y}\,x'\,\bigr)\,ds",
            r"\;=\; \int_0^l \bigl\langle\, (x, -\bar{y}),\; (y', x') \,\bigr\rangle\,ds",
            font_size=25,
        )
        sum_eq[0].set_color(WHITE)
        sum_eq[1].set_color(C_GOLD)
        _fit_w(sum_eq, 11.9)
        sum_card = make_info_card(sum_eq, border_color=C_GOLD, pad_x=0.34, pad_y=0.14)
        sum_card.move_to(DOWN * 2.56)

        self.play(
            FadeIn(lb, rb, lt, rt, l_yaxis, l_xaxis, r_xaxis, r_yaxis),
            Create(l_sup1), Create(l_sup2), Create(r_sup1), Create(r_sup2),
            FadeIn(l_s_lbl, r_s_lbl),
            Create(c_mob), Create(s_mob),
            run_time=1.2,
        )
        self.play(FadeIn(h_strips, v_strips, l_bar, r_bar, l_dot, r_dot, l_eq, r_eq), run_time=0.55)

        cap = _swap_caption(
            self, cap,
            r"两动点共享同一个横坐标 $x(s)$ 同步逆时针出发：左侧 $x\,dy$ 逐条累加填满 $A$，右侧 $-\bar{y}\,dx$ 填满 $\pi r^2$！",
        )
        # First half: bottom pass (t: 0 -> pi, x goes from -r to +r)
        self.play(t_trk.animate.set_value(np.pi), run_time=3.4, rate_func=linear)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"再走上半圈（$x$ 从 $+r$ 回到 $-r$）：$dx < 0$ 而 $\bar{y} > 0$，所以 $-\bar{y}\,dx > 0$ 继续累加出上半圆面积！",
        )
        self.play(t_trk.animate.set_value(2.0 * np.pi), run_time=3.4, rate_func=linear)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"Schmidt 的神来之笔：把两张面积积分相加，被积函数竟然恰好写成两个二维向量的内积 $\langle(x,-\bar{y}), (y',x')\rangle$！",
        )
        self.play(FadeIn(sum_card, shift=UP * 0.14), run_time=0.95)
        self.play(Indicate(sum_eq[1], color=C_GOLD, scale_factor=1.04), run_time=0.8)
        self.wait(2.4)

        l_dot.clear_updaters()
        r_dot.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 5b: Cauchy-Schwarz 双向量夹角 φ(s) 实时动画 + 形变成圆 + 90° 卡尺取等
# ===========================================================================
class Act5bCauchySchwarzAndEquality(Scene):
    def construct(self):
        header = make_header("五(下)、向量夹角归零：为何只有圆能取等？")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"把内积里的两个向量真正画出来：$\mathbf{u}=(x,-\bar{y})$ 长度恒为 $r$，$\mathbf{w}=(y',x')$ 长度恒为 $1$！",
        )

        # Morph parameter m_trk: 0.0 = flat ellipse (b/r = 0.50), 1.0 = exact circle (b/r = 1.0)!
        m_trk = ValueTracker(0.0)
        t_trk = ValueTracker(0.65)
        r_val = 1.35

        def _curve_data(t: float, morph: float):
            b = r_val * (0.48 + 0.52 * morph)
            x = -r_val * np.cos(t)
            y = -b * np.sin(t)
            dx_dt = r_val * np.sin(t)
            dy_dt = -b * np.cos(t)
            spd = float(np.hypot(dx_dt, dy_dt))
            xp, yp = dx_dt / spd, dy_dt / spd  # unit tangent (x', y')
            y_bar = -r_val * np.sin(t)         # auxiliary circle sharing x(t)
            u_vec = np.array([x, -y_bar, 0.0]) # ||u|| ≡ r_val!
            w_vec = np.array([yp, xp, 0.0])    # ||w|| ≡ 1.0!
            dot_val = float(x * yp - y_bar * xp)  # = r_val * cos(phi)
            return np.array([x, y, 0.0]), u_vec, w_vec, dot_val

        # Left panel: Curve C morphing from flat ellipse -> exact circle
        lb = RoundedRectangle(corner_radius=0.16, width=4.05, height=4.15, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.5).move_to(LEFT * 4.42 + UP * 0.28)
        lt = rich_zh(r"1. 曲线形状 $C$", font_size=18, color=C_BLUE_LIGHT, weight="BOLD").move_to(lb.get_top() + DOWN * 0.30)
        lc = lb.get_center() + DOWN * 0.06
        l_curve = always_redraw(lambda: ParametricFunction(
            lambda t: lc + 0.92 * _curve_data(t, m_trk.get_value())[0],
            t_range=[0, 2 * np.pi], color=C_BLUE_LIGHT, stroke_width=3.8,
        ))
        l_dot = always_redraw(lambda: glowing_dot(lc + 0.92 * _curve_data(t_trk.get_value(), m_trk.get_value())[0], color=C_GOLD, radius=0.065))
        l_sub_ell = rich_zh(r"扁椭圆：$b = 0.48\,r$", font_size=15, color=C_RED, weight="BOLD").move_to(lb.get_bottom() + UP * 0.30)
        l_sub_cir = rich_zh(r"正圆：$b = 1.00\,r$！", font_size=15, color=C_GREEN, weight="BOLD").move_to(lb.get_bottom() + UP * 0.30)

        # Center panel: Live vector comparison u = (x, -y_bar) (len r) vs w = (y', x') (len 1) and angle φ(s)!
        mb = RoundedRectangle(corner_radius=0.16, width=4.25, height=4.15, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.6).move_to(UP * 0.28)
        mt = rich_zh(r"2. 向量夹角 $\phi(s)$", font_size=18, color=C_GOLD, weight="BOLD").move_to(mb.get_top() + DOWN * 0.30)
        mc = mb.get_center() + DOWN * 0.04
        ref_r_circ = Circle(radius=1.18, color=C_TEAL, stroke_width=1.4, stroke_opacity=0.45).move_to(mc)
        ref_1_circ = Circle(radius=0.86, color=C_RED, stroke_width=1.2, stroke_opacity=0.35).move_to(mc)

        u_arr = always_redraw(lambda: Arrow(
            mc, mc + (1.18 / r_val) * _curve_data(t_trk.get_value(), m_trk.get_value())[1],
            color=C_TEAL, buff=0, stroke_width=4.2, tip_length=0.16,
        ))
        w_arr = always_redraw(lambda: Arrow(
            mc, mc + 0.86 * _curve_data(t_trk.get_value(), m_trk.get_value())[2],
            color=C_RED, buff=0, stroke_width=4.2, tip_length=0.15,
        ))

        def _angle_arc():
            _, uv, wv, _ = _curve_data(t_trk.get_value(), m_trk.get_value())
            au = float(np.arctan2(uv[1], uv[0]))
            aw = float(np.arctan2(wv[1], wv[0]))
            diff = (aw - au + np.pi) % (2 * np.pi) - np.pi
            if abs(diff) < 0.03:
                return VGroup()
            return Arc(radius=0.42, start_angle=au, angle=diff, arc_center=mc, color=C_GOLD, stroke_width=3.2)

        phi_arc = always_redraw(_angle_arc)
        m_leg = VGroup(
            MathTex(r"\|\mathbf{u}\|=\sqrt{x^2+\bar{y}^2}=r", font_size=15, color=C_TEAL),
            MathTex(r"\|\mathbf{w}\|=\sqrt{(y')^2+(x')^2}=1", font_size=15, color=C_RED),
        ).arrange(RIGHT, buff=0.18).move_to(mb.get_bottom() + UP * 0.30)
        _fit_w(m_leg, 3.92)

        # Right panel: Live dot product gauge r*cos(phi) <= r!
        rb = RoundedRectangle(corner_radius=0.16, width=4.05, height=4.15, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.5).move_to(RIGHT * 4.42 + UP * 0.28)
        rt = rich_zh(r"3. 内积 $\langle\mathbf{u},\mathbf{w}\rangle \le r$", font_size=18, color=C_GREEN, weight="BOLD").move_to(rb.get_top() + DOWN * 0.30)
        bar_base_y = rb.get_bottom()[1] + 0.92
        bar_max_h = 2.25
        bar_x = rb.get_center()[0] - 0.15

        ceil_line = DashedLine(np.array([bar_x - 1.15, bar_base_y + bar_max_h, 0]), np.array([bar_x + 1.15, bar_base_y + bar_max_h, 0]), color=C_GOLD, stroke_width=2.2)
        ceil_lbl = MathTex(r"\max = r", font_size=16, color=C_GOLD).next_to(ceil_line, UP, buff=0.06)
        base_line = Line(np.array([bar_x - 1.15, bar_base_y, 0]), np.array([bar_x + 1.15, bar_base_y, 0]), color=AXIS_COLOR, stroke_width=1.6)

        def _dot_bar():
            _, _, _, dv = _curve_data(t_trk.get_value(), m_trk.get_value())
            ratio = max(0.03, min(1.0, dv / r_val))
            h = bar_max_h * ratio
            col = C_GREEN if ratio > 0.992 else C_BLUE_LIGHT
            return Rectangle(width=0.92, height=h, fill_color=col, fill_opacity=0.82, stroke_color=col, stroke_width=1.6).move_to(
                np.array([bar_x, bar_base_y + 0.5 * h, 0.0])
            )

        dot_bar = always_redraw(_dot_bar)
        cos_pre = MathTex(r"\cos\phi =", font_size=19, color=C_GOLD)
        cos_num = DecimalNumber(1.0, num_decimal_places=2, font_size=20, color=C_GOLD)
        cos_num.add_updater(lambda d: d.set_value(_curve_data(t_trk.get_value(), m_trk.get_value())[3] / r_val))
        cos_row = VGroup(cos_pre, cos_num).arrange(RIGHT, buff=0.08).move_to(rb.get_bottom() + UP * 0.34)

        # Bottom AM-GM punchline strip
        bot_eq = MathTex(
            r"A + \pi r^2 = \int_0^l r\cos\phi(s)\,ds \le l r",
            r"\quad\overset{\text{AM-GM}}{\Longrightarrow}\quad",
            r"\sqrt{A\cdot \pi r^2} \le \frac{lr}{2}",
            r"\quad\Longrightarrow\quad",
            r"4\pi A \le l^2",
            font_size=23,
        )
        bot_eq[0].set_color(C_BLUE_LIGHT)
        bot_eq[2].set_color(WHITE)
        bot_eq[4].set_color(C_GOLD)
        _fit_w(bot_eq, 12.1)
        bot_card = make_info_card(bot_eq, border_color=C_GOLD, pad_x=0.30, pad_y=0.14)
        bot_card.move_to(DOWN * 2.48)

        self.play(
            FadeIn(lb, lt, l_curve, l_dot, l_sub_ell),
            FadeIn(mb, mt, ref_r_circ, ref_1_circ, u_arr, w_arr, phi_arc, m_leg),
            FadeIn(rb, rt, ceil_line, ceil_lbl, base_line, dot_bar, cos_row),
            run_time=1.1,
        )
        cap = _swap_caption(
            self, cap,
            r"在扁椭圆上绕行一圈：$\mathbf{u}$ 与 $\mathbf{w}$ 不断张开夹角 $\phi(s) \neq 0$，内积柱状图反复跌落到 $r$ 以下！",
        )
        self.play(t_trk.animate.set_value(0.65 + 2.0 * np.pi), run_time=4.4, rate_func=linear)
        self.play(FadeIn(bot_card, shift=UP * 0.12), run_time=0.85)
        self.wait(0.8)

        # Morph ellipse -> exact circle! Watch φ(s) collapse to ZERO!
        cap = _swap_caption(
            self, cap,
            r"现在把椭圆鼓成正圆——看中间两支向量！夹角 $\phi(s)$ 瞬间归零，绕行一整圈 $\cos\phi \equiv 1$ 严丝合缝顶满 $r$！",
        )
        self.play(FadeOut(l_sub_ell), run_time=0.2)
        self.play(m_trk.animate.set_value(1.0), run_time=1.8, rate_func=smooth)
        self.play(FadeIn(l_sub_cir), run_time=0.25)
        self.play(t_trk.animate.set_value(0.65 + 4.0 * np.pi), run_time=3.2, rate_func=linear)
        self.wait(0.8)

        cos_num.clear_updaters()
        self.play(
            FadeOut(lb, lt, l_curve, l_dot, l_sub_cir, mb, mt, ref_r_circ, ref_1_circ, u_arr, w_arr, phi_arc, m_leg,
                    rb, rt, ceil_line, ceil_lbl, base_line, dot_bar, cos_row, bot_card),
            run_time=0.55,
        )

        # --- Part B: Rotating Parallel Support Calipers (90° rotation -> x² + y² = r²!) ---
        cap = _swap_caption(
            self, cap,
            r"最后一步取等论证：把平行支撑卡尺旋转 $90^\circ$！若取等，AM-GM 迫使每个方向的宽度都恒等于 $2r = l/\pi$！",
        )

        c_box = RoundedRectangle(corner_radius=0.17, width=5.45, height=4.45, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.6).move_to(LEFT * 3.45 + UP * 0.12)
        cc = c_box.get_center()
        r_cal = 1.25
        cal_circ = Circle(radius=r_cal, color=C_BLUE_LIGHT, stroke_width=4.0, fill_color=C_BLUE, fill_opacity=0.14).move_to(cc)
        ang_trk = ValueTracker(0.0)

        def _caliper_lines():
            a = ang_trk.get_value()
            n_u = np.array([np.cos(a), np.sin(a), 0.0])
            t_u = np.array([-np.sin(a), np.cos(a), 0.0])
            line_a = Line(cc - r_cal * n_u - 1.72 * t_u, cc - r_cal * n_u + 1.72 * t_u, color=C_GOLD, stroke_width=3.0)
            line_b = Line(cc + r_cal * n_u - 1.72 * t_u, cc + r_cal * n_u + 1.72 * t_u, color=C_GOLD, stroke_width=3.0)
            dot_a = Dot(cc - r_cal * n_u, radius=0.07, color=C_RED)
            dot_b = Dot(cc + r_cal * n_u, radius=0.07, color=C_RED)
            return VGroup(line_a, line_b, dot_a, dot_b)

        calipers = always_redraw(_caliper_lines)
        c_tag = rich_zh(r"卡尺间距恒为 $2r = l/\pi$", font_size=17, color=C_GOLD, weight="BOLD").move_to(c_box.get_bottom() + UP * 0.34)
        a_pre = MathTex(r"\theta =", font_size=19, color=C_MUTED)
        a_num = DecimalNumber(0.0, num_decimal_places=0, unit=r"^\circ", font_size=20, color=C_GOLD)
        a_num.add_updater(lambda d: d.set_value(np.rad2deg(ang_trk.get_value())))
        a_row = VGroup(a_pre, a_num).arrange(RIGHT, buff=0.08).move_to(c_box.get_top() + DOWN * 0.32)

        # Right crisp 4-line equality proof card
        et = zh("取等条件（当且仅当是圆）", font_size=20, color=C_GOLD, weight="BOLD")
        e1 = VGroup(
            rich_zh(r"1. AM-GM 取等 $\Rightarrow A = \pi r^2$ 且 $A+\pi r^2 = lr$：", font_size=15, color=C_MUTED),
            VGroup(
                MathTex(r"2\pi r^2 = l r \;\Longrightarrow\; r = \frac{l}{2\pi}", font_size=21, color=C_GOLD),
                rich_zh(r"（与 $\theta$ 无关！）", font_size=15, color=C_GOLD),
            ).arrange(RIGHT, buff=0.10),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        e2 = VGroup(
            rich_zh(r"2. 竖直卡尺（$0^\circ$）：$\mathbf{u} \parallel \mathbf{w}$ 且 $\|\mathbf{u}\|=r\|\mathbf{w}\|$：", font_size=15, color=C_MUTED),
            MathTex(r"x(s) = r\,y'(s), \qquad -\bar{y}(s) = r\,x'(s)", font_size=21, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        e3 = VGroup(
            rich_zh(r"3. 旋转卡尺 $90^\circ$（同一个 $r$！）：", font_size=15, color=C_MUTED),
            MathTex(r"y(s) = -r\,x'(s)", font_size=21, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        e4 = VGroup(
            rich_zh(r"4. 两式平方相加（利用 $(x')^2+(y')^2 = 1$）：", font_size=15, color=C_MUTED),
            MathTex(r"x(s)^2 + y(s)^2 = r^2\bigl((y')^2 + (x')^2\bigr) = r^2 \;\;\blacksquare", font_size=22, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        e_in = VGroup(et, e1, e2, e3, e4).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        _fit_w(e_in, 6.05)
        e_card = make_info_card(e_in, border_color=C_GREEN, pad_x=0.28, pad_y=0.22)
        e_card.move_to(RIGHT * 3.15 + UP * 0.12)

        self.play(FadeIn(c_box, cal_circ, calipers, c_tag, a_row), FadeIn(e_card[0]), FadeIn(et, e1), run_time=0.95)
        self.wait(1.0)
        self.play(FadeIn(e2, shift=UP * 0.06), run_time=0.8)
        self.play(ang_trk.animate.set_value(0.5 * np.pi), run_time=2.2, rate_func=smooth)
        self.play(FadeIn(e3, shift=UP * 0.06), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(e4, shift=UP * 0.06), run_time=0.75)
        self.play(Indicate(e4[1], color=C_GOLD, scale_factor=1.04), run_time=0.65)
        self.wait(2.8)

        a_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 6b: 四顶点定理周期曲率波形 k(s) & k'(s) 联动（为何不能只有 3 个顶点？）
# ===========================================================================
class Act6bCurvatureWaveAnd3Vertex(Scene):
    def construct(self):
        header = make_header(r"六(下)、波形直觉：为何不能恰好只有 $3$ 个顶点？")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"很多同学会问：反证法排除了 2 个顶点，那会不会恰好有「3 个顶点」呢？展开曲率波形 $k(s)$ 一眼看破！",
        )

        # Left side: Hypothetical 3-vertex periodic wave (1 max + 1 min + 1 flat inflection point where k'=0 without sign change!)
        lb = RoundedRectangle(corner_radius=0.16, width=6.05, height=4.62, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_RED, stroke_width=1.6).move_to(LEFT * 3.25 + UP * 0.10)
        lt = rich_zh(r"假设只有 $3$ 个顶点（不可能！）", font_size=18, color=C_RED, weight="BOLD").move_to(lb.get_top() + DOWN * 0.30)

        ax_l1 = Axes(x_range=[0, 2 * np.pi, np.pi], y_range=[-1.45, 1.45, 1], x_length=4.95, y_length=1.48, axis_config=AXIS_CFG).move_to(lb.get_center() + UP * 0.85)
        ax_l2 = Axes(x_range=[0, 2 * np.pi, np.pi], y_range=[-2.1, 2.1, 1], x_length=4.95, y_length=1.32, axis_config=AXIS_CFG).move_to(lb.get_center() + DOWN * 0.90)
        l1_yl = MathTex(r"k(s)", font_size=17, color=C_GOLD).next_to(ax_l1.y_axis.get_end(), LEFT, buff=0.06)
        l2_yl = MathTex(r"k'(s)", font_size=17, color=WHITE).next_to(ax_l2.y_axis.get_end(), LEFT, buff=0.06)

        # Smooth periodic function with 1 max (s=0), 1 min (s=pi), and 1 horizontal inflection (s=3pi/2):
        # k(s) = cos(s) + 0.5*sin(2s)/2? Check derivative:
        # Want k'(s) = -sin(s) * (1 + sin(s))! Wait: integral of -sin(s) - sin^2(s) isn't periodic!
        # Use k'(s) = sin(s) * (1 - cos(s - pi/2))? Better: construct k'(s) periodic with mean 0!
        # Let f(s) = -sin(s) on [0, pi] (strictly <= 0), and on [pi, 2pi] use (s-1.5pi)^2 * sin(...) scaled to same area!
        def k_3v_prime(s: float) -> float:
            s = s % (2 * np.pi)
            if s <= np.pi:
                return float(-1.35 * np.sin(s))
            # On [pi, 2pi]: positive with double zero at s = 1.5*pi! Integral of (1 - sin(s-pi))^? -> cos^2(s)*(-sin(s))!
            # Check: ∫_pi^{2pi} cos^2(s)*(-sin(s)) ds = [cos^3(s)/3]_pi^{2pi} = 2/3; ∫_0^pi (-sin(s)) ds = -2 -> scale by 3!
            return float(1.35 * 3.0 * (np.cos(s) ** 2) * (-np.sin(s)))

        def k_3v(s: float) -> float:
            s = s % (2 * np.pi)
            if s <= np.pi:
                return float(1.0 * np.cos(s))
            # Antiderivative of 3 cos^2(s) (-sin(s)) is cos^3(s)! Check endpoints: cos^3(pi)=-1, cos^3(2pi)=+1! C^1 smooth!
            return float(1.0 * (np.cos(s) ** 3))

        c_l1 = ax_l1.plot(k_3v, x_range=[0, 2 * np.pi], color=C_GOLD, stroke_width=3.2)
        c_l2_neg = ax_l2.plot(k_3v_prime, x_range=[0, np.pi], color=C_RED, stroke_width=3.0)
        c_l2_pos = ax_l2.plot(k_3v_prime, x_range=[np.pi, 2 * np.pi], color=C_GREEN, stroke_width=3.0)
        area_l_neg = ax_l2.get_area(c_l2_neg, x_range=[0, np.pi], color=C_RED, opacity=0.30)
        area_l_pos = ax_l2.get_area(c_l2_pos, x_range=[np.pi, 2 * np.pi], color=C_GREEN, opacity=0.30)

        p_mk = Dot(ax_l1.c2p(0, 1.0), radius=0.065, color=C_GOLD)
        q_mk = Dot(ax_l1.c2p(np.pi, -1.0), radius=0.065, color=C_BLUE_LIGHT)
        r_mk = Dot(ax_l1.c2p(1.5 * np.pi, 0.0), radius=0.065, color=C_PURPLE)
        r_mk2 = Dot(ax_l2.c2p(1.5 * np.pi, 0.0), radius=0.065, color=C_PURPLE)
        # On s > 1.5*pi, k(s) = cos^3(s) > 0 (above x-axis), so lower-right quadrant is completely open!
        r_tag = zh("水平拐点（不变号！）", font_size=13, color=C_PURPLE, weight="BOLD").move_to(
            ax_l1.c2p(1.5 * np.pi, -0.68) + RIGHT * 0.56
        )
        r_ptr = Arrow(
            r_tag.get_top() + LEFT * 0.32, ax_l1.c2p(1.5 * np.pi, -0.06),
            color=C_PURPLE, buff=0.04, stroke_width=1.5, tip_length=0.09,
        )
        l_signs = VGroup(
            MathTex("-", font_size=22, color=C_RED).move_to(ax_l2.c2p(0.5 * np.pi, -0.68)),
            MathTex("+", font_size=20, color=C_GREEN).move_to(ax_l2.c2p(1.22 * np.pi, 0.72)),
            MathTex("+", font_size=20, color=C_GREEN).move_to(ax_l2.c2p(1.78 * np.pi, 0.72)),
        )
        l_sub = rich_zh(r"$k'$ 仍只在 $p,q$ 变号 $\Rightarrow \int k'L\,ds > 0$ 照样矛盾！", font_size=14, color=C_RED).move_to(lb.get_bottom() + UP * 0.28)

        # Right side: Real Ellipse (4 vertices -> alternating -, +, -, + balanced torque!)
        rb = RoundedRectangle(corner_radius=0.16, width=6.05, height=4.62, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.6).move_to(RIGHT * 3.25 + UP * 0.10)
        rt = rich_zh(r"真实椭圆：$4$ 个顶点（正负交替平衡！）", font_size=18, color=C_GREEN, weight="BOLD").move_to(rb.get_top() + DOWN * 0.30)

        ax_r1 = Axes(x_range=[0, 2 * np.pi, np.pi / 2], y_range=[-1.45, 1.45, 1], x_length=4.95, y_length=1.48, axis_config=AXIS_CFG).move_to(rb.get_center() + UP * 0.85)
        ax_r2 = Axes(x_range=[0, 2 * np.pi, np.pi / 2], y_range=[-2.1, 2.1, 1], x_length=4.95, y_length=1.32, axis_config=AXIS_CFG).move_to(rb.get_center() + DOWN * 0.90)
        r1_yl = MathTex(r"k(s)", font_size=17, color=C_GOLD).next_to(ax_r1.y_axis.get_end(), LEFT, buff=0.06)
        r2_yl = MathTex(r"k'(s)", font_size=17, color=WHITE).next_to(ax_r2.y_axis.get_end(), LEFT, buff=0.06)

        c_r1 = ax_r1.plot(lambda s: 1.0 * np.cos(2 * s), x_range=[0, 2 * np.pi], color=C_GOLD, stroke_width=3.2)
        seg_specs = [
            (0.0, 0.5 * np.pi, C_RED),
            (0.5 * np.pi, np.pi, C_GREEN),
            (np.pi, 1.5 * np.pi, C_RED),
            (1.5 * np.pi, 2.0 * np.pi, C_GREEN),
        ]
        r2_segs = VGroup()
        r2_areas = VGroup()
        for xa, xb, col in seg_specs:
            sg = ax_r2.plot(lambda s: -1.65 * np.sin(2 * s), x_range=[xa, xb], color=col, stroke_width=3.0)
            ar = ax_r2.get_area(sg, x_range=[xa, xb], color=col, opacity=0.30)
            r2_segs.add(sg)
            r2_areas.add(ar)

        r_dots = VGroup(
            Dot(ax_r1.c2p(0.0, 1.0), radius=0.065, color=C_GOLD),
            Dot(ax_r1.c2p(0.5 * np.pi, -1.0), radius=0.065, color=C_BLUE_LIGHT),
            Dot(ax_r1.c2p(np.pi, 1.0), radius=0.065, color=C_GOLD),
            Dot(ax_r1.c2p(1.5 * np.pi, -1.0), radius=0.065, color=C_BLUE_LIGHT),
        )
        r_signs = VGroup(
            MathTex("-", font_size=22, color=C_RED).move_to(ax_r2.c2p(0.25 * np.pi, -0.78)),
            MathTex("+", font_size=22, color=C_GREEN).move_to(ax_r2.c2p(0.75 * np.pi, 0.78)),
            MathTex("-", font_size=22, color=C_RED).move_to(ax_r2.c2p(1.25 * np.pi, -0.78)),
            MathTex("+", font_size=22, color=C_GREEN).move_to(ax_r2.c2p(1.75 * np.pi, 0.78)),
        )
        r_sub = rich_zh(r"红-绿-红-绿 $4$ 次变号：力矩完美抵消，$\int k'L\,ds = 0$！", font_size=14, color=C_GREEN).move_to(rb.get_bottom() + UP * 0.28)

        # Synchronized vertical scan lines across both panels!
        s_trk = ValueTracker(0.0)
        scan_l1 = always_redraw(lambda: DashedLine(ax_l1.c2p(s_trk.get_value(), -1.3), ax_l1.c2p(s_trk.get_value(), 1.3), color=WHITE, stroke_width=1.4, stroke_opacity=0.65))
        scan_l2 = always_redraw(lambda: DashedLine(ax_l2.c2p(s_trk.get_value(), -1.8), ax_l2.c2p(s_trk.get_value(), 1.8), color=WHITE, stroke_width=1.4, stroke_opacity=0.65))
        scan_r1 = always_redraw(lambda: DashedLine(ax_r1.c2p(s_trk.get_value(), -1.3), ax_r1.c2p(s_trk.get_value(), 1.3), color=WHITE, stroke_width=1.4, stroke_opacity=0.65))
        scan_r2 = always_redraw(lambda: DashedLine(ax_r2.c2p(s_trk.get_value(), -1.8), ax_r2.c2p(s_trk.get_value(), 1.8), color=WHITE, stroke_width=1.4, stroke_opacity=0.65))

        self.play(FadeIn(lb, lt, ax_l1, ax_l2, l1_yl, l2_yl), Create(c_l1), run_time=1.0)
        self.play(Create(c_l2_neg), Create(c_l2_pos), FadeIn(area_l_neg, area_l_pos, l_signs, p_mk, q_mk, r_mk, r_mk2, r_tag, r_ptr, l_sub), run_time=1.0)
        self.wait(1.0)

        cap = _swap_caption(
            self, cap,
            r"左图第 $3$ 个顶点若是驻点拐点，$k'(s)$ 只是“轻触 $0$ 轴”并不变号，跷跷板照样失衡；若变号，周期性迫使它再变回——必成双！",
        )
        self.play(FadeIn(rb, rt, ax_r1, ax_r2, r1_yl, r2_yl), Create(c_r1), run_time=1.0)
        self.play(FadeIn(r2_segs, r2_areas, r_dots, r_signs, r_sub), run_time=0.95)
        self.play(FadeIn(scan_l1, scan_l2, scan_r1, scan_r2), run_time=0.35)
        self.play(s_trk.animate.set_value(2.0 * np.pi), run_time=4.2, rate_func=linear)
        self.play(Indicate(r_mk2, color=C_PURPLE, scale_factor=1.5), run_time=0.7)
        self.wait(2.0)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 9a: Cauchy-Crofton 核心几何动画 — 旋转光束阴影带宽 Δl|cosθ| & 剪切不变性
# ===========================================================================
class Act9aCroftonSegmentProjection(Scene):
    def construct(self):
        header = make_header(r"九(上)、$\mathrm{Cauchy\text{-}Crofton}$：系数 $2$ 从何而来？")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"先把曲线缩成一根长度 $\Delta l$ 的线段：用一束法向角为 $\theta$ 的平行直线去切它，有多少条能命中？",
        )

        # Left panel: Segment [0, Δl] swept by parallel rays at normal angle θ ∈ [0, π]
        lb = RoundedRectangle(corner_radius=0.17, width=5.95, height=4.42, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_TEAL, stroke_width=1.6).move_to(LEFT * 3.28 + UP * 0.28)
        lt = rich_zh(r"平行直线束命中带宽 $= \Delta l\,|\cos\theta|$", font_size=18, color=C_TEAL, weight="BOLD").move_to(lb.get_top() + DOWN * 0.34)
        lc = lb.get_center() + DOWN * 0.08
        seg_len = 1.68

        # Segment centered at lc so the beam always stays nicely centered inside lb!
        seg_a = lc + LEFT * (0.5 * seg_len)
        seg_b = lc + RIGHT * (0.5 * seg_len)
        seg_mob = Line(seg_a, seg_b, color=C_BLUE_LIGHT, stroke_width=6.5)
        dot_a = Dot(seg_a, radius=0.075, color=WHITE)
        dot_b = Dot(seg_b, radius=0.075, color=WHITE)
        seg_lbl = MathTex(r"\Delta l", font_size=21, color=C_BLUE_LIGHT).next_to(seg_mob, DOWN, buff=0.14)

        th_trk = ValueTracker(0.0)

        def _beam_visual():
            th = th_trk.get_value()
            u = np.array([np.cos(th), np.sin(th), 0.0])     # normal axis (p-direction)
            d = np.array([-np.sin(th), np.cos(th), 0.0])    # line direction
            half_w = 0.5 * seg_len * abs(np.cos(th))
            grp = VGroup()
            # Shaded hit-band corridor
            if half_w > 0.02:
                band = Polygon(
                    lc - half_w * u - 1.38 * d,
                    lc + half_w * u - 1.38 * d,
                    lc + half_w * u + 1.38 * d,
                    lc - half_w * u + 1.38 * d,
                    fill_color=C_GOLD, fill_opacity=0.17, stroke_width=0,
                )
                grp.add(band)
                # 7 crisp sample hitting rays inside the corridor
                for frac in np.linspace(-1.0, 1.0, 7):
                    p_off = frac * half_w * u
                    grp.add(Line(lc + p_off - 1.32 * d, lc + p_off + 1.32 * d, color=C_GOLD, stroke_width=1.6, stroke_opacity=0.72))
            else:
                grp.add(Line(lc - 1.32 * d, lc + 1.32 * d, color=C_GOLD, stroke_width=2.0, stroke_opacity=0.72))
            # Normal projection axis + thick red shadow width bar!
            grp.add(DashedLine(lc - 1.32 * u, lc + 1.32 * u, color=AXIS_COLOR, stroke_width=1.3))
            if half_w > 0.02:
                grp.add(Line(lc - half_w * u, lc + half_w * u, color=C_RED, stroke_width=5.5))
            return grp

        beam = always_redraw(_beam_visual)
        th_pre = MathTex(r"\theta =", font_size=19, color=C_GOLD)
        th_num = DecimalNumber(0.0, num_decimal_places=0, unit=r"^\circ", font_size=20, color=C_GOLD)
        th_num.add_updater(lambda d: d.set_value(np.rad2deg(th_trk.get_value())))
        th_row = VGroup(th_pre, th_num).arrange(RIGHT, buff=0.07).move_to(lb.get_bottom() + UP * 0.34 + LEFT * 1.45)

        bw_pre = MathTex(r"|\cos\theta| =", font_size=19, color=C_RED)
        bw_num = DecimalNumber(1.0, num_decimal_places=2, font_size=20, color=C_RED)
        bw_num.add_updater(lambda d: d.set_value(abs(np.cos(th_trk.get_value()))))
        bw_row = VGroup(bw_pre, bw_num).arrange(RIGHT, buff=0.07).move_to(lb.get_bottom() + UP * 0.34 + RIGHT * 1.15)

        # Right panel: Live integral curve |cos θ| filling up from 0 -> π to area = 2.00!
        rb = RoundedRectangle(corner_radius=0.17, width=5.95, height=4.42, fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GOLD, stroke_width=1.6).move_to(RIGHT * 3.28 + UP * 0.28)
        rt = rich_zh(r"同步累加所有方向：$\textstyle\int_0^\theta |\cos t|\,dt$", font_size=17, color=C_GOLD, weight="BOLD").move_to(rb.get_top() + DOWN * 0.36)

        ax_r = Axes(x_range=[0, np.pi + 0.15, np.pi / 2], y_range=[0, 1.28, 0.5], x_length=4.75, y_length=2.40, axis_config=AXIS_CFG).move_to(rb.get_center() + UP * 0.04)
        xl = MathTex(r"\theta", font_size=18, color=C_GOLD).next_to(ax_r.x_axis.get_end(), DOWN, buff=0.10)
        yl = MathTex(r"|\cos\theta|", font_size=17, color=C_RED).next_to(ax_r.y_axis.get_end(), LEFT, buff=0.06)
        tk_h = MathTex(r"\tfrac{\pi}{2}", font_size=16, color=C_MUTED).next_to(ax_r.c2p(0.5 * np.pi, 0), DOWN, buff=0.17)
        tk_p = MathTex(r"\pi", font_size=16, color=C_MUTED).next_to(ax_r.c2p(np.pi, 0), DOWN, buff=0.17)

        ghost_cos = ax_r.plot(lambda t: abs(np.cos(t)), x_range=[0, np.pi], color=C_MUTED, stroke_width=1.8, stroke_opacity=0.45)

        def _filled_area():
            th = th_trk.get_value()
            if th < 0.02:
                return VGroup()
            grp = VGroup()
            t1 = min(th, 0.5 * np.pi)
            c1 = ax_r.plot(lambda t: abs(np.cos(t)), x_range=[0.0, t1], color=C_RED, stroke_width=3.6)
            grp.add(ax_r.get_area(c1, x_range=[0.0, t1], color=C_GOLD, opacity=0.38), c1)
            if th > 0.5 * np.pi + 0.02:
                c2 = ax_r.plot(lambda t: abs(np.cos(t)), x_range=[0.5 * np.pi, th], color=C_RED, stroke_width=3.6)
                grp.add(ax_r.get_area(c2, x_range=[0.5 * np.pi, th], color=C_TEAL, opacity=0.38), c2)
            return grp

        fill_area = always_redraw(_filled_area)
        cur_dot = always_redraw(lambda: Dot(ax_r.c2p(th_trk.get_value(), abs(np.cos(th_trk.get_value()))), radius=0.068, color=C_RED))

        def _cum_int(th: float) -> float:
            if th <= 0.5 * np.pi:
                return float(np.sin(th))
            return float(2.0 - np.sin(th))

        int_pre = MathTex(r"\text{Area} =", font_size=19, color=WHITE)
        int_num = DecimalNumber(0.0, num_decimal_places=2, font_size=21, color=C_GOLD)
        int_num.add_updater(lambda d: d.set_value(_cum_int(th_trk.get_value())))
        int_suf = MathTex(r"\Delta l", font_size=20, color=C_BLUE_LIGHT)
        int_row = VGroup(int_pre, int_num, int_suf).arrange(RIGHT, buff=0.08).move_to(rb.get_bottom() + UP * 0.34)

        # Bottom Jacobian invariance badge (brief geometric remark!)
        inv_math = MathTex(
            r"p' = p + x_0\cos\theta + y_0\sin\theta,\;\; \theta' = \theta",
            r"\quad\Longrightarrow\quad J = \begin{pmatrix} 1 & * \\ 0 & 1 \end{pmatrix},\;\; |\det J| = 1",
            font_size=20,
        )
        inv_math[0].set_color(C_MUTED)
        inv_math[1].set_color(C_GREEN)
        inv_in = VGroup(rich_zh(r"平移 $(x_0, y_0)$：", font_size=16, color=WHITE), inv_math).arrange(RIGHT, buff=0.10)
        _fit_w(inv_in, 12.1)
        inv_card = make_info_card(inv_in, border_color=C_GREEN, pad_x=0.30, pad_y=0.12)
        inv_card.move_to(DOWN * 2.50)

        self.play(
            FadeIn(lb, lt, beam, seg_mob, dot_a, dot_b, seg_lbl, th_row, bw_row),
            FadeIn(rb, rt, ax_r, xl, yl, tk_h, tk_p, ghost_cos, fill_area, cur_dot, int_row),
            run_time=1.1,
        )
        # Sweep θ: 0 -> π/2 (shadow shrinks from Δl to 0, area = 1.00 Δl!)
        cap = _swap_caption(
            self, cap,
            r"从 $\theta = 0^\circ$（迎面正射，红阴影最宽 $= \Delta l$）旋到 $90^\circ$（平行擦过，阴影缩成 $0$），前半积分恰好 $= 1\,\Delta l$！",
        )
        self.play(th_trk.animate.set_value(0.5 * np.pi), run_time=3.4, rate_func=linear)
        a1_lbl = MathTex(r"1", font_size=24, color=C_GOLD).move_to(ax_r.c2p(0.50, 0.36))
        self.play(FadeIn(a1_lbl), run_time=0.35)
        self.wait(0.7)

        # Sweep θ: π/2 -> π (shadow widens back to Δl, total area = 2.00 Δl!)
        cap = _swap_caption(
            self, cap,
            r"继续旋到 $180^\circ$，阴影对称张开再积出 $+1\,\Delta l$ —— 两块拱形面积相加得 $1 + 1 = 2\,\Delta l$！",
        )
        self.play(th_trk.animate.set_value(np.pi), run_time=3.4, rate_func=linear)
        a2_lbl = MathTex(r"1", font_size=24, color=C_TEAL).move_to(ax_r.c2p(np.pi - 0.50, 0.36))
        self.play(FadeIn(a2_lbl), Indicate(int_row, color=C_GOLD, scale_factor=1.08), run_time=0.7)
        self.wait(0.8)

        # Reveal rigid invariance card (shear has det=1, so EVERY translated/rotated segment also gives 2 Δl!)
        cap = _swap_caption(
            self, cap,
            r"而平移在 $(p,\theta)$ 空间里只是等面积「剪切」（$|\det J|=1$），所以平面上任意位置、任意朝向的线段都严格积出 $2\Delta l$！",
        )
        self.play(FadeIn(inv_card, shift=UP * 0.12), run_time=0.85)
        self.wait(2.2)

        for d in (th_num, bw_num, int_num):
            d.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)
