r"""
do Carmo《曲线与曲面的微分几何》 §2-5 第一基本形式与面积 — Part 2 (Manim CE 2D)
(The First Fundamental Form; Area)

包含 5 幕：
- Act7ArcLengthAndAngle:        弧长与交角公式推导 + 实时 2D 网格剪切动画（F=0 正交 → F≠0 斜交菱形）
- Act8LoxodromeDerivation:      do Carmo 经典算例：球面等角航线 ODE 积分 + 无穷圈有限弧长 π/cosβ + 墨卡托直线图
- Act10AreaDefAndInvariance:    定义 2 (曲面面积) + 微元平行四边形图示 + 坐标无关性 4 步严格证明
- Act11TorusAndArchimedesCalc:  环面表面积 4π²ar（帕普斯抵消）+ 阿基米德球带等面积定理逐行积分
- Act13FirstFundOutro:          地图制图彩蛋（墨卡托保角 vs 兰伯特等积）+ 全节 4 卡片总结 + §2-6 定向预告
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arc,
    Arrow,
    BackgroundRectangle,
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


def _fixed_w_card(inner: VGroup, width: float, border_color: str, pad_x: float = 0.25, pad_y: float = 0.13) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=0.87,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _top_aligned_card(lines: list, width: float, height: float, border_color: str, pad_x: float = 0.24, pad_y: float = 0.20, buff: float = 0.11) -> VGroup:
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


# ===========================================================================
# Act 7: 应用 1 & 2 — 弧长、交角公式 + 实时 2D 网格剪切动画 (F=0 -> F!=0)
# ===========================================================================
class Act7ArcLengthAndAngle(Scene):
    def construct(self):
        header = make_header(r"七、应用 1 & 2：曲线弧长与交角公式")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"一旦算出了 $E, F, G$，二维蚂蚁根本不需要知道曲面在 $\mathbb{R}^3$ 中的坐标，直接用内蕴公式测长度与夹角！",
        )

        # Left column: 3 uniform-width formula cards
        lw = 6.95
        lx = -3.02

        arc_in = VGroup(
            rich_zh(r"应用 1：曲面曲线 $\alpha(t) = \mathbf{x}(u(t), v(t))$ 的弧长", font_size=15.5, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(
                r"|\alpha'(t)| = \sqrt{I_{\alpha(t)}(\alpha'(t))} = \sqrt{E\,(u')^2 + 2F\,u'v' + G\,(v')^2}",
                font_size=17, color=WHITE,
            ),
            MathTex(
                r"s(t) = \int_a^t \sqrt{E\,(u')^2 + 2F\,u'v' + G\,(v')^2}\,d\tau",
                font_size=19, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        c_arc = _fixed_w_card(arc_in, lw, C_BLUE_LIGHT, pad_y=0.14)

        ang_in = VGroup(
            rich_zh(r"应用 2：两条相交曲线 $\alpha(t),\,\beta(t)$ 的夹角 $\theta\in[0,\pi]$", font_size=15.5, color=C_GREEN, weight="BOLD"),
            rich_zh(r"记 $\alpha'(0) = u'\mathbf{x}_u + v'\mathbf{x}_v$，$\beta'(0) = \bar{u}'\mathbf{x}_u + \bar{v}'\mathbf{x}_v$：", font_size=12.5, color=C_MUTED),
            MathTex(
                r"\cos\theta = \frac{\langle \alpha'(0),\,\beta'(0)\rangle_p}{|\alpha'(0)|\,|\beta'(0)|}"
                r"= \frac{E\,u'\bar{u}' + F(u'\bar{v}' + v'\bar{u}') + G\,v'\bar{v}'}"
                r"{\sqrt{I_p(\alpha')}\,\sqrt{I_p(\beta')}}",
                font_size=17.5, color=C_GREEN,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        c_ang = _fixed_w_card(ang_in, lw, C_GREEN, pad_y=0.14)

        net_in = VGroup(
            rich_zh(r"特例：坐标曲线本身（$u$-线与 $v$-线）的夹角 $\omega$", font_size=15, color=C_PURPLE, weight="BOLD"),
            MathTex(
                r"\cos\omega = \frac{\langle \mathbf{x}_u, \mathbf{x}_v\rangle}{|\mathbf{x}_u|\,|\mathbf{x}_v|} = \frac{F}{\sqrt{EG}}"
                r"\qquad\Longrightarrow\qquad \omega = \frac{\pi}{2} \iff F = 0",
                font_size=16.5, color="#E9D5FF",
            ),
            rich_zh(r"重要警示：参数平面直角网格推到曲面上未必正交（除非 $F=0$）！", font_size=12.5, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        c_net = _fixed_w_card(net_in, lw, C_PURPLE, pad_y=0.13)

        VGroup(c_arc, c_ang, c_net).arrange(DOWN, buff=0.22).move_to(np.array([lx, -0.10, 0]))

        # Right panel: Live 2D tangent-basis shear visualization (E=1, G=1, F changes 0 -> 0.70 -> -0.60)
        rp = RoundedRectangle(
            corner_radius=0.16, width=5.40, height=5.06,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.6,
        ).move_to(RIGHT * 3.82 + DOWN * 0.10)
        rp_ttl = rich_zh(r"动态演示：$F$ 如何扭斜坐标网格", font_size=16, color=C_GOLD, weight="BOLD").move_to(rp.get_top() + DOWN * 0.34)
        rp_sub = MathTex(r"(E = 1,\;\; G = 1 \implies \cos\omega = F)", font_size=14, color=C_MUTED).next_to(rp_ttl, DOWN, buff=0.06)

        org = rp.get_center() + DOWN * 0.25
        f_trk = ValueTracker(0.0)
        sc = 1.18

        def _build_shear() -> VGroup:
            fv = float(np.clip(f_trk.get_value(), -0.85, 0.85))
            om = float(np.arccos(fv))
            e1 = np.array([sc, 0.0, 0.0])
            e2 = np.array([sc * np.cos(om), sc * np.sin(om), 0.0])
            g = VGroup()
            # Subtle background sheared grid
            for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
                g.add(Line(org + k * e2 - 1.2 * e1, org + k * e2 + 1.2 * e1, color=C_BLUE, stroke_width=1.0, stroke_opacity=0.35))
                g.add(Line(org + k * e1 - 1.05 * e2, org + k * e1 + 1.05 * e2, color=C_GREEN, stroke_width=1.0, stroke_opacity=0.35))
            # Unit parallelogram filled
            pg = Polygon(org, org + e1, org + e1 + e2, org + e2,
                         color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.20, stroke_width=1.6)
            g.add(pg)
            # Angle arc
            arc_m = Arc(radius=0.44, start_angle=0.0, angle=om, arc_center=org, color=C_GOLD, stroke_width=2.8)
            g.add(arc_m)
            # Basis arrows x_u and x_v
            au = Arrow(org, org + e1, color=C_BLUE_LIGHT, buff=0, stroke_width=3.6, tip_length=0.14)
            av = Arrow(org, org + e2, color=C_GREEN, buff=0, stroke_width=3.6, tip_length=0.14)
            g.add(au, av, Dot(org, radius=0.055, color=WHITE))
            return g

        shear_dyn = always_redraw(_build_shear)

        # Live DecimalNumber readout inside bottom of rp (unit=r"^\circ" prevents midline drop & 3-digit overlap!)
        fl = MathTex(r"F =", font_size=19, color=C_PURPLE)
        fn = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=19, color="#E9D5FF")
        wl = MathTex(r",\;\;\; \omega =", font_size=19, color=C_GOLD)
        wn = DecimalNumber(90.0, num_decimal_places=1, unit=r"^\circ", font_size=19, color=C_GOLD)
        read_row = VGroup(fl, fn, wl, wn).arrange(RIGHT, buff=0.05).move_to(rp.get_bottom() + UP * 0.42)
        wl.next_to(fn, RIGHT, buff=0.02).shift(DOWN * 0.04)
        wn.next_to(wl, RIGHT, buff=0.07).align_to(fn, DOWN)
        wn_left_x = wn.get_left()[0]

        al = MathTex(r"\sqrt{EG-F^2} =", font_size=16, color=C_TEAL)
        an = DecimalNumber(1.0, num_decimal_places=2, font_size=16, color=C_TEAL)
        area_row = VGroup(al, an).arrange(RIGHT, buff=0.08).next_to(read_row, UP, buff=0.14)

        def _upd_wn(d: DecimalNumber):
            d.set_value(np.rad2deg(np.arccos(np.clip(f_trk.get_value(), -0.85, 0.85))))
            d.shift(RIGHT * (wn_left_x - d.get_left()[0]))

        fn.add_updater(lambda d: d.set_value(f_trk.get_value()))
        wn.add_updater(_upd_wn)
        an.add_updater(lambda d: d.set_value(np.sqrt(max(0.0, 1.0 - f_trk.get_value() ** 2))))

        self.play(FadeIn(c_arc, shift=RIGHT * 0.12), run_time=0.85)
        self.wait(0.7)
        self.play(FadeIn(c_ang, shift=RIGHT * 0.12), run_time=0.85)
        self.wait(0.7)

        cap = _swap_caption(
            self, cap,
            r"观察右侧：$E=G=1$ 时，$\cos\omega = F$。$F>0$ 网格夹角变锐，$F<0$ 变钝，同时平行四边形面积 $\sqrt{1-F^2}$ 缩小！",
        )
        self.play(FadeIn(c_net, shift=RIGHT * 0.12), FadeIn(rp, rp_ttl, rp_sub, shear_dyn, read_row, area_row), run_time=0.95)
        self.play(f_trk.animate.set_value(0.72), run_time=1.7, rate_func=smooth)
        self.wait(0.35)
        self.play(f_trk.animate.set_value(-0.62), run_time=1.8, rate_func=smooth)
        self.wait(0.35)
        self.play(f_trk.animate.set_value(0.0), run_time=1.1, rate_func=smooth)
        self.wait(0.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 8: do Carmo 经典大算例 — 球面等角航线 (Loxodrome) 严格积分 + 墨卡托图
# ===========================================================================
class Act8LoxodromeDerivation(Scene):
    def construct(self):
        header = make_header(r"八、经典算例：球面等角航线（Loxodrome）")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"大航海时代的经典问题：船只保持罗盘恒定航向角 $\beta$ 穿行所有经线，在单位球面 $S^2$ 上会走出什么曲线？",
        )

        # Left column: 4-step rigorous derivation
        lw = 7.42
        lx = -2.76

        s1_in = VGroup(
            rich_zh(r"1. 列微分方程（球面 $E=1,\; F=0,\; G=\sin^2\theta$）", font_size=14.5, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"正北经线方向为 $-\mathbf{x}_\theta$（向东北航行 $\theta'<0,\,\varphi'>0$），与 $\alpha'=\theta'\mathbf{x}_\theta+\varphi'\mathbf{x}_\varphi$ 夹角 $\beta$：", font_size=12.2, color=C_MUTED),
            MathTex(
                r"\cos\beta = \frac{-\theta'}{\sqrt{(\theta')^2 + \sin^2\theta\,(\varphi')^2}}"
                r"\;\overset{\sec^2\beta-1=\tan^2\beta}{\Longrightarrow}\; \tan\beta = -\sin\theta\,\frac{d\varphi}{d\theta}",
                font_size=15.5, color=WHITE,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c1 = _fixed_w_card(s1_in, lw, C_BLUE_LIGHT, pad_y=0.11)

        s2_in = VGroup(
            rich_zh(r"2. 分离变量逐行积分（半角正切代换 $t = \tan(\theta/2)$）", font_size=14.5, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"d\varphi = -\tan\beta\,\frac{d\theta}{\sin\theta},"
                r"\quad t=\tan\tfrac{\theta}{2}\;\Rightarrow\;\frac{d\theta}{\sin\theta}=\frac{dt}{t}",
                font_size=15.5, color=WHITE,
            ),
            MathTex(
                r"\varphi - \varphi_0 = -\tan\beta\,\ln\!\left(\tan\frac{\theta}{2}\right) = \tan\beta\cdot Y"
                r"\quad (\theta\to 0^+ \implies \varphi\to +\infty!)",
                font_size=16.5, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c2 = _fixed_w_card(s2_in, lw, C_GOLD, pad_y=0.11)

        s3_in = VGroup(
            rich_zh(r"3. 震撼结论：绕南北极转无穷多圈，总弧长居然有限！", font_size=14.5, color=C_GREEN, weight="BOLD"),
            MathTex(
                r"ds = \sqrt{1 + \tan^2\beta}\,|d\theta| = \frac{|d\theta|}{\cos\beta}\;\;(\theta'<0)",
                font_size=16, color=WHITE,
            ),
            MathTex(
                r"L = \int_0^\pi \frac{d\theta}{\cos\beta} = \frac{\pi}{\cos\beta} < \infty",
                font_size=18, color=C_GREEN,
            ),
            rich_zh(r"对照：$\beta=0^\circ\Rightarrow \pi$  ·  $60^\circ\Rightarrow 2\pi$  ·  $72^\circ\Rightarrow 10.17$", font_size=12.5, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        c3 = _fixed_w_card(s3_in, lw, C_GREEN, pad_y=0.11)

        VGroup(c1, c2, c3).arrange(DOWN, buff=0.20).move_to(np.array([lx, -0.08, 0]))

        # Right panel: 2D Mercator projection diagram (x = phi, y = -ln tan(theta/2)) straightening loxodrome!
        rp = RoundedRectangle(
            corner_radius=0.16, width=4.88, height=5.04,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(RIGHT * 4.08 + DOWN * 0.08)
        rp_t = rich_zh(r"墨卡托投影（Mercator）", font_size=16, color=C_TEAL, weight="BOLD").move_to(rp.get_top() + DOWN * 0.34)
        rp_e = MathTex(r"X = \varphi,\;\; Y = -\ln\tan\frac{\theta}{2}", font_size=14.5, color=C_MUTED).next_to(rp_t, DOWN, buff=0.07)

        mc = rp.get_center() + DOWN * 0.12
        mw, mh = 3.70, 2.95
        m_box = RoundedRectangle(corner_radius=0.04, width=mw, height=mh, fill_color="#0F172A", fill_opacity=0.90, stroke_color=AXIS_COLOR, stroke_width=1.3).move_to(mc)
        # Vertical meridians + stretched latitude lines (closer near equator, wider near poles!)
        m_grid = VGroup()
        for fx in np.linspace(-0.5, 0.5, 7):
            m_grid.add(Line(mc + np.array([fx * mw, -mh / 2, 0]), mc + np.array([fx * mw, mh / 2, 0]),
                            color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.45))
        for lat_deg in (-65, -45, -25, 0, 25, 45, 65):
            th = np.deg2rad(90.0 - lat_deg)
            yv = -np.log(np.tan(th / 2.0)) / 1.85 * (mh / 2.0)
            m_grid.add(Line(mc + np.array([-mw / 2, yv, 0]), mc + np.array([mw / 2, yv, 0]),
                            color=C_GOLD if lat_deg == 0 else AXIS_COLOR,
                            stroke_width=1.6 if lat_deg == 0 else 0.95,
                            stroke_opacity=0.72 if lat_deg == 0 else 0.40))

        # Wrapped straight NE loxodrome segments (X = phi_0 + tan(beta) * Y) with exact wrap at X = ±mw/2!
        y0 = -1.28
        y1 = y0 + 0.36 * mw  # +0.052
        y2 = y1 + 0.36 * mw  # +1.384 (inside mh/2 = 1.475!)
        lox_segs = VGroup(
            Line(mc + np.array([-mw / 2, y0, 0]), mc + np.array([mw / 2, y1, 0]), color=C_GOLD, stroke_width=3.2),
            Line(mc + np.array([-mw / 2, y1, 0]), mc + np.array([mw / 2, y2, 0]), color=C_GOLD, stroke_width=3.2),
        )
        # Mark constant bearing angle beta against meridian X = 0
        ix_y = 0.5 * (y0 + y1)
        ix_pt = mc + np.array([0.0, ix_y, 0.0])
        ang_line = np.arctan2(y1 - y0, mw)
        beta_arc = Arc(radius=0.38, start_angle=ang_line, angle=np.pi / 2.0 - ang_line, arc_center=ix_pt, color=C_RED, stroke_width=2.6)
        b_txt = MathTex(r"\beta", font_size=16, color=C_RED).move_to(ix_pt + np.array([0.24, 0.44, 0]))
        b_bg = BackgroundRectangle(b_txt, color="#0F172A", fill_opacity=0.85, buff=0.03)
        x_lbl = MathTex(r"\varphi", font_size=15, color=C_MUTED).next_to(m_box, DOWN, buff=0.06).shift(RIGHT * 1.65)
        y_lbl = MathTex(r"Y", font_size=15, color=C_MUTED).next_to(m_box, LEFT, buff=0.06).shift(UP * 1.25)
        rp_ft = rich_zh(r"高纬拉长 $\implies$ 等角航线变直线！", font_size=13, color=C_GOLD).move_to(rp.get_bottom() + UP * 0.28)

        self.play(FadeIn(c1, shift=RIGHT * 0.12), run_time=0.9)
        self.wait(0.85)

        cap = _swap_caption(
            self, cap,
            r"积分 $\int d\theta/\sin\theta = \ln\tan(\theta/2)$：当 $\theta\to 0^+$ 时 $\varphi\to +\infty$，航线将向东绕北极旋转无穷多圈！",
        )
        self.play(FadeIn(c2, shift=RIGHT * 0.12), run_time=0.95)
        self.play(FadeIn(rp, rp_t, rp_e, m_box, m_grid, x_lbl, y_lbl, rp_ft), Create(lox_segs), Create(beta_arc), FadeIn(b_bg, b_txt), run_time=1.15)
        self.wait(0.9)

        cap = _swap_caption(
            self, cap,
            r"但弧长微元 $ds = \sec\beta\,d\theta$ 是常数倍！$\beta = 60^\circ$ 时绕极点转无穷圈，总航程竟刚好等于一个赤道周长 $2\pi$！",
        )
        self.play(FadeIn(c3, shift=RIGHT * 0.12), run_time=0.95)
        self.play(Indicate(s3_in[2], color=C_GOLD, scale_factor=1.04), run_time=0.6)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 10: 应用 3 — 曲面面积定义 2 与坐标无关性严格证明
# ===========================================================================
class Act10AreaDefAndInvariance(Scene):
    def construct(self):
        header = make_header(r"十、应用 3：曲面面积定义与坐标无关性证明")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"参数平面上的微小矩形 $\Delta u \times \Delta v$ 经 $\mathbf{x}$ 近似映为切平面上的微元平行四边形，面积即叉积模长！",
        )

        # Top Definition 2 card
        def_in = VGroup(
            rich_zh(r"定义 2（有界区域的面积 · do Carmo §2-5）", font_size=18, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $R \subset \mathbf{x}(U) \subset S$ 是含于坐标片内的有界区域（$Q = \mathbf{x}^{-1}(R)$ 可测），定义其面积为：",
                font_size=14.5, color=WHITE,
            ),
            MathTex(
                r"A(R) := \iint_Q |\mathbf{x}_u \wedge \mathbf{x}_v|\,du\,dv = \iint_Q \sqrt{EG - F^2}\,du\,dv",
                font_size=21, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w(def_in, 11.8)
        def_card = make_info_card(def_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.13).to_edge(UP, buff=0.88)
        self.play(FadeIn(def_card, shift=DOWN * 0.10), run_time=0.85)

        # Left diagram: Micro-rectangle in Q -> tangent parallelogram on S + second chart \bar{Q}
        lb = RoundedRectangle(
            corner_radius=0.16, width=5.10, height=4.05,
            fill_color=C_PANEL_BG, fill_opacity=0.85, stroke_color=C_BLUE, stroke_width=1.5,
        ).move_to(LEFT * 3.88 + DOWN * 0.72)
        lc = lb.get_center()

        # Bottom-left rectangle in Q
        q_o = lc + np.array([-1.92, -1.28, 0])
        rect_q = Polygon(q_o, q_o + RIGHT * 1.15, q_o + np.array([1.15, 0.82, 0]), q_o + UP * 0.82,
                         color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.25, stroke_width=2.2)
        du_l = MathTex(r"\Delta u", font_size=15, color=C_BLUE_LIGHT).next_to(rect_q, DOWN, buff=0.06)
        dv_l = MathTex(r"\Delta v", font_size=15, color=C_GREEN).next_to(rect_q, LEFT, buff=0.06)
        q_tag = MathTex(r"Q", font_size=16, color=WHITE).move_to(rect_q.get_center())

        # Bottom-right alternative chart \bar{Q}
        qb_o = lc + np.array([0.85, -1.24, 0])
        rect_qb = Polygon(qb_o, qb_o + np.array([0.96, 0.24, 0]), qb_o + np.array([0.62, 0.96, 0]), qb_o + np.array([-0.34, 0.72, 0]),
                          color=C_PURPLE, fill_color=C_PURPLE, fill_opacity=0.24, stroke_width=2.0)
        qb_tag = MathTex(r"\bar{Q}", font_size=16, color="#E9D5FF").move_to(rect_qb.get_center())

        h_arr = Arrow(rect_qb.get_left() + LEFT * 0.02, rect_q.get_right() + RIGHT * 0.04, color=C_TEAL, buff=0.06, stroke_width=2.4, tip_length=0.12)
        h_lbl = MathTex(r"h", font_size=16, color=C_TEAL).next_to(h_arr, UP, buff=0.05)

        # Top micro-parallelogram in T_p(S)
        p_o = lc + np.array([-0.82, 0.44, 0])
        eu = np.array([1.45, 0.26, 0])
        ev = np.array([0.52, 0.86, 0])
        para_s = Polygon(p_o, p_o + eu, p_o + eu + ev, p_o + ev,
                         color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.26, stroke_width=2.4)
        au_s = Arrow(p_o, p_o + eu, color=C_BLUE_LIGHT, buff=0, stroke_width=3.0, tip_length=0.12)
        av_s = Arrow(p_o, p_o + ev, color=C_GREEN, buff=0, stroke_width=3.0, tip_length=0.12)
        au_sl = MathTex(r"\mathbf{x}_u\Delta u", font_size=14.5, color=C_BLUE_LIGHT).move_to(p_o + 0.55 * eu + DOWN * 0.24)
        av_sl = MathTex(r"\mathbf{x}_v\Delta v", font_size=14.5, color=C_GREEN).move_to(p_o + 0.55 * ev + LEFT * 0.46)
        da_txt = MathTex(r"\Delta A \approx |\mathbf{x}_u\wedge\mathbf{x}_v|\Delta u\Delta v", font_size=14.5, color=C_GOLD).move_to(lc + UP * 1.72)

        ax_up = Arrow(rect_q.get_top() + RIGHT * 0.15, p_o + DOWN * 0.10, color=C_BLUE_LIGHT, buff=0.06, stroke_width=2.4, tip_length=0.12)
        ax_ul = MathTex(r"\mathbf{x}", font_size=17, color=C_BLUE_LIGHT).next_to(ax_up, LEFT, buff=0.06)
        ay_up = Arrow(rect_qb.get_top() + LEFT * 0.10, p_o + eu + DOWN * 0.16, color=C_PURPLE, buff=0.06, stroke_width=2.4, tip_length=0.12)
        ay_ul = MathTex(r"\mathbf{y}", font_size=17, color=C_PURPLE).next_to(ay_up, RIGHT, buff=0.06)

        self.play(
            FadeIn(lb, rect_q, du_l, dv_l, q_tag, para_s, da_txt),
            Create(ax_up), FadeIn(ax_ul), Create(au_s), Create(av_s), FadeIn(au_sl, av_sl),
            run_time=1.05,
        )

        # Right side: 4-step rigorous coordinate invariance proof
        rx = 2.82
        rw = 7.22

        st1 = _fixed_w_card(VGroup(
            rich_zh(r"1. 换参数化：设 $R\subset\mathbf{x}(U)\cap\mathbf{y}(V)$，$(u,v)=h(\bar{u},\bar{v})$（$\bar{Q}\to Q$）", font_size=13, color=C_PURPLE, weight="BOLD"),
            MathTex(r"\mathbf{y}_{\bar{u}} = u_{\bar{u}}\mathbf{x}_u + v_{\bar{u}}\mathbf{x}_v,\qquad \mathbf{y}_{\bar{v}} = u_{\bar{v}}\mathbf{x}_u + v_{\bar{v}}\mathbf{x}_v", font_size=16, color=WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06), rw, C_PURPLE, pad_y=0.10)

        st2 = _fixed_w_card(VGroup(
            rich_zh(r"2. 计算叉积（利用 $\mathbf{x}_u\wedge\mathbf{x}_u=\mathbf{0}$ 与反对称性）：", font_size=13, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(
                r"\mathbf{y}_{\bar{u}}\wedge\mathbf{y}_{\bar{v}} = (u_{\bar{u}}v_{\bar{v}} - v_{\bar{u}}u_{\bar{v}})(\mathbf{x}_u\wedge\mathbf{x}_v)"
                r"= \frac{\partial(u,v)}{\partial(\bar{u},\bar{v})}\,(\mathbf{x}_u\wedge\mathbf{x}_v)",
                font_size=16, color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06), rw, C_BLUE_LIGHT, pad_y=0.10)

        st3 = _fixed_w_card(VGroup(
            rich_zh(r"3. 取模长并应用二重积分换元公式（$du\,dv = \left|\tfrac{\partial(u,v)}{\partial(\bar{u},\bar{v})}\right| d\bar{u}\,d\bar{v}$）：", font_size=12.8, color=C_GREEN, weight="BOLD"),
            MathTex(
                r"\iint_{\bar{Q}} |\mathbf{y}_{\bar{u}}\wedge\mathbf{y}_{\bar{v}}|\,d\bar{u}\,d\bar{v}"
                r"= \iint_{\bar{Q}} |\mathbf{x}_u\wedge\mathbf{x}_v|\,\left|\frac{\partial(u,v)}{\partial(\bar{u},\bar{v})}\right|\,d\bar{u}\,d\bar{v}"
                r"= \iint_Q |\mathbf{x}_u\wedge\mathbf{x}_v|\,du\,dv\;\;\blacksquare",
                font_size=15, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06), rw, C_GREEN, pad_y=0.10)

        st4 = _fixed_w_card(VGroup(
            rich_zh(r"注记：紧曲面可挖掉零测曲线（如一条经线）单片积分，或分片求和；§2-8 将讨论内接多面体极限与施瓦茨灯笼反例！", font_size=12.2, color="#CBD5E1"),
        ), rw, C_TEAL, pad_y=0.09)

        VGroup(st1, st2, st3, st4).arrange(DOWN, buff=0.14).move_to(np.array([rx, -0.72, 0]))

        cap = _swap_caption(
            self, cap,
            r"良定义性检验：若换另一张地图 $\mathbf{y}(\bar{u},\bar{v})$，算出的面积会一样吗？只需三步严格验证！",
        )
        self.play(FadeIn(rect_qb, qb_tag), Create(h_arr), FadeIn(h_lbl), Create(ay_up), FadeIn(ay_ul), FadeIn(st1, shift=LEFT * 0.12), run_time=0.95)
        self.wait(0.75)

        self.play(FadeIn(st2, shift=LEFT * 0.12), run_time=0.85)
        self.wait(0.8)

        cap = _swap_caption(
            self, cap,
            r"叉积自然吐出 Jacobian 行列式 $\tfrac{\partial(u,v)}{\partial(\bar{u},\bar{v})}$，取模长后恰好与二重积分换元公式严丝合缝！",
        )
        self.play(FadeIn(st3, shift=LEFT * 0.12), run_time=0.95)
        self.play(Indicate(st3[1][1], color=C_GOLD, scale_factor=1.03), run_time=0.6)
        self.play(FadeIn(st4, shift=LEFT * 0.10), run_time=0.65)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 11: 经典面积精确积分 — 环面 4π²ar + 阿基米德球带等面积定理
# ===========================================================================
class Act11TorusAndArchimedesCalc(Scene):
    def construct(self):
        header = make_header(r"十一、经典面积积分：环面与阿基米德等积定理")
        self.play(FadeIn(header), run_time=0.36)

        cap = _swap_caption(
            self, None,
            r"用刚才证明的公式亲手算两个最著名的面积：环面 $T^2$（do Carmo 例 5）与阿基米德引以为傲的球柱等面积定理！",
        )

        cw, ch = 6.12, 4.96

        # Left card: Torus T^2 surface area (+ concrete numeric plug-in a=3, r=1!)
        t_lines = [
            rich_zh(r"1. 环面 $T^2$ 的表面积（do Carmo 例 5）", font_size=17, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"参数化（挖掉两条零测圆周 $u=0, v=0$，$a > r > 0$）：", font_size=12.5, color=C_MUTED),
            MathTex(r"\mathbf{x}(u,v)=\bigl((a+r\cos v)\cos u,\;(a+r\cos v)\sin u,\;r\sin v\bigr)", font_size=13.2, color=WHITE),
            MathTex(r"\sqrt{EG - F^2} = r(a + r\cos v) > 0", font_size=17, color=C_TEAL),
            MathTex(r"A(T^2) = \int_0^{2\pi}\!\!\int_0^{2\pi} r(a + r\cos v)\,du\,dv", font_size=17, color=WHITE),
            MathTex(r"= 2\pi r \int_0^{2\pi} (a + r\cos v)\,dv = 2\pi r\,\Bigl[av + r\sin v\Bigr]_0^{2\pi}", font_size=16, color=WHITE),
            MathTex(r"A(T^2) = 4\pi^2 a r = (2\pi a)\cdot(2\pi r)", font_size=20, color=C_GOLD),
            rich_zh(r"代入 $a=3,\; r=1$：$A = 4\pi^2(3)(1) = 12\pi^2 \approx 118.4$", font_size=13, color=C_GOLD, weight="BOLD"),
            Line(LEFT * 2.76, RIGHT * 2.76, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"• 帕普斯直觉：大圆周长 $2\pi a \times$ 管截圆周长 $2\pi r$！", font_size=12.5, color=C_GREEN),
            rich_zh(r"• 外侧 $+r\cos v$ 与内侧 $-r\cos v$ 积分精确抵消为 $0$！", font_size=12.2, color="#CBD5E1"),
        ]
        card_l = _top_aligned_card(t_lines, cw, ch, C_BLUE_LIGHT, pad_x=0.26, pad_y=0.20, buff=0.125)

        # Right card: Archimedes Hat-Box Theorem (+ explicit dz=-R sinθ dθ & R=1, z∈[0,0.5] check!)
        a_lines = [
            rich_zh(r"2. 阿基米德「帽子箱」等面积定理", font_size=17, color=C_GOLD, weight="BOLD"),
            rich_zh(r"半径 $R$ 的球面：$E=R^2,\; F=0,\; G=R^2\sin^2\theta$：", font_size=12.5, color=C_MUTED),
            MathTex(r"\sqrt{EG - F^2} = R^2\sin\theta", font_size=17, color=C_GOLD),
            rich_zh(r"两水平面 $z=z_1 < z_2$（$\cos\theta_1=\frac{z_2}{R},\;\cos\theta_2=\frac{z_1}{R}$）：", font_size=12.2, color=C_MUTED),
            MathTex(r"A_{\mathrm{zone}} = 2\pi R^2\int_{\theta_1}^{\theta_2}\sin\theta\,d\theta = 2\pi R^2\bigl[-\cos\theta\bigr]_{\theta_1}^{\theta_2}", font_size=15.5, color=WHITE),
            MathTex(r"= 2\pi R^2(\cos\theta_1 - \cos\theta_2) = 2\pi R\,(z_2 - z_1) = A_{\mathrm{cyl}}!", font_size=15.8, color=C_GREEN),
            MathTex(r"z_1=-R,\; z_2=R \;\Longrightarrow\; A(S^2) = 4\pi R^2", font_size=18, color=C_GOLD),
            rich_zh(r"代入 $R=1,\; z\in[0,\,0.5]$：$A = 2\pi(1)(0.5) = \pi \approx 3.14$", font_size=13, color=C_GOLD, weight="BOLD"),
            Line(LEFT * 2.76, RIGHT * 2.76, color=C_PANEL_BORDER, stroke_width=1.0),
            rich_zh(r"换元 $z = R\cos\theta \;\Rightarrow\; dz = -R\sin\theta\,d\theta$：", font_size=12.5, color=C_PURPLE, weight="BOLD"),
            MathTex(r"dA_{S^2} = R^2\sin\theta\,d\theta\,d\varphi = R\,d\varphi\,|dz| = dA_{C_0}\;\;\blacksquare", font_size=15.8, color="#E9D5FF"),
        ]
        card_r = _top_aligned_card(a_lines, cw, ch, C_GOLD, pad_x=0.26, pad_y=0.20, buff=0.125)

        VGroup(card_l, card_r).arrange(RIGHT, buff=0.34).move_to(DOWN * 0.14)

        # Progressive line-by-line reveal instead of a rushed 7.9s flash!
        self.play(FadeIn(card_l[0]), FadeIn(*card_l[1][:3]), run_time=0.8)
        self.play(FadeIn(card_l[1][3], shift=UP * 0.04), run_time=0.6)
        self.play(FadeIn(card_l[1][4], shift=UP * 0.04), run_time=0.65)
        self.play(FadeIn(card_l[1][5], shift=UP * 0.04), run_time=0.7)
        self.play(FadeIn(card_l[1][6], card_l[1][7], shift=UP * 0.04), run_time=0.8)
        self.play(Indicate(card_l[1][6], color=C_GOLD, scale_factor=1.04), run_time=0.55)
        self.play(FadeIn(*card_l[1][8:], shift=UP * 0.04), run_time=0.7)
        self.wait(1.6)

        cap = _swap_caption(
            self, cap,
            r"兑现 §2-4 的彩蛋！换元 $dz=-R\sin\theta\,d\theta$ 立刻得出 $dA_{S^2}=R\,d\varphi\,|dz|=dA_{C_0}$——阿基米德把它刻在墓碑上！",
        )
        self.play(FadeIn(card_r[0]), FadeIn(*card_r[1][:3]), run_time=0.8)
        self.play(FadeIn(card_r[1][3], card_r[1][4], shift=UP * 0.04), run_time=0.75)
        self.play(FadeIn(card_r[1][5], shift=UP * 0.04), run_time=0.75)
        self.play(FadeIn(card_r[1][6], card_r[1][7], shift=UP * 0.04), run_time=0.8)
        self.play(Indicate(card_r[1][5], color=C_GOLD, scale_factor=1.03), run_time=0.55)
        self.play(FadeIn(*card_r[1][8:], shift=UP * 0.04), run_time=0.8)
        self.wait(2.4)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 13: 制图学彩蛋（保角 vs 保面积）+ 全节 4 卡片总结 + §2-6 定向预告
# ===========================================================================
class Act13FirstFundOutro(Scene):
    def construct(self):
        header = make_header("十三、地图制图启示 · 总结与下节预告")
        self.play(FadeIn(header), run_time=0.36)

        # ---- PART A: Cartography Dilemma (Mercator vs Lambert) ----
        cap = _swap_caption(
            self, None,
            r"回头看本节诞生的两大世界地图投影：墨卡托保角却严重夸大两极面积，兰伯特保面积却严重拉扁两极形状！",
        )

        ml = _top_aligned_card([
            zh("墨卡托投影（保角 / Conformal）", font_size=18, color=C_BLUE_LIGHT, weight="BOLD"),
            MathTex(r"X = \varphi,\qquad Y = -\ln\tan\frac{\theta}{2} \;\;(R=1)", font_size=20, color=WHITE),
            MathTex(r"ds^2 = \sin^2\theta\,(dX^2 + dY^2) \;\; (E=G,\,F=0)", font_size=16, color=C_BLUE_LIGHT),
            rich_zh(r"$\checkmark$ 精确保持一切夹角（等角航线变直线）", font_size=14, color=C_GREEN),
            rich_zh(r"$\times$ 面积放大 $1/\sin^2\theta$（$70^\circ\mathrm{N}$ 格陵兰膨胀 $\approx 8.5\times$！）", font_size=13.0, color=C_RED),
        ], 5.65, 3.15, C_BLUE_LIGHT, pad_x=0.30, pad_y=0.28, buff=0.19).move_to(LEFT * 3.30 + UP * 0.25)

        vs_m = MathTex(r"\text{vs}", font_size=30, color=C_GOLD).move_to(UP * 0.25)

        mr = _top_aligned_card([
            zh("兰伯特投影（等积 / Equal-Area）", font_size=18, color=C_GREEN, weight="BOLD"),
            MathTex(r"X = \varphi,\qquad Z = \cos\theta \;\;(R=1)", font_size=20, color=WHITE),
            MathTex(r"dA_{S^2} = dX\,dZ \;\; (\sqrt{EG-F^2} \equiv 1)", font_size=16, color=C_GREEN),
            rich_zh(r"$\checkmark$ 精确保持一切面积（阿基米德定理！）", font_size=14, color=C_GREEN),
            rich_zh(r"$\times$ 高纬东西拉长、南北压扁（夹角严重畸变！）", font_size=13.5, color=C_RED),
        ], 5.65, 3.15, C_GREEN, pad_x=0.30, pad_y=0.28, buff=0.19).move_to(RIGHT * 3.30 + UP * 0.25)

        foot = rich_zh(
            r"为何没有一张平面地图能同时既保角又保面积？——因为 $K(S^2)=1 \neq 0$（§4-3 高斯绝妙定理揭晓！）",
            font_size=16, color=C_GOLD,
        ).move_to(DOWN * 1.98)
        _fit_w(foot, 11.9)

        self.play(FadeIn(ml, shift=RIGHT * 0.14), FadeIn(vs_m), FadeIn(mr, shift=LEFT * 0.14), run_time=0.95)
        self.play(FadeIn(foot, shift=UP * 0.08), run_time=0.65)
        self.wait(1.9)
        self.play(FadeOut(ml, vs_m, mr, foot), run_time=0.48)

        # ---- PART B: 4-card summary + §2-6 teaser ----
        cards_data = [
            ("1. 第一基本形式", r"ds^2=E\,du^2+2F\,du\,dv+G\,dv^2", "正定矩阵 $EG-F^2>0$\n换坐标 $\\tilde{g} = J_h^T g J_h$", C_GOLD),
            ("2. 经典曲面度量", r"(v^2+a^2)\,du^2+dv^2", "圆柱与平面同度量\n正螺面与球面皆正交", C_BLUE_LIGHT),
            ("3. 弧长与等角航线", r"L = \frac{\pi}{\cos\beta} < \infty", "内蕴测长与夹角公式\n无穷圈绕极却有限长", C_GREEN),
            ("4. 面积与等积定理", r"4\pi^2 a r,\;\; 2\pi R\Delta z", "坐标无关严格证明\n环面与阿基米德球带", C_PURPLE),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_m = zh(title_s, font_size=19, color=col, weight="BOLD")
            m_m = _fit_w(MathTex(math_s, font_size=19, color=WHITE), 2.70)
            d_m = _fit_w(rich_zh(desc_s, font_size=14, color=C_MUTED, aligned_edge=ORIGIN), 2.74)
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
            self, cap,
            r"§2-5 为曲面装上了完整的「内蕴尺子」：仅凭 $E, F, G$ 就统一了弧长、夹角、等角航线与面积！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.44)
        self.wait(0.85)

        teaser_in = VGroup(
            zh("下一节 §2-6：曲面的定向（Orientation of Surfaces）", font_size=22, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"§2-4 埋下的伏笔终于揭晓：换坐标时若 $\det(J_h) < 0$，法向量 $N$ 就会翻面！"
                + "\n"
                + r"能否在整个曲面上连续一致地选出「正面与反面」？走进神奇的单侧曲面——莫比乌斯带！",
                font_size=16, color=WHITE, aligned_edge=ORIGIN,
            ),
        ).arrange(DOWN, buff=0.16)
        _fit_w(teaser_in, 11.4)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.38, pad_y=0.22)
        teaser_card.next_to(cards, DOWN, buff=0.46)

        cap = _swap_caption(
            self, cap,
            r"下一节 §2-6，我们研究曲面的整体定向性，并亲眼看单位法向量绕莫比乌斯带一圈后如何诡异反转！",
        )
        self.play(Indicate(cards[0][2], color=C_GOLD, scale_factor=1.05), run_time=0.55)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
