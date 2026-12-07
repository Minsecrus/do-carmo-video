r"""
do Carmo《曲线与曲面的微分几何》 §2-8 面积的几何定义 — Part 1 (Manim CE 2D)
(A Geometric Definition of Area)

包含 4 幕：
- Act1AreaParadoxIntro:    开篇主标题 + 1D 曲线内接折线 (L(P)<=L(α)) vs 2D 曲面内接多面体 (sup A(P)=+∞) + 四步路线图
- Act2SchwarzDerivation:   施瓦茨灯笼严格推导：俯视圆弦矢高 δ 与侧面直角三角形同步联动 + A_{m,n} 与三种极限机制
- Act4SchwarzWorkedCalc:   【左图右算手算幕】R=1,H=3,n=3,m=8 精确 3-4-5 勾股实算 (15√3 > 6π) + 缩径对照表
- Act5ProjAreaLemma:       核心引理：正交投影面积公式 Area(π(P)) = ∬ cos θ √(EG-F²) du dv + 3-4-5 倾斜平行四边形实算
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
    Write,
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


def _pill(mob, border_color: str = C_PANEL_BORDER, pad_x: float = 0.075, pad_y: float = 0.04) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07,
        width=mob.width + pad_x * 2,
        height=mob.height + pad_y * 2,
        fill_color=BG_COLOR,
        fill_opacity=0.90,
        stroke_color=border_color,
        stroke_width=1.0,
    ).move_to(mob.get_center())
    return VGroup(bg, mob)


# ===========================================================================
# Act 1: 开篇主标题 + 1D 折线逼近 vs 2D 折叠悖论 + 四步路线图
# ===========================================================================
class Act1AreaParadoxIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.48)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-8 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("面积的几何定义", font_size=54, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{A Geometric Definition of Area}", font_size=28, color=C_MUTED)
        divider = Line(LEFT * 4.5, RIGHT * 4.5, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.24).move_to(UP * 0.50)
        hook = rich_zh(
            r"曲线弧长等于内接折线长度的上确界；为何把同样的方法照搬到曲面面积，结果却会爆炸到 $+\infty$？",
            font_size=21,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.44)
        _fit_w(hook, 12.2)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.9,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.86,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.22)
        self.play(FadeIn(en_title, shift=UP * 0.10), Create(divider), run_time=0.62)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.72)
        self.wait(1.4)
        self.play(FadeOut(backdrop, title_group, hook), run_time=0.52)

        # ---- PART B: Side-by-side 1D inscribed polygon (works!) vs 2D accordion fold (explodes!) ----
        header = make_header("一、维度陷阱：从 1D 弧长到 2D 面积")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"1D 曲线由三角不等式保证弦总比弧短；但在 2D 曲面上，内接三角形可以像手风琴一样剧烈折皱！",
        )

        # Left card: 1D semicircle inscribed polygon refining 2 -> 4 -> 8
        l_box = RoundedRectangle(
            corner_radius=0.18, width=5.80, height=4.22,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GREEN, stroke_width=1.6,
        ).move_to(LEFT * 3.22 + UP * 0.06)
        lt = rich_zh(r"1D 曲线：内接折线（$\checkmark$ 总是有效）", font_size=18.0, color=C_GREEN, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.40)
        lc = l_box.get_center() + DOWN * 0.62
        r_semi = 1.62
        semi = Arc(radius=r_semi, start_angle=0, angle=np.pi, arc_center=lc, color=C_BLUE_LIGHT, stroke_width=3.2)

        def _poly_semi(k: int) -> VGroup:
            ang = np.linspace(0, np.pi, k + 1)
            pts = [lc + r_semi * np.array([np.cos(a), np.sin(a), 0.0]) for a in ang]
            segs = VGroup(*[Line(pts[i], pts[i + 1], color=C_GOLD, stroke_width=2.6) for i in range(k)])
            dots = VGroup(*[Dot(p, radius=0.055, color=C_GOLD) for p in pts])
            return VGroup(segs, dots)

        p_poly = _poly_semi(2)
        l_form = _pill(MathTex(r"L(P_2) = 2\sqrt{2} \approx 2.83 < \pi", font_size=15.6, color=C_GOLD), C_GOLD).move_to(lc + UP * 0.24)
        l_verd = rich_zh(r"三角不等式：$L(P)\le L(\alpha) \;\Rightarrow\; L=\sup L(P)$", font_size=13.8, color=C_GREEN, weight="BOLD").move_to(l_box.get_bottom() + UP * 0.42)

        # Right card: 2D vertical cylinder profile with accordion pleated triangles!
        r_box = RoundedRectangle(
            corner_radius=0.18, width=5.80, height=4.22,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.6,
        ).move_to(RIGHT * 3.22 + UP * 0.06)
        rt = rich_zh(r"2D 曲面：内接多面体（$\times$ 施瓦茨悖论！）", font_size=18.0, color=C_RED, weight="BOLD").move_to(r_box.get_top() + DOWN * 0.40)
        rc = r_box.get_center() + DOWN * 0.02

        # Draw vertical cylinder wall on RIGHT (x=R) and chord midpoint on LEFT (x=R-delta), matching Act 2!
        wall_h = 2.02
        gap_line = DashedLine(rc + LEFT * 0.72 + DOWN * (wall_h / 2), rc + LEFT * 0.72 + UP * (wall_h / 2), color=C_MUTED, stroke_width=1.3)
        wall_line = Line(rc + RIGHT * 0.18 + DOWN * (wall_h / 2), rc + RIGHT * 0.18 + UP * (wall_h / 2), color=C_BLUE_LIGHT, stroke_width=3.2)
        g_lbl = MathTex(r"x=R-\delta", font_size=14.5, color=C_MUTED).next_to(gap_line, DOWN, buff=0.08)
        w_lbl = MathTex(r"x=R", font_size=14.5, color=C_BLUE_LIGHT).next_to(wall_line, DOWN, buff=0.08)

        def _zigzag(m_layers: int) -> VGroup:
            ys = np.linspace(-wall_h / 2, wall_h / 2, m_layers + 1)
            pts = [
                rc + np.array([(0.18 if i % 2 == 0 else -0.72), ys[i], 0.0])
                for i in range(m_layers + 1)
            ]
            segs = VGroup(*[Line(pts[i], pts[i + 1], color=C_RED, stroke_width=2.6) for i in range(m_layers)])
            dots = VGroup(*[Dot(p, radius=0.045, color=C_GOLD) for p in pts])
            return VGroup(segs, dots)

        zz = _zigzag(4)
        zz_lbl = _pill(rich_zh(r"$m=4$ 层褶皱", font_size=13.5, color=C_RED), C_RED).move_to(rc + RIGHT * 1.56 + UP * 0.28)
        zz_note = rich_zh(r"虽然 $\delta\to 0$，" + "\n" + r"但 $m\cdot\delta\to\infty$！", font_size=13.0, color=C_GOLD, aligned_edge=ORIGIN).move_to(rc + RIGHT * 1.56 + DOWN * 0.36)
        r_verd = rich_zh(r"法向侧倾：$\sup\,\mathrm{Area}(P) = +\infty$（发散）", font_size=13.6, color=C_RED, weight="BOLD").move_to(r_box.get_bottom() + UP * 0.42)

        self.play(
            FadeIn(l_box, lt, semi, p_poly, l_form, l_verd),
            FadeIn(r_box, rt, wall_line, gap_line, w_lbl, g_lbl, zz, zz_lbl, zz_note, r_verd),
            run_time=0.85,
        )
        self.wait(0.45)

        # Refine 1D (2 -> 4 -> 8) while crinkling 2D (4 -> 10 -> 20) simultaneously!
        for k, f_str, m_l in [
            (4, r"L(P_4) \approx 3.06 < \pi", 10),
            (8, r"L(P_8) \approx 3.12 \to \pi", 20),
        ]:
            np_poly = _poly_semi(k)
            nf = _pill(MathTex(f_str, font_size=16.5, color=C_GOLD), C_GOLD).move_to(lc + UP * 0.24)
            nzz = _zigzag(m_l)
            nzl = _pill(rich_zh(rf"$m={m_l}$ 层狂褶！", font_size=13.5, color=C_RED), C_RED).move_to(rc + RIGHT * 1.56 + UP * 0.28)
            self.play(
                p_poly.animate.become(np_poly),
                l_form.animate.become(nf),
                zz.animate.become(nzz),
                zz_lbl.animate.become(nzl),
                run_time=0.85,
            )
            self.wait(0.35)

        self.wait(0.8)
        self.play(
            FadeOut(l_box, lt, semi, p_poly, l_form, l_verd, r_box, rt, wall_line, gap_line, w_lbl, g_lbl, zz, zz_lbl, zz_note, r_verd),
            run_time=0.45,
        )

        # ---- PART C: 4-step Roadmap ----
        cap = _swap_caption(
            self,
            cap,
            r"本节四步走：剖析施瓦茨灯笼 $\to$ 建立正交投影引理 $\to$ 严证 do Carmo 几何面积定理 $\to$ 贯通管状体积公式！",
        )
        steps_data = [
            ("STEP 1", "施瓦茨灯笼悖论", r"A_{m,n} \to 2\pi RH,\; L,\; +\infty", r"三种极限与 3-4-5 实算" + "\n" + r"3D 折纸灯笼直击", C_RED),
            ("STEP 2", "正交投影引理", r"\iint_Q \cos\theta\sqrt{EG-F^2}\,du\,dv", r"投影必缩面积 ($\cos\theta\le 1$)" + "\n" + r"3-4-5 斜面实算检验", C_BLUE_LIGHT),
            ("STEP 3", "几何面积主定理", r"\lim_{\|\mathcal{P}\|\to 0}\sum \mathrm{Area}(\pi_i(R_i))", r"一致连续性 4 步严证" + "\n" + r"球冠 $z\ge\frac{4}{5}$ 手算验算", C_GOLD),
            ("STEP 4", "修复与三大等价", r"\lim_{\varepsilon\to 0}\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon}", r"法向收敛 · 管状体积" + "\n" + r"第二章全景大收官", C_PURPLE),
        ]
        cards = VGroup()
        for tag_s, name_s, eq_s, desc_s, col in steps_data:
            box = RoundedRectangle(
                corner_radius=0.18, width=3.02, height=3.18,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            tag_m = MathTex(rf"\text{{{tag_s}}}", font_size=18, color=col).move_to(box.get_top() + DOWN * 0.38)
            name_m = _fit_w(zh(name_s, font_size=18.5, color=WHITE, weight="BOLD"), 2.66).next_to(tag_m, DOWN, buff=0.16)
            eq_m = _fit_w(MathTex(eq_s, font_size=18.5, color=col), 2.66).move_to(box.get_center() + DOWN * 0.12)
            desc_m = _fit_w(rich_zh(desc_s, font_size=13.2, color=C_MUTED, aligned_edge=ORIGIN), 2.66).move_to(box.get_bottom() + UP * 0.56)
            cards.add(VGroup(box, tag_m, name_m, eq_m, desc_m))
        cards.arrange(RIGHT, buff=0.28).move_to(UP * 0.14)

        for idx, card in enumerate(cards):
            self.play(FadeIn(card, shift=UP * 0.18), run_time=0.38)
            if idx < 3:
                arr = Arrow(cards[idx].get_right(), cards[idx + 1].get_left(), buff=0.05, color=C_MUTED, stroke_width=2.0, tip_length=0.14)
                self.play(FadeIn(arr), run_time=0.12)

        self.wait(1.4)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 2: 施瓦茨灯笼（Schwarz Lantern）精确几何推导与三种极限机制
# ===========================================================================
class Act2SchwarzDerivation(Scene):
    def construct(self):
        header = make_header(r"二、施瓦茨灯笼：$A_{m,n}$ 精确公式与三种极限")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"把半径 $R$、高 $H$ 的圆柱竖切 $m$ 层、横分 $n$ 份且奇偶层错开半步 $\tfrac{\pi}{n}$，共得 $2mn$ 个全等等腰三角形！",
        )

        # ---- Left (~50%): Top view (chord b & sagitta delta) + Side view right triangle (H/m, delta, h_Delta) ----
        l_top = RoundedRectangle(
            corner_radius=0.16, width=5.68, height=2.28,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE_LIGHT, stroke_width=1.5,
        ).move_to(LEFT * 3.44 + UP * 1.18)
        lt_t = rich_zh(r"俯视图（$z=0$）：弦长 $b$ 与矢高 $\delta$", font_size=14.4, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_top.get_top() + DOWN * 0.27)

        oc = l_top.get_center() + LEFT * 1.18 + DOWN * 0.16
        rr = 1.12
        ang = np.deg2rad(32.0)  # Compact sector: stays well below panel title AND well above bottom border!
        arc_c = Arc(radius=rr, start_angle=-ang * 1.10, angle=ang * 2.20, arc_center=oc, color=C_BLUE_LIGHT, stroke_width=2.7)
        pA = oc + rr * np.array([np.cos(-ang), np.sin(-ang), 0.0])
        pB = oc + rr * np.array([np.cos(+ang), np.sin(+ang), 0.0])
        pM = 0.5 * (pA + pB)
        pC_proj = oc + RIGHT * rr

        rad_top = Line(oc, pB, color=C_MUTED, stroke_width=1.4)
        rad_mid = DashedLine(oc, pM, color=C_MUTED, stroke_width=1.2)
        chord_ab = Line(pA, pB, color=C_GOLD, stroke_width=3.5)
        sag_line = Line(pM, pC_proj, color=C_RED, stroke_width=4.0)
        dot_A = Dot(pA, radius=0.052, color=C_GOLD)
        dot_B = Dot(pB, radius=0.052, color=C_GOLD)
        dot_M = Dot(pM, radius=0.048, color=WHITE)
        dot_C = Dot(pC_proj, radius=0.055, color=C_GREEN)

        ang_arc = Arc(radius=0.38, start_angle=0, angle=ang, arc_center=oc, color=C_GOLD, stroke_width=1.7)
        ang_lbl = MathTex(r"\tfrac{\pi}{n}", font_size=14, color=C_GOLD).move_to(oc + np.array([0.55, 0.17, 0.0]))
        r_lbl = MathTex("R", font_size=14, color=C_MUTED).move_to(0.5 * (oc + pB) + UP * 0.14 + LEFT * 0.08)
        a_lbl = MathTex("A", font_size=13.5, color=C_GOLD).next_to(dot_A, LEFT, buff=0.06)
        b_pt_lbl = MathTex("B", font_size=13.5, color=C_GOLD).next_to(dot_B, LEFT, buff=0.06).shift(UP * 0.02)
        m_lbl = MathTex("M", font_size=13.0, color=WHITE).move_to(dot_M.get_center() + LEFT * 0.17 + DOWN * 0.14)
        c_lbl = MathTex(r"C'", font_size=13.0, color=C_GREEN).next_to(dot_C, RIGHT, buff=0.06).shift(DOWN * 0.06)

        d_lbl = _pill(MathTex(r"\delta=R(1-\cos\tfrac{\pi}{n})", font_size=11.6, color=C_RED), C_RED, pad_x=0.05, pad_y=0.025).move_to(l_top.get_center() + RIGHT * 1.48 + UP * 0.24)
        d_lead = DashedLine(0.5 * (pM + pC_proj) + UP * 0.04, d_lbl.get_left(), color=C_RED, stroke_width=1.05)
        b_lbl = _pill(MathTex(r"b=2R\sin\tfrac{\pi}{n}", font_size=11.8, color=C_GOLD), C_GOLD, pad_x=0.05, pad_y=0.025).move_to(l_top.get_center() + RIGHT * 1.48 + DOWN * 0.42)
        b_lead = DashedLine(pA + UP * 0.20, b_lbl.get_left(), color=C_GOLD, stroke_width=1.05)

        # Bottom-left box: Side-view right triangle (H/m, delta, h_Delta) + normal tilt angle theta!
        l_bot = RoundedRectangle(
            corner_radius=0.16, width=5.68, height=2.28,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.5,
        ).move_to(LEFT * 3.44 + DOWN * 1.28)
        lb_t = rich_zh(r"侧视图（过 $M,C$ 径向截面）：斜高 $h_\Delta$ 与倾角 $\theta$", font_size=14.0, color=C_RED, weight="BOLD").move_to(l_bot.get_top() + DOWN * 0.27)

        t_M = l_bot.get_center() + LEFT * 1.15 + DOWN * 0.72
        t_Cp = t_M + RIGHT * 1.95
        t_C = t_Cp + UP * 1.24
        side_d = Line(t_M, t_Cp, color=C_RED, stroke_width=3.8)
        side_h = Line(t_Cp, t_C, color=C_GREEN, stroke_width=3.6)
        side_s = Line(t_M, t_C, color=C_GOLD, stroke_width=4.0)
        ra = VGroup(
            Line(t_Cp + LEFT * 0.16, t_Cp + LEFT * 0.16 + UP * 0.16, color=WHITE, stroke_width=1.5),
            Line(t_Cp + UP * 0.16, t_Cp + LEFT * 0.16 + UP * 0.16, color=WHITE, stroke_width=1.5),
        )
        sd_lbl = MathTex(r"\delta", font_size=17, color=C_RED).next_to(side_d, DOWN, buff=0.06)
        sh_lbl = MathTex(r"\tfrac{H}{m}", font_size=17, color=C_GREEN).next_to(side_h, RIGHT, buff=0.08)
        ss_lbl = _pill(MathTex(r"h_\Delta", font_size=16, color=C_GOLD), C_GOLD, pad_x=0.05, pad_y=0.025).move_to(0.5 * (t_M + t_C) + LEFT * 0.36 + UP * 0.18)

        # Normal vectors at upper-mid slant edge so purple nu_Delta clears bottom red delta leg cleanly!
        mid_s = 0.42 * t_M + 0.58 * t_C
        n_cyl = Arrow(mid_s, mid_s + RIGHT * 0.56, buff=0, color=C_BLUE_LIGHT, stroke_width=2.5, tip_length=0.10)
        nu_dir = np.array([1.24, -1.95, 0.0])
        nu_dir = nu_dir / np.linalg.norm(nu_dir)
        n_tri = Arrow(mid_s, mid_s + 0.56 * nu_dir, buff=0, color=C_PURPLE, stroke_width=2.5, tip_length=0.10)
        th_n_arc = Arc(radius=0.28, start_angle=0.0, angle=-np.arctan2(1.95, 1.24), arc_center=mid_s, color=C_GOLD, stroke_width=1.7)
        nc_lbl = MathTex("N", font_size=13.0, color=C_BLUE_LIGHT).next_to(n_cyl.get_end(), UP, buff=0.04)
        nt_lbl = MathTex(r"\nu_\Delta", font_size=13.0, color="#DFB6FF").next_to(n_tri.get_end(), RIGHT, buff=0.05).shift(UP * 0.04)
        n_tag = rich_zh(r"法向夹角 $\theta_{m,n}$：" + "\n" + r"$\tan\theta=\frac{m\delta}{H}$", font_size=12.4, color="#DFB6FF", aligned_edge=LEFT).move_to(l_bot.get_center() + RIGHT * 1.92 + DOWN * 0.06)

        # ---- Right (~47%): Complete step-by-step derivation & 3 limit regimes ----
        rw = 6.32
        rx = RIGHT * 3.12

        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"1. 单个等腰三角形 $\Delta$（底 $b$，斜高 $h_\Delta$，$MC\perp AB$）", font_size=13.8, color=C_GOLD, weight="BOLD"),
                MathTex(r"\delta = R\big(1-\cos\tfrac{\pi}{n}\big) = 2R\sin^2\tfrac{\pi}{2n},\qquad b = 2R\sin\tfrac{\pi}{n}", font_size=15.6, color=WHITE),
                MathTex(r"h_\Delta = \sqrt{\frac{H^2}{m^2} + \delta^2} = \sqrt{\frac{H^2}{m^2} + 4R^2\sin^4\tfrac{\pi}{2n}}", font_size=15.8, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GOLD, pad_y=0.09,
        )

        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"2. 乘以 $2mn$ 个全等三角形（将 $m$ 收入根号内！）", font_size=13.8, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(
                    r"A_{m,n} = 2mn\cdot\tfrac{1}{2}bh_\Delta = 2nR\sin\tfrac{\pi}{n}\sqrt{H^2 + 4R^2m^2\sin^4\tfrac{\pi}{2n}}",
                    font_size=15.4, color=C_BLUE_LIGHT,
                ),
                rich_zh(r"直径检查：$b\le\tfrac{2\pi R}{n}\to 0,\;\; h_\Delta\le\tfrac{H}{m}+\tfrac{\pi^2 R}{2n^2}\to 0 \Rightarrow \mathrm{diam}(\Delta)\to 0$", font_size=12.0, color=C_MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_BLUE_LIGHT, pad_y=0.09,
        )

        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"3. 渐近分析（$\sin\tfrac{\pi}{2n}\sim\tfrac{\pi}{2n} \Rightarrow 4m^2\sin^4\tfrac{\pi}{2n}\sim\tfrac{\pi^4}{4}(\tfrac{m}{n^2})^2$）", font_size=13.2, color=C_RED, weight="BOLD"),
                rich_zh(r"① $\tfrac{m}{n^2}\to 0$（如 $m=n$）：$\theta\to 0$，$A_{m,n}\to 2\pi RH$（真面积！）", font_size=12.8, color=C_GREEN),
                rich_zh(r"② $\tfrac{m}{n^2}\to c>0$（如 $m=cn^2$）：$A_{m,n}\to 2\pi R\sqrt{H^2+\tfrac{\pi^4 R^2 c^2}{4}}$", font_size=12.6, color=C_GOLD),
                rich_zh(r"③ $\tfrac{m}{n^2}\to +\infty$（如 $m=n^3$）：$\theta\to\tfrac{\pi}{2}$，$A_{m,n}\to +\infty$！", font_size=12.8, color=C_RED, weight="BOLD"),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.065),
            rw, C_RED, pad_y=0.10,
        )

        c4 = _fixed_w_card(
            VGroup(
                rich_zh(
                    r"本质病根：虽然每个三角形都缩成点且紧贴圆柱，但只要 $m\gtrsim n^2$，三角形法向 $\nu_\Delta$ 就不收敛于圆柱法向 $N$！",
                    font_size=12.6, color="#DFB6FF",
                ),
            ),
            rw, C_PURPLE, pad_y=0.085,
        )
        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.11).move_to(rx + DOWN * 0.05)

        self.play(
            FadeIn(l_top, lt_t, arc_c, rad_top, rad_mid, chord_ab, sag_line, dot_A, dot_B, dot_M, dot_C, ang_arc, ang_lbl, r_lbl, a_lbl, b_pt_lbl, m_lbl, c_lbl, b_lead, b_lbl, d_lead, d_lbl),
            run_time=0.85,
        )
        self.play(
            FadeIn(l_bot, lb_t, side_d, side_h, side_s, ra, sd_lbl, sh_lbl, ss_lbl, th_n_arc, n_cyl, n_tri, nc_lbl, nt_lbl, n_tag),
            FadeIn(c1, shift=LEFT * 0.12),
            run_time=0.85,
        )
        cap = _swap_caption(
            self,
            cap,
            r"关键在于 $m$ 与 $n^2$ 的赛跑：矢高 $\delta \sim \tfrac{\pi^2 R}{2n^2}$ 是 $n^{-2}$ 量级，乘上层数 $m$ 后变成 $m/n^2$！",
        )
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.80)
        self.play(Indicate(c2[1][1], color=C_BLUE_LIGHT, scale_factor=1.03), run_time=0.48)
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.88)
        self.play(FadeIn(c4, shift=LEFT * 0.12), run_time=0.68)
        self.wait(1.7)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 4: 【左图右算 · 数-色-形强绑定】3-4-5 勾股实算 + 缩径对照表
# ===========================================================================
class Act4SchwarzWorkedCalc(Scene):
    def construct(self):
        header = make_header(r"四、代入实算：3-4-5 勾股灯笼与缩径数值表")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"代入心算友好参数 $R=1, H=3, n=3, m=8$——竟直接蹦出一个精确的 $3\text{-}4\text{-}5$ 勾股直角三角形！",
        )

        # ---- PART A: Left exact 3-4-5 triangle + Right step-by-step calculation ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=5.95, height=4.72,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_GOLD, stroke_width=1.55,
        ).move_to(LEFT * 3.30 + DOWN * 0.04)
        lt = rich_zh(r"径向剖面：$R=1,\; H=3,\; n=3,\; m=8$", font_size=15.4, color=C_GOLD, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        # Draw exact 4:3:5 right triangle (horizontal 4/8 = 1/2, vertical 3/8, hypotenuse 5/8)
        pM = l_box.get_center() + LEFT * 1.55 + DOWN * 0.72
        unit = 3.20 / 4.0  # 4 parts -> 3.20 units wide, 3 parts -> 2.40 units tall!
        pCp = pM + RIGHT * (4.0 * unit)
        pC = pCp + UP * (3.0 * unit)

        e_d = Line(pM, pCp, color=C_RED, stroke_width=4.6)
        e_h = Line(pCp, pC, color=C_GREEN, stroke_width=4.6)
        e_s = Line(pM, pC, color=C_GOLD, stroke_width=5.0)
        tri_fill = Polygon(pM, pCp, pC, fill_color=C_GOLD, fill_opacity=0.12, stroke_width=0)
        ra = VGroup(
            Line(pCp + LEFT * 0.22, pCp + LEFT * 0.22 + UP * 0.22, color=WHITE, stroke_width=1.8),
            Line(pCp + UP * 0.22, pCp + LEFT * 0.22 + UP * 0.22, color=WHITE, stroke_width=1.8),
        )
        # Angle theta at C (between vertical side H/m and hypotenuse h_Delta!)
        th_arc = Arc(radius=0.58, start_angle=-np.pi / 2, angle=-np.arctan2(4.0, 3.0), arc_center=pC, color=C_PURPLE, stroke_width=2.6)
        th_lbl = _pill(MathTex(r"\theta\;\;(\cos\theta=\tfrac{3}{5})", font_size=12.6, color="#DFB6FF"), C_PURPLE, pad_x=0.055, pad_y=0.03).move_to(pC + LEFT * 1.18 + DOWN * 0.22)

        lbl_d = _pill(MathTex(r"\delta = 1-\cos 60^\circ = \tfrac{1}{2} = \tfrac{4}{8}", font_size=14.0, color=C_RED), C_RED).next_to(e_d, DOWN, buff=0.14)
        lbl_h = _pill(MathTex(r"\tfrac{H}{m}=\tfrac{3}{8}", font_size=14.2, color=C_GREEN), C_GREEN).next_to(e_h, RIGHT, buff=0.10)
        lbl_s = _pill(MathTex(r"h_\Delta=\tfrac{5}{8}", font_size=15.0, color=C_GOLD), C_GOLD).move_to(0.5 * (pM + pC) + LEFT * 0.56 + UP * 0.26)
        lf = rich_zh(r"斜高比层高拉长了 $\sec\theta = \tfrac{5}{3} \approx 1.67\times$！", font_size=13.2, color=C_GOLD, weight="BOLD").move_to(l_box.get_bottom() + UP * 0.28)

        rw = 6.08
        rx = RIGHT * 3.24
        s1 = _fixed_w_card(
            VGroup(
                rich_zh(r"① 真实圆柱侧面积（对照基准）", font_size=14.2, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(r"A_{\mathrm{cyl}} = 2\pi R H = 2\pi(1)(3) = 6\pi \approx 18.85", font_size=17.5, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_BLUE_LIGHT, pad_y=0.10,
        )
        s2 = _fixed_w_card(
            VGroup(
                rich_zh(r"② 正三角形截面（$n=3 \Rightarrow \tfrac{\pi}{3}=60^\circ$）", font_size=14.2, color=C_RED, weight="BOLD"),
                MathTex(r"b = 2\sin 60^\circ = \sqrt{3},\qquad \delta = 1 - \cos 60^\circ = \tfrac{1}{2} = \tfrac{4}{8}", font_size=16.2, color=WHITE),
                MathTex(r"\tfrac{H}{m} = \tfrac{3}{8} \;\Longrightarrow\; h_\Delta = \sqrt{\big(\tfrac{3}{8}\big)^2+\big(\tfrac{4}{8}\big)^2} = \tfrac{5}{8}", font_size=16.5, color=C_GOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_RED, pad_y=0.10,
        )
        s3 = _fixed_w_card(
            VGroup(
                rich_zh(r"③ 共 $2mn = 2\times 8\times 3 = 48$ 个全等三角形", font_size=14.2, color=C_GOLD, weight="BOLD"),
                MathTex(r"\mathrm{Area}(\Delta) = \tfrac{1}{2}\cdot\sqrt{3}\cdot\tfrac{5}{8} = \tfrac{5\sqrt{3}}{16}", font_size=16.8, color=WHITE),
                MathTex(r"A_{8,3} = 48\cdot\tfrac{5\sqrt{3}}{16} = 15\sqrt{3} \approx 25.98 > 6\pi \approx 18.85", font_size=16.6, color=C_RED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GOLD, pad_y=0.10,
        )
        s4 = _fixed_w_card(
            VGroup(
                rich_zh(r"④ 直接代入总公式验算（同样出现 $\sqrt{9+16}=5$）", font_size=13.8, color=C_GREEN, weight="BOLD"),
                MathTex(r"A_{8,3} = 2(3)\tfrac{\sqrt{3}}{2}\sqrt{3^2+4(64)\big(\tfrac{1}{2}\big)^4} = 3\sqrt{3}\sqrt{9+16} = 15\sqrt{3}", font_size=15.5, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_GREEN, pad_y=0.095,
        )
        rhs = VGroup(s1, s2, s3, s4).arrange(DOWN, buff=0.12).move_to(rx + DOWN * 0.04)

        part_a = VGroup(l_box, lt, tri_fill, e_d, e_h, e_s, ra, th_arc, th_lbl, lbl_d, lbl_h, lbl_s, lf, rhs)
        self.play(FadeIn(l_box, lt, tri_fill, s1), run_time=0.68)
        self.play(Create(e_d), FadeIn(lbl_d), Create(e_h), FadeIn(lbl_h, ra), FadeIn(s2), run_time=0.85)
        self.play(Create(e_s), FadeIn(lbl_s, th_arc, th_lbl, lf), FadeIn(s3), run_time=0.85)
        self.play(FadeIn(s4), run_time=0.68)
        self.play(Indicate(s3[1][2], color=C_RED, scale_factor=1.04), run_time=0.50)
        self.wait(1.3)
        self.play(FadeOut(part_a), run_time=0.45)

        # ---- PART B: Shrinking-diameter exact numerical table (R=1, H=1, true area 2*pi = 6.283) ----
        cap = _swap_caption(
            self,
            cap,
            r"再看单位圆柱（$R=1, H=1$，真面积 $2\pi\approx 6.283$）：随着 $n$ 翻倍且每个三角形直径 $\to 0$，三条路径天差地别！",
        )

        tbl_box = RoundedRectangle(
            corner_radius=0.18, width=11.8, height=4.15,
            fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=C_BLUE_LIGHT, stroke_width=1.6,
        ).move_to(DOWN * 0.02)
        tbl_title = rich_zh(r"单位圆柱 $R=1,\; H=1$（真面积 $2\pi \approx 6.283$）：三种加密策略精确数值表", font_size=17.0, color=C_GOLD, weight="BOLD").move_to(tbl_box.get_top() + DOWN * 0.42)

        col_xs = [-4.35, -1.65, 1.35, 4.30]
        headers = [
            rich_zh(r"周向份数 $n$", font_size=15.0, color=WHITE, weight="BOLD"),
            rich_zh(r"良好：$m=n$", font_size=15.0, color=C_GREEN, weight="BOLD"),
            rich_zh(r"临界：$m=n^2$", font_size=15.0, color=C_GOLD, weight="BOLD"),
            rich_zh(r"爆炸：$m=n^3$", font_size=15.0, color=C_RED, weight="BOLD"),
        ]
        rows_data = [
            (r"n = 6", r"7.698", r"29.554", r"173.73"),
            (r"n = 12", r"6.711", r"31.105", r"365.80"),
            (r"n = 24", r"6.396", r"31.503", r"740.99"),
            (r"n \to \infty", r"2\pi \approx 6.283", r"2\pi\sqrt{1+\tfrac{\pi^4}{4}} \approx 31.636", r"+\infty"),
        ]
        row_ys = [0.95, 0.25, -0.35, -0.95, -1.58]

        hdr_grp = VGroup()
        for cx, hm in zip(col_xs, headers):
            hm.move_to(np.array([cx, row_ys[0], 0.0]))
            hdr_grp.add(hm)
        h_rule = Line(LEFT * 5.45 + UP * 0.62, RIGHT * 5.45 + UP * 0.62, color=C_PANEL_BORDER, stroke_width=1.4)
        h_rule2 = Line(LEFT * 5.45 + DOWN * 1.24, RIGHT * 5.45 + DOWN * 1.24, color=C_GOLD, stroke_width=1.5)

        row_grps = []
        col_colors = [C_BLUE_LIGHT, C_GREEN, C_GOLD, C_RED]
        for r_idx, vals in enumerate(rows_data):
            rg = VGroup()
            for cx, vs, vc in zip(col_xs, vals, col_colors):
                fs = 18.0 if r_idx == 3 else 20.0
                mm = _fit_w(MathTex(vs, font_size=fs, color=vc), 2.75).move_to(np.array([cx, row_ys[r_idx + 1], 0.0]))
                rg.add(mm)
            row_grps.append(rg)

        self.play(FadeIn(tbl_box, tbl_title, hdr_grp, h_rule, h_rule2), run_time=0.75)
        for rg in row_grps:
            self.play(FadeIn(rg, shift=UP * 0.08), run_time=0.45)
        self.play(Indicate(row_grps[3][1], color=C_GREEN), Indicate(row_grps[3][2], color=C_GOLD), Indicate(row_grps[3][3], color=C_RED), run_time=0.70)
        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.55)


# ===========================================================================
# Act 5: 核心引理 — 正交投影面积公式 + 3-4-5 斜面平行四边形动态实算
# ===========================================================================
class Act5ProjAreaLemma(Scene):
    def construct(self):
        header = make_header(r"五、核心引理：正交投影面积必乘 $\cos\theta$")
        self.play(FadeIn(header), run_time=0.34)
        cap = _swap_caption(
            self,
            None,
            r"既然内接多面体会因侧倾把面积「吹大」，do Carmo 反其道而行：把曲面小片正交投影到切平面上！",
        )

        # ---- Left (~50%): Dynamic tilted segment/slab projecting onto horizontal plane (starts at exact 3-4-5 slope!) ----
        l_box = RoundedRectangle(
            corner_radius=0.17, width=5.88, height=4.74,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE_LIGHT, stroke_width=1.55,
        ).move_to(LEFT * 3.34 + DOWN * 0.04)
        lt = rich_zh(r"纵截面：倾斜小片 $\to$ 水平面 $\Pi$ 正交投影", font_size=15.2, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.34)

        base_left = l_box.get_center() + LEFT * 1.48 + DOWN * 1.24
        base_len = 1.60  # Represents length 1.0 in math (slab_len = 2.00 stays well below title even at theta = 60 deg!)
        plane_line = Line(base_left + LEFT * 0.55, base_left + RIGHT * 3.32, color=C_MUTED, stroke_width=2.2)
        pi_lbl = MathTex(r"\Pi\,(xy)", font_size=15.0, color=C_MUTED).next_to(plane_line.get_right(), UP, buff=0.06).shift(LEFT * 0.25)

        # Fixed slab length = 5/4 (exact 3-4-5 when cos theta = 4/5 -> projected length = 1!)
        slab_len = base_len * 1.25
        th_trk = ValueTracker(np.arccos(0.8))  # Start at exact cos(theta) = 4/5 (36.87 deg)!

        def _build_proj() -> VGroup:
            th = th_trk.get_value()
            p0 = base_left + UP * 0.52
            p1 = p0 + slab_len * np.array([np.cos(th), np.sin(th), 0.0])
            q0 = np.array([p0[0], base_left[1], 0.0])
            q1 = np.array([p1[0], base_left[1], 0.0])
            shade = Polygon(q0, q1, p1, p0, fill_color=C_BLUE, fill_opacity=0.12, stroke_width=0)
            drop0 = DashedLine(p0, q0, color=C_TEAL, stroke_width=1.5)
            drop1 = DashedLine(p1, q1, color=C_TEAL, stroke_width=1.5)
            slab = Line(p0, p1, color=C_GOLD, stroke_width=5.6)
            proj = Line(q0, q1, color=C_GREEN, stroke_width=5.6)
            # Unit normals at midpoint of slab: N (purple) & N_0 (blue_light, vertical)
            pm = 0.5 * (p0 + p1)
            n_len = 0.68
            n0_a = Arrow(pm, pm + UP * n_len, buff=0, color=C_BLUE_LIGHT, stroke_width=2.6, tip_length=0.11)
            n_dir = np.array([-np.sin(th), np.cos(th), 0.0])
            n_a = Arrow(pm, pm + n_len * n_dir, buff=0, color=C_PURPLE, stroke_width=2.6, tip_length=0.11)
            n0_l = MathTex("N_0", font_size=14.0, color=C_BLUE_LIGHT).next_to(n0_a.get_end(), RIGHT, buff=0.09)
            nl = MathTex("N", font_size=14.0, color="#DFB6FF").next_to(n_a.get_end(), LEFT, buff=0.09)
            a_lbl = _pill(MathTex(r"A=\tfrac{5}{4}", font_size=12.6, color=C_GOLD), C_GOLD, pad_x=0.048, pad_y=0.025).next_to(p1, RIGHT, buff=0.10)
            pr_lbl = _pill(MathTex(r"A_{\mathrm{proj}}=A\cos\theta", font_size=12.2, color=C_GREEN), C_GREEN, pad_x=0.048, pad_y=0.025).move_to(0.5 * (q0 + q1) + DOWN * 0.34)
            return VGroup(shade, drop0, drop1, slab, proj, n0_a, n_a, n0_l, nl, a_lbl, pr_lbl)

        proj_dyn = always_redraw(_build_proj)

        deg_nm = DecimalNumber(float(np.rad2deg(np.arccos(0.8))), num_decimal_places=1, font_size=16.5, color=C_GOLD)
        cos_nm = DecimalNumber(0.80, num_decimal_places=2, font_size=16.5, color="#DFB6FF")
        ap_nm = DecimalNumber(1.00, num_decimal_places=2, font_size=16.5, color=C_GREEN)
        grp_deg = VGroup(MathTex(r"\theta=", font_size=15.8, color=C_GOLD), deg_nm, MathTex(r"^\circ", font_size=15.8, color=C_GOLD)).arrange(RIGHT, buff=0.03)
        grp_cos = VGroup(MathTex(r"\cos\theta=", font_size=15.8, color="#DFB6FF"), cos_nm).arrange(RIGHT, buff=0.04)
        grp_ap = VGroup(MathTex(r"A_{\mathrm{proj}}=\tfrac{5}{4}\cos\theta=", font_size=15.0, color=C_GREEN), ap_nm).arrange(RIGHT, buff=0.04)
        readout = VGroup(
            grp_deg,
            MathTex(r"|", font_size=15.5, color=C_MUTED),
            grp_cos,
            MathTex(r"|", font_size=15.5, color=C_MUTED),
            grp_ap,
        ).arrange(RIGHT, buff=0.14).move_to(l_box.get_bottom() + UP * 0.27)
        _fit_w(readout, 5.56)
        deg_nm.add_updater(lambda d: d.set_value(float(np.rad2deg(th_trk.get_value()))))
        cos_nm.add_updater(lambda d: d.set_value(float(np.cos(th_trk.get_value()))))
        ap_nm.add_updater(lambda d: d.set_value(float(1.25 * np.cos(th_trk.get_value()))))

        # ---- Right (~46%): Rigorous Jacobian proof of Projection Lemma ----
        rw = 6.18
        rx = RIGHT * 3.18

        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"1. 设 $\pi:\mathbb{R}^3\to\Pi$ 为向平面 $\Pi$（单位法向 $N_0$）的正交投影", font_size=13.6, color=C_BLUE_LIGHT, weight="BOLD"),
                rich_zh(r"取右手标准正交基 $\{e_1,e_2,N_0\}$（$e_1,e_2\in\Pi,\; e_1\wedge e_2=N_0$）：", font_size=12.8, color=C_MUTED),
                MathTex(r"(\pi\circ\mathbf{x})(u,v) = \big(\langle\mathbf{x},e_1\rangle,\;\langle\mathbf{x},e_2\rangle\big)", font_size=17.0, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_BLUE_LIGHT, pad_y=0.095,
        )

        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"2. 计算二维 Jacobian 行列式（混合积恒等式！）", font_size=13.8, color=C_PURPLE, weight="BOLD"),
                MathTex(
                    r"\det\begin{pmatrix}\langle\mathbf{x}_u,e_1\rangle & \langle\mathbf{x}_v,e_1\rangle\\ \langle\mathbf{x}_u,e_2\rangle & \langle\mathbf{x}_v,e_2\rangle\end{pmatrix}"
                    r"= \langle\mathbf{x}_u\wedge\mathbf{x}_v,\, e_1\wedge e_2\rangle = \langle\mathbf{x}_u\wedge\mathbf{x}_v,\, N_0\rangle",
                    font_size=14.6, color=WHITE,
                ),
                MathTex(
                    r"= \langle N(q),\, N_0\rangle\,|\mathbf{x}_u\wedge\mathbf{x}_v| = \cos\theta(q)\,\sqrt{EG-F^2}",
                    font_size=16.5, color=C_GOLD,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_PURPLE, pad_y=0.095,
        )

        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"3. 引理（正交投影面积积分公式，设 $\pi|_P$ 单射且 $\cos\theta>0$）", font_size=13.5, color=C_GREEN, weight="BOLD"),
                MathTex(r"\mathrm{Area}\big(\pi(P)\big) = \iint_Q \cos\theta(q)\,\sqrt{EG-F^2}\,du\,dv \;\le\; \mathrm{Area}(P)", font_size=15.6, color=C_GREEN),
                rich_zh(r"对比 1D 弦长：因 $\cos\theta\le 1$，正交投影永远只缩不涨！", font_size=12.6, color=C_BLUE_LIGHT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.058),
            rw, C_GREEN, pad_y=0.095,
        )

        c4 = _fixed_w_card(
            VGroup(
                rich_zh(r"4. 老熟人勾股点验算（$N=(\tfrac{3}{5},0,\tfrac{4}{5}),\; N_0=(0,0,1)$）", font_size=13.4, color=C_GOLD, weight="BOLD"),
                MathTex(r"\mathbf{x}_u=(1,0,-\tfrac{3}{4}),\;\mathbf{x}_v=(0,1,0) \;\Rightarrow\; A=\tfrac{5}{4},\;\cos\theta=\tfrac{4}{5},\; A_{\mathrm{proj}}=\tfrac{5}{4}\cdot\tfrac{4}{5}=1", font_size=13.8, color=WHITE),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.055),
            rw, C_GOLD, pad_y=0.09,
        )
        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.115).move_to(rx + DOWN * 0.04)

        self.play(FadeIn(l_box, lt, plane_line, pi_lbl, proj_dyn, readout), run_time=0.80)
        self.play(FadeIn(c1, shift=LEFT * 0.12), run_time=0.70)
        self.play(FadeIn(c2, shift=LEFT * 0.12), run_time=0.78)
        self.play(FadeIn(c3, shift=LEFT * 0.12), run_time=0.78)
        self.play(Indicate(c3[1][1], color=C_GREEN, scale_factor=1.03), run_time=0.48)
        self.play(FadeIn(c4, shift=LEFT * 0.12), run_time=0.70)

        cap = _swap_caption(
            self,
            cap,
            r"观察左图：倾角 $\theta=60^\circ$ 时投影缩成一半；$\theta\to 0^\circ$ 时投影精确恢复真面积 $\tfrac{5}{4}$。",
        )
        self.play(th_trk.animate.set_value(np.deg2rad(60.0)), run_time=1.05, rate_func=smooth)
        self.wait(0.65)
        self.play(th_trk.animate.set_value(0.0), run_time=1.15, rate_func=smooth)
        self.wait(0.45)
        self.play(th_trk.animate.set_value(np.arccos(0.8)), run_time=0.90, rate_func=smooth)
        self.wait(1.0)

        deg_nm.clear_updaters()
        cos_nm.clear_updaters()
        ap_nm.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.55)
