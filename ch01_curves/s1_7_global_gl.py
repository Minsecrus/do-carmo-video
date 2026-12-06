"""
do Carmo《曲线与曲面的微分几何》 §1-7 平面曲线的整体性质 — ManimGL OpenGL GPU 3D 幕（共 3 幕）
- Act3TangentWinding3DGL:     切向量在圆柱面 S¹ × [0, l] 上的 3D 缠绕数对比 (I = +1, 0, +2)
- Act7CurvatureCurtain3DGL:   3D 曲率高度围栏 z = k(s) — 椭圆 (4 顶点) vs 帕斯卡蚶线 (自交仅 2 顶点！)
- Act10CroftonVolume3DGL:     直线空间 (θ, p) 上的 3D 交点数体积地形 z = n(p, θ)（线段/圆/双圆叠加）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import (
    DOWN,
    FadeIn,
    FadeOut,
    Group,
    LEFT,
    Line,
    ParametricCurve,
    ParametricSurface,
    Polygon,
    RIGHT,
    Scene,
    ShowCreation,
    Sphere,
    SurfaceMesh,
    ThreeDAxes,
    UL,
    UP,
    VGroup,
    WHITE,
    smooth,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.style_gl import (  # noqa: E402
    AXIS_COLOR,
    C_BLUE,
    C_BLUE_LIGHT,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PURPLE,
    C_RED,
    C_TEAL,
    make_caption_gl,
    make_card_gl,
    make_header_gl,
    rich_zh_gl,
    tex_gl,
    zh_gl,
)


def _swap_caption_gl(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.40) -> VGroup:
    new_cap = make_caption_gl(text)
    if current is not None:
        scene.play(FadeOut(current), run_time=0.16)
    scene.play(FadeIn(new_cap), run_time=run_time)
    return new_cap


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.05) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    cam_right = np.array([np.cos(th), np.sin(th), 0.0])
    return box_center - left_shift * cam_right


def _make_hud_gl(title_s: str, eq_s: str, line1: str, line2: str, verdict: str, col: str) -> VGroup:
    t_m = rich_zh_gl(title_s, font_size=18, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=18, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=16, color=col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=16, color=col, weight="BOLD")
    inner = VGroup(
        t_m,
        tex_gl(eq_s, font_size=23, color=WHITE),
        rich_zh_gl(line1, font_size=15, color=C_MUTED),
        rich_zh_gl(line2, font_size=15, color=C_BLUE_LIGHT),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
    _fit_w_gl(inner, 4.10)
    card = make_card_gl(inner, border_color=col, pad_x=0.24, pad_y=0.15)
    card.to_corner(UL, buff=0.30)
    card.fix_in_frame()
    return card


# ===========================================================================
# Act 3: 3D 圆柱面 S¹ × [0, l] 上的切向量缠绕数对比 (I = +1, 0, +2)
# ===========================================================================
class Act3TangentWinding3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.6, 1.6, 0.8),
            y_range=(-1.6, 1.6, 0.8),
            z_range=(-1.7, 1.7, 0.8),
            width=3.6,
            height=3.6,
            depth=3.7,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(32, 68, 0, center=_screen_shifted_center(ctr, 32, 1.10), height=7.6)

        header = make_header_gl(r"三、3D 升维：柱面 $S^1 \times [0, l]$ 上的切角绕数")

        # Sleek wireframe cylinder (r = 1.0, z in [-1.4, 1.4]) — zero occlusion truncation!
        r_cyl = 1.15
        z_lo, z_hi = -1.35, 1.35
        cyl_rings = Group(*[
            ParametricCurve(
                lambda a, zz=z_val: axes.c2p(r_cyl * np.cos(a), r_cyl * np.sin(a), zz),
                t_range=(0.0, 2.0 * np.pi, 0.05),
                color=C_BLUE, stroke_width=1.6 if abs(z_val) > 1.0 else 0.9,
                stroke_opacity=0.48 if abs(z_val) > 1.0 else 0.22,
            )
            for z_val in np.linspace(z_lo, z_hi, 7)
        ])
        cyl_ribs = Group(*[
            Line(
                axes.c2p(r_cyl * np.cos(a), r_cyl * np.sin(a), z_lo),
                axes.c2p(r_cyl * np.cos(a), r_cyl * np.sin(a), z_hi),
                color=C_BLUE, stroke_width=0.9, stroke_opacity=0.22,
            )
            for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        ])
        cyl_wire = Group(cyl_rings, cyl_ribs)

        # Case 1: Simple closed curve (I = +1 -> wraps around cylinder exactly ONCE!)
        def _pt_cyl(angle: float, u: float) -> np.ndarray:
            return axes.c2p(r_cyl * np.cos(angle), r_cyl * np.sin(angle), z_lo + (z_hi - z_lo) * u)

        ref1 = Line(_pt_cyl(0.0, 0.0), _pt_cyl(0.0, 1.0), color=C_GOLD, stroke_width=2.0, stroke_opacity=0.65)
        w1 = ParametricCurve(lambda u: _pt_cyl(2.0 * np.pi * u, u), t_range=(0.0, 1.0, 0.008), color=C_GREEN, stroke_width=5.6)
        w1.deactivate_depth_test()
        s1_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(0.0, 0.0))
        e1_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(0.0, 1.0))
        s1_dot.deactivate_depth_test()
        e1_dot.deactivate_depth_test()

        hud1 = _make_hud_gl(
            "1. 简单闭曲线（椭圆/圆）",
            r"\theta(l) - \theta(0) = +2\pi",
            r"横截面：单位切向量 $\mathbf{t}(s) \in S^1$",
            r"竖轴：弧长参数 $s$ 从 $0$ 升至 $l$",
            r"旋转指标 $I_\alpha = +1$（缠绕 $1$ 圈）",
            C_GREEN,
        )
        cap = make_caption_gl(r"把单位切向量 $\mathbf{t}(s) \in S^1$ 沿竖轴 $s$ 向上拉升：简单闭曲线在圆柱面上恰好缠绕 $+1$ 整圈！")

        self.play(
            FadeIn(header), FadeIn(hud1), FadeIn(cap),
            ShowCreation(axes), FadeIn(cyl_wire), ShowCreation(ref1),
            FadeIn(s1_dot), FadeIn(e1_dot),
            run_time=1.0,
        )
        self.play(ShowCreation(w1), run_time=1.9)
        self.bring_to_front(s1_dot, e1_dot, header, hud1, cap)
        self.play(self.frame.animate.increment_theta(48 * np.pi / 180), run_time=2.6, rate_func=smooth)
        self.wait(1.1)

        # Case 2: Figure-eight (Gerono lemniscate: I = 0 -> swings back without wrapping!)
        us_grid = np.linspace(0.0, 1.0, 400)
        ts_grid = 2.0 * np.pi * us_grid
        dx_g = np.cos(ts_grid)
        dy_g = np.cos(2.0 * ts_grid)
        th_unwrap = np.unwrap(np.arctan2(dy_g, dx_g))

        def _fig8_angle(u: float) -> float:
            return float(np.interp(u, us_grid, th_unwrap))

        ref2 = Line(_pt_cyl(th_unwrap[0], 0.0), _pt_cyl(th_unwrap[0], 1.0), color=C_GOLD, stroke_width=2.0, stroke_opacity=0.65)
        w2 = ParametricCurve(lambda u: _pt_cyl(_fig8_angle(u), u), t_range=(0.0, 1.0, 0.008), color=C_RED, stroke_width=5.6)
        w2.deactivate_depth_test()
        s2_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(th_unwrap[0], 0.0))
        e2_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(th_unwrap[-1], 1.0))
        s2_dot.deactivate_depth_test()
        e2_dot.deactivate_depth_test()

        hud2 = _make_hud_gl(
            "2. 8 字形（Gerono 双纽线）",
            r"\theta(l) - \theta(0) = 0",
            r"右环顺时针摆去，左环逆时针摆回",
            r"曲线可连续拉直成竖直金色母线！",
            r"旋转指标 $I_\alpha = 0$（净绕 $0$ 圈）",
            C_RED,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"再看 8 字形双纽线：切角先摆去再原路摆回，根本没绕住圆柱——总曲率 $\textstyle\int_0^l k\,ds = 0$！",
        )
        self.play(
            FadeOut(hud1), FadeOut(w1), FadeOut(ref1), FadeOut(s1_dot), FadeOut(e1_dot),
            FadeIn(hud2), ShowCreation(ref2), FadeIn(s2_dot), FadeIn(e2_dot),
            run_time=0.75,
        )
        self.play(ShowCreation(w2), run_time=1.9)
        self.bring_to_front(s2_dot, e2_dot, header, hud2, cap)
        self.play(self.frame.animate.increment_theta(-54 * np.pi / 180), run_time=2.5, rate_func=smooth)
        self.wait(1.1)

        # Case 3: Double-wrapped circle (I = +2 -> wraps around cylinder TWICE!)
        ref3 = Line(_pt_cyl(0.0, 0.0), _pt_cyl(0.0, 1.0), color=C_GOLD, stroke_width=2.0, stroke_opacity=0.65)
        w3 = ParametricCurve(lambda u: _pt_cyl(4.0 * np.pi * u, u), t_range=(0.0, 1.0, 0.006), color=C_PURPLE, stroke_width=5.6)
        w3.deactivate_depth_test()
        s3_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(0.0, 0.0))
        e3_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(18, 12)).move_to(_pt_cyl(0.0, 1.0))
        s3_dot.deactivate_depth_test()
        e3_dot.deactivate_depth_test()

        hud3 = _make_hud_gl(
            "3. 双绕闭曲线（非简单）",
            r"\theta(l) - \theta(0) = +4\pi",
            r"虽然处处 $k(s) > 0$（单调上升）",
            r"但缠绕圆柱两整圈，必有自交！",
            r"旋转指标 $I_\alpha = +2$（缠绕 $2$ 圈）",
            C_PURPLE,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"双绕曲线在圆柱上紧密缠绕 $2$ 圈（$4\pi$），无法在不剪断的前提下变成 $1$ 圈——这就是拓扑不变量！",
        )
        self.play(
            FadeOut(hud2), FadeOut(w2), FadeOut(ref2), FadeOut(s2_dot), FadeOut(e2_dot),
            FadeIn(hud3), ShowCreation(ref3), FadeIn(s3_dot), FadeIn(e3_dot),
            run_time=0.75,
        )
        self.play(ShowCreation(w3), run_time=1.9)
        self.bring_to_front(s3_dot, e3_dot, header, hud3, cap)
        self.play(self.frame.animate.increment_theta(48 * np.pi / 180), run_time=2.5, rate_func=smooth)
        self.wait(1.2)

        self.play(
            FadeOut(Group(axes, cyl_wire, w3, ref3, s3_dot, e3_dot)),
            FadeOut(header), FadeOut(hud3), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 7: 3D 曲率高度围栏 z = k(s) — 椭圆 (4 顶点) vs 帕斯卡蚶线 (仅 2 顶点！)
# ===========================================================================
class Act7CurvatureCurtain3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.05, 2.05, 1.0),
            y_range=(-1.65, 1.65, 1.0),
            z_range=(0.0, 2.5, 0.5),
            width=4.1,
            height=3.3,
            depth=3.0,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.72)
        self.frame.reorient(34, 64, 0, center=_screen_shifted_center(ctr, 34, 1.15), height=8.3)

        header = make_header_gl(r"七、3D 实景：曲率高度围栏 $z = k(s)$")

        # --- Part A: Ellipse (a=1.85, b=1.15) -> 2 peaks + 2 valleys = EXACTLY 4 vertices! ---
        a_e, b_e = 1.85, 1.15

        def ell_xy(t: float) -> tuple[float, float]:
            return a_e * np.cos(t), b_e * np.sin(t)

        def ell_k(t: float) -> float:
            denom = (a_e * np.sin(t)) ** 2 + (b_e * np.cos(t)) ** 2
            return float(a_e * b_e / (denom ** 1.5))

        k_scale_e = 1.45  # k_max ≈ 1.40 -> z ≈ 2.03, k_min ≈ 0.336 -> z ≈ 0.49

        e_base = ParametricCurve(lambda t: axes.c2p(*ell_xy(t), 0.0), t_range=(0.0, 2.0 * np.pi, 0.03), color=C_BLUE_LIGHT, stroke_width=4.4)
        e_ridge = ParametricCurve(lambda t: axes.c2p(*ell_xy(t), k_scale_e * ell_k(t)), t_range=(0.0, 2.0 * np.pi, 0.03), color=C_GOLD, stroke_width=5.0)
        e_curtain = ParametricSurface(
            lambda t, v: axes.c2p(*ell_xy(t), v * k_scale_e * ell_k(t)),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 1.0),
            resolution=(96, 8), color=C_BLUE, opacity=0.28,
        )
        # Subtle vertical fence posts for vivid 3D height readability
        e_posts = Group(*[
            Line(
                axes.c2p(*ell_xy(t), 0.0),
                axes.c2p(*ell_xy(t), k_scale_e * ell_k(t)),
                color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.28,
            )
            for t in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        ])

        e_markers = Group()
        for t_v, col in ((0.0, C_GOLD), (np.pi, C_GOLD), (0.5 * np.pi, C_GREEN), (1.5 * np.pi, C_GREEN)):
            x_v, y_v = ell_xy(t_v)
            z_v = k_scale_e * ell_k(t_v)
            stem = Line(axes.c2p(x_v, y_v, 0.0), axes.c2p(x_v, y_v, z_v), color=col, stroke_width=3.2)
            dot_top = Sphere(radius=0.105, color=col, resolution=(18, 12)).move_to(axes.c2p(x_v, y_v, z_v))
            dot_bot = Sphere(radius=0.065, color=col, resolution=(14, 10)).move_to(axes.c2p(x_v, y_v, 0.0))
            for m in (stem, dot_top, dot_bot):
                m.deactivate_depth_test()
            e_markers.add(stem, dot_top, dot_bot)

        e_base.deactivate_depth_test()
        e_ridge.deactivate_depth_test()

        hud_e = _make_hud_gl(
            "正例：椭圆（紧下界）",
            r"\gamma(t) = (a\cos t,\; b\sin t)",
            r"金球（长轴端）：$2$ 个曲率极大峰",
            r"绿球（短轴端）：$2$ 个曲率极小谷",
            r"恰好 $4$ 个顶点（证明 $4$ 不可改进）",
            C_GOLD,
        )
        cap = make_caption_gl(r"把曲率 $k(s)$ 当作高度竖成 3D 发光围栏：椭圆有 $2$ 座高山峰 $+$ $2$ 座深山谷，恰好 $4$ 个顶点！")

        self.play(
            FadeIn(header), FadeIn(hud_e), FadeIn(cap),
            ShowCreation(axes), ShowCreation(e_base),
            run_time=1.0,
        )
        self.play(FadeIn(e_curtain), FadeIn(e_posts), ShowCreation(e_ridge), run_time=1.4)
        self.play(FadeIn(e_markers), run_time=0.7)
        self.bring_to_front(e_base, e_ridge, e_markers, header, hud_e, cap)
        self.play(self.frame.animate.increment_theta(65 * np.pi / 180), run_time=4.4, rate_func=smooth)
        self.wait(1.3)

        # --- Part B: Counterexample — Limaçon of Pascal r(θ) = 1 + 2cos(θ) -> ONLY 2 vertices! ---
        def lim_xy(th: float) -> tuple[float, float]:
            r = 1.0 + 2.0 * np.cos(th)
            # Center horizontally: x in [-0.25, 3.0] -> shift by -1.15, scale by 0.72
            return 0.72 * (r * np.cos(th) - 1.15), 0.72 * (r * np.sin(th))

        def lim_k(th: float) -> float:
            return float((9.0 + 6.0 * np.cos(th)) / ((5.0 + 4.0 * np.cos(th)) ** 1.5))

        k_scale_l = 0.74  # k(π)=3.0 -> z=2.22 (peak!), k(0)=5/9≈0.556 -> z=0.41 (valley!)

        l_base = ParametricCurve(lambda t: axes.c2p(*lim_xy(t), 0.0), t_range=(0.0, 2.0 * np.pi, 0.025), color=C_RED, stroke_width=4.4)
        l_ridge = ParametricCurve(lambda t: axes.c2p(*lim_xy(t), k_scale_l * lim_k(t)), t_range=(0.0, 2.0 * np.pi, 0.025), color=C_GOLD, stroke_width=5.0)
        l_curtain = ParametricSurface(
            lambda t, v: axes.c2p(*lim_xy(t), v * k_scale_l * lim_k(t)),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 1.0),
            resolution=(110, 8), color=C_RED, opacity=0.26,
        )
        l_posts = Group(*[
            Line(
                axes.c2p(*lim_xy(t), 0.0),
                axes.c2p(*lim_xy(t), k_scale_l * lim_k(t)),
                color=C_RED, stroke_width=1.0, stroke_opacity=0.28,
            )
            for t in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        ])

        l_markers = Group()
        # Only TWO vertices: θ=0 (valley, k=5/9) and θ=π (peak, k=3)!
        for t_v, col in ((np.pi, C_GOLD), (0.0, C_GREEN)):
            x_v, y_v = lim_xy(t_v)
            z_v = k_scale_l * lim_k(t_v)
            stem = Line(axes.c2p(x_v, y_v, 0.0), axes.c2p(x_v, y_v, z_v), color=col, stroke_width=3.5)
            dot_top = Sphere(radius=0.115, color=col, resolution=(18, 12)).move_to(axes.c2p(x_v, y_v, z_v))
            dot_bot = Sphere(radius=0.07, color=col, resolution=(14, 10)).move_to(axes.c2p(x_v, y_v, 0.0))
            for m in (stem, dot_top, dot_bot):
                m.deactivate_depth_test()
            l_markers.add(stem, dot_top, dot_bot)

        l_base.deactivate_depth_test()
        l_ridge.deactivate_depth_test()

        hud_l = _make_hud_gl(
            "反例：帕斯卡蚶线（自交！）",
            r"r(\theta) = 1 + 2\cos\theta",
            r"绿球（$\theta=0$ 外环）：唯一低谷 $k=\tfrac{5}{9}$",
            r"金球（$\theta=\pi$ 内环）：唯一高峰 $k=3$",
            r"因自交不简单：仅有 $2$ 个顶点！",
            C_RED,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"反例帕斯卡蚶线：从外环绿谷一路单调爬升到内环金峰——虽然光滑且 $k > 0$，但因自交只有 $2$ 个顶点！",
        )
        self.play(
            FadeOut(hud_e), FadeOut(Group(e_curtain, e_posts, e_base, e_ridge, e_markers)),
            self.frame.animate.reorient(42, 62, 0, center=_screen_shifted_center(ctr, 42, 1.15), height=8.2),
            run_time=1.0, rate_func=smooth,
        )
        self.play(FadeIn(hud_l), ShowCreation(l_base), FadeIn(l_curtain), FadeIn(l_posts), ShowCreation(l_ridge), FadeIn(l_markers), run_time=1.4)
        self.bring_to_front(l_base, l_ridge, l_markers, header, hud_l, cap)
        self.play(self.frame.animate.increment_theta(-72 * np.pi / 180), run_time=4.5, rate_func=smooth)
        self.wait(1.4)

        self.play(
            FadeOut(Group(axes, l_curtain, l_posts, l_base, l_ridge, l_markers)),
            FadeOut(header), FadeOut(hud_l), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 10: 直线空间 (θ, p) 上的 3D 交点数体积地形 z = n(p, θ)
# ===========================================================================
class Act10CroftonVolume3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # x = θ ∈ [0, π], y = p ∈ [-1.5, 1.5], z = n(p, θ) ∈ [0, 4.5]
        axes = ThreeDAxes(
            x_range=(0.0, np.pi, np.pi / 4.0),
            y_range=(-1.5, 1.5, 0.5),
            z_range=(0.0, 4.4, 1.0),
            width=4.3,
            height=3.4,
            depth=3.1,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.5 * np.pi, 0.0, 1.35)
        self.frame.reorient(36, 65, 0, center=_screen_shifted_center(ctr, 36, 1.12), height=7.8)

        header = make_header_gl(r"十、3D 实景：直线空间 $(\theta, p)$ 的交点数体积")

        def _make_box_block(x0, x1, y0, y1, z0, z1, *, color: str, opacity: float = 0.34) -> Group:
            corners = [
                axes.c2p(x0, y0, z0), axes.c2p(x1, y0, z0), axes.c2p(x1, y1, z0), axes.c2p(x0, y1, z0),
                axes.c2p(x0, y0, z1), axes.c2p(x1, y0, z1), axes.c2p(x1, y1, z1), axes.c2p(x0, y1, z1),
            ]
            face_idx = [
                (0, 1, 2, 3), (4, 5, 6, 7),
                (0, 1, 5, 4), (2, 3, 7, 6),
                (0, 3, 7, 4), (1, 2, 6, 5),
            ]
            faces = Group(*[
                Polygon(
                    *[corners[i] for i in f],
                    fill_color=color, fill_opacity=opacity,
                    stroke_color=color, stroke_width=2.1, stroke_opacity=0.88,
                )
                for f in face_idx
            ])
            return faces

        # --- Part A: Single segment [0, l] (l = 1.25) -> sine-wave slab of height n = 1! ---
        L_seg = 1.25

        def _seg_slab(th0: float, th1: float, sign: float) -> Group:
            top = ParametricSurface(
                lambda th, v: axes.c2p(th, v * L_seg * np.cos(th), 1.0),
                u_range=(th0, th1), v_range=(0.0, 1.0),
                resolution=(36, 4), color=C_TEAL, opacity=0.42,
            )
            bot = ParametricSurface(
                lambda th, v: axes.c2p(th, v * L_seg * np.cos(th), 0.0),
                u_range=(th0, th1), v_range=(0.0, 1.0),
                resolution=(36, 4), color=C_TEAL, opacity=0.20,
            )
            side_curve = ParametricSurface(
                lambda th, v: axes.c2p(th, L_seg * np.cos(th), v),
                u_range=(th0, th1), v_range=(0.0, 1.0),
                resolution=(36, 4), color=C_TEAL, opacity=0.32,
            )
            side_zero = ParametricSurface(
                lambda th, v: axes.c2p(th, 0.0, v),
                u_range=(th0, th1), v_range=(0.0, 1.0),
                resolution=(24, 4), color=C_TEAL, opacity=0.22,
            )
            rim_top = ParametricCurve(lambda th: axes.c2p(th, L_seg * np.cos(th), 1.0), t_range=(th0, th1, 0.03), color=C_GOLD, stroke_width=3.8)
            rim_zero = Line(axes.c2p(th0, 0.0, 1.0), axes.c2p(th1, 0.0, 1.0), color=C_GOLD, stroke_width=2.2, stroke_opacity=0.82)
            rim_bot = ParametricCurve(lambda th: axes.c2p(th, L_seg * np.cos(th), 0.0), t_range=(th0, th1, 0.03), color=C_TEAL, stroke_width=3.0)
            rim_top.deactivate_depth_test()
            rim_zero.deactivate_depth_test()
            rim_bot.deactivate_depth_test()
            return Group(bot, side_zero, side_curve, top, rim_bot, rim_zero, rim_top)

        seg_grp = Group(_seg_slab(0.0, 0.5 * np.pi, 1.0), _seg_slab(0.5 * np.pi, np.pi, -1.0))

        hud1 = _make_hud_gl(
            r"例 1：长度为 $l$ 的线段",
            r"V = \int_0^\pi l\,|\cos\theta|\,d\theta = 2l",
            r"横轴 $\theta \in [0,\pi]$，纵轴 $p$",
            r"高度 $z = n(p, \theta) \in \{0, 1\}$",
            r"余弦柱体体积精确等于 $2l$！",
            C_TEAL,
        )
        cap = make_caption_gl(r"把每条直线 $(\theta, p)$ 的交点数 $n$ 画成 3D 高度：单条线段对应高 $1$ 的余弦柱体，体积 $= 2l$！")

        self.play(FadeIn(header), FadeIn(hud1), FadeIn(cap), ShowCreation(axes), FadeIn(seg_grp), run_time=1.3)
        self.play(self.frame.animate.increment_theta(-28 * np.pi / 180), run_time=3.0, rate_func=smooth)
        self.wait(1.2)

        # --- Part B: Circle of radius R = 1.0 -> crisp rectangular block of height n = 2! ---
        R_c = 1.0
        circ_block = _make_box_block(0.0, np.pi, -R_c, R_c, 0.0, 2.0, color=C_GOLD, opacity=0.30)

        hud2 = _make_hud_gl(
            r"例 2：半径 $R$ 的圆",
            r"V = \pi \times 2R \times 2 = 4\pi R = 2l",
            r"$|p| < R$ 时每条直线交圆 $2$ 次",
            r"长 $\pi$、宽 $2R$、高 $n = 2$ 的长方体",
            r"周长 $l = 2\pi R$，体积仍是 $2l$！",
            C_GOLD,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"半径 $R$ 的圆在每个方向宽度都是 $2R$、交点数恒为 $2$：体积 $\pi \cdot 2R \cdot 2 = 4\pi R = 2l$！",
        )
        self.play(FadeOut(hud1), FadeOut(seg_grp), FadeIn(hud2), FadeIn(circ_block), run_time=1.0)
        self.play(self.frame.animate.increment_theta(36 * np.pi / 180), run_time=2.9, rate_func=smooth)
        self.wait(1.2)

        # --- Part C: Two concentric circles (R1=1.2, R2=0.6) -> two-tier terrace n = 2 and n = 4! ---
        outer_tier = _make_box_block(0.0, np.pi, -1.2, 1.2, 0.0, 2.0, color=C_BLUE_LIGHT, opacity=0.26)
        inner_tier = _make_box_block(0.0, np.pi, -0.6, 0.6, 2.0, 4.0, color=C_PURPLE, opacity=0.38)

        hud3 = _make_hud_gl(
            "例 3：双圆叠加（可加性！）",
            r"V = 4\pi R_1 + 4\pi R_2 = 2(l_1 + l_2)",
            r"外带 $R_2 < |p| < R_1$：高度 $n = 2$",
            r"内带 $|p| < R_2$：叠加为 $n = 4$！",
            r"注：$(-p,\theta+\pi)\sim(p,\theta)$ 成莫比乌斯带",
            C_PURPLE,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"叠加第二个同心圆，内侧台地直接叠高到 $n = 4$ —— 交点数体积的可加性正是积分几何的灵魂！",
        )
        self.play(FadeOut(hud2), FadeOut(circ_block), FadeIn(hud3), FadeIn(outer_tier), run_time=0.9)
        self.play(FadeIn(inner_tier), run_time=0.95)
        self.play(self.frame.animate.increment_theta(-32 * np.pi / 180), run_time=3.1, rate_func=smooth)
        self.wait(1.4)

        self.play(
            FadeOut(Group(axes, outer_tier, inner_tier)),
            FadeOut(header), FadeOut(hud3), FadeOut(cap),
            run_time=0.65,
        )
