r"""
do Carmo《曲线与曲面的微分几何》 §2-3 参数变换与曲面上的可微函数 — ManimGL OpenGL GPU 3D 幕（共 5 幕）
- Act2OverlapCharts3DGL:    曲面 S 上两张重叠坐标片 x(U), y(V) 与重叠区 W + 双切标架 + 实时 (u,v)/(ξ,η) 读数
- Act4Thickening3DGL:       Proposition 1 证明核心：增维映射 F(u,v,t)=(x,y,z+t) 将曲面沿 z 轴加厚成 3D 壳层 + 开球 N + F⁻¹
- Act6StereoInversion3DGL:  球面 S² 双球极投影光线联动：P_N=(u,v) 与 P_S=(ξ,η) 共线且 r·ρ = 1.00 单位圆反演
- Act9HeightAndDist3DGL:    直立环面 T² 高度函数水平切片扫掠（4 临界点与精确等高线）+ |p-N|² 光滑碗 vs |p-N| 尖锥 3D 对比
- Act12DiffeoGallery3DGL:   三大 3D 微分同胚实时形变：球面↔椭球面、圆柱↔穿孔平面、S²\{N,S}↔圆柱（阿基米德投影）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manimlib import (
    DOWN,
    DecimalNumber,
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
    ThreeDAxes,
    UL,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
    always_redraw,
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
    arrow_3d_gl,
    make_caption_gl,
    make_card_gl,
    make_header_gl,
    rich_zh_gl,
    tex_gl,
    zh_gl,
)


def _swap_caption_gl(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.36) -> VGroup:
    new_cap = make_caption_gl(text)
    if current is not None:
        scene.play(FadeOut(current), run_time=0.16)
    scene.play(FadeIn(new_cap), run_time=run_time)
    return new_cap


def _fade_out_all(scene: Scene, run_time: float = 0.55) -> None:
    targets = [m for m in list(scene.mobjects) if m is not scene.frame]
    if targets:
        for m in targets:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in targets], run_time=run_time)


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.25) -> np.ndarray:
    """Shift camera target toward camera-left so the 3D subject sits comfortably to the right of the UL HUD."""
    th = np.deg2rad(theta_deg)
    cam_right = np.array([np.cos(th), np.sin(th), 0.0])
    return box_center - left_shift * cam_right


def _make_hud(
    title_s: str,
    eq_s: str,
    line1: str,
    line2: str,
    verdict: str,
    col: str,
    *,
    line1_color: str = C_MUTED,
    line2_color: str = C_BLUE_LIGHT,
) -> VGroup:
    t_m = rich_zh_gl(title_s, font_size=17, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=17, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=15, color=col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=15, color=col, weight="BOLD")
    inner = VGroup(
        t_m,
        tex_gl(eq_s, font_size=21, color=WHITE),
        rich_zh_gl(line1, font_size=14, color=line1_color),
        rich_zh_gl(line2, font_size=14, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
    _fit_w_gl(inner, 4.08)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.15)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _dome_z(x: float, y: float) -> float:
    return float(0.20 * (x * x - y * y) + 0.44 * np.cos(0.70 * x) * np.cos(0.70 * y) + 0.12)


# ===========================================================================
# Act 2: 两张重叠坐标片 x(U), y(V) 与重叠区 W + 双切标架 + 实时坐标读数
# ===========================================================================
class Act2OverlapCharts3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.0, 2.0, 1.0),
            y_range=(-1.8, 1.8, 0.9),
            z_range=(-0.8, 1.5, 0.5),
            width=4.6,
            height=4.1,
            depth=2.8,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.28)
        self.frame.reorient(32, 58, 0, center=_screen_shifted_center(ctr, 32, 1.08), height=6.6)

        header = make_header_gl(r"二、3D 实景：两张重叠坐标片 $\mathbf{x}(U)$ 与 $\mathbf{y}(V)$")
        hud = _make_hud(
            r"重叠区 $W = \mathbf{x}(U) \cap \mathbf{y}(V)$",
            r"p = \mathbf{x}(u,v) = \mathbf{y}(\xi,\eta)",
            r"青蓝网：坐标片 $\mathbf{x}(u,v)$（直角网）",
            r"紫色网：坐标片 $\mathbf{y}(\xi,\eta)$（旋转扭曲网）",
            r"同一点 $p$ 有两套实时坐标！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_PURPLE,
        )

        # Chart y: (xi, eta) -> (x, y) rotated by 30 deg with gentle quadratic shear
        ang = np.deg2rad(30.0)
        ca, sa = np.cos(ang), np.sin(ang)

        def y_to_xy(xi: float, eta: float) -> tuple[float, float]:
            x = 0.30 + ca * xi - sa * eta + 0.08 * eta * eta
            y = sa * xi + ca * eta
            return float(x), float(y)

        # Live readout card below UL HUD
        u_lbl = tex_gl(r"u =", font_size=19, color=C_BLUE_LIGHT)
        v_lbl = tex_gl(r",\;\; v =", font_size=19, color=C_BLUE_LIGHT)
        u_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=19, color=C_BLUE_LIGHT)
        v_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=19, color=C_BLUE_LIGHT)
        row_uv = VGroup(u_lbl, u_num, v_lbl, v_num).arrange(RIGHT, buff=0.08)

        xi_lbl = tex_gl(r"\xi =", font_size=19, color=C_PURPLE)
        et_lbl = tex_gl(r",\;\; \eta =", font_size=19, color=C_PURPLE)
        xi_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=19, color=C_PURPLE)
        et_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=19, color=C_PURPLE)
        row_xe = VGroup(xi_lbl, xi_num, et_lbl, et_num).arrange(RIGHT, buff=0.08)

        read_ttl = rich_zh_gl(r"金点 $p \in W$ 实时双坐标：", font_size=14, color=C_GOLD, weight="BOLD")
        trans_eq = tex_gl(r"u=0.3+\tfrac{\sqrt{3}}{2}\xi-\tfrac{1}{2}\eta+0.08\eta^2,\;\;v=\tfrac{1}{2}\xi+\tfrac{\sqrt{3}}{2}\eta", font_size=14, color=C_TEAL)
        arrow_leg = rich_zh_gl(r"箭色：青/绿 $\mathbf{x}_u,\mathbf{x}_v$  ·  紫/红 $\mathbf{y}_\xi,\mathbf{y}_\eta$", font_size=12, color="#CBD5E1")
        read_inner = VGroup(read_ttl, row_uv, row_xe, trans_eq, arrow_leg).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        _fit_w_gl(read_inner, 4.10)
        read_card = make_card_gl(read_inner, border_color=C_BLUE, pad_x=0.20, pad_y=0.12)
        read_card.next_to(hud, DOWN, buff=0.22, aligned_edge=LEFT)
        read_card.fix_in_frame()

        # Patch x(U): u in [-1.42, 0.72], v in [-1.05, 1.05]
        surf_x = ParametricSurface(
            lambda u, v: axes.c2p(u, v, _dome_z(u, v)),
            u_range=(-1.42, 0.72), v_range=(-1.05, 1.05),
            resolution=(24, 22), color=C_BLUE, opacity=0.38,
        )
        grid_x = Group()
        for vv in np.linspace(-1.05, 1.05, 6):
            grid_x.add(ParametricCurve(
                lambda u, v0=vv: axes.c2p(u, v0, _dome_z(u, v0) + 0.006),
                t_range=(-1.42, 0.72, 0.07), color=C_BLUE_LIGHT, stroke_width=1.8, stroke_opacity=0.72,
            ))
        for uu in np.linspace(-1.42, 0.72, 6):
            grid_x.add(ParametricCurve(
                lambda v, u0=uu: axes.c2p(u0, v, _dome_z(u0, v) + 0.006),
                t_range=(-1.05, 1.05, 0.07), color=C_BLUE_LIGHT, stroke_width=1.8, stroke_opacity=0.72,
            ))

        # Patch y(V): xi in [-0.88, 1.08], eta in [-0.92, 0.92]
        surf_y = ParametricSurface(
            lambda xi, eta: axes.c2p(*y_to_xy(xi, eta), _dome_z(*y_to_xy(xi, eta)) + 0.012),
            u_range=(-0.88, 1.08), v_range=(-0.92, 0.92),
            resolution=(24, 22), color=C_PURPLE, opacity=0.34,
        )
        grid_y = Group()
        for ee in np.linspace(-0.92, 0.92, 6):
            grid_y.add(ParametricCurve(
                lambda xi, e0=ee: axes.c2p(*y_to_xy(xi, e0), _dome_z(*y_to_xy(xi, e0)) + 0.018),
                t_range=(-0.88, 1.08, 0.07), color=C_PURPLE, stroke_width=1.9, stroke_opacity=0.76,
            ))
        for xx in np.linspace(-0.88, 1.08, 6):
            grid_y.add(ParametricCurve(
                lambda eta, x0=xx: axes.c2p(*y_to_xy(x0, eta), _dome_z(*y_to_xy(x0, eta)) + 0.018),
                t_range=(-0.92, 0.92, 0.07), color=C_PURPLE, stroke_width=1.9, stroke_opacity=0.76,
            ))

        # Subtle glowing gold ring highlighting a safe interior patch of W
        w_ring = ParametricCurve(
            lambda t: axes.c2p(
                *y_to_xy(-0.22 + 0.42 * np.cos(t), 0.05 + 0.48 * np.sin(t)),
                _dome_z(*y_to_xy(-0.22 + 0.42 * np.cos(t), 0.05 + 0.48 * np.sin(t))) + 0.032,
            ),
            t_range=(0.0, 2.0 * np.pi, 0.06), color=C_GOLD, stroke_width=4.0,
        )
        w_ring.deactivate_depth_test()

        cap = make_caption_gl(r"先贴上第一张坐标片 $\mathbf{x}(U)$（青蓝直角网格），覆盖曲面的左侧区域")
        self.play(FadeIn(header), FadeIn(hud), FadeIn(cap), ShowCreation(axes), FadeIn(surf_x), FadeIn(grid_x), run_time=1.15)
        self.wait(0.7)

        cap = _swap_caption_gl(
            self, cap,
            r"再贴上第二张旋转且弯曲的坐标片 $\mathbf{y}(V)$（紫色网格）：两张网在金色重叠区 $W$ 内交织重合！",
        )
        self.play(FadeIn(surf_y), FadeIn(grid_y), ShowCreation(w_ring), run_time=1.25)
        self.wait(0.6)

        # Moving point p(s) inside W along a smooth Lissajous loop in (xi, eta)
        s_trk = ValueTracker(0.0)

        def cur_xe() -> tuple[float, float]:
            s = s_trk.get_value()
            return float(-0.22 + 0.34 * np.cos(s)), float(0.05 + 0.36 * np.sin(s))

        def cur_uv() -> tuple[float, float]:
            return y_to_xy(*cur_xe())

        def cur_p3() -> np.ndarray:
            u, v = cur_uv()
            return axes.c2p(u, v, _dome_z(u, v) + 0.025)

        p_dot = Sphere(radius=0.092, color=C_GOLD, resolution=(18, 12)).move_to(cur_p3())
        p_dot.deactivate_depth_test()
        p_dot.add_updater(lambda m: m.move_to(cur_p3()))

        eps = 1e-3

        def _make_dual_arrows() -> Group:
            u, v = cur_uv()
            xi, eta = cur_xe()
            p0 = cur_p3()
            xu = (axes.c2p(u + eps, v, _dome_z(u + eps, v)) - axes.c2p(u - eps, v, _dome_z(u - eps, v))) / (2 * eps)
            xv = (axes.c2p(u, v + eps, _dome_z(u, v + eps)) - axes.c2p(u, v - eps, _dome_z(u, v - eps))) / (2 * eps)
            yx = (axes.c2p(*y_to_xy(xi + eps, eta), _dome_z(*y_to_xy(xi + eps, eta)))
                  - axes.c2p(*y_to_xy(xi - eps, eta), _dome_z(*y_to_xy(xi - eps, eta)))) / (2 * eps)
            ye = (axes.c2p(*y_to_xy(xi, eta + eps), _dome_z(*y_to_xy(xi, eta + eps)))
                  - axes.c2p(*y_to_xy(xi, eta - eps), _dome_z(*y_to_xy(xi, eta - eps)))) / (2 * eps)

            a_xu = arrow_3d_gl(p0, p0 + 0.88 * xu / np.linalg.norm(xu), color=C_BLUE_LIGHT, shaft_radius=0.028, tip_radius=0.072, tip_height=0.20, buff=0.08)
            a_xv = arrow_3d_gl(p0, p0 + 0.88 * xv / np.linalg.norm(xv), color=C_TEAL, shaft_radius=0.028, tip_radius=0.072, tip_height=0.20, buff=0.08)
            a_yx = arrow_3d_gl(p0, p0 + 0.88 * yx / np.linalg.norm(yx), color=C_PURPLE, shaft_radius=0.028, tip_radius=0.072, tip_height=0.20, buff=0.08)
            a_ye = arrow_3d_gl(p0, p0 + 0.88 * ye / np.linalg.norm(ye), color=C_RED, shaft_radius=0.028, tip_radius=0.072, tip_height=0.20, buff=0.08)
            grp = Group(a_xu, a_xv, a_yx, a_ye)
            grp.deactivate_depth_test()
            return grp

        arrows_dyn = always_redraw(_make_dual_arrows)

        u_num.add_updater(lambda d: (d.set_value(cur_uv()[0]), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        v_num.add_updater(lambda d: (d.set_value(cur_uv()[1]), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        xi_num.add_updater(lambda d: (d.set_value(cur_xe()[0]), d.set_color(C_PURPLE), d.fix_in_frame()))
        et_num.add_updater(lambda d: (d.set_value(cur_xe()[1]), d.set_color(C_PURPLE), d.fix_in_frame()))

        cap = _swap_caption_gl(
            self, cap,
            r"观察金点 $p$ 在重叠区 $W$ 游走：两套切向量组 $(\mathbf{x}_u,\mathbf{x}_v)$ 与 $(\mathbf{y}_\xi,\mathbf{y}_\eta)$ 同步共面，$(\xi,\eta)\mapsto(u,v)$ 就是参数变换 $h$！",
        )
        self.play(FadeIn(read_card), FadeIn(p_dot), FadeIn(arrows_dyn), run_time=0.8)
        self.play(
            s_trk.animate.set_value(2.0 * np.pi),
            self.frame.animate.reorient(56, 52, 0, center=_screen_shifted_center(ctr, 56, 1.06), height=6.4),
            run_time=4.8,
            rate_func=smooth,
        )
        self.wait(0.9)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 4: Proposition 1 证明核心 — 增维映射 F(u,v,t)=(x,y,z+t) 3D 加厚壳层
# ===========================================================================
class Act4Thickening3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.8, 1.8, 0.9),
            y_range=(-1.8, 1.8, 0.9),
            z_range=(-1.1, 1.5, 0.5),
            width=4.3,
            height=4.3,
            depth=3.3,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.20)
        self.frame.reorient(34, 64, 0, center=_screen_shifted_center(ctr, 34, 1.12), height=6.7)

        header = make_header_gl(r"四、3D 证明直觉：增维映射 $F(u,v,t)$ 加厚曲面片")
        hud = _make_hud(
            r"do Carmo 增维延拓技巧",
            r"F(u,v,t)=\bigl(x(u,v),\,y(u,v),\,z(u,v)+t\bigr)",
            r"$t=0$ 还原原曲面片 $\mathbf{x}(U)$",
            r"沿 $z$ 轴扫出三维开壳层 $M\to N\subset\mathbb{R}^3$",
            r"$\mathbf{x}_u,\;\mathbf{x}_v,\;\mathbf{e}_3$ 线性无关 $\Rightarrow \det dF\neq 0$",
            C_TEAL,
        )

        # Base surface patch x(U) at t=0
        def s_xyz(u: float, v: float, t: float = 0.0) -> tuple[float, float, float]:
            return u, v, 0.22 * (u * u - v * v) + 0.30 * np.cos(0.8 * u) * np.cos(0.8 * v) + t

        base_surf = ParametricSurface(
            lambda u, v: axes.c2p(*s_xyz(u, v, 0.0)),
            u_range=(-1.15, 1.15), v_range=(-1.15, 1.15),
            resolution=(24, 24), color=C_BLUE, opacity=0.52,
        )
        base_grid = Group()
        for k in np.linspace(-1.15, 1.15, 5):
            base_grid.add(ParametricCurve(
                lambda u, v0=k: axes.c2p(*s_xyz(u, v0, 0.0)),
                t_range=(-1.15, 1.15, 0.08), color=C_BLUE_LIGHT, stroke_width=1.6, stroke_opacity=0.65,
            ))
            base_grid.add(ParametricCurve(
                lambda v, u0=k: axes.c2p(*s_xyz(u0, v, 0.0)),
                t_range=(-1.15, 1.15, 0.08), color=C_BLUE_LIGHT, stroke_width=1.6, stroke_opacity=0.65,
            ))

        # Live thickened top/bottom shells + vertical fibers along +t e_3
        t_trk = ValueTracker(0.0)
        fiber_uvs = [(-1.15, -1.15), (1.15, -1.15), (1.15, 1.15), (-1.15, 1.15), (0.0, -1.15), (0.0, 1.15), (-1.15, 0.0), (1.15, 0.0)]

        def _build_slab() -> Group:
            h = t_trk.get_value()
            op = 0.24 * min(1.0, h / 0.12) if h > 0.005 else 0.0
            top_s = ParametricSurface(
                lambda u, v: axes.c2p(*s_xyz(u, v, h)),
                u_range=(-1.15, 1.15), v_range=(-1.15, 1.15),
                resolution=(18, 18), color=C_TEAL, opacity=op,
            )
            bot_s = ParametricSurface(
                lambda u, v: axes.c2p(*s_xyz(u, v, -h)),
                u_range=(-1.15, 1.15), v_range=(-1.15, 1.15),
                resolution=(18, 18), color=C_TEAL, opacity=op,
            )
            fibs = Group()
            for fu, fv in fiber_uvs:
                fibs.add(Line(
                    axes.c2p(*s_xyz(fu, fv, -h)),
                    axes.c2p(*s_xyz(fu, fv, h)),
                    color=C_TEAL, stroke_width=2.1, stroke_opacity=0.80 if h > 0.01 else 0.0,
                ))
            return Group(top_s, bot_s, fibs)

        slab_dyn = always_redraw(_build_slab)

        cap = make_caption_gl(r"薄薄的二维曲面片 $\mathbf{x}(U)$ 不是 $\mathbb{R}^3$ 的开集，无法直接对其逆映射求导……")
        self.play(FadeIn(header), FadeIn(hud), FadeIn(cap), ShowCreation(axes), FadeIn(base_surf), FadeIn(base_grid), run_time=1.1)
        self.wait(0.7)

        self.add(slab_dyn)
        cap = _swap_caption_gl(
            self, cap,
            r"把 $\mathbf{x}(U)$ 沿 $z$ 轴上下平移 $+t\mathbf{e}_3$，瞬间扫出一个真正的三维「加厚壳层」$F(U\times(-\varepsilon,\varepsilon))$！",
        )
        self.play(t_trk.animate.set_value(0.56), run_time=2.4, rate_func=smooth)
        slab_static = _build_slab()
        self.remove(slab_dyn)
        self.add(slab_static)

        # At q = (0.15, -0.15): draw 3 solid 3D vectors x_u, x_v, e_3
        u0, v0 = 0.15, -0.15
        p0 = axes.c2p(*s_xyz(u0, v0, 0.0))
        eps = 1e-4
        xu = (axes.c2p(*s_xyz(u0 + eps, v0, 0.0)) - axes.c2p(*s_xyz(u0 - eps, v0, 0.0))) / (2 * eps)
        xv = (axes.c2p(*s_xyz(u0, v0 + eps, 0.0)) - axes.c2p(*s_xyz(u0, v0 - eps, 0.0))) / (2 * eps)
        e3 = axes.c2p(u0, v0, 1.0) - axes.c2p(u0, v0, 0.0)

        p_sphere = Sphere(radius=0.088, color=C_GOLD, resolution=(18, 12), shading=(0.0, 0.0, 0.0)).move_to(p0)
        arr_xu = arrow_3d_gl(p0, p0 + 1.05 * xu / np.linalg.norm(xu), color=C_RED, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.08)
        arr_xv = arrow_3d_gl(p0, p0 + 1.05 * xv / np.linalg.norm(xv), color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.08)
        arr_e3 = arrow_3d_gl(p0, p0 + 1.05 * e3 / np.linalg.norm(e3), color=C_GOLD, shaft_radius=0.034, tip_radius=0.085, tip_height=0.24, buff=0.08)
        for m in (p_sphere, arr_xu, arr_xv, arr_e3):
            m.deactivate_depth_test()

        # Legend pill below HUD
        leg_in = VGroup(
            rich_zh_gl(r"红箭 $\mathbf{x}_u$、绿箭 $\mathbf{x}_v$ 切于曲面片", font_size=14, color=WHITE),
            rich_zh_gl(r"金箭 $\mathbf{e}_3=(0,0,1)$ 竖直穿出曲面", font_size=14, color=C_GOLD),
            rich_zh_gl(r"金球 $N\subset\mathbb{R}^3$：反函数定理开邻域", font_size=14, color=C_GOLD),
            rich_zh_gl(r"紫片 $\mathbf{y}(C)\subset N\cap S$：$F^{-1}$ 精准映回 $t=0$", font_size=14, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        _fit_w_gl(leg_in, 4.08)
        leg_card = make_card_gl(leg_in, border_color=C_GOLD, pad_x=0.20, pad_y=0.12)
        leg_card.next_to(hud, DOWN, buff=0.20, aligned_edge=LEFT)
        leg_card.fix_in_frame()

        cap = _swap_caption_gl(
            self, cap,
            r"因 $\frac{\partial(x,y)}{\partial(u,v)}\neq 0$，切向量 $\mathbf{x}_u, \mathbf{x}_v$ 不含竖直方向，与 $\mathbf{e}_3$ 一起张满整个 $\mathbb{R}^3$（$\det dF \neq 0$）！",
        )
        self.play(FadeIn(p_sphere), FadeIn(arr_xu), FadeIn(arr_xv), FadeIn(arr_e3), FadeIn(leg_card), run_time=1.0)
        self.wait(0.8)

        # Open 3D ball N around p inside the slab + circular polar purple sub-patch y(C)
        n_rad = 0.64
        n_ball = Sphere(radius=n_rad, color=C_GOLD, opacity=0.22, resolution=(28, 18)).move_to(p0)
        n_ball.deactivate_depth_test()
        n_rings = VGroup(
            ParametricCurve(lambda t: p0 + n_rad * np.array([np.cos(t), np.sin(t), 0.0]), t_range=(0, 2 * np.pi, 0.08), color=C_GOLD, stroke_width=1.8, stroke_opacity=0.68),
            ParametricCurve(lambda t: p0 + n_rad * np.array([np.cos(t), 0.0, np.sin(t)]), t_range=(0, 2 * np.pi, 0.08), color=C_GOLD, stroke_width=1.6, stroke_opacity=0.58),
            ParametricCurve(lambda t: p0 + n_rad * np.array([0.0, np.cos(t), np.sin(t)]), t_range=(0, 2 * np.pi, 0.08), color=C_GOLD, stroke_width=1.6, stroke_opacity=0.58),
        )
        n_rings.deactivate_depth_test()
        y_patch = ParametricSurface(
            lambda rad, ang: axes.c2p(*s_xyz(u0 + rad * np.cos(ang), v0 + rad * np.sin(ang), 0.014)),
            u_range=(0.005, 0.36), v_range=(0.0, 2.0 * np.pi),
            resolution=(10, 28), color=C_PURPLE, opacity=0.52,
        )
        y_patch.deactivate_depth_test()
        y_border = ParametricCurve(
            lambda t: axes.c2p(*s_xyz(u0 + 0.36 * np.cos(t), v0 + 0.36 * np.sin(t), 0.020)),
            t_range=(0.0, 2.0 * np.pi, 0.08), color=C_PURPLE, stroke_width=4.0,
        )
        y_border.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"反函数定理立刻给出三维开球 $N$ 上的光滑逆 $F^{-1}$！对落在 $N$ 中的紫片 $\mathbf{y}(C)$，限制 $F^{-1}$ 就精准还原了 $\mathbf{x}^{-1}$！",
        )
        self.play(FadeIn(n_ball), ShowCreation(n_rings), FadeIn(y_patch), ShowCreation(y_border), run_time=1.05)
        self.bring_to_front(n_ball, n_rings, y_patch, y_border, p_sphere, arr_xu, arr_xv, arr_e3)
        self.play(
            self.frame.animate.reorient(74, 62, 0, center=_screen_shifted_center(ctr, 74, 1.12), height=6.5),
            run_time=3.2,
            rate_func=smooth,
        )
        self.wait(0.9)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 6: 球面 S² 双球极投影光线联动（单位圆反演 r · ρ = 1.00）
# ===========================================================================
class Act6StereoInversion3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.6, 2.6, 1.3),
            y_range=(-2.6, 2.6, 1.3),
            z_range=(-1.4, 1.5, 0.7),
            width=5.4,
            height=5.4,
            depth=3.0,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.05)
        self.frame.reorient(38, 64, 0, center=_screen_shifted_center(ctr, 38, 1.14), height=7.2)

        header = make_header_gl(r"六、3D 实景：球面 $S^2$ 双球极投影与单位圆反演")
        hud = _make_hud(
            r"北极 $\pi_N$ 与南极 $\pi_S$ 双投影",
            r"h(\xi,\eta) = \left(\frac{\xi}{\xi^2+\eta^2},\;\frac{\eta}{\xi^2+\eta^2}\right)",
            r"蓝线：从北极 $N$ 射向 $P_N = (u,v,0)$",
            r"紫线：从南极 $S$ 射向 $P_S = (\xi,\eta,0)$",
            r"两像点始终同向共线且 $r\cdot\rho \equiv 1$！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_PURPLE,
        )

        # Equatorial plane z=0 translucent disc + unit circle equator
        eq_disc = ParametricSurface(
            lambda r, a: axes.c2p(r * np.cos(a), r * np.sin(a), 0.0),
            u_range=(0.05, 2.45), v_range=(0.0, 2.0 * np.pi),
            resolution=(12, 42), color="#1E293B", opacity=0.42,
        )
        eq_rings = Group()
        for rr in (0.5, 1.5, 2.0):
            eq_rings.add(ParametricCurve(
                lambda a, r0=rr: axes.c2p(r0 * np.cos(a), r0 * np.sin(a), 0.004),
                t_range=(0.0, 2.0 * np.pi, 0.08), color=AXIS_COLOR, stroke_width=1.2, stroke_opacity=0.48,
            ))
        unit_circ = ParametricCurve(
            lambda a: axes.c2p(np.cos(a), np.sin(a), 0.008),
            t_range=(0.0, 2.0 * np.pi, 0.06), color=C_GOLD, stroke_width=3.6,
        )
        unit_circ.deactivate_depth_test()

        # Unit sphere S^2
        sphere = ParametricSurface(
            lambda th, ph: axes.c2p(np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)),
            u_range=(0.04, np.pi - 0.04), v_range=(0.0, 2.0 * np.pi),
            resolution=(26, 38), color=C_BLUE, opacity=0.30,
        )
        wire = Group()
        for ph0 in np.linspace(0, np.pi, 4, endpoint=False):
            wire.add(ParametricCurve(
                lambda th, p0=ph0: axes.c2p(np.sin(th) * np.cos(p0), np.sin(th) * np.sin(p0), np.cos(th)),
                t_range=(0.0, 2.0 * np.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.35,
            ))

        n_pt = axes.c2p(0.0, 0.0, 1.0)
        s_pt = axes.c2p(0.0, 0.0, -1.0)
        o_pt = axes.c2p(0.0, 0.0, 0.0)
        pole_n = Sphere(radius=0.088, color=C_BLUE_LIGHT, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(n_pt)
        pole_s = Sphere(radius=0.088, color=C_PURPLE, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(s_pt)
        orig_d = Sphere(radius=0.058, color=WHITE, resolution=(14, 10), shading=(0.0, 0.0, 0.0)).move_to(o_pt)
        for m in (pole_n, pole_s, orig_d):
            m.deactivate_depth_test()

        # Trackers for theta (colatitude from N) and phi (azimuth)
        th_trk = ValueTracker(0.76)   # Northern hemisphere: r > 1, rho < 1
        ph_trk = ValueTracker(0.35)

        def get_pts():
            th = th_trk.get_value()
            ph = ph_trk.get_value()
            x = np.sin(th) * np.cos(ph)
            y = np.sin(th) * np.sin(ph)
            z = np.cos(th)
            u, v = x / (1.0 - z), y / (1.0 - z)
            xi, eta = x / (1.0 + z), y / (1.0 + z)
            r = float(np.hypot(u, v))
            rho = float(np.hypot(xi, eta))
            return (
                axes.c2p(x, y, z),
                axes.c2p(u, v, 0.0),
                axes.c2p(xi, eta, 0.0),
                r,
                rho,
            )

        p_sph = Sphere(radius=0.095, color=C_GOLD, resolution=(18, 12), shading=(0.0, 0.0, 0.0)).move_to(get_pts()[0])
        p_n = Sphere(radius=0.084, color=C_BLUE_LIGHT, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(get_pts()[1])
        p_s = Sphere(radius=0.084, color=C_PURPLE, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(get_pts()[2])
        for m in (p_sph, p_n, p_s):
            m.deactivate_depth_test()

        p_sph.add_updater(lambda m: m.move_to(get_pts()[0]))
        p_n.add_updater(lambda m: m.move_to(get_pts()[1]))
        p_s.add_updater(lambda m: m.move_to(get_pts()[2]))

        def _build_rays() -> VGroup:
            ps, pn, pq, r, rho = get_pts()
            # Draw full ray covering N -> farther of (p, P_N) and S -> farther of (p, P_S)
            ray_n_end = pn if r >= 1.0 else ps
            ray_s_end = pq if rho >= 1.0 else ps
            far_plane = pn if r >= rho else pq
            ln = Line(n_pt, ray_n_end, color=C_BLUE_LIGHT, stroke_width=3.2)
            ls = Line(s_pt, ray_s_end, color=C_PURPLE, stroke_width=3.2)
            lrad = Line(o_pt, far_plane, color=C_GOLD, stroke_width=3.4)
            grp = VGroup(ln, ls, lrad)
            grp.deactivate_depth_test()
            return grp

        rays_dyn = always_redraw(_build_rays)

        # Live r, rho, r*rho HUD card
        r_tex = tex_gl(r"r = |P_N| =", font_size=19, color=C_BLUE_LIGHT)
        r_num = DecimalNumber(get_pts()[3], num_decimal_places=2, font_size=19, color=C_BLUE_LIGHT)
        rho_tex = tex_gl(r"\rho = |P_S| =", font_size=19, color=C_PURPLE)
        rho_num = DecimalNumber(get_pts()[4], num_decimal_places=2, font_size=19, color=C_PURPLE)
        prd_tex = tex_gl(r"r \cdot \rho =", font_size=20, color=C_GOLD)
        prd_num = DecimalNumber(1.00, num_decimal_places=2, font_size=20, color=C_GOLD)

        r_row = VGroup(r_tex, r_num).arrange(RIGHT, buff=0.10)
        rho_row = VGroup(rho_tex, rho_num).arrange(RIGHT, buff=0.10)
        prd_row = VGroup(prd_tex, prd_num).arrange(RIGHT, buff=0.10)
        m_in = VGroup(r_row, rho_row, prd_row).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        m_card = make_card_gl(m_in, border_color=C_GOLD, pad_x=0.24, pad_y=0.13)
        m_card.next_to(hud, DOWN, buff=0.22, aligned_edge=LEFT)
        m_card.fix_in_frame()

        r_num.add_updater(lambda d: (d.set_value(get_pts()[3]), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        rho_num.add_updater(lambda d: (d.set_value(get_pts()[4]), d.set_color(C_PURPLE), d.fix_in_frame()))
        prd_num.add_updater(lambda d: (d.set_value(get_pts()[3] * get_pts()[4]), d.set_color(C_GOLD), d.fix_in_frame()))

        cap = make_caption_gl(r"北半球一点 $p$：蓝点 $P_N$ 落在单位圆外（$r>1$），紫点 $P_S$ 落在单位圆内（$\rho<1$），看乘积 $r\cdot\rho$！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(m_card), FadeIn(cap),
            ShowCreation(axes), FadeIn(eq_disc), FadeIn(eq_rings), ShowCreation(unit_circ),
            FadeIn(sphere), FadeIn(wire), FadeIn(pole_n), FadeIn(pole_s), FadeIn(orig_d),
            run_time=1.2,
        )
        self.play(FadeIn(p_sph), FadeIn(p_n), FadeIn(p_s), FadeIn(rays_dyn), run_time=0.75)
        self.bring_to_front(rays_dyn, pole_n, pole_s, orig_d, p_sph, p_n, p_s)
        self.wait(0.7)

        # Sweep p across the equator into the southern hemisphere while rotating azimuth!
        cap = _swap_caption_gl(
            self, cap,
            r"当 $p$ 穿过金色赤道（$z=0$），$P_N$ 与 $P_S$ 在单位圆上精确重合（$r=\rho=1$），然后内外互换！",
        )
        self.play(
            th_trk.animate.set_value(np.pi / 2.0),
            ph_trk.animate.set_value(1.15),
            run_time=2.0,
            rate_func=smooth,
        )
        self.wait(0.55)
        self.play(
            th_trk.animate.set_value(np.pi - 0.82),
            ph_trk.animate.set_value(1.65),
            self.frame.animate.reorient(48, 58, 0, center=_screen_shifted_center(ctr, 48, 1.12), height=7.1),
            run_time=2.5,
            rate_func=smooth,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"由 $\triangle ONP_N \sim \triangle OP_S S$（直角三角形相似）立刻得 $r\cdot\rho = 1$：这就是单位圆反演！",
        )
        self.wait(1.2)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 9: 环面 T² 高度函数切片（4 临界点）+ 3D 距离函数碗 vs 尖锥对比
# ===========================================================================
class Act9HeightAndDist3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # ---- PART A: Standing Torus height function h(x,y,z) = z ----
        axes = ThreeDAxes(
            x_range=(-1.9, 1.9, 0.95),
            y_range=(-1.2, 1.2, 0.6),
            z_range=(-1.65, 1.65, 0.55),
            width=4.6,
            height=2.9,
            depth=4.1,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(22, 74, 0, center=_screen_shifted_center(ctr, 22, 1.28), height=7.8)

        header = make_header_gl(r"九、3D 实例：高度函数临界点与距离函数尖点")
        hud_a = _make_hud(
            r"例 1：环面 $T^2$ 上的高度函数",
            r"h(x, y, z) = z \in C^\infty(T^2)",
            r"外围光滑函数 $F(x,y,z)=z$ 的限制",
            r"水平切片 $z=c$ 扫描等高线拓扑变化",
            r"4 个临界点与坐标选择完全无关！",
            C_GOLD,
        )

        R, r = 1.00, 0.40

        def torus_xyz(u: float, v: float) -> tuple[float, float, float]:
            rad = R + r * np.cos(v)
            return float(rad * np.cos(u)), float(r * np.sin(v)), float(rad * np.sin(u))

        torus = ParametricSurface(
            lambda u, v: axes.c2p(*torus_xyz(u, v)),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 2.0 * np.pi),
            resolution=(64, 36), color=C_BLUE, opacity=0.25,
        )
        torus.deactivate_depth_test()
        # Crisp glassy meridians + parallels for artifact-free 3D depth perception
        t_wires = Group()
        for u0 in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            t_wires.add(ParametricCurve(
                lambda v, uu=u0: axes.c2p(*torus_xyz(uu, v)),
                t_range=(0.0, 2.0 * np.pi, 0.12), color=C_BLUE_LIGHT, stroke_width=1.05, stroke_opacity=0.38,
            ))
        for v0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            t_wires.add(ParametricCurve(
                lambda u, vv=v0: axes.c2p(*torus_xyz(u, vv)),
                t_range=(0.0, 2.0 * np.pi, 0.10), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.32,
            ))

        # 4 critical points of h(x,y,z)=z on upright torus
        c_pts_data = [
            (-(R + r), C_BLUE_LIGHT, "p_1"),
            (-(R - r), C_RED, "p_2"),
            (+(R - r), C_RED, "p_3"),
            (+(R + r), C_GOLD, "p_4"),
        ]
        crit_spheres = []
        for zc, col, _ in c_pts_data:
            sp = Sphere(radius=0.10, color=col, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, zc))
            sp.deactivate_depth_test()
            crit_spheres.append(sp)

        c_trk = ValueTracker(-(R + r) + 0.03)

        # Live z=c readout card
        z_tx = tex_gl(r"z = c =", font_size=21, color=C_GOLD)
        z_nm = DecimalNumber(-(R + r) + 0.03, num_decimal_places=2, include_sign=True, font_size=21, color=C_GOLD)
        z_row = VGroup(z_tx, z_nm).arrange(RIGHT, buff=0.10)
        z_leg = VGroup(
            z_row,
            rich_zh_gl(r"参数：$R=1.0,\; r=0.4$（临界值 $\pm(R\pm r)$）", font_size=12, color=C_TEAL),
            rich_zh_gl(r"蓝点：极小值 $-(1.0+0.4)=-1.40$", font_size=12, color=C_BLUE_LIGHT),
            rich_zh_gl(r"红点：双鞍点 $\pm(1.0-0.4)=\pm 0.60$", font_size=12, color=C_RED),
            rich_zh_gl(r"金点：极大值 $+(1.0+0.4)=+1.40$", font_size=12, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        _fit_w_gl(z_leg, 4.10)
        z_card = make_card_gl(z_leg, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
        z_card.next_to(hud_a, DOWN, buff=0.22, aligned_edge=LEFT)
        z_card.fix_in_frame()
        z_nm.add_updater(lambda d: (d.set_value(c_trk.get_value()), d.set_color(C_GOLD), d.fix_in_frame()))

        # Translucent horizontal slicing plane + EXACT analytical 2-curve level set (constant structure!)
        def _build_slice_plane() -> Polygon:
            c = c_trk.get_value()
            p_m = Polygon(
                axes.c2p(-1.68, -0.78, c),
                axes.c2p(1.68, -0.78, c),
                axes.c2p(1.68, 0.78, c),
                axes.c2p(-1.68, 0.78, c),
                color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.16, stroke_width=1.6,
            )
            return p_m

        def _build_contours() -> VGroup:
            c = float(c_trk.get_value())
            ac = abs(c)
            if ac >= R + r - 0.004:
                # Tiny collapsed circles at extreme poles
                c1 = ParametricCurve(lambda t: axes.c2p(0.01 * np.cos(t), 0.01 * np.sin(t), c), t_range=(0, 2 * np.pi, 0.5), color=C_GOLD, stroke_width=4.0)
                c2 = ParametricCurve(lambda t: axes.c2p(0.01 * np.cos(t), 0.01 * np.sin(t), c), t_range=(0, 2 * np.pi, 0.5), color=C_GOLD, stroke_width=4.0)
            elif ac < R - r - 1e-4:
                # Two disjoint closed loops: x > 0 and x < 0
                c1 = ParametricCurve(
                    lambda v: axes.c2p(np.sqrt(max(0.0, (R + r * np.cos(v)) ** 2 - c * c)), r * np.sin(v), c),
                    t_range=(0.0, 2.0 * np.pi, 0.08), color=C_GOLD, stroke_width=4.4,
                )
                c2 = ParametricCurve(
                    lambda v: axes.c2p(-np.sqrt(max(0.0, (R + r * np.cos(v)) ** 2 - c * c)), r * np.sin(v), c),
                    t_range=(0.0, 2.0 * np.pi, 0.08), color=C_GOLD, stroke_width=4.4,
                )
            else:
                # Single closed loop (or figure-8 at ac == R - r!), split into x>=0 and x<=0 halves
                vmax = float(np.arccos(np.clip((ac - R) / r, -1.0, 1.0)))
                vmax = max(vmax, 0.02)
                c1 = ParametricCurve(
                    lambda s: axes.c2p(np.sqrt(max(0.0, (R + r * np.cos(s * vmax)) ** 2 - c * c)), r * np.sin(s * vmax), c),
                    t_range=(-1.0, 1.0, 0.05), color=C_GOLD, stroke_width=4.4,
                )
                c2 = ParametricCurve(
                    lambda s: axes.c2p(-np.sqrt(max(0.0, (R + r * np.cos(s * vmax)) ** 2 - c * c)), r * np.sin(s * vmax), c),
                    t_range=(-1.0, 1.0, 0.05), color=C_GOLD, stroke_width=4.4,
                )
            grp = VGroup(c1, c2)
            grp.deactivate_depth_test()
            return grp

        plane_dyn = always_redraw(_build_slice_plane)
        cont_dyn = always_redraw(_build_contours)

        cap = make_caption_gl(r"直立环面 $T^2$ 上的高度函数 $h(x,y,z)=z$ 处处光滑：从底部极小值点 $p_1$ 开始向上切片扫描！")
        self.play(
            FadeIn(header), FadeIn(hud_a), FadeIn(z_card), FadeIn(cap),
            ShowCreation(axes), FadeIn(torus), FadeIn(t_wires),
            FadeIn(plane_dyn), FadeIn(cont_dyn), FadeIn(crit_spheres[0]),
            run_time=1.2,
        )
        # Sweep up to lower saddle p2
        self.play(c_trk.animate.set_value(-(R - r)), run_time=1.55, rate_func=smooth)
        self.play(FadeIn(crit_spheres[1]), run_time=0.35)
        cap = _swap_caption_gl(
            self, cap,
            r"经过下鞍点 $p_2$（$8$ 字形等高线），单圈分裂成左右两个独立圆圈！（这正是 Morse 理论的起点）",
        )
        self.play(c_trk.animate.set_value(0.0), run_time=1.05, rate_func=smooth)
        # Sweep up to upper saddle p3 while gently orbiting camera
        self.play(
            c_trk.animate.set_value(+(R - r)),
            self.frame.animate.reorient(38, 70, 0, center=_screen_shifted_center(ctr, 38, 1.25), height=7.8),
            run_time=1.25,
            rate_func=smooth,
        )
        self.play(FadeIn(crit_spheres[2]), run_time=0.35)
        cap = _swap_caption_gl(
            self, cap,
            r"经过上鞍点 $p_3$，左右两圈重新合并为一圈，最终在顶部极大值点 $p_4$ 缩成一点——4 个临界点完全不依赖坐标！",
        )
        # Sweep up to maximum p4
        self.play(c_trk.animate.set_value(+(R + r) - 0.03), run_time=1.35, rate_func=smooth)
        self.play(FadeIn(crit_spheres[3]), run_time=0.35)
        self.bring_to_front(cont_dyn, *crit_spheres)
        self.wait(0.7)

        # ---- PART B: Side-by-side 3D graph comparison: |p-N|² smooth bowl vs |p-N| sharp cone ----
        for _m in (plane_dyn, cont_dyn, z_card, z_nm):
            _m.clear_updaters()
        self.play(
            *[FadeOut(m) for m in (axes, torus, t_wires, plane_dyn, cont_dyn, hud_a, z_card, *crit_spheres)],
            run_time=0.5,
        )

        hud_b = _make_hud(
            r"例 2：北极距离函数的 3D 拉回图像",
            r"g=|p-N|^2 \;\;\text{vs}\;\; d=|p-N|",
            r"左（绿）：$2-2\sqrt{1-r^2}$ 光滑碗底",
            r"右（红）：$\sqrt{2-2\sqrt{1-r^2}}$ 尖锐圆锥",
            r"平方消除了 $r=0$ 处的不可微尖点！",
            C_GREEN,
            line1_color=C_GREEN,
            line2_color=C_RED,
        )
        b_ctr = np.array([0.0, 0.0, 0.56])
        self.frame.reorient(8, 70, 0, center=_screen_shifted_center(b_ctr, 8, 0.92), height=6.6)

        off_l = np.array([-1.58, 0.0, -0.15])
        off_r = np.array([+1.58, 0.0, -0.15])

        bowl = ParametricSurface(
            lambda rad, a: off_l + np.array([
                1.22 * rad * np.cos(a),
                1.22 * rad * np.sin(a),
                1.20 * (2.0 - 2.0 * np.sqrt(max(1e-4, 1.0 - rad * rad))),
            ]),
            u_range=(0.01, 0.88), v_range=(0.0, 2.0 * np.pi),
            resolution=(22, 34), color=C_GREEN, opacity=0.68,
        )
        bowl_rim = ParametricCurve(
            lambda a: off_l + np.array([
                1.22 * 0.88 * np.cos(a),
                1.22 * 0.88 * np.sin(a),
                1.20 * (2.0 - 2.0 * np.sqrt(1.0 - 0.88 * 0.88)),
            ]),
            t_range=(0.0, 2.0 * np.pi, 0.08), color=C_GREEN, stroke_width=3.0,
        )
        bowl_pt = Sphere(radius=0.092, color=C_GOLD, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(off_l + np.array([0.0, 0.0, 0.02]))
        bowl_pt.deactivate_depth_test()

        cone_g = ParametricSurface(
            lambda rad, a: off_r + np.array([
                1.22 * rad * np.cos(a),
                1.22 * rad * np.sin(a),
                1.18 * np.sqrt(2.0 - 2.0 * np.sqrt(max(1e-4, 1.0 - rad * rad))),
            ]),
            u_range=(0.005, 0.88), v_range=(0.0, 2.0 * np.pi),
            resolution=(22, 34), color=C_RED, opacity=0.68,
        )
        cone_rim = ParametricCurve(
            lambda a: off_r + np.array([
                1.22 * 0.88 * np.cos(a),
                1.22 * 0.88 * np.sin(a),
                1.18 * np.sqrt(2.0 - 2.0 * np.sqrt(1.0 - 0.88 * 0.88)),
            ]),
            t_range=(0.0, 2.0 * np.pi, 0.08), color=C_RED, stroke_width=3.0,
        )
        cone_pt = Sphere(radius=0.092, color=C_GOLD, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(off_r + np.array([0.0, 0.0, 0.02]))
        cone_pt.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"再对比球面北极距离函数拉回图像：左绿 $|p-N|^2$ 底部如平碗处处 $C^\infty$；右红 $|p-N|$ 捏成尖锥，在北极不可微！",
        )
        self.play(
            FadeIn(hud_b),
            FadeIn(bowl), ShowCreation(bowl_rim), FadeIn(bowl_pt),
            FadeIn(cone_g), ShowCreation(cone_rim), FadeIn(cone_pt),
            run_time=1.15,
        )
        self.bring_to_front(bowl_pt, cone_pt)
        self.play(
            self.frame.animate.reorient(-10, 66, 0, center=_screen_shifted_center(b_ctr, -10, 0.92), height=6.6),
            run_time=2.8,
            rate_func=smooth,
        )
        self.wait(0.8)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 12: 三大 3D 微分同胚实时形变画廊
# ===========================================================================
class Act12DiffeoGallery3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.2, 2.2, 1.1),
            y_range=(-2.2, 2.2, 1.1),
            z_range=(-1.5, 1.5, 0.75),
            width=4.8,
            height=4.8,
            depth=3.3,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(34, 62, 0, center=_screen_shifted_center(ctr, 34, 0.68), height=6.9)

        header = make_header_gl(r"十二、3D 画廊：三大经典微分同胚实时形变")
        self.play(FadeIn(header), ShowCreation(axes), run_time=0.75)

        # ---- MORPH 1: Sphere S^2 -> Ellipsoid (ax, by, cz) ----
        hud1 = _make_hud(
            r"实例 1：球面 $\cong$ 椭球面",
            r"\varphi(x,y,z) = (1.5x,\; 1.0y,\; 0.5z)",
            r"验：$(1,0,0)\mapsto(1.5,0,0)$，$(0,0,1)\mapsto(0,0,0.5)$",
            r"逆映射 $(x/1.5,\; y,\; 2z)$ 双向光滑",
            r"光滑拉伸不破坏微分结构！",
            C_BLUE_LIGHT,
        )
        m1 = ValueTracker(0.0)

        def _ell_pt(th: float, ph: float, s: float) -> np.ndarray:
            a = 1.0 + s * 0.50
            b = 1.0
            c = 1.0 - s * 0.50
            return axes.c2p(a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph), c * np.cos(th))

        def _build_morph1() -> Group:
            s = m1.get_value()
            sf = ParametricSurface(
                lambda th, ph: _ell_pt(th, ph, s),
                u_range=(0.05, np.pi - 0.05), v_range=(0.0, 2.0 * np.pi),
                resolution=(20, 28), color=C_BLUE, opacity=0.46,
            )
            lines = Group()
            for th0 in (0.68, np.pi / 2, np.pi - 0.68):
                lines.add(ParametricCurve(
                    lambda ph, t0=th0: _ell_pt(t0, ph, s),
                    t_range=(0.0, 2.0 * np.pi, 0.20), color=C_BLUE_LIGHT, stroke_width=1.7, stroke_opacity=0.76,
                ))
            for ph0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                lines.add(ParametricCurve(
                    lambda th, p0=ph0: _ell_pt(th, p0, s),
                    t_range=(0.05, np.pi - 0.05, 0.18), color=C_GOLD, stroke_width=1.6, stroke_opacity=0.68,
                ))
            return Group(sf, lines)

        d1 = always_redraw(_build_morph1)
        cap = make_caption_gl(r"1. 单位球面 $S^2 \xrightarrow{(ax,by,cz)}$ 椭球面：经纬网格光滑拉伸，绝不撕裂也不捏尖！")
        self.play(FadeIn(hud1), FadeIn(cap), FadeIn(d1), run_time=0.85)
        self.play(
            m1.animate.set_value(1.0),
            self.frame.animate.reorient(52, 60, 0, center=_screen_shifted_center(ctr, 52, 0.68), height=6.9),
            run_time=2.0,
            rate_func=smooth,
        )
        d1_peak = _build_morph1()
        self.remove(d1)
        self.add(d1_peak)
        self.wait(0.95)
        self.play(FadeOut(hud1), FadeOut(d1_peak), run_time=0.45)

        # ---- MORPH 2: Cylinder C -> Punctured plane R^2 \ {0} via EXACT (x,y,z) -> e^z (x,y)! ----
        hud2 = _make_hud(
            r"实例 2：圆柱面 $\cong \mathbb{R}^2 \setminus \{0\}$",
            r"\varphi(\cos\theta,\sin\theta,z) = e^z(\cos\theta,\sin\theta)",
            r"逆：$(u,v)\mapsto(\tfrac{u}{r},\,\tfrac{v}{r},\,\ln r)$",
            r"验：$(1,0,\ln 2)\leftrightarrow(2,0)$，$(1,0,0)\leftrightarrow(1,0)$",
            r"无限长圆柱精确展开为穿孔平面！",
            C_TEAL,
        )
        m2 = ValueTracker(0.0)

        def _cyl_pt(z: float, th: float, s: float) -> np.ndarray:
            r_now = (1.0 - s) * 1.0 + s * float(np.exp(z))
            z_now = (1.0 - s) * z
            return axes.c2p(r_now * np.cos(th), r_now * np.sin(th), z_now)

        def _build_morph2() -> Group:
            s = m2.get_value()
            sf = ParametricSurface(
                lambda z, th: _cyl_pt(z, th, s),
                u_range=(-1.15, 0.72), v_range=(0.0, 2.0 * np.pi),
                resolution=(18, 28), color=C_TEAL, opacity=0.50,
            )
            lines = Group()
            for z0 in np.linspace(-1.15, 0.72, 5):
                lines.add(ParametricCurve(
                    lambda th, zz=z0: _cyl_pt(zz, th, s),
                    t_range=(0.0, 2.0 * np.pi, 0.20), color=C_GOLD, stroke_width=1.7, stroke_opacity=0.76,
                ))
            for th0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                lines.add(ParametricCurve(
                    lambda z, tt=th0: _cyl_pt(z, tt, s),
                    t_range=(-1.15, 0.72, 0.16), color=C_BLUE_LIGHT, stroke_width=1.5, stroke_opacity=0.68,
                ))
            return Group(sf, lines)

        d2 = always_redraw(_build_morph2)
        puncture = Sphere(radius=0.090, color=C_RED, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, 0.0))
        puncture.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"2. 圆柱面 $C \xrightarrow{e^z(x,y)}$ 穿孔平面 $\mathbb{R}^2\setminus\{0\}$：底部指数收缩趋近红点原点，顶部绽放如喇叭花！",
        )
        self.play(
            FadeIn(hud2), FadeIn(d2), FadeIn(puncture),
            self.frame.animate.reorient(42, 52, 0, center=_screen_shifted_center(ctr, 42, 0.68), height=7.1),
            run_time=0.85,
        )
        self.play(m2.animate.set_value(1.0), run_time=2.3, rate_func=smooth)
        d2_end = _build_morph2()
        self.remove(d2)
        self.add(d2_end)
        self.bring_to_front(puncture)
        self.wait(0.85)
        self.play(FadeOut(hud2), FadeOut(d2_end), FadeOut(puncture), run_time=0.45)

        # ---- MORPH 3: S^2 \ {N, S} -> Open Cylinder C (Archimedes radial projection) ----
        hud3 = _make_hud(
            r"实例 3：$S^2\setminus\{N,S\} \cong$ 圆柱面",
            r"\varphi(x,y,z) = \left(\frac{x}{\sqrt{1-z^2}},\,\frac{y}{\sqrt{1-z^2}},\,z\right)",
            r"逆：$\varphi^{-1}(u,v,z)=\bigl(u\sqrt{1-z^2},\,v\sqrt{1-z^2},\,z\bigr)$",
            r"验：$(\tfrac{3}{5},0,\tfrac{4}{5})\leftrightarrow(1,0,\tfrac{4}{5})$（$\sqrt{1-z^2}=\tfrac{3}{5}$）",
            r"微分同胚（§2-5 将证它居然保面积！）",
            C_PURPLE,
        )
        m3 = ValueTracker(0.0)

        def _arch_pt(z: float, ph: float, s: float) -> np.ndarray:
            r_sph = np.sqrt(max(1e-4, 1.0 - z * z))
            r_now = (1.0 - s) * r_sph + s * 1.0
            return axes.c2p(1.12 * r_now * np.cos(ph), 1.12 * r_now * np.sin(ph), 1.12 * z)

        def _build_morph3() -> Group:
            s = m3.get_value()
            sf = ParametricSurface(
                lambda z, ph: _arch_pt(z, ph, s),
                u_range=(-0.92, 0.92), v_range=(0.0, 2.0 * np.pi),
                resolution=(18, 28), color=C_PURPLE, opacity=0.48,
            )
            lines = Group()
            for z0 in np.linspace(-0.85, 0.85, 5):
                lines.add(ParametricCurve(
                    lambda ph, zz=z0: _arch_pt(zz, ph, s),
                    t_range=(0.0, 2.0 * np.pi, 0.20), color=C_GOLD, stroke_width=1.7, stroke_opacity=0.76,
                ))
            for ph0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                lines.add(ParametricCurve(
                    lambda z, pp=ph0: _arch_pt(z, pp, s),
                    t_range=(-0.92, 0.92, 0.16), color=C_BLUE_LIGHT, stroke_width=1.5, stroke_opacity=0.68,
                ))
            return Group(sf, lines)

        d3 = always_redraw(_build_morph3)
        miss_n = Sphere(radius=0.078, color=C_RED, resolution=(14, 10), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, 1.12))
        miss_s = Sphere(radius=0.078, color=C_RED, resolution=(14, 10), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, -1.12))
        miss_n.deactivate_depth_test()
        miss_s.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"3. 阿基米德径向投影：挖掉南北两极的球面水平鼓胀，与外切开圆柱面光滑微分同胚！",
        )
        self.play(
            FadeIn(hud3), FadeIn(d3), FadeIn(miss_n), FadeIn(miss_s),
            self.frame.animate.reorient(30, 66, 0, center=_screen_shifted_center(ctr, 30, 0.68), height=6.9),
            run_time=0.85,
        )
        self.play(m3.animate.set_value(1.0), run_time=2.3, rate_func=smooth)
        d3_end = _build_morph3()
        self.remove(d3)
        self.add(d3_end)
        self.bring_to_front(miss_n, miss_s)
        self.wait(0.95)
        _fade_out_all(self, run_time=0.6)
