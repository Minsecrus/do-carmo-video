r"""
do Carmo《曲线与曲面的微分几何》 §2-4 切平面与映射的微分 — ManimGL OpenGL GPU 3D 幕（共 5 幕）
- Act2CurveVelocities3DGL:     过同一点 p 的 4 条不同曲面曲线及其共面 3D 速度箭头 → 展开切平面 T_p(S) + 法向量 N(q)
- Act5SaddleSphereCone3DGL:    三大经典 3D 对比：球面滑动切平面 / 马鞍面 z=x²-y² 横穿交线 y=±x / 圆锥顶点非正则反例
- Act6Pushforward3DGL:         球面→椭球面映射微分 dφ_p：两条不同曲率但同速的曲线推前后依然同速 + 切圆→切椭圆
- Act9HeightDistNormals3DGL:   外部点 p₀ 到椭球面距离极值连线沿法线（实时 dg_p(w)=0.00）+ 阿基米德微元保面积实时演示
- Act11WrapAndFold3DGL:        命题 3 双反例：平面精确等距双圈卷纸覆叠（局部≠全局）+ 球面垂直投影赤道折返压扁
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


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 0.90) -> np.ndarray:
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
    verdict_color: str | None = None,
) -> VGroup:
    v_col = verdict_color or col
    t_m = rich_zh_gl(title_s, font_size=17, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=17, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=15, color=v_col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=15, color=v_col, weight="BOLD")
    eq_m = rich_zh_gl(eq_s, font_size=17, color=WHITE) if "$" in eq_s else tex_gl(eq_s, font_size=21, color=WHITE)
    inner = VGroup(
        t_m,
        eq_m,
        rich_zh_gl(line1, font_size=14, color=line1_color),
        rich_zh_gl(line2, font_size=14, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
    _fit_w_gl(inner, 4.10)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.14)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.088) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


# ===========================================================================
# Act 2: 过同一点 p 的 4 条曲线及其共面速度箭头 → 切平面 T_p(S) + 法向量 N(q)
# ===========================================================================
class Act2CurveVelocities3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.9, 1.9, 0.95),
            y_range=(-1.9, 1.9, 0.95),
            z_range=(-0.8, 1.8, 0.65),
            width=4.6,
            height=4.6,
            depth=3.3,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.35)
        self.frame.reorient(34, 60, 0, center=_screen_shifted_center(ctr, 34, 0.65), height=6.1)

        header = make_header_gl(r"二、3D 实景：曲面曲线速度张成切平面 $T_p(S)$")
        hud = _make_hud(
            r"切向量与切平面 $T_p(S)$",
            r"w = \alpha'(0) \in T_p(S)",
            r"4 条不同方向/弯曲曲线过同一点 $p$",
            r"金色平面：$\mathrm{span}\{\mathbf{x}_u(q),\,\mathbf{x}_v(q)\}$",
            r"红箭 $N(q) \perp T_p(S)$ 为单位法向量！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_RED,
        )

        def surf_z(u: float, v: float) -> float:
            return float(0.62 * np.cos(0.68 * u) * np.cos(0.68 * v) + 0.10 * (u * u - v * v) + 0.08)

        surf = ParametricSurface(
            lambda u, v: axes.c2p(u, v, surf_z(u, v)),
            u_range=(-1.42, 1.42), v_range=(-1.42, 1.42),
            resolution=(30, 30), color=C_BLUE, opacity=0.38,
        )
        grid = Group()
        for k in np.linspace(-1.40, 1.40, 7):
            grid.add(ParametricCurve(
                lambda u, v0=k: axes.c2p(u, v0, surf_z(u, v0) + 0.005),
                t_range=(-1.42, 1.42, 0.10), color=C_BLUE_LIGHT, stroke_width=1.1, stroke_opacity=0.40,
            ))
            grid.add(ParametricCurve(
                lambda v, u0=k: axes.c2p(u0, v, surf_z(u0, v) + 0.005),
                t_range=(-1.42, 1.42, 0.10), color=C_BLUE_LIGHT, stroke_width=1.1, stroke_opacity=0.40,
            ))

        u0, v0 = 0.28, -0.22
        p0 = axes.c2p(u0, v0, surf_z(u0, v0))
        eps = 1e-4
        xu = (axes.c2p(u0 + eps, v0, surf_z(u0 + eps, v0)) - axes.c2p(u0 - eps, v0, surf_z(u0 - eps, v0))) / (2 * eps)
        xv = (axes.c2p(u0, v0 + eps, surf_z(u0, v0 + eps)) - axes.c2p(u0, v0 - eps, surf_z(u0, v0 - eps))) / (2 * eps)
        n_vec = np.cross(xu, xv)
        n_vec = n_vec / np.linalg.norm(n_vec)

        p_dot = _make_dot_gl(p0, C_GOLD, 0.095)

        # 4 distinct smooth curves alpha_i(t) passing through p0 at t=0
        curve_specs = [
            (lambda t: (u0 + 0.95 * t, v0 + 0.15 * t * t), C_BLUE_LIGHT),
            (lambda t: (u0 - 0.18 * t * t, v0 + 0.95 * t), C_GREEN),
            (lambda t: (u0 + 0.72 * t + 0.25 * t * t, v0 + 0.68 * t - 0.22 * t * t), C_PURPLE),
            (lambda t: (u0 - 0.78 * t, v0 + 0.56 * t + 0.28 * t * t), C_TEAL),
        ]
        curves = []
        vel_arrows = []
        for fn, col in curve_specs:
            cv = ParametricCurve(
                lambda t, f=fn: axes.c2p(f(t)[0], f(t)[1], surf_z(*f(t)) + 0.012),
                t_range=(-0.82, 0.82, 0.06), color=col, stroke_width=3.6,
            )
            cv.deactivate_depth_test()
            curves.append(cv)
            du = (fn(eps)[0] - fn(-eps)[0]) / (2 * eps)
            dv = (fn(eps)[1] - fn(-eps)[1]) / (2 * eps)
            w = du * xu + dv * xv
            w_u = w / np.linalg.norm(w)
            ar = arrow_3d_gl(p0, p0 + 1.08 * w_u, color=col, shaft_radius=0.028, tip_radius=0.072, tip_height=0.20, buff=0.08)
            ar.deactivate_depth_test()
            vel_arrows.append(ar)

        # Unfolding translucent gold tangent plane T_p(S)
        sc_trk = ValueTracker(0.05)
        e1 = xu / np.linalg.norm(xu)
        e2 = np.cross(n_vec, e1)

        def _build_tp() -> Polygon:
            s = sc_trk.get_value() * 1.28
            c_pts = [
                p0 - s * e1 - s * e2,
                p0 + s * e1 - s * e2,
                p0 + s * e1 + s * e2,
                p0 - s * e1 + s * e2,
            ]
            poly = Polygon(*c_pts, color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.26, stroke_width=2.6)
            poly.deactivate_depth_test()
            return poly

        tp_dyn = always_redraw(_build_tp)

        norm_arr = arrow_3d_gl(p0, p0 + 1.25 * n_vec, color=C_RED, shaft_radius=0.036, tip_radius=0.090, tip_height=0.25, buff=0.08)
        norm_arr.deactivate_depth_test()

        cap = make_caption_gl(r"在正则曲面 $S$ 上任选一点 $p$，画 4 条方向与弯曲程度各不相同的光滑曲线 $\alpha_1,\alpha_2,\alpha_3,\alpha_4$ 穿过 $p$！")
        self.play(FadeIn(header), FadeIn(hud), FadeIn(cap), ShowCreation(axes), FadeIn(surf), FadeIn(grid), FadeIn(p_dot), run_time=1.05)
        self.play(*[ShowCreation(c) for c in curves], run_time=1.15)
        self.bring_to_front(p_dot)
        self.play(*[FadeIn(a) for a in vel_arrows], run_time=0.85)
        self.bring_to_front(*vel_arrows, p_dot)
        self.wait(0.5)

        cap = _swap_caption_gl(
            self, cap,
            r"奇迹出现：所有 4 支速度向量 $\alpha_i'(0)$ 严丝合缝地共面，共同铺展成一张平坦的金色「切平面」$T_p(S)$！",
        )
        self.add(tp_dyn)
        self.bring_to_front(tp_dyn, *vel_arrows, p_dot)
        self.play(sc_trk.animate.set_value(1.0), run_time=1.4, rate_func=smooth)
        tp_static = _build_tp()
        self.remove(tp_dyn)
        self.add(tp_static)
        self.bring_to_front(tp_static, *vel_arrows, p_dot)

        # Tilt camera near grazing angle to visually verify coplanarity, then raise normal N(q)!
        self.play(
            self.frame.animate.reorient(76, 76, 0, center=_screen_shifted_center(ctr, 76, 0.62), height=5.95),
            run_time=2.2,
            rate_func=smooth,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"垂直于切平面 $T_p(S)$ 的红色单位法向量 $N(q) = (\mathbf{x}_u\wedge\mathbf{x}_v)/|\mathbf{x}_u\wedge\mathbf{x}_v|$ 唯一确定了法线方向！",
        )
        self.play(FadeIn(norm_arr), run_time=0.75)
        self.bring_to_front(norm_arr, p_dot)
        self.play(
            self.frame.animate.reorient(118, 66, 0, center=_screen_shifted_center(ctr, 118, 0.62), height=6.05),
            run_time=1.8,
            rate_func=smooth,
        )
        self.wait(0.6)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 5: 三大经典 3D 对比 — 球面 / 马鞍面横穿 / 圆锥顶点反例
# ===========================================================================
class Act5SaddleSphereCone3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.8, 1.8, 0.9),
            y_range=(-1.8, 1.8, 0.9),
            z_range=(-1.5, 1.6, 0.75),
            width=4.4,
            height=4.4,
            depth=3.6,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.05)
        self.frame.reorient(34, 64, 0, center=_screen_shifted_center(ctr, 34, 0.86), height=6.7)

        header = make_header_gl(r"五、3D 实景：球面、马鞍面横穿与圆锥反例")
        self.play(FadeIn(header), ShowCreation(axes), run_time=0.7)

        # ---- CASE 1: Unit Sphere S^2 sliding tangent plane ----
        hud1 = _make_hud(
            r"正例 1：单位球面 $S^2$",
            r"F(x,y,z)=x^2+y^2+z^2=1",
            r"梯度 $\nabla F(p) = 2p$ 沿径向向外",
            r"金色切面 $T_p(S^2) = p^\perp$ 处处留在球外",
            r"$\langle X - p,\; p \rangle = 0 \iff \langle X, p \rangle = 1$",
            C_BLUE_LIGHT,
            line1_color=C_RED,
            line2_color=C_GOLD,
        )
        R = 1.05
        sph = ParametricSurface(
            lambda th, ph: axes.c2p(R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)),
            u_range=(0.04, np.pi - 0.04), v_range=(0.0, 2.0 * np.pi),
            resolution=(32, 42), color=C_BLUE, opacity=0.25,
        )
        sph.deactivate_depth_test()
        s_wire = Group()
        for ph0 in np.linspace(0, np.pi, 6, endpoint=False):
            s_wire.add(ParametricCurve(
                lambda th, p0=ph0: axes.c2p(R * np.sin(th) * np.cos(p0), R * np.sin(th) * np.sin(p0), R * np.cos(th)),
                t_range=(0.0, 2.0 * np.pi, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.35,
            ))
        for th0 in (0.75, np.pi / 2, np.pi - 0.75):
            s_wire.add(ParametricCurve(
                lambda ph, t0=th0: axes.c2p(R * np.sin(t0) * np.cos(ph), R * np.sin(t0) * np.sin(ph), R * np.cos(t0)),
                t_range=(0.0, 2.0 * np.pi, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.35,
            ))

        th_t = ValueTracker(0.92)
        ph_t = ValueTracker(0.45)

        def _sph_frame():
            th, ph = th_t.get_value(), ph_t.get_value()
            n_dir = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            e_th = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
            e_ph = np.array([-np.sin(ph), np.cos(ph), 0.0])
            p = axes.c2p(*(R * n_dir))
            u_v = axes.c2p(*(0.78 * e_th)) - axes.c2p(0, 0, 0)
            v_v = axes.c2p(*(0.78 * e_ph)) - axes.c2p(0, 0, 0)
            n_v = axes.c2p(*(0.92 * n_dir)) - axes.c2p(0, 0, 0)
            poly = Polygon(p - u_v - v_v, p + u_v - v_v, p + u_v + v_v, p - u_v + v_v,
                           color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.28, stroke_width=2.5)
            arr = arrow_3d_gl(p, p + n_v, color=C_RED, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.07)
            grp = Group(poly, arr)
            grp.deactivate_depth_test()
            return grp

        sph_tp = always_redraw(_sph_frame)
        sph_dot = _make_dot_gl(axes.c2p(*(R * np.array([np.sin(0.92) * np.cos(0.45), np.sin(0.92) * np.sin(0.45), np.cos(0.92)]))), C_GOLD, 0.088)
        sph_dot.add_updater(lambda m: m.move_to(axes.c2p(
            R * np.sin(th_t.get_value()) * np.cos(ph_t.get_value()),
            R * np.sin(th_t.get_value()) * np.sin(ph_t.get_value()),
            R * np.cos(th_t.get_value()),
        )))

        cap = make_caption_gl(r"1. 球面 $S^2$：梯度 $\nabla F(p)=2p$ 沿径向，切平面 $T_p(S^2)=p^\perp$ 处处垂直于半径且停留在球面外侧！")
        self.play(FadeIn(hud1), FadeIn(cap), FadeIn(sph), FadeIn(s_wire), FadeIn(sph_tp), FadeIn(sph_dot), run_time=0.95)
        self.play(th_t.animate.set_value(1.38), ph_t.animate.set_value(1.85), run_time=2.5, rate_func=smooth)
        self.wait(0.4)
        sph_tp.clear_updaters()
        sph_dot.clear_updaters()
        self.play(*[FadeOut(m) for m in (hud1, sph, s_wire, sph_tp, sph_dot)], run_time=0.45)

        # ---- CASE 2: Saddle z = x^2 - y^2 (tangent plane CROSSES the surface!) ----
        hud2 = _make_hud(
            r"正例 2：马鞍面 $z = x^2 - y^2$",
            r"T_{(0,0,0)}(S) : \; z = 0",
            r"$f_x(0,0)=f_y(0,0)=0 \Rightarrow N=(0,0,1)$",
            r"切平面直接横穿曲面，交出两直线！",
            r"交线：$x^2 - y^2 = 0 \implies y = \pm x$",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
        )
        sad = ParametricSurface(
            lambda x, y: axes.c2p(x, y, 0.52 * (x * x - y * y)),
            u_range=(-1.28, 1.28), v_range=(-1.28, 1.28),
            resolution=(32, 32), color=C_TEAL, opacity=0.46,
        )
        sad_w = Group()
        for k in np.linspace(-1.25, 1.25, 7):
            sad_w.add(ParametricCurve(lambda x, y0=k: axes.c2p(x, y0, 0.52 * (x * x - y0 * y0)), t_range=(-1.28, 1.28, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.38))
            sad_w.add(ParametricCurve(lambda y, x0=k: axes.c2p(x0, y, 0.52 * (x0 * x0 - y * y)), t_range=(-1.28, 1.28, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.38))

        z0_plane = Polygon(
            axes.c2p(-1.38, -1.38, 0),
            axes.c2p(1.38, -1.38, 0),
            axes.c2p(1.38, 1.38, 0),
            axes.c2p(-1.38, 1.38, 0),
            color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.22, stroke_width=2.0,
        )
        z0_plane.deactivate_depth_test()
        line_p = Line(axes.c2p(-1.28, -1.28, 0), axes.c2p(1.28, 1.28, 0), color=C_GOLD, stroke_width=5.0)
        line_m = Line(axes.c2p(-1.28, 1.28, 0), axes.c2p(1.28, -1.28, 0), color=C_GOLD, stroke_width=5.0)
        line_p.deactivate_depth_test()
        line_m.deactivate_depth_test()
        sad_dot = _make_dot_gl(axes.c2p(0, 0, 0), C_GOLD, 0.095)
        sad_n = arrow_3d_gl(axes.c2p(0, 0, 0), axes.c2p(0, 0, 1.15), color=C_RED, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.08)
        sad_n.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"2. 打破误区！马鞍面 $z=x^2-y^2$ 在原点的切平面 $z=0$ 直接横穿曲面，交出两条亮金色直线 $y=\pm x$！",
        )
        self.play(
            FadeIn(hud2), FadeIn(sad), FadeIn(sad_w), FadeIn(z0_plane),
            ShowCreation(line_p), ShowCreation(line_m), FadeIn(sad_dot), FadeIn(sad_n),
            run_time=1.05,
        )
        self.bring_to_front(line_p, line_m, sad_n, sad_dot)
        self.play(
            self.frame.animate.reorient(78, 66, 0, center=_screen_shifted_center(ctr, 78, 0.86), height=6.6),
            run_time=2.6,
            rate_func=smooth,
        )
        self.wait(0.45)
        self.play(*[FadeOut(m) for m in (hud2, sad, sad_w, z0_plane, line_p, line_m, sad_dot, sad_n)], run_time=0.45)

        # ---- CASE 3: Non-regular counterexample Cone z = sqrt(x^2 + y^2) at apex ----
        hud3 = _make_hud(
            r"反例：圆锥 $z = \sqrt{x^2+y^2}$ 顶点",
            r"$p = (0,0,0)$（非正则点！）",
            r"红箭：6 条母线的切方向（围成 3D 锥面）",
            r"青箭：$w_1+w_2$ 指向锥内空腔（不相切！）",
            r"不存在二维切平面！",
            C_RED,
            line1_color=C_RED,
            line2_color=C_BLUE_LIGHT,
        )
        cone_s = ParametricSurface(
            lambda r, a: axes.c2p(r * np.cos(a), r * np.sin(a), r - 0.55),
            u_range=(0.01, 1.32), v_range=(0.0, 2.0 * np.pi),
            resolution=(18, 36), color=C_RED, opacity=0.26,
        )
        cone_s.deactivate_depth_test()
        cone_rim = ParametricCurve(
            lambda a: axes.c2p(1.32 * np.cos(a), 1.32 * np.sin(a), 1.32 - 0.55),
            t_range=(0, 2 * np.pi, 0.10), color=C_RED, stroke_width=2.6,
        )
        apex = axes.c2p(0, 0, -0.55)
        apex_dot = _make_dot_gl(apex, C_GOLD, 0.10)
        gen_arrows = Group()
        for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6.0:
            tip_p = axes.c2p(0.88 * np.cos(ang), 0.88 * np.sin(ang), 0.88 - 0.55)
            gen_arrows.add(arrow_3d_gl(apex, tip_p, color=C_RED, shaft_radius=0.026, tip_radius=0.068, tip_height=0.18, buff=0.08))
        gen_arrows.deactivate_depth_test()
        # Sum of two opposite generators w1 + w2 shoots straight up into the hollow interior!
        sum_arr = arrow_3d_gl(apex, axes.c2p(0, 0, 1.05 - 0.55), color=C_BLUE_LIGHT, shaft_radius=0.036, tip_radius=0.088, tip_height=0.24, buff=0.08)
        sum_arr.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"3. 非正则反例：圆锥顶点处的母线速度围成 3D 伞状锥面，对向两向量之和（青箭）刺入锥内空腔——没有切平面！",
        )
        self.play(
            FadeIn(hud3), FadeIn(cone_s), ShowCreation(cone_rim),
            FadeIn(gen_arrows), FadeIn(sum_arr), FadeIn(apex_dot),
            run_time=1.0,
        )
        self.bring_to_front(gen_arrows, sum_arr, apex_dot)
        self.play(
            self.frame.animate.reorient(22, 65, 0, center=_screen_shifted_center(ctr, 22, 0.86), height=6.6),
            run_time=2.3,
            rate_func=smooth,
        )
        self.wait(0.6)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 6: 映射微分 dφ_p — 两条不同曲率同速曲线推前仍同速 + 切圆 → 切椭圆
# ===========================================================================
class Act6Pushforward3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # Wide framing showing Sphere S^2 (left) -> Ellipsoid E (right)
        ctr = np.array([0.0, 0.0, 0.05])
        self.frame.reorient(8, 70, 0, center=_screen_shifted_center(ctr, 8, 0.15), height=6.9)

        header = make_header_gl(r"六、3D 实景：映射的微分 $d\varphi_p$（曲线推前）")
        hud = _make_hud(
            r"$\varphi: S^2 \to E,\;\; (x,y,z)\mapsto(ax,by,cz)$",
            r"d\varphi_p(w) := (\varphi\circ\alpha)'(0)",
            r"金/紫两条曲线：弯曲不同，在 $p$ 同速 $w$",
            r"推前之后在 $\varphi(p)$ 仍共切于红箭 $d\varphi_p(w)$！",
            r"白色切圆 $\xrightarrow{d\varphi_p}$ 金色切椭圆（线性！）",
            C_PURPLE,
            line1_color=C_GOLD,
            line2_color=C_PURPLE,
        )
        # Slightly shrink HUD to top-left so both 3D surfaces have wide horizontal room
        hud.scale(0.91)
        hud.to_corner(UL, buff=0.24)
        hud.fix_in_frame()

        c_left = np.array([-2.15, 0.0, -0.25])
        c_right = np.array([+2.20, 0.0, -0.25])
        R = 1.18
        ax_s, ay_s, az_s = 1.38, 0.96, 0.72

        def sph_xyz(th: float, ph: float) -> np.ndarray:
            return np.array([R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)])

        def phi_map(v: np.ndarray) -> np.ndarray:
            return np.array([ax_s * v[0], ay_s * v[1], az_s * v[2]])

        # Left sphere S^2
        s_surf = ParametricSurface(
            lambda th, ph: c_left + sph_xyz(th, ph),
            u_range=(0.05, np.pi - 0.05), v_range=(0, 2 * np.pi),
            resolution=(28, 38), color=C_BLUE, opacity=0.24,
        )
        s_surf.deactivate_depth_test()
        s_wire = Group()
        for ph0 in np.linspace(0, np.pi, 6, endpoint=False):
            s_wire.add(ParametricCurve(lambda th, p0=ph0: c_left + sph_xyz(th, p0), t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.30))
        for th0 in (0.75, np.pi / 2, np.pi - 0.75):
            s_wire.add(ParametricCurve(lambda ph, t0=th0: c_left + sph_xyz(t0, ph), t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.30))

        # Right ellipsoid E
        e_surf = ParametricSurface(
            lambda th, ph: c_right + phi_map(sph_xyz(th, ph)),
            u_range=(0.05, np.pi - 0.05), v_range=(0, 2 * np.pi),
            resolution=(28, 38), color=C_GREEN, opacity=0.24,
        )
        e_surf.deactivate_depth_test()
        e_wire = Group()
        for ph0 in np.linspace(0, np.pi, 6, endpoint=False):
            e_wire.add(ParametricCurve(lambda th, p0=ph0: c_right + phi_map(sph_xyz(th, p0)), t_range=(0, 2 * np.pi, 0.14), color=C_GREEN, stroke_width=0.9, stroke_opacity=0.30))
        for th0 in (0.75, np.pi / 2, np.pi - 0.75):
            e_wire.add(ParametricCurve(lambda ph, t0=th0: c_right + phi_map(sph_xyz(t0, ph)), t_range=(0, 2 * np.pi, 0.14), color=C_GREEN, stroke_width=0.9, stroke_opacity=0.30))

        # Base point p facing the viewer (y < 0 since camera at azimuth ~8 deg looks from -y toward +y!)
        th0, ph0 = 1.05, -1.18
        p_loc = sph_xyz(th0, ph0)
        p_w = c_left + p_loc
        q_loc = phi_map(p_loc)
        q_w = c_right + q_loc

        # Two curves with IDENTICAL velocity at t=0, VERY different 2nd derivatives!
        def a1_uv(t):
            return th0 + 0.58 * t, ph0 + 0.85 * t

        def a2_uv(t):
            return th0 + 0.58 * t + 0.75 * t * t, ph0 + 0.85 * t - 0.78 * t * t

        c_a1 = ParametricCurve(lambda t: c_left + 1.015 * sph_xyz(*a1_uv(t)), t_range=(-0.62, 0.62, 0.05), color=C_GOLD, stroke_width=4.2)
        c_a2 = ParametricCurve(lambda t: c_left + 1.015 * sph_xyz(*a2_uv(t)), t_range=(-0.62, 0.62, 0.05), color=C_PURPLE, stroke_width=4.2)
        c_g1 = ParametricCurve(lambda t: c_right + 1.015 * phi_map(sph_xyz(*a1_uv(t))), t_range=(-0.62, 0.62, 0.05), color=C_GOLD, stroke_width=4.2)
        c_g2 = ParametricCurve(lambda t: c_right + 1.015 * phi_map(sph_xyz(*a2_uv(t))), t_range=(-0.62, 0.62, 0.05), color=C_PURPLE, stroke_width=4.2)
        for m in (c_a1, c_a2, c_g1, c_g2):
            m.deactivate_depth_test()

        eps = 1e-4
        w_loc = (sph_xyz(*a1_uv(eps)) - sph_xyz(*a1_uv(-eps))) / (2 * eps)
        w_loc = 0.88 * w_loc / np.linalg.norm(w_loc)
        dw_loc = phi_map(w_loc)

        # Tangent plane orthonormal basis on S^2 at p
        e_th = np.array([np.cos(th0) * np.cos(ph0), np.cos(th0) * np.sin(ph0), -np.sin(th0)])
        e_ph = np.array([-np.sin(ph0), np.cos(ph0), 0.0])
        rad_t = 0.68

        tp_s = Polygon(
            p_w - 0.82 * e_th - 0.82 * e_ph, p_w + 0.82 * e_th - 0.82 * e_ph,
            p_w + 0.82 * e_th + 0.82 * e_ph, p_w - 0.82 * e_th + 0.82 * e_ph,
            color=C_BLUE_LIGHT, fill_color=C_BLUE_LIGHT, fill_opacity=0.16, stroke_width=1.8,
        )
        tp_s.deactivate_depth_test()

        tp_e = Polygon(
            q_w + phi_map(-0.82 * e_th - 0.82 * e_ph), q_w + phi_map(0.82 * e_th - 0.82 * e_ph),
            q_w + phi_map(0.82 * e_th + 0.82 * e_ph), q_w + phi_map(-0.82 * e_th + 0.82 * e_ph),
            color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.16, stroke_width=1.8,
        )
        tp_e.deactivate_depth_test()

        t_circ = ParametricCurve(
            lambda a: p_w + rad_t * (np.cos(a) * e_th + np.sin(a) * e_ph),
            t_range=(0, 2 * np.pi, 0.08), color=WHITE, stroke_width=3.2,
        )
        t_ell = ParametricCurve(
            lambda a: q_w + phi_map(rad_t * (np.cos(a) * e_th + np.sin(a) * e_ph)),
            t_range=(0, 2 * np.pi, 0.08), color=C_GOLD, stroke_width=3.2,
        )
        t_circ.deactivate_depth_test()
        t_ell.deactivate_depth_test()

        arr_w = arrow_3d_gl(p_w, p_w + w_loc, color=C_RED, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.07)
        arr_dw = arrow_3d_gl(q_w, q_w + dw_loc, color=C_RED, shaft_radius=0.032, tip_radius=0.080, tip_height=0.22, buff=0.07)
        arr_w.deactivate_depth_test()
        arr_dw.deactivate_depth_test()

        dp = _make_dot_gl(p_w, C_GOLD, 0.082)
        dq = _make_dot_gl(q_w, C_GOLD, 0.082)

        # Bridge arrow between S^2 and Ellipsoid
        bridge = arrow_3d_gl(np.array([-0.68, 0.0, 0.25]), np.array([+0.55, 0.0, 0.25]), color=C_GOLD, shaft_radius=0.032, tip_radius=0.085, tip_height=0.24, buff=0.02)
        bridge.deactivate_depth_test()

        cap = make_caption_gl(r"左球面 $S^2$ 上，金色 $\alpha_1$ 与紫色 $\alpha_2$ 弯曲完全不同，但在 $p$ 点共享同一红色速度向量 $w$！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(cap),
            FadeIn(s_surf), FadeIn(s_wire), FadeIn(e_surf), FadeIn(e_wire),
            FadeIn(bridge),
            run_time=1.05,
        )
        self.play(FadeIn(tp_s), ShowCreation(c_a1), ShowCreation(c_a2), FadeIn(arr_w), FadeIn(dp), run_time=1.15)
        self.wait(0.6)

        cap = _swap_caption_gl(
            self, cap,
            r"经光滑映射 $\varphi(x,y,z)=(ax,by,cz)$ 推前到右椭球面：像曲线 $\gamma_1,\gamma_2$ 依然共享同一速度 $d\varphi_p(w)$！",
        )
        self.play(FadeIn(tp_e), ShowCreation(c_g1), ShowCreation(c_g2), FadeIn(arr_dw), FadeIn(dq), run_time=1.2)
        self.wait(0.55)

        cap = _swap_caption_gl(
            self, cap,
            r"而且 $d\varphi_p: T_p(S^2) \to T_{\varphi(p)}(E)$ 是纯线性映射：把左边的白色切圆精准拉伸为右边的金色切椭圆！",
        )
        self.play(ShowCreation(t_circ), ShowCreation(t_ell), run_time=1.15)
        self.bring_to_front(arr_w, arr_dw, dp, dq)
        self.play(
            self.frame.animate.reorient(-14, 65, 0, center=_screen_shifted_center(ctr, -14, 0.15), height=6.8),
            run_time=2.3,
            rate_func=smooth,
        )
        self.wait(0.6)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 9: 距离极值连线沿法线 (dg_p=0) + 阿基米德微元保面积 3D 实时演示
# ===========================================================================
class Act9HeightDistNormals3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # ---- PART A: Squared distance g(p) = |p - p_0|^2 on ellipsoid ----
        ctr_a = np.array([0.42, 0.0, 0.10])
        self.frame.reorient(8, 72, 0, center=_screen_shifted_center(ctr_a, 8, 0.92), height=6.5)

        header = make_header_gl(r"九、3D 洞察：距离极值法线与阿基米德保面积")
        hud_a = _make_hud(
            r"例 3：平方距离 $g(p) = |p - p_0|^2$",
            r"dg_p(w) = 2\langle p - p_0,\; w \rangle",
            r"金线 $p-p_0$，红箭法向 $N(p)$，绿箭切向 $w$",
            r"当 $p$ 抵达最近点：$p-p_0 \parallel N(p)$！",
            r"极值点 $\iff dg_p(w) = 0$（正交！）",
            C_GREEN,
            line1_color=C_GOLD,
            line2_color=C_RED,
        )

        a, b, c = 1.25, 0.88, 0.78
        p0 = np.array([2.28, 0.0, 0.0])

        ell = ParametricSurface(
            lambda th, ph: np.array([a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph), c * np.cos(th)]),
            u_range=(0.05, np.pi - 0.05), v_range=(0, 2 * np.pi),
            resolution=(28, 38), color=C_BLUE, opacity=0.28,
        )
        ell.deactivate_depth_test()
        e_wire = Group()
        for ph0 in np.linspace(0, np.pi, 6, endpoint=False):
            e_wire.add(ParametricCurve(lambda th, p=ph0: np.array([a * np.sin(th) * np.cos(p), b * np.sin(th) * np.sin(p), c * np.cos(th)]), t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.34))
        meridian = ParametricCurve(lambda s: np.array([a * np.cos(s), 0.0, c * np.sin(s)]), t_range=(0, 2 * np.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=2.6)
        meridian.deactivate_depth_test()

        p0_dot = _make_dot_gl(p0, C_GOLD, 0.105)

        s_trk = ValueTracker(1.20)

        def get_state():
            s = s_trk.get_value()
            p = np.array([a * np.cos(s), 0.0, c * np.sin(s)])
            w_raw = np.array([-a * np.sin(s), 0.0, c * np.cos(s)])
            w_u = w_raw / np.linalg.norm(w_raw)
            n_raw = np.array([p[0] / (a * a), 0.0, p[2] / (c * c)])
            n_u = n_raw / np.linalg.norm(n_raw)
            diff = p - p0
            g_val = float(np.dot(diff, diff))
            dg_val = float(2.0 * np.dot(diff, w_u))
            return p, w_u, n_u, g_val, dg_val

        p_dot = _make_dot_gl(get_state()[0], WHITE, 0.088)
        p_dot.add_updater(lambda m: m.move_to(get_state()[0]))

        def _build_dist_rig() -> Group:
            p, w_u, n_u, _, _ = get_state()
            e_y = np.array([0.0, 1.0, 0.0])
            tp = Polygon(
                p - 0.56 * w_u - 0.56 * e_y, p + 0.56 * w_u - 0.56 * e_y,
                p + 0.56 * w_u + 0.56 * e_y, p - 0.56 * w_u + 0.56 * e_y,
                color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.22, stroke_width=1.9,
            )
            seg = Line(p0, p, color=C_GOLD, stroke_width=4.0)
            a_n = arrow_3d_gl(p, p + 0.88 * n_u, color=C_RED, shaft_radius=0.030, tip_radius=0.075, tip_height=0.20, buff=0.06)
            a_w = arrow_3d_gl(p, p + 0.85 * w_u, color=C_GREEN, shaft_radius=0.028, tip_radius=0.070, tip_height=0.19, buff=0.06)
            grp = Group(tp, seg, a_n, a_w)
            grp.deactivate_depth_test()
            return grp

        rig_init = _build_dist_rig()
        rig = always_redraw(_build_dist_rig)

        # Live readout card
        gt = tex_gl(r"g(p) = |p-p_0|^2 =", font_size=18, color=C_GOLD)
        gn = DecimalNumber(get_state()[3], num_decimal_places=2, font_size=18, color=C_GOLD)
        dt = tex_gl(r"dg_p(w) =", font_size=18, color=C_GREEN)
        dn = DecimalNumber(get_state()[4], num_decimal_places=2, include_sign=True, font_size=18, color=C_GREEN)
        rc_in = VGroup(
            VGroup(gt, gn).arrange(RIGHT, buff=0.08),
            VGroup(dt, dn).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        rc = make_card_gl(rc_in, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
        rc.next_to(hud_a, DOWN, buff=0.20, aligned_edge=LEFT)
        rc.fix_in_frame()

        cap = make_caption_gl(r"一般位置上，金线 $p-p_0$ 斜交于切平面，$dg_p(w)\neq 0$；看它滑向最近点 $p=(a,0,0)$！")
        self.play(
            FadeIn(header), FadeIn(hud_a), FadeIn(rc), FadeIn(cap),
            FadeIn(ell), FadeIn(e_wire), ShowCreation(meridian),
            FadeIn(rig_init), FadeIn(p0_dot), FadeIn(p_dot),
            run_time=1.0,
        )
        self.remove(rig_init)
        self.add(rig)
        self.bring_to_front(rig, p0_dot, p_dot)
        gn.add_updater(lambda d: (d.set_value(get_state()[3]), d.set_color(C_GOLD), d.fix_in_frame()))
        dn.add_updater(lambda d: (d.set_value(get_state()[4]), d.set_color(C_GREEN), d.fix_in_frame()))
        self.play(s_trk.animate.set_value(0.0), run_time=2.0, rate_func=smooth)
        cap = _swap_caption_gl(
            self, cap,
            r"抵达最近点！$dg_p(w) = 0.00$，金线 $p-p_0$ 与红色法向量 $N(p)$ 完美重合（垂直于切平面）！",
        )
        self.wait(1.0)
        cap = _swap_caption_gl(
            self, cap,
            r"越过最近点后，$dg_p(w)$ 由正转负，金线 $p-p_0$ 与红色法向量再次分离！",
        )
        self.play(s_trk.animate.set_value(-0.95), run_time=1.35, rate_func=smooth)

        for _m in (rig, p_dot, gn, dn):
            _m.clear_updaters()
        self.play(*[FadeOut(m) for m in (hud_a, rc, ell, e_wire, meridian, rig, p0_dot, p_dot)], run_time=0.45)

        # ---- PART B: Archimedes area-preserving patch projection (S^2 -> Cylinder C_0) ----
        ctr_b = np.array([0.0, 0.0, 0.0])
        self.frame.reorient(28, 68, 0, center=_screen_shifted_center(ctr_b, 28, 0.98), height=6.4)

        hud_b = _make_hud(
            r"例 4：阿基米德径向投影（§2-5 先声）",
            r"(\theta,\phi) \longmapsto (\theta,\,\sin\phi)",
            r"金片：球面 $S^2$ 上的微元矩形",
            r"绿片：外切圆柱 $C_0$ 上的投影微元",
            r"纬线拉长 $\times$ 经线压短 $\equiv 1.00$！",
            C_PURPLE,
            line1_color=C_GOLD,
            line2_color=C_GREEN,
        )

        R_s = 1.25
        sph_b = ParametricSurface(
            lambda ph, th: np.array([R_s * np.cos(ph) * np.cos(th), R_s * np.cos(ph) * np.sin(th), R_s * np.sin(ph)]),
            u_range=(-np.pi / 2.0 + 0.003, np.pi / 2.0 - 0.003), v_range=(0, 2 * np.pi),
            resolution=(28, 38), color=C_BLUE, opacity=0.22,
        )
        sph_b.deactivate_depth_test()
        cyl_b = ParametricSurface(
            lambda z, th: np.array([R_s * np.cos(th), R_s * np.sin(th), R_s * z]),
            u_range=(-0.98, 0.98), v_range=(0, 2 * np.pi),
            resolution=(16, 36), color=C_PURPLE, opacity=0.14,
        )
        cyl_b.deactivate_depth_test()
        c_top = ParametricCurve(lambda th: np.array([R_s * np.cos(th), R_s * np.sin(th), R_s * 0.98]), t_range=(0, 2 * np.pi, 0.10), color=C_PURPLE, stroke_width=2.0, stroke_opacity=0.65)
        c_bot = ParametricCurve(lambda th: np.array([R_s * np.cos(th), R_s * np.sin(th), -R_s * 0.98]), t_range=(0, 2 * np.pi, 0.10), color=C_PURPLE, stroke_width=2.0, stroke_opacity=0.65)
        eq_ring = ParametricCurve(lambda th: np.array([R_s * np.cos(th), R_s * np.sin(th), 0.0]), t_range=(0, 2 * np.pi, 0.10), color=C_BLUE_LIGHT, stroke_width=1.4, stroke_opacity=0.45)

        phi_trk = ValueTracker(0.08)
        dth, dph = 0.24, 0.18
        th_c = -0.50

        def _build_arch_patches() -> Group:
            ph_c = phi_trk.get_value()
            p_s = ParametricSurface(
                lambda ph, th: np.array([R_s * np.cos(ph) * np.cos(th), R_s * np.cos(ph) * np.sin(th), R_s * np.sin(ph)]),
                u_range=(ph_c - dph, ph_c + dph), v_range=(th_c - dth, th_c + dth),
                resolution=(8, 8), color=C_GOLD, opacity=0.78,
            )
            p_c = ParametricSurface(
                lambda ph, th: np.array([R_s * np.cos(th), R_s * np.sin(th), R_s * np.sin(ph)]),
                u_range=(ph_c - dph, ph_c + dph), v_range=(th_c - dth, th_c + dth),
                resolution=(8, 8), color=C_GREEN, opacity=0.68,
            )
            rays = Group()
            for sp in (-dph, dph):
                for st in (-dth, dth):
                    p1 = np.array([R_s * np.cos(ph_c + sp) * np.cos(th_c + st), R_s * np.cos(ph_c + sp) * np.sin(th_c + st), R_s * np.sin(ph_c + sp)])
                    p2 = np.array([R_s * np.cos(th_c + st), R_s * np.sin(th_c + st), R_s * np.sin(ph_c + sp)])
                    rays.add(Line(p1, p2, color=WHITE, stroke_width=2.0, stroke_opacity=0.72))
            grp = Group(p_s, p_c, rays)
            grp.deactivate_depth_test()
            return grp

        arch_init = _build_arch_patches()
        arch_dyn = always_redraw(_build_arch_patches)

        # Live scale readout card (clean Chinese labels)
        lt1 = rich_zh_gl(r"纬线 $1/\cos\phi =$", font_size=14, color=C_GOLD)
        ln1 = DecimalNumber(1.0, num_decimal_places=2, font_size=17, color=C_GOLD)
        lt2 = rich_zh_gl(r"经线 $\cos\phi =$", font_size=14, color=C_GREEN)
        ln2 = DecimalNumber(1.0, num_decimal_places=2, font_size=17, color=C_GREEN)
        lt3 = rich_zh_gl(r"面积比 $=$", font_size=14, color=WHITE)
        ln3 = DecimalNumber(1.0, num_decimal_places=2, font_size=18, color=C_BLUE_LIGHT)
        ar_in = VGroup(
            VGroup(lt1, ln1).arrange(RIGHT, buff=0.08),
            VGroup(lt2, ln2).arrange(RIGHT, buff=0.08),
            VGroup(lt3, ln3).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        ar_card = make_card_gl(ar_in, border_color=C_PURPLE, pad_x=0.22, pad_y=0.12)
        ar_card.next_to(hud_b, DOWN, buff=0.20, aligned_edge=LEFT)
        ar_card.fix_in_frame()

        new_cap_b = make_caption_gl(
            r"再看阿基米德投影：金色球面微元升向高纬度时，绿色圆柱像变宽 $1/\cos\phi$、变扁 $\cos\phi$，面积比恒为 $1.00$！"
        )
        self.play(
            FadeOut(cap), FadeIn(new_cap_b),
            FadeIn(hud_b), FadeIn(ar_card),
            FadeIn(sph_b), FadeIn(cyl_b), ShowCreation(c_top), ShowCreation(c_bot), ShowCreation(eq_ring),
            FadeIn(arch_init),
            run_time=0.95,
        )
        cap = new_cap_b
        self.remove(arch_init)
        self.add(arch_dyn)
        ln1.add_updater(lambda d: (d.set_value(1.0 / np.cos(phi_trk.get_value())), d.set_color(C_GOLD), d.fix_in_frame()))
        ln2.add_updater(lambda d: (d.set_value(np.cos(phi_trk.get_value())), d.set_color(C_GREEN), d.fix_in_frame()))
        ln3.add_updater(lambda d: (d.set_value(1.0), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        self.play(phi_trk.animate.set_value(1.12), run_time=2.9, rate_func=smooth)
        self.wait(0.85)
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 11: 命题 3 双反例 — 精确等距双圈卷纸覆叠 + 球面赤道垂直投影折叠
# ===========================================================================
class Act11WrapAndFold3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # ---- PART A: Isometric wrapping covering map R^2 -> Cylinder C ----
        ctr_a = np.array([0.0, 0.0, 0.0])
        self.frame.reorient(22, 56, 0, center=_screen_shifted_center(ctr_a, 22, 0.85), height=6.9)

        header = make_header_gl(r"十一、3D 反例：卷纸覆叠与赤道折叠")
        hud_a = _make_hud(
            r"反例 1：局部微分同胚 $\not\Rightarrow$ 全局",
            r"\varphi(u,v) = (\cos u,\,\sin u,\,v)",
            r"绿片与金片在平面相距 $\Delta u = 2\pi$",
            r"卷成圆柱后精确叠合到同一位置！",
            r"处处 $\det(d\varphi)=1$，却无穷对一！",
            C_TEAL,
            line1_color=C_GREEN,
            line2_color=C_GOLD,
        )

        k_trk = ValueTracker(0.02)
        u_max = 1.45 * np.pi  # spans 2.9*pi (> 1 full revolution so u=-pi and u=+pi overlap!)
        r_cyl = 0.92

        def _wrap_pt(u: float, v: float, k: float) -> np.ndarray:
            # Tiny spiral gap 0.065*k*(u/(2*pi)) lets viewer clearly see double-layer overlap
            if k < 1e-3:
                return np.array([u * 0.42, 0.0, v])
            rad = r_cyl / k + 0.055 * k * (u / (2.0 * np.pi))
            ang = k * u
            x = rad * np.sin(ang)
            y = rad * (1.0 - np.cos(ang)) - r_cyl * k
            # Compress horizontal spread slightly when nearly flat so strip stays nicely framed
            s_fit = 0.56 + 0.44 * k
            return np.array([x * s_fit, y * s_fit, v])

        def _build_sheet() -> Group:
            k = k_trk.get_value()
            sf = ParametricSurface(
                lambda u, v: _wrap_pt(u, v, k),
                u_range=(-u_max, u_max), v_range=(-0.92, 0.92),
                resolution=(34, 10), color=C_TEAL, opacity=0.38,
            )
            p_green = ParametricSurface(
                lambda u, v: _wrap_pt(u, v, k) + np.array([0.0, 0.0, 0.008]),
                u_range=(-np.pi - 0.30, -np.pi + 0.30), v_range=(-0.34, 0.34),
                resolution=(8, 6), color=C_GREEN, opacity=0.88,
            )
            p_gold = ParametricSurface(
                lambda u, v: _wrap_pt(u, v, k) + np.array([0.0, 0.0, -0.008]),
                u_range=(+np.pi - 0.30, +np.pi + 0.30), v_range=(-0.34, 0.34),
                resolution=(8, 6), color=C_GOLD, opacity=0.68,
            )
            b_top = ParametricCurve(lambda u: _wrap_pt(u, 0.92, k), t_range=(-u_max, u_max, 0.16), color=C_BLUE_LIGHT, stroke_width=2.2)
            b_bot = ParametricCurve(lambda u: _wrap_pt(u, -0.92, k), t_range=(-u_max, u_max, 0.16), color=C_BLUE_LIGHT, stroke_width=2.2)
            grp = Group(sf, b_top, b_bot, p_green, p_gold)
            grp.deactivate_depth_test()
            return grp

        sheet_init = _build_sheet()
        sheet_dyn = always_redraw(_build_sheet)

        cap = make_caption_gl(r"1. 平坦纸带上的绿片（$u=-\pi$）与金片（$u=+\pi$）相隔 $2\pi$；现在把它无拉伸地卷成圆柱面！")
        self.play(FadeIn(header), FadeIn(hud_a), FadeIn(cap), FadeIn(sheet_init), run_time=1.0)
        self.wait(0.55)
        self.remove(sheet_init)
        self.add(sheet_dyn)
        self.play(
            k_trk.animate.set_value(1.0),
            self.frame.animate.reorient(38, 52, 0, center=_screen_shifted_center(ctr_a, 38, 0.85), height=6.6),
            run_time=2.8,
            rate_func=smooth,
        )
        sheet_end = _build_sheet()
        self.remove(sheet_dyn)
        self.add(sheet_end)
        cap = _swap_caption_gl(
            self, cap,
            r"绿片与金片在圆柱背面重合了！$\varphi$ 处处是完美的局部微分同胚，但因失去全局单射而不是微分同胚！",
        )
        self.play(
            self.frame.animate.reorient(195, 56, 0, center=_screen_shifted_center(ctr_a, 195, 0.85), height=6.4),
            run_time=2.0,
            rate_func=smooth,
        )
        self.wait(0.5)
        self.play(FadeOut(hud_a), FadeOut(sheet_end), run_time=0.45)

        # ---- PART B: Sphere vertical projection fold pi(x,y,z) = (x,y) ----
        self.frame.reorient(28, 62, 0, center=_screen_shifted_center(ctr_a, 28, 0.85), height=6.5)
        hud_b = _make_hud(
            r"反例 2：$d\pi_p$ 在赤道退化折叠",
            r"\pi(x,y,z) = (x,\; y)",
            r"蓝（北半球）与紫（南半球）压扁重合",
            r"红箭 $w=(0,0,1)\in T_p S^2$ 被压成 $\mathbf{0}$！",
            r"赤道 $z=0$ 处 $\det(d\pi_p)=0$，不可逆！",
            C_RED,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_RED,
        )

        f_trk = ValueTracker(0.0)
        Rf = 1.32

        def _build_fold() -> Group:
            s = f_trk.get_value()
            z_sc = 1.0 - 0.96 * s
            north = ParametricSurface(
                lambda th, ph: np.array([Rf * np.sin(th) * np.cos(ph), Rf * np.sin(th) * np.sin(ph), Rf * z_sc * np.cos(th) + 0.015 * s]),
                u_range=(0.004, np.pi / 2), v_range=(0, 2 * np.pi),
                resolution=(18, 32), color=C_BLUE, opacity=0.36,
            )
            south = ParametricSurface(
                lambda th, ph: np.array([Rf * np.sin(th) * np.cos(ph), Rf * np.sin(th) * np.sin(ph), Rf * z_sc * np.cos(th) - 0.015 * s]),
                u_range=(np.pi / 2, np.pi - 0.004), v_range=(0, 2 * np.pi),
                resolution=(18, 32), color=C_PURPLE, opacity=0.36,
            )
            lat_n = ParametricCurve(
                lambda ph: np.array([Rf * np.sin(0.85) * np.cos(ph), Rf * np.sin(0.85) * np.sin(ph), Rf * z_sc * np.cos(0.85) + 0.016 * s]),
                t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=1.4, stroke_opacity=0.65,
            )
            lat_s = ParametricCurve(
                lambda ph: np.array([Rf * np.sin(np.pi - 0.58) * np.cos(ph), Rf * np.sin(np.pi - 0.58) * np.sin(ph), Rf * z_sc * np.cos(np.pi - 0.58) - 0.016 * s]),
                t_range=(0, 2 * np.pi, 0.14), color=C_PURPLE, stroke_width=1.4, stroke_opacity=0.65,
            )
            eq_c = ParametricCurve(
                lambda ph: np.array([Rf * np.cos(ph), Rf * np.sin(ph), 0.0]),
                t_range=(0, 2 * np.pi, 0.12), color=C_GOLD, stroke_width=4.6,
            )
            p_eq = np.array([Rf, 0.0, 0.0])
            w_arr = arrow_3d_gl(p_eq, p_eq + np.array([0.0, 0.0, 0.98 * (1.0 - s)]), color=C_RED, shaft_radius=0.036, tip_radius=0.088, tip_height=0.22, buff=0.06)
            grp = Group(south, north, lat_s, lat_n, eq_c, w_arr)
            grp.deactivate_depth_test()
            return grp

        fold_init = _build_fold()
        fold_dyn = always_redraw(_build_fold)
        eq_dot = _make_dot_gl(np.array([Rf, 0.0, 0.0]), C_GOLD, 0.095)

        cap_b = make_caption_gl(
            r"2. 垂直投影 $\pi(x,y,z)=(x,y)$：观察金色赤道上的红色竖直切向量 $w=(0,0,1)$ 如何被压扁成零向量！"
        )
        self.play(FadeOut(cap), FadeIn(cap_b), FadeIn(hud_b), FadeIn(fold_init), FadeIn(eq_dot), run_time=0.95)
        cap = cap_b
        self.bring_to_front(eq_dot)
        self.wait(1.15)
        self.remove(fold_init)
        self.add(fold_dyn)
        self.bring_to_front(fold_dyn, eq_dot)
        self.play(f_trk.animate.set_value(1.0), run_time=2.5, rate_func=smooth)
        fold_end = _build_fold()
        self.remove(fold_dyn)
        self.add(fold_end)
        self.bring_to_front(eq_dot)
        cap = _swap_caption_gl(
            self, cap,
            r"南北半球在金色赤道处折返叠成双层圆盘：此处 $d\pi_p(0,0,1)=\mathbf{0}$ 退化，反函数定理失效！",
        )
        self.wait(1.05)
        _fade_out_all(self, run_time=0.55)
