"""
do Carmo《曲线与曲面的微分几何》 §2-2 正则曲面与正则值的原像 — ManimGL OpenGL GPU 3D 幕（共 5 幕）
- Act2PatchMapping3DGL:       平坦 (u,v) 网格弯曲贴合 3D 曲面片 + x_u, x_v, x_u ∧ x_v 实体箭头
- Act4Counterexamples3DGL:    三大反例 3D：折纸 z=|x|、圆锥捏扁 u→0、8 字柱面 (sin t, sin 2t, z)
- Act6SphereAtlases3DGL:      单位球面 S² 三种覆盖：6 张半球片 / 经纬度漏缝 / 球极投影光线
- Act9HyperboloidPhase3DGL:   x²+y²-z² = a 实时临界值相变（单叶双曲面 → 双叶圆锥奇点 → 双叶双曲面）
- Act10TorusAndRevolution3DGL: 环面 T² 膨胀触轴奇点 (r→a) + 经线绕 z 轴 0°→360° 动态扫掠旋转面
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
    Transform,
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


def _swap_caption_gl(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.38) -> VGroup:
    new_cap = make_caption_gl(text)
    if current is not None:
        scene.play(FadeOut(current), run_time=0.16)
    scene.play(FadeIn(new_cap), run_time=run_time)
    return new_cap


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.15) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    cam_right = np.array([np.cos(th), np.sin(th), 0.0])
    return box_center - left_shift * cam_right


def _make_hud(
    title_s: str, eq_s: str, line1: str, line2: str, verdict: str, col: str,
    *, line2_color: str = C_BLUE_LIGHT,
) -> VGroup:
    t_m = rich_zh_gl(title_s, font_size=18, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=18, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=16, color=col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=16, color=col, weight="BOLD")
    inner = VGroup(
        t_m,
        tex_gl(eq_s, font_size=22, color=WHITE),
        rich_zh_gl(line1, font_size=15, color=C_MUTED),
        rich_zh_gl(line2, font_size=15, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
    _fit_w_gl(inner, 4.10)
    card = make_card_gl(inner, border_color=col, pad_x=0.24, pad_y=0.15)
    card.to_corner(UL, buff=0.30)
    card.fix_in_frame()
    return card


def _update_surface_vec(
    surf: ParametricSurface,
    axes: ThreeDAxes,
    uv_xyz_fn,
    u_vals: np.ndarray,
    v_vals: np.ndarray,
    *,
    eps: float = 1e-4,
    color: str | None = None,
    opacity: float | None = None,
) -> None:
    """Fast pure-NumPy in-place updater for ParametricSurface (50x faster than always_redraw!)."""
    o = axes.c2p(0.0, 0.0, 0.0)
    sx = axes.c2p(1.0, 0.0, 0.0) - o
    sy = axes.c2p(0.0, 1.0, 0.0) - o
    sz = axes.c2p(0.0, 0.0, 1.0) - o
    basis = np.vstack([sx, sy, sz])  # shape (3, 3)

    uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
    uf, vf = uu.ravel(), vv.ravel()

    def _to_world(u_arr, v_arr):
        x, y, z = uv_xyz_fn(u_arr, v_arr)
        coords = np.column_stack([x, y, z])
        return o + coords @ basis

    surf.data["point"][:] = _to_world(uf, vf)
    surf.data["du_point"][:] = _to_world(uf + eps, vf)
    surf.data["dv_point"][:] = _to_world(uf, vf + eps)
    if color is not None or opacity is not None:
        surf.set_color(color, opacity=opacity)
    surf.note_changed_data()


# ===========================================================================
# Act 2: 平坦 (u,v) 网格弯曲贴合 3D 曲面片 + x_u, x_v, x_u ∧ x_v 实体箭头
# ===========================================================================
class Act2PatchMapping3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.8, 1.8, 0.9),
            y_range=(-1.8, 1.8, 0.9),
            z_range=(-1.2, 1.8, 0.6),
            width=4.2,
            height=4.2,
            depth=3.1,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.25)
        self.frame.reorient(34, 62, 0, center=_screen_shifted_center(ctr, 34, 1.12), height=7.25)

        header = make_header_gl(r"二、3D 实景：局部坐标片 $\mathbf{x}(u, v)$ 与切标架")
        hud = _make_hud(
            r"局部参数化 $\mathbf{x}: U \to V \cap S$",
            r"\mathbf{x}(u,v) = \bigl(x(u,v),\,y(u,v),\,z(u,v)\bigr)",
            r"红箭 $\mathbf{x}_u$、绿箭 $\mathbf{x}_v$ 沿坐标曲线相切",
            r"紫箭 $\mathbf{x}_u \wedge \mathbf{x}_v$ 垂直于曲面",
            r"正则性：$\mathbf{x}_u \wedge \mathbf{x}_v \neq \mathbf{0}$",
            C_GOLD,
            line2_color=C_PURPLE,
        )
        cap = make_caption_gl(r"先看一张平坦的二维开区域 $U \subset \mathbb{R}^2$（红色 $u$-线与绿色 $v$-线正交交织）")

        def surf_xyz(u: float, v: float, m: float) -> tuple[float, float, float]:
            z_flat = -0.35
            z_bent = 0.26 * (u**2 - v**2) + 0.42 * np.cos(0.75 * u) * np.cos(0.75 * v) + 0.15
            return u, v, (1.0 - m) * z_flat + m * z_bent

        def _build_patch(m: float) -> Group:
            s = ParametricSurface(
                lambda u, v: axes.c2p(*surf_xyz(u, v, m)),
                u_range=(-1.25, 1.25), v_range=(-1.25, 1.25),
                resolution=(26, 26), color=C_BLUE, opacity=0.42,
            )
            lines = Group()
            for vv in np.linspace(-1.25, 1.25, 6):
                lines.add(ParametricCurve(
                    lambda u, v0=vv: axes.c2p(*surf_xyz(u, v0, m)),
                    t_range=(-1.25, 1.25, 0.08), color=C_RED, stroke_width=2.0, stroke_opacity=0.72,
                ))
            for uu in np.linspace(-1.25, 1.25, 6):
                lines.add(ParametricCurve(
                    lambda v, u0=uu: axes.c2p(*surf_xyz(u0, v, m)),
                    t_range=(-1.25, 1.25, 0.08), color=C_GREEN, stroke_width=2.0, stroke_opacity=0.72,
                ))
            return Group(s, lines)

        # Since surf_xyz is linear in m, Transform(flat, bent) is 100% mathematically exact and ~6x faster!
        static_patch = _build_patch(0.0)
        bent_target = _build_patch(1.0)
        self.play(FadeIn(header), FadeIn(hud), FadeIn(cap), ShowCreation(axes), FadeIn(static_patch), run_time=1.15)
        self.wait(0.8)

        # Bend the flat coordinate grid smoothly into the 3D saddle-dome surface!
        cap = _swap_caption_gl(
            self, cap,
            r"施加光滑映射 $\mathbf{x}(u, v)$：不撕裂、不自交、不捏尖，平坦 $(u, v)$ 网格优雅弯曲成三维曲面片 $V \cap S$！",
        )
        self.play(Transform(static_patch, bent_target), run_time=2.8, rate_func=smooth)

        # Point q = (0.25, -0.25) tangent vectors x_u, x_v and normal x_u ∧ x_v
        u0, v0 = 0.25, -0.25
        eps = 1e-4
        p0 = axes.c2p(*surf_xyz(u0, v0, 1.0))
        xu = (axes.c2p(*surf_xyz(u0 + eps, v0, 1.0)) - axes.c2p(*surf_xyz(u0 - eps, v0, 1.0))) / (2 * eps)
        xv = (axes.c2p(*surf_xyz(u0, v0 + eps, 1.0)) - axes.c2p(*surf_xyz(u0, v0 - eps, 1.0))) / (2 * eps)
        xu = 1.05 * xu / np.linalg.norm(xu)
        xv = 1.05 * xv / np.linalg.norm(xv)
        xn = np.cross(xu, xv)
        xn = 1.15 * xn / np.linalg.norm(xn)

        tan_para = Polygon(
            p0, p0 + 0.72 * xu, p0 + 0.72 * xu + 0.72 * xv, p0 + 0.72 * xv,
            fill_color=C_GOLD, fill_opacity=0.35, stroke_color=C_GOLD, stroke_width=2.2,
        )
        p_dot = Sphere(radius=0.095, color=C_GOLD, resolution=(20, 14)).move_to(p0)
        au = arrow_3d_gl(p0, p0 + xu, color=C_RED, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.08)
        av = arrow_3d_gl(p0, p0 + xv, color=C_GREEN, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.08)
        an = arrow_3d_gl(p0, p0 + xn, color=C_PURPLE, shaft_radius=0.038, tip_radius=0.095, tip_height=0.24, buff=0.08)
        for m in (tan_para, p_dot, au, av, an):
            m.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"在每点 $p = \mathbf{x}(q)$，红 $\mathbf{x}_u$ 与绿 $\mathbf{x}_v$ 线性无关，张开金色切平行四边形，紫法向 $\mathbf{x}_u \wedge \mathbf{x}_v \neq \mathbf{0}$！",
        )
        self.play(FadeIn(tan_para), FadeIn(p_dot), FadeIn(au), FadeIn(av), FadeIn(an), run_time=1.0)
        self.bring_to_front(tan_para, au, av, an, p_dot, header, hud, cap)
        self.play(self.frame.animate.increment_theta(58 * np.pi / 180), run_time=3.6, rate_func=smooth)
        self.wait(1.0)

        self.play(
            FadeOut(Group(axes, static_patch, tan_para, p_dot, au, av, an)),
            FadeOut(header), FadeOut(hud), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 4: 三大反例 3D — 为什么三条条件缺一不可？
# ===========================================================================
class Act4Counterexamples3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.8, 1.8, 0.9),
            y_range=(-1.8, 1.8, 0.9),
            z_range=(-1.3, 1.8, 0.6),
            width=4.1,
            height=4.1,
            depth=3.2,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.28)
        self.frame.reorient(32, 66, 0, center=_screen_shifted_center(ctr, 32, 1.18), height=8.1)

        header = make_header_gl("四、3D 反例：三条条件为何缺一不可？")

        # --- Counterexample 1: Creased roof z = |x| (fails differentiability!) ---
        hud1 = _make_hud(
            "反例 1：缺条件 1（可微性）",
            r"z = |x|",
            r"左右两片平面沿 $y$ 轴硬折衔接",
            r"在 $x = 0$ 处偏导 $z_x$ 不存在",
            "尖锐折痕：无唯一切平面！",
            C_RED,
        )
        wing_r = ParametricSurface(lambda x, y: axes.c2p(x, y, x), u_range=(0.0, 1.35), v_range=(-1.25, 1.25), resolution=(12, 12), color=C_BLUE, opacity=0.45)
        wing_l = ParametricSurface(lambda x, y: axes.c2p(x, y, -x), u_range=(-1.35, 0.0), v_range=(-1.25, 1.25), resolution=(12, 12), color=C_PURPLE, opacity=0.45)
        crease = Line(axes.c2p(0.0, -1.25, 0.0), axes.c2p(0.0, 1.25, 0.0), color=C_GOLD, stroke_width=6.0)
        crease.deactivate_depth_test()

        cap = make_caption_gl(r"反例 1（缺可微性）：折纸曲面 $z = |x|$ 沿金色 $y$ 轴出现尖锐折棱，切平面左右突变！")
        self.play(FadeIn(header), FadeIn(hud1), FadeIn(cap), ShowCreation(axes), FadeIn(wing_l), FadeIn(wing_r), ShowCreation(crease), run_time=1.2)
        self.bring_to_front(crease, header, hud1, cap)
        self.play(self.frame.animate.increment_theta(-42 * np.pi / 180), run_time=2.6, rate_func=smooth)
        self.wait(0.8)

        # --- Counterexample 2: Single Cone x(u,v) = (u cos v, u sin v, u) pinching at u = 0! ---
        hud2 = _make_hud(
            "反例 2：缺条件 3（正则性）",
            r"\mathbf{x}(u,v) = (u\cos v,\; u\sin v,\; u)",
            r"$\mathbf{x}_v = (-u\sin v, u\cos v, 0)$",
            r"$\|\mathbf{x}_u \wedge \mathbf{x}_v\| = \sqrt{2}\,u \to 0$",
            r"在 $u = 0$ 捏缩成奇异尖点！",
            C_GOLD,
        )
        u_trk = ValueTracker(1.22)
        u_pre = tex_gl(r"\|\mathbf{x}_u \wedge \mathbf{x}_v\| =", font_size=21, color=C_GOLD)
        u_num = DecimalNumber(np.sqrt(2.0) * 1.22, num_decimal_places=2, font_size=22, color=C_GOLD)
        u_row = VGroup(u_pre, u_num).arrange(RIGHT, buff=0.08)
        u_card = make_card_gl(u_row, border_color=C_GOLD, pad_x=0.22, pad_y=0.11)
        u_card.next_to(hud2, DOWN, aligned_edge=LEFT, buff=0.16)
        u_card.fix_in_frame()

        def _upd_u(d):
            d.set_value(np.sqrt(2.0) * u_trk.get_value())
            d.set_color(C_RED if u_trk.get_value() < 0.12 else C_GOLD)
            d.fix_in_frame()

        u_num.add_updater(_upd_u)

        cone_surf = ParametricSurface(
            lambda u, v: axes.c2p(u * np.cos(v), u * np.sin(v), u),
            u_range=(0.0, 1.42), v_range=(0.0, 2.0 * np.pi),
            resolution=(18, 42), color=C_TEAL, opacity=0.40,
        )
        ring_dyn = always_redraw(lambda: ParametricCurve(
            lambda v: axes.c2p(max(0.02, u_trk.get_value()) * np.cos(v), max(0.02, u_trk.get_value()) * np.sin(v), u_trk.get_value()),
            t_range=(0.0, 2.0 * np.pi, 0.08), color=C_GOLD, stroke_width=4.8,
        ))
        apex_dot = Sphere(radius=0.10, color=C_RED, resolution=(18, 12)).move_to(axes.c2p(0.0, 0.0, 0.0))
        apex_dot.deactivate_depth_test()

        new_cap = make_caption_gl(
            r"反例 2（缺正则性）：圆锥 $z = \sqrt{x^2+y^2}$ 随 $u \to 0$ 整圈缩成一点，$\|\mathbf{x}_u \wedge \mathbf{x}_v\| = \sqrt{2}\,u \to 0$！"
        )
        self.play(FadeOut(cap), FadeOut(hud1), FadeOut(Group(wing_l, wing_r, crease)), run_time=0.40)
        self.play(FadeIn(new_cap), FadeIn(hud2), FadeIn(u_card), FadeIn(cone_surf), FadeIn(ring_dyn), FadeIn(apex_dot), run_time=0.65)
        cap = new_cap
        self.play(u_trk.animate.set_value(0.0), run_time=2.5, rate_func=smooth)
        u_num.clear_updaters()
        ring_dyn.clear_updaters()
        self.wait(1.0)

        # --- Counterexample 3: Figure-8 Cylinder x(t,z) = (sin t, sin 2t, z), t ∈ (-π, π)! ---
        hud3 = _make_hud(
            "反例 3：缺条件 2（同胚性）",
            r"\mathbf{x}(t,z) = (\sin t,\; \sin 2t,\; z)",
            r"定义域 $t \in (-\pi, \pi)$：光滑、正则、双射！",
            r"但 $t_k \to \pm\pi$ 逼近红线 $(0, 0, z)$",
            r"$\mathbf{x}^{-1}$ 在红线处不连续！",
            C_PURPLE,
        )
        f8_cyl = ParametricSurface(
            lambda t, z: axes.c2p(1.25 * np.sin(t), 1.05 * np.sin(2.0 * t), z),
            u_range=(-np.pi + 0.03, np.pi - 0.03), v_range=(-0.95, 1.35),
            resolution=(64, 10), color=C_PURPLE, opacity=0.36,
        )
        f8_top = ParametricCurve(
            lambda t: axes.c2p(1.25 * np.sin(t), 1.05 * np.sin(2.0 * t), 1.35),
            t_range=(-np.pi + 0.03, np.pi - 0.03, 0.04), color=C_BLUE_LIGHT, stroke_width=3.6,
        )
        f8_bot = ParametricCurve(
            lambda t: axes.c2p(1.25 * np.sin(t), 1.05 * np.sin(2.0 * t), -0.95),
            t_range=(-np.pi + 0.03, np.pi - 0.03, 0.04), color=C_BLUE_LIGHT, stroke_width=3.2,
        )
        seam = Line(axes.c2p(0.0, 0.0, -0.98), axes.c2p(0.0, 0.0, 1.38), color=C_RED, stroke_width=6.0)
        for m in (f8_top, f8_bot, seam):
            m.deactivate_depth_test()

        new_cap = make_caption_gl(
            r"反例 3（最隐蔽！）：8 字柱面光滑、正则且严格双射，但两叶沿红线逼近相贴，逆映射 $\mathbf{x}^{-1}$ 发生撕裂！"
        )
        self.play(FadeOut(cap), FadeOut(hud2), FadeOut(u_card), FadeOut(Group(cone_surf, ring_dyn, apex_dot)), run_time=0.40)
        self.play(
            FadeIn(new_cap), FadeIn(hud3), FadeIn(f8_cyl), ShowCreation(f8_top), ShowCreation(f8_bot), ShowCreation(seam),
            self.frame.animate.reorient(28, 60, 0, center=_screen_shifted_center(ctr, 28, 1.18), height=8.1),
            run_time=0.95, rate_func=smooth,
        )
        cap = new_cap
        self.bring_to_front(f8_top, f8_bot, seam, header, hud3, cap)
        self.play(self.frame.animate.increment_theta(55 * np.pi / 180), run_time=3.2, rate_func=smooth)
        self.wait(1.0)

        self.play(
            FadeOut(Group(axes, f8_cyl, f8_top, f8_bot, seam)),
            FadeOut(header), FadeOut(hud3), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 6: 单位球面 S² 的三种坐标片覆盖（6 半球片 / 经纬度 / 球极投影）
# ===========================================================================
class Act6SphereAtlases3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.1, 2.1, 1.0),
            y_range=(-2.1, 2.1, 1.0),
            z_range=(-1.6, 1.7, 0.8),
            width=4.4,
            height=4.4,
            depth=3.4,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(36, 66, 0, center=_screen_shifted_center(ctr, 36, 1.20), height=8.1)

        header = make_header_gl(r"六、3D 实景：单位球面 $S^2$ 的三种覆盖")
        R = 1.22

        # --- Method A: 6 hemisphere Monge patches ---
        hud_a = _make_hud(
            r"覆盖 A：$6$ 张半球面片",
            r"z = \pm\sqrt{1 - u^2 - v^2}",
            r"同理 $x = \pm\sqrt{\cdots},\;\; y = \pm\sqrt{\cdots}$",
            r"每张定义在开圆盘 $u^2+v^2 < 1$",
            r"$6$ 张重叠拼接，无死角覆盖 $S^2$！",
            C_GOLD,
        )
        base_sph = ParametricSurface(
            lambda th, ph: axes.c2p(R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)),
            u_range=(0.0, np.pi), v_range=(0.0, 2.0 * np.pi),
            resolution=(28, 42), color=C_BLUE, opacity=0.14,
        )
        # 4 representative lifted colored caps (+z gold, -z light blue, +x green, -y purple) slightly offset radially!
        def _cap(axis: str, sign: float, col: str, dr: float = 0.06) -> ParametricSurface:
            rr = R + dr
            def _fn(a, b):
                x0 = rr * np.sin(a) * np.cos(b)
                y0 = rr * np.sin(a) * np.sin(b)
                z0 = sign * rr * np.cos(a)
                if axis == "z":
                    return axes.c2p(x0, y0, z0)
                if axis == "x":
                    return axes.c2p(z0, x0, y0)
                return axes.c2p(x0, z0, y0)
            return ParametricSurface(_fn, u_range=(0.0, 0.44 * np.pi), v_range=(0.0, 2.0 * np.pi), resolution=(16, 32), color=col, opacity=0.40)

        cap_zp = _cap("z", 1.0, C_GOLD, 0.05)
        cap_zm = _cap("z", -1.0, C_BLUE_LIGHT, 0.05)
        cap_xp = _cap("x", 1.0, C_GREEN, 0.09)
        cap_ym = _cap("y", -1.0, C_PURPLE, 0.13)

        cap = make_caption_gl(r"方法 A（do Carmo 例 1）：用上下、前后、左右共 $6$ 张半球面 Monge 图像互相重叠，完整包住球面 $S^2$！")
        self.play(FadeIn(header), FadeIn(hud_a), FadeIn(cap), ShowCreation(axes), FadeIn(base_sph), run_time=1.0)
        self.play(FadeIn(cap_zp), FadeIn(cap_zm), run_time=0.8)
        self.play(FadeIn(cap_xp), FadeIn(cap_ym), run_time=0.8)
        self.play(self.frame.animate.increment_theta(46 * np.pi / 180), run_time=2.5, rate_func=smooth)
        self.wait(0.7)

        # --- Method B: Spherical coordinates highlighting the MISSING prime meridian + poles! ---
        hud_b = _make_hud(
            "覆盖 B：经纬度球坐标",
            r"(\sin\theta\cos\varphi,\;\sin\theta\sin\varphi,\;\cos\theta)",
            r"开矩形 $(\theta, \varphi) \in (0, \pi) \times (0, 2\pi)$",
            r"红线 $\varphi=0$（本初子午线）被漏掉！",
            r"旋转后再贴 $1$ 张 $\Rightarrow$ 需 $2$ 张",
            C_RED,
            line2_color=C_RED,
        )
        grid_sph = Group()
        for th in np.linspace(0.2 * np.pi, 0.8 * np.pi, 5):
            grid_sph.add(ParametricCurve(
                lambda ph, t0=th: axes.c2p(R * np.sin(t0) * np.cos(ph), R * np.sin(t0) * np.sin(ph), R * np.cos(t0)),
                t_range=(0.06, 2.0 * np.pi - 0.06, 0.08), color=C_BLUE_LIGHT, stroke_width=1.8, stroke_opacity=0.65,
            ))
        for ph in np.linspace(0.18 * np.pi, 1.82 * np.pi, 9):
            grid_sph.add(ParametricCurve(
                lambda th, p0=ph: axes.c2p(R * np.sin(th) * np.cos(p0), R * np.sin(th) * np.sin(p0), R * np.cos(th)),
                t_range=(0.05, np.pi - 0.05, 0.06), color=C_TEAL, stroke_width=1.8, stroke_opacity=0.65,
            ))
        meridian = ParametricCurve(
            lambda th: axes.c2p(R * np.sin(th), 0.0, R * np.cos(th)),
            t_range=(0.0, np.pi, 0.04), color=C_RED, stroke_width=6.0,
        )
        pole_n = Sphere(radius=0.10, color=C_RED, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, R))
        pole_s = Sphere(radius=0.105, color=C_RED, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, -R))
        for m in (meridian, pole_n, pole_s):
            m.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"方法 B（地理经纬度）：为保同胚与正则，必须挖掉红色半大圆（本初子午线 $+$ 南北极），因此单张盖不满！",
        )
        self.play(
            FadeOut(hud_a), FadeOut(Group(cap_zp, cap_zm, cap_xp, cap_ym)),
            FadeIn(hud_b), FadeIn(grid_sph), ShowCreation(meridian), FadeIn(pole_n), FadeIn(pole_s),
            self.frame.animate.reorient(58, 66, 0, center=_screen_shifted_center(ctr, 58, 1.20), height=8.1),
            run_time=1.1, rate_func=smooth,
        )
        self.bring_to_front(meridian, pole_n, pole_s, header, hud_b, cap)
        self.play(self.frame.animate.increment_theta(40 * np.pi / 180), run_time=2.4, rate_func=smooth)
        self.wait(0.7)

        # --- Method C: Stereographic Projection from North Pole N! ---
        hud_c = _make_hud(
            "覆盖 C：球极投影（最优雅！）",
            r"\pi_N(x,y,z) = \Bigl(\frac{x}{1-z},\;\frac{y}{1-z}\Bigr)",
            r"从北极 $N$ 发射线投到赤道平面 $z=0$",
            r"一张就盖住除北极外的整个 $S^2$！",
            r"配南极投影 $\Rightarrow$ 仅需 $2$ 张片！",
            C_GREEN,
        )
        eq_plane = Polygon(
            axes.c2p(-2.30, -2.30, 0.0), axes.c2p(2.30, -2.30, 0.0),
            axes.c2p(2.30, 2.30, 0.0), axes.c2p(-2.30, 2.30, 0.0),
            fill_color=C_BLUE_LIGHT, fill_opacity=0.14, stroke_color=C_BLUE_LIGHT, stroke_width=1.8, stroke_opacity=0.65,
        )
        rays = Group()
        n_world = axes.c2p(0.0, 0.0, R)
        for ang, r_p in ((0.2, 1.48), (1.3, 1.32), (2.4, 1.52), (3.6, 1.42), (4.8, 1.42), (5.6, 0.68)):
            u_v, v_v = r_p * np.cos(ang), r_p * np.sin(ang)
            den = r_p**2 + 1.0
            p_sph = axes.c2p(R * 2 * u_v / den, R * 2 * v_v / den, R * (r_p**2 - 1.0) / den)
            q_pln = axes.c2p(R * u_v, R * v_v, 0.0)
            far_pt = q_pln if r_p >= 1.0 else p_sph
            ray = Line(n_world, far_pt, color=C_GOLD, stroke_width=2.6, stroke_opacity=0.88)
            ds = Sphere(radius=0.078 if r_p < 1.0 else 0.068, color=C_GREEN, resolution=(14, 10), shading=(0.0, 0.0, 0.0)).move_to(p_sph)
            dq = Sphere(radius=0.068, color=C_GOLD, resolution=(14, 10), shading=(0.0, 0.0, 0.0)).move_to(q_pln)
            for m in (ray, ds, dq):
                m.deactivate_depth_test()
            rays.add(ray, ds, dq)

        cap = _swap_caption_gl(
            self, cap,
            r"方法 C（球极投影）：从北极 $N$ 发射金色光线，一次就把 $S^2 \setminus \{N\}$ 完美双射到整个赤道平面 $\mathbb{R}^2$！",
        )
        self.play(
            FadeOut(hud_b), FadeOut(Group(grid_sph, meridian, pole_s)),
            FadeIn(hud_c), FadeIn(eq_plane), FadeIn(rays),
            self.frame.animate.reorient(34, 64, 0, center=_screen_shifted_center(ctr, 34, 1.22), height=8.4),
            run_time=1.2, rate_func=smooth,
        )
        self.bring_to_front(rays, pole_n, header, hud_c, cap)
        self.play(self.frame.animate.increment_theta(-56 * np.pi / 180), run_time=3.2, rate_func=smooth)
        self.wait(0.9)

        self.play(
            FadeOut(Group(axes, base_sph, eq_plane, rays, pole_n)),
            FadeOut(header), FadeOut(hud_c), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 9: 3D 临界值相变 — x² + y² - z² = a (单叶 → 圆锥奇点 → 双叶)
# ===========================================================================
class Act9HyperboloidPhase3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.0, 2.0, 1.0),
            y_range=(-2.0, 2.0, 1.0),
            z_range=(-1.65, 1.65, 0.8),
            width=4.2,
            height=4.2,
            depth=3.5,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(32, 70, 0, center=_screen_shifted_center(ctr, 32, 1.18), height=8.0)

        header = make_header_gl(r"九、3D 相变：$x^2 + y^2 - z^2 = a$ 的临界值")

        f_in = VGroup(
            zh_gl("水平集族与梯度：", font_size=18, color=C_GOLD, weight="BOLD"),
            tex_gl(r"f(x,y,z) = x^2 + y^2 - z^2 = a", font_size=21, color=WHITE),
            tex_gl(r"\nabla f = (2x,\; 2y,\; -2z) = \mathbf{0}", font_size=20, color=C_RED),
            rich_zh_gl(r"唯一临界点 $(0,0,0) \Rightarrow$ 临界值 $a = 0$", font_size=14, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w_gl(f_in, 4.15)
        card1 = make_card_gl(f_in, border_color=C_BLUE, pad_x=0.24, pad_y=0.14)
        card1.to_corner(UL, buff=0.30)
        card1.fix_in_frame()

        a_trk = ValueTracker(0.85)
        a_pre = tex_gl(r"a =", font_size=25, color=C_GOLD)
        a_num = DecimalNumber(0.85, num_decimal_places=2, include_sign=True, font_size=26, color=C_GOLD)
        a_row = VGroup(a_pre, a_num).arrange(RIGHT, buff=0.10)
        card2 = make_card_gl(a_row, border_color=C_GOLD, pad_x=0.24, pad_y=0.12)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.15)
        card2.fix_in_frame()

        RED_THRESH = 0.04

        def _upd_a(d):
            v = a_trk.get_value()
            is_zero = abs(v) < 0.005
            d.include_sign = not is_zero
            d.set_value(0.0 if is_zero else v)
            col = C_RED if abs(v) < RED_THRESH else (C_TEAL if v > 0 else C_BLUE_LIGHT)
            d.set_color(col)
            d.next_to(a_pre, RIGHT, buff=0.10)
            d.fix_in_frame()

        a_num.add_updater(_upd_a)

        def _state_badge(txt: str, col: str) -> VGroup:
            m = make_card_gl(rich_zh_gl(txt, font_size=16, color=col, weight="BOLD"), border_color=col, pad_x=0.20, pad_y=0.10)
            m.next_to(card2, DOWN, aligned_edge=LEFT, buff=0.15)
            m.fix_in_frame()
            return m

        z_max = 1.42
        u_grid = np.linspace(0.0, 2.0 * np.pi, 40)
        z_grid = np.linspace(-z_max, z_max, 22)
        s_grid = np.linspace(0.0, 1.0, 16)

        # Pure-NumPy in-place updated surfaces (50x faster than always_redraw ParametricSurface!)
        one_sheet = ParametricSurface(
            lambda u, z: axes.c2p(np.sqrt(0.85 + z**2) * np.cos(u), np.sqrt(0.85 + z**2) * np.sin(u), z),
            u_range=(0.0, 2.0 * np.pi), v_range=(-z_max, z_max),
            resolution=(40, 22), color=C_TEAL, opacity=0.46,
        )

        def _upd_one(surf):
            av = max(0.0, a_trk.get_value())
            col = C_RED if av < RED_THRESH else C_TEAL
            _update_surface_vec(
                surf, axes,
                lambda u, z: (np.sqrt(av + z**2) * np.cos(u), np.sqrt(av + z**2) * np.sin(u), z),
                u_grid, z_grid, color=col, opacity=0.46,
            )

        one_sheet.add_updater(_upd_one)

        waist_dyn = always_redraw(lambda: ParametricCurve(
            lambda u: axes.c2p(
                np.sqrt(max(0.0004, a_trk.get_value())) * np.cos(u),
                np.sqrt(max(0.0004, a_trk.get_value())) * np.sin(u),
                0.0,
            ),
            t_range=(0.0, 2.0 * np.pi, 0.08),
            color=C_GOLD,
            stroke_width=3.6 if a_trk.get_value() > 0.01 else 0.0,
        ))
        apex_pt = Sphere(radius=0.12, color=C_GOLD, resolution=(18, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, 0.0))
        apex_pt.deactivate_depth_test()

        s_top = ParametricSurface(
            lambda u, s: axes.c2p(s * z_max * np.cos(u), s * z_max * np.sin(u), s * z_max),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 1.0),
            resolution=(40, 16), color=C_RED, opacity=0.46,
        )
        s_bot = ParametricSurface(
            lambda u, s: axes.c2p(s * z_max * np.cos(u), s * z_max * np.sin(u), -s * z_max),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 1.0),
            resolution=(40, 16), color=C_RED, opacity=0.46,
        )

        def _upd_two(grp):
            bv = max(0.0, -a_trk.get_value())
            rmax = float(np.sqrt(max(0.05, z_max**2 - bv)))
            col = C_RED if bv < RED_THRESH else C_BLUE_LIGHT
            _update_surface_vec(
                s_top, axes,
                lambda u, s: ((s * rmax) * np.cos(u), (s * rmax) * np.sin(u), np.sqrt(bv + (s * rmax) ** 2)),
                u_grid, s_grid, color=col, opacity=0.46,
            )
            _update_surface_vec(
                s_bot, axes,
                lambda u, s: ((s * rmax) * np.cos(u), (s * rmax) * np.sin(u), -np.sqrt(bv + (s * rmax) ** 2)),
                u_grid, s_grid, color=col, opacity=0.46,
            )

        two_sheets = Group(s_top, s_bot)

        badge = _state_badge(r"$a > 0$：单叶双曲面（正则！）", C_TEAL)
        cap = make_caption_gl(r"当 $a = +0.85 > 0$（正则值）：水平集是光滑连通的单叶双曲面，金色腰圆半径 $\sqrt{a}$！")

        self.play(FadeIn(header), FadeIn(card1), FadeIn(card2), FadeIn(badge), FadeIn(cap), ShowCreation(axes), FadeIn(one_sheet), FadeIn(waist_dyn), run_time=1.15)
        self.wait(1.2)

        # Pinch down to critical value a = 0!
        cap = _swap_caption_gl(
            self, cap,
            r"令 $a \to 0$：腰圆不断收紧，在唯一临界值 $a = 0$ 处捏缩成双叶圆锥——原点出现奇异尖点！",
        )
        self.play(FadeOut(badge), run_time=0.15)
        self.play(a_trk.animate.set_value(0.0), run_time=2.6, rate_func=smooth)
        badge = _state_badge(r"$a = 0$：双叶圆锥（奇异！）", C_RED)
        self.play(FadeIn(badge), FadeIn(apex_pt), run_time=0.28)
        self.wait(1.5)

        # Seamless swap at a = 0 cone into two-sheeted hyperboloid!
        one_sheet.clear_updaters()
        waist_dyn.clear_updaters()
        self.remove(one_sheet, waist_dyn)
        two_sheets.add_updater(_upd_two)
        _upd_two(two_sheets)
        self.add(two_sheets)
        self.bring_to_front(apex_pt, header, card1, card2, badge, cap)

        cap = _swap_caption_gl(
            self, cap,
            r"越过临界值进入 $a < 0$（正则值）：曲面上下分开成两片光滑的双叶双曲面——拓扑瞬间发生相变！",
        )
        self.play(FadeOut(badge), FadeOut(apex_pt), run_time=0.18)
        self.play(a_trk.animate.set_value(-0.75), run_time=2.6, rate_func=smooth)
        badge = _state_badge(r"$a < 0$：双叶双曲面（正则！）", C_BLUE_LIGHT)
        self.play(FadeIn(badge), run_time=0.25)
        two_sheets.clear_updaters()
        self.play(self.frame.animate.increment_theta(38 * np.pi / 180), run_time=2.4, rate_func=smooth)
        self.wait(1.1)

        a_num.clear_updaters()
        self.play(
            FadeOut(Group(axes, two_sheets)),
            FadeOut(header), FadeOut(card1), FadeOut(card2), FadeOut(badge), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 10: 环面 T² (膨胀触轴奇点 r→a) + 经线绕 z 轴动态扫掠旋转面
# ===========================================================================
class Act10TorusAndRevolution3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.2, 2.2, 1.0),
            y_range=(-2.2, 2.2, 1.0),
            z_range=(-1.55, 1.55, 0.8),
            width=4.4,
            height=4.4,
            depth=3.2,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, 0.0)
        self.frame.reorient(32, 62, 0, center=_screen_shifted_center(ctr, 32, 1.20), height=8.2)

        header = make_header_gl(r"十、3D 实景：环面 $T^2$ 与旋转面扫掠")

        # --- Part A: Torus (a = 1.05, r inflates from 0.42 -> 1.05 horn torus singularity!) ---
        a_tor = 1.05
        r_trk = ValueTracker(0.42)

        hud_t = _make_hud(
            r"经典例 3：环面 $T^2$（$a=1.05$）",
            r"\bigl(\sqrt{x^2+y^2} - a\bigr)^2 + z^2 = r^2",
            r"临界圆 $\rho = a,\; z = 0$（对应 $f = 0$）",
            r"当 $0 < r < a$ 时光滑无自交",
            r"$r = a$ 触碰 $z$ 轴产生角环面奇点！",
            C_GOLD,
        )
        r_pre = tex_gl(r"r =", font_size=24, color=C_GOLD)
        r_num = DecimalNumber(0.42, num_decimal_places=2, font_size=25, color=C_GOLD)
        r_row = VGroup(r_pre, r_num).arrange(RIGHT, buff=0.09)
        r_card = make_card_gl(r_row, border_color=C_GOLD, pad_x=0.24, pad_y=0.11)
        r_card.next_to(hud_t, DOWN, aligned_edge=LEFT, buff=0.15)
        r_card.fix_in_frame()

        def _upd_r(d):
            v = r_trk.get_value()
            d.set_value(v)
            d.set_color(C_RED if v > 0.98 else C_GOLD)
            d.fix_in_frame()

        r_num.add_updater(_upd_r)

        # Fast vectorized torus + back-to-front face sorting (depth_test OFF eliminates multi-layer seam & tearing!)
        tu_grid = np.linspace(0.0, 2.0 * np.pi, 56)
        tv_grid = np.linspace(0.0, 2.0 * np.pi, 32)
        torus_dyn = ParametricSurface(
            lambda u, v: axes.c2p(
                (a_tor + 0.42 * np.cos(v)) * np.cos(u),
                (a_tor + 0.42 * np.cos(v)) * np.sin(u),
                0.42 * np.sin(v),
            ),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 2.0 * np.pi),
            resolution=(56, 32), color=C_GOLD, opacity=0.36,
            depth_test=False,
        )
        cam_vec = self.camera.get_location() - torus_dyn.get_center()
        torus_dyn.sort_faces_back_to_front(cam_vec)

        def _upd_torus(surf):
            rv = r_trk.get_value()
            col = C_GOLD if rv < 0.98 else C_RED
            _update_surface_vec(
                surf, axes,
                lambda u, v: (
                    (a_tor + rv * np.cos(v)) * np.cos(u),
                    (a_tor + rv * np.cos(v)) * np.sin(u),
                    rv * np.sin(v),
                ),
                tu_grid, tv_grid, color=col, opacity=0.36,
            )
            surf.sort_faces_back_to_front(self.camera.get_location() - surf.get_center())

        core_ring = ParametricCurve(
            lambda u: axes.c2p(a_tor * np.cos(u), a_tor * np.sin(u), 0.0),
            t_range=(0.0, 2.0 * np.pi, 0.06), color=C_GREEN, stroke_width=3.6,
        )
        core_ring.deactivate_depth_test()

        cap = make_caption_gl(r"环面 $T^2$：当 $0 < r < a$ 时，它远离绿色临界圆（$f=0$）也不碰 $z$ 轴，由命题 2 立刻是正则曲面！")
        self.play(FadeIn(header), FadeIn(hud_t), FadeIn(r_card), FadeIn(cap), ShowCreation(axes), FadeIn(torus_dyn), ShowCreation(core_ring), run_time=1.2)
        self.bring_to_front(core_ring, header, hud_t, r_card, cap)
        self.wait(1.1)

        cap = _swap_caption_gl(
            self, cap,
            r"若把管半径膨胀到 $r = a = 1.05$，内洞闭合撞上 $z$ 轴（$\sqrt{x^2+y^2}$ 不可微处），原点出现角环面奇点！",
        )
        torus_dyn.add_updater(_upd_torus)
        self.play(r_trk.animate.set_value(1.05), run_time=2.6, rate_func=smooth)
        torus_dyn.clear_updaters()
        r_num.clear_updaters()
        pinch_dot = Sphere(radius=0.115, color=C_GOLD, resolution=(18, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, 0.0))
        pinch_dot.deactivate_depth_test()
        self.play(FadeIn(pinch_dot), run_time=0.35)
        self.wait(1.1)

        # --- Part B: Surface of Revolution dynamic 0 -> 2π sweep! ---
        hud_rev = _make_hud(
            "经典例 4：旋转面",
            r"\mathbf{x}(u,v) = \bigl(f(v)\cos u,\; f(v)\sin u,\; g(v)\bigr)",
            r"正则经线 $f(v) > 0$ 绕 $z$ 轴旋转",
            r"$\|\mathbf{x}_u \wedge \mathbf{x}_v\| = f(v)\sqrt{(f')^2+(g')^2} > 0$",
            r"经线正则且不碰转轴 $\Rightarrow$ 正则！",
            C_TEAL,
        )
        phi_trk = ValueTracker(0.06)

        def f_rad(v):
            return 0.92 + 0.34 * np.cos(2.1 * v)

        meridian_crv = ParametricCurve(
            lambda v: axes.c2p(float(f_rad(v)), 0.0, v),
            t_range=(-1.22, 1.22, 0.04), color=C_GOLD, stroke_width=5.2,
        )
        meridian_crv.deactivate_depth_test()

        ru_norm = np.linspace(0.0, 1.0, 44)
        rv_grid = np.linspace(-1.22, 1.22, 24)
        rev_dyn = ParametricSurface(
            lambda s, v: axes.c2p(float(f_rad(v)) * np.cos(0.06 * s), float(f_rad(v)) * np.sin(0.06 * s), v),
            u_range=(0.0, 1.0), v_range=(-1.22, 1.22),
            resolution=(44, 24), color=C_TEAL, opacity=0.46,
        )

        def _upd_rev(surf):
            ph = phi_trk.get_value()
            _update_surface_vec(
                surf, axes,
                lambda s, v: (f_rad(v) * np.cos(ph * s), f_rad(v) * np.sin(ph * s), v),
                ru_norm, rv_grid,
            )

        lead_mer = always_redraw(lambda: ParametricCurve(
            lambda v: axes.c2p(float(f_rad(v)) * np.cos(phi_trk.get_value()), float(f_rad(v)) * np.sin(phi_trk.get_value()), v),
            t_range=(-1.22, 1.22, 0.05), color=C_GOLD, stroke_width=4.6,
        ).deactivate_depth_test())

        # Sequential A -> B transition (prevents HUD ghosting AND torus_dyn is already updater-free so it fades smoothly!)
        new_cap = make_caption_gl(
            r"更一般地，把任意不碰 $z$ 轴的金色正则经线 $(f(v), 0, g(v))$ 绕轴旋转 $360^\circ$，就扫出光滑的旋转面！"
        )
        self.play(
            FadeOut(cap), FadeOut(hud_t), FadeOut(r_card),
            FadeOut(Group(torus_dyn, core_ring, pinch_dot)),
            run_time=0.48,
        )
        self.play(FadeIn(new_cap), FadeIn(hud_rev), ShowCreation(meridian_crv), run_time=0.58)
        cap = new_cap
        self.play(FadeIn(rev_dyn), FadeIn(lead_mer), run_time=0.30)
        rev_dyn.add_updater(_upd_rev)
        self.play(phi_trk.animate.set_value(2.0 * np.pi), run_time=3.4, rate_func=smooth)
        rev_dyn.clear_updaters()
        lead_mer.clear_updaters()
        self.bring_to_front(meridian_crv, header, hud_rev, cap)
        self.play(FadeOut(lead_mer), run_time=0.18)
        self.wait(1.2)

        self.play(
            FadeOut(Group(axes, rev_dyn, meridian_crv)),
            FadeOut(header), FadeOut(hud_rev), FadeOut(cap),
            run_time=0.65,
        )
