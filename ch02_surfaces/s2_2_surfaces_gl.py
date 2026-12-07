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
    DashedLine,
    DecimalNumber,
    FadeIn,
    FadeOut,
    Group,
    Indicate,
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
        # Strictly 1:1 uniform scale axes (1 math unit = 1.05 world unit)!
        axes = ThreeDAxes(
            x_range=(-1.8, 2.2, 1.0),
            y_range=(-1.8, 1.8, 1.0),
            z_range=(-1.2, 1.8, 1.0),
            width=4.20,
            height=3.78,
            depth=3.15,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.2, 0.0, 0.25)
        self.frame.reorient(34, 62, 0, center=_screen_shifted_center(ctr, 34, 1.25), height=7.45)

        header = make_header_gl(r"二、3D 实景：局部坐标片 $\mathbf{x}(u, v)$ 与切标架")
        hud_in = VGroup(
            rich_zh_gl(r"具体例子：马鞍面 $q=(1,0)$", font_size=18, color=C_GOLD, weight="BOLD"),
            tex_gl(r"\mathbf{x}(u,v) = \bigl(u,\;v,\;\tfrac{1}{2}(u^2-v^2)\bigr)", font_size=21, color=WHITE),
            rich_zh_gl(r"点 $p=(1,0,0.5)$", font_size=15, color=C_GOLD),
            VGroup(
                rich_zh_gl(r"$\mathbf{x}_u=(1,0,1)$", font_size=15, color=C_RED),
                rich_zh_gl(r"$\mathbf{x}_v=(0,1,0)$", font_size=15, color=C_GREEN),
            ).arrange(RIGHT, buff=0.22),
            rich_zh_gl(r"$\mathbf{x}_u\wedge\mathbf{x}_v=(-1,0,1)$，$\|\cdot\|=\sqrt{2}\approx 1.41$", font_size=15, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        _fit_w_gl(hud_in, 4.10)
        hud = make_card_gl(hud_in, border_color=C_GOLD, pad_x=0.24, pad_y=0.14)
        hud.to_corner(UL, buff=0.30)
        hud.fix_in_frame()
        cap = make_caption_gl(r"先看平坦的二维参数网格 $(u,v)\in[-1.2,1.2]^2$（红 $u$-线与绿 $v$-线正交交织）")

        def surf_xyz(u: float, v: float, m: float) -> tuple[float, float, float]:
            z_flat = -0.55
            z_bent = 0.5 * (u**2 - v**2)
            return u, v, (1.0 - m) * z_flat + m * z_bent

        def _build_patch(m: float) -> Group:
            s = ParametricSurface(
                lambda u, v: axes.c2p(*surf_xyz(u, v, m)),
                u_range=(-1.2, 1.2), v_range=(-1.2, 1.2),
                resolution=(26, 26), color=C_BLUE, opacity=0.42,
            )
            lines = Group()
            for vv in np.linspace(-1.2, 1.2, 7):
                lines.add(ParametricCurve(
                    lambda u, v0=vv: axes.c2p(*surf_xyz(u, v0, m)),
                    t_range=(-1.2, 1.2, 0.08), color=C_RED, stroke_width=2.0, stroke_opacity=0.72,
                ))
            for uu in np.linspace(-1.2, 1.2, 7):
                lines.add(ParametricCurve(
                    lambda v, u0=uu: axes.c2p(*surf_xyz(u0, v, m)),
                    t_range=(-1.2, 1.2, 0.08), color=C_GREEN, stroke_width=2.0, stroke_opacity=0.72,
                ))
            return Group(s, lines)

        static_patch = _build_patch(0.0)
        bent_target = _build_patch(1.0)
        self.play(FadeIn(header), FadeIn(hud), FadeIn(cap), ShowCreation(axes), FadeIn(static_patch), run_time=1.15)
        self.wait(0.8)

        cap = _swap_caption_gl(
            self, cap,
            r"施加 $\mathbf{x}(u,v)=(u,v,\tfrac{1}{2}(u^2-v^2))$：平坦网格弯成马鞍面，不撕裂、不自交、不捏尖！",
        )
        self.play(Transform(static_patch, bent_target), run_time=2.6, rate_func=smooth)

        # TRUE 1:1 proportional vectors at q = (1, 0) -> p = (1, 0, 0.5)!
        p0 = axes.c2p(1.0, 0.0, 0.5)
        p_xu = axes.c2p(2.0, 0.0, 1.5)       # x_u = (1, 0, 1), norm = sqrt(2)
        p_xv = axes.c2p(1.0, 1.0, 0.5)       # x_v = (0, 1, 0), norm = 1
        p_xuv = axes.c2p(2.0, 1.0, 1.5)
        p_xn = axes.c2p(0.0, 0.0, 1.5)       # x_u ∧ x_v = (-1, 0, 1), norm = sqrt(2)

        tan_para = Polygon(
            p0, p_xu, p_xuv, p_xv,
            fill_color=C_GOLD, fill_opacity=0.30, stroke_color=C_GOLD, stroke_width=2.2,
        )
        p_dot = Sphere(radius=0.095, color=C_GOLD, resolution=(20, 14)).move_to(p0)
        au = arrow_3d_gl(p0, p_xu, color=C_RED, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.08)
        av = arrow_3d_gl(p0, p_xv, color=C_GREEN, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.08)
        an = arrow_3d_gl(p0, p_xn, color=C_PURPLE, shaft_radius=0.038, tip_radius=0.095, tip_height=0.24, buff=0.08)

        # On-object camera-facing labels while paused!
        rot_m = self.frame.get_orientation().as_matrix()
        def _tag3d(expr: str, pos: np.ndarray, col: str, fs: int = 19):
            t = tex_gl(expr, font_size=fs, color=col)
            t.apply_matrix(rot_m)
            t.move_to(pos)
            t.deactivate_depth_test()
            return t

        lbl_p = _tag3d(r"p(1,0,0.5)", p0 + np.array([0.08, -0.62, -0.44]), C_GOLD, 18)
        lbl_u = _tag3d(r"\mathbf{x}_u(1,0,1)", p_xu + np.array([0.55, -0.42, -0.22]), C_RED, 18)
        lbl_v = _tag3d(r"\mathbf{x}_v(0,1,0)", p_xv + np.array([-0.46, 0.56, 0.22]), C_GREEN, 18)
        lbl_n = _tag3d(r"\mathbf{x}_u\wedge\mathbf{x}_v=(-1,0,1)", p_xn + np.array([-0.82, -0.24, 0.28]), C_PURPLE, 17)
        tags = Group(lbl_p, lbl_u, lbl_v, lbl_n)

        for m in (tan_para, p_dot, au, av, an):
            m.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"按真实 $1:1$ 比例画出 $q=(1,0)$ 处标架：红 $\mathbf{x}_u=(1,0,1)$ 长 $\sqrt{2}$，绿 $\mathbf{x}_v=(0,1,0)$ 长 $1$，金面积 $=\sqrt{2}$！",
        )
        self.play(FadeIn(p_dot), FadeIn(lbl_p), run_time=0.5)
        self.play(FadeIn(au), FadeIn(lbl_u), run_time=0.55)
        self.play(FadeIn(av), FadeIn(lbl_v), run_time=0.55)
        self.play(FadeIn(tan_para), FadeIn(an), FadeIn(lbl_n), run_time=0.75)
        self.bring_to_front(tan_para, au, av, an, p_dot, tags, header, hud, cap)
        self.wait(2.2)
        self.play(FadeOut(tags), run_time=0.35)
        self.play(self.frame.animate.increment_theta(54 * np.pi / 180), run_time=3.2, rate_func=smooth)
        self.wait(1.0)

        self.play(
            FadeOut(Group(axes, static_patch, tan_para, p_dot, au, av, an)),
            FadeOut(header), FadeOut(hud), FadeOut(cap),
            run_time=0.65,
        )


# ===========================================================================
# Act 3b (NEW): 3×2 雅可比矩阵 + 三块坐标面投影阴影手算实战（数-色-形强绑定！）
# ===========================================================================
class Act3bJacobianWorkedGL(Scene):
    """左 3D 抛物面 z=x²+y² + 3 块真实阴影面积 (2, 2, 1)，右逐行手算 dx_q 与 ||x_u∧x_v||=3！"""

    ENGINE = "manimgl"

    def construct(self):
        # Uniform 1:1 axes (1 math unit = 0.72 world units) in a clean corner room:
        # Camera at theta=36°, phi=66° looks from (+x, -y, +z) toward (-x, +y, -z),
        # so back walls x=-1.5 (yz), y=+2.4 (zx), z=0 (xy) sit BEHIND p=(1,1,2) with zero occlusion!
        u_sc = 0.72
        axes = ThreeDAxes(
            x_range=(-1.5, 2.4, 1.0),
            y_range=(-1.5, 2.4, 1.0),
            z_range=(0.0, 6.2, 1.0),
            width=3.9 * u_sc,
            height=3.9 * u_sc,
            depth=6.2 * u_sc,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.45, 0.45, 2.85)
        th_deg = 16.0  # Well away from x=y (45°) so x_u=(1,0,2) and x_v=(0,1,2) spread wide!
        # Positive shift along cam_right puts the 3D scene cleanly on the LEFT half!
        self.frame.reorient(th_deg, 64, 0, center=_screen_shifted_center(ctr, th_deg, left_shift=-2.35), height=8.4)
        rot_m = self.frame.get_orientation().as_matrix()

        def _tag3d(expr: str, pos: np.ndarray, col: str, fs: int = 20):
            t = tex_gl(expr, font_size=fs, color=col)
            t.apply_matrix(rot_m)
            t.move_to(pos)
            t.deactivate_depth_test()
            return t

        header = make_header_gl(r"三（续）、代入实算：雅可比与三块投影阴影")
        cap = make_caption_gl(
            r"请记住我们的老熟人抛物面 $z=x^2+y^2$ 与整数点 $p=(1,1,2)$——从 §2-2 到 §2-5，我们都拿它亲手算透！"
        )

        # Back corner walls for coordinate-plane projections
        wx, wy, wz = -1.5, 2.4, 0.0
        wall_yz = Polygon(
            axes.c2p(wx, -1.5, 0), axes.c2p(wx, wy, 0), axes.c2p(wx, wy, 6.2), axes.c2p(wx, -1.5, 6.2),
            fill_color=C_PURPLE, fill_opacity=0.05, stroke_color=C_PURPLE, stroke_width=1.0, stroke_opacity=0.35,
        )
        wall_zx = Polygon(
            axes.c2p(wx, wy, 0), axes.c2p(2.4, wy, 0), axes.c2p(2.4, wy, 6.2), axes.c2p(wx, wy, 6.2),
            fill_color=C_TEAL, fill_opacity=0.05, stroke_color=C_TEAL, stroke_width=1.0, stroke_opacity=0.35,
        )
        wall_xy = Polygon(
            axes.c2p(wx, -1.5, wz), axes.c2p(2.4, -1.5, wz), axes.c2p(2.4, wy, wz), axes.c2p(wx, wy, wz),
            fill_color=C_BLUE, fill_opacity=0.05, stroke_color=C_BLUE, stroke_width=1.0, stroke_opacity=0.35,
        )

        # Paraboloid z = x² + y² clipped cleanly inside radius r <= 1.75 (z <= 3.06) so upper tangent para & shadows stay airy!
        parab = ParametricSurface(
            lambda r, a: axes.c2p(r * np.cos(a), r * np.sin(a), r**2),
            u_range=(0.0, 1.75), v_range=(0.0, 2.0 * np.pi),
            resolution=(18, 42), color=C_BLUE, opacity=0.30,
        )
        u_crv = ParametricCurve(
            lambda u: axes.c2p(u, 1.0, u**2 + 1.0),
            t_range=(-1.4, 1.45, 0.06), color=C_RED, stroke_width=2.6, stroke_opacity=0.80,
        )
        v_crv = ParametricCurve(
            lambda v: axes.c2p(1.0, v, 1.0 + v**2),
            t_range=(-1.4, 1.45, 0.06), color=C_GREEN, stroke_width=2.6, stroke_opacity=0.80,
        )

        # Key 3D corners at p = (1, 1, 2), x_u = (1, 0, 2), x_v = (0, 1, 2)
        c_p = (1.0, 1.0, 2.0)
        c_u = (2.0, 1.0, 4.0)
        c_v = (1.0, 2.0, 4.0)
        c_uv = (2.0, 2.0, 6.0)
        c_n = (-1.0, -1.0, 3.0)  # p + (-2, -2, 1)

        P = axes.c2p(*c_p)
        PU = axes.c2p(*c_u)
        PV = axes.c2p(*c_v)
        PUV = axes.c2p(*c_uv)
        PN = axes.c2p(*c_n)

        p_dot = Sphere(radius=0.095, color=C_GOLD, resolution=(18, 12)).move_to(P)
        p_lbl = _tag3d(r"p(1,1,2)", P + np.array([-0.48, -0.58, -0.26]), C_GOLD, 17)

        # Red x_u = (1, 0, 2) + dashed staircase Δx=1, Δz=2
        au = arrow_3d_gl(P, PU, color=C_RED, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.07)
        st_u1 = DashedLine(P, axes.c2p(2.0, 1.0, 2.0), color=C_RED, stroke_width=2.0, dash_length=0.08)
        st_u2 = DashedLine(axes.c2p(2.0, 1.0, 2.0), PU, color=C_RED, stroke_width=2.0, dash_length=0.08)
        lbl_xu = _tag3d(r"\mathbf{x}_u(1,0,2)", PU + np.array([0.82, -0.18, -0.16]), C_RED, 17)
        lbl_dx = _tag3d(r"\Delta x=1", axes.c2p(1.62, 0.55, 1.48), C_RED, 14)
        lbl_dz1 = _tag3d(r"\Delta z=2", axes.c2p(2.78, 0.85, 2.95), C_RED, 14)

        # Green x_v = (0, 1, 2) + dashed staircase Δy=1, Δz=2
        av = arrow_3d_gl(P, PV, color=C_GREEN, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.07)
        st_v1 = DashedLine(P, axes.c2p(1.0, 2.0, 2.0), color=C_GREEN, stroke_width=2.0, dash_length=0.08)
        st_v2 = DashedLine(axes.c2p(1.0, 2.0, 2.0), PV, color=C_GREEN, stroke_width=2.0, dash_length=0.08)
        lbl_xv = _tag3d(r"\mathbf{x}_v(0,1,2)", PV + np.array([-0.80, -0.05, 0.34]), C_GREEN, 17)

        # Gold tangent parallelogram (true area = 3!)
        tan_para = Polygon(P, PU, PUV, PV, fill_color=C_GOLD, fill_opacity=0.34, stroke_color=C_GOLD, stroke_width=2.5)
        lbl_area = _tag3d(r"S=3", axes.c2p(1.55, 1.55, 4.78), C_GOLD, 19)

        # 3 Projected shadow parallelograms on yz (purple, area=2), zx (teal, area=2), xy (blue, area=1)!
        sh_yz = Polygon(
            axes.c2p(wx, 1, 2), axes.c2p(wx, 1, 4), axes.c2p(wx, 2, 6), axes.c2p(wx, 2, 4),
            fill_color=C_PURPLE, fill_opacity=0.42, stroke_color=C_PURPLE, stroke_width=2.4,
        )
        drop_yz = Group(
            DashedLine(P, axes.c2p(wx, 1, 2), color=C_PURPLE, stroke_width=1.3, stroke_opacity=0.6),
            DashedLine(PUV, axes.c2p(wx, 2, 6), color=C_PURPLE, stroke_width=1.3, stroke_opacity=0.6),
        )
        lbl_yz = _tag3d(r"yz:\,2", axes.c2p(wx, 1.55, 4.20) + np.array([-0.68, 0.0, 0.0]), C_PURPLE, 17)

        sh_zx = Polygon(
            axes.c2p(1, wy, 2), axes.c2p(2, wy, 4), axes.c2p(2, wy, 6), axes.c2p(1, wy, 4),
            fill_color=C_TEAL, fill_opacity=0.42, stroke_color=C_TEAL, stroke_width=2.4,
        )
        drop_zx = Group(
            DashedLine(P, axes.c2p(1, wy, 2), color=C_TEAL, stroke_width=1.3, stroke_opacity=0.6),
            DashedLine(PUV, axes.c2p(2, wy, 6), color=C_TEAL, stroke_width=1.3, stroke_opacity=0.6),
        )
        lbl_zx = _tag3d(r"zx:\,2", axes.c2p(2.25, wy, 5.15) + np.array([0.45, 0.0, 0.35]), C_TEAL, 17)

        sh_xy = Polygon(
            axes.c2p(1, 1, wz), axes.c2p(2, 1, wz), axes.c2p(2, 2, wz), axes.c2p(1, 2, wz),
            fill_color=C_BLUE_LIGHT, fill_opacity=0.44, stroke_color=C_BLUE_LIGHT, stroke_width=2.4,
        )
        drop_xy = Group(
            DashedLine(P, axes.c2p(1, 1, wz), color=C_BLUE_LIGHT, stroke_width=1.3, stroke_opacity=0.6),
            DashedLine(PU, axes.c2p(2, 1, wz), color=C_BLUE_LIGHT, stroke_width=1.3, stroke_opacity=0.6),
        )
        lbl_xy = _tag3d(r"xy:\,1", axes.c2p(1.55, 1.15, wz) + np.array([0.52, -0.45, 0.06]), C_BLUE_LIGHT, 17)

        # Gold normal vector x_u ∧ x_v = (-2, -2, 1), norm = 3!
        an = arrow_3d_gl(P, PN, color=C_GOLD, shaft_radius=0.040, tip_radius=0.098, tip_height=0.25, buff=0.07)
        lbl_xn = _tag3d(r"(-2,-2,1)", PN + np.array([-0.22, -0.35, 0.34]), C_GOLD, 17)

        for m in (p_dot, au, av, an, tan_para, st_u1, st_u2, st_v1, st_v2):
            m.deactivate_depth_test()

        # --- Right side: Fixed-in-frame progressive color-locked calculation panel ---
        r_title = rich_zh_gl(r"抛物面 $\mathbf{x}(u,v)=(u,\,v,\,u^2+v^2)$", font_size=17, color=C_GOLD, weight="BOLD")
        r_pt = rich_zh_gl(r"代入 $q=(1,1) \;\mapsto\; p=(1,1,2)$", font_size=15, color=C_BLUE_LIGHT)

        row_u = tex_gl(r"\mathbf{x}_u = (1,\,0,\,2u)\big|_{(1,1)} = (1,\,0,\,2)", font_size=21, color=C_RED)
        row_v = tex_gl(r"\mathbf{x}_v = (0,\,1,\,2v)\big|_{(1,1)} = (0,\,1,\,2)", font_size=21, color=C_GREEN)
        row_j = VGroup(
            tex_gl(r"d\mathbf{x}_q = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 2 & 2 \end{pmatrix}", font_size=21, color=WHITE),
            rich_zh_gl(r"第 1 列 = 红箭" + "\n" + r"第 2 列 = 绿箭", font_size=13, color=C_MUTED, aligned_edge=LEFT),
        ).arrange(RIGHT, buff=0.22)

        sub_hdr = rich_zh_gl(r"三个 $2\times 2$ 子式 $=$ 左图三块阴影（带符号）面积：", font_size=14, color=WHITE, weight="BOLD")
        m_yz = rich_zh_gl(r"$yz$ 紫影：$\det\!\begin{pmatrix}0&1\\2&2\end{pmatrix}=-2$（面积 $2$）", font_size=14, color=C_PURPLE)
        m_zx = rich_zh_gl(r"$zx$ 青影：$\det\!\begin{pmatrix}2&2\\1&0\end{pmatrix}=-2$（面积 $2$）", font_size=14, color=C_TEAL)
        m_xy = rich_zh_gl(r"$xy$ 蓝影：$\det\!\begin{pmatrix}1&0\\0&1\end{pmatrix}=+1$（面积 $1$）", font_size=14, color=C_BLUE_LIGHT)

        res_cross = tex_gl(r"\mathbf{x}_u \wedge \mathbf{x}_v = (-2,\;-2,\;1) \neq \mathbf{0}", font_size=21, color=C_GOLD)
        res_norm = rich_zh_gl(r"$\|\mathbf{x}_u\wedge\mathbf{x}_v\| = \sqrt{(-2)^2+(-2)^2+1^2} = \sqrt{9} = 3$", font_size=15, color=C_GOLD, weight="BOLD")
        res_note = rich_zh_gl(r"记住这个 $3$——§2-5 算 $\sqrt{EG-F^2}$ 还会再见到它！", font_size=13, color=C_TEAL)

        r_content = VGroup(
            r_title, r_pt, row_u, row_v, row_j,
            sub_hdr, m_yz, m_zx, m_xy,
            res_cross, res_norm, res_note,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        _fit_w_gl(r_content, 5.55)
        if r_content.get_height() > 5.05:
            r_content.set_height(5.05)
        r_card = make_card_gl(r_content, border_color=C_GOLD, pad_x=0.28, pad_y=0.20, fill_opacity=0.88)
        r_card.to_edge(RIGHT, buff=0.28).shift(DOWN * 0.04)
        r_card.fix_in_frame()

        # --- Synchronized animation ---
        self.play(
            FadeIn(header), FadeIn(cap),
            ShowCreation(axes), FadeIn(wall_yz), FadeIn(wall_zx), FadeIn(wall_xy),
            FadeIn(parab), ShowCreation(u_crv), ShowCreation(v_crv),
            FadeIn(p_dot), FadeIn(p_lbl),
            FadeIn(r_card[0]), FadeIn(r_title), FadeIn(r_pt),
            run_time=1.3,
        )
        self.wait(0.8)

        # Step 1: red x_u = (1, 0, 2) + staircase
        cap = _swap_caption_gl(
            self, cap,
            r"先算红箭 $\mathbf{x}_u=(1,0,2)$：沿 $x$ 迈 $1$ 格、沿 $z$ 升 $2$ 格，它就是雅可比矩阵的第 $1$ 列！",
        )
        self.play(FadeIn(au), ShowCreation(st_u1), ShowCreation(st_u2), FadeIn(lbl_xu), FadeIn(lbl_dx), FadeIn(lbl_dz1), FadeIn(row_u), run_time=1.1)
        self.wait(1.0)

        # Step 2: green x_v = (0, 1, 2) + full matrix
        cap = _swap_caption_gl(
            self, cap,
            r"再算绿箭 $\mathbf{x}_v=(0,1,2)$：沿 $y$ 迈 $1$ 格、沿 $z$ 升 $2$ 格，两列拼成 $3\times 2$ 矩阵 $d\mathbf{x}_q$！",
        )
        self.play(FadeIn(av), ShowCreation(st_v1), ShowCreation(st_v2), FadeIn(lbl_xv), FadeIn(row_v), FadeIn(row_j), run_time=1.1)
        self.wait(1.1)

        # Step 3: gold parallelogram + drop 3 color-locked shadows one by one!
        cap = _swap_caption_gl(
            self, cap,
            r"为什么三个 $2\times 2$ 子式就是叉积分量？看金色平行四边形往三面墙投下的紫、青、蓝三块阴影！",
        )
        self.play(FadeOut(lbl_dx), FadeOut(lbl_dz1), FadeIn(tan_para), FadeIn(sub_hdr), run_time=0.8)
        self.bring_to_front(au, av, p_dot, p_lbl, lbl_xu, lbl_xv)
        self.play(FadeIn(drop_yz), FadeIn(sh_yz), FadeIn(lbl_yz), FadeIn(m_yz), run_time=0.95)
        self.wait(0.7)
        self.play(FadeIn(drop_zx), FadeIn(sh_zx), FadeIn(lbl_zx), FadeIn(m_zx), run_time=0.95)
        self.bring_to_front(tan_para, au, av, p_dot, p_lbl, lbl_xu, lbl_xv, lbl_yz, lbl_zx)
        self.wait(0.7)
        self.play(FadeIn(drop_xy), FadeIn(sh_xy), FadeIn(lbl_xy), FadeIn(m_xy), run_time=0.95)
        self.bring_to_front(tan_para, au, av, p_dot, p_lbl, lbl_xu, lbl_xv, lbl_yz, lbl_zx, lbl_xy)
        self.wait(0.9)

        # Step 4: cross product = (-2, -2, 1), norm = 3 (TRUE 1:1!)
        cap = _swap_caption_gl(
            self, cap,
            r"三块阴影面积做三维勾股：$\sqrt{2^2+2^2+1^2}=\sqrt{9}=3$！金色切面真实面积正好是整数 $3$（正则）！",
        )
        self.play(FadeIn(an), FadeIn(lbl_xn), FadeIn(lbl_area), FadeIn(res_cross), FadeIn(res_norm), run_time=1.05)
        self.play(FadeIn(res_note), Indicate(res_norm, color=C_GOLD), run_time=0.75)
        self.bring_to_front(tan_para, au, av, an, p_dot, p_lbl, lbl_xu, lbl_xv, lbl_yz, lbl_zx, lbl_xy, lbl_xn, lbl_area)
        self.wait(2.5)

        # Gentle orbit to reveal true 3D depth of the 3 wall shadows
        all_tags = Group(p_lbl, lbl_xu, lbl_xv, lbl_yz, lbl_zx, lbl_xy, lbl_xn, lbl_area)
        self.play(FadeOut(all_tags), run_time=0.35)
        self.play(self.frame.animate.increment_theta(-28 * np.pi / 180), run_time=2.6, rate_func=smooth)
        self.wait(1.0)

        self.play(
            FadeOut(Group(axes, wall_yz, wall_zx, wall_xy, parab, u_crv, v_crv, p_dot, au, av, an, tan_para,
                          st_u1, st_u2, st_v1, st_v2, sh_yz, sh_zx, sh_xy, drop_yz, drop_zx, drop_xy)),
            FadeOut(header), FadeOut(r_card), FadeOut(cap),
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
            r"左侧斜率 $z_x=-1$，右侧斜率 $z_x=+1$",
            r"在 $x = 0$ 处左右偏导不等（$-1\neq +1$）",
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
            r"$\mathbf{x}_u=(\cos v,\sin v,1)$，$\mathbf{x}_v=(-u\sin v,u\cos v,0)$",
            r"$\|\mathbf{x}_u \wedge \mathbf{x}_v\| = \sqrt{2}\,u$（$u=1\Rightarrow 1.41$）",
            r"在 $u = 0$ 捏缩归零成奇异尖点！",
            C_GOLD,
        )
        u_trk = ValueTracker(1.00)
        uv_pre = tex_gl(r"u =", font_size=20, color=C_BLUE_LIGHT)
        uv_num = DecimalNumber(1.00, num_decimal_places=2, font_size=21, color=C_BLUE_LIGHT)
        u_pre = tex_gl(r",\;\|\mathbf{x}_u \wedge \mathbf{x}_v\| =", font_size=19, color=C_GOLD)
        u_num = DecimalNumber(np.sqrt(2.0), num_decimal_places=2, font_size=21, color=C_GOLD)
        u_row = VGroup(uv_pre, uv_num, u_pre, u_num).arrange(RIGHT, buff=0.06)
        _fit_w_gl(u_row, 4.10)
        u_card = make_card_gl(u_row, border_color=C_GOLD, pad_x=0.20, pad_y=0.11)
        u_card.next_to(hud2, DOWN, aligned_edge=LEFT, buff=0.16)
        u_card.fix_in_frame()

        def _upd_uv(d):
            d.set_value(u_trk.get_value())
            d.set_color(C_RED if u_trk.get_value() < 0.12 else C_BLUE_LIGHT)
            d.fix_in_frame()

        def _upd_u(d):
            d.set_value(np.sqrt(2.0) * u_trk.get_value())
            d.set_color(C_RED if u_trk.get_value() < 0.12 else C_GOLD)
            d.fix_in_frame()

        uv_num.add_updater(_upd_uv)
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
        self.play(u_trk.animate.set_value(0.0), run_time=2.8, rate_func=smooth)
        uv_num.clear_updaters()
        u_num.clear_updaters()
        ring_dyn.clear_updaters()
        self.wait(1.2)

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

        a_trk = ValueTracker(1.00)
        a_pre = tex_gl(r"a =", font_size=21, color=C_GOLD)
        a_num = DecimalNumber(1.00, num_decimal_places=2, include_sign=True, font_size=21, color=C_GOLD)
        w_pre = tex_gl(r",\;\;\sqrt{|a|}=", font_size=20, color=C_TEAL)
        w_num = DecimalNumber(1.00, num_decimal_places=2, font_size=21, color=C_TEAL)
        a_row = VGroup(a_pre, a_num, w_pre, w_num).arrange(RIGHT, buff=0.07)
        _fit_w_gl(a_row, 4.10)
        card2 = make_card_gl(a_row, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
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
            d.next_to(a_pre, RIGHT, buff=0.07)
            d.fix_in_frame()

        def _upd_w(d):
            v = abs(a_trk.get_value())
            d.set_value(float(np.sqrt(max(0.0, v))))
            d.set_color(C_RED if v < RED_THRESH else C_GOLD)
            d.fix_in_frame()

        a_num.add_updater(_upd_a)
        w_num.add_updater(_upd_w)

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
            lambda u, z: axes.c2p(np.sqrt(1.00 + z**2) * np.cos(u), np.sqrt(1.00 + z**2) * np.sin(u), z),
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

        # Concrete sample point on waist (1,0,0) with outward gradient ∇f=(2,0,0) at a=+1!
        w_pt = Sphere(radius=0.095, color=C_GOLD, resolution=(16, 12)).move_to(axes.c2p(1.0, 0.0, 0.0))
        w_grad = arrow_3d_gl(axes.c2p(1.0, 0.0, 0.0), axes.c2p(1.92, 0.0, 0.0), color=C_RED, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.06)
        w_pt.deactivate_depth_test()
        w_grad.deactivate_depth_test()

        badge = _state_badge(r"$a=+1$：点 $(1,0,0),\;\nabla f=(2,0,0)$", C_TEAL)
        cap = make_caption_gl(r"当 $a=+1.00$（正则值）：金色腰圆半径 $r=\sqrt{1}=1$，点 $(1,0,0)$ 处红箭梯度 $\nabla f=(2,0,0)\neq\mathbf{0}$！")

        self.play(FadeIn(header), FadeIn(card1), FadeIn(card2), FadeIn(badge), FadeIn(cap), ShowCreation(axes), FadeIn(one_sheet), FadeIn(waist_dyn), FadeIn(w_pt), FadeIn(w_grad), run_time=1.2)
        self.bring_to_front(w_pt, w_grad, header, card1, card2, badge, cap)
        self.wait(1.8)

        # Pinch down to critical value a = 0!
        cap = _swap_caption_gl(
            self, cap,
            r"令 $a \to 0$：腰圆半径 $\sqrt{a}$ 缩到 $0$，在唯一临界值 $a = 0$ 处捏成双叶圆锥——$(0,0,0)$ 处 $\nabla f=\mathbf{0}$！",
        )
        self.play(FadeOut(badge), FadeOut(w_pt), FadeOut(w_grad), run_time=0.22)
        self.play(a_trk.animate.set_value(0.0), run_time=2.6, rate_func=smooth)
        badge = _state_badge(r"$a = 0$：双叶圆锥（奇异！）", C_RED)
        self.play(FadeIn(badge), FadeIn(apex_pt), run_time=0.28)
        self.wait(1.6)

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
            r"越过 $a=0$ 到 $a=-1.00$：裂成上下两片光滑双叶双曲面，顶点 $(0,0,\pm 1)$ 处 $\nabla f=(0,0,\mp 2)\neq\mathbf{0}$！",
        )
        self.play(FadeOut(badge), FadeOut(apex_pt), run_time=0.18)
        self.play(a_trk.animate.set_value(-1.00), run_time=2.6, rate_func=smooth)
        badge = _state_badge(r"$a=-1$：顶点 $(0,0,\pm 1),\;\nabla f=(0,0,\mp 2)$", C_BLUE_LIGHT)
        self.play(FadeIn(badge), run_time=0.25)
        two_sheets.clear_updaters()
        self.play(self.frame.animate.increment_theta(38 * np.pi / 180), run_time=2.4, rate_func=smooth)
        self.wait(1.2)

        a_num.clear_updaters()
        w_num.clear_updaters()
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

        # --- Part A: Torus (a = 1.00, r inflates from 0.40 -> 1.00 horn torus singularity!) ---
        a_tor = 1.00
        r_trk = ValueTracker(0.40)

        hud_t = _make_hud(
            r"经典例 3：环面 $T^2$（$a=1.00$）",
            r"\bigl(\sqrt{x^2+y^2} - 1\bigr)^2 + z^2 = r^2",
            r"临界圆 $\rho = 1,\; z = 0$（对应 $f = 0$）",
            r"$r=0.40$ 时外点 $(1.4,0,0)$ 处 $f=0.16$",
            r"$r = a = 1.00$ 碰 $z$ 轴产生角环面奇点！",
            C_GOLD,
        )
        r_pre = tex_gl(r"r =", font_size=23, color=C_GOLD)
        r_num = DecimalNumber(0.40, num_decimal_places=2, font_size=24, color=C_GOLD)
        a_fix = tex_gl(r",\;\;a = 1.00", font_size=20, color=C_GREEN)
        r_row = VGroup(r_pre, r_num, a_fix).arrange(RIGHT, buff=0.08)
        r_card = make_card_gl(r_row, border_color=C_GOLD, pad_x=0.22, pad_y=0.11)
        r_card.next_to(hud_t, DOWN, aligned_edge=LEFT, buff=0.15)
        r_card.fix_in_frame()

        def _upd_r(d):
            v = r_trk.get_value()
            d.set_value(v)
            d.set_color(C_RED if v > 0.94 else C_GOLD)
            d.fix_in_frame()

        r_num.add_updater(_upd_r)

        # Fast vectorized torus + back-to-front face sorting (depth_test OFF eliminates multi-layer seam & tearing!)
        tu_grid = np.linspace(0.0, 2.0 * np.pi, 56)
        tv_grid = np.linspace(0.0, 2.0 * np.pi, 32)
        torus_dyn = ParametricSurface(
            lambda u, v: axes.c2p(
                (a_tor + 0.40 * np.cos(v)) * np.cos(u),
                (a_tor + 0.40 * np.cos(v)) * np.sin(u),
                0.40 * np.sin(v),
            ),
            u_range=(0.0, 2.0 * np.pi), v_range=(0.0, 2.0 * np.pi),
            resolution=(56, 32), color=C_GOLD, opacity=0.36,
            depth_test=False,
        )
        cam_vec = self.camera.get_location() - torus_dyn.get_center()
        torus_dyn.sort_faces_back_to_front(cam_vec)

        def _upd_torus(surf):
            rv = r_trk.get_value()
            col = C_GOLD if rv < 0.94 else C_RED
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

        cap = make_caption_gl(r"环面 $T^2$（$a=1.00, r=0.40$）：远离绿色临界圆 $\rho=1$ 且内半径 $a-r=0.60>0$，由命题 2 必正则！")
        self.play(FadeIn(header), FadeIn(hud_t), FadeIn(r_card), FadeIn(cap), ShowCreation(axes), FadeIn(torus_dyn), ShowCreation(core_ring), run_time=1.2)
        self.bring_to_front(core_ring, header, hud_t, r_card, cap)
        self.wait(1.3)

        cap = _swap_caption_gl(
            self, cap,
            r"把管半径膨胀到 $r = a = 1.00$，内洞闭合撞上 $z$ 轴（$a-r=0$），原点立刻出现角环面奇点！",
        )
        torus_dyn.add_updater(_upd_torus)
        self.play(r_trk.animate.set_value(1.00), run_time=2.6, rate_func=smooth)
        torus_dyn.clear_updaters()
        r_num.clear_updaters()
        pinch_dot = Sphere(radius=0.115, color=C_GOLD, resolution=(18, 12), shading=(0.0, 0.0, 0.0)).move_to(axes.c2p(0.0, 0.0, 0.0))
        pinch_dot.deactivate_depth_test()
        self.play(FadeIn(pinch_dot), run_time=0.35)
        self.wait(1.2)

        # --- Part B: Surface of Revolution dynamic 0 -> 2π sweep! ---
        hud_rev = _make_hud(
            "经典例 4：旋转面（显式经线）",
            r"f(v)=1+0.3\cos(2v),\;\;g(v)=v",
            r"$\mathbf{x}=(f(v)\cos u,\,f(v)\sin u,\,v)$",
            r"$\|\mathbf{x}_u \wedge \mathbf{x}_v\| = f(v)\sqrt{(f')^2+1}$",
            r"在 $v=0$：$f=1.3,\,f'=0 \Rightarrow \|\cdot\|=1.3>0$",
            C_TEAL,
        )
        phi_trk = ValueTracker(0.06)

        def f_rad(v):
            return 1.0 + 0.3 * np.cos(2.0 * v)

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
