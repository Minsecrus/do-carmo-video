r"""
do Carmo《曲线与曲面的微分几何》 §2-4 切平面与映射的微分 — ManimGL OpenGL GPU 3D 幕（共 6 幕）
- Act2CurveVelocities3DGL:     过同一点 p 的 4 条不同曲面曲线及其共面 3D 速度箭头 → 展开切平面 T_p(S) + 法向量 N(q)
- Act4bTangentPlaneWorked3DGL: 抛物面 z=x²+y² 在 p=(1,2,5) 1:1 真实 3D 实算：三路同归 2x+4y-z=5 + 曲线速度平行四边形与旋转验算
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
    RoundedRectangle,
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
    C_PANEL_BG,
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
# Act 4b: 抛物面 z=x²+y² 在 p=(1,2,5) 1:1 真实 3D 手算实战（左 3D 旋转 + 右公式）
# ===========================================================================
class Act4bTangentPlaneWorked3DGL(Scene):
    """数-色-形强绑定：左 1:1 真实 3D 抛物面 z=x²+y²（带平滑旋转），右三路同算切平面 2x+4y-z=5 与曲线速度对账。"""

    ENGINE = "manimgl"

    def construct(self):
        # Strictly isotropic 1:1 Euclidean axes (1 math unit = 0.56 world units)
        # so every vector length ratio, 29.8° acute angle, 77.4° plane tilt, and 90° right angle is exact!
        u_sc = 0.56
        axes = ThreeDAxes(
            x_range=(-2.9, 3.0, 1.0),
            y_range=(-2.9, 3.3, 1.0),
            z_range=(0.0, 8.2, 1.0),
            width=5.9 * u_sc,
            height=6.2 * u_sc,
            depth=8.2 * u_sc,
        )
        axes.set_color(AXIS_COLOR)

        # Keep the paraboloid smoothly centered inside the LEFT half of the screen at EVERY azimuth!
        # Slightly narrower FOV (26°) straightens the vertical z-axis perspective lean (~4° vs ~11°).
        self.frame.set_field_of_view(np.deg2rad(26.0))
        ctr = axes.c2p(0.18, 0.42, 3.60)
        stage_x_fixed = -2.85  # Balanced left 3D viewport center (gives n=(2,4,-1) generous left margin)
        th_trk = ValueTracker(136.0)
        ph_trk = ValueTracker(54.0)
        fh_trk = ValueTracker(8.05)

        def _sync_frame(frame):
            th = th_trk.get_value()
            ph = ph_trk.get_value()
            fh = fh_trk.get_value()
            # Negative left_shift moves look-at target along +cam_right, placing `ctr` at `stage_x_fixed`
            shift_world = stage_x_fixed * (fh / 8.0)
            frame.reorient(th, ph, 0, center=_screen_shifted_center(ctr, th, left_shift=shift_world), height=fh)

        _sync_frame(self.frame)
        self.frame.add_updater(_sync_frame)

        def _project_fixed(world_pt: np.ndarray) -> np.ndarray:
            """Project a 3D world point onto fixed-frame coordinates [-7.11,7.11]×[-4,4] with perspective."""
            rot_m = self.frame.get_orientation().as_matrix()
            p_cam = rot_m.T @ (world_pt - self.frame.get_center())
            focal = self.frame.get_focal_distance()
            denom = max(0.45, focal - p_cam[2])
            scale = (focal / denom) * (8.0 / self.frame.get_height())
            return np.array([p_cam[0] * scale, p_cam[1] * scale, 0.0])

        def _make_tracked_tag(
            expr: str,
            world_pt: np.ndarray,
            color: str,
            *,
            font_size: int = 18,
            offset_2d: tuple[float, float] = (0.0, 0.0),
            anchor_pt: np.ndarray | None = None,
            radial_push: float = 0.0,
            with_bg: bool = True,
        ) -> VGroup:
            txt = tex_gl(expr, font_size=font_size, color=color)
            if with_bg:
                bg = RoundedRectangle(
                    corner_radius=0.06,
                    width=txt.get_width() + 0.12,
                    height=txt.get_height() + 0.08,
                    fill_color=C_PANEL_BG,
                    fill_opacity=0.80,
                    stroke_width=0.0,
                )
                txt.move_to(bg.get_center())
                tag = VGroup(bg, txt)
            else:
                tag = VGroup(txt)
            tag.fix_in_frame()
            off = np.array([offset_2d[0], offset_2d[1], 0.0])
            wp = np.asarray(world_pt, dtype=float)
            ap = np.asarray(anchor_pt, dtype=float) if anchor_pt is not None else None

            def _upd(m):
                pos = _project_fixed(wp)
                if ap is not None and radial_push != 0.0:
                    d2 = pos - _project_fixed(ap)
                    n2 = float(np.linalg.norm(d2[:2]))
                    if n2 > 1e-3:
                        pos = pos + (d2 / n2) * radial_push
                pos = pos + off
                # Soft clamp so rotating labels never spill off left edge or into right formula card
                hw = 0.5 * m.get_width()
                pos[0] = float(np.clip(pos[0], -6.95 + hw, 0.42 - hw))
                pos[1] = float(np.clip(pos[1], -2.92, 3.02))
                m.move_to(pos)

            _upd(tag)
            tag.add_updater(_upd)
            return tag

        # ---- Header, subtle left-stage title, scale footer, opening caption ----
        header = make_header_gl(r"四（续）、代入实算：三路同算切平面 $2x+4y-z=5$")
        stage_title = rich_zh_gl(
            r"抛物面 $z=x^2+y^2$ 在 $p=(1,2,5)$ 处",
            font_size=18,
            color=C_BLUE_LIGHT,
            weight="BOLD",
        )
        stage_title.move_to(np.array([stage_x_fixed, 3.30, 0.0]))
        stage_title.fix_in_frame()

        scale_foot = rich_zh_gl(
            r"1:1 等比 3D（向量统一按 $1/2$ 比例绘制）｜同理 $(1,1,2)$ 得 $2x+2y-z=2$",
            font_size=13,
            color=C_MUTED,
        )
        _fit_w_gl(scale_foot, 6.95)
        scale_foot.move_to(np.array([stage_x_fixed, -3.02, 0.0]))
        scale_foot.fix_in_frame()

        cap = make_caption_gl(
            r"请出真实 3D 抛物面 $z=x^2+y^2$，取非对称点 $p=(1,2,5)$ （$f_x=2\neq f_y=4$），三条路亲手算出同一个切平面！"
        )

        # ---- 3D Paraboloid Bowl z = x² + y², r ∈ [0, 2.78] (z ∈ [0, 7.73]) ----
        r_max = 2.78
        z_max = r_max * r_max
        parab = ParametricSurface(
            lambda r, a: axes.c2p(r * np.cos(a), r * np.sin(a), r * r),
            u_range=(0.0, r_max),
            v_range=(0.0, 2.0 * np.pi),
            resolution=(28, 56),
            color=C_BLUE,
            opacity=0.34,
            shading=(0.25, 0.25, 0.42),
        )

        bowl_wire = Group()
        # Crisp circular latitude rings (z = 1..7) make the circular bowl instantly readable
        for zk in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
            rk = float(np.sqrt(zk))
            is_p_lvl = abs(zk - 5.0) < 1e-6
            bowl_wire.add(
                ParametricCurve(
                    lambda a, rr=rk, zz=zk: axes.c2p(rr * np.cos(a), rr * np.sin(a), zz),
                    t_range=(0.0, 2.0 * np.pi, 0.08),
                    color=C_BLUE_LIGHT,
                    stroke_width=1.45 if is_p_lvl else 0.95,
                    stroke_opacity=0.52 if is_p_lvl else 0.28,
                )
            )
        # Glowing top rim circle
        bowl_rim = ParametricCurve(
            lambda a: axes.c2p(r_max * np.cos(a), r_max * np.sin(a), z_max),
            t_range=(0.0, 2.0 * np.pi, 0.06),
            color=C_BLUE_LIGHT,
            stroke_width=2.1,
            stroke_opacity=0.72,
        )
        # 12 parabolic meridian ribs showing quadratic rise from the vertex (0,0,0)
        for deg in range(0, 360, 30):
            ang = np.deg2rad(deg)
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            bowl_wire.add(
                ParametricCurve(
                    lambda r, c=ca, s=sa: axes.c2p(r * c, r * s, r * r),
                    t_range=(0.0, r_max, 0.12),
                    color=C_BLUE_LIGHT,
                    stroke_width=0.95,
                    stroke_opacity=0.26,
                )
            )

        # Subtle xy-plane coordinate guide dropping from p=(1,2,5) -> (1,2,0) -> axes
        origin_dot = Sphere(radius=0.055, color=C_MUTED, resolution=(12, 8)).move_to(axes.c2p(0, 0, 0))
        p_floor = axes.c2p(1.0, 2.0, 0.0)
        p_math = np.array([1.0, 2.0, 5.0])
        P = axes.c2p(*p_math)
        drop_guides = Group(
            DashedLine(P, p_floor, color=C_GOLD, stroke_width=1.4, dash_length=0.08, stroke_opacity=0.48),
            DashedLine(p_floor, axes.c2p(1.0, 0.0, 0.0), color=C_MUTED, stroke_width=1.1, dash_length=0.07, stroke_opacity=0.40),
            DashedLine(p_floor, axes.c2p(0.0, 2.0, 0.0), color=C_MUTED, stroke_width=1.1, dash_length=0.07, stroke_opacity=0.40),
        )
        floor_dot = Sphere(radius=0.048, color=C_GOLD, opacity=0.65, resolution=(12, 8)).move_to(p_floor)

        # Coordinate slice curves on S passing through p=(1,2,5)
        u_crv = ParametricCurve(
            lambda u: axes.c2p(u, 2.0, u * u + 4.0),
            t_range=(-1.92, 1.92, 0.06),
            color=C_RED,
            stroke_width=2.4,
            stroke_opacity=0.72,
        )
        v_crv = ParametricCurve(
            lambda v: axes.c2p(1.0, v, 1.0 + v * v),
            t_range=(-2.56, 2.56, 0.06),
            color=C_GREEN,
            stroke_width=2.4,
            stroke_opacity=0.72,
        )

        # Exact 3D vectors scaled uniformly by v_sc = 0.50 (preserving ALL ratios & angles!)
        v_sc = 0.50
        xu_m = np.array([1.0, 0.0, 2.0])
        xv_m = np.array([0.0, 1.0, 4.0])
        aw_m = xu_m - xv_m                   # α'(0) = (1, -1, -2)
        nin_m = np.cross(xu_m, xv_m)         # x_u ∧ x_v = (-2, -4, 1), inward (+z)
        nout_m = np.array([2.0, 4.0, -1.0])  # ∇F = (2, 4, -1), outward (-z)

        PU = axes.c2p(*(p_math + v_sc * xu_m))
        PV = axes.c2p(*(p_math + v_sc * xv_m))
        PMV = axes.c2p(*(p_math - v_sc * xv_m))
        PW = axes.c2p(*(p_math + v_sc * aw_m))
        PN_IN = axes.c2p(*(p_math + v_sc * nin_m))    # Exactly (0, 0, 5.5) on the z-axis!
        PN_OUT = axes.c2p(*(p_math + v_sc * nout_m))  # (2, 4, 4.5) jutting cleanly outward!

        p_dot = _make_dot_gl(P, C_GOLD, 0.068)
        z_hit_dot = _make_dot_gl(PN_IN, C_TEAL, 0.052)

        # Unfolding translucent blue tangent plane T_p(S): 2x + 4y - z = 5
        e1_m = np.array([2.0, -1.0, 0.0]) / np.sqrt(5.0)
        e2_m = np.cross(nout_m, e1_m)
        e2_m = e2_m / np.linalg.norm(e2_m)  # (-1, -2, -10) / sqrt(105) (steepest descent inside T_p(S))
        tp_trk = ValueTracker(0.04)

        def _build_tp() -> Polygon:
            s = tp_trk.get_value()
            hw, hh = 1.62 * s, 2.42 * s
            pts = [
                axes.c2p(*(p_math - hw * e1_m - hh * e2_m)),
                axes.c2p(*(p_math + hw * e1_m - hh * e2_m)),
                axes.c2p(*(p_math + hw * e1_m + hh * e2_m)),
                axes.c2p(*(p_math - hw * e1_m + hh * e2_m)),
            ]
            poly = Polygon(*pts, color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.20, stroke_width=2.1)
            poly.deactivate_depth_test()
            return poly

        tp_dyn = always_redraw(_build_tp)

        # Solid 3D OpenGL-lit vectors (all tips obey EXACT uniform v_sc = 0.50; tighter buff/tip exposes crisp shafts!)
        arr_u = arrow_3d_gl(P, PU, color=C_RED, shaft_radius=0.038, tip_radius=0.082, tip_height=0.16, buff=0.035)
        arr_v = arrow_3d_gl(P, PV, color=C_GREEN, shaft_radius=0.036, tip_radius=0.088, tip_height=0.21, buff=0.045)
        arr_nin = arrow_3d_gl(
            P, PN_IN, color=C_TEAL, shaft_radius=0.030, tip_radius=0.076, tip_height=0.19, buff=0.045, opacity=0.86,
        )
        arr_nout = arrow_3d_gl(P, PN_OUT, color=C_PURPLE, shaft_radius=0.040, tip_radius=0.095, tip_height=0.22, buff=0.045)
        arr_w = arrow_3d_gl(P, PW, color=C_GOLD, shaft_radius=0.042, tip_radius=0.084, tip_height=0.16, buff=0.035)

        # Real curve α(t) = (1+t, 2-t, 5 - 2t + 2t²) lying strictly ON the paraboloid (slice x+y=3)!
        crv_alpha = ParametricCurve(
            lambda t: axes.c2p(1.0 + t, 2.0 - t, 5.0 - 2.0 * t + 2.0 * t * t),
            t_range=(-0.74, 1.70, 0.04),
            color=C_GOLD,
            stroke_width=3.8,
        )

        # Velocity decomposition parallelogram: α'(0) = 1·x_u + (-1)·x_v
        para_w = Polygon(
            P, PU, PW, PMV,
            fill_color=C_GOLD, fill_opacity=0.42,
            stroke_color=C_GOLD, stroke_width=1.1, stroke_opacity=0.60,
        )
        dash_mv_side = DashedLine(PU, PW, color=C_GREEN, stroke_width=3.0, dash_length=0.08)
        dash_mv_orig = DashedLine(P, PMV, color=C_GREEN, stroke_width=2.6, dash_length=0.08)
        dash_u_shift = DashedLine(PMV, PW, color=C_RED, stroke_width=2.5, dash_length=0.08)

        # Genuine Euclidean 3D right-angle square between n=(2,4,-1) and α'(0)=(1,-1,-2) (dot=0!)
        dn_w = (PN_OUT - P) / np.linalg.norm(PN_OUT - P) * 0.27
        dw_w = (PW - P) / np.linalg.norm(PW - P) * 0.27
        rt_ang = Group(
            Line(P + dn_w, P + dn_w + dw_w, color=C_PURPLE, stroke_width=2.8),
            Line(P + dw_w, P + dn_w + dw_w, color=C_PURPLE, stroke_width=2.8),
        )

        for m in (u_crv, v_crv, arr_u, arr_v, arr_nin, arr_nout, arr_w, crv_alpha, para_w, dash_mv_side, dash_mv_orig, dash_u_shift, rt_ang):
            m.deactivate_depth_test()

        # ---- Smoothly tracked razor-sharp fixed-frame 3D tags ----
        lbl_ax_x = _make_tracked_tag(r"x", axes.c2p(3.26, 0.0, 0.0), "#CBD5E1", font_size=16, with_bg=True)
        lbl_ax_x[0].set_fill(opacity=0.58)
        lbl_ax_y = _make_tracked_tag(r"y", axes.c2p(0.0, 3.55, 0.0), "#CBD5E1", font_size=16, with_bg=False)
        lbl_ax_z = _make_tracked_tag(r"z", axes.c2p(0.0, 0.0, 8.95), "#CBD5E1", font_size=16, with_bg=False)
        lbl_p = _make_tracked_tag(r"p(1,2,5)", P, C_GOLD, font_size=17, offset_2d=(0.56, -0.02))
        lbl_u = _make_tracked_tag(r"\mathbf{x}_u", PU, C_RED, font_size=18, anchor_pt=P, radial_push=0.18, offset_2d=(-0.28, 0.04))
        lbl_v = _make_tracked_tag(r"\mathbf{x}_v", PV, C_GREEN, font_size=18, anchor_pt=P, radial_push=0.22, offset_2d=(0.12, 0.14))
        lbl_nin = _make_tracked_tag(r"\mathbf{x}_u\!\wedge\!\mathbf{x}_v", PN_IN, C_TEAL, font_size=16, anchor_pt=P, radial_push=0.28, offset_2d=(0.30, 0.16))
        lbl_tp = _make_tracked_tag(
            r"T_p(S)", axes.c2p(*(p_math - 1.28 * e1_m + 2.12 * e2_m)), C_BLUE_LIGHT, font_size=16, offset_2d=(0.24, -0.08),
        )
        lbl_nout = _make_tracked_tag(r"\mathbf{n}=(2,4,-1)", PN_OUT, C_PURPLE, font_size=17, anchor_pt=P, radial_push=0.22, offset_2d=(-0.08, -0.16))
        lbl_alpha = _make_tracked_tag(
            r"\alpha(t)", axes.c2p(2.54, 0.46, 6.66), C_GOLD, font_size=17, anchor_pt=P, radial_push=0.16, offset_2d=(0.0, 0.24),
        )
        lbl_mv = _make_tracked_tag(r"-\mathbf{x}_v", 0.5 * (PU + PW), C_GREEN, font_size=16, offset_2d=(-0.38, -0.04))
        lbl_w = _make_tracked_tag(r"\alpha'(0)", PW, C_GOLD, font_size=17, anchor_pt=P, radial_push=0.16, offset_2d=(0.20, -0.06))
        lbl_rt = _make_tracked_tag(r"90^\circ", P + dn_w + dw_w, C_PURPLE, font_size=14, anchor_pt=P, radial_push=0.20)

        # ---- Right side: Fixed-in-frame progressive color-locked calculation panel ----
        rt = rich_zh_gl(r"抛物面 $z=x^2+y^2$，点 $p=(1,2,5)$", font_size=17, color=C_GOLD, weight="BOLD")

        m1_eq = VGroup(
            tex_gl(r"\mathbf{x}_u=(1,0,2),", font_size=18, color=C_RED),
            tex_gl(r"\mathbf{x}_v=(0,1,4)", font_size=18, color=C_GREEN),
            tex_gl(r"\Rightarrow", font_size=18, color=WHITE),
            tex_gl(r"\mathbf{x}_u\wedge\mathbf{x}_v=(-2,-4,1)", font_size=18, color=C_TEAL),
        ).arrange(RIGHT, buff=0.13)
        m1 = VGroup(
            rich_zh_gl(r"① 参数式（$\mathbf{x}(u,v)=(u,v,u^2+v^2)$）：", font_size=14, color=C_RED, weight="BOLD"),
            m1_eq,
            tex_gl(r"-2(x-1)-4(y-2)+(z-5)=0 \;\Rightarrow\; 2x+4y-z=5", font_size=18, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        m2 = VGroup(
            rich_zh_gl(r"② 图形式（$z-z_0 = f_x(x-x_0)+f_y(y-y_0)$）：", font_size=14, color=C_GREEN, weight="BOLD"),
            tex_gl(r"f_x(1,2)=2,\;\;f_y(1,2)=4\;\Rightarrow\; z-5=2(x-1)+4(y-2)", font_size=18, color=WHITE),
            tex_gl(r"\Rightarrow\;\; 2x+4y-z=5", font_size=18, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        m3_eq = VGroup(
            tex_gl(r"\nabla F(1,2,5)=(2x,2y,-1)\big|_p=(2,4,-1)", font_size=18, color=C_PURPLE),
            tex_gl(r"=-(\mathbf{x}_u\wedge\mathbf{x}_v)", font_size=17, color=C_TEAL),
        ).arrange(RIGHT, buff=0.08)
        m3 = VGroup(
            rich_zh_gl(r"③ 隐函数式（$F=x^2+y^2-z=0$，朝碗外）：", font_size=14, color=C_PURPLE, weight="BOLD"),
            m3_eq,
            tex_gl(r"2(x-1)+4(y-2)-(z-5)=0 \;\Rightarrow\; 2x+4y-z=5", font_size=18, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        div = Line(LEFT * 2.85, RIGHT * 2.85, color=AXIS_COLOR, stroke_width=1.0)

        m4 = VGroup(
            rich_zh_gl(r"④ 塞一条真实曲线 $\alpha(t)$ 对账（截平面 $x+y=3$）：", font_size=14, color=C_GOLD, weight="BOLD"),
            tex_gl(r"\alpha(t)=\bigl(1+t,\,2-t,\,(1+t)^2+(2-t)^2\bigr)=(1+t,\,2-t,\,5-2t+2t^2)", font_size=16, color=WHITE),
            tex_gl(r"\alpha'(0)=(1,-1,-2)=1\cdot\mathbf{x}_u+(-1)\cdot\mathbf{x}_v\;\checkmark", font_size=18, color=C_GOLD),
            tex_gl(r"\mathbf{n}\cdot\alpha'(0)=2(1)+4(-1)+(-1)(-2)=2-4+2=0\;\checkmark", font_size=17, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)

        r_in = VGroup(rt, m1, m2, m3, div, m4).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        _fit_w_gl(r_in, 5.75)
        if r_in.get_height() > 5.05:
            r_in.set_height(5.05)
        r_card = make_card_gl(r_in, border_color=C_GOLD, pad_x=0.26, pad_y=0.22, fill_opacity=0.88)
        r_card.to_edge(RIGHT, buff=0.28).shift(UP * 0.04)
        r_card.fix_in_frame()

        # Track revealed card elements explicitly so bring_to_front NEVER reveals future lines prematurely!
        shown_card: list = [r_card[0], rt]

        def _layer_front(*extra):
            self.bring_to_front(*extra, *shown_card, header, stage_title, scale_foot, cap)

        # ---- Phase 1: Reveal unmistakable 3D paraboloid bowl & gentle opening orbit ----
        self.play(
            FadeIn(header), FadeIn(stage_title), FadeIn(scale_foot), FadeIn(cap),
            ShowCreation(axes), FadeIn(parab), FadeIn(bowl_wire), ShowCreation(bowl_rim),
            FadeIn(origin_dot), FadeIn(drop_guides), FadeIn(floor_dot),
            FadeIn(p_dot), FadeIn(lbl_ax_x), FadeIn(lbl_ax_y), FadeIn(lbl_ax_z), FadeIn(lbl_p),
            FadeIn(r_card[0]), FadeIn(rt),
            run_time=1.25,
        )
        _layer_front(p_dot, lbl_p)
        # Gentle rotation into crisp front-quarter angle where x_u & x_v spread wide (~36.5°)
        self.play(
            th_trk.animate.set_value(154.0),
            ph_trk.animate.set_value(58.0),
            run_time=1.55,
            rate_func=smooth,
        )

        # ---- Phase 2: Method ① Parametric — u/v curves, x_u, x_v, inward x_u∧x_v, unfold T_p(S) ----
        self.play(ShowCreation(u_crv), ShowCreation(v_crv), run_time=0.75)
        self.play(
            FadeIn(arr_u), FadeIn(lbl_u),
            FadeIn(arr_v), FadeIn(lbl_v),
            FadeIn(m1[0]), FadeIn(m1[1]),
            run_time=0.95,
        )
        shown_card.extend([m1[0], m1[1]])
        self.add(tp_dyn)
        self.play(
            tp_trk.animate.set_value(1.0),
            FadeIn(arr_nin), FadeIn(z_hit_dot), FadeIn(lbl_nin),
            FadeIn(m1[2]),
            run_time=1.15,
            rate_func=smooth,
        )
        shown_card.append(m1[2])
        tp_static = _build_tp()
        self.remove(tp_dyn)
        self.add(tp_static)
        self.play(FadeIn(lbl_tp), run_time=0.30)
        _layer_front(tp_static, arr_nin, arr_u, arr_v, z_hit_dot, p_dot, lbl_tp, lbl_nin, lbl_u, lbl_v, lbl_p)
        self.wait(1.0)

        # ---- Phase 3: Method ② Graph form + Method ③ Implicit outward normal n = ∇F ----
        cap = _swap_caption_gl(
            self, cap,
            r"参数式法向 $\mathbf{x}_u\wedge\mathbf{x}_v=(-2,-4,1)$ 朝碗内指向 $z$ 轴；隐函数 $\mathbf{n}=\nabla F=(2,4,-1)$ 恰好反向朝碗外！",
        )
        self.play(
            th_trk.animate.set_value(192.0),
            ph_trk.animate.set_value(63.0),
            FadeIn(m2),
            run_time=1.25,
            rate_func=smooth,
        )
        shown_card.append(m2)
        self.wait(0.6)
        self.play(
            FadeIn(arr_nout), FadeIn(lbl_nout),
            FadeIn(m3),
            run_time=0.95,
        )
        shown_card.append(m3)
        _layer_front(tp_static, arr_nin, arr_u, arr_v, arr_nout, z_hit_dot, p_dot, lbl_tp, lbl_nin, lbl_u, lbl_v, lbl_nout, lbl_p)
        self.play(
            Indicate(m1[2], color=C_GOLD),
            Indicate(m2[2], color=C_GOLD),
            Indicate(m3[2], color=C_GOLD),
            run_time=0.75,
        )
        # Rotate toward grazing side view to showcase steep 77.4° tangent plane hugging the curved bowl!
        self.play(
            th_trk.animate.set_value(228.0),
            ph_trk.animate.set_value(66.0),
            run_time=1.70,
            rate_func=smooth,
        )
        self.wait(0.85)

        # ---- Phase 4: Method ④ Real curve α(t) on the paraboloid & velocity parallelogram ----
        # Stay on θ ∈ [194°, 258°] so angle(n, α'(0)) stays strictly in [43°, 138°] (zero eclipse!).
        cap = _swap_caption_gl(
            self, cap,
            r"塞进曲面曲线 $\alpha(t)$：它紧贴抛物面向碗内弯，速度 $\alpha'(0)=\mathbf{x}_u-\mathbf{x}_v=(1,-1,-2)$ 留在切平面内且 $\mathbf{n}\cdot\alpha'(0)=0$！",
        )
        self.play(
            th_trk.animate.set_value(194.0),
            ph_trk.animate.set_value(64.0),
            run_time=1.20,
            rate_func=smooth,
        )
        self.play(
            FadeIn(div),
            ShowCreation(crv_alpha), FadeIn(lbl_alpha),
            FadeIn(m4[0]), FadeIn(m4[1]),
            run_time=1.05,
        )
        shown_card.extend([div, m4[0], m4[1]])
        self.play(
            FadeIn(para_w), ShowCreation(dash_mv_side), ShowCreation(dash_mv_orig), ShowCreation(dash_u_shift),
            FadeIn(lbl_mv), FadeIn(arr_w), FadeIn(lbl_w),
            FadeIn(m4[2]),
            run_time=1.0,
        )
        shown_card.append(m4[2])
        self.play(
            ShowCreation(rt_ang), FadeIn(lbl_rt),
            FadeIn(m4[3]),
            run_time=0.85,
        )
        shown_card.append(m4[3])
        _layer_front(
            tp_static, para_w, dash_mv_side, dash_mv_orig, dash_u_shift, crv_alpha,
            arr_nin, arr_u, arr_v, arr_nout, arr_w, rt_ang, z_hit_dot, p_dot,
            lbl_tp, lbl_nin, lbl_u, lbl_v, lbl_mv, lbl_w, lbl_alpha, lbl_nout, lbl_rt, lbl_p,
        )
        self.play(Indicate(m4[3], color=C_PURPLE), run_time=0.65)
        # Steady pause so viewers can pause and verify every single number!
        self.wait(2.2)

        # ---- Phase 5: Smooth moderate 3D showcase orbit (grazing profile -> open elevated rim -> front-left hero) ----
        self.play(
            th_trk.animate.set_value(236.0),
            ph_trk.animate.set_value(68.0),
            run_time=2.3,
            rate_func=smooth,
        )
        self.wait(0.90)
        self.play(
            th_trk.animate.set_value(258.0),
            ph_trk.animate.set_value(54.0),
            run_time=2.4,
            rate_func=smooth,
        )
        self.wait(0.75)
        self.play(
            th_trk.animate.set_value(198.0),
            ph_trk.animate.set_value(64.0),
            run_time=2.2,
            rate_func=smooth,
        )
        self.wait(1.1)

        self.frame.clear_updaters()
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

        # ---- CASE 2: Saddle z = 0.5(x^2 - y^2) (exact match to rendered mesh!) ----
        hud2 = _make_hud(
            r"正例 2：马鞍面 $z = \tfrac{1}{2}(x^2 - y^2)$",
            r"T_{(0,0,0)}(S) : \; z = 0",
            r"$f_x(0,0)=f_y(0,0)=0 \Rightarrow N=(0,0,1)$",
            r"切平面直接横穿曲面，交出两直线！",
            r"交线：$\tfrac{1}{2}(x^2 - y^2) = 0 \implies y = \pm x$",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
        )
        sad = ParametricSurface(
            lambda x, y: axes.c2p(x, y, 0.50 * (x * x - y * y)),
            u_range=(-1.28, 1.28), v_range=(-1.28, 1.28),
            resolution=(32, 32), color=C_TEAL, opacity=0.46,
        )
        sad_w = Group()
        for k in np.linspace(-1.25, 1.25, 7):
            sad_w.add(ParametricCurve(lambda x, y0=k: axes.c2p(x, y0, 0.50 * (x * x - y0 * y0)), t_range=(-1.28, 1.28, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.38))
            sad_w.add(ParametricCurve(lambda y, x0=k: axes.c2p(x0, y, 0.50 * (x0 * x0 - y * y)), t_range=(-1.28, 1.28, 0.12), color=C_BLUE_LIGHT, stroke_width=1.0, stroke_opacity=0.38))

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
            r"2. 打破误区！马鞍面 $z=\tfrac{1}{2}(x^2-y^2)$ 在原点的切平面 $z=0$ 直接横穿曲面，交出两条亮金色直线 $y=\pm x$！",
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
            r"p = (0,0,0)",
            r"红箭：对向母线 $w_1=(1,0,1),\,w_2=(-1,0,1)$",
            r"青箭：$w_1+w_2=(0,0,2)$ 指向锥内空腔！",
            r"不封闭 $\Rightarrow$ 不存在二维切平面！",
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
            r"$\varphi: S^2 \to E,\;\;(1.5x,\;1.0y,\;0.5z)$",
            r"d\varphi_p(w) = (1.5w_1,\; w_2,\; 0.5w_3)",
            r"例：$p=(\tfrac{3}{5},0,\tfrac{4}{5})\mapsto(0.9,0,0.4)$",
            r"$(0,1,0)\mapsto(0,1,0),\;(-0.8,0,0.6)\mapsto(-1.2,0,0.3)$",
            r"白色切圆 $\xrightarrow{d\varphi_p}$ 金色切椭圆（长 $1\to 1.24$）",
            C_PURPLE,
            line1_color=C_GOLD,
            line2_color=C_PURPLE,
        )
        # Slightly shrink HUD to top-left so both 3D surfaces have wide horizontal room
        hud.scale(0.88)
        hud.to_corner(UL, buff=0.22)
        hud.fix_in_frame()

        c_left = np.array([-2.15, 0.0, -0.25])
        c_right = np.array([+2.20, 0.0, -0.25])
        R = 1.15
        ax_s, ay_s, az_s = 1.50, 1.00, 0.50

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
            r"例 3：$g(p) = |p - p_0|^2$（$p_0=(2.2,0,0)$）",
            r"dg_p(w) = 2\langle p - p_0,\; w \rangle",
            r"椭球半轴 $a=1.2,\; b=0.9,\; c=0.8$",
            r"最近点 $(1.2,0,0)$：距离 $=2.2-1.2=1.0$",
            r"极值 $g_{\min}=1.00^2=1.00,\; dg_p=0$！",
            C_GREEN,
            line1_color=C_GOLD,
            line2_color=C_RED,
        )

        a, b, c = 1.20, 0.90, 0.80
        p0 = np.array([2.20, 0.0, 0.0])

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

        # Live readout card (with input p=(x,0,z) shown alongside g and dg!)
        pxt = tex_gl(r"p=(", font_size=15, color=WHITE)
        pxn = DecimalNumber(get_state()[0][0], num_decimal_places=2, font_size=15, color=WHITE)
        pxm = tex_gl(r",\,0,\,", font_size=15, color=WHITE)
        pzn = DecimalNumber(get_state()[0][2], num_decimal_places=2, include_sign=True, font_size=15, color=WHITE)
        pxr = tex_gl(r")", font_size=15, color=WHITE)
        gt = tex_gl(r"g(p) = |p-p_0|^2 =", font_size=16, color=C_GOLD)
        gn = DecimalNumber(get_state()[3], num_decimal_places=2, font_size=16, color=C_GOLD)
        dt = tex_gl(r"dg_p(w) =", font_size=16, color=C_GREEN)
        dn = DecimalNumber(get_state()[4], num_decimal_places=2, include_sign=True, font_size=16, color=C_GREEN)
        rc_in = VGroup(
            VGroup(pxt, pxn, pxm, pzn, pxr).arrange(RIGHT, buff=0.06),
            VGroup(gt, gn).arrange(RIGHT, buff=0.08),
            VGroup(dt, dn).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        pzn.next_to(pxm, RIGHT, buff=0.08)
        pxr.next_to(pzn, RIGHT, buff=0.04)
        rc = make_card_gl(rc_in, border_color=C_GOLD, pad_x=0.20, pad_y=0.11)
        rc.next_to(hud_a, DOWN, buff=0.16, aligned_edge=LEFT)
        rc.fix_in_frame()

        cap = make_caption_gl(r"椭球 $a=1.2$、外点 $p_0=(2.2,0,0)$：看白点 $p$ 滑向最近点 $(1.2,0,0)$，检验 $g_{\min}=1.00$！")
        self.play(
            FadeIn(header), FadeIn(hud_a), FadeIn(rc), FadeIn(cap),
            FadeIn(ell), FadeIn(e_wire), ShowCreation(meridian),
            FadeIn(rig_init), FadeIn(p0_dot), FadeIn(p_dot),
            run_time=1.0,
        )
        self.remove(rig_init)
        self.add(rig)
        self.bring_to_front(rig, p0_dot, p_dot)
        pxn.add_updater(lambda d: (d.set_value(get_state()[0][0]), d.set_color(WHITE), d.next_to(pxt, RIGHT, buff=0.05), d.fix_in_frame()))
        pzn.add_updater(lambda d: (d.set_value(get_state()[0][2]), d.set_color(WHITE), d.next_to(pxm, RIGHT, buff=0.08), d.fix_in_frame()))
        pxr.add_updater(lambda d: (d.next_to(pzn, RIGHT, buff=0.04), d.fix_in_frame()))
        gn.add_updater(lambda d: (d.set_value(get_state()[3]), d.set_color(C_GOLD), d.fix_in_frame()))
        dn.add_updater(lambda d: (d.set_value(get_state()[4]), d.set_color(C_GREEN), d.fix_in_frame()))
        self.play(s_trk.animate.set_value(0.0), run_time=2.2, rate_func=smooth)
        cap = _swap_caption_gl(
            self, cap,
            r"抵达最近点 $(1.20,0,0)$：$g(p)=(2.2-1.2)^2=1.00$，$dg_p(w)=0.00$，金线与红法向完全重合！",
        )
        self.wait(1.6)
        cap = _swap_caption_gl(
            self, cap,
            r"越过最近点后，$dg_p(w)$ 变号，金线 $p-p_0$ 与红色法向量再次分离！",
        )
        self.play(s_trk.animate.set_value(-0.95), run_time=1.35, rate_func=smooth)

        for _m in (rig, p_dot, pxn, pzn, pxr, gn, dn):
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

        # Live scale readout card (with current latitude φ shown explicitly + pause at φ=60°!)
        lt0 = rich_zh_gl(r"纬度 $\phi =$", font_size=14, color=C_PURPLE)
        ln0 = DecimalNumber(np.rad2deg(0.08), num_decimal_places=1, font_size=16, color=C_PURPLE)
        ld0 = tex_gl(r"^\circ", font_size=15, color=C_PURPLE)
        lt1 = rich_zh_gl(r"纬线 $1/\cos\phi =$", font_size=14, color=C_GOLD)
        ln1 = DecimalNumber(1.0, num_decimal_places=2, font_size=16, color=C_GOLD)
        lt2 = rich_zh_gl(r"经线 $\cos\phi =$", font_size=14, color=C_GREEN)
        ln2 = DecimalNumber(1.0, num_decimal_places=2, font_size=16, color=C_GREEN)
        lt3 = rich_zh_gl(r"面积比 $=$", font_size=14, color=WHITE)
        ln3 = DecimalNumber(1.0, num_decimal_places=2, font_size=17, color=C_BLUE_LIGHT)
        phi_row = VGroup(lt0, ln0, ld0).arrange(RIGHT, buff=0.06)
        ld0.next_to(ln0, RIGHT, buff=0.025, aligned_edge=UP).shift(UP * 0.02)
        ar_in = VGroup(
            phi_row,
            VGroup(lt1, ln1).arrange(RIGHT, buff=0.08),
            VGroup(lt2, ln2).arrange(RIGHT, buff=0.08),
            VGroup(lt3, ln3).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        ar_card = make_card_gl(ar_in, border_color=C_PURPLE, pad_x=0.20, pad_y=0.10)
        ar_card.next_to(hud_b, DOWN, buff=0.16, aligned_edge=LEFT)
        ar_card.fix_in_frame()

        new_cap_b = make_caption_gl(
            r"3D 验证刚才的阿基米德手算：升到北纬 $\phi=60.0^\circ$ 时，停下来核对 $2.00 \times 0.50 = 1.00$！"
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
        ln0.add_updater(lambda d: (d.set_value(float(np.rad2deg(phi_trk.get_value()))), d.set_color(C_PURPLE), d.next_to(lt0, RIGHT, buff=0.07), d.fix_in_frame()))
        ld0.add_updater(lambda m: (m.next_to(ln0, RIGHT, buff=0.025, aligned_edge=UP).shift(UP * 0.02), m.fix_in_frame()))
        ln1.add_updater(lambda d: (d.set_value(1.0 / np.cos(phi_trk.get_value())), d.set_color(C_GOLD), d.fix_in_frame()))
        ln2.add_updater(lambda d: (d.set_value(np.cos(phi_trk.get_value())), d.set_color(C_GREEN), d.fix_in_frame()))
        ln3.add_updater(lambda d: (d.set_value(1.0), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        self.play(phi_trk.animate.set_value(np.deg2rad(60.0)), run_time=2.6, rate_func=smooth)
        self.wait(1.8)
        self.play(phi_trk.animate.set_value(1.16), run_time=0.9, rate_func=smooth)
        self.wait(0.8)
        for _m in (arch_dyn, ln0, ld0, ln1, ln2, ln3):
            _m.clear_updaters()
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
