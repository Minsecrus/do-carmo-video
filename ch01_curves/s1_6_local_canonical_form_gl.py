"""
do Carmo《曲线与曲面的微分几何》 §1-6 局部规范形式 — ManimGL OpenGL GPU 3D 幕（共 3 幕）
- Act3Canonical3DProjectionsGL:    3D 规范曲线与敞开式三面投影暗室 + 相机正交对齐三视角
- Act6CrossingAndLimitPlaneGL:     挠率手性穿越密切平面 (τ=0 → τ<0 右旋 → τ>0 左旋) + 三点割平面极限
- Act8DegenerateCounterexamplesGL: 退化反例 (t,t²,t⁴) 不穿越 vs (t,t²,t⁵) 穿越 vs (t,t³,t⁴) κ(0)=0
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
    ORIGIN,
    ParametricCurve,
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


def _swap_caption_gl(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.45) -> VGroup:
    new_cap = make_caption_gl(text)
    if current is not None:
        scene.play(FadeOut(current), run_time=0.18)
    scene.play(FadeIn(new_cap), run_time=run_time)
    return new_cap


def _fit_width_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 0.88) -> np.ndarray:
    """Shift camera look-at point opposite to camera-right so 3D stage stays on the right side of the HUD."""
    th = np.deg2rad(theta_deg)
    cam_right = np.array([np.cos(th), np.sin(th), 0.0])
    return box_center - left_shift * cam_right


def _make_rect_plane(p1, p2, p3, p4, *, color: str, fill_opacity: float = 0.22, stroke_opacity: float = 0.78, stroke_width: float = 2.4) -> Polygon:
    poly = Polygon(
        p1, p2, p3, p4,
        fill_color=color,
        fill_opacity=fill_opacity,
        stroke_color=color,
        stroke_width=stroke_width,
        stroke_opacity=stroke_opacity,
    )
    poly.apply_depth_test()
    return poly


# ===========================================================================
# Act 3: 3D 局部规范曲线与敞开式三面投影暗室 + 相机正交对齐三视角
# ===========================================================================
class Act3Canonical3DProjectionsGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # Coordinates: x in [-1.5, 1.5], y in [-0.3, 1.5], z in [-1.3, 1.3]
        axes = ThreeDAxes(
            x_range=(-1.5, 1.5, 0.5),
            y_range=(-0.3, 1.5, 0.5),
            z_range=(-1.3, 1.3, 0.5),
            width=4.05,
            height=3.02,
            depth=3.12,
        )
        axes.set_color(AXIS_COLOR)

        box_center = axes.c2p(0.0, 0.45, -0.05)
        # Main angle theta=+36, phi=66 => camera sits in (+x, -y, +z) quadrant,
        # so back walls x=-1.42, y=+1.42, z=-1.20 are ALWAYS behind the curve!
        self.frame.reorient(36, 66, 0, center=_screen_shifted_center(box_center, 36, 1.05), height=7.6)

        header = make_header_gl("三、3D 实景：三面投影暗室与正交视角")
        cap = make_caption_gl(r"在局部 Frenet 坐标系中画出规范曲线（$\kappa=0.9,\; \tau=-2.0$ 右旋），向三面基本平面实时投射影子！")

        # Left HUD cards (fixed in frame)
        eq_inner = VGroup(
            rich_zh_gl(r"局部规范曲线（$\kappa'=0$）：", font_size=19, color=C_GOLD, weight="BOLD"),
            tex_gl(r"x(s) = s - \tfrac{\kappa^2}{6}s^3", font_size=22, color=C_RED),
            tex_gl(r"y(s) = \tfrac{\kappa}{2}s^2", font_size=22, color=C_GREEN),
            tex_gl(r"z(s) = -\tfrac{\kappa\tau}{6}s^3", font_size=22, color=C_PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        card1 = make_card_gl(eq_inner, border_color=C_BLUE, pad_x=0.24, pad_y=0.15)
        card1.to_corner(UL, buff=0.30)
        card1.fix_in_frame()

        leg_inner = VGroup(
            zh_gl("三面投影指纹：", font_size=18, color=WHITE, weight="BOLD"),
            rich_zh_gl(r"• 密切平面 $xy$：抛物线", font_size=16, color=C_GOLD),
            rich_zh_gl(r"• 法平面 $yz$：半立方尖点", font_size=16, color=C_GREEN),
            rich_zh_gl(r"• 从切平面 $xz$：三次拐点", font_size=16, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        card2 = make_card_gl(leg_inner, border_color=C_GOLD, pad_x=0.24, pad_y=0.15)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.16)
        card2.fix_in_frame()

        # Subtle view badge under card2
        def _view_badge(txt: str, col: str) -> VGroup:
            lbl = rich_zh_gl(txt, font_size=16, color=col, weight="BOLD") if "$" in txt else zh_gl(txt, font_size=16, color=col, weight="BOLD")
            v = make_card_gl(lbl, border_color=col, pad_x=0.20, pad_y=0.10)
            v.next_to(card2, DOWN, aligned_edge=LEFT, buff=0.16)
            v.fix_in_frame()
            return v

        vbadge = _view_badge("当前视角：3D 立体全貌", C_BLUE_LIGHT)

        kappa = 0.90
        tau = -2.00
        s_max = 1.44

        def raw_xyz(s: float) -> tuple[float, float, float]:
            x = s - (kappa**2 / 6.0) * (s**3)
            y = 0.5 * kappa * (s**2)
            z = -(kappa * tau / 6.0) * (s**3)
            return x, y, z

        def curve_p(s: float) -> np.ndarray:
            return axes.c2p(*raw_xyz(s))

        # Back projection screen walls (slightly offset behind curve to avoid occlusion & z-fighting)
        X_WALL = -1.42
        Y_WALL = 1.42
        Z_WALL = -1.20

        osc_wall = _make_rect_plane(
            axes.c2p(X_WALL, -0.22, Z_WALL),
            axes.c2p(1.42, -0.22, Z_WALL),
            axes.c2p(1.42, Y_WALL, Z_WALL),
            axes.c2p(X_WALL, Y_WALL, Z_WALL),
            color=C_GOLD, fill_opacity=0.17, stroke_opacity=0.72,
        )
        norm_wall = _make_rect_plane(
            axes.c2p(X_WALL, -0.22, Z_WALL),
            axes.c2p(X_WALL, Y_WALL, Z_WALL),
            axes.c2p(X_WALL, Y_WALL, 1.20),
            axes.c2p(X_WALL, -0.22, 1.20),
            color=C_GREEN, fill_opacity=0.15, stroke_opacity=0.72,
        )
        rect_wall = _make_rect_plane(
            axes.c2p(X_WALL, Y_WALL, Z_WALL),
            axes.c2p(1.42, Y_WALL, Z_WALL),
            axes.c2p(1.42, Y_WALL, 1.20),
            axes.c2p(X_WALL, Y_WALL, 1.20),
            color=C_BLUE_LIGHT, fill_opacity=0.14, stroke_opacity=0.72,
        )

        # Main 3D curve & its 3 crisp orthogonal shadow curves (offset by 0.03 toward camera to kill z-fighting)
        curve_3d = ParametricCurve(curve_p, t_range=(-s_max, s_max, 0.03), color=WHITE, stroke_width=5.2)
        curve_3d.deactivate_depth_test()

        proj_osc = ParametricCurve(
            lambda s: axes.c2p(raw_xyz(s)[0], raw_xyz(s)[1], Z_WALL + 0.03),
            t_range=(-s_max, s_max, 0.03), color=C_GOLD, stroke_width=4.0,
        )
        proj_norm = ParametricCurve(
            lambda s: axes.c2p(X_WALL + 0.03, raw_xyz(s)[1], raw_xyz(s)[2]),
            t_range=(-s_max, s_max, 0.03), color=C_GREEN, stroke_width=4.0,
        )
        proj_rect = ParametricCurve(
            lambda s: axes.c2p(raw_xyz(s)[0], Y_WALL - 0.03, raw_xyz(s)[2]),
            t_range=(-s_max, s_max, 0.03), color=C_BLUE_LIGHT, stroke_width=4.0,
        )

        # Frenet triad at origin (0, 0, 0)
        o_pt = axes.c2p(0.0, 0.0, 0.0)
        origin_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(20, 14), shading=(0.2, 0.2, 0.3)).move_to(o_pt)
        origin_dot.deactivate_depth_test()
        t_arr = arrow_3d_gl(o_pt, axes.c2p(0.85, 0.0, 0.0), color=C_RED, shaft_radius=0.032, tip_radius=0.08, tip_height=0.20, buff=0.08)
        n_arr = arrow_3d_gl(o_pt, axes.c2p(0.0, 0.78, 0.0), color=C_GREEN, shaft_radius=0.032, tip_radius=0.08, tip_height=0.20, buff=0.08)
        b_arr = arrow_3d_gl(o_pt, axes.c2p(0.0, 0.0, 0.80), color=C_PURPLE, shaft_radius=0.032, tip_radius=0.08, tip_height=0.20, buff=0.08)
        for arr in (t_arr, n_arr, b_arr):
            arr.deactivate_depth_test()

        self.play(
            FadeIn(header), FadeIn(card1), FadeIn(card2), FadeIn(vbadge), FadeIn(cap),
            ShowCreation(axes), FadeIn(origin_dot), FadeIn(t_arr), FadeIn(n_arr), FadeIn(b_arr),
            run_time=1.1,
        )
        self.play(ShowCreation(curve_3d), run_time=1.1)
        self.play(
            FadeIn(osc_wall), FadeIn(norm_wall), FadeIn(rect_wall),
            ShowCreation(proj_osc), ShowCreation(proj_norm), ShowCreation(proj_rect),
            run_time=1.2,
        )

        # Synchronized moving particle + 3 projection drop lines
        s_trk = ValueTracker(-1.35)
        dot_3d = Sphere(radius=0.085, color=WHITE, resolution=(18, 12)).move_to(curve_p(-1.35))
        dot_3d.deactivate_depth_test()
        dot_3d.add_updater(lambda m: m.move_to(curve_p(s_trk.get_value())))

        dot_o = Sphere(radius=0.06, color=C_GOLD, resolution=(14, 10)).move_to(axes.c2p(raw_xyz(-1.35)[0], raw_xyz(-1.35)[1], Z_WALL + 0.03))
        dot_n = Sphere(radius=0.06, color=C_GREEN, resolution=(14, 10)).move_to(axes.c2p(X_WALL + 0.03, raw_xyz(-1.35)[1], raw_xyz(-1.35)[2]))
        dot_r = Sphere(radius=0.06, color=C_BLUE_LIGHT, resolution=(14, 10)).move_to(axes.c2p(raw_xyz(-1.35)[0], Y_WALL - 0.03, raw_xyz(-1.35)[2]))
        dot_o.add_updater(lambda m: m.move_to(axes.c2p(raw_xyz(s_trk.get_value())[0], raw_xyz(s_trk.get_value())[1], Z_WALL + 0.03)))
        dot_n.add_updater(lambda m: m.move_to(axes.c2p(X_WALL + 0.03, raw_xyz(s_trk.get_value())[1], raw_xyz(s_trk.get_value())[2])))
        dot_r.add_updater(lambda m: m.move_to(axes.c2p(raw_xyz(s_trk.get_value())[0], Y_WALL - 0.03, raw_xyz(s_trk.get_value())[2])))

        ray_o = always_redraw(lambda: Line(
            curve_p(s_trk.get_value()),
            axes.c2p(raw_xyz(s_trk.get_value())[0], raw_xyz(s_trk.get_value())[1], Z_WALL + 0.03),
            color=C_GOLD, stroke_width=1.8, stroke_opacity=0.72,
        ))
        ray_n = always_redraw(lambda: Line(
            curve_p(s_trk.get_value()),
            axes.c2p(X_WALL + 0.03, raw_xyz(s_trk.get_value())[1], raw_xyz(s_trk.get_value())[2]),
            color=C_GREEN, stroke_width=1.8, stroke_opacity=0.72,
        ))
        ray_r = always_redraw(lambda: Line(
            curve_p(s_trk.get_value()),
            axes.c2p(raw_xyz(s_trk.get_value())[0], Y_WALL - 0.03, raw_xyz(s_trk.get_value())[2]),
            color=C_BLUE_LIGHT, stroke_width=1.8, stroke_opacity=0.72,
        ))

        self.play(FadeIn(dot_3d), FadeIn(dot_o), FadeIn(dot_n), FadeIn(dot_r), FadeIn(ray_o), FadeIn(ray_n), FadeIn(ray_r), run_time=0.45)
        self.play(s_trk.animate.set_value(1.35), run_time=2.8, rate_func=smooth)
        self.wait(0.45)

        # Hide moving rays/dots cleanly during orthogonal camera fly-throughs
        for m in (dot_3d, dot_o, dot_n, dot_r):
            m.clear_updaters()
        self.play(FadeOut(Group(dot_3d, dot_o, dot_n, dot_r, ray_o, ray_n, ray_r)), run_time=0.35)

        # 1) Top view -> Osculating plane (xy parabola)
        new_vb = _view_badge(r"俯视：密切平面 $xy$（抛物线）", C_GOLD)
        cap = _swap_caption_gl(self, cap, r"沿 $-\mathbf{b}$ 俯视金色密切平面：正交投影正是底部抛物线 $y \approx \frac{\kappa}{2}x^2$！")
        self.play(FadeOut(vbadge), run_time=0.15)
        self.play(FadeIn(new_vb), run_time=0.20)
        self.play(
            self.frame.animate.reorient(0, 6, 0, center=_screen_shifted_center(box_center, 0, 1.02) + DOWN * 0.12, height=7.1),
            run_time=1.6, rate_func=smooth,
        )
        vbadge = new_vb
        self.wait(0.85)

        # 2) Side view -> Normal plane (yz semicubical cusp!)
        new_vb = _view_badge(r"侧视：法平面 $yz$（尖点！）", C_GREEN)
        cap = _swap_caption_gl(self, cap, r"沿 $-\mathbf{t}$ 正对切线看绿色法平面：光滑空间曲线竟折出一个尖锐的半立方抛物线尖点！")
        self.play(FadeOut(vbadge), run_time=0.15)
        self.play(FadeIn(new_vb), run_time=0.20)
        self.play(
            self.frame.animate.reorient(88, 86, 0, center=_screen_shifted_center(box_center, 88, 1.04), height=7.1),
            run_time=1.8, rate_func=smooth,
        )
        vbadge = new_vb
        self.wait(0.95)

        # 3) Front view -> Rectifying plane (xz cubic inflection!)
        new_vb = _view_badge(r"正视：从切平面 $xz$（三次拐点）", C_BLUE_LIGHT)
        cap = _swap_caption_gl(self, cap, r"沿 $+\mathbf{n}$ 看蓝色从切平面：曲线呈三次曲线 $z \approx -\frac{\kappa\tau}{6}x^3$，从下往上穿过原点！")
        self.play(FadeOut(vbadge), run_time=0.15)
        self.play(FadeIn(new_vb), run_time=0.20)
        self.play(
            self.frame.animate.reorient(0, 86, 0, center=_screen_shifted_center(box_center, 0, 1.02), height=7.1),
            run_time=1.7, rate_func=smooth,
        )
        vbadge = new_vb
        self.wait(0.9)

        # 4) Return to hero 3D overview
        new_vb = _view_badge("回到：3D 立体全貌", C_BLUE_LIGHT)
        cap = _swap_caption_gl(self, cap, r"综合三面投影：抛物弯曲、法面尖点与三次穿越，构成了任意空间曲线的局部指纹！")
        self.play(FadeOut(vbadge), run_time=0.15)
        self.play(FadeIn(new_vb), run_time=0.20)
        self.play(
            self.frame.animate.reorient(36, 66, 0, center=_screen_shifted_center(box_center, 36, 1.05), height=7.6),
            run_time=1.45, rate_func=smooth,
        )
        vbadge = new_vb
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, osc_wall, norm_wall, rect_wall, curve_3d, proj_osc, proj_norm, proj_rect, origin_dot, t_arr, n_arr, b_arr)),
            FadeOut(header), FadeOut(card1), FadeOut(card2), FadeOut(vbadge), FadeOut(cap),
            run_time=0.7,
        )


# ===========================================================================
# Act 6: 3D 挠率穿越手性对比 + 三点定割平面收敛到密切平面
# ===========================================================================
class Act6CrossingAndLimitPlaneGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.6, 1.6, 0.5),
            y_range=(-0.4, 1.5, 0.5),
            z_range=(-1.3, 1.3, 0.5),
            width=5.0,
            height=3.6,
            depth=3.7,
        )
        axes.set_color(AXIS_COLOR)
        center_pt = axes.c2p(0.0, 0.35, 0.0)
        self.frame.reorient(28, 71, 0, center=_screen_shifted_center(center_pt, 28, 0.95), height=6.4)

        header = make_header_gl("六、3D 实景：挠率穿越与三点极限平面")
        cap = make_caption_gl(r"Part A：保持 $\kappa = 0.9$，调节挠率 $\tau$ —— 先看 $\tau = 0$，曲线完全贴死在金色密切平面 $z = 0$ 内！")

        kappa = 0.90
        tau_trk = ValueTracker(0.0)
        s_max = 1.44

        def pt_tau(s: float, tau_val: float) -> np.ndarray:
            x = s - (kappa**2 / 6.0) * (s**3)
            y = 0.5 * kappa * (s**2)
            z = -(kappa * tau_val / 6.0) * (s**3)
            return axes.c2p(x, y, z)

        # Left HUD with live DecimalNumbers
        leg_row = VGroup(
            rich_zh_gl(r"青蓝：$s < 0$", font_size=16, color=C_BLUE),
            rich_zh_gl(r"珊瑚红：$s > 0$", font_size=16, color=C_RED),
        ).arrange(RIGHT, buff=0.28)
        f_inner = VGroup(
            zh_gl("密切平面穿越检验：", font_size=19, color=C_GOLD, weight="BOLD"),
            tex_gl(r"z(s) = -\frac{\kappa\tau}{6}\,s^3", font_size=26, color=C_PURPLE),
            leg_row,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        card1 = make_card_gl(f_inner, border_color=C_PURPLE, pad_x=0.25, pad_y=0.15)
        card1.to_corner(UL, buff=0.30)
        card1.fix_in_frame()

        t_pre = tex_gl(r"\tau =", font_size=25, color=C_GOLD)
        t_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=26, color=C_GOLD)
        t_row = VGroup(t_pre, t_num).arrange(RIGHT, buff=0.10)

        cz_pre = tex_gl(r"-\tfrac{\kappa\tau}{6} =", font_size=23, color=C_PURPLE)
        cz_num = DecimalNumber(0.0, num_decimal_places=2, include_sign=True, font_size=25, color=C_PURPLE)
        cz_row = VGroup(cz_pre, cz_num).arrange(RIGHT, buff=0.10)

        read_inner = VGroup(t_row, cz_row).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        card2 = make_card_gl(read_inner, border_color=C_GOLD, pad_x=0.25, pad_y=0.14)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.16)
        card2.fix_in_frame()

        def _upd_tau(d):
            d.set_value(tau_trk.get_value())
            d.set_color(C_GOLD)
            d.fix_in_frame()

        def _upd_cz(d):
            d.set_value(-kappa * tau_trk.get_value() / 6.0)
            d.set_color(C_PURPLE)
            d.fix_in_frame()

        t_num.add_updater(_upd_tau)
        cz_num.add_updater(_upd_cz)

        # Osculating plane z = 0
        osc_plane = _make_rect_plane(
            axes.c2p(-1.42, -0.25, 0.0),
            axes.c2p(1.42, -0.25, 0.0),
            axes.c2p(1.42, 1.32, 0.0),
            axes.c2p(-1.42, 1.32, 0.0),
            color=C_GOLD, fill_opacity=0.25, stroke_opacity=0.88,
        )

        o_pt = axes.c2p(0.0, 0.0, 0.0)
        o_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(20, 14)).move_to(o_pt)
        o_dot.deactivate_depth_test()
        b_arr = arrow_3d_gl(o_pt, axes.c2p(0.0, 0.0, 1.05), color=C_PURPLE, shaft_radius=0.036, tip_radius=0.09, tip_height=0.22, buff=0.08)
        b_arr.deactivate_depth_test()

        neg_curve = always_redraw(lambda: ParametricCurve(
            lambda s: pt_tau(s, tau_trk.get_value()),
            t_range=(-s_max, 0.0, 0.04), color=C_BLUE, stroke_width=5.4,
        ))
        pos_curve = always_redraw(lambda: ParametricCurve(
            lambda s: pt_tau(s, tau_trk.get_value()),
            t_range=(0.0, s_max, 0.04), color=C_RED, stroke_width=5.4,
        ))

        self.play(
            FadeIn(header), FadeIn(card1), FadeIn(card2), FadeIn(cap),
            ShowCreation(axes), FadeIn(osc_plane), FadeIn(o_dot), FadeIn(b_arr),
            FadeIn(neg_curve), FadeIn(pos_curve),
            run_time=1.1,
        )
        self.wait(0.8)

        # Right-handed tau = -2.1 -> s>0 lifts UP along +b
        cap = _swap_caption_gl(
            self, cap,
            r"右旋 $\tau = -2.1 < 0$：系数 $-\frac{\kappa\tau}{6} > 0$，红支（$s>0$）沿紫色 $+\mathbf{b}$ 向上穿出密切平面！",
        )
        self.play(tau_trk.animate.set_value(-2.1), run_time=1.8, rate_func=smooth)
        self.wait(1.0)

        # Left-handed tau = +2.1 -> s>0 dives DOWN along -b
        cap = _swap_caption_gl(
            self, cap,
            r"左旋 $\tau = +2.1 > 0$：系数 $-\frac{\kappa\tau}{6} < 0$，红支（$s>0$）反向扎入密切平面下方（$-\mathbf{b}$ 侧）！",
        )
        self.play(tau_trk.animate.set_value(2.1), run_time=2.2, rate_func=smooth)
        self.wait(1.0)

        # Transition caption before returning to right-handed tau = -2.1 so text never lags curve!
        cap = _swap_caption_gl(
            self, cap,
            r"回到右旋 $\tau = -2.1$：接下来用曲线上三个相异点来刻画金色密切平面！",
            run_time=0.32,
        )
        # Settle at tau = -2.1 BEFORE clearing HUD updaters so numbers stay synced with the 3D curve!
        self.play(tau_trk.animate.set_value(-2.1), run_time=1.0, rate_func=smooth)
        t_num.clear_updaters()
        cz_num.clear_updaters()

        # Replace dynamic curve with crisp static curve using painter's order:
        # static_neg (z < 0, dimmed through translucent planes) -> osc_plane -> static_pos (z > 0, bright)
        static_neg = ParametricCurve(lambda s: pt_tau(s, -2.1), t_range=(-s_max, 0.0, 0.03), color=C_BLUE, stroke_width=5.0)
        static_neg.deactivate_depth_test()
        static_pos = ParametricCurve(lambda s: pt_tau(s, -2.1), t_range=(0.0, s_max, 0.03), color=C_RED, stroke_width=5.0)
        static_pos.deactivate_depth_test()
        self.remove(neg_curve, pos_curve)
        self.add(static_neg, static_pos)
        self.bring_to_front(osc_plane, static_pos, o_dot, b_arr, header, card1, card2, cap)

        p2_inner = VGroup(
            zh_gl("Part B：三点定面极限", font_size=19, color=C_TEAL, weight="BOLD"),
            rich_zh_gl(r"过 $P_0=\alpha(0)$ 与 $P_1, P_2$ 的", font_size=16, color=WHITE),
            rich_zh_gl(r"青绿割平面在 $s_1, s_2 \to 0$ 时", font_size=16, color=WHITE),
            rich_zh_gl(r"唯一收敛到金色密切平面！", font_size=16, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        card3 = make_card_gl(p2_inner, border_color=C_TEAL, pad_x=0.25, pad_y=0.15)
        card3.to_corner(UL, buff=0.30)
        card3.fix_in_frame()

        h_trk = ValueTracker(1.0)
        h_pre = tex_gl(r"h =", font_size=24, color=C_TEAL)
        h_num = DecimalNumber(1.0, num_decimal_places=2, font_size=25, color=C_TEAL)
        h_row = VGroup(h_pre, h_num).arrange(RIGHT, buff=0.10)
        card4 = make_card_gl(h_row, border_color=C_TEAL, pad_x=0.24, pad_y=0.12)
        card4.next_to(card3, DOWN, aligned_edge=LEFT, buff=0.16)
        card4.fix_in_frame()

        def _upd_h(d):
            d.set_value(h_trk.get_value())
            d.set_color(C_TEAL)
            d.fix_in_frame()

        h_num.add_updater(_upd_h)

        # Use asymmetric pair s1 = -0.80*h, s2 = +1.42*h so secant plane tilts dramatically (~42 deg)
        def _secant_plane(h: float) -> Polygon:
            s1 = -0.80 * h
            s2 = 1.42 * h
            p1 = pt_tau(s1, -2.1)
            p2 = pt_tau(s2, -2.1)
            u = p2 - o_pt
            v = p1 - o_pt
            normal = np.cross(u, v)
            n_norm = float(np.linalg.norm(normal))
            if n_norm < 1e-6:
                normal = np.array([0.0, 0.0, 1.0])
            else:
                normal = normal / n_norm
                if normal[2] < 0:
                    normal = -normal
            # Build stable orthonormal basis (e_u, e_v) lying in the secant plane
            ref_x = np.array([1.0, 0.0, 0.0])
            e_u = ref_x - np.dot(ref_x, normal) * normal
            e_u = e_u / np.linalg.norm(e_u)
            e_v = np.cross(normal, e_u)
            e_v = e_v / np.linalg.norm(e_v)
            cx = 2.05
            cy_min, cy_max = -0.45, 2.05
            # Slight normal offset +0.02 when near zero to show overlap smoothly
            base = o_pt + 0.015 * normal
            return _make_rect_plane(
                base - cx * e_u + cy_min * e_v,
                base + cx * e_u + cy_min * e_v,
                base + cx * e_u + cy_max * e_v,
                base - cx * e_u + cy_max * e_v,
                color=C_TEAL, fill_opacity=0.30, stroke_opacity=0.95,
            )

        sec_plane = always_redraw(lambda: _secant_plane(h_trk.get_value()))
        p1_dot = Sphere(radius=0.095, color=C_TEAL, resolution=(18, 12)).move_to(pt_tau(-0.80, -2.1))
        p2_dot = Sphere(radius=0.095, color=C_TEAL, resolution=(18, 12)).move_to(pt_tau(1.42, -2.1))
        p1_dot.deactivate_depth_test()
        p2_dot.deactivate_depth_test()
        p1_dot.add_updater(lambda m: m.move_to(pt_tau(-0.80 * h_trk.get_value(), -2.1)))
        p2_dot.add_updater(lambda m: m.move_to(pt_tau(1.42 * h_trk.get_value(), -2.1)))

        cap = _swap_caption_gl(
            self, cap,
            r"Part B：在曲线上另取两动点 $P_1 = \alpha(-0.8h)$ 与 $P_2 = \alpha(1.42h)$，三点唯一确定一张青绿割平面！",
        )
        self.play(
            FadeOut(card1), FadeOut(card2),
            FadeIn(card3), FadeIn(card4),
            FadeIn(sec_plane), FadeIn(p1_dot), FadeIn(p2_dot),
            run_time=0.95,
        )
        # Painter's order: static_neg -> osc_plane -> sec_plane -> static_pos -> o_dot/b_arr/dots -> HUD
        self.bring_to_front(osc_plane, sec_plane, static_pos, o_dot, b_arr, p1_dot, p2_dot, header, card3, card4, cap)
        self.wait(0.75)

        cap = _swap_caption_gl(
            self, cap,
            r"令 $h \to 0$：青绿割平面在三维空间中稳稳放平，严丝合缝地贴合到金色密切平面 $z = 0$ 上！",
        )
        self.bring_to_front(osc_plane, sec_plane, static_pos, o_dot, b_arr, p1_dot, p2_dot, header, card3, card4, cap)
        self.play(h_trk.animate.set_value(0.08), run_time=3.2, rate_func=smooth)
        self.wait(1.2)

        for m in (p1_dot, p2_dot, h_num):
            m.clear_updaters()
        self.play(
            FadeOut(Group(axes, osc_plane, sec_plane, static_neg, static_pos, o_dot, b_arr, p1_dot, p2_dot)),
            FadeOut(header), FadeOut(card3), FadeOut(card4), FadeOut(cap),
            run_time=0.7,
        )


# ===========================================================================
# Act 8: 3D 退化反例 — 缺少 τ(0)≠0 或 κ(0)>0 时局部性质如何失效？
# ===========================================================================
class Act8DegenerateCounterexamplesGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.45, 1.45, 0.5),
            y_range=(-1.35, 1.55, 0.5),
            z_range=(-1.65, 1.75, 0.5),
            width=4.8,
            height=4.0,
            depth=3.9,
        )
        axes.set_color(AXIS_COLOR)
        center_pt = axes.c2p(0.0, 0.15, 0.0)
        self.frame.reorient(32, 72, 0, center=_screen_shifted_center(center_pt, 32, 0.96), height=6.6)

        header = make_header_gl("八、关键反例：条件缺失时结论如何失效？")

        osc_plane = _make_rect_plane(
            axes.c2p(-1.35, -1.25, 0.0),
            axes.c2p(1.35, -1.25, 0.0),
            axes.c2p(1.35, 1.45, 0.0),
            axes.c2p(-1.35, 1.45, 0.0),
            color=C_GOLD, fill_opacity=0.24, stroke_opacity=0.86,
        )
        rect_plane = _make_rect_plane(
            axes.c2p(-1.35, 0.0, -1.45),
            axes.c2p(1.35, 0.0, -1.45),
            axes.c2p(1.35, 0.0, 1.55),
            axes.c2p(-1.35, 0.0, 1.55),
            color=C_BLUE_LIGHT, fill_opacity=0.20, stroke_opacity=0.82,
        )

        o_pt = axes.c2p(0.0, 0.0, 0.0)
        o_dot = Sphere(radius=0.095, color=C_GOLD, resolution=(20, 14)).move_to(o_pt)
        o_dot.deactivate_depth_test()

        def _make_hud(badge: str, formula: str, line1: str, line2: str, verdict: str, col: str) -> VGroup:
            b_mob = rich_zh_gl(badge, font_size=18, color=col, weight="BOLD") if "$" in badge else zh_gl(badge, font_size=18, color=col, weight="BOLD")
            v_mob = rich_zh_gl(verdict, font_size=16, color=col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=16, color=col, weight="BOLD")
            inner = VGroup(
                b_mob,
                tex_gl(formula, font_size=24, color=WHITE),
                rich_zh_gl(line1, font_size=16, color=C_MUTED),
                rich_zh_gl(line2, font_size=16, color=C_BLUE_LIGHT),
                v_mob,
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
            _fit_width_gl(inner, 4.15)
            card = make_card_gl(inner, border_color=col, pad_x=0.24, pad_y=0.16)
            card.to_corner(UL, buff=0.30)
            card.fix_in_frame()
            return card

        # --- Counterexample 1: α(t) = (t, t², t⁴), κ(0)=2, τ(0)=0 -> DOES NOT cross z=0! ---
        hud1 = _make_hud(
            r"反例 1：缺 $\tau(0) \neq 0$（偶次反弹）",
            r"\alpha(t) = (t,\; t^2,\; t^4)",
            r"$\kappa(0) = 2 > 0,\;\; \tau(0) = 0$",
            r"密切平面 $z = 0$，但 $z(t) = t^4 \ge 0$",
            "结论：整条曲线停在上方，不穿越！",
            C_GOLD,
        )
        c1_neg = ParametricCurve(lambda t: axes.c2p(t, t**2, t**4), t_range=(-1.12, 0.0, 0.025), color=C_BLUE, stroke_width=5.4)
        c1_pos = ParametricCurve(lambda t: axes.c2p(t, t**2, t**4), t_range=(0.0, 1.12, 0.025), color=C_RED, stroke_width=5.4)
        c1_neg.deactivate_depth_test()
        c1_pos.deactivate_depth_test()

        cap = make_caption_gl(
            r"反例 1：$\alpha(t)=(t, t^2, t^4)$ 在原点 $\tau(0)=0$ —— 它既非平面曲线，又因 $z=t^4 \ge 0$ 绝不穿过密切平面！"
        )
        self.play(
            FadeIn(header), FadeIn(hud1), FadeIn(cap),
            ShowCreation(axes), FadeIn(osc_plane), FadeIn(o_dot),
            ShowCreation(c1_neg), ShowCreation(c1_pos),
            run_time=1.3,
        )
        self.play(self.frame.animate.increment_theta(-28 * np.pi / 180), run_time=1.8, rate_func=smooth)
        self.wait(0.8)

        # --- Counterexample 2: β(t) = (t, t², t⁵), κ(0)=2, τ(0)=0 -> STILL crosses z=0! ---
        hud2 = _make_hud(
            r"对比 2：同样 $\tau(0) = 0$（奇次穿越）",
            r"\beta(t) = (t,\; t^2,\; t^5)",
            r"$\kappa(0) = 2 > 0,\;\; \tau(0) = 0$",
            r"五阶主项 $z(t) = t^5$ 在 $0$ 处变号！",
            r"结论：$\tau(0)\neq 0$ 只是充分非必要条件",
            C_PURPLE,
        )
        c2_neg = ParametricCurve(lambda t: axes.c2p(t, t**2, t**5), t_range=(-1.14, 0.0, 0.025), color=C_BLUE, stroke_width=5.4)
        c2_pos = ParametricCurve(lambda t: axes.c2p(t, t**2, t**5), t_range=(0.0, 1.09, 0.025), color=C_RED, stroke_width=5.4)
        c2_neg.apply_depth_test()
        c2_pos.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"对比 $\beta(t)=(t, t^2, t^5)$：同样满足 $\tau(0)=0$，却因五阶奇次幂照样穿过 $z=0$ —— 退化时须看更高阶导数！",
        )
        self.play(
            FadeOut(hud1), FadeOut(c1_neg), FadeOut(c1_pos),
            FadeIn(hud2), ShowCreation(c2_neg), ShowCreation(c2_pos),
            run_time=1.1,
        )
        # Put diving blue branch behind translucent gold plane, rising red branch cleanly in front
        self.bring_to_front(osc_plane, c2_pos, o_dot, header, hud2, cap)
        self.play(self.frame.animate.increment_theta(36 * np.pi / 180), run_time=1.8, rate_func=smooth)
        self.wait(0.8)

        # --- Counterexample 3: σ(t) = (t, t³, t⁴), κ(0)=0 -> Crosses rectifying plane y=0! ---
        hud3 = _make_hud(
            r"反例 3：缺 $\kappa(0) > 0$（拐点退化）",
            r"\sigma(t) = (t,\; t^3,\; t^4)",
            r"$\sigma''(0)=\mathbf{0} \Rightarrow \kappa(0) = 0$",
            r"主法向 $\mathbf{n}(0)$ 无定义；$y = t^3$ 变号",
            r"结论：穿过蓝色从切平面 $y = 0$！",
            C_RED,
        )
        c3_neg = ParametricCurve(lambda t: axes.c2p(t, t**3, t**4), t_range=(-1.08, 0.0, 0.025), color=C_BLUE, stroke_width=5.4)
        c3_pos = ParametricCurve(lambda t: axes.c2p(t, t**3, t**4), t_range=(0.0, 1.08, 0.025), color=C_RED, stroke_width=5.4)
        c3_neg.deactivate_depth_test()
        c3_pos.deactivate_depth_test()

        cap = _swap_caption_gl(
            self, cap,
            r"反例 3：$\sigma(t)=(t, t^3, t^4)$ 在原点 $\kappa(0)=0$，Frenet 标架失效，$y=t^3$ 从前往后直接穿过蓝色从切平面！",
        )
        self.play(
            FadeOut(hud2), FadeOut(c2_neg), FadeOut(c2_pos),
            FadeIn(hud3), FadeIn(rect_plane),
            ShowCreation(c3_neg), ShowCreation(c3_pos),
            self.frame.animate.reorient(52, 62, 0, center=_screen_shifted_center(center_pt, 52, 0.96), height=6.6),
            run_time=1.5, rate_func=smooth,
        )
        # Painter's order (entire curve has z = t^4 >= 0 above osc_plane):
        # osc_plane -> c3_pos (behind y=0 rect_plane) -> rect_plane -> c3_neg (in front of y=0) -> o_dot -> HUD
        self.bring_to_front(osc_plane, c3_pos, rect_plane, c3_neg, o_dot, header, hud3, cap)
        self.play(self.frame.animate.increment_theta(-28 * np.pi / 180), run_time=1.8, rate_func=smooth)
        self.wait(0.95)

        self.play(
            FadeOut(Group(axes, osc_plane, rect_plane, c3_neg, c3_pos, o_dot)),
            FadeOut(header), FadeOut(hud3), FadeOut(cap),
            run_time=0.7,
        )
