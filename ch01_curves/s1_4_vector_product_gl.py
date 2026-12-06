"""
do Carmo《曲线与曲面的微分几何》 §1-4 R^3 中的向量积 — ManimGL OpenGL GPU 3D 幕
- Act3Cross3DGL:       3D 平行四边形面积 + 夹角动态扫过 + 退化共线 + 交换反对称翻转
- Act5TripleProduct3DGL: 3D 半透明平行六面体有向体积 + 正定向/共面退化/负定向实时切换
- Act7FrenetBridgeGL:  3D 空间螺旋线上的右手移动标架 {t, n, b = t ∧ n} 与密切平面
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
    LEFT,
    Line,
    ORIGIN,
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
    ValueTracker,
    WHITE,
    always_redraw,
    linear,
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
    tex_gl,
    zh_gl,
)


def _quad_face(p0, p1, p2, p3, *, color: str, fill_opacity: float = 0.24, stroke_opacity: float = 0.55) -> Polygon:
    poly = Polygon(
        p0,
        p1,
        p2,
        p3,
        fill_color=color,
        fill_opacity=fill_opacity,
        stroke_color=color,
        stroke_width=1.4,
        stroke_opacity=stroke_opacity,
    )
    poly.apply_depth_test()
    return poly


def _parallelepiped(origin, u, v, w, *, color: str, fill_opacity: float = 0.11) -> VGroup:
    p000 = origin
    p100 = origin + u
    p010 = origin + v
    p110 = origin + u + v
    p001 = origin + w
    p101 = origin + u + w
    p011 = origin + v + w
    p111 = origin + u + v + w
    faces = VGroup(
        _quad_face(p000, p100, p110, p010, color=color, fill_opacity=fill_opacity + 0.04, stroke_opacity=0.0),
        _quad_face(p001, p101, p111, p011, color=color, fill_opacity=fill_opacity, stroke_opacity=0.0),
        _quad_face(p000, p100, p101, p001, color=color, fill_opacity=fill_opacity, stroke_opacity=0.0),
        _quad_face(p010, p110, p111, p011, color=color, fill_opacity=fill_opacity, stroke_opacity=0.0),
        _quad_face(p000, p010, p011, p001, color=color, fill_opacity=fill_opacity, stroke_opacity=0.0),
        _quad_face(p100, p110, p111, p101, color=color, fill_opacity=fill_opacity, stroke_opacity=0.0),
    )
    edge_pairs = [
        (p000, p100), (p100, p110), (p110, p010), (p010, p000),
        (p001, p101), (p101, p111), (p111, p011), (p011, p001),
        (p000, p001), (p100, p101), (p110, p111), (p010, p011),
    ]
    edges = VGroup(
        *[Line(a, b, color=color, stroke_width=1.6, stroke_opacity=0.65) for a, b in edge_pairs]
    )
    return VGroup(faces, edges)


# ===========================================================================
# Act 3: 3D 叉积几何意义 — 平行四边形面积、夹角变化与反对称翻转
# ===========================================================================
class Act3Cross3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.2, 3.2, 1.0),
            y_range=(-3.2, 3.2, 1.0),
            z_range=(-2.8, 3.2, 1.0),
            width=6.0,
            height=6.0,
            depth=5.4,
        ).shift(RIGHT * 1.05 + DOWN * 0.15)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-36, 65, 0, center=axes.get_center() + LEFT * 0.65, height=7.6)

        x_lbl = tex_gl("x", font_size=26, color=C_MUTED).move_to(axes.c2p(3.45, 0, 0)).rotate(65 * np.pi / 180, axis=RIGHT)
        y_lbl = tex_gl("y", font_size=26, color=C_MUTED).move_to(axes.c2p(0, 3.45, 0)).rotate(65 * np.pi / 180, axis=RIGHT)
        z_lbl = tex_gl("z", font_size=28, color=C_BLUE_LIGHT).move_to(axes.c2p(0, 0, 3.45)).rotate(65 * np.pi / 180, axis=RIGHT)

        header = make_header_gl("三、3D 几何直觉：面积、法向与反对称")
        cap = make_caption_gl(r"在三维空间中观察 $u \wedge v$：蓝色 $u$ 与绿色 $v$ 张成平行四边形，红色向量垂直向上")

        # Left HUD cards
        title_card_inner = VGroup(
            tex_gl(r"\|u\| = 2,\quad \|v\| = 2", font_size=25, color=C_BLUE_LIGHT),
            tex_gl(r"\|u \wedge v\| = \|u\|\|v\|\sin\theta", font_size=25, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(title_card_inner, border_color=C_BLUE, pad_x=0.26, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        # Live angle & area readouts (fast DecimalNumber, zero TeX recompiles!)
        theta_trk = ValueTracker(60.0)  # degrees
        sign_trk = ValueTracker(1.0)    # +1 for u x v, -1 for v x u

        ang_pre = tex_gl(r"\theta =", font_size=26, color=C_GOLD)
        ang_num = DecimalNumber(60.0, num_decimal_places=0, font_size=28, color=C_GOLD)
        ang_deg = tex_gl(r"^\circ", font_size=24, color=C_GOLD)
        ang_num.add_updater(lambda d: d.set_value(theta_trk.get_value()))
        ang_row = VGroup(ang_pre, ang_num, ang_deg).arrange(RIGHT, buff=0.08)
        ang_deg.add_updater(lambda m: m.next_to(ang_num, RIGHT, buff=0.04).shift(UP * 0.07))

        area_pre = tex_gl(r"\|u \wedge v\| =", font_size=25, color=C_RED)
        area_num = DecimalNumber(3.46, num_decimal_places=2, font_size=28, color=C_RED)
        area_num.add_updater(lambda d: d.set_value(abs(4.0 * np.sin(np.radians(theta_trk.get_value())))))
        area_row = VGroup(area_pre, area_num).arrange(RIGHT, buff=0.1)

        live_inner = VGroup(ang_row, area_row).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        card2 = make_card_gl(live_inner, border_color=C_RED, pad_x=0.26, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.18)
        card2.fix_in_frame()
        # Keep dynamic DecimalNumbers pinned in frame too
        ang_num.fix_in_frame()
        ang_deg.fix_in_frame()
        area_num.fix_in_frame()

        # Legend for colors
        leg_inner = VGroup(
            VGroup(tex_gl("u", font_size=24, color=C_BLUE), zh_gl("蓝色向量", font_size=19, color=C_BLUE_LIGHT)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl("v", font_size=24, color=C_GREEN), zh_gl("绿色向量", font_size=19, color=C_GREEN)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl(r"u\wedge v", font_size=24, color=C_RED), zh_gl("红色法向(上)", font_size=19, color=C_RED)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl(r"v\wedge u", font_size=24, color=C_PURPLE), zh_gl("紫色反向(下)", font_size=19, color=C_PURPLE)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        card3 = make_card_gl(leg_inner, border_color=C_MUTED, pad_x=0.24, pad_y=0.14)
        card3.next_to(card2, DOWN, aligned_edge=LEFT, buff=0.18)
        card3.fix_in_frame()

        # Vector endpoints in axes coords: u = (2, 0, 0), v = (2 cos th, 2 sin th, 0)
        o_pt = axes.c2p(0, 0, 0)
        u_end = axes.c2p(2.0, 0.0, 0.0)
        u_arrow = arrow_3d_gl(o_pt, u_end, color=C_BLUE, shaft_radius=0.042, tip_radius=0.105, tip_height=0.28, buff=0.0)
        u_arrow.deactivate_depth_test()

        def v_end():
            rad = np.radians(theta_trk.get_value())
            return axes.c2p(2.0 * np.cos(rad), 2.0 * np.sin(rad), 0.0)

        def make_v_arrow():
            a = arrow_3d_gl(o_pt, v_end(), color=C_GREEN, shaft_radius=0.042, tip_radius=0.105, tip_height=0.28, buff=0.0)
            a.deactivate_depth_test()
            return a

        v_arrow = always_redraw(make_v_arrow)
        para_mesh = always_redraw(
            lambda: _quad_face(
                o_pt,
                u_end,
                u_end + (v_end() - o_pt),
                v_end(),
                color=C_TEAL,
                fill_opacity=0.22,
                stroke_opacity=0.75,
            )
        )

        def make_cross_arrow():
            rad = np.radians(theta_trk.get_value())
            sgn = sign_trk.get_value()
            # Visual z height scaled cleanly by 0.68 so 4.0 -> 2.72 fits well inside axes
            z_h = sgn * 0.68 * 4.0 * np.sin(rad)
            col = C_RED if sgn >= 0 else C_PURPLE
            op = float(np.clip((abs(z_h) - 0.04) / 0.20, 0.0, 1.0))
            a = arrow_3d_gl(
                o_pt,
                axes.c2p(0.0, 0.0, z_h),
                color=col,
                shaft_radius=0.045,
                tip_radius=0.11,
                tip_height=0.30,
                buff=0.0,
                opacity=op,
            )
            a.deactivate_depth_test()
            return a

        cross_arrow = always_redraw(make_cross_arrow)
        origin_dot = Sphere(radius=0.09, color=C_GOLD, resolution=(16, 12)).move_to(o_pt)
        origin_dot.deactivate_depth_test()

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(card2),
            FadeIn(card3),
            FadeIn(cap),
            ShowCreation(axes),
            FadeIn(x_lbl),
            FadeIn(y_lbl),
            FadeIn(z_lbl),
            run_time=1.2,
        )
        self.add(para_mesh, u_arrow, v_arrow, cross_arrow, origin_dot)
        self.wait(1.0)

        # Sweep theta to 90 degrees (maximum!)
        new_cap = make_caption_gl(r"当夹角 $\theta = 90^\circ$ 时，平行四边形变成矩形，面积与红色向量长度同时达到最大 $4.00$！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(theta_trk.animate.set_value(90.0), self.frame.animate.increment_theta(22 * np.pi / 180), run_time=1.8, rate_func=smooth)
        self.wait(0.8)

        # Sweep theta down to 0 degrees (degenerate collinear case!)
        new_cap = make_caption_gl(r"退化情形：当 $\theta \to 0^\circ$（$u$ 与 $v$ 共线），平行四边形压扁消失，$u \wedge v$ 归零！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(theta_trk.animate.set_value(0.0), run_time=2.2, rate_func=smooth)
        self.wait(0.9)

        # Return to 60 degrees (our numerical example 2*sqrt(3) ≈ 3.46)
        new_cap = make_caption_gl(r"回到 $\theta = 60^\circ$ 的数值例：长度恰好是 $2\sqrt{3} \approx 3.46$，现在交换 $u$ 和 $v$ 的顺序……")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(theta_trk.animate.set_value(60.0), run_time=1.5, rate_func=smooth)
        self.wait(0.6)

        # Flip sign: u x v -> v x u (shoots straight DOWN in purple!)
        new_cap = make_caption_gl(r"反对称性：$v \wedge u = -(u \wedge v)$！右手系翻转为朝下，方向严格相反、长度不变")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(
            sign_trk.animate.set_value(-1.0),
            self.frame.animate.increment_theta(35 * np.pi / 180),
            run_time=2.0,
            rate_func=smooth,
        )
        self.wait(1.3)

        self.play(
            FadeOut(Group(axes, x_lbl, y_lbl, z_lbl, para_mesh, u_arrow, v_arrow, cross_arrow, origin_dot)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(card3),
            FadeOut(cap),
            run_time=0.8,
        )


# ===========================================================================
# Act 5: 混合积与三维有向体积 (Scalar Triple Product & Parallelepiped Volume)
# ===========================================================================
class Act5TripleProduct3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.0, 3.0, 1.0),
            y_range=(-3.0, 3.0, 1.0),
            z_range=(-2.8, 3.0, 1.0),
            width=5.8,
            height=5.8,
            depth=5.4,
        ).shift(RIGHT * 1.1 + DOWN * 0.1)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-38, 66, 0, center=axes.get_center() + LEFT * 0.65, height=7.6)

        x_lbl = tex_gl("x", font_size=26, color=C_MUTED).move_to(axes.c2p(3.25, 0, 0)).rotate(66 * np.pi / 180, axis=RIGHT)
        y_lbl = tex_gl("y", font_size=26, color=C_MUTED).move_to(axes.c2p(0, 3.25, 0)).rotate(66 * np.pi / 180, axis=RIGHT)
        z_lbl = tex_gl("z", font_size=28, color=C_BLUE_LIGHT).move_to(axes.c2p(0, 0, 3.25)).rotate(66 * np.pi / 180, axis=RIGHT)

        header = make_header_gl("五、混合积与三维有向体积")
        cap = make_caption_gl(r"再引入第三个向量 $w$：混合积 $\det(u, v, w) = \langle u \wedge v, w \rangle$ 就是平行六面体的有向体积！")

        # Left derivation & live signed volume HUD
        eq_inner = VGroup(
            tex_gl(r"\det(u, v, w) = \langle u\wedge v,\, w\rangle", font_size=25, color=C_BLUE_LIGHT),
            tex_gl(r"= \|u\wedge v\|\cdot (\|w\|\cos\varphi)", font_size=24, color=C_GOLD),
            zh_gl("= 底面积 × 有向高", font_size=21, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card1 = make_card_gl(eq_inner, border_color=C_BLUE, pad_x=0.26, pad_y=0.16)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        # Fixed base u=(2,0,0), v=(0.5, 1.8, 0) -> base area = 3.6
        # Moving w = (0.4, 0.5, wz), wz sweeps +2.0 -> 0.0 -> -1.8!
        wz_trk = ValueTracker(2.0)

        vol_pre = tex_gl(r"\det(u, v, w) =", font_size=25, color=C_GREEN)
        vol_num = DecimalNumber(7.20, num_decimal_places=2, include_sign=True, font_size=28, color=C_GREEN)
        vol_num.add_updater(
            lambda d: d.set_value(3.6 * wz_trk.get_value()).set_color(
                C_GREEN if wz_trk.get_value() > 0.15 else (C_GOLD if abs(wz_trk.get_value()) <= 0.15 else C_RED)
            )
        )
        vol_row = VGroup(vol_pre, vol_num).arrange(RIGHT, buff=0.1)
        card2 = make_card_gl(vol_row, border_color=C_GREEN, pad_x=0.26, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.18)
        card2.fix_in_frame()
        vol_num.fix_in_frame()

        leg5_inner = VGroup(
            VGroup(tex_gl("u", font_size=23, color=C_BLUE), zh_gl("蓝色底边", font_size=18, color=C_BLUE_LIGHT)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl("v", font_size=23, color=C_GREEN), zh_gl("绿色底边", font_size=18, color=C_GREEN)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl("w", font_size=23, color=C_PURPLE), zh_gl("紫色侧棱", font_size=18, color=C_PURPLE)).arrange(RIGHT, buff=0.12),
            VGroup(tex_gl(r"u\wedge v", font_size=23, color=C_RED), zh_gl("红色底面法向", font_size=18, color=C_RED)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        card3 = make_card_gl(leg5_inner, border_color=C_MUTED, pad_x=0.22, pad_y=0.14)
        card3.next_to(card2, DOWN, aligned_edge=LEFT, buff=0.18)
        card3.fix_in_frame()

        o_pt = axes.c2p(0, 0, 0)
        u_vec = axes.c2p(2.0, 0.0, 0.0) - o_pt
        v_vec = axes.c2p(0.5, 1.8, 0.0) - o_pt

        u_arr = arrow_3d_gl(o_pt, o_pt + u_vec, color=C_BLUE, shaft_radius=0.042, tip_radius=0.105, tip_height=0.26, buff=0.0)
        v_arr = arrow_3d_gl(o_pt, o_pt + v_vec, color=C_GREEN, shaft_radius=0.042, tip_radius=0.105, tip_height=0.26, buff=0.0)
        uv_arr = arrow_3d_gl(o_pt, axes.c2p(0.0, 0.0, 2.3), color=C_RED, shaft_radius=0.036, tip_radius=0.095, tip_height=0.25, buff=0.0)
        for arr in (u_arr, v_arr, uv_arr):
            arr.deactivate_depth_test()

        def w_vec():
            # Tilt w slightly toward front-right so purple w is always clearly visible
            return axes.c2p(0.85, -0.55, wz_trk.get_value()) - o_pt

        def make_w_arr():
            a = arrow_3d_gl(o_pt, o_pt + w_vec(), color=C_PURPLE, shaft_radius=0.046, tip_radius=0.115, tip_height=0.28, buff=0.0)
            a.deactivate_depth_test()
            return a

        w_arr = always_redraw(make_w_arr)
        h_drop = always_redraw(
            lambda: DashedLine(
                o_pt + w_vec(),
                axes.c2p(0.85, -0.55, 0.0),
                color=C_GOLD,
                stroke_width=2.4,
            )
        )
        ppd = always_redraw(
            lambda: _parallelepiped(
                o_pt,
                u_vec,
                v_vec,
                w_vec(),
                color=C_TEAL if wz_trk.get_value() > 0.15 else (C_GOLD if abs(wz_trk.get_value()) <= 0.15 else C_RED),
                fill_opacity=0.11,
            )
        )

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(card2),
            FadeIn(card3),
            FadeIn(cap),
            ShowCreation(axes),
            FadeIn(x_lbl),
            FadeIn(y_lbl),
            FadeIn(z_lbl),
            run_time=1.1,
        )
        self.add(ppd, u_arr, v_arr, uv_arr, w_arr, h_drop)
        self.play(self.frame.animate.increment_theta(26 * np.pi / 180), run_time=2.2, rate_func=smooth)

        # Case 2: Flatten w into the xy-plane (coplanar degeneracy -> volume = 0!)
        new_cap = make_caption_gl(r"退化情形：把紫色向量 $w$ 压进 $u, v$ 所在平面，六面体压扁，$\det(u, v, w) = 0$（三向量共面！）")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(wz_trk.animate.set_value(0.0), run_time=2.2, rate_func=smooth)
        self.wait(1.0)

        # Case 3: Push w below the xy-plane (negative volume -> left-handed orientation!)
        new_cap = make_caption_gl(r"穿到底面下方：有向高变负，$\det(u, v, w) < 0$——此时 $\{u, v, w\}$ 变成负定向（左手系）！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap
        self.play(
            wz_trk.animate.set_value(-1.8),
            self.frame.animate.increment_theta(36 * np.pi / 180),
            run_time=2.5,
            rate_func=smooth,
        )
        self.wait(1.2)

        self.play(
            FadeOut(Group(axes, x_lbl, y_lbl, z_lbl, ppd, u_arr, v_arr, uv_arr, w_arr, h_drop)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(card3),
            FadeOut(cap),
            run_time=0.8,
        )


# ===========================================================================
# Act 7: 微分几何实战 — 用叉积搭出三维曲线的 Frenet 活动标架 {t, n, b}
# ===========================================================================
class Act7FrenetBridgeGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-3.2, 3.2, 1.0),
            y_range=(-3.2, 3.2, 1.0),
            z_range=(-2.7, 2.7, 1.0),
            width=5.8,
            height=5.8,
            depth=4.9,
        ).shift(RIGHT * 1.15 + UP * 0.05)
        axes.set_color(AXIS_COLOR)

        self.frame.reorient(-36, 66, 0, center=axes.get_center() + LEFT * 0.65, height=7.6)

        header = make_header_gl("七、微分几何实战：构造三维活动标架")
        cap = make_caption_gl("为什么微分几何非学叉积不可？看它如何在空间曲线上瞬间搭出右手正交标架！")

        # Left formula cards explaining t, n, b = t ∧ n
        f_inner = VGroup(
            zh_gl("沿单位速率曲线构造活动标架：", font_size=20, color=C_GOLD, weight="BOLD"),
            VGroup(tex_gl(r"\mathbf{t}(s) = \alpha'(s)", font_size=24, color=C_RED), zh_gl("单位切向量", font_size=18, color=C_RED)).arrange(RIGHT, buff=0.14),
            VGroup(tex_gl(r"\mathbf{n}(s) = \alpha''(s)/\kappa", font_size=24, color=C_GREEN), zh_gl("主法向量", font_size=18, color=C_GREEN)).arrange(RIGHT, buff=0.14),
            VGroup(tex_gl(r"\mathbf{b}(s) = \mathbf{t}(s)\wedge\mathbf{n}(s)", font_size=24, color=C_PURPLE), zh_gl("副法向量", font_size=18, color=C_PURPLE)).arrange(RIGHT, buff=0.14),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        card1 = make_card_gl(f_inner, border_color=C_PURPLE, pad_x=0.26, pad_y=0.18)
        card1.to_corner(UL, buff=0.32)
        card1.fix_in_frame()

        d_inner = VGroup(
            zh_gl("用叉积求导法则（下一节核心）：", font_size=19, color=C_BLUE_LIGHT, weight="BOLD"),
            tex_gl(r"\mathbf{b}' = \mathbf{t}'\wedge\mathbf{n} + \mathbf{t}\wedge\mathbf{n}' = \mathbf{t}\wedge\mathbf{n}'", font_size=22, color=WHITE),
            tex_gl(r"\Longrightarrow\;\mathbf{b}'(s) = \tau(s)\,\mathbf{n}(s)", font_size=24, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        card2 = make_card_gl(d_inner, border_color=C_GOLD, pad_x=0.26, pad_y=0.16)
        card2.next_to(card1, DOWN, aligned_edge=LEFT, buff=0.2)
        card2.fix_in_frame()

        # Helix parameters
        a = 1.65
        b = 0.30
        c = float(np.hypot(a, b))
        s_min, s_max = -10.0, 10.0

        def helix_p(s: float) -> np.ndarray:
            t = s / c
            return axes.c2p(a * np.cos(t), a * np.sin(t), b * t)

        def frame_vecs(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = s / c
            # Unit vectors in data coordinates, converted to scene offsets
            o = axes.c2p(0, 0, 0)
            T = axes.c2p(-(a / c) * np.sin(t), (a / c) * np.cos(t), b / c) - o
            N = axes.c2p(-np.cos(t), -np.sin(t), 0.0) - o
            B = axes.c2p((b / c) * np.sin(t), -(b / c) * np.cos(t), a / c) - o
            # Normalize in scene space for uniform visual length
            L = 1.48
            T = L * T / np.linalg.norm(T)
            N = L * N / np.linalg.norm(N)
            B = L * B / np.linalg.norm(B)
            return T, N, B

        cylinder = ParametricSurface(
            lambda u, v: axes.c2p(a * np.cos(u), a * np.sin(u), v),
            u_range=(0, 2 * np.pi),
            v_range=(b * (s_min / c), b * (s_max / c)),
            resolution=(56, 20),
            color=C_TEAL,
            opacity=0.09,
            shading=(0.35, 0.25, 0.55),
        )
        cyl_mesh = SurfaceMesh(cylinder, resolution=(16, 6), stroke_width=0.65, stroke_color=C_TEAL, stroke_opacity=0.16)
        helix_curve = ParametricCurve(helix_p, t_range=(s_min, s_max, 0.05), color=C_BLUE, stroke_width=4.8)

        self.play(
            FadeIn(header),
            FadeIn(card1),
            FadeIn(cap),
            ShowCreation(axes),
            FadeIn(cylinder),
            ShowCreation(cyl_mesh),
            ShowCreation(helix_curve),
            run_time=1.4,
        )

        s_trk = ValueTracker(-8.0)
        p3d = Sphere(radius=0.14, color=C_GOLD, resolution=(24, 16), shading=(0.2, 0.2, 0.3))
        p3d.deactivate_depth_test()
        p3d.add_updater(lambda m: m.move_to(helix_p(s_trk.get_value())))

        def make_frenet_triad():
            p0 = helix_p(s_trk.get_value())
            T, N, B = frame_vecs(s_trk.get_value())
            # Compact osculating plane slightly offset below along -B so T and N stand cleanly above & beyond it!
            p_plane = p0 - 0.06 * B
            osc = _quad_face(
                p_plane - 0.32 * T - 0.16 * N,
                p_plane + 0.62 * T - 0.16 * N,
                p_plane + 0.62 * T + 0.62 * N,
                p_plane - 0.32 * T + 0.62 * N,
                color=C_GOLD,
                fill_opacity=0.16,
                stroke_opacity=0.55,
            )
            t_arr = arrow_3d_gl(p0, p0 + T, color=C_RED, shaft_radius=0.040, tip_radius=0.10, tip_height=0.26, buff=0.13)
            n_arr = arrow_3d_gl(p0, p0 + N, color=C_GREEN, shaft_radius=0.040, tip_radius=0.10, tip_height=0.26, buff=0.13)
            b_arr = arrow_3d_gl(p0, p0 + B, color=C_PURPLE, shaft_radius=0.042, tip_radius=0.105, tip_height=0.27, buff=0.13)
            for arr in (t_arr, n_arr, b_arr):
                arr.deactivate_depth_test()
            return Group(osc, t_arr, n_arr, b_arr)

        triad = always_redraw(make_frenet_triad)
        self.add(p3d, triad)

        new_cap = make_caption_gl(r"红色切向 $\mathbf{t}$ 与绿色主法向 $\mathbf{n}$ 张成金色密切平面，紫色副法向 $\mathbf{b} = \mathbf{t} \wedge \mathbf{n}$ 垂直于它随曲线翻飞！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(new_cap), run_time=0.25)
        cap = new_cap

        self.play(
            s_trk.animate.set_value(0.5),
            self.frame.animate.increment_theta(38 * np.pi / 180),
            run_time=3.8,
            rate_func=linear,
        )

        new_cap = make_caption_gl(r"对 $\mathbf{b} = \mathbf{t} \wedge \mathbf{n}$ 用叉积求导法则，立刻就能刻画密切平面扭转的快慢——这就是下节的「挠率 $\tau$」！")
        self.play(FadeOut(cap), run_time=0.2)
        self.play(FadeIn(card2), FadeIn(new_cap), run_time=0.45)
        cap = new_cap

        self.play(
            s_trk.animate.set_value(8.2),
            self.frame.animate.increment_theta(46 * np.pi / 180),
            run_time=4.0,
            rate_func=linear,
        )
        self.wait(0.8)

        self.play(
            FadeOut(Group(axes, cylinder, cyl_mesh, helix_curve, p3d, triad)),
            FadeOut(header),
            FadeOut(card1),
            FadeOut(card2),
            FadeOut(cap),
            run_time=0.8,
        )
