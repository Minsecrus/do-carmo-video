r"""
do Carmo《曲线与曲面的微分几何》 §2-5 第一基本形式与面积 — ManimGL OpenGL GPU 3D 幕（共 4 幕）
- Act3PatchDistortion3DGL:     弯曲曲面上微元平行四边形实时游走 + E, F, G 与 √(EG-F²) 实时跳动读数
- Act5HelicoidAndCyl3DGL:      平面精确等距卷成圆柱（E=1,F=0,G=1 恒定）+ 正螺面螺旋线与直母线处处 90° 正交
- Act9Loxodrome3DGL:           球面等角航线 β=72° 动态盘旋缠绕两极 + 恒定航向角与有限总弧长实时读数
- Act12TorusAndArchZone3DGL:   阿基米德「帽子箱」球带 vs 圆柱带实时等面积扫掠 + 环面内外圈微元带抵消演示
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


def _swap_caption_gl(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.34) -> VGroup:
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


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 0.92) -> np.ndarray:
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
    _fit_w_gl(inner, 4.12)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.14)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.088) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


# ===========================================================================
# Act 3: 弯曲曲面上微元平行四边形实时畸变 + E, F, G 实时跳动读数
# ===========================================================================
class Act3PatchDistortion3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-1.6, 1.6, 0.8),
            y_range=(-1.6, 1.6, 0.8),
            z_range=(-1.4, 1.4, 0.7),
            width=4.4,
            height=4.4,
            depth=3.4,
        )
        axes.set_color(AXIS_COLOR)
        ctr = axes.c2p(0.0, 0.0, -0.15)
        self.frame.reorient(32, 58, 0, center=_screen_shifted_center(ctr, 32, 1.05), height=7.0)

        header = make_header_gl(r"三、3D 实景：$E, F, G$ 如何实时刻画微元畸变")
        hud = _make_hud(
            r"心算友好曲面：双曲抛物面",
            r"z = u v \;\;(z_u = v,\; z_v = u)",
            r"$E=1+v^2$（蓝箭 $|\mathbf{x}_u|^2$），$F=uv$",
            r"$G=1+u^2$（绿箭 $|\mathbf{x}_v|^2$）",
            r"金面面积 $= \sqrt{EG - F^2} = \sqrt{1+u^2+v^2}$",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GREEN,
            verdict_color=C_GOLD,
        )

        def surf_z(u: float, v: float) -> float:
            return float(u * v)

        def math_efg(u: float, v: float) -> tuple[float, float, float, float]:
            zu = v
            zv = u
            E = 1.0 + zu * zu
            F = zu * zv
            G = 1.0 + zv * zv
            area = float(np.sqrt(E * G - F * F))
            return float(E), float(F), float(G), area

        surf = ParametricSurface(
            lambda u, v: axes.c2p(u, v, surf_z(u, v)),
            u_range=(-1.18, 1.18), v_range=(-1.18, 1.18),
            resolution=(30, 30), color=C_BLUE, opacity=0.34,
        )
        surf.deactivate_depth_test()
        grid = Group()
        for k in np.linspace(-1.15, 1.15, 7):
            grid.add(ParametricCurve(lambda u, v0=k: axes.c2p(u, v0, surf_z(u, v0)), t_range=(-1.18, 1.18, 0.10), color=C_BLUE_LIGHT, stroke_width=1.05, stroke_opacity=0.40))
            grid.add(ParametricCurve(lambda v, u0=k: axes.c2p(u0, v, surf_z(u0, v)), t_range=(-1.18, 1.18, 0.10), color=C_GREEN, stroke_width=1.05, stroke_opacity=0.36))

        s_trk = ValueTracker(0.0)

        def cur_uv() -> tuple[float, float]:
            s = s_trk.get_value()
            return float(1.00 * np.cos(s)), float(0.80 * np.sin(s))

        eps = 1e-4

        def _build_rig() -> Group:
            u, v = cur_uv()
            p0 = axes.c2p(u, v, surf_z(u, v))
            xu = (axes.c2p(u + eps, v, surf_z(u + eps, v)) - axes.c2p(u - eps, v, surf_z(u - eps, v))) / (2 * eps)
            xv = (axes.c2p(u, v + eps, surf_z(u, v + eps)) - axes.c2p(u, v - eps, surf_z(u, v - eps))) / (2 * eps)
            du_v = 0.56 * xu
            dv_v = 0.56 * xv
            pg = Polygon(p0, p0 + du_v, p0 + du_v + dv_v, p0 + dv_v,
                         color=C_GOLD, fill_color=C_GOLD, fill_opacity=0.42, stroke_width=2.6)
            au = arrow_3d_gl(p0, p0 + 0.72 * xu, color=C_BLUE_LIGHT, shaft_radius=0.032, tip_radius=0.080, tip_height=0.21, buff=0.06)
            av = arrow_3d_gl(p0, p0 + 0.72 * xv, color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.21, buff=0.06)
            grp = Group(pg, au, av)
            grp.deactivate_depth_test()
            return grp

        rig_init = _build_rig()
        rig_dyn = always_redraw(_build_rig)
        u0, v0 = cur_uv()
        p_dot = _make_dot_gl(axes.c2p(u0, v0, surf_z(u0, v0)), C_GOLD, 0.092)
        p_dot.add_updater(lambda m: m.move_to(axes.c2p(*cur_uv(), surf_z(*cur_uv()))))

        # Live (u, v) input + E, F, G, sqrt(EG-F^2) readout card (随时暂停可心算！)
        e0, f0, g0, a0 = math_efg(u0, v0)
        un_m = DecimalNumber(u0, num_decimal_places=2, include_sign=True, font_size=15, color=WHITE)
        vn_m = DecimalNumber(v0, num_decimal_places=2, include_sign=True, font_size=15, color=WHITE)
        uv_com = tex_gl(r",", font_size=15, color=WHITE)
        uv_row = VGroup(
            tex_gl(r"(u,v)=(", font_size=15, color=WHITE),
            un_m,
            uv_com,
            vn_m,
            tex_gl(r")", font_size=15, color=WHITE),
        ).arrange(RIGHT, buff=0.06)
        uv_com.align_to(un_m, DOWN).shift(DOWN * 0.02)
        e_nm = DecimalNumber(e0, num_decimal_places=2, font_size=16, color=C_BLUE_LIGHT)
        f_nm = DecimalNumber(f0, num_decimal_places=2, include_sign=True, font_size=16, color="#E9D5FF")
        g_nm = DecimalNumber(g0, num_decimal_places=2, font_size=16, color=C_GREEN)
        a_nm = DecimalNumber(a0, num_decimal_places=2, font_size=16, color=C_GOLD)
        rc_in = VGroup(
            uv_row,
            VGroup(tex_gl(r"E = 1+v^2 =", font_size=15, color=C_BLUE_LIGHT), e_nm).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"F = u v =", font_size=15, color="#E9D5FF"), f_nm).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"G = 1+u^2 =", font_size=15, color=C_GREEN), g_nm).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"\sqrt{EG-F^2} =", font_size=15, color=C_GOLD), a_nm).arrange(RIGHT, buff=0.07),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.065)
        rc = make_card_gl(rc_in, border_color=C_BLUE, pad_x=0.20, pad_y=0.10)
        rc.next_to(hud, DOWN, buff=0.15, aligned_edge=LEFT)
        rc.fix_in_frame()

        cap = make_caption_gl(r"先在起点 $(u,v)=(1,0)$ 心算：$E=1.00,\;F=0.00,\;G=1+1^2=2.00,\;\sqrt{EG-F^2}=\sqrt{2}\approx 1.41$！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(rc), FadeIn(cap),
            ShowCreation(axes), FadeIn(surf), FadeIn(grid),
            FadeIn(rig_init), FadeIn(p_dot),
            run_time=1.05,
        )
        self.wait(1.6)
        self.remove(rig_init)
        self.add(rig_dyn)
        self.bring_to_front(rig_dyn, p_dot)
        un_m.add_updater(lambda d: (d.set_value(cur_uv()[0]), d.set_color(WHITE), d.fix_in_frame()))
        vn_m.add_updater(lambda d: (d.set_value(cur_uv()[1]), d.set_color(WHITE), d.fix_in_frame()))
        e_nm.add_updater(lambda d: (d.set_value(math_efg(*cur_uv())[0]), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        f_nm.add_updater(lambda d: (d.set_value(math_efg(*cur_uv())[1]), d.set_color("#E9D5FF"), d.fix_in_frame()))
        g_nm.add_updater(lambda d: (d.set_value(math_efg(*cur_uv())[2]), d.set_color(C_GREEN), d.fix_in_frame()))
        a_nm.add_updater(lambda d: (d.set_value(math_efg(*cur_uv())[3]), d.set_color(C_GOLD), d.fix_in_frame()))

        cap = _swap_caption_gl(
            self, cap,
            r"滑动点位观察：$F=uv$ 在四个象限正负切换（夹角锐钝变化），随时暂停都能心算核对每一项！",
        )
        self.play(
            s_trk.animate.set_value(2.0 * np.pi),
            self.frame.animate.reorient(62, 54, 0, center=_screen_shifted_center(ctr, 62, 1.05), height=6.9),
            run_time=6.4,
            rate_func=smooth,
        )
        self.wait(1.2)
        for _m in (rig_dyn, p_dot, un_m, vn_m, e_nm, f_nm, g_nm, a_nm):
            _m.clear_updaters()
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 5: 平面等距卷成圆柱 (E=1,F=0,G=1) + 正螺面 (Helicoid) 处处正交
# ===========================================================================
class Act5HelicoidAndCyl3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # ---- PART A: Exact isometric rolling plane -> cylinder ----
        ctr = np.array([0.0, 0.0, 0.0])
        self.frame.reorient(22, 58, 0, center=_screen_shifted_center(ctr, 22, 0.94), height=6.6)

        header = make_header_gl(r"五、3D 实景：等距卷圆柱与正螺面正交网")
        hud_a = _make_hud(
            r"例 2：平面 $\to$ 圆柱（只弯不拉！）",
            r"$ds^2 = du^2 + dv^2$（恒定不变！）",
            r"蓝线 $u$-曲线：卷曲后弧长不变（$E=1$）",
            r"绿线 $v$-曲线：直母线保长（$G=1$）",
            r"金色方格始终 $90^\circ$ 正交（$F=0$）！",
            C_GREEN,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GREEN,
            verdict_color=C_GOLD,
        )

        # Static locked metric card showing E=1.00, F=0.00, G=1.00 never budge!
        lock_in = VGroup(
            rich_zh_gl(r"金色微元实时度量：", font_size=13.5, color=C_GOLD, weight="BOLD"),
            tex_gl(r"E = 1.00,\quad F = 0.00,\quad G = 1.00", font_size=16.5, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        lock_card = make_card_gl(lock_in, border_color=C_GOLD, pad_x=0.20, pad_y=0.11)
        lock_card.next_to(hud_a, DOWN, buff=0.18, aligned_edge=LEFT)
        lock_card.fix_in_frame()

        k_trk = ValueTracker(0.02)
        r_cyl = 0.96
        u_lim = np.pi * 0.98

        def _cyl_bend(u: float, v: float, k: float) -> np.ndarray:
            rad = r_cyl / k
            ang = k * u
            x = rad * np.sin(ang)
            y = rad * (1.0 - np.cos(ang)) - r_cyl * k
            # Uniform gentle scale only so flat width 2*pi fits frame cleanly while keeping square aspect!
            sc_u = 0.62 + 0.38 * k
            return np.array([x * sc_u, y * sc_u, v * sc_u])

        def _build_cyl() -> Group:
            k = k_trk.get_value()
            sf = ParametricSurface(
                lambda u, v: _cyl_bend(u, v, k),
                u_range=(-u_lim, u_lim), v_range=(-1.15, 1.15),
                resolution=(30, 12), color=C_BLUE, opacity=0.34,
            )
            lines = Group()
            for v0 in np.linspace(-1.15, 1.15, 5):
                lines.add(ParametricCurve(lambda u, vv=v0: _cyl_bend(u, vv, k), t_range=(-u_lim, u_lim, 0.20), color=C_BLUE_LIGHT, stroke_width=1.4, stroke_opacity=0.68))
            for u0 in np.linspace(-u_lim, u_lim, 9):
                lines.add(ParametricCurve(lambda v, uu=u0: _cyl_bend(uu, v, k), t_range=(-1.15, 1.15, 0.24), color=C_GREEN, stroke_width=1.4, stroke_opacity=0.68))
            sq = ParametricSurface(
                lambda u, v: _cyl_bend(u, v, k),
                u_range=(-0.45, 0.45), v_range=(-0.45, 0.45),
                resolution=(8, 8), color=C_GOLD, opacity=0.72,
            )
            grp = Group(sf, lines, sq)
            grp.deactivate_depth_test()
            return grp

        cyl_init = _build_cyl()
        cyl_dyn = always_redraw(_build_cyl)

        cap = make_caption_gl(r"1. 将平坦纸片精确等距卷成圆柱面：金色方格的边长与 $90^\circ$ 直角纹丝不动（$E=1, F=0, G=1$）！")
        self.play(FadeIn(header), FadeIn(hud_a), FadeIn(lock_card), FadeIn(cap), FadeIn(cyl_init), run_time=0.95)
        self.remove(cyl_init)
        self.add(cyl_dyn)
        self.play(
            k_trk.animate.set_value(1.0),
            self.frame.animate.reorient(42, 62, 0, center=_screen_shifted_center(ctr, 42, 0.94), height=6.4),
            run_time=2.5,
            rate_func=smooth,
        )
        cyl_end = _build_cyl()
        self.remove(cyl_dyn)
        self.add(cyl_end)
        self.wait(0.6)
        self.play(FadeOut(hud_a), FadeOut(lock_card), FadeOut(cyl_end), run_time=0.45)

        # ---- PART B: Helicoid x(u,v) = (v cos u, v sin u, a u) ----
        a_hel = 0.50  # clean a² = 0.25 so v=0 -> E=0.25, v=1 -> E=1.25!
        self.frame.reorient(32, 64, 0, center=_screen_shifted_center(ctr, 32, 0.98), height=6.6)
        hud_b = _make_hud(
            r"例 3：正螺面（Helicoid）",
            r"ds^2 = (v^2 + a^2)\,du^2 + dv^2",
            r"红线：螺旋线（$|\mathbf{x}_u|=\sqrt{v^2+a^2}$ 随 $|v|$ 变长！）",
            r"绿线：直母线（$|\mathbf{x}_v|\equiv 1$ 恒定）",
            r"两者处处 $90^\circ$ 正交（$F \equiv 0$）！",
            C_PURPLE,
            line1_color=C_RED,
            line2_color=C_GREEN,
            verdict_color=C_GOLD,
        )

        def hel_xyz(u: float, v: float) -> np.ndarray:
            return np.array([v * np.cos(u), v * np.sin(u), a_hel * u])

        hel_s = ParametricSurface(
            lambda u, v: hel_xyz(u, v),
            u_range=(-1.15 * np.pi, 1.15 * np.pi), v_range=(-1.32, 1.32),
            resolution=(38, 18), color=C_PURPLE, opacity=0.34,
        )
        hel_s.deactivate_depth_test()
        hel_wires = Group()
        # Red helices (u-curves)
        for v0 in (-1.32, -0.72, 0.72, 1.32):
            hel_wires.add(ParametricCurve(lambda u, vv=v0: hel_xyz(u, vv), t_range=(-1.15 * np.pi, 1.15 * np.pi, 0.12), color=C_RED, stroke_width=2.0, stroke_opacity=0.72))
        # Green straight rulings (v-curves)
        for u0 in np.linspace(-1.15 * np.pi, 1.15 * np.pi, 9):
            hel_wires.add(Line(hel_xyz(u0, -1.32), hel_xyz(u0, 1.32), color=C_GREEN, stroke_width=1.6, stroke_opacity=0.65))
        axis_z = Line(np.array([0, 0, -1.65]), np.array([0, 0, 1.65]), color=AXIS_COLOR, stroke_width=1.8)

        # Sliding tangent frame along the ruling u = -0.35 (facing camera!)
        u_fix = -0.35
        v_trk = ValueTracker(0.05)

        def _build_hel_frame() -> Group:
            vv = v_trk.get_value()
            p0 = hel_xyz(u_fix, vv)
            xu = np.array([-vv * np.sin(u_fix), vv * np.cos(u_fix), a_hel])
            xv = np.array([np.cos(u_fix), np.sin(u_fix), 0.0])
            au = arrow_3d_gl(p0, p0 + 0.78 * xu, color=C_RED, shaft_radius=0.034, tip_radius=0.084, tip_height=0.22, buff=0.06)
            av = arrow_3d_gl(p0, p0 + 0.78 * xv, color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.20, buff=0.06)
            # Tiny gold right-angle corner marking F=0 orthogonality!
            eu = 0.22 * xu / np.linalg.norm(xu)
            ev = 0.22 * xv / np.linalg.norm(xv)
            ra = VGroup(Line(p0 + eu, p0 + eu + ev, color=C_GOLD, stroke_width=2.6),
                        Line(p0 + ev, p0 + eu + ev, color=C_GOLD, stroke_width=2.6))
            grp = Group(ra, au, av)
            grp.deactivate_depth_test()
            return grp

        hf_init = _build_hel_frame()
        hf_dyn = always_redraw(_build_hel_frame)
        h_dot = _make_dot_gl(hel_xyz(u_fix, 0.05), C_GOLD, 0.092)
        h_dot.add_updater(lambda m: m.move_to(hel_xyz(u_fix, v_trk.get_value())))

        # Live readout card for v and E = v^2 + a^2 (exact initial value at v=0.05!)
        vn = DecimalNumber(0.05, num_decimal_places=2, font_size=18, color=C_GREEN)
        en = DecimalNumber(0.05**2 + a_hel * a_hel, num_decimal_places=2, font_size=18, color=C_RED)
        hc_in = VGroup(
            rich_zh_gl(r"（取 $a = 0.50,\; a^2 = 0.25$）", font_size=12.5, color=C_MUTED),
            VGroup(tex_gl(r"v =", font_size=18, color=C_GREEN), vn).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"E = v^2 + 0.25 =", font_size=16, color=C_RED), en).arrange(RIGHT, buff=0.08),
            tex_gl(r"F = 0.00,\;\; G = 1.00", font_size=16, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        hc = make_card_gl(hc_in, border_color=C_PURPLE, pad_x=0.22, pad_y=0.12)
        hc.next_to(hud_b, DOWN, buff=0.18, aligned_edge=LEFT)
        hc.fix_in_frame()

        cap = _swap_caption_gl(
            self, cap,
            r"2. 正螺面（螺旋楼梯）：沿绿色直母线向外滑动，红箭 $\mathbf{x}_u$ 越来越长（$E=v^2+a^2$），但始终垂直于绿箭（$F=0$）！",
        )
        self.play(
            FadeIn(hud_b), FadeIn(hc), FadeIn(axis_z),
            FadeIn(hel_s), FadeIn(hel_wires), FadeIn(hf_init), FadeIn(h_dot),
            run_time=1.0,
        )
        self.remove(hf_init)
        self.add(hf_dyn)
        self.bring_to_front(hf_dyn, h_dot)
        vn.add_updater(lambda d: (d.set_value(v_trk.get_value()), d.set_color(C_GREEN), d.fix_in_frame()))
        en.add_updater(lambda d: (d.set_value(v_trk.get_value() ** 2 + a_hel * a_hel), d.set_color(C_RED), d.fix_in_frame()))

        self.play(
            v_trk.animate.set_value(1.00),
            self.frame.animate.reorient(56, 60, 0, center=_screen_shifted_center(ctr, 56, 0.98), height=6.5),
            run_time=2.6,
            rate_func=smooth,
        )
        self.wait(1.1)
        self.play(v_trk.animate.set_value(1.22), run_time=0.8, rate_func=smooth)
        self.wait(0.7)
        for _m in (hf_dyn, h_dot, vn, en):
            _m.clear_updaters()
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 9: 球面等角航线 (Loxodrome, β = 72°) 3D 动态盘旋与有限总弧长
# ===========================================================================
class Act9Loxodrome3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        ctr = np.array([0.0, 0.0, 0.0])
        self.frame.reorient(28, 66, 0, center=_screen_shifted_center(ctr, 28, 1.02), height=6.3)

        header = make_header_gl(r"九、3D 实景：球面等角航线（$\beta = 72^\circ$）")
        hud = _make_hud(
            r"球面等角航线（Loxodrome）",
            r"\varphi(\theta) = -\tan\beta\,\ln\!\left(\tan\frac{\theta}{2}\right)",
            r"金线：以恒定罗盘角 $72^\circ$ 穿行经线",
            r"红箭：正北经线方向 $-\mathbf{x}_\theta$",
            r"绕两极无穷圈，总弧长 $\approx 10.17 < \infty$！",
            C_GOLD,
            line1_color=C_GOLD,
            line2_color=C_RED,
            verdict_color=C_GREEN,
        )

        R = 1.48
        beta = np.deg2rad(72.0)
        tb = float(np.tan(beta))
        cb = float(np.cos(beta))

        sph = ParametricSurface(
            lambda th, ph: np.array([R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)]),
            u_range=(0.003, np.pi - 0.003), v_range=(0, 2 * np.pi),
            resolution=(34, 44), color=C_BLUE, opacity=0.22,
        )
        sph.deactivate_depth_test()
        wires = Group()
        for ph0 in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            wires.add(ParametricCurve(
                lambda th, p=ph0: np.array([R * np.sin(th) * np.cos(p), R * np.sin(th) * np.sin(p), R * np.cos(th)]),
                t_range=(0.02, np.pi - 0.02, 0.12), color=C_BLUE_LIGHT, stroke_width=1.05, stroke_opacity=0.38,
            ))
        eq_c = ParametricCurve(
            lambda ph: np.array([R * np.cos(ph), R * np.sin(ph), 0.0]),
            t_range=(0, 2 * np.pi, 0.10), color=C_TEAL, stroke_width=1.8, stroke_opacity=0.58,
        )
        pole_n = _make_dot_gl(np.array([0, 0, R]), C_BLUE_LIGHT, 0.072)
        pole_s = _make_dot_gl(np.array([0, 0, -R]), C_PURPLE, 0.072)

        def lox_pt(th: float) -> np.ndarray:
            th_c = float(np.clip(th, 0.02, np.pi - 0.02))
            ph = -tb * np.log(np.tan(th_c / 2.0))
            return np.array([R * np.sin(th_c) * np.cos(ph), R * np.sin(th_c) * np.sin(ph), R * np.cos(th_c)])

        th_start = np.pi - 0.07
        th_end = 0.095
        th_trk = ValueTracker(th_start - 0.05)

        def _build_lox() -> Group:
            t_now = float(th_trk.get_value())
            # Always keep valid non-zero interval
            hi = th_start
            lo = min(t_now, th_start - 0.02)
            # Sample uniformly in log-tan so polar spiral coils stay silky smooth!
            y_lo = np.log(np.tan(lo / 2.0))
            y_hi = np.log(np.tan(hi / 2.0))
            step = max(0.06, (y_hi - y_lo) / 140.0)
            cv = ParametricCurve(
                lambda y: lox_pt(2.0 * np.arctan(np.exp(y))),
                t_range=(y_lo, y_hi, step),
                color=C_GOLD, stroke_width=3.8,
            )
            p = lox_pt(lo)
            ph = -tb * np.log(np.tan(lo / 2.0))
            # Unit North meridian vector (-x_theta) and East vector (x_phi / sin theta)
            e_north = np.array([-np.cos(lo) * np.cos(ph), -np.cos(lo) * np.sin(ph), np.sin(lo)])
            e_east = np.array([-np.sin(ph), np.cos(ph), 0.0])
            # Loxodrome moves northward (dtheta < 0) with dphi/dtheta = -tan(beta)/sin(theta) -> eastward!
            t_dir = cb * e_north + np.sin(beta) * e_east
            a_n = arrow_3d_gl(p, p + 0.68 * e_north, color=C_RED, shaft_radius=0.026, tip_radius=0.068, tip_height=0.18, buff=0.06)
            a_t = arrow_3d_gl(p, p + 0.72 * t_dir, color=C_GOLD, shaft_radius=0.028, tip_radius=0.072, tip_height=0.19, buff=0.06)
            grp = Group(cv, a_n, a_t)
            grp.deactivate_depth_test()
            return grp

        lox_init = _build_lox()
        lox_dyn = always_redraw(_build_lox)
        ship = _make_dot_gl(lox_pt(th_start - 0.05), WHITE, 0.082)
        ship.add_updater(lambda m: m.move_to(lox_pt(th_trk.get_value())))

        # Live readout card (explicitly note unit sphere R=1 + live colatitude θ with dynamic superscript °!)
        th_deg_lbl = rich_zh_gl(r"余纬 $\theta =$", font_size=13.5, color=C_BLUE_LIGHT)
        th_deg_n = DecimalNumber(np.rad2deg(th_start - 0.05), num_decimal_places=1, font_size=16, color=C_BLUE_LIGHT)
        th_deg_sym = tex_gl(r"^\circ", font_size=14, color=C_BLUE_LIGHT)
        th_row = VGroup(th_deg_lbl, th_deg_n, th_deg_sym).arrange(RIGHT, buff=0.06)
        th_deg_sym.next_to(th_deg_n, RIGHT, buff=0.025, aligned_edge=UP).shift(UP * 0.02)
        turn_n = DecimalNumber(0.0, num_decimal_places=2, font_size=16, color=C_GOLD)
        arc_n = DecimalNumber(0.0, num_decimal_places=2, font_size=16, color=C_GREEN)
        rc_in = VGroup(
            rich_zh_gl(r"单位球 $R=1$，$\beta = 72.0^\circ$", font_size=13.5, color=C_RED, weight="BOLD"),
            th_row,
            VGroup(rich_zh_gl(r"已绕圈数 $=$", font_size=13.5, color=C_GOLD), turn_n).arrange(RIGHT, buff=0.07),
            VGroup(rich_zh_gl(r"弧长 $s(\theta) =$", font_size=13.5, color=C_GREEN), arc_n).arrange(RIGHT, buff=0.07),
            rich_zh_gl(r"极限 $\pi/\cos 72^\circ \approx 10.17$", font_size=12.5, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.065)
        rc = make_card_gl(rc_in, border_color=C_GOLD, pad_x=0.20, pad_y=0.10)
        rc.next_to(hud, DOWN, buff=0.16, aligned_edge=LEFT)
        rc.fix_in_frame()

        phi_0 = -tb * np.log(np.tan(th_start / 2.0))

        def _turns() -> float:
            ph = -tb * np.log(np.tan(max(0.02, th_trk.get_value()) / 2.0))
            return float(abs(ph - phi_0) / (2.0 * np.pi))

        def _arclen() -> float:
            return float((th_start - th_trk.get_value()) / cb)

        cap = make_caption_gl(r"船只从南极附近出发，始终与红色正北经线保持 $72^\circ$ 夹角向东北航行！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(rc), FadeIn(cap),
            FadeIn(sph), FadeIn(wires), ShowCreation(eq_c), FadeIn(pole_n), FadeIn(pole_s),
            FadeIn(lox_init), FadeIn(ship),
            run_time=1.05,
        )
        self.remove(lox_init)
        self.add(lox_dyn)
        self.bring_to_front(lox_dyn, pole_n, pole_s, ship)
        th_deg_n.add_updater(lambda d: (d.set_value(float(np.rad2deg(th_trk.get_value()))), d.set_color(C_BLUE_LIGHT), d.next_to(th_deg_lbl, RIGHT, buff=0.07), d.fix_in_frame()))
        th_deg_sym.add_updater(lambda m: (m.next_to(th_deg_n, RIGHT, buff=0.025, aligned_edge=UP).shift(UP * 0.02), m.fix_in_frame()))
        turn_n.add_updater(lambda d: (d.set_value(_turns()), d.set_color(C_GOLD), d.fix_in_frame()))
        arc_n.add_updater(lambda d: (d.set_value(_arclen()), d.set_color(C_GREEN), d.fix_in_frame()))

        self.play(
            th_trk.animate.set_value(th_end),
            self.frame.animate.reorient(84, 52, 0, center=_screen_shifted_center(ctr, 84, 1.00), height=6.2),
            run_time=4.8,
            rate_func=smooth,
        )
        lox_final = _build_lox()
        self.remove(lox_dyn)
        self.add(lox_final)
        self.bring_to_front(lox_final, pole_n, pole_s, ship)

        cap = _swap_caption_gl(
            self, cap,
            r"俯瞰北极：等角航线如对数螺线般一圈圈紧缠北极永不停止，但总弧长却稳稳收敛于有限值 $\pi/\cos 72^\circ \approx 10.17$！",
        )
        self.play(
            self.frame.animate.reorient(110, 26, 0, center=_screen_shifted_center(ctr, 110, 0.96), height=6.1),
            run_time=2.1,
            rate_func=smooth,
        )
        self.wait(0.8)
        for _m in (ship, th_deg_n, th_deg_sym, turn_n, arc_n):
            _m.clear_updaters()
        _fade_out_all(self, run_time=0.55)


# ===========================================================================
# Act 12: 阿基米德「帽子箱」球带实时等积扫掠 + 环面面积微元带抵消
# ===========================================================================
class Act12TorusAndArchZone3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        # ---- PART A: Archimedes Hat-Box equal-area spherical zone vs cylinder band ----
        ctr = np.array([0.0, 0.0, 0.0])
        self.frame.reorient(26, 68, 0, center=_screen_shifted_center(ctr, 26, 1.02), height=6.3)

        header = make_header_gl(r"十二、3D 实景：阿基米德球带与环面面积扫掠")
        hud_a = _make_hud(
            r"阿基米德「帽子箱」等积定理",
            r"A_{\mathrm{zone}} = 2\pi R\,(z_2 - z_1) = A_{\mathrm{cyl}}",
            r"金带：球面截出的球带（$R=1$）",
            r"绿带：同高度 $\Delta z=0.50$ 的外切圆柱带",
            r"无论移到哪一纬度，两带面积恒相等！",
            C_GOLD,
            line1_color=C_GOLD,
            line2_color=C_GREEN,
            verdict_color=C_GOLD,
        )

        R = 1.32
        dz = 0.50  # normalized on unit sphere R_math = 1.0
        z1_trk = ValueTracker(-0.25)

        sph = ParametricSurface(
            lambda th, ph: np.array([R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)]),
            u_range=(0.003, np.pi - 0.003), v_range=(0, 2 * np.pi),
            resolution=(30, 40), color=C_BLUE, opacity=0.20,
        )
        sph.deactivate_depth_test()
        cyl = ParametricSurface(
            lambda z, ph: np.array([R * np.cos(ph), R * np.sin(ph), R * z]),
            u_range=(-1.0, 1.0), v_range=(0, 2 * np.pi),
            resolution=(14, 40), color=C_PURPLE, opacity=0.12,
        )
        cyl.deactivate_depth_test()
        c_rims = VGroup(
            ParametricCurve(lambda ph: np.array([R * np.cos(ph), R * np.sin(ph), R]), t_range=(0, 2 * np.pi, 0.10), color=C_PURPLE, stroke_width=2.0, stroke_opacity=0.62),
            ParametricCurve(lambda ph: np.array([R * np.cos(ph), R * np.sin(ph), -R]), t_range=(0, 2 * np.pi, 0.10), color=C_PURPLE, stroke_width=2.0, stroke_opacity=0.62),
        )

        def _build_bands() -> Group:
            z1 = float(z1_trk.get_value())
            z2 = min(0.992, z1 + dz)
            th_hi = float(np.arccos(np.clip(z1, -0.995, 0.995)))
            th_lo = float(np.arccos(np.clip(z2, -0.995, 0.995)))
            # Gold spherical zone
            z_sph = ParametricSurface(
                lambda th, ph: np.array([R * np.sin(th) * np.cos(ph), R * np.sin(th) * np.sin(ph), R * np.cos(th)]),
                u_range=(th_lo, th_hi), v_range=(0, 2 * np.pi),
                resolution=(12, 36), color=C_GOLD, opacity=0.62,
            )
            # Green cylindrical band of identical height dz
            z_cyl = ParametricSurface(
                lambda z, ph: np.array([R * np.cos(ph), R * np.sin(ph), R * z]),
                u_range=(z1, z2), v_range=(0, 2 * np.pi),
                resolution=(8, 36), color=C_GREEN, opacity=0.30,
            )
            r_top_c = ParametricCurve(lambda ph: np.array([R * np.cos(ph), R * np.sin(ph), R * z2]), t_range=(0, 2 * np.pi, 0.12), color=C_GREEN, stroke_width=2.8)
            r_bot_c = ParametricCurve(lambda ph: np.array([R * np.cos(ph), R * np.sin(ph), R * z1]), t_range=(0, 2 * np.pi, 0.12), color=C_GREEN, stroke_width=2.8)
            r_top_s = ParametricCurve(lambda ph: np.array([R * np.sin(th_lo) * np.cos(ph), R * np.sin(th_lo) * np.sin(ph), R * z2]), t_range=(0, 2 * np.pi, 0.12), color=C_GOLD, stroke_width=3.2)
            r_bot_s = ParametricCurve(lambda ph: np.array([R * np.sin(th_hi) * np.cos(ph), R * np.sin(th_hi) * np.sin(ph), R * z1]), t_range=(0, 2 * np.pi, 0.12), color=C_GOLD, stroke_width=3.2)
            grp = Group(z_sph, z_cyl, r_top_c, r_bot_c, r_top_s, r_bot_s)
            grp.deactivate_depth_test()
            return grp

        b_init = _build_bands()
        b_dyn = always_redraw(_build_bands)

        z1_n = DecimalNumber(-0.25, num_decimal_places=2, include_sign=True, font_size=17, color=C_BLUE_LIGHT)
        z2_n = DecimalNumber(+0.25, num_decimal_places=2, include_sign=True, font_size=17, color=C_BLUE_LIGHT)
        area_val = 2.0 * np.pi * dz  # pi ≈ 3.14
        rc_a_in = VGroup(
            VGroup(tex_gl(r"z_1 =", font_size=16, color=C_BLUE_LIGHT), z1_n, tex_gl(r",\;\;z_2 =", font_size=16, color=C_BLUE_LIGHT), z2_n).arrange(RIGHT, buff=0.06),
            rich_zh_gl(f"金球带 $A_{{\\mathrm{{zone}}}} = {area_val:.2f}$", font_size=14, color=C_GOLD, weight="BOLD"),
            rich_zh_gl(f"绿柱带 $A_{{\\mathrm{{cyl}}}} = {area_val:.2f}$", font_size=14, color=C_GREEN, weight="BOLD"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rc_a = make_card_gl(rc_a_in, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
        rc_a.next_to(hud_a, DOWN, buff=0.18, aligned_edge=LEFT)
        rc_a.fix_in_frame()

        cap = make_caption_gl(r"1. 保持高度差 $\Delta z = 0.50$ 不变，把水平切片从赤道推向两极：球带变窄但斜边变宽，面积恒为 $\pi \approx 3.14$！")
        self.play(
            FadeIn(header), FadeIn(hud_a), FadeIn(rc_a), FadeIn(cap),
            FadeIn(sph), FadeIn(cyl), ShowCreation(c_rims), FadeIn(b_init),
            run_time=1.0,
        )
        self.remove(b_init)
        self.add(b_dyn)
        z1_n.add_updater(lambda d: (d.set_value(z1_trk.get_value()), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        z2_n.add_updater(lambda d: (d.set_value(z1_trk.get_value() + dz), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        self.play(z1_trk.animate.set_value(0.46), run_time=2.5, rate_func=smooth)
        self.wait(0.45)
        self.play(z1_trk.animate.set_value(-0.92), run_time=2.0, rate_func=smooth)
        self.wait(0.4)

        for _m in (b_dyn, z1_n, z2_n):
            _m.clear_updaters()
        self.play(*[FadeOut(m) for m in (hud_a, rc_a, sph, cyl, c_rims, b_dyn)], run_time=0.45)

        # ---- PART B: Torus T^2 area element band sweep ----
        self.frame.reorient(28, 56, 0, center=_screen_shifted_center(ctr, 28, 0.98), height=6.4)
        hud_b = _make_hud(
            r"环面 $T^2$ 面积微元带扫掠",
            r"dA = r\,(a + r\cos v)\,du\,dv",
            r"外侧（$v=0$）：圆带周长最大 $2\pi(a+r)$",
            r"内侧（$v=\pi$）：圆带周长最小 $2\pi(a-r)$",
            r"积分 $\cos v$ 精确抵消 $\Rightarrow 4\pi^2 a r$！",
            C_BLUE_LIGHT,
            line1_color=C_GOLD,
            line2_color=C_TEAL,
            verdict_color=C_GOLD,
        )

        a_t, r_t = 1.15, 0.45

        def tor_xyz(u: float, v: float) -> np.ndarray:
            rad = a_t + r_t * np.cos(v)
            return np.array([rad * np.cos(u), rad * np.sin(u), r_t * np.sin(v)])

        tor = ParametricSurface(
            lambda u, v: tor_xyz(u, v),
            u_range=(0, 2 * np.pi), v_range=(0, 2 * np.pi),
            resolution=(56, 30), color=C_BLUE, opacity=0.24,
        )
        tor.deactivate_depth_test()
        t_w = Group()
        for u0 in np.linspace(0, 2 * np.pi, 14, endpoint=False):
            t_w.add(ParametricCurve(lambda v, uu=u0: tor_xyz(uu, v), t_range=(0, 2 * np.pi, 0.16), color=C_BLUE_LIGHT, stroke_width=0.95, stroke_opacity=0.35))

        v0_trk = ValueTracker(0.0)
        dv = 0.22

        def _build_tor_band() -> Group:
            vc = float(v0_trk.get_value())
            col = C_GOLD if np.cos(vc) >= 0 else C_TEAL
            rib = ParametricSurface(
                lambda u, v: tor_xyz(u, v),
                u_range=(0, 2 * np.pi), v_range=(vc - dv, vc + dv),
                resolution=(44, 6), color=col, opacity=0.78,
            )
            e1 = ParametricCurve(lambda u: tor_xyz(u, vc - dv), t_range=(0, 2 * np.pi, 0.12), color=WHITE, stroke_width=2.0, stroke_opacity=0.75)
            e2 = ParametricCurve(lambda u: tor_xyz(u, vc + dv), t_range=(0, 2 * np.pi, 0.12), color=WHITE, stroke_width=2.0, stroke_opacity=0.75)
            grp = Group(rib, e1, e2)
            grp.deactivate_depth_test()
            return grp

        tb_init = _build_tor_band()
        tb_dyn = always_redraw(_build_tor_band)

        rad_n = DecimalNumber(a_t + r_t, num_decimal_places=2, font_size=18, color=C_GOLD)
        cos_n = DecimalNumber(+r_t, num_decimal_places=2, include_sign=True, font_size=17, color=C_GOLD)
        rc_b_in = VGroup(
            rich_zh_gl(r"（取 $a = 1.15,\; r = 0.45$）", font_size=12.5, color=C_MUTED),
            VGroup(rich_zh_gl(r"当前半径 $a+r\cos v =$", font_size=13.5, color="#E2E8F0"), rad_n).arrange(RIGHT, buff=0.07),
            VGroup(rich_zh_gl(r"盈亏项 $r\cos v =$", font_size=13.5, color="#E2E8F0"), cos_n).arrange(RIGHT, buff=0.07),
            rich_zh_gl(r"总面积 $= 4\pi^2 a r \approx 20.43$", font_size=14, color=C_GREEN, weight="BOLD"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rc_b = make_card_gl(rc_b_in, border_color=C_BLUE_LIGHT, pad_x=0.22, pad_y=0.12)
        rc_b.next_to(hud_b, DOWN, buff=0.18, aligned_edge=LEFT)
        rc_b.fix_in_frame()

        cap = _swap_caption_gl(
            self, cap,
            r"2. 环面面积带扫掠：外侧金色圆带多出的 $+r\cos v$ 与内侧青绿圆带缺少的 $-r\cos v$ 精确抵消，总面积 $4\pi^2 a r$！",
        )
        self.play(FadeIn(hud_b), FadeIn(rc_b), FadeIn(tor), FadeIn(t_w), FadeIn(tb_init), run_time=0.95)
        self.remove(tb_init)
        self.add(tb_dyn)
        rad_n.add_updater(lambda d: (d.set_value(a_t + r_t * np.cos(v0_trk.get_value())), d.set_color(C_GOLD if np.cos(v0_trk.get_value()) >= 0 else C_TEAL), d.fix_in_frame()))
        cos_n.add_updater(lambda d: (d.set_value(r_t * np.cos(v0_trk.get_value())), d.set_color(C_GOLD if np.cos(v0_trk.get_value()) >= 0 else C_TEAL), d.fix_in_frame()))

        self.play(v0_trk.animate.set_value(np.pi), run_time=1.7, rate_func=smooth)
        self.wait(0.75)
        self.play(v0_trk.animate.set_value(2.0 * np.pi), run_time=1.7, rate_func=smooth)
        self.wait(0.65)
        _fade_out_all(self, run_time=0.55)
