r"""
do Carmo《曲线与曲面的微分几何》 §2-6 曲面的定向 — ManimGL OpenGL GPU 3D 幕（共 5 幕）
- Act4SphereStereo3DGL:    球面 S^2 双球极投影图卡重叠区法向冲突 (det J < 0) 与换序翻正为全局外法场 N(p)=p
- Act6CylVsMobius3DGL:     圆柱面法向量绕赤道回归 +N vs 莫比乌斯带法向量沿中心圆绕一圈精确反转 180° (N -> -N)
- Act9TwistParity3DGL:     纸带半扭次数奇偶律 3D 对比：n=0 (圆柱), n=1 (莫比乌斯带), n=2 (整扭 2π 带却可定向！)
- Act11LevelSetsGrad3DGL:  命题 2 正则水平面梯度法场：环面 T^2 全局光滑外法阵 + 双叶双曲面独立翻面 (2^2=4 种定向)
- Act13KleinBottle3DGL:    8 字型克莱因瓶在 R^3 中的光滑浸入：高亮自交圆、内嵌莫比乌斯带与法向量绕行反转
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
    ParametricCurve,
    ParametricSurface,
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


def _fade_out_all(scene: Scene, run_time: float = 0.52) -> None:
    targets = [m for m in list(scene.mobjects) if m is not scene.frame]
    if targets:
        for m in targets:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in targets], run_time=run_time)


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 0.96) -> np.ndarray:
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
    t_m = rich_zh_gl(title_s, font_size=16.5, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=16.5, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=14.5, color=v_col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=14.5, color=v_col, weight="BOLD")
    eq_m = rich_zh_gl(eq_s, font_size=16, color=WHITE) if "$" in eq_s else tex_gl(eq_s, font_size=20, color=WHITE)
    inner = VGroup(
        t_m,
        eq_m,
        rich_zh_gl(line1, font_size=13.6, color=line1_color),
        rich_zh_gl(line2, font_size=13.6, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.095)
    _fit_w_gl(inner, 4.18)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.14)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.088) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


def _mobius_xyz(u: float, v: float, r0: float = 2.0) -> np.ndarray:
    """Exact Mobius strip formula shared with Act 7."""
    hu = 0.5 * u
    rad = r0 + v * np.cos(hu)
    return np.array([rad * np.cos(u), rad * np.sin(u), v * np.sin(hu)], dtype=float)


def _mobius_normal_center(u: float) -> np.ndarray:
    """Exact unit normal N(u, 0) = (sin(u/2)cos u, sin(u/2)sin u, -cos(u/2))."""
    hu = 0.5 * u
    return np.array([np.sin(hu) * np.cos(u), np.sin(hu) * np.sin(u), -np.cos(hu)], dtype=float)


def _twist_band_xyz(u: float, v: float, n: int, r0: float = 1.85) -> np.ndarray:
    """Vertical-start band with n half-twists (n=0 cylinder, n=1 Mobius, n=2 full twist)."""
    ang = 0.5 * n * u
    rad = r0 - v * np.sin(ang)
    return np.array([rad * np.cos(u), rad * np.sin(u), v * np.cos(ang)], dtype=float)


def _twist_band_normal_center(u: float, n: int) -> np.ndarray:
    """Exact unit normal along v=0: cos(nu/2) e_r + sin(nu/2) e_z."""
    ang = 0.5 * n * u
    return np.array([np.cos(ang) * np.cos(u), np.cos(ang) * np.sin(u), np.sin(ang)], dtype=float)


# ===========================================================================
# Act 4: 球面 S^2 双球极投影：法向冲突 (det J < 0) -> 换序翻正 -> 一致外法场
# ===========================================================================
class Act4SphereStereo3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        axes = ThreeDAxes(
            x_range=(-2.2, 2.2, 1.1),
            y_range=(-2.2, 2.2, 1.1),
            z_range=(-2.1, 2.1, 1.05),
            width=4.8,
            height=4.8,
            depth=4.5,
        )
        axes.set_color(AXIS_COLOR)
        ctr = np.array([0.0, 0.0, -0.10])
        self.frame.reorient(34, 68, 0, center=_screen_shifted_center(ctr, 34, 1.05), height=6.4)

        R = 1.48

        def sph_pt(theta: float, phi: float) -> np.ndarray:
            return R * np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])

        header = make_header_gl(r"四、3D 实景：$S^2$ 双球极投影换序翻正")
        hud_before = _make_hud(
            r"原始双图卡：法向冲突！",
            r"\det J = -\frac{1}{(u^2+v^2)^2} < 0",
            r"北图卡 $\mathbf{x}_2$（绿）：法向朝外 $+p$",
            r"南图卡 $\mathbf{x}_1$（红）：法向朝内 $-p$",
            r"赤道重叠区 $W$ 反向打架！",
            C_RED,
            line1_color=C_GREEN,
            line2_color=C_RED,
            verdict_color=C_RED,
        )
        hud_after = _make_hud(
            r"换序后：全球一致定向！",
            r"\det \tilde{J} = +\frac{1}{(u^2+v^2)^2} > 0",
            r"令 $\tilde{\mathbf{x}}_1(u,v) = \mathbf{x}_1(v,u)$",
            r"南半球法向整体翻转 $-p \to +p$",
            r"拼出光滑外法向量场 $N(p)=p$！",
            C_GREEN,
            line1_color=C_GOLD,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_GREEN,
        )

        # Two translucent hemispheres highlighting overlapping cover
        north_surf = ParametricSurface(
            lambda t, p: sph_pt(t, p),
            u_range=(0.02, 0.54 * np.pi), v_range=(0.0, 2.0 * np.pi),
            resolution=(20, 42), color=C_GREEN, opacity=0.22,
        )
        south_surf = ParametricSurface(
            lambda t, p: sph_pt(t, p),
            u_range=(0.46 * np.pi, np.pi - 0.02), v_range=(0.0, 2.0 * np.pi),
            resolution=(20, 42), color=C_BLUE, opacity=0.22,
        )
        north_surf.deactivate_depth_test()
        south_surf.deactivate_depth_test()

        grid = Group()
        for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            grid.add(ParametricCurve(lambda t, p0=ph: sph_pt(t, p0), t_range=(0.04, np.pi - 0.04, 0.10), color=C_BLUE_LIGHT, stroke_width=0.95, stroke_opacity=0.34))
        for th in [0.28 * np.pi, 0.72 * np.pi]:
            col = C_GREEN if th < 0.5 * np.pi else C_BLUE_LIGHT
            grid.add(ParametricCurve(lambda p, t0=th: sph_pt(t0, p), t_range=(0, 2 * np.pi, 0.08), color=col, stroke_width=1.0, stroke_opacity=0.40))
        equator = ParametricCurve(lambda p: sph_pt(0.5 * np.pi, p), t_range=(0, 2 * np.pi, 0.06), color=C_GOLD, stroke_width=2.8)

        n_pole = _make_dot_gl(np.array([0.0, 0.0, R]), C_GOLD, 0.085)
        s_pole = _make_dot_gl(np.array([0.0, 0.0, -R]), C_BLUE_LIGHT, 0.085)

        # Static outward normals from x_2 (North cap + equator)
        n2_pts = [(0.0, 0.0)]
        for ph in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            n2_pts.append((0.30 * np.pi, ph))
        for ph in np.linspace(0.25, 2 * np.pi + 0.25, 6, endpoint=False):
            n2_pts.append((0.50 * np.pi, ph))

        n2_arrows = Group()
        for th, ph in n2_pts:
            p = sph_pt(th, ph)
            u_n = p / np.linalg.norm(p)
            n2_arrows.add(arrow_3d_gl(p, p + 0.62 * u_n, color=C_GREEN, shaft_radius=0.025, tip_radius=0.066, tip_height=0.17, buff=0.02))
        n2_arrows.deactivate_depth_test()

        # Dynamic normals from x_1 (South cap + equator): flip_trk goes -1 (inward RED) -> +1 (outward GOLD)
        n1_pts = [(np.pi, 0.0)]
        for ph in np.linspace(np.pi / 6, 2 * np.pi + np.pi / 6, 6, endpoint=False):
            n1_pts.append((0.70 * np.pi, ph))
        for ph in np.linspace(0.25, 2 * np.pi + 0.25, 6, endpoint=False):
            n1_pts.append((0.50 * np.pi, ph))

        flip_trk = ValueTracker(-1.0)

        def _build_n1() -> Group:
            s = flip_trk.get_value()
            col = C_RED if s < 0 else C_GOLD
            grp = Group()
            length = 0.62 * abs(s)
            sgn = -1.0 if s < 0 else 1.0
            for th, ph in n1_pts:
                p = sph_pt(th, ph)
                u_n = p / np.linalg.norm(p)
                if abs(th - 0.5 * np.pi) < 1e-3 and s > 0:
                    # Slight azimuth offset so viewer sees merged outward agreement cleanly
                    p = sph_pt(th + 0.04, ph + 0.06)
                    u_n = p / np.linalg.norm(p)
                grp.add(arrow_3d_gl(p, p + sgn * length * u_n, color=col, shaft_radius=0.025, tip_radius=0.066, tip_height=0.17, buff=0.02))
            grp.deactivate_depth_test()
            return grp

        n1_init = _build_n1()
        n1_dyn = always_redraw(_build_n1)

        cap = make_caption_gl(r"未换序前：北图卡 $\mathbf{x}_2$（南极投影）法向朝外（绿），南图卡 $\mathbf{x}_1$（北极投影）法向朝内（红），赤道迎面冲突！")
        self.play(
            FadeIn(header), FadeIn(hud_before), FadeIn(cap),
            ShowCreation(axes), FadeIn(north_surf), FadeIn(south_surf), FadeIn(grid),
            ShowCreation(equator), FadeIn(n_pole), FadeIn(s_pole),
            FadeIn(n2_arrows), FadeIn(n1_init),
            run_time=1.2,
        )
        self.remove(n1_init)
        self.add(n1_dyn)
        self.bring_to_front(n2_arrows, n1_dyn, n_pole, s_pole)

        self.play(
            self.frame.animate.reorient(74, 72, 0, center=_screen_shifted_center(ctr, 74, 1.05), height=6.3),
            run_time=2.2, rate_func=smooth,
        )

        # Now swap (u, v) -> (v, u) on x_1!
        cap = _swap_caption_gl(
            self, cap,
            r"因交集 $W = S^2\setminus\{N,S\}$ 连通，把 $\mathbf{x}_1$ 换序为 $\tilde{\mathbf{x}}_1(u,v)=\mathbf{x}_1(v,u)$，红箭集体翻转为金色外法向！",
        )
        self.play(
            FadeOut(hud_before), FadeIn(hud_after),
            flip_trk.animate.set_value(1.0),
            run_time=2.0, rate_func=smooth,
        )
        self.play(
            self.frame.animate.reorient(138, 64, 0, center=_screen_shifted_center(ctr, 138, 1.05), height=6.4),
            run_time=2.4, rate_func=smooth,
        )
        self.wait(0.8)
        _fade_out_all(self, run_time=0.52)


# ===========================================================================
# Act 6: 核心震撼幕 — 圆柱面法向回归 +N vs 莫比乌斯带法向绕行反转 -N
# ===========================================================================
class Act6CylVsMobius3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"六、3D 震撼对比：圆柱面 vs 莫比乌斯带法向绕行")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(32, 66, 0, center=_screen_shifted_center(ctr, 32, 1.08), height=6.5)

        # ---- PART A: Cylinder (Orientable control) ----
        r_cyl = 1.65
        cyl_surf = ParametricSurface(
            lambda u, v: np.array([r_cyl * np.cos(u), r_cyl * np.sin(u), v]),
            u_range=(0, 2 * np.pi), v_range=(-0.72, 0.72),
            resolution=(48, 14), color=C_TEAL, opacity=0.30,
        )
        cyl_surf.deactivate_depth_test()
        cyl_grid = Group()
        for u0 in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            cyl_grid.add(ParametricCurve(lambda v, uu=u0: np.array([r_cyl * np.cos(uu), r_cyl * np.sin(uu), v]), t_range=(-0.72, 0.72, 0.18), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.38))
        for v0 in (-0.72, 0.72):
            cyl_grid.add(ParametricCurve(lambda u, vv=v0: np.array([r_cyl * np.cos(u), r_cyl * np.sin(u), vv]), t_range=(0, 2 * np.pi, 0.07), color=C_TEAL, stroke_width=2.0, stroke_opacity=0.80))
        cyl_eq = ParametricCurve(lambda u: np.array([r_cyl * np.cos(u), r_cyl * np.sin(u), 0.0]), t_range=(0, 2 * np.pi, 0.06), color=C_GOLD, stroke_width=2.8)

        hud_cyl = _make_hud(
            r"对照组：圆柱面（可定向）",
            r"\mathbf{x}(u,v)=(R\cos u,\,R\sin u,\,v)",
            r"起点绿箭：$N(0)=(1,0,0)$",
            r"绕赤道 $u: 0 \to 2\pi$ 平移法向",
            r"回到起点：$N(2\pi) = +N(0)$！",
            C_GREEN,
            line1_color=C_GREEN,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_GREEN,
        )

        u_cyl = ValueTracker(0.0)
        p0_cyl = np.array([r_cyl, 0.0, 0.0])
        ref_cyl = arrow_3d_gl(p0_cyl, p0_cyl + np.array([0.85, 0.0, 0.0]), color=C_GREEN, shaft_radius=0.036, tip_radius=0.088, tip_height=0.22, buff=0.03, opacity=0.55)
        ref_cyl.deactivate_depth_test()

        def _build_cyl_rig() -> Group:
            u = u_cyl.get_value()
            p = np.array([r_cyl * np.cos(u), r_cyl * np.sin(u), 0.0])
            eu = np.array([-np.sin(u), np.cos(u), 0.0])
            ev = np.array([0.0, 0.0, 1.0])
            en = np.array([np.cos(u), np.sin(u), 0.0])
            au = arrow_3d_gl(p, p + 0.62 * eu, color=C_BLUE_LIGHT, shaft_radius=0.025, tip_radius=0.064, tip_height=0.16, buff=0.03)
            av = arrow_3d_gl(p, p + 0.62 * ev, color=C_PURPLE, shaft_radius=0.025, tip_radius=0.064, tip_height=0.16, buff=0.03)
            an = arrow_3d_gl(p, p + 0.88 * en, color=C_GOLD, shaft_radius=0.038, tip_radius=0.092, tip_height=0.23, buff=0.03)
            g = Group(au, av, an)
            g.deactivate_depth_test()
            return g

        cyl_rig_init = _build_cyl_rig()
        cyl_rig_dyn = always_redraw(_build_cyl_rig)
        cyl_dot = _make_dot_gl(p0_cyl, C_GOLD, 0.085)
        cyl_dot.add_updater(lambda m: m.move_to(np.array([r_cyl * np.cos(u_cyl.get_value()), r_cyl * np.sin(u_cyl.get_value()), 0.0])))

        # Static bread-crumb normals along cylinder
        cyl_crumbs = Group()
        for uk in np.linspace(np.pi / 3, 2 * np.pi - np.pi / 3, 5):
            pk = np.array([r_cyl * np.cos(uk), r_cyl * np.sin(uk), 0.0])
            nk = np.array([np.cos(uk), np.sin(uk), 0.0])
            cyl_crumbs.add(arrow_3d_gl(pk, pk + 0.62 * nk, color=C_GREEN, shaft_radius=0.020, tip_radius=0.052, tip_height=0.14, buff=0.03, opacity=0.55))
        cyl_crumbs.deactivate_depth_test()

        cap = make_caption_gl(r"先看对照组圆柱面：切标架与金色法向量 $N(u)$ 沿赤道走一整圈，稳稳重合回起点外法向 $+N(0)$！")
        self.play(
            FadeIn(header), FadeIn(hud_cyl), FadeIn(cap),
            FadeIn(cyl_surf), FadeIn(cyl_grid), ShowCreation(cyl_eq),
            FadeIn(ref_cyl), FadeIn(cyl_crumbs), FadeIn(cyl_rig_init), FadeIn(cyl_dot),
            run_time=1.0,
        )
        self.remove(cyl_rig_init)
        self.add(cyl_rig_dyn)
        self.bring_to_front(cyl_rig_dyn, cyl_dot)

        self.play(
            u_cyl.animate.set_value(2.0 * np.pi),
            self.frame.animate.reorient(62, 62, 0, center=_screen_shifted_center(ctr, 62, 1.08), height=6.5),
            run_time=3.2, rate_func=smooth,
        )
        self.wait(0.6)
        cyl_dot.clear_updaters()
        self.play(
            FadeOut(hud_cyl), FadeOut(cyl_surf), FadeOut(cyl_grid), FadeOut(cyl_eq),
            FadeOut(ref_cyl), FadeOut(cyl_crumbs), FadeOut(cyl_rig_dyn), FadeOut(cyl_dot),
            run_time=0.55,
        )

        # ---- PART B: Mobius Strip (THE signature normal-flip shot!) ----
        sc = 0.88

        def m_pt(u: float, v: float) -> np.ndarray:
            return sc * _mobius_xyz(u, v, r0=2.0)

        mob_surf = ParametricSurface(
            lambda u, v: m_pt(u, v),
            u_range=(0, 2 * np.pi), v_range=(-0.78, 0.78),
            resolution=(64, 16), color=C_PURPLE, opacity=0.36,
        )
        mob_surf.deactivate_depth_test()

        mob_grid = Group()
        for u0 in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            mob_grid.add(ParametricCurve(lambda v, uu=u0: m_pt(uu, v), t_range=(-0.78, 0.78, 0.16), color=C_BLUE_LIGHT, stroke_width=0.95, stroke_opacity=0.45))
        # Single continuous boundary curve (u in [0, 4*pi]!)
        mob_edge = ParametricCurve(lambda u: m_pt(u, 0.78), t_range=(0, 4 * np.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=2.1, stroke_opacity=0.82)
        mob_center = ParametricCurve(lambda u: m_pt(u, 0.0), t_range=(0, 2 * np.pi, 0.06), color=C_GOLD, stroke_width=3.0)

        hud_mob = _make_hud(
            r"主角：莫比乌斯带（不可定向！）",
            r"N(u,0)=\sin\tfrac{u}{2}\,\mathbf{e}_r - \cos\tfrac{u}{2}\,\mathbf{e}_z",
            r"起点绿箭：$N(0,0)=(0,0,-1)$ 朝下",
            r"终点红箭：$N(2\pi,0)=(0,0,+1)$ 朝上",
            r"绕一圈竟精确反转 $180^\circ$！",
            C_RED,
            line1_color=C_GREEN,
            line2_color=C_RED,
            verdict_color=C_GOLD,
        )

        u_mob = ValueTracker(0.0)
        u_nm = DecimalNumber(0.00, num_decimal_places=2, font_size=18, color=C_GOLD)
        dot_nm = DecimalNumber(1.00, num_decimal_places=2, include_sign=True, font_size=18, color=C_GREEN)
        rc_in = VGroup(
            VGroup(tex_gl(r"u/\pi =", font_size=17, color=C_GOLD), u_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"\langle N(u), N(0)\rangle =", font_size=17, color=WHITE), dot_nm).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rc = make_card_gl(rc_in, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
        rc.next_to(hud_mob, DOWN, buff=0.18, aligned_edge=LEFT)
        rc.fix_in_frame()

        p0_mob = m_pt(0.0, 0.0)
        n0_mob = _mobius_normal_center(0.0)  # (0, 0, -1) straight DOWN!
        ref_mob = arrow_3d_gl(p0_mob, p0_mob + 0.96 * n0_mob, color=C_GREEN, shaft_radius=0.042, tip_radius=0.102, tip_height=0.25, buff=0.04)
        ref_mob.deactivate_depth_test()

        # Bread-crumb fan arrows along the center circle showing smooth half-twist
        mob_crumbs = Group()
        for uk in np.linspace(np.pi / 4, 2 * np.pi - np.pi / 4, 7):
            pk = m_pt(uk, 0.0)
            nk = _mobius_normal_center(uk)
            c_col = C_GREEN if uk < 0.7 * np.pi else (C_GOLD if uk < 1.3 * np.pi else C_RED)
            mob_crumbs.add(arrow_3d_gl(pk, pk + 0.60 * nk, color=c_col, shaft_radius=0.020, tip_radius=0.052, tip_height=0.14, buff=0.03, opacity=0.58))
        mob_crumbs.deactivate_depth_test()

        def _build_mob_rig() -> Group:
            u = u_mob.get_value()
            p = m_pt(u, 0.0)
            hu = 0.5 * u
            eu = np.array([-np.sin(u), np.cos(u), 0.0])
            ev = np.array([np.cos(hu) * np.cos(u), np.cos(hu) * np.sin(u), np.sin(hu)])
            en = _mobius_normal_center(u)
            n_col = C_GREEN if np.cos(hu) > 0.35 else (C_GOLD if np.cos(hu) > -0.35 else C_RED)
            au = arrow_3d_gl(p, p + 0.58 * eu, color=C_BLUE_LIGHT, shaft_radius=0.024, tip_radius=0.062, tip_height=0.16, buff=0.03)
            av = arrow_3d_gl(p, p + 0.58 * ev, color=C_TEAL, shaft_radius=0.024, tip_radius=0.062, tip_height=0.16, buff=0.03)
            an = arrow_3d_gl(p, p + 0.96 * en, color=n_col, shaft_radius=0.044, tip_radius=0.106, tip_height=0.26, buff=0.04)
            g = Group(au, av, an)
            g.deactivate_depth_test()
            return g

        mob_rig_init = _build_mob_rig()
        mob_rig_dyn = always_redraw(_build_mob_rig)
        mob_dot = _make_dot_gl(p0_mob, C_GOLD, 0.095)
        mob_dot.add_updater(lambda m: m.move_to(m_pt(u_mob.get_value(), 0.0)))

        cap = _swap_caption_gl(
            self, cap,
            r"现在换成莫比乌斯带！盯紧从 $p_0=(2,0,0)$ 出发、垂直朝下的绿色法向量 $N(0,0)=(0,0,-1)$……",
        )
        self.frame.reorient(28, 66, 0, center=_screen_shifted_center(ctr, 28, 1.12), height=6.7)
        self.play(
            FadeIn(hud_mob), FadeIn(rc),
            FadeIn(mob_surf), FadeIn(mob_grid), ShowCreation(mob_edge), ShowCreation(mob_center),
            FadeIn(ref_mob), FadeIn(mob_crumbs), FadeIn(mob_rig_init), FadeIn(mob_dot),
            run_time=1.15,
        )
        self.remove(mob_rig_init)
        self.add(mob_rig_dyn)
        self.bring_to_front(ref_mob, mob_rig_dyn, mob_dot)

        def _upd_u(d: DecimalNumber):
            d.set_value(u_mob.get_value() / np.pi)
            d.set_color(C_GOLD)
            d.fix_in_frame()

        def _upd_dot(d: DecimalNumber):
            val = float(np.cos(0.5 * u_mob.get_value()))
            d.set_value(val)
            d.set_color(C_GREEN if val > 0.35 else (C_GOLD if val > -0.35 else C_RED))
            d.fix_in_frame()

        u_nm.add_updater(_upd_u)
        dot_nm.add_updater(_upd_dot)

        self.play(
            u_mob.animate.set_value(2.0 * np.pi),
            self.frame.animate.reorient(38, 68, 0, center=_screen_shifted_center(ctr, 38, 1.12), height=6.6),
            run_time=5.4, rate_func=smooth,
        )
        cap = _swap_caption_gl(
            self, cap,
            r"到达 $u=2\pi$ 回到同一点 $p_0$：内积 $\langle N(2\pi),N(0)\rangle = -1.00$，红箭与绿箭背道而驰！",
        )
        # Orbit close to p_0 so both opposite vertical arrows pop unmistakably!
        self.play(
            self.frame.animate.reorient(62, 74, 0, center=_screen_shifted_center(np.array([0.35, 0.0, 0.0]), 62, 0.96), height=5.8),
            run_time=1.8, rate_func=smooth,
        )
        self.wait(1.1)
        _fade_out_all(self, run_time=0.52)


# ===========================================================================
# Act 9: 纸带半扭次数奇偶律 (n = 0, 1, 2) 3D 实景对比
# ===========================================================================
class Act9TwistParity3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"九、3D 实景：半扭次数 $n$ 的奇偶决定可定向性")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(34, 64, 0, center=_screen_shifted_center(ctr, 34, 1.08), height=6.4)
        self.play(FadeIn(header), run_time=0.35)

        cases = [
            (
                0,
                r"$n=0$：圆柱带（0 次半扭）",
                r"N_0(2\pi) = (-1)^0 N_0(0) = +N_0(0)",
                r"边界：2 条独立闭圆（金 + 青）",
                r"过渡矩阵 $\det J_{W_2} = +1$",
                r"偶数扭 $\Rightarrow$ 可定向（双侧）！",
                C_GREEN,
                C_TEAL,
                r"先看 $n=0$（未扭圆柱）：两条边界（金、青）完全分离，法向量绕一圈稳稳回到 $+N(0)$！",
            ),
            (
                1,
                r"$n=1$：莫比乌斯带（$\pi$ 半扭）",
                r"N_1(2\pi) = (-1)^1 N_1(0) = -N_1(0)",
                r"边界：仅 1 条连续闭曲线（全金！）",
                r"过渡矩阵 $\det J_{W_2} = -1$",
                r"奇数扭 $\Rightarrow$ 不可定向（单侧）！",
                C_RED,
                C_PURPLE,
                r"再看 $n=1$（半扭 $\pi$）：两条边界接成唯一一条金色闭路，法向量归来后红绿反向 $-N(0)$！",
            ),
            (
                2,
                r"$n=2$：整扭带（$2\pi$ 全扭）",
                r"N_2(2\pi) = (-1)^2 N_2(0) = +N_2(0)",
                r"边界：2 条相互套连的闭曲线（金 + 青）",
                r"过渡矩阵 $\det J_{W_2} = +1$",
                r"虽在 $\mathbb{R}^3$ 中扭曲，却完全可定向！",
                C_GOLD,
                C_BLUE,
                r"关键直觉：$n=2$（全扭 $2\pi$）外观虽然扭曲，法向量却整转 $360^\circ$ 回到 $+N(0)$——完全可定向！",
            ),
        ]

        cap = None
        w = 0.56
        r0 = 1.72

        for idx, (n, title_s, eq_s, l1, l2, verd, col, s_col, cap_txt) in enumerate(cases):
            hud = _make_hud(title_s, eq_s, l1, l2, verd, col, line1_color=C_GOLD, line2_color=C_BLUE_LIGHT, verdict_color=col)
            new_cap = make_caption_gl(cap_txt)

            surf = ParametricSurface(
                lambda u, v, nn=n: _twist_band_xyz(u, v, nn, r0=r0),
                u_range=(0, 2 * np.pi), v_range=(-w, w),
                resolution=(72, 14), color=s_col, opacity=0.35,
            )
            surf.deactivate_depth_test()

            rulings = Group()
            for u0 in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                rulings.add(ParametricCurve(lambda v, uu=u0, nn=n: _twist_band_xyz(uu, v, nn, r0=r0), t_range=(-w, w, 0.14), color=WHITE, stroke_width=0.85, stroke_opacity=0.34))

            if n % 2 == 0:
                edge1 = ParametricCurve(lambda u, nn=n: _twist_band_xyz(u, +w, nn, r0=r0), t_range=(0, 2 * np.pi, 0.06), color=C_GOLD, stroke_width=3.0)
                edge2 = ParametricCurve(lambda u, nn=n: _twist_band_xyz(u, -w, nn, r0=r0), t_range=(0, 2 * np.pi, 0.06), color=C_TEAL, stroke_width=3.0)
                edges = Group(edge1, edge2)
            else:
                # Single continuous boundary loop of length 4*pi in u!
                edge_single = ParametricCurve(lambda u, nn=n: _twist_band_xyz(u, +w, nn, r0=r0), t_range=(0, 4 * np.pi, 0.07), color=C_GOLD, stroke_width=3.1)
                edges = Group(edge_single)

            p0 = _twist_band_xyz(0.0, 0.0, n, r0=r0)
            n0 = _twist_band_normal_center(0.0, n)  # (1, 0, 0) radially outward
            ref_a = arrow_3d_gl(p0, p0 + 0.85 * n0, color=C_GREEN, shaft_radius=0.038, tip_radius=0.092, tip_height=0.22, buff=0.03)
            ref_a.deactivate_depth_test()

            # Normal fan around the loop
            fan = Group()
            for uk in np.linspace(0.32, 2 * np.pi - 0.32, 10):
                pk = _twist_band_xyz(uk, 0.0, n, r0=r0)
                nk = _twist_band_normal_center(uk, n)
                fcol = C_GREEN if (n % 2 == 0 or uk < np.pi) else C_RED
                fan.add(arrow_3d_gl(pk, pk + 0.54 * nk, color=fcol, shaft_radius=0.018, tip_radius=0.048, tip_height=0.13, buff=0.02, opacity=0.62))
            fan.deactivate_depth_test()

            ut = ValueTracker(0.0)

            def _make_mover(nn=n, tracker=ut) -> Group:
                u = tracker.get_value()
                p = _twist_band_xyz(u, 0.0, nn, r0=r0)
                en = _twist_band_normal_center(u, nn)
                mcol = C_RED if (nn % 2 == 1 and u > 1.3 * np.pi) else C_GOLD
                a = arrow_3d_gl(p, p + 0.88 * en, color=mcol, shaft_radius=0.042, tip_radius=0.098, tip_height=0.24, buff=0.03)
                a.deactivate_depth_test()
                return a

            mov_init = _make_mover()
            mov_dyn = always_redraw(_make_mover)
            dot = _make_dot_gl(p0, C_GOLD, 0.088)
            dot.add_updater(lambda m, nn=n, tr=ut: m.move_to(_twist_band_xyz(tr.get_value(), 0.0, nn, r0=r0)))

            th_start = 30 + idx * 8
            self.frame.reorient(th_start, 64, 0, center=_screen_shifted_center(ctr, th_start, 1.08), height=6.4)
            self.play(
                FadeIn(hud), FadeIn(new_cap), FadeIn(surf), FadeIn(rulings), ShowCreation(edges),
                FadeIn(ref_a), FadeIn(fan), FadeIn(mov_init), FadeIn(dot),
                run_time=0.95,
            )
            cap = new_cap
            self.remove(mov_init)
            self.add(mov_dyn)
            self.bring_to_front(ref_a, mov_dyn, dot)

            self.play(
                ut.animate.set_value(2.0 * np.pi),
                self.frame.animate.reorient(th_start + 36, 62, 0, center=_screen_shifted_center(ctr, th_start + 36, 1.08), height=6.3),
                run_time=2.8, rate_func=smooth,
            )
            self.wait(0.75)
            dot.clear_updaters()
            if idx < 2:
                self.play(FadeOut(hud), FadeOut(cap), FadeOut(surf), FadeOut(rulings), FadeOut(edges), FadeOut(ref_a), FadeOut(fan), FadeOut(mov_dyn), FadeOut(dot), run_time=0.46)

        _fade_out_all(self, run_time=0.52)


# ===========================================================================
# Act 11: 命题 2 正则水平面梯度法场：环面 T^2 + 双叶双曲面 (4 种定向)
# ===========================================================================
class Act11LevelSetsGrad3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十一、3D 实景：梯度法向量场 $N = \nabla f / |\nabla f|$")
        ctr = np.array([0.0, 0.0, -0.06])
        self.frame.reorient(32, 60, 0, center=_screen_shifted_center(ctr, 32, 1.12), height=6.6)
        self.play(FadeIn(header), run_time=0.35)

        # ---- PART A: Torus T^2 with global smooth gradient normal field ----
        a_tor, r_tor = 1.52, 0.58

        def tor_xyz(u: float, v: float) -> np.ndarray:
            rad = a_tor + r_tor * np.cos(v)
            return np.array([rad * np.cos(u), rad * np.sin(u), r_tor * np.sin(v)])

        def tor_n(u: float, v: float) -> np.ndarray:
            # Exact normalized gradient of f = (sqrt(x^2+y^2) - a)^2 + z^2 - r^2
            return np.array([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)])

        tor_surf = ParametricSurface(
            tor_xyz, u_range=(0, 2 * np.pi), v_range=(0, 2 * np.pi),
            resolution=(48, 28), color=C_BLUE, opacity=0.32,
        )
        tor_surf.deactivate_depth_test()

        tor_grid = Group()
        for u0 in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            tor_grid.add(ParametricCurve(lambda v, uu=u0: tor_xyz(uu, v), t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.38))
        for v0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            tor_grid.add(ParametricCurve(lambda u, vv=v0: tor_xyz(u, vv), t_range=(0, 2 * np.pi, 0.10), color=C_TEAL, stroke_width=0.9, stroke_opacity=0.34))

        tor_arrows = Group()
        for u0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for v0 in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                p = tor_xyz(u0, v0)
                nv = tor_n(u0, v0)
                col = C_GOLD if abs(v0 - np.pi) < 1e-3 else C_GREEN
                tor_arrows.add(arrow_3d_gl(p, p + 0.44 * nv, color=col, shaft_radius=0.020, tip_radius=0.052, tip_height=0.13, buff=0.02))
        tor_arrows.deactivate_depth_test()

        hud_tor = _make_hud(
            r"环面 $T^2 = f^{-1}(0)$",
            r"f=(\sqrt{x^2+y^2}-a)^2+z^2-r^2",
            r"开集 $U=\mathbb{R}^3\setminus\{z\text{-axis}\}$ 上正则",
            r"外圈绿箭朝外，内腰金箭指向孔心",
            r"1 连通支 $\Rightarrow$ 恰 2 种定向！",
            C_GREEN,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_GREEN,
        )
        cap = make_caption_gl(r"由命题 2，环面 $T^2$ 直接继承全局光滑梯度法场 $N=\nabla f/|\nabla f|$，外圈与内腰处处无缝衔接！")

        self.play(
            FadeIn(hud_tor), FadeIn(cap),
            FadeIn(tor_surf), FadeIn(tor_grid), FadeIn(tor_arrows),
            run_time=1.1,
        )
        self.bring_to_front(tor_arrows)
        self.play(
            self.frame.animate.reorient(98, 56, 0, center=_screen_shifted_center(ctr, 98, 1.12), height=6.5),
            run_time=3.2, rate_func=smooth,
        )
        self.play(FadeOut(hud_tor), FadeOut(cap), FadeOut(tor_surf), FadeOut(tor_grid), FadeOut(tor_arrows), run_time=0.48)

        # ---- PART B: Two-sheeted hyperboloid (2 connected components -> 4 orientations!) ----
        c_h = 0.68

        def hyp_xyz(s: float, ph: float, sgn: float) -> np.ndarray:
            return np.array([c_h * np.sinh(s) * np.cos(ph), c_h * np.sinh(s) * np.sin(ph), sgn * c_h * np.cosh(s)])

        def hyp_grad_unit(p: np.ndarray) -> np.ndarray:
            # f = z^2 - x^2 - y^2 - c^2 => grad f = (-2x, -2y, +2z)
            g = np.array([-2.0 * p[0], -2.0 * p[1], 2.0 * p[2]])
            return g / np.linalg.norm(g)

        top_s = ParametricSurface(lambda s, p: hyp_xyz(s, p, +1.0), u_range=(0.02, 1.38), v_range=(0, 2 * np.pi), resolution=(18, 36), color=C_BLUE, opacity=0.32)
        bot_s = ParametricSurface(lambda s, p: hyp_xyz(s, p, -1.0), u_range=(0.02, 1.38), v_range=(0, 2 * np.pi), resolution=(18, 36), color=C_PURPLE, opacity=0.32)
        top_s.deactivate_depth_test()
        bot_s.deactivate_depth_test()

        h_grid = Group()
        for sgn, col in ((+1.0, C_BLUE_LIGHT), (-1.0, C_PURPLE)):
            for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                h_grid.add(ParametricCurve(lambda s, p0=ph, sg=sgn: hyp_xyz(s, p0, sg), t_range=(0.02, 1.38, 0.12), color=col, stroke_width=0.9, stroke_opacity=0.40))
            for s0 in (0.75, 1.38):
                h_grid.add(ParametricCurve(lambda p, ss=s0, sg=sgn: hyp_xyz(ss, p, sg), t_range=(0, 2 * np.pi, 0.08), color=col, stroke_width=1.3 if s0 > 1.2 else 0.9, stroke_opacity=0.65 if s0 > 1.2 else 0.36))

        top_arrows = Group()
        top_pts = [(0.0, 0.0)] + [(0.92, ph) for ph in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        for s0, ph in top_pts:
            p = hyp_xyz(s0, ph, +1.0)
            nv = hyp_grad_unit(p)
            top_arrows.add(arrow_3d_gl(p, p + 0.56 * nv, color=C_GREEN, shaft_radius=0.024, tip_radius=0.062, tip_height=0.16, buff=0.02))
        top_arrows.deactivate_depth_test()

        bot_flip = ValueTracker(1.0)

        def _build_bot_arrows() -> Group:
            fl = bot_flip.get_value()
            col = C_GREEN if fl >= 0 else C_RED
            grp = Group()
            sgn = 1.0 if fl >= 0 else -1.0
            length = 0.56 * abs(fl)
            for s0, ph in top_pts:
                p = hyp_xyz(s0, ph, -1.0)
                nv = hyp_grad_unit(p)
                grp.add(arrow_3d_gl(p, p + sgn * length * nv, color=col, shaft_radius=0.024, tip_radius=0.062, tip_height=0.16, buff=0.02))
            grp.deactivate_depth_test()
            return grp

        bot_init = _build_bot_arrows()
        bot_dyn = always_redraw(_build_bot_arrows)

        hud_h1 = _make_hud(
            r"双叶双曲面（2 个连通支）",
            r"f(x,y,z)=z^2-x^2-y^2-c^2=0",
            r"上支法向：$+N_{\mathrm{top}}$（绿）",
            r"下支法向：$+N_{\mathrm{bot}}$（绿）",
            r"上下支互不相连，可独立翻面！",
            C_PURPLE,
            line1_color=C_GREEN,
            line2_color=C_GREEN,
            verdict_color=C_GOLD,
        )
        hud_h2 = _make_hud(
            r"独立翻转下支 $\implies$ 4 种定向",
            r"(\pm N_{\mathrm{top}},\;\pm N_{\mathrm{bot}})",
            r"$(+,+),\;(+,-),\;(-,+),\;(-,-)$",
            r"当前状态：上绿 $(+)$、下红 $(-)$",
            r"$k$ 个连通支 $\Rightarrow 2^k$ 种定向！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_RED,
            verdict_color=C_GOLD,
        )

        self.frame.reorient(32, 74, 0, center=_screen_shifted_center(ctr, 32, 1.05), height=6.4)
        cap = make_caption_gl(
            r"再看双叶双曲面 $z^2-x^2-y^2=c^2$：梯度给出 $(+N_{\mathrm{top}}, +N_{\mathrm{bot}})$ 皆背离原点！",
        )
        self.play(
            FadeIn(hud_h1), FadeIn(cap), FadeIn(top_s), FadeIn(bot_s), FadeIn(h_grid),
            FadeIn(top_arrows), FadeIn(bot_init),
            run_time=1.0,
        )
        self.remove(bot_init)
        self.add(bot_dyn)
        self.bring_to_front(top_arrows, bot_dyn)
        self.wait(0.75)

        cap = _swap_caption_gl(
            self, cap,
            r"因为上下两片不连通，单独把下支法向翻成 $-N_{\mathrm{bot}}$（红）依然全局光滑——共有 $2^2=4$ 种定向！",
        )
        self.play(
            FadeOut(hud_h1), FadeIn(hud_h2),
            bot_flip.animate.set_value(-1.0),
            self.frame.animate.reorient(84, 72, 0, center=_screen_shifted_center(ctr, 84, 1.05), height=6.4),
            run_time=2.5, rate_func=smooth,
        )
        self.wait(0.95)
        _fade_out_all(self, run_time=0.52)


# ===========================================================================
# Act 13: 8 字型克莱因瓶在 R^3 中的光滑浸入 + 自交圆 + 内嵌莫比乌斯带
# ===========================================================================
class Act13KleinBottle3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十三、3D 实景：8 字型克莱因瓶（闭不可定向曲面）")
        ctr = np.array([0.0, 0.0, -0.04])
        self.frame.reorient(30, 58, 0, center=_screen_shifted_center(ctr, 30, 1.12), height=6.8)

        r_k = 2.08
        sc = 0.72

        def klein_xyz(u: float, v: float) -> np.ndarray:
            hu = 0.5 * u
            sv = np.sin(v)
            s2v = np.sin(2.0 * v)
            rad = r_k + np.cos(hu) * sv - np.sin(hu) * s2v
            z = np.sin(hu) * sv + np.cos(hu) * s2v
            return sc * np.array([rad * np.cos(u), rad * np.sin(u), z])

        def klein_branch_normal(u: float) -> np.ndarray:
            """Smooth unit normal along the v=0 branch: x_u(u,0) x x_v(u,0), flips sign at u=2pi!"""
            hu = 0.5 * u
            er = np.array([np.cos(u), np.sin(u), 0.0])
            et = np.array([-np.sin(u), np.cos(u), 0.0])
            ez = np.array([0.0, 0.0, 1.0])
            xv = (np.cos(hu) - 2.0 * np.sin(hu)) * er + (np.sin(hu) + 2.0 * np.cos(hu)) * ez
            # et x er = -ez, et x ez = +er
            raw = np.cross(et, xv)
            return raw / np.linalg.norm(raw)

        klein_surf = ParametricSurface(
            klein_xyz, u_range=(0, 2 * np.pi), v_range=(0, 2 * np.pi),
            resolution=(64, 42), color=C_BLUE, opacity=0.22,
        )
        klein_surf.deactivate_depth_test()

        # Embedded Mobius strip band along v in [-0.36, 0.36]!
        mob_band = ParametricSurface(
            klein_xyz, u_range=(0, 2 * np.pi), v_range=(-0.36, 0.36),
            resolution=(64, 10), color=C_GOLD, opacity=0.46,
        )
        mob_band.deactivate_depth_test()

        k_grid = Group()
        for u0 in np.linspace(0, 2 * np.pi, 14, endpoint=False):
            k_grid.add(ParametricCurve(lambda v, uu=u0: klein_xyz(uu, v), t_range=(0, 2 * np.pi, 0.14), color=C_BLUE_LIGHT, stroke_width=0.95, stroke_opacity=0.38))
        # Self-intersection circle (v=0 and v=pi meet along radius r_k circle in xy-plane!)
        self_int = ParametricCurve(
            lambda u: sc * np.array([r_k * np.cos(u), r_k * np.sin(u), 0.0]),
            t_range=(0, 2 * np.pi, 0.06), color=C_RED, stroke_width=3.2,
        )

        hud = _make_hud(
            r"克莱因瓶 $K$（$\mathbb{R}^3$ 浸入）",
            r"\mathbf{x}(u+2\pi,-v)=\mathbf{x}(u,v)",
            r"8 字截面绕环转一周自转 $180^\circ$",
            r"红圈：必现的自交圆（非正则嵌入！）",
            r"金带即内嵌莫比乌斯带 $\Rightarrow$ 不可定向！",
            C_PURPLE,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_RED,
            verdict_color=C_GOLD,
        )

        p0 = klein_xyz(0.0, 0.0)
        n0 = klein_branch_normal(0.0)
        ref_n = arrow_3d_gl(p0, p0 + 0.84 * n0, color=C_GREEN, shaft_radius=0.038, tip_radius=0.092, tip_height=0.22, buff=0.03)
        ref_n.deactivate_depth_test()

        ut = ValueTracker(0.0)

        def _build_kn() -> Group:
            u = ut.get_value()
            p = klein_xyz(u, 0.0)
            nv = klein_branch_normal(u)
            col = C_GREEN if u < 0.7 * np.pi else (C_GOLD if u < 1.3 * np.pi else C_RED)
            a = arrow_3d_gl(p, p + 0.88 * nv, color=col, shaft_radius=0.042, tip_radius=0.098, tip_height=0.24, buff=0.03)
            a.deactivate_depth_test()
            return a

        kn_init = _build_kn()
        kn_dyn = always_redraw(_build_kn)
        kdot = _make_dot_gl(p0, C_GOLD, 0.092)
        kdot.add_updater(lambda m: m.move_to(klein_xyz(ut.get_value(), 0.0)))

        cap = make_caption_gl(r"8 字型克莱因瓶是无边紧致不可定向曲面：在 $\mathbb{R}^3$ 中必然出现红色自交圆（只在 $\mathbb{R}^4$ 才能无自交嵌入）！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(cap),
            FadeIn(klein_surf), FadeIn(k_grid), ShowCreation(self_int),
            run_time=1.2,
        )
        self.play(
            self.frame.animate.reorient(70, 52, 0, center=_screen_shifted_center(ctr, 70, 1.12), height=6.7),
            run_time=1.8, rate_func=smooth,
        )

        cap = _swap_caption_gl(
            self, cap,
            r"高亮其中一条金色带子 $v\in[-0.36,0.36]$——正是一条莫比乌斯带！法向量绕行一周立刻翻成 $-N(0)$！",
        )
        self.play(FadeIn(mob_band), FadeIn(ref_n), FadeIn(kn_init), FadeIn(kdot), run_time=0.85)
        self.remove(kn_init)
        self.add(kn_dyn)
        self.bring_to_front(ref_n, kn_dyn, kdot)

        self.play(
            ut.animate.set_value(2.0 * np.pi),
            self.frame.animate.reorient(38, 66, 0, center=_screen_shifted_center(ctr, 38, 1.12), height=6.4),
            run_time=4.4, rate_func=smooth,
        )
        self.wait(1.0)
        _fade_out_all(self, run_time=0.52)
