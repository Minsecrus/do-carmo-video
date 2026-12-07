r"""
do Carmo《曲线与曲面的微分几何》 §3-2 高斯映射的定义及其基本性质 — ManimGL OpenGL GPU 3D 幕（共 5 幕）

包含 5 幕：
- Act2GaussMapDef3DGL:     高斯映射 N: S -> S^2 双舞台实时平移演示 + T_p(S) // T_{N(p)}(S^2) 平行切平面 + 莫比乌斯带不可定向警报
- Act4ClassicMaps3DGL:     四类经典曲面的高斯像与定向翻转（球面保定向 / 圆柱压成赤道 / 马鞍面反定向+渐近直线法向横扭 / 圆锥纬圆与奇异顶点）
- Act7MeusnierSections3DGL: R=5 球面 p=(3,0,4) 3D 实时倾斜截平面族 + 泰勒斯圆 + DecimalNumber 实测 k_n = κ cos θ ≡ 0.200
- Act11TorusAndMonkey3DGL: 环面 (R=2, r=1) 三色曲率分区（椭圆/抛物/双曲与精确有理数）+ 猴鞍面 z=x^3-3xy^2 平点三交线反例
- Act14DupinSlices3DGL:    平行切平面 z = ±ε 实时切割三类曲面显形 Dupin 标线（椭圆 / 平行双线 / 共轭双曲线 + 渐近直线网）
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from manimlib import (
    Cylinder,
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


def _fade_out_all(scene: Scene, run_time: float = 0.45) -> None:
    targets = [m for m in list(scene.mobjects) if m is not scene.frame]
    if targets:
        for m in targets:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in targets], run_time=run_time)


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.12) -> np.ndarray:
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
    max_w: float = 4.18,
    line1_color: str = C_MUTED,
    line2_color: str = C_BLUE_LIGHT,
    verdict_color: str | None = None,
) -> VGroup:
    v_col = verdict_color or col
    t_m = rich_zh_gl(title_s, font_size=15.6, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=15.6, color=col, weight="BOLD")
    eq_m = rich_zh_gl(eq_s, font_size=15.0, color=WHITE) if "$" in eq_s else tex_gl(eq_s, font_size=18.2, color=WHITE)
    v_m = rich_zh_gl(verdict, font_size=13.5, color=v_col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=13.5, color=v_col, weight="BOLD")
    inner = VGroup(
        t_m,
        eq_m,
        rich_zh_gl(line1, font_size=12.8, color=line1_color),
        rich_zh_gl(line2, font_size=12.8, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.088)
    _fit_w_gl(inner, max_w)
    card = make_card_gl(inner, border_color=col, pad_x=0.20, pad_y=0.13)
    card.to_corner(UL, buff=0.26)
    card.fix_in_frame()
    return card


def _make_top_banner_gl(title_s: str, sub_s: str, col: str) -> VGroup:
    """Compact UL HUD for dual-stage left/right 3D views so neither object gets occluded."""
    t_m = rich_zh_gl(title_s, font_size=15.5, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=15.5, color=col, weight="BOLD")
    s_m = rich_zh_gl(sub_s, font_size=12.8, color=WHITE)
    inn = VGroup(t_m, s_m).arrange(DOWN, aligned_edge=LEFT, buff=0.065)
    _fit_w_gl(inn, 6.20)
    card = make_card_gl(inn, border_color=col, pad_x=0.20, pad_y=0.10)
    card.to_corner(UL, buff=0.24)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.082) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


def _make_stage_label_gl(text: str, screen_x: float, screen_y: float, color: str) -> VGroup:
    lbl = rich_zh_gl(text, font_size=15.0, color=color, weight="BOLD") if "$" in text else zh_gl(text, font_size=15.0, color=color, weight="BOLD")
    card = make_card_gl(lbl, border_color=color, pad_x=0.14, pad_y=0.06, fill_opacity=0.82)
    card.move_to(np.array([screen_x, screen_y, 0.0]))
    card.fix_in_frame()
    return card


def _orthonormal_basis_from_normal(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nu = n / max(1e-8, float(np.linalg.norm(n)))
    ref = np.array([1.0, 0.0, 0.0]) if abs(nu[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(nu, ref)
    u /= max(1e-8, float(np.linalg.norm(u)))
    v = np.cross(nu, u)
    return u, v


def _tangent_patch(center: np.ndarray, normal: np.ndarray, half: float = 0.62, color: str = C_GOLD, opacity: float = 0.28) -> Polygon:
    u, v = _orthonormal_basis_from_normal(normal)
    pts = [
        center - half * u - half * v,
        center + half * u - half * v,
        center + half * u + half * v,
        center - half * u + half * v,
    ]
    poly = Polygon(*pts, fill_color=color, fill_opacity=opacity, stroke_color=color, stroke_width=2.0)
    poly.deactivate_depth_test()
    return poly


def _build_gauss_sphere(center: np.ndarray, radius: float = 1.25) -> Group:
    def _sph(th: float, ph: float) -> np.ndarray:
        return center + radius * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

    surf = ParametricSurface(_sph, u_range=(0.01, math.pi - 0.01), v_range=(0, 2 * math.pi), resolution=(24, 36), color=C_TEAL, opacity=0.18)
    surf.deactivate_depth_test()
    wire = Group()
    for lat_deg in (-60, -30, 0, 30, 60):
        th = math.radians(90 - lat_deg)
        sw = 1.6 if lat_deg == 0 else 0.75
        so = 0.55 if lat_deg == 0 else 0.26
        wire.add(ParametricCurve(lambda ph, tt=th: _sph(tt, ph), t_range=(0, 2 * math.pi, 0.12), color=C_TEAL, stroke_width=sw, stroke_opacity=so))
    for lon in np.linspace(0, math.pi, 4, endpoint=False):
        wire.add(ParametricCurve(lambda tt, pp=lon: _sph(tt, pp), t_range=(0, 2 * math.pi, 0.12), color=C_TEAL, stroke_width=0.72, stroke_opacity=0.24))
    origin_dot = _make_dot_gl(center, WHITE, 0.048)
    return Group(surf, wire, origin_dot)


# ===========================================================================
# Act 2: 3D 实景 — 高斯映射 N: S -> S^2 实时同步 + 平行切平面 + 莫比乌斯带警报
# ===========================================================================
class Act2GaussMapDef3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"二、3D 实景：高斯映射 $N: S \to S^2$")
        # theta=0 means +x points directly screen-right, +z points mostly screen-up!
        self.frame.reorient(-10, 66, 0, center=np.array([0.0, 0.0, 0.10]), height=6.4)

        c_L = np.array([-2.38, 0.0, -0.35])
        c_R = np.array([2.38, 0.0, -0.10])
        r_s2 = 1.24

        # Smooth upward dome: z = 0.92 - 0.42*(x^2 + y^2) on disk r <= 1.38
        def _dome_p(rr: float, ph: float) -> np.ndarray:
            x = rr * math.cos(ph)
            y = rr * math.sin(ph)
            z = 0.92 - 0.42 * (x * x + y * y)
            return c_L + np.array([x, y, z])

        def _dome_n(x: float, y: float) -> np.ndarray:
            raw = np.array([0.84 * x, 0.84 * y, 1.0])
            return raw / float(np.linalg.norm(raw))

        dome_s = ParametricSurface(_dome_p, u_range=(0.01, 1.38), v_range=(0, 2 * math.pi), resolution=(20, 36), color=C_BLUE, opacity=0.42)
        dome_wire = Group()
        for rr in (0.45, 0.90, 1.38):
            dome_wire.add(ParametricCurve(lambda ph, r0=rr: _dome_p(r0, ph), t_range=(0, 2 * math.pi, 0.10), color=C_BLUE_LIGHT, stroke_width=1.4 if rr > 1.2 else 0.8, stroke_opacity=0.6))
        for ph in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            dome_wire.add(ParametricCurve(lambda rr, p0=ph: _dome_p(rr, p0), t_range=(0.0, 1.38, 0.10), color=C_BLUE_LIGHT, stroke_width=0.75, stroke_opacity=0.35))

        s2_grp = _build_gauss_sphere(c_R, r_s2)

        # Arched connecting curve bridging S -> S^2 (raised cleanly above dome normal arrow)
        bridge = ParametricCurve(
            lambda t: np.array([-0.86 + 1.72 * t, 0.0, 1.36 + 0.44 * math.sin(math.pi * t)]),
            t_range=(0, 1, 0.05),
            color=C_PURPLE,
            stroke_width=3.2,
        )
        bridge_tip = arrow_3d_gl(np.array([0.74, 0.0, 1.44]), np.array([1.02, 0.0, 1.30]), color=C_PURPLE, shaft_radius=0.02, tip_radius=0.075, tip_height=0.20, buff=0.0)
        bridge_tip.deactivate_depth_test()
        bridge_lbl = tex_gl(r"N", font_size=26, color=C_PURPLE).move_to(np.array([0.0, 1.94, 0.0]))
        bridge_lbl.fix_in_frame()

        # Closed spiral-like curve on dome: r(t) = 0.92, ph(t) = t
        def _path_xy(t: float) -> tuple[float, float]:
            rr = 0.68 + 0.34 * math.sin(1.0 * t)
            return rr * math.cos(t), rr * math.sin(t)

        def _path_s(t: float) -> np.ndarray:
            x, y = _path_xy(t)
            return c_L + np.array([x, y, 0.92 - 0.42 * (x * x + y * y)])

        def _path_n(t: float) -> np.ndarray:
            x, y = _path_xy(t)
            return c_R + r_s2 * _dome_n(x, y)

        crv_L = ParametricCurve(_path_s, t_range=(0, 2 * math.pi, 0.06), color=C_GOLD, stroke_width=2.6, stroke_opacity=0.75)
        crv_R = ParametricCurve(_path_n, t_range=(0, 2 * math.pi, 0.06), color=C_GOLD, stroke_width=2.8, stroke_opacity=0.88)

        t_trk = ValueTracker(0.35)

        def _build_rig() -> Group:
            t = float(t_trk.get_value())
            dt = 0.02
            p = _path_s(t)
            x, y = _path_xy(t)
            n = _dome_n(x, y)
            dp = (_path_s(t + dt) - _path_s(t - dt)) / (2.0 * dt)
            dn_raw = (_dome_n(*_path_xy(t + dt)) - _dome_n(*_path_xy(t - dt))) / (2.0 * dt)
            v_vis = 0.72 * dp / max(1e-6, float(np.linalg.norm(dp)))
            dn_vis = 0.72 * dn_raw / max(1e-6, float(np.linalg.norm(dp)))

            tp_L = _tangent_patch(p, n, half=0.58, color=C_GOLD, opacity=0.26)
            dot_L = _make_dot_gl(p, C_GOLD, 0.075)
            arr_nL = arrow_3d_gl(p, p + r_s2 * n, color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.20, buff=0.02)
            arr_vL = arrow_3d_gl(p, p + v_vis, color=C_RED, shaft_radius=0.028, tip_radius=0.070, tip_height=0.17, buff=0.02)

            q = c_R + r_s2 * n
            tp_R = _tangent_patch(q, n, half=0.58, color=C_GOLD, opacity=0.26)
            dot_R = _make_dot_gl(q, C_GOLD, 0.075)
            arr_nR = arrow_3d_gl(c_R, q, color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.20, buff=0.02)
            arr_vR = arrow_3d_gl(q, q + 1.15 * dn_vis, color=C_RED, shaft_radius=0.028, tip_radius=0.070, tip_height=0.17, buff=0.02)

            g = Group(tp_L, tp_R, arr_nL, arr_vL, arr_nR, arr_vR, dot_L, dot_R)
            g.deactivate_depth_test()
            return g

        rig_init = _build_rig()
        rig_dyn = always_redraw(_build_rig)

        banner = _make_top_banner_gl(
            r"高斯映射 $N: S \to S^2$ 与平行切平面等同",
            r"平移绿箭 $N(p)$ 到原点 $\implies$ 两金平面 $T_p(S) \parallel T_{N(p)}(S^2)$，红箭 $v \mapsto dN_p(v)$！",
            C_GOLD,
        )
        lbl_L = _make_stage_label_gl(r"曲面 $S$（$p,\; N(p),\; v$）", -2.95, -2.55, C_BLUE_LIGHT)
        lbl_R = _make_stage_label_gl(r"高斯球 $S^2$（$N(p),\; dN_p(v)$）", 2.95, -2.55, C_TEAL)
        cap = make_caption_gl(r"把曲面每点的单位法向量 $N(p)$（绿箭）平行移到原点，箭头端点就在单位球面 $S^2$ 上描出高斯像！")

        self.play(
            FadeIn(header), FadeIn(banner), FadeIn(lbl_L), FadeIn(lbl_R), FadeIn(cap),
            FadeIn(dome_s), FadeIn(dome_wire), FadeIn(s2_grp),
            ShowCreation(bridge), FadeIn(bridge_tip), FadeIn(bridge_lbl),
            ShowCreation(crv_L), ShowCreation(crv_R), FadeIn(rig_init),
            run_time=1.15,
        )
        self.remove(rig_init)
        self.add(rig_dyn)

        self.play(t_trk.animate.set_value(0.35 + 2.0 * math.pi), run_time=4.4, rate_func=smooth)
        # Brief pause to verify parallel golden tangent planes & v vs dN_p(v)
        self.wait(1.25)

        rig_dyn.clear_updaters()
        self.play(
            FadeOut(Group(dome_s, dome_wire, crv_L, crv_R, rig_dyn, s2_grp, bridge, bridge_tip, bridge_lbl, lbl_L, lbl_R, banner, cap)),
            run_time=0.45,
        )

        # ---- Phase 2: Quick punchy Möbius strip counterexample (no global Gauss map!) ----
        m_ctr = np.array([0.0, 0.0, -0.08])
        self.frame.reorient(22, 62, 0, center=_screen_shifted_center(m_ctr, 22, 0.62), height=5.4)

        def _mobius(u: float, w: float) -> np.ndarray:
            r = 1.48 + w * math.cos(0.5 * u)
            return m_ctr + np.array([r * math.cos(u), r * math.sin(u), w * math.sin(0.5 * u)])

        def _mobius_n(u: float) -> np.ndarray:
            # Smooth normal along center line w=0 (flips sign after u -> u + 2pi!)
            du = np.array([-1.48 * math.sin(u), 1.48 * math.cos(u), 0.0])
            dw = np.array([math.cos(0.5 * u) * math.cos(u), math.cos(0.5 * u) * math.sin(u), math.sin(0.5 * u)])
            c = np.cross(du, dw)
            return c / float(np.linalg.norm(c))

        mob_s = ParametricSurface(_mobius, u_range=(0, 2 * math.pi), v_range=(-0.44, 0.44), resolution=(64, 10), color=C_PURPLE, opacity=0.58)
        mob_c = ParametricCurve(lambda u: _mobius(u, 0.0), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=2.6)
        u_trk = ValueTracker(0.0)
        p_start = _mobius(0.0, 0.0)
        n_start_arr = arrow_3d_gl(p_start, p_start + 0.85 * _mobius_n(0.0), color=C_GREEN, shaft_radius=0.032, tip_radius=0.078, tip_height=0.20, buff=0.02)
        n_start_arr.deactivate_depth_test()

        def _mob_rig() -> Group:
            u = float(u_trk.get_value())
            pt = _mobius(u, 0.0)
            nv = _mobius_n(u)
            col = C_RED if u > 1.75 * math.pi else C_GOLD
            a = arrow_3d_gl(pt, pt + 0.85 * nv, color=col, shaft_radius=0.036, tip_radius=0.086, tip_height=0.21, buff=0.02)
            d = _make_dot_gl(pt, WHITE, 0.068)
            g = Group(a, d)
            g.deactivate_depth_test()
            return g

        mr_init = _mob_rig()
        mr_dyn = always_redraw(_mob_rig)
        hud_m = _make_hud(
            r"前提警报：为何要求可定向？",
            r"N(2\pi) = -N(0) \neq N(0)",
            r"莫比乌斯带：局部处处可定义 $N$",
            r"绕中心圆一圈后，法向量反向！",
            r"无整体连续高斯映射 $N: S\to S^2$",
            C_RED,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_RED,
        )
        cap2 = make_caption_gl(r"回顾 §2-6：莫比乌斯带虽然局部能定义 $N$，但绕行一圈后红箭与出发时的绿箭完全相反——整体高斯映射要求曲面可定向！")
        self.play(FadeIn(hud_m), FadeIn(cap2), FadeIn(mob_s), ShowCreation(mob_c), FadeIn(n_start_arr), FadeIn(mr_init), run_time=0.85)
        self.remove(mr_init)
        self.add(mr_dyn)
        self.play(u_trk.animate.set_value(2.0 * math.pi), run_time=2.8, rate_func=smooth)
        self.wait(1.65)
        _fade_out_all(self, run_time=0.45)


# ===========================================================================
# Act 4: 3D 实景 — 四类经典曲面的高斯像与定向翻转（保定向 vs 坍缩 vs 反定向！）
# ===========================================================================
class Act4ClassicMaps3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"四、3D 实景：四类经典曲面的高斯像 $N(S)$")
        self.frame.reorient(-8, 66, 0, center=np.array([0.0, 0.0, 0.08]), height=6.4)
        self.play(FadeIn(header), run_time=0.30)

        c_L = np.array([-2.38, 0.0, -0.22])
        c_R = np.array([2.38, 0.0, -0.10])
        r_s2 = 1.24

        # ---- Stage 1: Sphere (CCW loop -> CCW loop, orientation preserving!) ----
        def _sph_L(th: float, ph: float) -> np.ndarray:
            return c_L + 1.18 * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

        s1_L = ParametricSurface(_sph_L, u_range=(0.01, math.pi - 0.01), v_range=(0, 2 * math.pi), resolution=(24, 36), color=C_GREEN, opacity=0.36)
        s1_L.deactivate_depth_test()
        s1_R = _build_gauss_sphere(c_R, r_s2)
        loop_L1 = ParametricCurve(lambda t: _sph_L(0.62, t), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=3.6)
        loop_R1 = ParametricCurve(lambda t: c_R + r_s2 * np.array([math.sin(0.62) * math.cos(t), math.sin(0.62) * math.sin(t), math.cos(0.62)]), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=3.6)
        # Direction arrows on FRONT arc (ph near -pi/2) so BOTH clearly point screen-right (CCW)!
        ph_a, ph_b = -0.5 * math.pi - 0.34, -0.5 * math.pi + 0.34
        a_L1 = arrow_3d_gl(_sph_L(0.62, ph_a), _sph_L(0.62, ph_b), color=C_RED, shaft_radius=0.032, tip_radius=0.085, tip_height=0.22, buff=0.0)
        a_R1 = arrow_3d_gl(
            c_R + r_s2 * np.array([math.sin(0.62) * math.cos(ph_a), math.sin(0.62) * math.sin(ph_a), math.cos(0.62)]),
            c_R + r_s2 * np.array([math.sin(0.62) * math.cos(ph_b), math.sin(0.62) * math.sin(ph_b), math.cos(0.62)]),
            color=C_RED, shaft_radius=0.032, tip_radius=0.085, tip_height=0.22, buff=0.0,
        )
        Group(a_L1, a_R1).deactivate_depth_test()
        t1 = ValueTracker(0.0)
        d_L1 = always_redraw(lambda: _make_dot_gl(_sph_L(0.62, t1.get_value()), C_GOLD, 0.085))
        d_R1 = always_redraw(lambda: _make_dot_gl(c_R + r_s2 * np.array([math.sin(0.62) * math.cos(t1.get_value()), math.sin(0.62) * math.sin(t1.get_value()), math.cos(0.62)]), C_GOLD, 0.085))

        bn1 = _make_top_banner_gl(r"例 2 · 球面 $S^2_r$（外法向）：$N(p)=p/r$", r"逆时针金圈 $\longrightarrow$ 逆时针金圈！保定向，$\det(dN_p)=+1/r^2 > 0$", C_GREEN)
        lbL1 = _make_stage_label_gl(r"球面 $S^2_r$（CCW）", -2.95, -2.78, C_GREEN)
        lbR1 = _make_stage_label_gl(r"像：整张 $S^2$（同向 CCW!）", 2.95, -2.78, C_GOLD)
        cap1 = make_caption_gl(r"球面（外法向）：左侧逆时针绕小圈，右侧高斯球上的像也同步逆时针绕行——保持定向（$K>0$）！")
        self.play(FadeIn(bn1), FadeIn(lbL1), FadeIn(lbR1), FadeIn(cap1), FadeIn(s1_L), FadeIn(s1_R), ShowCreation(loop_L1), ShowCreation(loop_R1), FadeIn(a_L1), FadeIn(a_R1), run_time=0.85)
        self.add(d_L1, d_R1)
        self.play(t1.animate.set_value(2.0 * math.pi), run_time=2.2, rate_func=smooth)
        self.wait(0.75)
        d_L1.clear_updaters()
        d_R1.clear_updaters()
        self.play(FadeOut(Group(bn1, lbL1, lbR1, cap1, s1_L, loop_L1, loop_R1, a_L1, a_R1, d_L1, d_R1)), run_time=0.38)

        # ---- Stage 2: Cylinder (maps onto equator only!) ----
        cyl_L = ParametricSurface(lambda u, z: c_L + np.array([0.98 * math.cos(u), 0.98 * math.sin(u), z]), u_range=(0, 2 * math.pi), v_range=(-0.90, 0.90), resolution=(36, 10), color=C_TEAL, opacity=0.40)
        cyl_eq_L = ParametricCurve(lambda u: c_L + np.array([0.98 * math.cos(u), 0.98 * math.sin(u), 0.0]), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=3.6)
        cyl_rul_L = Line(c_L + np.array([0.98, 0.0, -0.90]), c_L + np.array([0.98, 0.0, 0.90]), color=C_RED, stroke_width=4.4)
        cyl_n_arrs = Group(*[
            arrow_3d_gl(c_L + np.array([0.98, 0.0, zz]), c_L + np.array([1.66, 0.0, zz]), color=C_GREEN, shaft_radius=0.024, tip_radius=0.062, tip_height=0.16, buff=0.02)
            for zz in (-0.65, 0.0, 0.65)
        ])
        cyl_eq_R = ParametricCurve(lambda u: c_R + r_s2 * np.array([math.cos(u), math.sin(u), 0.0]), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=4.6)
        cyl_pt_R = _make_dot_gl(c_R + np.array([r_s2, 0.0, 0.0]), C_RED, 0.105)
        Group(cyl_n_arrs, cyl_pt_R).deactivate_depth_test()

        bn2 = _make_top_banner_gl(r"例 3 · 圆柱面 $x^2+y^2=R^2$：像坍缩为一维赤道！", r"整条红母线 $\mapsto$ 单个红点（$dN(e_z)=0$）；面积坍缩为 $0$（$K=0$）", C_TEAL)
        lbL2 = _make_stage_label_gl(r"圆柱面（母线法向不变）", -2.95, -2.78, C_TEAL)
        lbR2 = _make_stage_label_gl(r"像：仅赤道圆 $S^1$", 2.95, -2.78, C_GOLD)
        cap2 = make_caption_gl(r"圆柱面：沿红色竖直母线移动时法向量完全不变，整条母线压成 $S^2$ 赤道上的一个红点，像面积为零（$K=0$）！")
        self.play(FadeIn(bn2), FadeIn(lbL2), FadeIn(lbR2), FadeIn(cap2), FadeIn(cyl_L), ShowCreation(cyl_eq_L), ShowCreation(cyl_rul_L), FadeIn(cyl_n_arrs), ShowCreation(cyl_eq_R), FadeIn(cyl_pt_R), run_time=0.95)
        self.wait(1.85)
        self.play(FadeOut(Group(bn2, lbL2, lbR2, cap2, cyl_L, cyl_eq_L, cyl_rul_L, cyl_n_arrs, cyl_eq_R, cyl_pt_R)), run_time=0.38)

        # ---- Stage 3: True 1:1 Hyperbolic paraboloid z = y^2 - x^2 (CCW -> CW reversal + twisting normal!) ----
        sc_h = 0.96

        def _sad_p(x: float, y: float) -> np.ndarray:
            return c_L + sc_h * np.array([x, y, y * y - x * x])

        def _sad_n(x: float, y: float) -> np.ndarray:
            # Exact unit upward normal for z = y^2 - x^2 -> (2x, -2y, 1)/W
            raw = np.array([2.0 * x, -2.0 * y, 1.0])
            return raw / float(np.linalg.norm(raw))

        sad_s = ParametricSurface(_sad_p, u_range=(-0.96, 0.96), v_range=(-0.96, 0.96), resolution=(28, 28), color=C_BLUE, opacity=0.30)
        sad_s.deactivate_depth_test()
        sad_wire = Group()
        for g0 in np.linspace(-0.96, 0.96, 5):
            sad_wire.add(ParametricCurve(lambda s, k=g0: _sad_p(s, k), t_range=(-0.96, 0.96, 0.12), color=C_BLUE_LIGHT, stroke_width=0.85, stroke_opacity=0.38))
            sad_wire.add(ParametricCurve(lambda s, k=g0: _sad_p(k, s), t_range=(-0.96, 0.96, 0.12), color=C_BLUE_LIGHT, stroke_width=0.85, stroke_opacity=0.38))
        # Straight asymptotic line y = x (z = 0 identically!) with 5 twisting green normals!
        asym_line = Line(_sad_p(-0.92, -0.92), _sad_p(0.92, 0.92), color=C_PURPLE, stroke_width=4.0)
        twist_arrs = Group(*[
            arrow_3d_gl(_sad_p(s, s), _sad_p(s, s) + 0.72 * _sad_n(s, s), color=C_GREEN, shaft_radius=0.022, tip_radius=0.056, tip_height=0.14, buff=0.02)
            for s in (-0.80, -0.40, 0.0, 0.40, 0.80)
        ])
        r0 = 0.52
        loop_L3 = ParametricCurve(lambda t: _sad_p(r0 * math.cos(t), r0 * math.sin(t)), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=3.6)
        loop_R3 = ParametricCurve(lambda t: c_R + r_s2 * _sad_n(r0 * math.cos(t), r0 * math.sin(t)), t_range=(0, 2 * math.pi, 0.08), color=C_RED, stroke_width=3.6)
        # Front-facing arc arrows: left at t=-pi/2 points RIGHT (-> CCW); right at t=+pi/2 (front of S^2 since N_y=-2y<0!) points LEFT (<- CW)!
        tL_a, tL_b = -0.5 * math.pi - 0.34, -0.5 * math.pi + 0.34
        tR_a, tR_b = 0.5 * math.pi - 0.34, 0.5 * math.pi + 0.34
        a_L3 = arrow_3d_gl(_sad_p(r0 * math.cos(tL_a), r0 * math.sin(tL_a)), _sad_p(r0 * math.cos(tL_b), r0 * math.sin(tL_b)), color=C_GOLD, shaft_radius=0.032, tip_radius=0.085, tip_height=0.22, buff=0.0)
        a_R3 = arrow_3d_gl(c_R + r_s2 * _sad_n(r0 * math.cos(tR_a), r0 * math.sin(tR_a)), c_R + r_s2 * _sad_n(r0 * math.cos(tR_b), r0 * math.sin(tR_b)), color=C_RED, shaft_radius=0.032, tip_radius=0.085, tip_height=0.22, buff=0.0)
        Group(twist_arrs, a_L3, a_R3).deactivate_depth_test()

        t3 = ValueTracker(0.0)
        d_L3 = always_redraw(lambda: _make_dot_gl(_sad_p(r0 * math.cos(t3.get_value()), r0 * math.sin(t3.get_value())), C_GOLD, 0.088))
        d_R3 = always_redraw(lambda: _make_dot_gl(c_R + r_s2 * _sad_n(r0 * math.cos(t3.get_value()), r0 * math.sin(t3.get_value())), C_RED, 0.088))

        bn3 = _make_top_banner_gl(r"例 4 · 马鞍面 $z=y^2-x^2$：高斯映射反转定向！", r"逆时针金圈 $\longrightarrow$ 顺时针红圈（$\det dN_0=-4<0$）！且紫直线 $y=x$ 上绿法箭横向扭转！", C_RED)
        lbL3 = _make_stage_label_gl(r"马鞍面（逆时针 CCW $\to$）", -2.95, -2.78, C_GOLD)
        lbR3 = _make_stage_label_gl(r"高斯像（$\leftarrow$ 顺时针 CW!）", 2.95, -2.78, C_RED)
        cap3 = make_caption_gl(r"震撼对比！马鞍面左侧金圈前缘向右（逆时针），右侧红圈前缘向左（顺时针，$K<0$）！紫直线 $y=x$ 上绿法箭横向扭转！")
        self.play(FadeIn(bn3), FadeIn(lbL3), FadeIn(lbR3), FadeIn(cap3), FadeIn(sad_s), FadeIn(sad_wire), ShowCreation(asym_line), FadeIn(twist_arrs), ShowCreation(loop_L3), ShowCreation(loop_R3), FadeIn(a_L3), FadeIn(a_R3), run_time=1.0)
        self.add(d_L3, d_R3)
        self.play(t3.animate.set_value(2.0 * math.pi), run_time=2.8, rate_func=smooth)
        self.wait(1.1)
        d_L3.clear_updaters()
        d_R3.clear_updaters()
        self.play(FadeOut(Group(bn3, lbL3, lbR3, cap3, sad_s, sad_wire, asym_line, twist_arrs, loop_L3, loop_R3, a_L3, a_R3, d_L3, d_R3)), run_time=0.38)

        # ---- Stage 4: Circular cone z = sqrt(x^2+y^2) (latitude circle + singular apex!) ----
        cone_base = c_L + np.array([0.0, 0.0, -0.78])
        cone_s = ParametricSurface(lambda r, ph: cone_base + np.array([r * math.cos(ph), r * math.sin(ph), r]), u_range=(0.04, 1.24), v_range=(0, 2 * math.pi), resolution=(12, 36), color=C_PURPLE, opacity=0.44)
        apex_d = _make_dot_gl(cone_base, C_RED, 0.105)
        lat_R4 = ParametricCurve(lambda ph: c_R + r_s2 * np.array([math.cos(ph) / math.sqrt(2), math.sin(ph) / math.sqrt(2), -1.0 / math.sqrt(2)]), t_range=(0, 2 * math.pi, 0.08), color=C_PURPLE, stroke_width=4.4)
        cone_n = Group(*[
            arrow_3d_gl(cone_base + np.array([0.82 * math.cos(ph), 0.82 * math.sin(ph), 0.82]), cone_base + np.array([0.82 * math.cos(ph), 0.82 * math.sin(ph), 0.82]) + 0.62 * np.array([math.cos(ph) / math.sqrt(2), math.sin(ph) / math.sqrt(2), -1.0 / math.sqrt(2)]), color=C_GREEN, shaft_radius=0.022, tip_radius=0.056, tip_height=0.14, buff=0.02)
            for ph in (0.0, math.pi, 1.28 * math.pi, 1.72 * math.pi)
        ])
        cone_n.deactivate_depth_test()
        bn4 = _make_top_banner_gl(r"例 5 · 圆锥面 $z=\sqrt{x^2+y^2}\,(z>0)$ 与奇异顶点", r"外法向像为纬圆 $z=-1/\sqrt{2}$；红顶点 $(0,0,0)$ 非正则，$N$ 无定义！", C_PURPLE)
        lbL4 = _make_stage_label_gl(r"圆锥（红点奇异）", -2.95, -2.78, C_PURPLE)
        lbR4 = _make_stage_label_gl(r"像：南纬 $45^\circ$ 圆", 2.95, -2.78, C_PURPLE)
        cap4 = make_caption_gl(r"圆锥面（去掉红顶点）的高斯像是一条纬圆 $z=-1/\sqrt{2}$（$K=0$）；顶点处法向跳变，故必须剔除奇异点！")
        self.play(FadeIn(bn4), FadeIn(lbL4), FadeIn(lbR4), FadeIn(cap4), FadeIn(cone_s), FadeIn(apex_d), FadeIn(cone_n), ShowCreation(lat_R4), run_time=0.90)
        self.wait(1.9)
        _fade_out_all(self, run_time=0.45)


# ===========================================================================
# Act 7: 3D 实景 — Meusnier 倾斜截平面族 (R=5, p=(3,0,4), 停转定格 3-4-5 纬圆!)
# ===========================================================================
class Act7MeusnierSections3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"七、3D 实景：Meusnier 截平面族与泰勒斯圆")
        ctr = np.array([0.0, 0.0, 0.05])
        self.frame.reorient(-10, 66, 0, center=_screen_shifted_center(ctr, -10, 0.85), height=5.8)

        R = 5.0
        sc = 0.35  # 1 math unit = 0.35 scene units -> visual sphere radius = 1.75 (true 1:1 isotropic!)
        p_math = np.array([3.0, 0.0, 4.0])
        p_vis = sc * p_math
        n_in = np.array([-3.0 / 5.0, 0.0, -4.0 / 5.0])  # unit inward normal at p
        t_mer = np.array([-4.0 / 5.0, 0.0, 3.0 / 5.0])  # orthogonal unit vector in xz-plane
        v_tan = np.array([0.0, 1.0, 0.0])               # fixed tangent direction along +y

        def _sph(th: float, ph: float) -> np.ndarray:
            return sc * R * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

        sph_s = ParametricSurface(_sph, u_range=(0.01, math.pi - 0.01), v_range=(0, 2 * math.pi), resolution=(28, 42), color=C_BLUE, opacity=0.17)
        sph_s.deactivate_depth_test()
        wire = Group()
        for lat in (-30, 0, 30, 60):
            tt = math.radians(90 - lat)
            wire.add(ParametricCurve(lambda ph, a=tt: _sph(a, ph), t_range=(0, 2 * math.pi, 0.12), color=C_BLUE_LIGHT, stroke_width=0.72, stroke_opacity=0.25))
        for lon in (0, math.pi / 2):
            wire.add(ParametricCurve(lambda tt, b=lon: _sph(tt, b), t_range=(0, 2 * math.pi, 0.12), color=C_BLUE_LIGHT, stroke_width=0.72, stroke_opacity=0.25))

        # Fixed Thales circle in xz-plane (diameter OP, center = (1.5, 0, 2.0), radius = 2.5)
        thales_3d = ParametricCurve(
            lambda a: sc * (np.array([1.5, 0.0, 2.0]) + 2.5 * np.array([math.cos(a), 0.0, math.sin(a)])),
            t_range=(0, 2 * math.pi, 0.08),
            color=C_PURPLE,
            stroke_width=2.6,
            stroke_opacity=0.88,
        )
        # Fixed reference points & tangent line
        dot_o = _make_dot_gl(np.zeros(3), WHITE, 0.065)
        dot_p = _make_dot_gl(p_vis, C_GOLD, 0.095)
        tan_line = Line(p_vis - 1.15 * v_tan, p_vis + 1.15 * v_tan, color=WHITE, stroke_width=2.4, stroke_opacity=0.80)
        arr_N = arrow_3d_gl(p_vis, p_vis + 1.05 * n_in, color=C_GREEN, shaft_radius=0.032, tip_radius=0.078, tip_height=0.20, buff=0.02)
        arr_v = arrow_3d_gl(p_vis, p_vis + 0.85 * v_tan, color=C_GOLD, shaft_radius=0.026, tip_radius=0.066, tip_height=0.17, buff=0.02)
        op_line = Line(np.zeros(3), p_vis, color=C_GREEN, stroke_width=1.8, stroke_opacity=0.65)
        Group(arr_N, arr_v, tan_line, op_line).deactivate_depth_test()

        th_trk = ValueTracker(0.0)

        def _build_section() -> Group:
            th = float(th_trk.get_value())
            d_in = math.cos(th) * n_in + math.sin(th) * t_mer  # principal normal n of oblique section!
            r_th = R * math.cos(th)
            c_th_vis = p_vis + sc * r_th * d_in

            # Translucent purple cutting plane patch centered near c_th_vis
            hw = 1.62
            hh = 1.62
            plane_poly = Polygon(
                c_th_vis - hw * d_in - hh * v_tan,
                c_th_vis + hw * d_in - hh * v_tan,
                c_th_vis + hw * d_in + hh * v_tan,
                c_th_vis - hw * d_in + hh * v_tan,
                fill_color=C_PURPLE, fill_opacity=0.18, stroke_color=C_PURPLE, stroke_width=1.4,
            )
            # Exact intersection circle
            sec_circ = ParametricCurve(
                lambda a: c_th_vis + sc * r_th * (math.cos(a) * (-d_in) + math.sin(a) * v_tan),
                t_range=(0, 2 * math.pi, 0.08),
                color=C_GOLD,
                stroke_width=4.2,
            )
            rad_seg = Line(p_vis, c_th_vis, color=C_RED, stroke_width=3.2)
            oc_seg = Line(np.zeros(3), c_th_vis, color=C_TEAL, stroke_width=2.0, stroke_opacity=0.78)
            c_dot = _make_dot_gl(c_th_vis, C_RED, 0.085)
            n_crv_arr = arrow_3d_gl(p_vis, p_vis + 0.96 * d_in, color=C_RED, shaft_radius=0.028, tip_radius=0.072, tip_height=0.18, buff=0.02)
            g = Group(plane_poly, oc_seg, rad_seg, sec_circ, n_crv_arr, c_dot)
            g.deactivate_depth_test()
            return g

        sec_init = _build_section()
        sec_dyn = always_redraw(_build_section)

        hud = _make_hud(
            r"球面 $S^2_5$ 在 $p=(3,0,4)$",
            r"k_n = \kappa_\theta \cos\theta = \frac{\cos\theta}{R\cos\theta} = \frac{1}{5}",
            r"绿箭：内法向 $N=(-\tfrac{3}{5},0,-\tfrac{4}{5})$",
            r"红箭：斜截圆主法向 $\mathbf{n}$（倾角 $\theta$）",
            r"紫圆：所有圆心 $C_\theta$ 构成泰勒斯圆！",
            C_GOLD,
            line1_color=C_GREEN,
            line2_color=C_RED,
            verdict_color=C_PURPLE,
        )

        th_eq = tex_gl(r"\theta =", font_size=16, color=C_GOLD)
        nm_th = DecimalNumber(53.1, num_decimal_places=1, font_size=17, color=C_GOLD)
        deg_lbl = tex_gl(r"^\circ", font_size=16, color=C_GOLD)
        nm_cos = DecimalNumber(1.00, num_decimal_places=2, font_size=17, color=C_BLUE_LIGHT)
        nm_r = DecimalNumber(5.00, num_decimal_places=2, font_size=17, color=C_RED)
        nm_kap = DecimalNumber(0.200, num_decimal_places=3, font_size=17, color=C_PURPLE)
        nm_kn = DecimalNumber(0.200, num_decimal_places=3, font_size=17, color=C_GREEN)
        row_th = VGroup(th_eq, nm_th, deg_lbl).arrange(RIGHT, buff=0.05)
        deg_lbl.align_to(nm_th, UP)
        rc_in = VGroup(
            row_th,
            VGroup(tex_gl(r"\cos\theta =", font_size=16, color=C_BLUE_LIGHT), nm_cos).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"r_\theta = 5\cos\theta =", font_size=16, color=C_RED), nm_r).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"\kappa_\theta = 1/r_\theta =", font_size=16, color=C_PURPLE), nm_kap).arrange(RIGHT, buff=0.07),
            VGroup(tex_gl(r"k_n = \kappa_\theta\cos\theta =", font_size=16, color=C_GREEN), nm_kn).arrange(RIGHT, buff=0.07),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.065)
        rc_card = make_card_gl(rc_in, border_color=C_GREEN, pad_x=0.22, pad_y=0.11)
        rc_card.next_to(hud, DOWN, buff=0.16, aligned_edge=LEFT)
        rc_card.fix_in_frame()
        nm_th.set_value(0.0)
        nm_th.set_color(C_GOLD)
        nm_th.next_to(th_eq, RIGHT, buff=0.06)
        nm_th.fix_in_frame()
        deg_lbl.next_to(nm_th, RIGHT, buff=0.02, aligned_edge=UP)
        deg_lbl.fix_in_frame()

        cap = make_caption_gl(r"固定 $p=(3,0,4)$ 与白切线，绕切线旋转紫色截平面：先看 $\theta=0^\circ$ 的法截大圆（$r=5$）！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(rc_card), FadeIn(cap),
            FadeIn(sph_s), FadeIn(wire), ShowCreation(thales_3d),
            FadeIn(op_line), FadeIn(tan_line), FadeIn(arr_N), FadeIn(arr_v),
            FadeIn(dot_o), FadeIn(dot_p), FadeIn(sec_init),
            run_time=1.05,
        )
        self.remove(sec_init)
        self.add(sec_dyn)
        self.bring_to_front(dot_p, arr_N, arr_v)

        def _upd_th(d):
            d.set_value(math.degrees(th_trk.get_value()))
            d.set_color(C_GOLD)
            d.next_to(th_eq, RIGHT, buff=0.06)
            d.fix_in_frame()
            deg_lbl.next_to(d, RIGHT, buff=0.02, aligned_edge=UP)
            deg_lbl.set_color(C_GOLD)
            deg_lbl.fix_in_frame()

        nm_th.add_updater(_upd_th)
        nm_cos.add_updater(lambda d: (d.set_value(math.cos(th_trk.get_value())), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        nm_r.add_updater(lambda d: (d.set_value(R * math.cos(th_trk.get_value())), d.set_color(C_RED), d.fix_in_frame()))
        nm_kap.add_updater(lambda d: (d.set_value(1.0 / (R * math.cos(th_trk.get_value()))), d.set_color(C_PURPLE), d.fix_in_frame()))
        nm_kn.add_updater(lambda d: (d.set_value(0.200), d.set_color(C_GREEN), d.fix_in_frame()))

        self.wait(0.75)
        # Rotate to 36.87 deg (cos=0.80, r=4.00) with synced caption!
        self.play(FadeOut(cap), run_time=0.14)
        cap = make_caption_gl(r"倾斜到勾股角 $\theta\approx 36.9^\circ$（$\cos\theta=0.80$）：截圆缩为 $r=4.00$、$\kappa=0.250$，乘积 $k_n$ 仍 $=0.200$！")
        self.play(FadeIn(cap), th_trk.animate.set_value(math.acos(0.8)), run_time=1.55, rate_func=smooth)
        self.wait(0.85)
        # Rotate to 53.13 deg (cos=0.60, r=3.00, exact horizontal latitude z=4!)
        self.play(FadeOut(cap), run_time=0.14)
        cap = make_caption_gl(r"定格 3-4-5 水平纬圆 $z=4$（$\theta\approx 53.1^\circ,\;\cos\theta=0.60$）：$r=3.00,\;\kappa=0.333$，但 $k_n\equiv 0.200$ 纹丝不动！")
        self.play(FadeIn(cap), th_trk.animate.set_value(math.acos(0.6)), run_time=1.65, rate_func=smooth)
        # Hold steady 2.4s so viewer can pause and check calculator!
        self.wait(2.4)
        # Gentle orbit to reveal 3D Thales circle geometry (keeps plane well inside right margin!)
        self.play(
            self.frame.animate.reorient(-30, 62, 0, center=_screen_shifted_center(ctr, -30, 0.80), height=5.8),
            run_time=2.0, rate_func=smooth,
        )
        self.wait(0.95)
        _fade_out_all(self, run_time=0.45)


# ===========================================================================
# Act 11: 3D 实景 — 环面三色曲率分区 (R=2,r=1) + 猴鞍面平点反例
# ===========================================================================
class Act11TorusAndMonkey3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十一、3D 实景：环面三色分区与猴鞍面反例")
        ctr = np.array([0.0, 0.0, -0.04])
        self.frame.reorient(26, 56, 0, center=_screen_shifted_center(ctr, 26, 0.72), height=5.8)

        # ---- Phase 1: Tri-color Torus (R=2, r=1, inward normal) ----
        R, r, sc = 2.0, 1.0, 0.62

        def _tor(u: float, v: float) -> np.ndarray:
            return ctr + sc * np.array([(R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)])

        def _tor_nin(u: float, v: float) -> np.ndarray:
            return np.array([-math.cos(v) * math.cos(u), -math.cos(v) * math.sin(u), -math.sin(v)])

        # Nearly opaque surfaces with depth test prevent jagged alpha-sorting combs and cleanly hide underside bot_par!
        outer_ell = ParametricSurface(_tor, u_range=(0, 2 * math.pi), v_range=(-0.5 * math.pi, 0.5 * math.pi), resolution=(56, 26), color=C_GREEN, opacity=0.95)
        inner_hyp = ParametricSurface(_tor, u_range=(0, 2 * math.pi), v_range=(0.5 * math.pi, 1.5 * math.pi), resolution=(56, 26), color=C_RED, opacity=0.95)
        top_par = ParametricCurve(lambda u: _tor(u, 0.5 * math.pi) + np.array([0.0, 0.0, 0.015]), t_range=(0, 2 * math.pi, 0.05), color=C_BLUE_LIGHT, stroke_width=4.8)
        bot_par = ParametricCurve(lambda u: _tor(u, -0.5 * math.pi) - np.array([0.0, 0.0, 0.015]), t_range=(0, 2 * math.pi, 0.05), color=C_BLUE_LIGHT, stroke_width=3.2, stroke_opacity=0.65)
        top_par.apply_depth_test()
        bot_par.apply_depth_test()

        # Three concrete sample points placed on VISIBLE camera-facing walls!
        p_out = _tor(-0.08, 0.0)
        n_out = _tor_nin(-0.08, 0.0)
        tp_out = _tangent_patch(p_out - 0.02 * n_out, n_out, half=0.56, color=C_GREEN, opacity=0.34)
        tp_out.set_stroke(width=2.6)
        tp_out.apply_depth_test()
        d_out = _make_dot_gl(p_out, WHITE, 0.082)

        p_top = _tor(1.05, 0.5 * math.pi)
        n_top = _tor_nin(1.05, 0.5 * math.pi)
        tp_top = _tangent_patch(p_top + np.array([0.0, 0.0, 0.02]), n_top, half=0.58, color=C_BLUE_LIGHT, opacity=0.34)
        tp_top.set_stroke(width=2.6)
        tp_top.apply_depth_test()
        d_top = _make_dot_gl(p_top, WHITE, 0.082)

        # Far-side inner hyperbolic wall (u=2.65 faces straight toward camera at theta=26..74 deg!)
        p_in = _tor(2.65, math.pi)
        n_in = _tor_nin(2.65, math.pi)
        tp_in = _tangent_patch(p_in, n_in, half=0.66, color=C_GOLD, opacity=0.34)
        tp_in.set_stroke(width=2.6)
        tp_in.apply_depth_test()
        d_in = _make_dot_gl(p_in, WHITE, 0.086)

        hud_t = _make_hud(
            r"环面 $R=2,\; r=1$（内法向 $N$）",
            r"k_v = 1,\qquad k_u = \frac{\cos v}{2 + \cos v}",
            r"外绿 $v=0$: $k_u=+\tfrac{1}{3},\; K=+\tfrac{1}{3}>0$",
            r"顶蓝 $v=\pm\tfrac{\pi}{2}$: $k_u=0,\; K=0$（抛物圆）",
            r"内红 $v=\pi$: $k_u=-1,\; K=-1<0\,(H=0)$",
            C_GOLD,
            line1_color=C_GREEN,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_RED,
        )
        cap_t = make_caption_gl(r"同一张环面集齐三类点：外侧绿区椭圆（$K>0$），上下亮蓝圆抛物（$K=0$），内侧红区双曲（$K<0$，切面穿过环面）！")
        self.play(
            FadeIn(header), FadeIn(hud_t), FadeIn(cap_t),
            FadeIn(outer_ell), FadeIn(inner_hyp), ShowCreation(top_par), ShowCreation(bot_par),
            run_time=1.05,
        )
        self.play(FadeIn(tp_out), FadeIn(tp_top), FadeIn(tp_in), FadeIn(d_out), FadeIn(d_top), FadeIn(d_in), run_time=0.68)
        self.bring_to_front(d_out, d_top, d_in)
        self.play(
            self.frame.animate.reorient(74, 48, 0, center=_screen_shifted_center(ctr, 74, 0.72), height=5.7),
            run_time=2.6, rate_func=smooth,
        )
        # Stop camera 2.2s for clear numerical readout inspection
        self.wait(2.2)

        self.play(
            FadeOut(Group(outer_ell, inner_hyp, top_par, bot_par, tp_out, d_out, tp_top, d_top, tp_in, d_in, hud_t, cap_t)),
            run_time=0.45,
        )

        # ---- Phase 2: True 1:1 Monkey Saddle z = x^3 - 3 x y^2 (planar point counterexample!) ----
        m_ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(28, 56, 0, center=_screen_shifted_center(m_ctr, 28, 0.72), height=5.4)
        sc_mk = 1.52
        r_mk = 0.96

        def _monkey(rr: float, ph: float) -> np.ndarray:
            x = rr * math.cos(ph)
            y = rr * math.sin(ph)
            z = (rr ** 3) * math.cos(3.0 * ph)
            return m_ctr + sc_mk * np.array([x, y, z])

        # Color the 3 upward ridge sectors green and 3 downward valley sectors red!
        mk_grp = Group()
        for k in range(6):
            p0 = -math.pi / 6.0 + k * (math.pi / 3.0)
            p1 = p0 + math.pi / 3.0
            is_up = (k % 2 == 0)
            sec = ParametricSurface(_monkey, u_range=(0.01, r_mk), v_range=(p0, p1), resolution=(18, 14), color=C_GREEN if is_up else C_RED, opacity=0.80)
            mk_grp.add(sec)

        # Horizontal tangent plane z = 0
        tp_mk = Polygon(
            m_ctr + np.array([-1.65, -1.65, 0.0]),
            m_ctr + np.array([1.65, -1.65, 0.0]),
            m_ctr + np.array([1.65, 1.65, 0.0]),
            m_ctr + np.array([-1.65, 1.65, 0.0]),
            fill_color=C_GOLD, fill_opacity=0.18, stroke_color=C_GOLD, stroke_width=1.5,
        )
        tp_mk.deactivate_depth_test()

        # 3 exact straight intersection rods on z = 0 (true 3D Cylinders so OpenGL never drops a flat stroke!)
        lines_mk = Group()
        rod_len = 2.0 * r_mk * sc_mk
        for ang_deg in (30, 90, 150):
            a = math.radians(ang_deg)
            axis_v = np.array([math.cos(a), math.sin(a), 0.0])
            rod = Cylinder(radius=0.022, height=rod_len, axis=axis_v, color=C_GOLD, opacity=1.0, resolution=(14, 4), shading=(0.0, 0.0, 0.0)).move_to(m_ctr)
            rod.deactivate_depth_test()
            lines_mk.add(rod)

        n0_mk = arrow_3d_gl(m_ctr, m_ctr + np.array([0.0, 0.0, 1.05]), color=C_BLUE_LIGHT, shaft_radius=0.032, tip_radius=0.078, tip_height=0.20, buff=0.02)
        d0_mk = _make_dot_gl(m_ctr, WHITE, 0.088)
        n0_mk.deactivate_depth_test()

        hud_mk = _make_hud(
            r"反例 · 猴鞍面（Monkey Saddle）",
            r"z = x^3 - 3xy^2 = r^3\cos(3\phi)",
            r"二阶偏导全为 $0 \implies dN_0 = 0$",
            r"原点是平点（$k_1=k_2=0$），但绝非平面！",
            r"$3$ 条金线穿过切面：两腿 + 一尾巴！",
            C_PURPLE,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_PURPLE,
        )
        cap_mk = make_caption_gl(r"猴鞍面 $z=x^3-3xy^2$：原点处 $dN_0=0$ 是平点，却被 $3$ 条金线分成 $3$ 座绿脊与 $3$ 条红谷穿过切平面！")
        self.play(FadeIn(hud_mk), FadeIn(cap_mk), FadeIn(mk_grp), FadeIn(tp_mk), FadeIn(lines_mk), FadeIn(n0_mk), FadeIn(d0_mk), run_time=1.05)
        self.bring_to_front(lines_mk, n0_mk, d0_mk)
        self.play(
            self.frame.animate.reorient(96, 54, 0, center=_screen_shifted_center(m_ctr, 96, 0.72), height=5.4),
            run_time=2.8, rate_func=smooth,
        )
        self.wait(1.85)
        _fade_out_all(self, run_time=0.45)


# ===========================================================================
# Act 14: 3D 实景 — 平行切平面 z = ±ε 切割曲面显形 Dupin 标线
# ===========================================================================
class Act14DupinSlices3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十四、3D 实景：平行切面切割显形 Dupin 标线")
        ctr = np.array([0.0, 0.0, 0.30])
        self.frame.reorient(32, 56, 0, center=_screen_shifted_center(ctr, 32, 0.72), height=5.8)
        self.play(FadeIn(header), run_time=0.30)

        # ---- Slice 1: Elliptic paraboloid z = 2 x^2 + 0.5 y^2 (k1=4, k2=1), slice at z = +0.50 -> semi-axes 0.5, 1.0! ----
        sc1 = 1.22
        base1 = np.array([0.0, 0.0, -0.34])

        def _ep(rr: float, ph: float) -> np.ndarray:
            # Elliptic polar so rim is a clean horizontal level curve!
            x = rr * 0.5 * math.cos(ph)
            y = rr * 1.0 * math.sin(ph)
            z = 0.5 * rr * rr
            return base1 + sc1 * np.array([x, y, z])

        ep_s = ParametricSurface(_ep, u_range=(0.01, 1.42), v_range=(0, 2 * math.pi), resolution=(20, 40), color=C_GREEN, opacity=0.42)
        eps1 = ValueTracker(0.95)  # animate from 0.95 down to 0.50 (rr=1.0 -> exact semi-axes 0.5 & 1.0!)

        def _ep_slice() -> Group:
            zv = float(eps1.get_value())
            rr = math.sqrt(2.0 * zv)
            pl = Polygon(
                base1 + sc1 * np.array([-0.86, -1.32, zv]),
                base1 + sc1 * np.array([0.86, -1.32, zv]),
                base1 + sc1 * np.array([0.86, 1.32, zv]),
                base1 + sc1 * np.array([-0.86, 1.32, zv]),
                fill_color=C_GOLD, fill_opacity=0.22, stroke_color=C_GOLD, stroke_width=1.6,
            )
            crv = ParametricCurve(lambda ph: _ep(rr, ph), t_range=(0, 2 * math.pi, 0.06), color=C_GOLD, stroke_width=4.6)
            g = Group(pl, crv)
            g.deactivate_depth_test()
            return g

        ep_init = _ep_slice()
        ep_dyn = always_redraw(_ep_slice)
        hud1 = _make_hud(
            r"① 椭圆点：$z = 2x^2 + \tfrac{1}{2}y^2$",
            r"k_1 = 4,\;\; k_2 = 1,\;\; z = \varepsilon = 0.5",
            r"截线：$4x^2 + y^2 = 1$（精确 $1:2$ 椭圆！）",
            r"短半轴 $\tfrac{1}{2}$（沿更弯的 $x$ 轴）",
            r"$z=-\varepsilon$ 无交线 · $0$ 条渐近方向",
            C_GREEN,
            line1_color=C_GOLD,
            line2_color=C_RED,
            verdict_color=C_GREEN,
        )
        cap1 = make_caption_gl(r"椭圆抛物面 $z=2x^2+\frac{1}{2}y^2$：金色水平切面降到 $z=0.5$ 时，正好切出半轴 $\frac{1}{2}$ 与 $1$ 的标准 Dupin 椭圆！")
        self.play(FadeIn(hud1), FadeIn(cap1), FadeIn(ep_s), FadeIn(ep_init), run_time=0.85)
        self.remove(ep_init)
        self.add(ep_dyn)
        self.play(eps1.animate.set_value(0.50), run_time=1.55, rate_func=smooth)
        self.wait(1.45)
        ep_dyn.clear_updaters()
        self.play(FadeOut(Group(ep_s, ep_dyn, hud1, cap1)), run_time=0.38)

        # ---- Slice 2: Parabolic cylinder z = 2 x^2 (k1=4, k2=0), slice at z = 0.50 -> x = ±0.5! ----
        self.frame.reorient(54, 54, 0, center=_screen_shifted_center(ctr, 54, 0.72), height=5.8)
        pc_s = ParametricSurface(lambda x, y: base1 + sc1 * np.array([x, y, 2.0 * x * x]), u_range=(-0.78, 0.78), v_range=(-1.16, 1.16), resolution=(26, 14), color=C_BLUE_LIGHT, opacity=0.42)
        pc_rims = Group(
            ParametricCurve(lambda x: base1 + sc1 * np.array([x, -1.16, 2.0 * x * x]), t_range=(-0.78, 0.78, 0.06), color=C_BLUE_LIGHT, stroke_width=2.0, stroke_opacity=0.75),
            ParametricCurve(lambda x: base1 + sc1 * np.array([x, 1.16, 2.0 * x * x]), t_range=(-0.78, 0.78, 0.06), color=C_BLUE_LIGHT, stroke_width=2.0, stroke_opacity=0.75),
        )
        pl2 = Polygon(
            base1 + sc1 * np.array([-0.92, -1.26, 0.50]),
            base1 + sc1 * np.array([0.92, -1.26, 0.50]),
            base1 + sc1 * np.array([0.92, 1.26, 0.50]),
            base1 + sc1 * np.array([-0.92, 1.26, 0.50]),
            fill_color=C_GOLD, fill_opacity=0.22, stroke_color=C_GOLD, stroke_width=1.6,
        )
        ln2_a = Line(base1 + sc1 * np.array([0.50, -1.16, 0.50]), base1 + sc1 * np.array([0.50, 1.16, 0.50]), color=C_GOLD, stroke_width=4.8)
        ln2_b = Line(base1 + sc1 * np.array([-0.50, -1.16, 0.50]), base1 + sc1 * np.array([-0.50, 1.16, 0.50]), color=C_GOLD, stroke_width=4.8)
        Group(pl2, ln2_a, ln2_b).deactivate_depth_test()
        hud2 = _make_hud(
            r"② 抛物点：$z = 2x^2$（抛物柱面）",
            r"k_1 = 4,\;\; k_2 = 0,\;\; z = 0.5",
            r"截线：$4x^2 = 1 \implies x = \pm \tfrac{1}{2}$",
            r"一对平行金线，沿 $y$ 轴无限延伸",
            r"恰有 $1$ 条渐近方向（母线 $y$ 轴）",
            C_BLUE_LIGHT,
            line1_color=C_GOLD,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_BLUE_LIGHT,
        )
        cap2 = make_caption_gl(r"抛物柱面 $z=2x^2$：$y$ 方向主曲率为 $0$，切面 $z=0.5$ 精准切出两条平行直线 $x=\pm\frac{1}{2}$！")
        self.play(FadeIn(hud2), FadeIn(cap2), FadeIn(pc_s), FadeIn(pc_rims), FadeIn(pl2), ShowCreation(ln2_a), ShowCreation(ln2_b), run_time=0.95)
        self.wait(1.75)
        self.play(FadeOut(Group(pc_s, pc_rims, pl2, ln2_a, ln2_b, hud2, cap2)), run_time=0.38)

        # ---- Slice 3: True 1:1 Hyperbolic paraboloid z = y^2 - x^2 (k1=2, k2=-2), BOTH z = ±0.36 + z = 0 asymptotes! ----
        sc3 = 1.18
        b3 = np.array([0.0, 0.0, 0.04])
        self.frame.reorient(34, 54, 0, center=_screen_shifted_center(b3, 34, 0.72), height=5.8)

        dom = 1.04
        sad3 = ParametricSurface(lambda x, y: b3 + sc3 * np.array([x, y, y * y - x * x]), u_range=(-dom, dom), v_range=(-dom, dom), resolution=(30, 30), color=C_PURPLE, opacity=0.34)
        sad3.deactivate_depth_test()
        eps_v = 0.36
        zv3 = eps_v
        a_h = math.sqrt(eps_v)  # 0.60
        t_max = math.acosh(dom / a_h)

        pl_up = Polygon(
            b3 + sc3 * np.array([-1.18, -1.18, zv3]),
            b3 + sc3 * np.array([1.18, -1.18, zv3]),
            b3 + sc3 * np.array([1.18, 1.18, zv3]),
            b3 + sc3 * np.array([-1.18, 1.18, zv3]),
            fill_color=C_RED, fill_opacity=0.16, stroke_color=C_RED, stroke_width=1.4,
        )
        pl_dn = Polygon(
            b3 + sc3 * np.array([-1.18, -1.18, -zv3]),
            b3 + sc3 * np.array([1.18, -1.18, -zv3]),
            b3 + sc3 * np.array([1.18, 1.18, -zv3]),
            b3 + sc3 * np.array([-1.18, 1.18, -zv3]),
            fill_color=C_BLUE_LIGHT, fill_opacity=0.16, stroke_color=C_BLUE_LIGHT, stroke_width=1.4,
        )
        # Upper red hyperbola: y^2 - x^2 = 0.36 -> y = ±0.6 cosh t, x = 0.6 sinh t
        hyp_up1 = ParametricCurve(lambda t: b3 + sc3 * np.array([a_h * math.sinh(t), a_h * math.cosh(t), zv3]), t_range=(-t_max, t_max, 0.06), color=C_RED, stroke_width=4.6)
        hyp_up2 = ParametricCurve(lambda t: b3 + sc3 * np.array([a_h * math.sinh(t), -a_h * math.cosh(t), zv3]), t_range=(-t_max, t_max, 0.06), color=C_RED, stroke_width=4.6)
        # Lower blue hyperbola: x^2 - y^2 = 0.36 -> x = ±0.6 cosh t, y = 0.6 sinh t
        hyp_dn1 = ParametricCurve(lambda t: b3 + sc3 * np.array([a_h * math.cosh(t), a_h * math.sinh(t), -zv3]), t_range=(-t_max, t_max, 0.06), color=C_BLUE_LIGHT, stroke_width=4.6)
        hyp_dn2 = ParametricCurve(lambda t: b3 + sc3 * np.array([-a_h * math.cosh(t), a_h * math.sinh(t), -zv3]), t_range=(-t_max, t_max, 0.06), color=C_BLUE_LIGHT, stroke_width=4.6)
        # Exact z=0 orthogonal asymptotic lines y = ±x!
        as_1 = Line(b3 + sc3 * np.array([-dom, -dom, 0.0]), b3 + sc3 * np.array([dom, dom, 0.0]), color=C_GOLD, stroke_width=4.6)
        as_2 = Line(b3 + sc3 * np.array([-dom, dom, 0.0]), b3 + sc3 * np.array([dom, -dom, 0.0]), color=C_GOLD, stroke_width=4.6)
        Group(pl_up, pl_dn, hyp_up1, hyp_up2, hyp_dn1, hyp_dn2, as_1, as_2).deactivate_depth_test()

        hud3 = _make_hud(
            r"③ 双曲点：$z = y^2 - x^2$",
            r"k_1 = 2,\;\; k_2 = -2,\;\; z = \pm 0.36",
            r"上红面 $z=+0.36$: $y^2-x^2=0.36$",
            r"下蓝面 $z=-0.36$: $x^2-y^2=0.36$",
            r"$z=0$ 正交金线：$y=\pm x$（渐近线!）",
            C_RED,
            line1_color=C_RED,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_GOLD,
        )
        cap3 = make_caption_gl(r"双曲抛物面 $z=y^2-x^2$：上下两张平行切面分别切出红、蓝共轭双曲线，夹在中间的 $z=0$ 切出两条正交金色渐近直线！")
        self.play(FadeIn(hud3), FadeIn(cap3), FadeIn(sad3), run_time=0.75)
        self.play(FadeIn(pl_up), ShowCreation(hyp_up1), ShowCreation(hyp_up2), run_time=0.75)
        self.play(FadeIn(pl_dn), ShowCreation(hyp_dn1), ShowCreation(hyp_dn2), run_time=0.75)
        self.play(ShowCreation(as_1), ShowCreation(as_2), run_time=0.65)
        self.play(
            self.frame.animate.reorient(92, 42, 0, center=_screen_shifted_center(b3, 92, 0.72), height=5.8),
            run_time=2.5, rate_func=smooth,
        )
        self.wait(1.9)
        _fade_out_all(self, run_time=0.45)
