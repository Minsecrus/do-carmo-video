r"""
do Carmo《曲线与曲面的微分几何》 §2-8 面积的几何定义 — ManimGL OpenGL GPU 3D 幕（共 4 幕）
- Act3SchwarzLantern3DGL:  单位圆柱内接 3D 施瓦茨灯笼：(n=6, m=6 -> 18 -> 36) 手风琴狂褶与法向侧倾对比
- Act6TangentProj3DGL:     do Carmo 切平面正交投影构造：2x2 -> 4x4 -> 6x6 金色切面鳞片逐步贴合曲面
- Act8SphereCap3DGL:       单位球冠 z >= 1-h 实时投影到北极切平面 z=1（定格勾股点 h=0.20 比值 0.900 -> 1.000）
- Act11MinkowskiShell3DGL: Minkowski 管状体积逼近面积：球面 4π + 4/3 πε² 收敛 vs 环面恒等于 12π²！
"""

from __future__ import annotations

import math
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


def _fade_out_all(scene: Scene, run_time: float = 0.48) -> None:
    targets = [m for m in list(scene.mobjects) if m is not scene.frame]
    if targets:
        for m in targets:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in targets], run_time=run_time)


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.08) -> np.ndarray:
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
    t_m = rich_zh_gl(title_s, font_size=16.2, color=col, weight="BOLD") if "$" in title_s else zh_gl(title_s, font_size=16.2, color=col, weight="BOLD")
    v_m = rich_zh_gl(verdict, font_size=14.2, color=v_col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=14.2, color=v_col, weight="BOLD")
    eq_m = rich_zh_gl(eq_s, font_size=15.5, color=WHITE) if "$" in eq_s else tex_gl(eq_s, font_size=19.0, color=WHITE)
    inner = VGroup(
        t_m,
        eq_m,
        rich_zh_gl(line1, font_size=13.3, color=line1_color),
        rich_zh_gl(line2, font_size=13.3, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.095)
    _fit_w_gl(inner, 4.26)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.14)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.082) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


def _schwarz_area(r: float, h: float, m: int, n: int) -> float:
    return 2.0 * n * r * math.sin(math.pi / n) * math.sqrt(h * h + 4.0 * r * r * m * m * (math.sin(math.pi / (2.0 * n)) ** 4))


def _schwarz_tilt_deg(r: float, h: float, m: int, n: int) -> float:
    delta = r * (1.0 - math.cos(math.pi / n))
    return math.degrees(math.atan2(m * delta, h))


def _build_schwarz_mesh(r: float, h: float, m: int, n: int, sc: float, col_up: str, col_dn: str, sw: float) -> tuple[VGroup, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 2*m*n congruent isosceles triangles inscribed in cylinder (R, H) with isotropic scale sc."""
    verts = []
    for j in range(m + 1):
        zj = (j / m - 0.5) * h
        phase = (math.pi / n) if (j % 2 == 1) else 0.0
        ring = []
        for k in range(n):
            ang = 2.0 * math.pi * k / n + phase
            ring.append(sc * np.array([r * math.cos(ang), r * math.sin(ang), zj]))
        verts.append(ring)

    tris = VGroup()
    sample_c = np.zeros(3)
    sample_nu = np.array([1.0, 0.0, 0.0])
    sample_nr = np.array([1.0, 0.0, 0.0])
    j_mid = m // 2
    if j_mid % 2 == 1:
        j_mid = max(0, j_mid - 1)

    for j in range(m):
        for k in range(n):
            kn = (k + 1) % n
            if j % 2 == 0:
                a1, b1, c1 = verts[j][k], verts[j][kn], verts[j + 1][k]
                a2, b2, c2 = verts[j + 1][k], verts[j][kn], verts[j + 1][kn]
            else:
                a1, b1, c1 = verts[j][k], verts[j][kn], verts[j + 1][kn]
                a2, b2, c2 = verts[j + 1][k], verts[j][k], verts[j + 1][kn]
            so_up = 0.28 if m >= 30 else 0.70
            so_dn = 0.24 if m >= 30 else 0.66
            p_up = Polygon(a1, b1, c1, fill_color=col_up, fill_opacity=0.68, stroke_color=WHITE, stroke_width=sw, stroke_opacity=so_up)
            p_dn = Polygon(a2, b2, c2, fill_color=col_dn, fill_opacity=0.64, stroke_color=WHITE, stroke_width=sw, stroke_opacity=so_dn)
            tris.add(p_up, p_dn)
            # Sample complementary p_dn (base on upper ring, apex on lower ring) so outward normal genuinely pitches UP (+z)!
            if j == j_mid and k == 0:
                sample_c = (a2 + b2 + c2) / 3.0
                raw_n = np.cross(b2 - a2, c2 - a2)
                nrm = float(np.linalg.norm(raw_n))
                nu = raw_n / nrm if nrm > 1e-8 else np.array([1.0, 0.0, 0.0])
                # Orient outward (positive radial dot product)
                rad = np.array([sample_c[0], sample_c[1], 0.0])
                rad_u = rad / float(np.linalg.norm(rad))
                if float(np.dot(nu, rad_u)) < 0.0:
                    nu = -nu
                sample_nu = nu
                sample_nr = rad_u
    return tris, sample_c, sample_nu, sample_nr


# ===========================================================================
# Act 3: 3D 震撼核心幕 — 单位圆柱内接施瓦茨灯笼 (n=6, m=6 -> 18 -> 36)
# ===========================================================================
class Act3SchwarzLantern3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"三、3D 实景：施瓦茨灯笼狂褶与法向侧倾")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(26, 66, 0, center=_screen_shifted_center(ctr, 26, 1.12), height=5.8)
        self.play(FadeIn(header), run_time=0.34)

        R, H, sc = 1.0, 1.0, 1.56  # True 1:1 isotropic scale so tilt angle theta is geometrically exact!
        # Subtle wireframe reference cylinder (top & bottom circles + vertical outlines)
        cyl_ref = Group()
        for z0 in (-0.5 * H, +0.5 * H):
            cyl_ref.add(ParametricCurve(lambda u, zz=z0: sc * np.array([R * np.cos(u), R * np.sin(u), zz]), t_range=(0, 2 * np.pi, 0.06), color=C_BLUE_LIGHT, stroke_width=2.0, stroke_opacity=0.65))
        for u0 in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            cyl_ref.add(ParametricCurve(lambda z, uu=u0: sc * np.array([R * np.cos(uu), R * np.sin(uu), z]), t_range=(-0.5 * H, 0.5 * H, 0.25), color=C_BLUE_LIGHT, stroke_width=0.75, stroke_opacity=0.28))

        stages = [
            (6, 6, C_TEAL, C_BLUE, 1.25, C_GREEN, r"良态剖分：$m = n = 6$（72 个三角形）", r"先看 $n=6, m=6$：折纸灯笼面积 $7.70$（真面积 $2\pi\approx 6.28$），紫箭 $\nu_\Delta$ 仍较接近绿箭 $N$！"),
            (6, 18, C_GOLD, C_BLUE, 0.86, C_GOLD, r"加密竖层：$n=6,\; m=18$（216 个三角形）", r"保持 $n=6$ 把竖层加密到 $m=18$：面积飙升到 $15.66$（约 $2.49\times$ 真面积），紫箭 $\nu_\Delta$ 显著上翘！"),
            (6, 36, C_RED, C_GOLD, 0.42, C_RED, r"临界狂褶：$n=6,\; m=n^2=36$（432 个三角形）", r"加密到 $m=n^2=36$：所有顶点都在圆柱上，面积却暴涨到 $29.55$（$4.70\times$！），紫箭 $\nu_\Delta$ 几乎竖直朝上！"),
        ]

        self.play(FadeIn(cyl_ref), run_time=0.45)

        for idx, (n, m, c_up, c_dn, sw, hcol, ttl, cap_txt) in enumerate(stages):
            area_v = _schwarz_area(R, H, m, n)
            tilt_v = _schwarz_tilt_deg(R, H, m, n)
            ratio_v = area_v / (2.0 * math.pi * R * H)
            tris, sc_pt, nu, nr = _build_schwarz_mesh(R, H, m, n, sc, c_up, c_dn, sw)

            arr_nr = arrow_3d_gl(sc_pt, sc_pt + 0.96 * nr, color=C_GREEN, shaft_radius=0.032, tip_radius=0.080, tip_height=0.20, buff=0.02)
            arr_nu = arrow_3d_gl(sc_pt, sc_pt + 0.96 * nu, color=C_PURPLE, shaft_radius=0.034, tip_radius=0.084, tip_height=0.21, buff=0.02)
            pt_d = _make_dot_gl(sc_pt, WHITE, 0.068)
            rig = Group(arr_nr, arr_nu, pt_d)
            rig.deactivate_depth_test()

            hud = _make_hud(
                ttl,
                rf"A_{{{m},{n}}} = {area_v:.2f}\;\;({ratio_v:.2f}\times\,2\pi)",
                r"单位圆柱 $R=1,H=1$，真面积 $2\pi\approx 6.28$",
                rf"绿箭 $N$ 水平 · 紫箭 $\nu_\Delta$ 倾角 $\theta = {tilt_v:.1f}^\circ$",
                r"$\theta$ 越接近 $90^\circ$，面积越失控！" if idx > 0 else r"仅当 $m/n^2\to 0$ 时 $\theta\to 0$！",
                hcol,
                line1_color=C_BLUE_LIGHT,
                line2_color="#DFB6FF",
                verdict_color=hcol,
            )
            cap = make_caption_gl(cap_txt)
            th_a = 22 + idx * 4
            self.frame.reorient(th_a, 66, 0, center=_screen_shifted_center(ctr, th_a, 1.12), height=5.8)
            self.play(FadeIn(hud), FadeIn(cap), FadeIn(tris), FadeIn(rig), run_time=0.85)
            self.bring_to_front(rig)
            self.play(
                self.frame.animate.reorient(th_a + 32, 62, 0, center=_screen_shifted_center(ctr, th_a + 32, 1.12), height=5.7),
                run_time=1.8, rate_func=smooth,
            )
            self.wait(1.35)
            if idx < 2:
                self.play(FadeOut(hud), FadeOut(cap), FadeOut(tris), FadeOut(rig), run_time=0.42)

        _fade_out_all(self, run_time=0.48)


# ===========================================================================
# Act 6: do Carmo 切平面正交投影构造 (2x2 -> 4x4 -> 6x6 金色切面鳞片)
# ===========================================================================
class Act6TangentProj3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"六、3D 实景：切平面正交投影鳞片贴合曲面")
        ctr = np.array([0.0, 0.0, 0.15])
        self.frame.reorient(36, 58, 0, center=_screen_shifted_center(ctr, 36, 1.08), height=5.8)
        self.play(FadeIn(header), run_time=0.34)

        # Clean textbook mental-math paraboloid z = 1 - (x^2 + y^2)/2 on [-1, 1]^2 (isotropic visual scale sc_p)
        k_curv = 0.50
        half = 1.00
        sc_p = 1.24

        def surf_p(u: float, v: float) -> np.ndarray:
            return sc_p * np.array([u, v, 1.0 - k_curv * (u * u + v * v) - 0.12])

        def surf_n(u: float, v: float) -> np.ndarray:
            raw = np.array([2.0 * k_curv * u, 2.0 * k_curv * v, 1.0])
            return raw / float(np.linalg.norm(raw))

        # High-accuracy numerical integral of sqrt(1 + u^2 + v^2) over [-1, 1]^2
        ng = 140
        du = (2.0 * half) / ng
        us = np.linspace(-half + 0.5 * du, half - 0.5 * du, ng)
        uu, vv = np.meshgrid(us, us)
        exact_area = float(np.sum(np.sqrt(1.0 + 4.0 * k_curv * k_curv * (uu * uu + vv * vv))) * du * du)

        base_surf = ParametricSurface(surf_p, u_range=(-half, half), v_range=(-half, half), resolution=(30, 30), color=C_BLUE, opacity=0.30)
        base_surf.deactivate_depth_test()
        self.play(FadeIn(base_surf), run_time=0.55)

        for idx, k_div in enumerate((2, 4, 6)):
            step = (2.0 * half) / k_div
            tiles = VGroup()
            extras = Group()
            proj_sum = 0.0
            # Fine sub-quadrature inside each cell to compute exact Area(pi_i(R_i))!
            sub = 16
            ds = step / sub
            for ix in range(k_div):
                u0 = -half + ix * step
                u1 = u0 + step
                uc = 0.5 * (u0 + u1)
                for iy in range(k_div):
                    v0 = -half + iy * step
                    v1 = v0 + step
                    vc = 0.5 * (v0 + v1)
                    pi = surf_p(uc, vc)
                    ni = surf_n(uc, vc)

                    # Exact Area(pi_i(R_i)) = int_{Q_i} <x_u x x_v, N(p_i)> du dv
                    su = np.linspace(u0 + 0.5 * ds, u1 - 0.5 * ds, sub)
                    sv = np.linspace(v0 + 0.5 * ds, v1 - 0.5 * ds, sub)
                    suu, svv = np.meshgrid(su, sv)
                    # x_u x x_v = (2 k u, 2 k v, 1)
                    dot_val = 2.0 * k_curv * suu * ni[0] + 2.0 * k_curv * svv * ni[1] + ni[2]
                    proj_sum += float(np.sum(np.abs(dot_val)) * ds * ds)

                    # Visually project 4 cell corners orthogonally onto T_{p_i}(S) (slight outward lift 0.02 so gold tiles shine crisply)
                    corners_s = [surf_p(u0, v0), surf_p(u1, v0), surf_p(u1, v1), surf_p(u0, v1)]
                    corners_t = [q - float(np.dot(q - pi, ni)) * ni for q in corners_s]
                    # Inset slightly by 4% so individual tangent tiles visibly show gaps closing as k_div grows!
                    inset = 0.04
                    corners_vis = [pi + (1.0 - inset) * (ct - pi) for ct in corners_t]
                    tiles.add(Polygon(*corners_vis, fill_color=C_GOLD, fill_opacity=0.42, stroke_color=C_GOLD, stroke_width=1.8 if k_div <= 4 else 1.2))
                    if k_div == 2:
                        # Drop orthogonal green lines from inset surface corners flush to golden tile vertices!
                        for u_c, v_c, cv in zip((u0, u1, u1, u0), (v0, v0, v1, v1), corners_vis):
                            ui = uc + (1.0 - inset) * (u_c - uc)
                            vi = vc + (1.0 - inset) * (v_c - vc)
                            cs_i = surf_p(ui, vi)
                            cv_i = cs_i - float(np.dot(cs_i - pi, ni)) * ni
                            extras.add(Line(cs_i, cv_i, color=C_GREEN, stroke_width=1.8))
                        extras.add(arrow_3d_gl(pi, pi + 0.55 * ni, color=C_GREEN, shaft_radius=0.022, tip_radius=0.056, tip_height=0.14, buff=0.01))
                    elif k_div == 4 and (ix in (0, 3) or iy in (0, 3)) and (ix + iy) % 2 == 0:
                        extras.add(arrow_3d_gl(pi, pi + 0.36 * ni, color=C_GREEN, shaft_radius=0.015, tip_radius=0.038, tip_height=0.10, buff=0.01))

            tiles.deactivate_depth_test()
            extras.deactivate_depth_test()
            pct = 100.0 * proj_sum / exact_area
            hud = _make_hud(
                rf"划分 ${k_div}\times {k_div} = {k_div*k_div}$ 块切面投影",
                r"z = 1 - \tfrac{1}{2}(x^2+y^2),\;\;[-1,1]^2",
                rf"精确积分面积 $A_{{\mathrm{{int}}}} = {exact_area:.3f}$",
                rf"投影和 $A(\mathcal{{P}}) = {proj_sum:.3f} < A_{{\mathrm{{int}}}}$",
                rf"占比 ${pct:.2f}\% \longrightarrow 100\%$！",
                C_GOLD if idx < 2 else C_GREEN,
                line1_color=C_BLUE_LIGHT,
                line2_color=C_GOLD,
                verdict_color=C_GREEN if idx == 2 else C_GOLD,
            )
            cap_txt = (
                rf"粗划分 ${k_div}\times{k_div}$：每块 $R_i$ 垂直投影到切平面 $T_{{p_i}}(S)$，投影和 ${proj_sum:.3f}$ 略低于真面积 ${exact_area:.3f}$！"
                if idx == 0
                else (
                    rf"加密到 ${k_div}\times{k_div}$：金色切面鳞片迅速贴合弯曲曲面，占比跃升至 ${pct:.2f}\%$！"
                    if idx == 1
                    else rf"细划分 ${k_div}\times{k_div}$：鳞片几乎严丝合缝，投影和 ${proj_sum:.3f}$ 稳稳从下方逼近 ${exact_area:.3f}$！"
                )
            )
            cap = make_caption_gl(cap_txt)
            self.play(FadeIn(hud), FadeIn(cap), FadeIn(tiles), FadeIn(extras), run_time=0.80)
            self.play(
                self.frame.animate.reorient(36 + (idx + 1) * 28, 56, 0, center=_screen_shifted_center(ctr, 36 + (idx + 1) * 28, 1.08), height=5.8),
                run_time=1.8, rate_func=smooth,
            )
            self.wait(1.15)
            if idx < 2:
                self.play(FadeOut(hud), FadeOut(cap), FadeOut(tiles), FadeOut(extras), run_time=0.40)

        _fade_out_all(self, run_time=0.48)


# ===========================================================================
# Act 8: 单位球冠 z >= 1-h 实时投影到北极切平面 z=1 (定格 h=0.20!)
# ===========================================================================
class Act8SphereCap3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"八、3D 实景：球冠 $z\ge 1-h$ 正交投影到切平面")
        ctr = np.array([0.0, 0.0, 0.20])
        self.frame.reorient(34, 68, 0, center=_screen_shifted_center(ctr, 34, 1.12), height=5.8)

        sc = 1.48

        def sph(th: float, ph: float) -> np.ndarray:
            return sc * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

        full_sph = ParametricSurface(sph, u_range=(0.004, math.pi - 0.004), v_range=(0, 2 * math.pi), resolution=(28, 42), color=C_BLUE, opacity=0.16)
        full_sph.deactivate_depth_test()
        wire = Group()
        for ph in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            wire.add(ParametricCurve(lambda th, p0=ph: sph(th, p0), t_range=(0.02, math.pi - 0.02, 0.12), color=C_BLUE_LIGHT, stroke_width=0.8, stroke_opacity=0.28))
        wire.add(ParametricCurve(lambda ph: sph(0.5 * math.pi, ph), t_range=(0, 2 * math.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=1.2, stroke_opacity=0.42))

        # Translucent tangent plane square at North pole z = 1
        tp_s = 1.15 * sc
        tan_plane = Polygon(
            np.array([-tp_s, -tp_s, sc]),
            np.array([+tp_s, -tp_s, sc]),
            np.array([+tp_s, +tp_s, sc]),
            np.array([-tp_s, +tp_s, sc]),
            fill_color=C_GOLD, fill_opacity=0.09, stroke_color=C_GOLD, stroke_width=1.5, stroke_opacity=0.60,
        )
        tan_plane.deactivate_depth_test()
        np_dot = _make_dot_gl(np.array([0.0, 0.0, sc]), WHITE, 0.068)
        n0_arr = arrow_3d_gl(np.array([0.0, 0.0, sc]), np.array([0.0, 0.0, sc + 0.65]), color=C_GREEN, shaft_radius=0.024, tip_radius=0.060, tip_height=0.15, buff=0.01)
        n0_arr.deactivate_depth_test()

        h_trk = ValueTracker(0.50)

        def _build_cap() -> Group:
            h = float(h_trk.get_value())
            z0 = 1.0 - h
            r0 = math.sqrt(max(1e-5, 2.0 * h - h * h))
            th_max = math.acos(max(-1.0, min(1.0, z0)))
            cap_s = ParametricSurface(sph, u_range=(0.004, th_max), v_range=(0, 2 * math.pi), resolution=(16, 36), color=C_BLUE_LIGHT, opacity=0.46)
            cap_rim = ParametricCurve(lambda ph: sph(th_max, ph), t_range=(0, 2 * math.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=2.8)
            disk_s = ParametricSurface(
                lambda rr, ph: sc * np.array([rr * math.cos(ph), rr * math.sin(ph), 1.0]),
                u_range=(0.003, r0), v_range=(0, 2 * math.pi), resolution=(10, 36), color=C_GOLD, opacity=0.42,
            )
            disk_rim = ParametricCurve(lambda ph: sc * np.array([r0 * math.cos(ph), r0 * math.sin(ph), 1.0]), t_range=(0, 2 * math.pi, 0.08), color=C_GOLD, stroke_width=2.8)
            drops = Group()
            for ph in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                drops.add(Line(sc * np.array([r0 * math.cos(ph), r0 * math.sin(ph), z0]), sc * np.array([r0 * math.cos(ph), r0 * math.sin(ph), 1.0]), color=C_GREEN, stroke_width=1.7, stroke_opacity=0.82))
            g = Group(cap_s, disk_s, drops, cap_rim, disk_rim)
            g.deactivate_depth_test()
            return g

        cap_init = _build_cap()
        cap_dyn = always_redraw(_build_cap)

        hud = _make_hud(
            r"单位球冠 $\to$ 北极切平面 $z=1$",
            r"\frac{A_{\mathrm{proj}}}{A_{\mathrm{cap}}} = \frac{\pi(2h-h^2)}{2\pi h} = 1 - \frac{h}{2}",
            r"蓝球冠：$A_{\mathrm{cap}}=2\pi h$（阿基米德）",
            r"金圆盘：$A_{\mathrm{proj}}=\pi r^2=\pi(2h-h^2)$",
            r"勾股点 $h=\tfrac{1}{5}$ 时精确 $= 0.900$！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_GREEN,
        )

        h_nm = DecimalNumber(0.50, num_decimal_places=2, font_size=18, color=C_GREEN)
        ac_nm = DecimalNumber(math.pi, num_decimal_places=2, font_size=18, color=C_BLUE_LIGHT)
        ap_nm = DecimalNumber(0.75 * math.pi, num_decimal_places=2, font_size=18, color=C_GOLD)
        rt_nm = DecimalNumber(0.750, num_decimal_places=3, font_size=18, color=WHITE)
        rc_in = VGroup(
            VGroup(tex_gl(r"h =", font_size=17, color=C_GREEN), h_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"A_{\mathrm{cap}} = 2\pi h =", font_size=16, color=C_BLUE_LIGHT), ac_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"A_{\mathrm{proj}} = \pi r^2 =", font_size=16, color=C_GOLD), ap_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"A_{\mathrm{proj}}/A_{\mathrm{cap}} =", font_size=16, color=WHITE), rt_nm).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        rc = make_card_gl(rc_in, border_color=C_BLUE_LIGHT, pad_x=0.22, pad_y=0.12)
        rc.next_to(hud, DOWN, buff=0.18, aligned_edge=LEFT)
        rc.fix_in_frame()

        cap = make_caption_gl(r"把蓝色球冠 $z\ge 1-h$ 垂直投影到北极切平面 $z=1$（金圆盘）：先定格勾股高度 $h=\tfrac{1}{5}$，再缩向北极！")
        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(rc), FadeIn(cap),
            FadeIn(full_sph), FadeIn(wire), FadeIn(tan_plane), FadeIn(cap_init), FadeIn(np_dot), FadeIn(n0_arr),
            run_time=1.05,
        )
        self.remove(cap_init)
        self.add(cap_dyn)
        self.bring_to_front(np_dot, n0_arr)

        h_nm.add_updater(lambda d: (d.set_value(h_trk.get_value()), d.set_color(C_GREEN), d.fix_in_frame()))
        ac_nm.add_updater(lambda d: (d.set_value(2.0 * math.pi * h_trk.get_value()), d.set_color(C_BLUE_LIGHT), d.fix_in_frame()))
        ap_nm.add_updater(lambda d: (d.set_value(math.pi * (2.0 * h_trk.get_value() - h_trk.get_value() ** 2)), d.set_color(C_GOLD), d.fix_in_frame()))
        rt_nm.add_updater(lambda d: (d.set_value(1.0 - 0.5 * h_trk.get_value()), d.set_color(C_GREEN if h_trk.get_value() <= 0.22 else WHITE), d.fix_in_frame()))

        self.wait(0.8)
        self.play(h_trk.animate.set_value(0.20), run_time=1.6, rate_func=smooth)
        # Steady 2s freeze frame at Pythagorean cap h = 1/5 (z = 4/5, r = 3/5, ratio = 0.900!)
        self.wait(1.9)
        self.play(
            h_trk.animate.set_value(0.04),
            self.frame.animate.reorient(74, 62, 0, center=_screen_shifted_center(ctr, 74, 1.12), height=5.5),
            run_time=2.0, rate_func=smooth,
        )
        self.wait(1.1)
        _fade_out_all(self, run_time=0.48)


# ===========================================================================
# Act 11: Minkowski 管状体积逼近面积 — 球面收敛 vs 环面恒定！
# ===========================================================================
class Act11MinkowskiShell3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十一、3D 实景：Minkowski 管状体积 $\mathrm{Vol}(V_\varepsilon)/(2\varepsilon)$")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(-48, 62, 0, center=_screen_shifted_center(ctr, -48, 1.12), height=6.0)
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Unit sphere S^2(1) cutaway tubular shell V_eps ----
        sc_s = 1.28
        ph_min, ph_max = 0.28 * math.pi, 1.72 * math.pi

        def sph_c(th: float, ph: float, r: float) -> np.ndarray:
            return sc_s * r * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])

        s_mid = ParametricSurface(lambda t, p: sph_c(t, p, 1.0), u_range=(0.004, math.pi - 0.004), v_range=(ph_min, ph_max), resolution=(24, 34), color=C_TEAL, opacity=0.34)
        s_mid.deactivate_depth_test()
        mid_rims = Group(
            ParametricCurve(lambda t: sph_c(t, ph_min, 1.0), t_range=(0.01, math.pi - 0.01, 0.08), color=WHITE, stroke_width=2.8),
            ParametricCurve(lambda t: sph_c(t, ph_max, 1.0), t_range=(0.01, math.pi - 0.01, 0.08), color=WHITE, stroke_width=2.8),
        )

        ep_s = ValueTracker(0.50)

        def _build_sph_shell() -> Group:
            ep = float(ep_s.get_value())
            ri, ro = 1.0 - ep, 1.0 + ep
            si = ParametricSurface(lambda t, p: sph_c(t, p, ri), u_range=(0.004, math.pi - 0.004), v_range=(ph_min, ph_max), resolution=(18, 26), color=C_PURPLE, opacity=0.40)
            so = ParametricSurface(lambda t, p: sph_c(t, p, ro), u_range=(0.004, math.pi - 0.004), v_range=(ph_min, ph_max), resolution=(18, 26), color=C_GOLD, opacity=0.20)
            rims = Group(
                ParametricCurve(lambda t: sph_c(t, ph_min, ri), t_range=(0.01, math.pi - 0.01, 0.10), color=C_PURPLE, stroke_width=2.4),
                ParametricCurve(lambda t: sph_c(t, ph_max, ri), t_range=(0.01, math.pi - 0.01, 0.10), color=C_PURPLE, stroke_width=2.4),
                ParametricCurve(lambda t: sph_c(t, ph_min, ro), t_range=(0.01, math.pi - 0.01, 0.10), color=C_GOLD, stroke_width=2.4),
                ParametricCurve(lambda t: sph_c(t, ph_max, ro), t_range=(0.01, math.pi - 0.01, 0.10), color=C_GOLD, stroke_width=2.4),
            )
            g = Group(si, so, rims)
            g.deactivate_depth_test()
            return g

        sh_init = _build_sph_shell()
        sh_dyn = always_redraw(_build_sph_shell)

        hud_s = _make_hud(
            r"单位球面 $S^2(1)$ 薄壳 $V_\varepsilon$",
            r"\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon} = 4\pi + \frac{4}{3}\pi\varepsilon^2",
            r"$\varepsilon = 0.50$：$\tfrac{13\pi}{3} \approx 13.61$",
            r"真面积 $4\pi \approx 12.57$（$\varepsilon^2$ 项为正！）",
            r"随 $\varepsilon\to 0$，精确收敛至 $4\pi$！",
            C_GOLD,
            line1_color=C_GOLD,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_GREEN,
        )
        en_s = DecimalNumber(0.50, num_decimal_places=2, font_size=18, color=C_GOLD)
        vn_s = DecimalNumber(4.0 * math.pi + (4.0 / 3.0) * math.pi * 0.25, num_decimal_places=2, font_size=18, color=C_GREEN)
        rc_s = make_card_gl(
            VGroup(
                VGroup(tex_gl(r"\varepsilon =", font_size=17, color=C_GOLD), en_s).arrange(RIGHT, buff=0.08),
                VGroup(tex_gl(r"\mathrm{Vol}/(2\varepsilon) =", font_size=16, color=C_GREEN), vn_s).arrange(RIGHT, buff=0.08),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            border_color=C_GOLD, pad_x=0.22, pad_y=0.12,
        )
        rc_s.next_to(hud_s, DOWN, buff=0.18, aligned_edge=LEFT)
        rc_s.fix_in_frame()

        cap_s = make_caption_gl(r"球面 $S^2(1)$ 薄壳压薄：$\mathrm{Vol}(V_\varepsilon)/(2\varepsilon) = 4\pi + \tfrac{4}{3}\pi\varepsilon^2$ 从 $13.61$ 丝滑落向 $4\pi\approx 12.57$！")
        self.play(FadeIn(hud_s), FadeIn(rc_s), FadeIn(cap_s), FadeIn(s_mid), FadeIn(mid_rims), FadeIn(sh_init), run_time=0.95)
        self.remove(sh_init)
        self.add(sh_dyn)

        en_s.add_updater(lambda d: (d.set_value(ep_s.get_value()), d.set_color(C_GOLD), d.fix_in_frame()))
        vn_s.add_updater(lambda d: (d.set_value(4.0 * math.pi + (4.0 / 3.0) * math.pi * (ep_s.get_value() ** 2)), d.set_color(C_GREEN), d.fix_in_frame()))

        self.wait(1.1)
        self.play(ep_s.animate.set_value(0.03), run_time=2.5, rate_func=smooth)
        self.wait(1.1)

        en_s.clear_updaters()
        vn_s.clear_updaters()
        self.play(FadeOut(hud_s), FadeOut(rc_s), FadeOut(cap_s), FadeOut(s_mid), FadeOut(mid_rims), FadeOut(sh_dyn), run_time=0.45)

        # ---- PART B: Torus T^2(3,1) cutaway shell — EXACT CONSTANT 12*pi^2 = 118.44! ----
        a_t, sc_t = 3.0, 0.54
        u_min, u_max = 0.24 * math.pi, 1.76 * math.pi

        def tor_c(u: float, v: float, rt: float) -> np.ndarray:
            rr = a_t + rt * math.cos(v)
            return sc_t * np.array([rr * math.cos(u), rr * math.sin(u), rt * math.sin(v)])

        t_mid = ParametricSurface(lambda u, v: tor_c(u, v, 1.0), u_range=(u_min, u_max), v_range=(0, 2 * math.pi), resolution=(40, 22), color=C_TEAL, opacity=0.34)
        t_mid.deactivate_depth_test()
        t_rims = Group(
            ParametricCurve(lambda v: tor_c(u_min, v, 1.0), t_range=(0, 2 * math.pi, 0.10), color=WHITE, stroke_width=2.8),
            ParametricCurve(lambda v: tor_c(u_max, v, 1.0), t_range=(0, 2 * math.pi, 0.10), color=WHITE, stroke_width=2.8),
        )

        ep_t = ValueTracker(0.55)

        def _build_tor_shell() -> Group:
            ep = float(ep_t.get_value())
            ri, ro = 1.0 - ep, 1.0 + ep
            ti = ParametricSurface(lambda u, v: tor_c(u, v, ri), u_range=(u_min, u_max), v_range=(0, 2 * math.pi), resolution=(34, 18), color=C_PURPLE, opacity=0.42)
            to = ParametricSurface(lambda u, v: tor_c(u, v, ro), u_range=(u_min, u_max), v_range=(0, 2 * math.pi), resolution=(34, 18), color=C_GOLD, opacity=0.18)
            rims = Group(
                ParametricCurve(lambda v: tor_c(u_min, v, ri), t_range=(0, 2 * math.pi, 0.12), color=C_PURPLE, stroke_width=2.4),
                ParametricCurve(lambda v: tor_c(u_max, v, ri), t_range=(0, 2 * math.pi, 0.12), color=C_PURPLE, stroke_width=2.4),
                ParametricCurve(lambda v: tor_c(u_min, v, ro), t_range=(0, 2 * math.pi, 0.12), color=C_GOLD, stroke_width=2.4),
                ParametricCurve(lambda v: tor_c(u_max, v, ro), t_range=(0, 2 * math.pi, 0.12), color=C_GOLD, stroke_width=2.4),
            )
            g = Group(ti, to, rims)
            g.deactivate_depth_test()
            return g

        th_init = _build_tor_shell()
        th_dyn = always_redraw(_build_tor_shell)

        tor_area = 12.0 * (math.pi ** 2)
        hud_t = _make_hud(
            r"环面 $T^2(a=3,\,r=1)$ 薄壳 $V_\varepsilon$",
            r"\frac{\mathrm{Vol}(V_\varepsilon)}{2\varepsilon} \equiv 4\pi^2 a r = 12\pi^2",
            r"外圈正曲率与内圈负曲率精确抵消！",
            r"$\iint_{T^2} K\,dA = 0 \Rightarrow \varepsilon^2$ 项恒为零",
            r"任意 $\varepsilon<1$ 读数纹丝不动：$118.44$！",
            C_TEAL,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_TEAL,
        )
        en_t = DecimalNumber(0.55, num_decimal_places=2, font_size=18, color=C_GOLD)
        vn_t = DecimalNumber(tor_area, num_decimal_places=2, font_size=18, color=C_TEAL)
        rc_t = make_card_gl(
            VGroup(
                VGroup(tex_gl(r"\varepsilon =", font_size=17, color=C_GOLD), en_t).arrange(RIGHT, buff=0.08),
                VGroup(tex_gl(r"\mathrm{Vol}/(2\varepsilon) =", font_size=16, color=C_TEAL), vn_t).arrange(RIGHT, buff=0.08),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            border_color=C_TEAL, pad_x=0.22, pad_y=0.12,
        )
        rc_t.next_to(hud_t, DOWN, buff=0.18, aligned_edge=LEFT)
        rc_t.fix_in_frame()

        self.frame.reorient(-22, 46, 0, center=_screen_shifted_center(ctr, -22, 1.12), height=6.5)
        cap_t = make_caption_gl(r"奇迹再现：环面 $T^2(3,1)$ 无论把薄壳压得多薄，$\mathrm{Vol}(V_\varepsilon)/(2\varepsilon)$ 始终锁定在 $12\pi^2 \approx 118.44$！")
        self.play(FadeIn(hud_t), FadeIn(rc_t), FadeIn(cap_t), FadeIn(t_mid), FadeIn(t_rims), FadeIn(th_init), run_time=0.95)
        self.remove(th_init)
        self.add(th_dyn)
        en_t.add_updater(lambda d: (d.set_value(ep_t.get_value()), d.set_color(C_GOLD), d.fix_in_frame()))

        self.wait(0.55)
        self.play(ep_t.animate.set_value(0.05), run_time=2.3, rate_func=smooth)
        self.wait(1.25)
        _fade_out_all(self, run_time=0.48)
