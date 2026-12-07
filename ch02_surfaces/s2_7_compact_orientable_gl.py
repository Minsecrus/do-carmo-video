r"""
do Carmo《曲线与曲面的微分几何》 §2-7 紧致可定向曲面的刻画 — ManimGL OpenGL GPU 3D 幕（共 4 幕）
- Act4SphereTorusTube3DGL:       球面 S^2(1) 同心平行壳 S_t 动态伸缩与 t=-1 塌缩 + 环面 T^2(3,1) vs T^2(3,2) 瓶颈对比
- Act6NonCompactCounterex3DGL:   三大反例 3D 实景：去顶圆锥 (不闭)、托里拆利小号 (无界)、莫比乌斯带 (不可定向符号冲突)
- Act8ParallelOffsets3DGL:       环面 T^2(3,1) 剖切三层嵌套管状邻域 V_ε (t=-1/2, 0, +1/2) 与等长梯度法阵 ∇g ≡ N
- Act11GlobalFieldAndPinch3DGL:  花生形紧致曲面细腰碰撞 (t=-1/2) 与 Jordan-Brouwer 内外延拓壳 (G=-1, 0, +1)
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


def _fade_out_all(scene: Scene, run_time: float = 0.50) -> None:
    targets = [m for m in list(scene.mobjects) if m is not scene.frame]
    if targets:
        for m in targets:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in targets], run_time=run_time)


def _fit_w_gl(mob, max_w: float):
    if mob.get_width() > max_w:
        mob.set_width(max_w)
    return mob


def _screen_shifted_center(box_center: np.ndarray, theta_deg: float, left_shift: float = 1.05) -> np.ndarray:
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
    v_m = rich_zh_gl(verdict, font_size=14.4, color=v_col, weight="BOLD") if "$" in verdict else zh_gl(verdict, font_size=14.4, color=v_col, weight="BOLD")
    eq_m = rich_zh_gl(eq_s, font_size=15.5, color=WHITE) if "$" in eq_s else tex_gl(eq_s, font_size=19.5, color=WHITE)
    inner = VGroup(
        t_m,
        eq_m,
        rich_zh_gl(line1, font_size=13.5, color=line1_color),
        rich_zh_gl(line2, font_size=13.5, color=line2_color),
        v_m,
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.095)
    _fit_w_gl(inner, 4.22)
    card = make_card_gl(inner, border_color=col, pad_x=0.22, pad_y=0.14)
    card.to_corner(UL, buff=0.28)
    card.fix_in_frame()
    return card


def _make_dot_gl(pos: np.ndarray, color: str, radius: float = 0.088) -> Sphere:
    sp = Sphere(radius=radius, color=color, resolution=(16, 12), shading=(0.0, 0.0, 0.0)).move_to(pos)
    sp.deactivate_depth_test()
    return sp


# ===========================================================================
# Act 4: 球面平行壳伸缩与塌缩 + 环面 T^2(3,1) vs T^2(3,2) 瓶颈对比
# ===========================================================================
class Act4SphereTorusTube3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"四、3D 实景：球面平行壳与环面 $\varepsilon_{\max}$ 瓶颈")
        ctr = np.array([0.0, 0.0, -0.06])
        self.frame.reorient(34, 66, 0, center=_screen_shifted_center(ctr, 34, 1.12), height=6.6)
        self.play(FadeIn(header), run_time=0.34)

        # ---- PART A: Unit sphere S^2(1) parallel shells S_t ----
        sc_s = 1.18
        axes = ThreeDAxes(
            x_range=(-2.2, 2.2, 1.1),
            y_range=(-2.2, 2.2, 1.1),
            z_range=(-2.1, 2.1, 1.05),
            width=4.6,
            height=4.6,
            depth=4.4,
        )
        axes.set_color(AXIS_COLOR)

        def sph_xyz(th: float, ph: float, rad: float) -> np.ndarray:
            return rad * sc_s * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])

        ref_s = ParametricSurface(
            lambda th, ph: sph_xyz(th, ph, 1.0),
            u_range=(0.02, np.pi - 0.02), v_range=(0, 2 * np.pi),
            resolution=(26, 40), color=C_BLUE, opacity=0.20,
        )
        ref_s.deactivate_depth_test()
        ref_wire = Group()
        for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ref_wire.add(ParametricCurve(lambda th, p0=ph: sph_xyz(th, p0, 1.0), t_range=(0.04, np.pi - 0.04, 0.12), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.38))
        ref_wire.add(ParametricCurve(lambda ph: sph_xyz(0.5 * np.pi, ph, 1.0), t_range=(0, 2 * np.pi, 0.08), color=C_BLUE_LIGHT, stroke_width=1.4, stroke_opacity=0.55))

        p_dir = np.array([0.6, 0.0, 0.8])
        p_pos = sc_s * p_dir
        p_dot = _make_dot_gl(p_pos, C_BLUE_LIGHT, 0.085)
        o_dot = _make_dot_gl(np.zeros(3), C_RED, 0.078)
        n_ray_arrows = Group()
        for d in [p_dir, np.array([-0.6, 0.0, 0.8]), np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])]:
            n_ray_arrows.add(arrow_3d_gl(sc_s * d, 0.14 * sc_s * d, color=C_GREEN, shaft_radius=0.018, tip_radius=0.046, tip_height=0.12, buff=0.02, opacity=0.65))
        n_ray_arrows.deactivate_depth_test()

        t_trk = ValueTracker(0.0)

        def _build_shell() -> Group:
            tv = t_trk.get_value()
            rr = max(0.06, 1.0 + tv)
            col = C_GOLD if tv > 0.05 else (C_BLUE_LIGHT if abs(tv) <= 0.05 else (C_PURPLE if rr > 0.14 else C_RED))
            s = ParametricSurface(
                lambda th, ph: sph_xyz(th, ph, rr),
                u_range=(0.004, np.pi - 0.004), v_range=(0, 2 * np.pi),
                resolution=(22, 34), color=col, opacity=0.30 if rr > 0.14 else 0.85,
            )
            eq = ParametricCurve(lambda ph: sph_xyz(0.5 * np.pi, ph, rr), t_range=(0, 2 * np.pi, 0.10), color=col, stroke_width=2.2)
            q_dot = _make_dot_gl(rr * sc_s * p_dir, col, 0.095 if rr > 0.14 else 0.13)
            g = Group(s, eq, q_dot)
            g.deactivate_depth_test()
            return g

        sh_init = _build_shell()
        sh_dyn = always_redraw(_build_shell)

        hud_s = _make_hud(
            r"单位球面 $S^2(1)$ 平行壳 $S_t$",
            r"F(u,v,t)=(1+t)\mathbf{x}(u,v)",
            r"固定勾股点 $p=(\tfrac{3}{5},0,\tfrac{4}{5})$",
            r"$\det J_F(t) = \tfrac{5}{4}(1+t)^2$",
            r"$t=-1$ 塌缩至原点 $\Rightarrow \varepsilon_{\max}=1$！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GREEN,
            verdict_color=C_RED,
        )

        t_nm = DecimalNumber(0.00, num_decimal_places=2, include_sign=True, font_size=18, color=C_GOLD)
        r_nm = DecimalNumber(1.00, num_decimal_places=2, font_size=18, color=C_TEAL)
        d_nm = DecimalNumber(1.25, num_decimal_places=2, font_size=18, color=C_GREEN)
        rc_in = VGroup(
            VGroup(tex_gl(r"t =", font_size=17, color=C_GOLD), t_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"r = 1+t =", font_size=17, color=C_TEAL), r_nm).arrange(RIGHT, buff=0.08),
            VGroup(tex_gl(r"\det J_F =", font_size=17, color=C_GREEN), d_nm).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.075)
        rc = make_card_gl(rc_in, border_color=C_GOLD, pad_x=0.22, pad_y=0.12)
        rc.next_to(hud_s, DOWN, buff=0.18, aligned_edge=LEFT)
        rc.fix_in_frame()

        cap = make_caption_gl(r"在 $S^2(1)$ 上沿法向平移 $t$ 得到同心球壳 $S_t$：先定格 $t=+\tfrac{1}{2}$，再收缩到 $t=-1$ 奇点！")
        self.play(
            FadeIn(hud_s), FadeIn(rc), FadeIn(cap),
            ShowCreation(axes), FadeIn(ref_s), FadeIn(ref_wire),
            FadeIn(n_ray_arrows), FadeIn(sh_init), FadeIn(p_dot), FadeIn(o_dot),
            run_time=1.05,
        )
        self.remove(sh_init)
        self.add(sh_dyn)
        self.bring_to_front(p_dot, o_dot)

        t_nm.add_updater(lambda d: (d.set_value(t_trk.get_value()), d.set_color(C_GOLD), d.fix_in_frame()))
        r_nm.add_updater(lambda d: (d.set_value(max(0.0, 1.0 + t_trk.get_value())), d.set_color(C_TEAL), d.fix_in_frame()))
        d_nm.add_updater(lambda d: (
            d.set_value(1.25 * (1.0 + t_trk.get_value()) ** 2),
            d.set_color(C_RED if abs(1.0 + t_trk.get_value()) < 0.08 else C_GREEN),
            d.fix_in_frame(),
        ))

        self.play(t_trk.animate.set_value(0.50), run_time=1.35, rate_func=smooth)
        # Steady freeze frame so viewer can check t=+0.50, r=1.50, det=2.81 (=45/16)
        self.wait(1.25)
        self.play(t_trk.animate.set_value(-0.50), run_time=1.55, rate_func=smooth)
        self.wait(1.05)
        self.play(t_trk.animate.set_value(-1.00), run_time=1.25, rate_func=smooth)
        self.wait(1.15)

        t_nm.clear_updaters()
        r_nm.clear_updaters()
        d_nm.clear_updaters()
        self.play(
            FadeOut(hud_s), FadeOut(rc), FadeOut(cap),
            FadeOut(axes), FadeOut(ref_s), FadeOut(ref_wire),
            FadeOut(n_ray_arrows), FadeOut(sh_dyn), FadeOut(p_dot), FadeOut(o_dot),
            run_time=0.48,
        )

        # ---- PART B: Torus T^2(3,1) vs T^2(3,2) bottleneck comparison! ----
        tor_cases = [
            (
                3.0, 1.0, 0.54,
                r"环面 $T^2(a=3,\,r=1)$",
                r"\varepsilon_{\max} = \min(r,\,a-r) = \min(1,\,2) = 1",
                r"管半径 $r=1$（红心圆先撞车！）",
                r"内孔半径 $a-r=2$（较宽裕）",
                r"瓶颈来自「局部管径 $r=1$」！",
                C_TEAL,
                r"看环面 $T^2(3,1)$：内孔半径 $a-r=2$，而管半径仅 $r=1$，内法线先在红色核心圆 $t=-1$ 处相交！",
            ),
            (
                3.0, 2.0, 0.45,
                r"环面 $T^2(a=3,\,r=2)$",
                r"\varepsilon_{\max} = \min(r,\,a-r) = \min(2,\,1) = 1",
                r"管半径 $r=2$（很粗壮）",
                r"内孔半径 $a-r=1$（窄孔瓶颈！）",
                r"左右内腰 $(\pm 1,0,0)$ 在原点撞车！",
                C_RED,
                r"改取 $T^2(3,2)$：管半径增大到 $2$，但内孔缩成 $1$——$(1,0,0)$ 与 $(-1,0,0)$ 的外法线在原点迎面相撞！",
            ),
        ]

        for idx, (a_t, r_t, sc_t, ttl, eqs, l1, l2, verd, col, cap_s) in enumerate(tor_cases):
            def t_xyz(u: float, v: float, aa=a_t, rr=r_t, ss=sc_t) -> np.ndarray:
                rad = aa + rr * np.cos(v)
                return ss * np.array([rad * np.cos(u), rad * np.sin(u), rr * np.sin(v)])

            ts = ParametricSurface(t_xyz, u_range=(0, 2 * np.pi), v_range=(0, 2 * np.pi), resolution=(48, 28), color=C_BLUE if idx == 0 else C_PURPLE, opacity=0.28)
            ts.deactivate_depth_test()
            tg = Group()
            for u0 in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                tg.add(ParametricCurve(lambda v, uu=u0: t_xyz(uu, v), t_range=(0, 2 * np.pi, 0.16), color=C_BLUE_LIGHT, stroke_width=0.85, stroke_opacity=0.35))
            core_c = ParametricCurve(lambda u, aa=a_t, ss=sc_t: ss * np.array([aa * np.cos(u), aa * np.sin(u), 0.0]), t_range=(0, 2 * np.pi, 0.08), color=C_RED if idx == 0 else C_MUTED, stroke_width=2.8 if idx == 0 else 1.2)

            extras = Group()
            if idx == 0:
                # Inward normals hitting red core circle at t = -1!
                for u0 in (0.0, np.pi * 0.5, np.pi, np.pi * 1.5):
                    for v0 in (0.0, np.pi * 0.5, np.pi, np.pi * 1.5):
                        p = t_xyz(u0, v0)
                        c_pt = sc_t * np.array([a_t * np.cos(u0), a_t * np.sin(u0), 0.0])
                        extras.add(arrow_3d_gl(p, c_pt, color=C_GOLD, shaft_radius=0.018, tip_radius=0.046, tip_height=0.11, buff=0.02))
            else:
                # Opposite inner waist points (+1,0,0) and (-1,0,0) colliding at origin (0,0,0) when t = +1!
                for u0, acol in [(0.0, C_GREEN), (np.pi, C_GOLD), (0.5 * np.pi, C_GREEN), (1.5 * np.pi, C_GOLD)]:
                    pw = sc_t * np.array([(a_t - r_t) * np.cos(u0), (a_t - r_t) * np.sin(u0), 0.0])
                    extras.add(arrow_3d_gl(pw, np.zeros(3), color=acol, shaft_radius=0.028, tip_radius=0.068, tip_height=0.14, buff=0.02))
                extras.add(_make_dot_gl(np.zeros(3), C_RED, 0.088))
            extras.deactivate_depth_test()

            hud_t = _make_hud(ttl, eqs, l1, l2, verd, col, line1_color=C_GOLD, line2_color=C_BLUE_LIGHT, verdict_color=col)
            new_cap = make_caption_gl(cap_s)
            self.frame.reorient(32, 54, 0, center=_screen_shifted_center(ctr, 32, 1.12), height=6.5)
            self.play(FadeIn(hud_t), FadeIn(new_cap), FadeIn(ts), FadeIn(tg), ShowCreation(core_c), FadeIn(extras), run_time=0.95)
            self.bring_to_front(extras)
            self.play(
                self.frame.animate.reorient(76, 48, 0, center=_screen_shifted_center(ctr, 76, 1.12), height=6.4),
                run_time=2.0, rate_func=smooth,
            )
            self.wait(1.3)
            if idx == 0:
                self.play(FadeOut(hud_t), FadeOut(new_cap), FadeOut(ts), FadeOut(tg), FadeOut(core_c), FadeOut(extras), run_time=0.45)

        _fade_out_all(self, run_time=0.50)


# ===========================================================================
# Act 6: 三大反例 3D 实景：去顶圆锥、托里拆利小号、莫比乌斯带
# ===========================================================================
class Act6NonCompactCounterex3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"六、3D 反例：为何「紧致」与「可定向」缺一不可？")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(32, 68, 0, center=_screen_shifted_center(ctr, 32, 1.12), height=6.5)
        self.play(FadeIn(header), run_time=0.34)

        # ---- Counterexample 1: Punctured cone z = sqrt(x^2+y^2), z > 0 (not closed!) ----
        sc_c = 1.65
        z_off = -1.25

        def cone_xyz(r: float, ph: float) -> np.ndarray:
            return np.array([sc_c * r * np.cos(ph), sc_c * r * np.sin(ph), z_off + sc_c * r])

        cone_s = ParametricSurface(cone_xyz, u_range=(0.05, 1.32), v_range=(0, 2 * np.pi), resolution=(22, 42), color=C_BLUE, opacity=0.28)
        cone_s.deactivate_depth_test()
        z_axis_c = ParametricCurve(lambda z: np.array([0.0, 0.0, z_off + sc_c * z]), t_range=(-0.05, 2.22, 0.1), color=C_RED, stroke_width=2.4)
        apex_ring = _make_dot_gl(np.array([0.0, 0.0, z_off]), C_RED, 0.088)

        cone_rays = Group()
        for r0, rcol in [(1.0, C_GREEN), (0.5, C_GOLD), (0.25, C_RED)]:
            cone_rays.add(ParametricCurve(lambda ph, rr=r0: cone_xyz(rr, ph), t_range=(0, 2 * np.pi, 0.08), color=rcol, stroke_width=2.0))
            for ph in (0.0, np.pi):
                p = cone_xyz(r0, ph)
                # Inward normal N = (-cos ph, -sin ph, 1)/sqrt(2), hits z-axis at t = sqrt(2)*r0 -> z = 2*r0!
                hit = np.array([0.0, 0.0, z_off + sc_c * (2.0 * r0)])
                cone_rays.add(arrow_3d_gl(p, hit, color=rcol, shaft_radius=0.022, tip_radius=0.054, tip_height=0.12, buff=0.02))
        cone_rays.deactivate_depth_test()

        hud1 = _make_hud(
            r"反例 1：去顶圆锥（不闭 / 非紧）",
            r"z=\sqrt{x^2+y^2},\quad z > 0",
            r"$r=1,\;\tfrac{1}{2},\;\tfrac{1}{4}$ 内法线撞 $z$ 轴：",
            r"距离 $t = \sqrt{2}\,r \to 0$",
            r"无统一常数 $\varepsilon > 0$！",
            C_RED,
            line1_color=C_GOLD,
            line2_color=C_BLUE_LIGHT,
            verdict_color=C_RED,
        )
        cap1 = make_caption_gl(r"反例 1（缺闭性）：去顶圆锥 $z>0$ 在 $r=1,\tfrac{1}{2},\tfrac{1}{4}$ 处法线于 $t=\sqrt{2}r\to 0$ 撞上 $z$ 轴，无统一 $\varepsilon$！")
        self.play(FadeIn(hud1), FadeIn(cap1), FadeIn(cone_s), ShowCreation(z_axis_c), FadeIn(apex_ring), FadeIn(cone_rays), run_time=0.95)
        self.bring_to_front(cone_rays, apex_ring)
        self.play(self.frame.animate.reorient(74, 68, 0, center=_screen_shifted_center(ctr, 74, 1.12), height=6.5), run_time=2.2, rate_func=smooth)
        self.wait(1.0)
        self.play(FadeOut(hud1), FadeOut(cap1), FadeOut(cone_s), FadeOut(z_axis_c), FadeOut(apex_ring), FadeOut(cone_rays), run_time=0.45)

        # ---- Counterexample 2: Gabriel's Horn r = 1/x (x >= 1, unbounded!) — uniform isotropic scaling + TRUE tilted normals! ----
        sc_h = 0.84
        x_shift = 2.45

        def horn_xyz(x: float, ph: float) -> np.ndarray:
            rad = 1.0 / x
            return sc_h * np.array([x - x_shift, rad * np.cos(ph), rad * np.sin(ph)])

        horn_s = ParametricSurface(horn_xyz, u_range=(1.0, 5.2), v_range=(0, 2 * np.pi), resolution=(44, 32), color=C_TEAL, opacity=0.32)
        horn_s.deactivate_depth_test()
        # Extend axis past x=0 because the true 45-deg inward normal at x=1 hits x_hit = 1 - 1^(-3) = 0!
        h_axis = ParametricCurve(lambda x: sc_h * np.array([x - x_shift, 0.0, 0.0]), t_range=(-0.35, 5.4, 0.2), color=C_RED, stroke_width=2.1)
        horn_rings = Group()
        for x0, hcol in [(1.0, C_GREEN), (2.0, C_GOLD), (4.0, C_RED)]:
            horn_rings.add(ParametricCurve(lambda ph, xx=x0: horn_xyz(xx, ph), t_range=(0, 2 * np.pi, 0.08), color=hcol, stroke_width=2.3))
            # Exact inward normal hits x-axis at x_hit = x0 - x0^(-3) (exact 90 deg to flared horn wall!)
            x_hit = x0 - (x0 ** -3)
            hit_pt = sc_h * np.array([x_hit - x_shift, 0.0, 0.0])
            for ph in (0.5 * np.pi, 1.5 * np.pi):
                p = horn_xyz(x0, ph)
                horn_rings.add(arrow_3d_gl(p, hit_pt, color=hcol, shaft_radius=0.022, tip_radius=0.052, tip_height=0.11, buff=0.015))
            horn_rings.add(_make_dot_gl(hit_pt, hcol, 0.055))
        horn_rings.deactivate_depth_test()

        hud2 = _make_hud(
            r"反例 2：托里拆利小号（无界 / 非紧）",
            r"y^2+z^2 = \frac{1}{x^2},\quad x \ge 1",
            r"$x=1,2,4,\dots \Rightarrow r=1,\tfrac{1}{2},\tfrac{1}{4}\to 0$",
            r"内法线在 $t=\tfrac{1}{x}\sqrt{1+x^{-4}}\to 0$ 相交",
            r"越往远处越细，塞不进统一 $\varepsilon$！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_RED,
        )
        cap2 = make_caption_gl(r"反例 2（缺有界性）：托里拆利小号半径 $r=1/x \to 0$，任意固定的 $\varepsilon>0$ 在足够远处都会自交！")
        self.frame.reorient(26, 68, 0, center=_screen_shifted_center(ctr, 26, 1.12), height=6.4)
        self.play(FadeIn(hud2), FadeIn(cap2), FadeIn(horn_s), ShowCreation(h_axis), FadeIn(horn_rings), run_time=0.95)
        self.bring_to_front(horn_rings)
        self.play(self.frame.animate.reorient(56, 62, 0, center=_screen_shifted_center(ctr, 56, 1.12), height=6.3), run_time=2.2, rate_func=smooth)
        self.wait(1.0)
        self.play(FadeOut(hud2), FadeOut(cap2), FadeOut(horn_s), FadeOut(h_axis), FadeOut(horn_rings), run_time=0.45)

        # ---- Counterexample 3: Mobius Strip (disjoint segments EXIST, yet +-t SIGN fails!) ----
        sc_m = 0.86

        def m_xyz(u: float, v: float) -> np.ndarray:
            hu = 0.5 * u
            rad = 2.0 + v * np.cos(hu)
            return sc_m * np.array([rad * np.cos(u), rad * np.sin(u), v * np.sin(hu)])

        def m_n(u: float) -> np.ndarray:
            hu = 0.5 * u
            return np.array([np.sin(hu) * np.cos(u), np.sin(hu) * np.sin(u), -np.cos(hu)])

        mob_s = ParametricSurface(m_xyz, u_range=(0, 2 * np.pi), v_range=(-0.62, 0.62), resolution=(64, 14), color=C_PURPLE, opacity=0.34)
        mob_s.deactivate_depth_test()
        mob_c = ParametricCurve(lambda u: m_xyz(u, 0.0), t_range=(0, 2 * np.pi, 0.06), color=WHITE, stroke_width=2.6)
        # Disjoint two-sided offset arrows: gold = +t, blue = -t (clashing at u=0 / u=2pi!)
        segs = Group()
        for uk in np.linspace(0.18, 2 * np.pi - 0.18, 12):
            pk = m_xyz(uk, 0.0)
            nk = m_n(uk)
            segs.add(arrow_3d_gl(pk, pk + 0.55 * nk, color=C_GOLD, shaft_radius=0.019, tip_radius=0.048, tip_height=0.12, buff=0.02))
            segs.add(arrow_3d_gl(pk, pk - 0.55 * nk, color=C_BLUE_LIGHT, shaft_radius=0.019, tip_radius=0.048, tip_height=0.12, buff=0.02))
        # Highlight clash at u=0: +t (gold) goes DOWN from u=0+, but UP from u=2pi-!
        p0 = m_xyz(0.0, 0.0)
        segs.add(arrow_3d_gl(p0, p0 + 0.88 * np.array([0, 0, -1.0]), color=C_GOLD, shaft_radius=0.036, tip_radius=0.088, tip_height=0.20, buff=0.03))
        segs.add(arrow_3d_gl(p0, p0 + 0.88 * np.array([0, 0, +1.0]), color=C_RED, shaft_radius=0.036, tip_radius=0.088, tip_height=0.20, buff=0.03))
        p0_dot = _make_dot_gl(p0, C_RED, 0.10)
        segs.deactivate_depth_test()

        hud3 = _make_hud(
            r"反例 3：莫比乌斯带（不可定向）",
            r"g(p_0 + tN) = +t \;\overset{?}{=}\; -t",
            r"无向法线段本身互不相交！",
            r"但金侧 $(+t)$ 绕一圈撞上蓝侧 $(-t)$",
            r"无法定义连续的有向距离 $g$！",
            C_PURPLE,
            line1_color=C_GREEN,
            line2_color=C_GOLD,
            verdict_color=C_RED,
        )
        cap3 = make_caption_gl(r"反例 3（缺可定向性）：莫比乌斯带虽有互不相交的法线段，但绕一圈后 $+t$ 与 $-t$ 翻面撞车，无法定出符号！")
        self.frame.reorient(32, 66, 0, center=_screen_shifted_center(ctr, 32, 1.12), height=6.5)
        self.play(FadeIn(hud3), FadeIn(cap3), FadeIn(mob_s), ShowCreation(mob_c), FadeIn(segs), FadeIn(p0_dot), run_time=0.95)
        self.bring_to_front(segs, p0_dot)
        self.play(self.frame.animate.reorient(70, 72, 0, center=_screen_shifted_center(ctr, 70, 1.08), height=6.2), run_time=2.4, rate_func=smooth)
        self.wait(1.1)
        _fade_out_all(self, run_time=0.50)


# ===========================================================================
# Act 8: 环面 T^2(3,1) 剖切三层嵌套管状邻域 V_ε 与等长梯度法阵 ∇g ≡ N
# ===========================================================================
class Act8ParallelOffsets3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"八、3D 实景：环面剖切三层嵌套管状邻域 $V_\varepsilon$")
        ctr = np.array([0.0, 0.0, -0.05])
        self.frame.reorient(-58, 56, 0, center=_screen_shifted_center(ctr, -58, 1.12), height=6.6)

        a_t = 3.0
        sc = 0.56
        u_min, u_max = 0.22 * np.pi, 1.78 * np.pi  # Crisp open front wedge showing triple nesting!

        def tor_off(u: float, v: float, rad_tube: float) -> np.ndarray:
            rr = a_t + rad_tube * np.cos(v)
            return sc * np.array([rr * np.cos(u), rr * np.sin(u), rad_tube * np.sin(v)])

        # Three nested parallel surfaces: t = -1/2 (r=0.5), t = 0 (r=1.0), t = +1/2 (r=1.5)
        s_in = ParametricSurface(lambda u, v: tor_off(u, v, 0.5), u_range=(u_min, u_max), v_range=(0, 2 * np.pi), resolution=(44, 22), color=C_PURPLE, opacity=0.42)
        s_mid = ParametricSurface(lambda u, v: tor_off(u, v, 1.0), u_range=(u_min, u_max), v_range=(0, 2 * np.pi), resolution=(48, 26), color=C_TEAL, opacity=0.28)
        s_out = ParametricSurface(lambda u, v: tor_off(u, v, 1.5), u_range=(u_min, u_max), v_range=(0, 2 * np.pi), resolution=(48, 26), color=C_GOLD, opacity=0.16)
        s_in.deactivate_depth_test()
        s_mid.deactivate_depth_test()
        s_out.deactivate_depth_test()

        # Core singularity circle (t = -1, r = 0)
        core = ParametricCurve(lambda u: sc * np.array([a_t * np.cos(u), a_t * np.sin(u), 0.0]), t_range=(0, 2 * np.pi, 0.07), color=C_RED, stroke_width=2.6)

        # Crisp triple cross-section rings at BOTH cut ends!
        rings = Group()
        for uc in (u_min, u_max):
            rings.add(ParametricCurve(lambda v, uu=uc: tor_off(uu, v, 0.5), t_range=(0, 2 * np.pi, 0.08), color=C_PURPLE, stroke_width=3.0))
            rings.add(ParametricCurve(lambda v, uu=uc: tor_off(uu, v, 1.0), t_range=(0, 2 * np.pi, 0.08), color=WHITE, stroke_width=3.4))
            rings.add(ParametricCurve(lambda v, uu=uc: tor_off(uu, v, 1.5), t_range=(0, 2 * np.pi, 0.08), color=C_GOLD, stroke_width=3.0))
            rings.add(_make_dot_gl(sc * np.array([a_t * np.cos(uc), a_t * np.sin(uc), 0.0]), C_RED, 0.078))

        # Solid unit gradient arrows grad g = N (exact uniform length 1.0 * sc everywhere!)
        grad_arrs = Group()
        for uc in (u_min, u_max):
            for v0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                p_start = tor_off(uc, v0, 0.5)
                p_end = tor_off(uc, v0, 1.5)
                grad_arrs.add(arrow_3d_gl(p_start, p_end, color=C_GREEN, shaft_radius=0.022, tip_radius=0.056, tip_height=0.14, buff=0.01))
        # Extra unit normals around outer crown (identical length 1.0 * sc!)
        for uk in np.linspace(0.55 * np.pi, 1.45 * np.pi, 5):
            p0 = tor_off(uk, 0.5 * np.pi, 1.0)
            grad_arrs.add(arrow_3d_gl(p0, p0 + sc * np.array([0.0, 0.0, 1.0]), color=C_GREEN, shaft_radius=0.022, tip_radius=0.056, tip_height=0.14, buff=0.01))
        grad_arrs.deactivate_depth_test()

        hud = _make_hud(
            r"环面平行等值面族 $S_t=g^{-1}(t)$",
            r"T^2(a=3,\,r=1),\quad |t| < 1",
            r"紫内壳 $t=-\tfrac{1}{2}$ · 青原面 $t=0$（白切环）",
            r"金外壳 $t=+\tfrac{1}{2}$ · 红心圆 $t=-1$",
            r"绿箭 $\nabla g = N$ 处处正交且等长 $=1$！",
            C_GREEN,
            line1_color="#DFB6FF",
            line2_color=C_GOLD,
            verdict_color=C_GREEN,
        )
        cap = make_caption_gl(r"剖开环面 $T^2(3,1)$ 的管状邻域：三层同心等距面 $t=-\tfrac{1}{2}, 0, +\tfrac{1}{2}$ 被等长梯度箭 $\nabla g=N$ 垂直穿透！")

        self.play(
            FadeIn(header), FadeIn(hud), FadeIn(cap),
            ShowCreation(core), FadeIn(s_mid), FadeIn(rings),
            run_time=1.0,
        )
        self.play(FadeIn(s_in), FadeIn(s_out), FadeIn(grad_arrs), run_time=1.05)
        self.bring_to_front(grad_arrs)

        self.play(
            self.frame.animate.reorient(-12, 60, 0, center=_screen_shifted_center(ctr, -12, 1.12), height=6.3),
            run_time=3.2, rate_func=smooth,
        )
        self.wait(1.5)
        self.play(
            self.frame.animate.reorient(28, 52, 0, center=_screen_shifted_center(ctr, 28, 1.12), height=6.5),
            run_time=2.4, rate_func=smooth,
        )
        self.wait(0.85)
        _fade_out_all(self, run_time=0.50)


# ===========================================================================
# Act 11: 花生形紧致曲面细腰碰撞 (t = -1/2) 与全局延拓壳 (G = -1, 0, +1)
# ===========================================================================
class Act11GlobalFieldAndPinch3DGL(Scene):
    ENGINE = "manimgl"

    def construct(self):
        header = make_header_gl(r"十一、3D 实景：花生曲面细腰瓶颈与全空间延拓 $G$")
        ctr = np.array([0.0, 0.0, -0.04])
        self.frame.reorient(24, 70, 0, center=_screen_shifted_center(ctr, 24, 1.08), height=6.3)

        sc = 1.16

        def peanut_raw(th: float, ph: float) -> np.ndarray:
            x = 2.0 * np.cos(th)
            rho = np.sin(th) * (0.5 + 1.5 * np.cos(th) ** 2)
            return np.array([x, rho * np.cos(ph), rho * np.sin(ph)])

        def peanut_normal(th: float, ph: float) -> np.ndarray:
            eps = 1e-4
            p_th = (peanut_raw(th + eps, ph) - peanut_raw(th - eps, ph)) / (2.0 * eps)
            # Meridian tangent goes +x -> -x as th increases; outward normal lies in meridian plane perpendicular to p_th
            r_hat = np.array([0.0, np.cos(ph), np.sin(ph)])
            dx = p_th[0]
            dr = float(np.dot(p_th, r_hat))
            # For th in (0, pi), dx < 0; outward normal is (dr, -dx * r_hat)
            raw = np.array([dr, -dx * r_hat[1], -dx * r_hat[2]])
            nrm = float(np.linalg.norm(raw))
            return raw / nrm if nrm > 1e-8 else np.array([1.0 if th < 1.0 else -1.0, 0.0, 0.0])

        def peanut_offset(th: float, ph: float, t: float) -> np.ndarray:
            return sc * (peanut_raw(th, ph) + t * peanut_normal(th, ph))

        surf_s = ParametricSurface(
            lambda th, ph: peanut_offset(th, ph, 0.0),
            u_range=(0.005, np.pi - 0.005), v_range=(0, 2 * np.pi),
            resolution=(44, 36), color=C_TEAL, opacity=0.34,
        )
        surf_s.deactivate_depth_test()

        wire = Group()
        for ph in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            wire.add(ParametricCurve(lambda th, p0=ph: peanut_offset(th, p0, 0.0), t_range=(0.04, np.pi - 0.04, 0.10), color=C_BLUE_LIGHT, stroke_width=0.9, stroke_opacity=0.38))
        waist_ring = ParametricCurve(lambda ph: peanut_offset(0.5 * np.pi, ph, 0.0), t_range=(0, 2 * np.pi, 0.08), color=C_RED, stroke_width=3.0)

        # Inward collision arrows at the waist x=0 (radius = 1/2 -> hit origin at t = -1/2!)
        waist_arrs = Group()
        for ph, acol in [(0.5 * np.pi, C_RED), (1.5 * np.pi, C_GOLD), (0.0, C_RED), (np.pi, C_GOLD)]:
            pw = peanut_offset(0.5 * np.pi, ph, 0.0)
            waist_arrs.add(arrow_3d_gl(pw, np.zeros(3), color=acol, shaft_radius=0.024, tip_radius=0.058, tip_height=0.13, buff=0.01))
        hit_o = _make_dot_gl(np.zeros(3), C_RED, 0.10)
        waist_arrs.deactivate_depth_test()

        hud1 = _make_hud(
            r"花生形紧致曲面（细腰瓶颈）",
            r"x=2\cos\theta,\;\rho=\sin\theta(\tfrac{1}{2}+\tfrac{3}{2}\cos^2\theta)",
            r"两端胖肚 $\rho_{\max}=\tfrac{8}{9}\approx 0.89$",
            r"中央细腰 $\rho(\tfrac{\pi}{2})=\tfrac{1}{2}$（最窄！）",
            r"内法线在 $t=-\tfrac{1}{2}$ 撞原点！",
            C_RED,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_RED,
        )
        cap = make_caption_gl(r"花生曲面两端最粗 $\rho=\tfrac{8}{9}$，但中央细腰半径仅 $\tfrac{1}{2}$——上下内法线在 $t=-\tfrac{1}{2}$ 处撞击原点！")

        self.play(
            FadeIn(header), FadeIn(hud1), FadeIn(cap),
            FadeIn(surf_s), FadeIn(wire), ShowCreation(waist_ring),
            FadeIn(waist_arrs), FadeIn(hit_o),
            run_time=1.1,
        )
        self.bring_to_front(waist_arrs, hit_o)
        self.wait(1.6)

        # ---- Phase 2: Safe uniform tube eps = 0.25 (< shoulder curvature radius ~0.385 < waist 0.5) ----
        s_in = ParametricSurface(
            lambda th, ph: peanut_offset(th, ph, -0.25),
            u_range=(0.005, np.pi - 0.005), v_range=(0, 2 * np.pi),
            resolution=(36, 30), color=C_BLUE, opacity=0.45,
        )
        s_out = ParametricSurface(
            lambda th, ph: peanut_offset(th, ph, +0.25),
            u_range=(0.005, np.pi - 0.005), v_range=(0, 2 * np.pi),
            resolution=(38, 30), color=C_GOLD, opacity=0.16,
        )
        s_in.deactivate_depth_test()
        s_out.deactivate_depth_test()

        out_grads = Group()
        for th in [0.18 * np.pi, 0.35 * np.pi, 0.50 * np.pi, 0.65 * np.pi, 0.82 * np.pi]:
            for ph in (0.5 * np.pi, 1.5 * np.pi, 0.0, np.pi):
                p = peanut_offset(th, ph, 0.0)
                nv = peanut_normal(th, ph)
                out_grads.add(arrow_3d_gl(p, p + 0.42 * nv, color=C_GREEN, shaft_radius=0.019, tip_radius=0.048, tip_height=0.11, buff=0.01))
        out_grads.deactivate_depth_test()

        hud2 = _make_hud(
            r"全空间延拓 $G:\mathbb{R}^3\to[-1,1]$",
            r"$\varepsilon = \tfrac{1}{4} < \tfrac{1}{2}$（安全管状邻域）",
            r"蓝内核 $\Omega_-$：$G \equiv -1$",
            r"金外壳 $\Omega_+$：$G \equiv +1$",
            r"零点集严格等于 $S$，$\nabla G|_S=N$！",
            C_GOLD,
            line1_color=C_BLUE_LIGHT,
            line2_color=C_GOLD,
            verdict_color=C_GREEN,
        )
        cap2 = make_caption_gl(r"取安全半径 $\varepsilon=\tfrac{1}{4}<\tfrac{1}{2}$：蓝内核恒为 $G=-1$，金外区恒为 $G=+1$，零点集精确锁定为 $S$！")

        self.play(
            FadeOut(hud1), FadeOut(cap), FadeOut(waist_arrs), FadeOut(hit_o),
            FadeIn(hud2), FadeIn(cap2), FadeIn(s_in), FadeIn(s_out), FadeIn(out_grads),
            run_time=1.05,
        )
        self.bring_to_front(out_grads)
        self.play(
            self.frame.animate.reorient(68, 62, 0, center=_screen_shifted_center(ctr, 68, 1.08), height=6.4),
            run_time=2.8, rate_func=smooth,
        )
        self.wait(1.3)
        _fade_out_all(self, run_time=0.50)
