"""
do Carmo《曲线与曲面的微分几何》 §2-2 正则曲面与正则值的原像 — Part 2 (Manim CE 2D)

包含 3 幕：
- Act8InverseImageProof:       Proposition 2 (正则值原像定理) — 等值面“拉直摊平”形变动画 + 反函数定理完整证明
- Act11Prop2ExamplesAndProp3:  椭球面/环面/f=z² 反例手算 + Proposition 3 (局部图像 + 证圆锥非正则) + Proposition 4
- Act12SurfacesOutro:          全节 4 卡片总览 + §2-3 参数变换与可微函数预告
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arrow,
    Create,
    DOWN,
    DashedLine,
    DecimalNumber,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LEFT,
    Line,
    MathTex,
    ORIGIN,
    ParametricFunction,
    RIGHT,
    RoundedRectangle,
    Scene,
    UP,
    VGroup,
    ValueTracker,
    WHITE,
    always_redraw,
    config,
    smooth,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.style import (  # noqa: E402
    AXIS_COLOR,
    BG_COLOR,
    C_BLUE,
    C_BLUE_LIGHT,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PANEL_BG,
    C_PURPLE,
    C_RED,
    C_TEAL,
    glowing_dot,
    make_caption,
    make_header,
    make_info_card,
    rich_zh,
    zh,
)

config.background_color = BG_COLOR


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.34) -> VGroup:
    new_cap = make_caption(text)
    if current is not None:
        scene.play(FadeOut(current, shift=DOWN * 0.05), run_time=0.16)
    scene.play(FadeIn(new_cap, shift=UP * 0.07), run_time=run_time)
    return new_cap


def _fit_w(mob, max_w: float):
    if mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    return mob


# ===========================================================================
# Act 8: Proposition 2 (正则值原像定理) — 弯曲等值面拉直动画 + 完整证明
# ===========================================================================
class Act8InverseImageProof(Scene):
    def construct(self):
        header = make_header("八、核心大定理：正则值原像定理与证明")
        self.play(FadeIn(header), run_time=0.38)

        cap = _swap_caption(
            self, None,
            r"第二章最强大的造曲面神器：给定方程 $f(x,y,z) = a$，何时它自动是一张光滑的正则曲面？只需看梯度 $\nabla f$！",
        )

        # Top theorem banner
        thm_in = VGroup(
            zh("命题 2（正则值原像定理，Inverse Image of a Regular Value）", font_size=19, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"设 $f: U \subset \mathbb{R}^3 \to \mathbb{R}$ 光滑；若对一切 $p \in f^{-1}(a)$ 均有 $\nabla f(p) = (f_x, f_y, f_z) \neq \mathbf{0}$（称 $a$ 为正则值），则 $f^{-1}(a)$ 是正则曲面！",
                font_size=15, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.08)
        _fit_w(thm_in, 12.2)
        thm_card = make_info_card(thm_in, border_color=C_GOLD, pad_x=0.30, pad_y=0.12)
        thm_card.to_edge(UP, buff=0.84)
        self.play(FadeIn(thm_card, shift=DOWN * 0.08), run_time=0.85)

        # Left live geometric visualization: F(x,y,z) = (x, y, f(x,y,z)) FLATTENING curved level surfaces!
        l_box = RoundedRectangle(
            corner_radius=0.16, width=5.45, height=4.48,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_TEAL, stroke_width=1.6,
        ).move_to(LEFT * 3.55 + DOWN * 0.30)
        lc = l_box.get_center() + DOWN * 0.02
        l_title_raw = rich_zh(r"$(x, z)$ 空间：弯曲等值面 $f = c$", font_size=16, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.30)
        l_title_flat = rich_zh(r"$(u, t)$ 空间：拉直成水平面 $t = c$！", font_size=16, color=C_GOLD, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.30)
        l_title_back = rich_zh(r"$F^{-1}$ 映回：局部图像 $z = h(x, y)$", font_size=16, color=C_GREEN, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.30)

        # Vertical grid lines x = const stay FIXED under F(x, y, z) = (x, y, f(x, y, z))!
        v_grid = VGroup(*[
            DashedLine(lc + np.array([xv, -1.42, 0]), lc + np.array([xv, 1.42, 0]), color=AXIS_COLOR, stroke_width=1.1, stroke_opacity=0.45)
            for xv in np.linspace(-1.85, 1.85, 7)
        ])

        morph = ValueTracker(0.0)  # 0 = curved level sets f(x,z)=c, 1 = flattened horizontal lines t=c

        def _level_z(x: float, c_val: float, m: float) -> float:
            bend = (1.0 - m) * (0.42 * np.sin(1.28 * x) + 0.14 * (x**2) - 0.18)
            return c_val + bend

        c_levels = [-0.88, -0.44, 0.0, 0.44, 0.88]

        def _draw_levels():
            m = morph.get_value()
            grp = VGroup()
            for cv in c_levels:
                is_main = abs(cv) < 1e-6
                col = C_GOLD if is_main else C_BLUE
                sw = 4.6 if is_main else 2.0
                op = 1.0 if is_main else 0.55
                crv = ParametricFunction(
                    lambda x, cc=cv: lc + np.array([x, _level_z(x, cc, m), 0.0]),
                    t_range=[-2.05, 2.05], color=col, stroke_width=sw, stroke_opacity=op,
                )
                grp.add(crv)
            # Highlight point p at x = 0.25 on main level c = 0
            px = 0.25
            pz = _level_z(px, 0.0, m)
            p_world = lc + np.array([px, pz, 0.0])
            # Draw vertical normal/gradient indicator showing f_z(p) != 0
            grad_a = Arrow(p_world, p_world + UP * 0.62, color=C_RED, buff=0.06, stroke_width=3.0, tip_length=0.13)
            grp.add(grad_a, glowing_dot(p_world, color=C_GOLD, radius=0.072))
            return grp

        levels_mob = always_redraw(_draw_levels)
        l_badge_f = MathTex(r"F(x,y,z) = (x,\;y,\;f(x,y,z))", font_size=18, color=C_TEAL).move_to(l_box.get_bottom() + UP * 0.30)
        l_badge_inv = MathTex(r"F^{-1}(u,v,t) = (u,\;v,\;g(u,v,t))", font_size=18, color=C_BLUE_LIGHT).move_to(l_box.get_bottom() + UP * 0.30)
        fz_lbl = MathTex(r"f_z(p) \neq 0", font_size=16, color=C_RED)
        fz_lbl.add_background_rectangle(color=C_PANEL_BG, opacity=0.90, buff=0.045)
        fz_lbl.set_z_index(10)
        fz_lbl.add_updater(lambda m: m.move_to(lc + np.array([-0.55, _level_z(-0.55, 0.22, morph.get_value()), 0.0])))
        fz_lbl.update()

        # Right card: Complete 5-step proof via Inverse Function Theorem (equal height 4.48 with l_box!)
        rt = zh("完整证明（反函数定理「拉直」曲面）", font_size=18, color=C_TEAL, weight="BOLD")
        s1 = rich_zh(r"1. 任取 $p \in f^{-1}(a)$。因 $\nabla f(p) \neq \mathbf{0}$，不妨设 $f_z(p) \neq 0$。", font_size=14, color=C_MUTED)
        s2 = VGroup(
            rich_zh(r"2. 构造辅助映射 $F: U \to \mathbb{R}^3$（保 $x,y$，把 $f$ 当新高度 $t$）：", font_size=14, color=C_MUTED),
            MathTex(r"F(x, y, z) = \bigl(x,\; y,\; f(x, y, z)\bigr) = (u,\; v,\; t)", font_size=20, color=C_TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        s3 = VGroup(
            rich_zh(r"3. 计算 $3\times 3$ Jacobian 行列式（下三角矩阵！）：", font_size=14, color=C_MUTED),
            MathTex(
                r"\det(dF_p) = \det\begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ f_x & f_y & f_z \end{pmatrix} = f_z(p) \neq 0",
                font_size=19, color=C_GOLD,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        s4 = VGroup(
            rich_zh(r"4. 由反函数定理，$F$ 在 $p$ 邻域 $V$ 可光滑求逆：", font_size=14, color=C_MUTED),
            MathTex(r"F^{-1}(u, v, t) = \bigl(u,\; v,\; g(u, v, t)\bigr)", font_size=20, color=C_BLUE_LIGHT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        s5 = VGroup(
            rich_zh(r"5. 令 $t = a$：水平集局部化为光滑函数图像（由命题 1 证毕！）：", font_size=14, color=C_MUTED),
            MathTex(r"f(x,y,z) = a \;\Longleftrightarrow\; z = g(x, y, a) =: h(x, y)\;\;\blacksquare", font_size=19, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)

        r_in = VGroup(rt, s1, s2, s3, s4, s5).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        _fit_w(r_in, 6.18)
        r_box_eq = RoundedRectangle(
            corner_radius=0.16, width=6.78, height=4.48,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_BLUE, stroke_width=1.6,
        ).move_to(RIGHT * 2.95 + DOWN * 0.30)
        r_in.move_to(r_box_eq.get_center()).align_to(r_box_eq.get_left() + RIGHT * 0.30, LEFT)
        r_card = VGroup(r_box_eq, r_in)

        self.play(FadeIn(l_box, l_title_raw, v_grid, levels_mob, l_badge_f, fz_lbl), run_time=1.05)
        self.play(FadeIn(r_card[0]), FadeIn(rt, s1), run_time=0.75)
        self.wait(0.75)
        self.play(FadeIn(s2, shift=UP * 0.05), run_time=0.75)

        # FLATTEN animation! Watch curved level surfaces morph into horizontal lines t = c!
        cap = _swap_caption(
            self, cap,
            r"核心几何动画：$F$ 保持竖直虚线 $x, y$ 不动，沿 $z$ 方向拉伸，把弯曲的等值面 $f=a$ 丝滑「摊平」成水平面 $t=a$！",
        )
        self.play(FadeOut(l_title_raw), run_time=0.18)
        self.play(morph.animate.set_value(1.0), FadeIn(l_title_flat), run_time=2.4, rate_func=smooth)
        self.play(FadeIn(s3, shift=UP * 0.05), run_time=0.85)
        self.wait(0.95)

        # UN-FLATTEN (F^{-1}) animation!
        cap = _swap_caption(
            self, cap,
            r"因 $\det(dF_p) = f_z(p) \neq 0$，反函数定理保证可以倒着映回 $F^{-1}$ —— 令 $t=a$ 就解出显函数 $z = h(x, y)$！",
        )
        self.play(FadeIn(s4, shift=UP * 0.05), run_time=0.8)
        self.play(FadeOut(l_title_flat), FadeOut(l_badge_f), run_time=0.18)
        self.play(morph.animate.set_value(0.0), FadeIn(l_title_back), FadeIn(l_badge_inv), run_time=2.0, rate_func=smooth)
        self.play(FadeIn(s5, shift=UP * 0.05), run_time=0.8)
        self.play(Indicate(s5[1], color=C_GOLD, scale_factor=1.03), run_time=0.65)
        self.wait(2.5)

        fz_lbl.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 11: 经典例题手算（椭球/环面/f=z² 反例）+ Prop. 3 & Prop. 4
# ===========================================================================
class Act11Prop2ExamplesAndProp3(Scene):
    def construct(self):
        header = make_header("十一、经典例题手算与命题 3、4")
        self.play(FadeIn(header), run_time=0.38)

        # --- Part A: 3 Concrete Applications & Critical Value Warning ---
        cap = _swap_caption(
            self, None,
            r"用命题 2 秒杀椭球面与环面——同时牢记：$a$ 是正则值只是「充分非必要」条件！",
        )

        def _ex_card(x_pos: float, title_s: str, eq_s: str, grad_s: str, check_s: str, verdict_s: str, col: str) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.16, width=4.08, height=4.42,
                fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=col, stroke_width=1.6,
            ).move_to(np.array([x_pos, 0.14, 0.0]))
            tm = zh(title_s, font_size=18, color=col, weight="BOLD").move_to(box.get_top() + DOWN * 0.38)
            em = MathTex(eq_s, font_size=18, color=WHITE)
            _fit_w(em, 3.65)
            em.move_to(box.get_top() + DOWN * 1.15)
            gm = MathTex(grad_s, font_size=20, color=C_BLUE_LIGHT)
            _fit_w(gm, 3.68)
            gm.move_to(box.get_center() + UP * 0.14)
            cm = rich_zh(check_s, font_size=14, color=C_MUTED, aligned_edge=ORIGIN)
            _fit_w(cm, 3.62)
            cm.move_to(box.get_bottom() + UP * 1.18)
            vm = rich_zh(verdict_s, font_size=15, color=col, weight="BOLD")
            _fit_w(vm, 3.62)
            vm.move_to(box.get_bottom() + UP * 0.40)
            return VGroup(box, tm, em, gm, cm, vm)

        ex1 = _ex_card(
            -4.38, "例 1：椭球面",
            r"f = \frac{x^2}{a^2}+\frac{y^2}{b^2}+\frac{z^2}{c^2} = 1",
            r"\nabla f = \Bigl(\tfrac{2x}{a^2},\,\tfrac{2y}{b^2},\,\tfrac{2z}{c^2}\Bigr)",
            r"$\nabla f = \mathbf{0} \iff (0,0,0)$" + "\n" + r"唯一临界值 $f(0,0,0) = 0 \neq 1$",
            r"$1$ 为正则值 $\Rightarrow$ 正则曲面！",
            C_GREEN,
        )
        ex2 = _ex_card(
            0.0, r"例 2：环面 $T^2$ ($0<r<a$)",
            r"f = (\rho - a)^2 + z^2 = r^2",
            r"\nabla f = \Bigl(2(\rho-a)\tfrac{x}{\rho},\,2(\rho-a)\tfrac{y}{\rho},\,2z\Bigr)",
            r"$\rho = \sqrt{x^2+y^2} > 0$" + "\n" + r"$\nabla f = \mathbf{0} \iff \rho=a, z=0 \Rightarrow f=0$",
            r"$r^2 > 0$ 正则值 $\Rightarrow$ 正则曲面！",
            C_GOLD,
        )
        # Keep title pure LaTeX via rich_zh on ex2!
        ex2_t = rich_zh(r"例 2：环面 $T^2$（$0<r<a$）", font_size=18, color=C_GOLD, weight="BOLD").move_to(ex2[0].get_top() + DOWN * 0.38)
        ex2 = VGroup(ex2[0], ex2_t, ex2[2], ex2[3], ex2[4], ex2[5])

        ex3 = _ex_card(
            4.38, "警告反例：充分非必要！",
            r"f(x, y, z) = z^2 = 0",
            r"\nabla f = (0,\; 0,\; 2z)",
            r"在 $z=0$ 上处处 $\nabla f = \mathbf{0}$" + "\n" + r"故 $0$ 是临界值（非正则值）",
            r"但 $f^{-1}(0)$ 是平面（正则！）",
            C_RED,
        )

        self.play(FadeIn(ex1, shift=UP * 0.14), run_time=0.8)
        self.wait(0.9)
        self.play(FadeIn(ex2, shift=UP * 0.14), run_time=0.85)
        self.wait(1.0)
        self.play(FadeIn(ex3, shift=UP * 0.14), run_time=0.85)
        self.wait(2.0)

        self.play(FadeOut(ex1, ex2, ex3), run_time=0.55)

        # --- Part B: Proposition 3 (Every regular surface is locally a graph!) & Proposition 4 ---
        cap = _swap_caption(
            self, cap,
            r"收尾两条超实用定理：命题 3 告诉我们「正则曲面局部皆为函数图像」，一锤定音证单叶圆锥非正则！",
        )

        # Left card: Prop 3 + Proof + Cone is NOT a regular surface under ANY parametrization!
        p3_t = zh("命题 3：正则曲面局部必为函数图像", font_size=20, color=C_BLUE_LIGHT, weight="BOLD")
        p3_s = rich_zh(
            r"若 $S$ 是正则曲面，$p \in S$，则在 $p$ 某邻域内 $S$ 必形如"
            + "\n"
            + r"$z=h(x,y)$、$x=h(y,z)$ 或 $y=h(x,z)$ 之一！",
            font_size=15, color=WHITE, aligned_edge=LEFT,
        )
        p3_pf = VGroup(
            rich_zh(r"证明（$2$ 行反函数定理）：", font_size=15, color=C_GOLD, weight="BOLD"),
            MathTex(r"\frac{\partial(x,y)}{\partial(u,v)}(q) \neq 0 \;\Longrightarrow\; (u,v) = \phi(x,y)", font_size=20, color=C_BLUE_LIGHT),
            MathTex(r"\Longrightarrow\; z = z\bigl(\phi(x,y)\bigr) =: h(x,y) \in C^\infty\;\;\blacksquare", font_size=20, color=C_GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        p3_div = Line(LEFT * 2.68, RIGHT * 2.68, color=AXIS_COLOR, stroke_width=1.2)
        p3_app = VGroup(
            rich_zh(r"杀手应用：证单叶圆锥 $z = \sqrt{x^2+y^2}$ 非正则！", font_size=16, color=C_RED, weight="BOLD"),
            rich_zh(r"• 投影到 $xy$：$z = \sqrt{x^2+y^2}$ 在 $(0,0)$ 不可微；", font_size=15, color=C_MUTED),
            rich_zh(r"• 投影到 $yz$/$xz$：$z>0$ 时 $x = \pm\sqrt{z^2-y^2}$ 非单值！", font_size=15, color=C_MUTED),
            rich_zh(r"$\Rightarrow$ 任何参数化都不可能使其成为正则曲面！", font_size=15, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)

        p3_in = VGroup(p3_t, p3_s, p3_pf, p3_div, p3_app).arrange(DOWN, aligned_edge=LEFT, buff=0.17)
        _fit_w(p3_in, 5.52)
        p3_box = RoundedRectangle(corner_radius=0.16, width=6.05, height=4.48, fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_BLUE, stroke_width=1.6).move_to(LEFT * 3.28 + UP * 0.14)
        p3_in.align_to(p3_box.get_top() + DOWN * 0.34, UP).align_to(p3_box.get_left() + RIGHT * 0.27, LEFT)
        p3_card = VGroup(p3_box, p3_in)

        # Right card: Prop 4 (Shortcut — skip verifying continuity of x^{-1}!)
        p4_t = zh("命题 4：省去验同胚的实用捷径", font_size=20, color=C_PURPLE, weight="BOLD")
        p4_s = rich_zh(
            r"设 $S$ 已经是正则曲面（例如刚用命题 2 证完！）。"
            + "\n"
            + r"若映射 $\mathbf{x}: U \subset \mathbb{R}^2 \to S$ 满足：",
            font_size=15, color=WHITE, aligned_edge=LEFT,
        )
        p4_list = VGroup(
            rich_zh(r"① $\mathbf{x}$ 为 $C^\infty$ 光滑映射；", font_size=16, color=C_BLUE_LIGHT),
            rich_zh(r"② $\mathbf{x}$ 为单射（无自交）；", font_size=16, color=C_GREEN),
            rich_zh(r"③ $d\mathbf{x}_q$ 处处单射（$\mathbf{x}_u \wedge \mathbf{x}_v \neq \mathbf{0}$）；", font_size=16, color=C_GOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        p4_res = rich_zh(r"$\Longrightarrow\quad \mathbf{x}^{-1}$ 自动连续！（无需再验同胚）", font_size=17, color=C_PURPLE, weight="BOLD")
        p4_div = Line(LEFT * 2.68, RIGHT * 2.68, color=AXIS_COLOR, stroke_width=1.2)
        p4_tip = rich_zh(
            r"实战黄金组合拳：" + "\n" + r"先用命题 2（算 $\nabla f \neq \mathbf{0}$）证 $S$ 是正则曲面，" + "\n" + r"再用命题 4 轻松验证经纬度与环面角参数化！",
            font_size=15, color=C_TEAL, aligned_edge=LEFT,
        )
        p4_in = VGroup(p4_t, p4_s, p4_list, p4_res, p4_div, p4_tip).arrange(DOWN, aligned_edge=LEFT, buff=0.19)
        _fit_w(p4_in, 5.52)
        p4_box = RoundedRectangle(corner_radius=0.16, width=6.05, height=4.48, fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_PURPLE, stroke_width=1.6).move_to(RIGHT * 3.28 + UP * 0.14)
        p4_in.align_to(p4_box.get_top() + DOWN * 0.34, UP).align_to(p4_box.get_left() + RIGHT * 0.27, LEFT)
        p4_card = VGroup(p4_box, p4_in)

        self.play(FadeIn(p3_card, shift=RIGHT * 0.12), run_time=1.0)
        self.wait(1.4)
        cap = _swap_caption(
            self, cap,
            r"而命题 4 让我们在已知 $S$ 是正则曲面时，免去繁琐的拓扑检查：光滑 $+$ 单射 $+$ 正则 $\Rightarrow$ 逆映射自动连续！",
        )
        self.play(FadeIn(p4_card, shift=LEFT * 0.12), run_time=1.0)
        self.play(Indicate(p4_res, color=C_GOLD, scale_factor=1.03), run_time=0.65)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 12: 全节 4 卡片总览 + §2-3 参数变换与可微函数预告
# ===========================================================================
class Act12SurfacesOutro(Scene):
    def construct(self):
        header = make_header("十二、全节总结与下节预告")
        self.play(FadeIn(header), run_time=0.38)

        cards_data = [
            ("1. 三条黄金定义", r"\mathbf{x}: U \xrightarrow{\approx} V \cap S", r"光滑 $C^\infty$、同胚、" + "\n" + r"正则 $\mathbf{x}_u\wedge\mathbf{x}_v \neq \mathbf{0}$", C_GOLD),
            ("2. 三大经典反例", r"z=|x|,\; \sqrt{x^2+y^2},\; 8", "折痕、圆锥尖点、\n8 字柱面逆不连续", C_RED),
            ("3. 四大判定命题", r"\nabla f(p) \neq \mathbf{0}", "图像 / 正则值原像 /\n局部图像 / 自动同胚", C_BLUE_LIGHT),
            ("4. 经典曲面图谱", r"S^2,\; T^2,\; x^2+y^2-z^2=a", "球极投影 2 片覆盖，\n临界值触发奇点相变", C_GREEN),
        ]

        cards = VGroup()
        for idx, (title_s, math_s, desc_s, col) in enumerate(cards_data):
            t_m = zh(title_s, font_size=20, color=col, weight="BOLD")
            if idx == 1:
                m_m = MathTex(r"|x|,\;\sqrt{x^2+y^2},\;(\sin t,\sin 2t)", font_size=17, color=WHITE)
            else:
                m_m = MathTex(math_s, font_size=19, color=WHITE)
            _fit_w(m_m, 2.66)
            d_m = rich_zh(desc_s, font_size=16, color=C_MUTED, aligned_edge=ORIGIN)
            _fit_w(d_m, 2.70)
            box = RoundedRectangle(
                corner_radius=0.18, width=3.12, height=3.00,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            t_m.move_to(box.get_top() + DOWN * 0.54)
            m_m.move_to(box.get_center() + DOWN * 0.02)
            d_m.move_to(box.get_bottom() + UP * 0.64)
            cards.add(VGroup(box, t_m, m_m, d_m))

        cards.arrange(RIGHT, buff=0.26).move_to(UP * 0.86)

        cap = _swap_caption(
            self, None,
            r"§2-2 为整个曲面论打下了最坚实的地基：定义、反例与正则值原像定理让我们能轻松驾驭三维空间里的各种光滑曲面！",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.16), run_time=0.48)
        self.wait(0.9)

        teaser_in = VGroup(
            zh("下一节 §2-3：参数变换与曲面上的可微函数", font_size=23, color=C_GOLD, weight="BOLD"),
            rich_zh(
                r"两张重叠坐标片 $\mathbf{x}, \mathbf{y}$ 如何光滑衔接？转移映射 $h = \mathbf{x}^{-1}\circ\mathbf{y}$ 是微分同胚 $\Rightarrow$ 曲面上的微积分与坐标无关！",
                font_size=18, color=WHITE,
            ),
        ).arrange(DOWN, buff=0.19)
        _fit_w(teaser_in, 11.8)
        teaser_card = make_info_card(teaser_in, border_color=C_GOLD, pad_x=0.40, pad_y=0.24)
        teaser_card.next_to(cards, DOWN, buff=0.60)

        cap = _swap_caption(
            self, cap,
            r"下一节 §2-3，我们将证明不同地图之间的参数变换自动是光滑微分同胚——这正是现代流形理论的起点！",
        )
        self.play(Indicate(cards[2][0], color=C_GOLD, scale_factor=1.04), run_time=0.6)
        self.play(FadeIn(teaser_card, shift=UP * 0.18), run_time=0.85)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.85)
