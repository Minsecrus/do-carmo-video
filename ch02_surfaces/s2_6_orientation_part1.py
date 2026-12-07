r"""
do Carmo《曲线与曲面的微分几何》 §2-6 曲面的定向 — Part 1 (Manim CE 2D)
(Orientation of Surfaces)

包含 4 幕：
- Act1OrientationIntro:       开篇主标题 + 二维蚂蚁「手性时钟」绕闭路归来对比 + 全节 4 步路线图
- Act2BasisAndJacobian:       切平面 T_p(S) 的两种定向 + 换参数链式法则与叉积 Jacobian 变换 + 动态旋转 vs 镜像翻转
- Act3DefOrientableAndCharts: 定义 1 (可定向曲面) + 连通曲面恰 2 种定向证明 + 双图卡连通交集定理 + 球面球极反演验算
- Act5Prop1NormalFieldProof:  命题 1 (单位法向量场判别法) 双向完整严格证明 + 连通图卡必要性与连续即光滑备注
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Arc,
    Arrow,
    Circle,
    Create,
    CurvedArrow,
    DOWN,
    DashedLine,
    DecimalNumber,
    Dot,
    Ellipse,
    FadeIn,
    FadeOut,
    Indicate,
    LEFT,
    Line,
    MathTex,
    NumberPlane,
    ORIGIN,
    Polygon,
    RIGHT,
    RoundedRectangle,
    Scene,
    UP,
    UR,
    VGroup,
    ValueTracker,
    WHITE,
    Write,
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
    C_PANEL_BORDER,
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


def _fixed_w_card(
    inner: VGroup,
    width: float,
    border_color: str,
    pad_x: float = 0.25,
    pad_y: float = 0.14,
) -> VGroup:
    _fit_w(inner, width - pad_x * 2)
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=inner.height + pad_y * 2,
        fill_color=C_PANEL_BG,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.55,
    )
    inner.move_to(box.get_left() + RIGHT * (pad_x + inner.width / 2.0))
    return VGroup(box, inner)


def _top_aligned_card(
    lines: list,
    width: float,
    height: float,
    border_color: str,
    pad_x: float = 0.24,
    pad_y: float = 0.20,
    buff: float = 0.12,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.15,
        width=width,
        height=height,
        fill_color=C_PANEL_BG,
        fill_opacity=0.88,
        stroke_color=border_color,
        stroke_width=1.6,
    )
    max_lw = width - pad_x * 2
    fitted = [_fit_w(m, max_lw) for m in lines]
    inn = VGroup(*fitted).arrange(DOWN, aligned_edge=LEFT, buff=buff)
    if inn.height > height - pad_y * 1.8:
        inn.scale_to_fit_height(height - pad_y * 1.8)
    inn.align_to(box, UP + LEFT).shift(DOWN * pad_y + RIGHT * pad_x)
    return VGroup(box, inn)


def _make_chiral_clock(center: np.ndarray, radius: float, handedness: float, color: str) -> VGroup:
    """Small chiral orientation gauge: circle + radial base vec + curved spin arrow (+1 CCW, -1 CW)."""
    ring = Circle(radius=radius, color=color, stroke_width=2.2, fill_color=C_PANEL_BG, fill_opacity=0.75).move_to(center)
    u_vec = Arrow(
        center,
        center + RIGHT * (radius * 0.78),
        buff=0,
        stroke_width=2.6,
        color=C_BLUE_LIGHT,
        max_tip_length_to_length_ratio=0.34,
    )
    v_dir = UP if handedness >= 0 else DOWN
    v_vec = Arrow(
        center,
        center + v_dir * (radius * 0.78),
        buff=0,
        stroke_width=2.6,
        color=C_GREEN if handedness >= 0 else C_RED,
        max_tip_length_to_length_ratio=0.34,
    )
    arc_r = radius * 0.48
    if handedness >= 0:
        arc = Arc(radius=arc_r, start_angle=0.12, angle=np.pi * 0.42, arc_center=center, color=C_GOLD, stroke_width=2.2)
    else:
        arc = Arc(radius=arc_r, start_angle=-0.12, angle=-np.pi * 0.42, arc_center=center, color=C_RED, stroke_width=2.2)
    tag = MathTex(r"+" if handedness >= 0 else r"-", font_size=18, color=C_GREEN if handedness >= 0 else C_RED)
    tag.move_to(center + LEFT * (radius * 0.45) + (DOWN if handedness >= 0 else UP) * (radius * 0.35))
    return VGroup(ring, arc, u_vec, v_vec, tag)


# ===========================================================================
# Act 1: 开篇主标题 + 二维蚂蚁「手性时钟」绕闭路对比 + 全节 4 步路线图
# ===========================================================================
class Act1OrientationIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.55)

        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 2 章 2-6 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = zh("曲面的定向", font_size=56, serif=True, weight="BOLD")
        main_title.set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{Orientation of Surfaces}", font_size=30, color=C_MUTED)
        divider = Line(LEFT * 4.3, RIGHT * 4.3, color=C_GOLD, stroke_width=2.1)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.25).move_to(UP * 0.50)
        hook = rich_zh(
            r"如果一只二维蚂蚁带着「逆时针小钟」沿曲面走一圈回到起点，指针会突然倒着转吗？",
            font_size=22,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.45)
        _fit_w(hook, 12.1)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.8,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.86,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), Write(main_title), run_time=1.3)
        self.play(FadeIn(en_title, shift=UP * 0.10), Create(divider), run_time=0.65)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.75)
        self.wait(1.45)
        self.play(FadeOut(backdrop, title_group, hook), run_time=0.6)

        # ---- PART B: Chiral clock trip comparison (Cylinder vs Möbius strip) ----
        header = make_header("一、直觉引入：局部左右手与整体「翻面」")
        self.play(FadeIn(header), run_time=0.35)
        cap = _swap_caption(
            self,
            None,
            r"每张曲面在局部都能分清「逆时针与顺时针」；真正的奥秘在于：绕闭路走一圈后，手性还能保持一致吗？",
        )

        # Left panel: Orientable loop (same-way gluing strip)
        l_box = RoundedRectangle(
            corner_radius=0.18, width=5.75, height=4.05,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_GREEN, stroke_width=1.6,
        ).move_to(LEFT * 3.25 + UP * 0.10)
        l_title = rich_zh(r"双侧可定向（如圆柱面、球面）", font_size=19, color=C_GREEN, weight="BOLD").move_to(l_box.get_top() + DOWN * 0.42)
        l_sub = rich_zh(r"左右边同向粘合：$\mathbf{e}_1,\mathbf{e}_2$ 绕行后不变", font_size=14, color=C_MUTED).next_to(l_title, DOWN, buff=0.08)

        l_strip = RoundedRectangle(
            corner_radius=0.06, width=4.30, height=1.35,
            fill_color=C_BLUE, fill_opacity=0.18, stroke_color=C_BLUE_LIGHT, stroke_width=1.8,
        ).move_to(l_box.get_center() + DOWN * 0.12)
        l_edge_l = Arrow(l_strip.get_corner(DOWN + LEFT), l_strip.get_corner(UP + LEFT), buff=0, color=C_GREEN, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
        l_edge_r = Arrow(l_strip.get_corner(DOWN + RIGHT), l_strip.get_corner(UP + RIGHT), buff=0, color=C_GREEN, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
        l_path = DashedLine(l_strip.get_left() + RIGHT * 0.25, l_strip.get_right() + LEFT * 0.25, color=C_GOLD, stroke_width=2.0)
        l_start_dot = glowing_dot(l_strip.get_left() + RIGHT * 0.16, C_GOLD, 0.055)
        l_verdict = rich_zh(r"归来：仍为正定向 $+$（右手 $\to$ 右手）", font_size=15, color=C_GREEN, weight="BOLD").move_to(l_box.get_bottom() + UP * 0.42)

        # Right panel: Non-orientable loop (half-twist gluing strip)
        r_box = RoundedRectangle(
            corner_radius=0.18, width=5.75, height=4.05,
            fill_color=C_PANEL_BG, fill_opacity=0.84, stroke_color=C_RED, stroke_width=1.6,
        ).move_to(RIGHT * 3.25 + UP * 0.10)
        r_title = rich_zh(r"单侧不可定向（如莫比乌斯带）", font_size=19, color=C_RED, weight="BOLD").move_to(r_box.get_top() + DOWN * 0.42)
        r_sub = rich_zh(r"左右边反向粘合：跨过接缝发生镜像反射！", font_size=14, color=C_MUTED).next_to(r_title, DOWN, buff=0.08)

        r_strip = RoundedRectangle(
            corner_radius=0.06, width=4.30, height=1.35,
            fill_color=C_PURPLE, fill_opacity=0.18, stroke_color=C_PURPLE, stroke_width=1.8,
        ).move_to(r_box.get_center() + DOWN * 0.12)
        r_edge_l = Arrow(r_strip.get_corner(DOWN + LEFT), r_strip.get_corner(UP + LEFT), buff=0, color=C_GOLD, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
        r_edge_r = Arrow(r_strip.get_corner(UP + RIGHT), r_strip.get_corner(DOWN + RIGHT), buff=0, color=C_RED, stroke_width=4.0, max_tip_length_to_length_ratio=0.22)
        r_path = DashedLine(r_strip.get_left() + RIGHT * 0.25, r_strip.get_right() + LEFT * 0.25, color=C_GOLD, stroke_width=2.0)
        r_start_dot = glowing_dot(r_strip.get_left() + RIGHT * 0.16, C_GOLD, 0.055)
        r_verdict = rich_zh(r"归来：翻成负定向 $-$（右手 $\to$ 左手！）", font_size=15, color=C_RED, weight="BOLD").move_to(r_box.get_bottom() + UP * 0.42)

        self.play(
            FadeIn(l_box, l_title, l_sub, l_strip, l_edge_l, l_edge_r, l_path, l_start_dot),
            FadeIn(r_box, r_title, r_sub, r_strip, r_edge_l, r_edge_r, r_path, r_start_dot),
            run_time=0.85,
        )

        # Animate two chiral clocks traveling across the strips
        t_trk = ValueTracker(0.0)
        lx0, lx1, ly = l_strip.get_left()[0] + 0.68, l_strip.get_right()[0] - 0.56, l_strip.get_center()[1]
        rx0, rx1, ry = r_strip.get_left()[0] + 0.68, r_strip.get_right()[0] - 0.56, r_strip.get_center()[1]

        l_ref = _make_chiral_clock(np.array([lx0, ly, 0.0]), 0.34, +1.0, C_GREEN).set_opacity(0.35)
        r_ref = _make_chiral_clock(np.array([rx0, ry, 0.0]), 0.34, +1.0, C_GREEN).set_opacity(0.35)
        l_clk = always_redraw(lambda: _make_chiral_clock(
            np.array([lx0 + (lx1 - lx0) * t_trk.get_value(), ly, 0.0]), 0.34, +1.0, C_GREEN
        ))
        r_clk = always_redraw(lambda: _make_chiral_clock(
            np.array([rx0 + (rx1 - rx0) * t_trk.get_value(), ry, 0.0]), 0.34, +1.0, C_GREEN
        ))
        self.play(FadeIn(l_ref, r_ref, l_clk, r_clk), run_time=0.45)
        self.play(t_trk.animate.set_value(1.0), run_time=1.8, rate_func=smooth)

        # Wrap across the seam: left stays +1, right flips to -1!
        l_clk_wrap = _make_chiral_clock(np.array([lx0 + 1.24, ly, 0.0]), 0.34, +1.0, C_GREEN)
        r_clk_wrap = _make_chiral_clock(np.array([rx0 + 1.24, ry, 0.0]), 0.34, -1.0, C_RED)
        l_eq_bg = RoundedRectangle(corner_radius=0.08, width=0.40, height=0.38, fill_color=C_PANEL_BG, fill_opacity=0.95, stroke_color=C_GREEN, stroke_width=1.2).move_to(np.array([lx0 + 0.62, ly, 0.0]))
        r_neq_bg = RoundedRectangle(corner_radius=0.08, width=0.40, height=0.38, fill_color=C_PANEL_BG, fill_opacity=0.95, stroke_color=C_RED, stroke_width=1.2).move_to(np.array([rx0 + 0.62, ry, 0.0]))
        l_eq = VGroup(l_eq_bg, MathTex(r"=", font_size=26, color=C_GREEN).move_to(l_eq_bg.get_center()))
        r_neq = VGroup(r_neq_bg, MathTex(r"\neq", font_size=26, color=C_RED).move_to(r_neq_bg.get_center()))

        l_clk_end = _make_chiral_clock(np.array([lx1, ly, 0.0]), 0.34, +1.0, C_GREEN)
        r_clk_end = _make_chiral_clock(np.array([rx1, ry, 0.0]), 0.34, +1.0, C_GREEN)
        self.remove(l_clk, r_clk)
        self.add(l_clk_end, r_clk_end)

        cap = _swap_caption(
            self,
            cap,
            r"跨过粘合缝回到起点：左侧小钟与起点完全重合；右侧经半扭粘合后上下颠倒，逆时针变成顺时针！",
        )
        self.play(
            l_ref.animate.set_opacity(1.0),
            r_ref.animate.set_opacity(1.0),
            l_clk_end.animate.move_to(l_clk_wrap.get_center()),
            r_clk_end.animate.become(r_clk_wrap),
            run_time=1.05,
        )
        self.play(FadeIn(l_eq, r_neq, l_verdict, r_verdict), run_time=0.55)
        self.wait(1.3)

        self.play(
            FadeOut(
                l_box, l_title, l_sub, l_strip, l_edge_l, l_edge_r, l_path, l_start_dot,
                r_box, r_title, r_sub, r_strip, r_edge_l, r_edge_r, r_path, r_start_dot,
                l_ref, r_ref, l_clk_end, r_clk_end, l_eq, r_neq, l_verdict, r_verdict,
            ),
            run_time=0.5,
        )

        # ---- PART C: 4-step Roadmap ----
        cap = _swap_caption(
            self,
            cap,
            r"本节四步走：用 Jacobian 符号严格定义定向，建立法向量场与正则值判据，并彻底证透莫比乌斯带！",
        )
        steps_data = [
            ("STEP 1", "定向定义与换坐标", r"\det\!\left(\frac{\partial(u,v)}{\partial(\bar{u},\bar{v})}\right) > 0", "图册相容 · 双图卡定理\n球面双球极投影验算", C_BLUE_LIGHT),
            ("STEP 2", "命题 1 · 法向量场", r"N: S \longrightarrow S^2", "全局可微单位法场\n双向严格等价证明", C_GOLD),
            ("STEP 3", "莫比乌斯带与奇偶律", r"\det J_{W_1}=+1,\; \det J_{W_2}=-1", "两种严格不可定向证明\n$n$ 次半扭 3D 对比", C_RED),
            ("STEP 4", "命题 2 与整体拓扑", r"N = \frac{\nabla f}{|\nabla f|}", "正则值原像必可定向\n对径映射 · 克莱因瓶", C_PURPLE),
        ]
        cards = VGroup()
        for tag_s, name_s, eq_s, desc_s, col in steps_data:
            box = RoundedRectangle(
                corner_radius=0.18, width=3.02, height=3.20,
                fill_color=C_PANEL_BG, fill_opacity=0.88, stroke_color=col, stroke_width=1.7,
            )
            tag_m = MathTex(rf"\text{{{tag_s}}}", font_size=18, color=col).move_to(box.get_top() + DOWN * 0.38)
            name_m = _fit_w(zh(name_s, font_size=19, color=WHITE, weight="BOLD"), 2.66).next_to(tag_m, DOWN, buff=0.16)
            eq_m = _fit_w(MathTex(eq_s, font_size=21, color=col), 2.66).move_to(box.get_center() + DOWN * 0.14)
            desc_m = _fit_w(rich_zh(desc_s, font_size=14, color=C_MUTED, aligned_edge=ORIGIN), 2.66).move_to(box.get_bottom() + UP * 0.56)
            cards.add(VGroup(box, tag_m, name_m, eq_m, desc_m))
        cards.arrange(RIGHT, buff=0.28).move_to(UP * 0.16)

        for idx, card in enumerate(cards):
            self.play(FadeIn(card, shift=UP * 0.18), run_time=0.40)
            if idx < 3:
                arr = Arrow(
                    cards[idx].get_right(), cards[idx + 1].get_left(),
                    buff=0.05, color=C_MUTED, stroke_width=2.0, max_tip_length_to_length_ratio=0.45,
                )
                self.play(FadeIn(arr), run_time=0.14)

        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.65)


# ===========================================================================
# Act 2: 切平面 T_p(S) 的两种定向 + 换参数 Jacobian 与法向量符号变换律
# ===========================================================================
class Act2BasisAndJacobian(Scene):
    def construct(self):
        header = make_header(r"二、切平面定向与换坐标 $\det(J_h)$ 变换律")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"先看单个切平面 $T_p(S)$：两个有序基若过渡矩阵行列式为正，就定义同一种定向；因此 $T_p(S)$ 恰有两种定向！",
        )

        # ---- Left: Interactive animated basis in T_p(S) ----
        stage_box = RoundedRectangle(
            corner_radius=0.18, width=5.65, height=4.72,
            fill_color=C_PANEL_BG, fill_opacity=0.80, stroke_color=C_PANEL_BORDER, stroke_width=1.5,
        ).move_to(LEFT * 3.45 + DOWN * 0.08)
        stage_title = rich_zh(r"切平面 $T_p(S)$ 中的有序基变形", font_size=18, color=C_BLUE_LIGHT, weight="BOLD").move_to(stage_box.get_top() + DOWN * 0.36)

        origin_pt = stage_box.get_center() + DOWN * 0.10
        g_lines = VGroup()
        for k in np.linspace(-1.8, 1.8, 7):
            g_lines.add(Line(origin_pt + LEFT * 2.1 + UP * k * 0.72, origin_pt + RIGHT * 2.1 + UP * k * 0.72, color="#1E293B", stroke_width=0.9))
            g_lines.add(Line(origin_pt + DOWN * 1.35 + RIGHT * k * 1.05, origin_pt + UP * 1.35 + RIGHT * k * 1.05, color="#1E293B", stroke_width=0.9))

        # Reference basis {x_u, x_v}
        xu_ref = Arrow(origin_pt, origin_pt + RIGHT * 1.45, buff=0, color=C_MUTED, stroke_width=2.2, max_tip_length_to_length_ratio=0.18).set_opacity(0.55)
        xv_ref = Arrow(origin_pt, origin_pt + UP * 1.15, buff=0, color=C_MUTED, stroke_width=2.2, max_tip_length_to_length_ratio=0.20).set_opacity(0.55)
        xv_ref_lbl = MathTex(r"\mathbf{x}_v", font_size=20, color=C_MUTED).next_to(xv_ref.get_end(), LEFT, buff=0.10)

        ang_trk = ValueTracker(0.0)
        flip_trk = ValueTracker(1.0)  # +1 -> -1 smooth mirror reflection through x_u axis

        def _dyn_basis():
            th = ang_trk.get_value()
            fl = flip_trk.get_value()
            e1 = np.array([np.cos(th), np.sin(th), 0.0]) * 1.42
            e2_raw = np.array([-np.sin(th) + 0.18 * np.cos(th), np.cos(th) + 0.18 * np.sin(th), 0.0])
            e2 = np.array([e2_raw[0], fl * e2_raw[1], 0.0]) * 1.15 if abs(th) < 1e-3 else e2_raw * 1.15 * fl
            # Determinant in the reference frame (scaled by unit length)
            det_val = (e1[0] * e2[1] - e1[1] * e2[0]) / (1.42 * 1.15)
            col = C_GREEN if det_val > 0.04 else (C_RED if det_val < -0.04 else C_GOLD)
            pg = Polygon(
                origin_pt, origin_pt + e1, origin_pt + e1 + e2, origin_pt + e2,
                fill_color=col, fill_opacity=0.28, stroke_color=col, stroke_width=1.5,
            )
            a1 = Arrow(origin_pt, origin_pt + e1, buff=0, color=C_BLUE_LIGHT, stroke_width=3.6, max_tip_length_to_length_ratio=0.18)
            a2 = Arrow(origin_pt, origin_pt + e2, buff=0, color=col, stroke_width=3.6, max_tip_length_to_length_ratio=0.20)
            l1 = MathTex(r"\bar{\mathbf{x}}_{\bar{u}}", font_size=21, color=C_BLUE_LIGHT).move_to(origin_pt + e1 * 1.21)
            l2_pos = origin_pt + e2 * 1.24 if abs(fl) > 0.22 else origin_pt + e2 * 1.20 + UP * 0.28
            l2 = MathTex(r"\bar{\mathbf{x}}_{\bar{v}}", font_size=21, color=col).move_to(l2_pos)
            # Keep reference x_u label on the opposite side of the parallelogram, well away from tip & edge
            xu_side = DOWN if fl >= 0.0 else UP
            xu_lbl = MathTex(r"\mathbf{x}_u", font_size=19, color=C_MUTED).move_to(origin_pt + RIGHT * 0.80 + xu_side * 0.28)
            dot = Dot(origin_pt, radius=0.06, color=C_GOLD)
            # Normal indicator symbol (circle with dot = out +N, circle with cross = in -N)
            n_pos = stage_box.get_corner(UR) + LEFT * 0.78 + DOWN * 0.96
            n_circ = Circle(radius=0.22, color=col, stroke_width=2.2).move_to(n_pos)
            if det_val > 0.04:
                n_mark = Dot(n_pos, radius=0.065, color=col)
                n_txt = MathTex(r"\bar{N}=+N", font_size=17, color=col).next_to(n_circ, DOWN, buff=0.07)
            elif det_val < -0.04:
                n_mark = VGroup(
                    Line(n_pos + (-0.11, -0.11, 0), n_pos + (0.11, 0.11, 0), color=col, stroke_width=2.4),
                    Line(n_pos + (-0.11, 0.11, 0), n_pos + (0.11, -0.11, 0), color=col, stroke_width=2.4),
                )
                n_txt = MathTex(r"\bar{N}=-N", font_size=17, color=col).next_to(n_circ, DOWN, buff=0.07)
            else:
                n_mark = Line(n_pos + LEFT * 0.12, n_pos + RIGHT * 0.12, color=C_GOLD, stroke_width=2.4)
                n_txt = MathTex(r"\det=0!", font_size=17, color=C_GOLD).next_to(n_circ, DOWN, buff=0.07)
            return VGroup(pg, a1, a2, l1, l2, xu_lbl, dot, n_circ, n_mark, n_txt)

        basis_dyn = always_redraw(_dyn_basis)

        det_prefix = MathTex(r"\det(J_h) =", font_size=23, color=WHITE)
        det_num = DecimalNumber(1.00, num_decimal_places=2, include_sign=True, font_size=24, color=C_GREEN)
        det_row = VGroup(det_prefix, det_num).arrange(RIGHT, buff=0.10).move_to(stage_box.get_bottom() + UP * 0.36)

        def _upd_det(d: DecimalNumber):
            val = flip_trk.get_value()
            d.set_value(val)
            d.set_color(C_GREEN if val > 0.04 else (C_RED if val < -0.04 else C_GOLD))

        det_num.add_updater(_upd_det)

        self.play(
            FadeIn(stage_box, stage_title, g_lines, xu_ref, xv_ref, xv_ref_lbl),
            FadeIn(basis_dyn, det_row),
            run_time=0.75,
        )

        # ---- Right: Step-by-step rigorous derivation cards ----
        rx = RIGHT * 3.12
        rw = 6.38

        c1 = _fixed_w_card(
            VGroup(
                rich_zh(r"1. 换参数映射 $h = \mathbf{x}^{-1}\circ\bar{\mathbf{x}}: (\bar{u},\bar{v})\mapsto(u,v)$", font_size=15, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(
                    r"\bar{\mathbf{x}}_{\bar{u}} = \frac{\partial u}{\partial \bar{u}}\mathbf{x}_u + \frac{\partial v}{\partial \bar{u}}\mathbf{x}_v,\qquad"
                    r"\bar{\mathbf{x}}_{\bar{v}} = \frac{\partial u}{\partial \bar{v}}\mathbf{x}_u + \frac{\partial v}{\partial \bar{v}}\mathbf{x}_v",
                    font_size=20, color=WHITE,
                ),
                MathTex(
                    r"J_h = \frac{\partial(u,v)}{\partial(\bar{u},\bar{v})} = "
                    r"\begin{pmatrix} u_{\bar{u}} & u_{\bar{v}} \\ v_{\bar{u}} & v_{\bar{v}} \end{pmatrix},\quad \det(J_h)\neq 0",
                    font_size=20, color=C_GOLD,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.10),
            rw, C_BLUE_LIGHT, pad_y=0.13,
        )

        c2 = _fixed_w_card(
            VGroup(
                rich_zh(r"2. 叉积双线性与反对称展开（$\mathbf{x}_u\wedge\mathbf{x}_u=\mathbf{x}_v\wedge\mathbf{x}_v=\mathbf{0}$）", font_size=14.5, color=C_PURPLE, weight="BOLD"),
                MathTex(
                    r"\bar{\mathbf{x}}_{\bar{u}}\wedge\bar{\mathbf{x}}_{\bar{v}}"
                    r"= (u_{\bar{u}}\mathbf{x}_u + v_{\bar{u}}\mathbf{x}_v)\wedge(u_{\bar{v}}\mathbf{x}_u + v_{\bar{v}}\mathbf{x}_v)",
                    font_size=19, color=WHITE,
                ),
                MathTex(
                    r"= (u_{\bar{u}}v_{\bar{v}} - v_{\bar{u}}u_{\bar{v}})\,(\mathbf{x}_u\wedge\mathbf{x}_v)"
                    r"= \det(J_h)\,(\mathbf{x}_u\wedge\mathbf{x}_v)",
                    font_size=20, color=C_GOLD,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.10),
            rw, C_PURPLE, pad_y=0.13,
        )

        c3 = _fixed_w_card(
            VGroup(
                rich_zh(r"3. 取单位长度 $\implies$ 法向量符号完全由 $\det(J_h)$ 决定！", font_size=15, color=C_GOLD, weight="BOLD"),
                MathTex(
                    r"\bar{N} = \frac{\bar{\mathbf{x}}_{\bar{u}}\wedge\bar{\mathbf{x}}_{\bar{v}}}{|\bar{\mathbf{x}}_{\bar{u}}\wedge\bar{\mathbf{x}}_{\bar{v}}|}"
                    r"= \frac{\det(J_h)}{|\det(J_h)|}\frac{\mathbf{x}_u\wedge\mathbf{x}_v}{|\mathbf{x}_u\wedge\mathbf{x}_v|}"
                    r"= \operatorname{sgn}(\det J_h)\,N",
                    font_size=20, color=WHITE,
                ),
                VGroup(
                    rich_zh(r"$\det(J_h)>0 \Rightarrow \bar{N}=+N$（同向）", font_size=13.8, color=C_GREEN),
                    zh("；", font_size=14, color=C_MUTED),
                    rich_zh(r"$\det(J_h)<0 \Rightarrow \bar{N}=-N$（翻面！）", font_size=13.8, color=C_RED),
                ).arrange(RIGHT, buff=0.10),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.09),
            rw, C_GOLD, pad_y=0.11,
        )

        c4 = _fixed_w_card(
            VGroup(
                rich_zh(
                    r"4. 连续性推论：$h$ 是微分同胚 $\Rightarrow \det(J_h)$ 连续且处处非零；",
                    font_size=13.8, color=C_BLUE_LIGHT, weight="BOLD",
                ),
                rich_zh(
                    r"在重叠区 $\mathbf{x}(U)\cap\bar{\mathbf{x}}(\bar{U})$ 的每个连通分支上，$\det(J_h)$ 恒保持同号！",
                    font_size=13.6, color=WHITE,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06),
            rw, C_TEAL, pad_y=0.11,
        )

        rhs = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.12).move_to(rx + DOWN * 0.08)

        # Rotate basis smoothly (det stays +1) while showing card 1
        self.play(FadeIn(c1, shift=LEFT * 0.14), ang_trk.animate.set_value(0.68), run_time=1.0)
        self.play(ang_trk.animate.set_value(0.0), run_time=0.65)
        self.play(FadeIn(c2, shift=LEFT * 0.14), run_time=0.85)
        self.wait(0.45)

        cap = _swap_caption(
            self,
            cap,
            r"连续旋转无法把正定向变成负定向——除非穿过 $\det=0$（退化共线）压扁并镜像翻转，法向量立刻翻面！",
        )
        self.play(FadeIn(c3, shift=LEFT * 0.14), run_time=0.8)
        self.play(Indicate(c3[1][1], color=C_GOLD, scale_factor=1.04), run_time=0.55)

        # Animate crossing det = 0 to flip to -1!
        self.play(flip_trk.animate.set_value(0.0), run_time=0.75, rate_func=smooth)
        self.wait(0.35)
        self.play(flip_trk.animate.set_value(-1.0), run_time=0.75, rate_func=smooth)
        self.wait(0.6)

        self.play(FadeIn(c4, shift=LEFT * 0.14), run_time=0.75)
        cap = _swap_caption(
            self,
            cap,
            r"注意：$\det(\partial(\bar{u},\bar{v})/\partial(u,v)) = (\det J_h)^{-1}$ 与 $\det J_h$ 恒同号；连通分支上绝不会跳号！",
        )
        self.wait(1.7)
        det_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 3: 定义 1 (可定向曲面) + 连通曲面恰 2 种定向 + 双图卡定理 + 球面球极反演
# ===========================================================================
class Act3DefOrientableAndCharts(Scene):
    def construct(self):
        header = make_header("三、定义 1 · 双图卡定理与球面球极投影")
        self.play(FadeIn(header), run_time=0.35)

        # ---- PART A: Definition 1 + Intrinsic remark + Connected surface has 2 orientations ----
        cap = _swap_caption(
            self,
            None,
            r"把「所有重叠区 $\det(J_h) > 0$」提升为整体要求，就得到 do Carmo 的内蕴可定向定义！",
        )

        def_card = _fixed_w_card(
            VGroup(
                rich_zh(r"定义 1（可定向正则曲面 / Orientable Regular Surface）", font_size=19, color=C_GOLD, weight="BOLD"),
                rich_zh(
                    r"若正则曲面 $S$ 可被一族坐标邻域 $\mathcal{A}=\{(\mathbf{x}_\alpha,U_\alpha)\}$ 覆盖，使得对任意重叠点 $p\in\mathbf{x}_\alpha(U_\alpha)\cap\mathbf{x}_\beta(U_\beta)$，",
                    font_size=15.5, color=WHITE,
                ),
                MathTex(
                    r"\det\!\left(\frac{\partial(u_\alpha,v_\alpha)}{\partial(u_\beta,v_\beta)}\right)\Bigg|_p > 0",
                    font_size=27, color=C_GOLD,
                ),
                rich_zh(
                    r"则称 $S$ 为可定向的（orientable）；选定这样一族相容坐标邻域称为给 $S$ 指定了一个定向（orientation）。",
                    font_size=15.0, color=C_BLUE_LIGHT,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.11),
            11.8, C_GOLD, pad_x=0.34, pad_y=0.20,
        ).to_edge(UP, buff=0.88)

        self.play(FadeIn(def_card, shift=DOWN * 0.12), run_time=0.85)
        self.play(Indicate(def_card[1][2], color=C_GOLD, scale_factor=1.05), run_time=0.55)

        b_left = _top_aligned_card([
            rich_zh(r"纯内蕴性质（不依赖 $\mathbb{R}^3$！）", font_size=17, color=C_TEAL, weight="BOLD"),
            rich_zh(r"$\bullet$ 定义只用到参数变换 $h_{\alpha\beta}=\mathbf{x}_\alpha^{-1}\circ\mathbf{x}_\beta$，", font_size=14, color=WHITE),
            rich_zh(r"　完全没有提及环境空间 $\mathbb{R}^3$ 或法向量。", font_size=14, color=C_MUTED),
            rich_zh(r"$\bullet$ 把每张图卡换序 $(u,v)\mapsto(v,u)$，", font_size=14, color=WHITE),
            rich_zh(r"　立刻得到相反定向（$\det=-1$，两两相容！）。", font_size=14, color=C_BLUE_LIGHT),
            rich_zh(r"$\bullet$ 例 1：单张图卡覆盖的曲面必可定向", font_size=14, color=C_GREEN),
            rich_zh(r"　（平面、图像 $z=f(x,y)$、正螺面）。", font_size=13.5, color=C_MUTED),
        ], 5.65, 2.75, C_TEAL, pad_x=0.26, pad_y=0.20, buff=0.12).move_to(LEFT * 3.07 + DOWN * 1.18)

        b_right = _top_aligned_card([
            rich_zh(r"推论：连通可定向曲面恰有 2 种定向", font_size=17, color=C_PURPLE, weight="BOLD"),
            rich_zh(r"设 $\mathcal{A}_1,\mathcal{A}_2$ 为 $S$ 的两个定向，令：", font_size=14, color=WHITE),
            rich_zh(r"$S_+=\{p:\det J_{12}>0\}$，$S_-=\{p:\det J_{12}<0\}$", font_size=14.2, color=C_GOLD),
            rich_zh(r"由 $\det(J_{12})$ 连续非零，$S_+, S_-$ 均开且不交，", font_size=13.8, color=WHITE),
            rich_zh(r"$S = S_+ \sqcup S_-$，由 $S$ 连通 $\Rightarrow S=S_+$ 或 $S=S_-$", font_size=14.0, color=C_PURPLE),
            rich_zh(r"（若 $S$ 有 $k$ 个连通分支，则恰有 $2^k$ 种定向！）", font_size=13.5, color=C_MUTED),
        ], 5.65, 2.75, C_PURPLE, pad_x=0.26, pad_y=0.20, buff=0.11).move_to(RIGHT * 3.07 + DOWN * 1.18)

        self.play(FadeIn(b_left, shift=RIGHT * 0.14), FadeIn(b_right, shift=LEFT * 0.14), run_time=0.85)
        self.wait(1.6)
        self.play(FadeOut(def_card, b_left, b_right), run_time=0.48)

        # ---- PART B: Two-patch theorem (connected overlap) + Venn visual ----
        cap = _swap_caption(
            self,
            cap,
            r"实用定理（例 2）：只需两张图卡且交集 $W$ 连通，曲面就自动可定向！若 $\det J<0$，交换 $(u,v)$ 一键翻正！",
        )

        # Visual overlap diagram on the left
        l_panel = RoundedRectangle(
            corner_radius=0.16, width=5.45, height=4.42,
            fill_color=C_PANEL_BG, fill_opacity=0.82, stroke_color=C_BLUE_LIGHT, stroke_width=1.5,
        ).move_to(LEFT * 3.45 + DOWN * 0.04)
        lp_title = rich_zh(r"双图卡交集 $W = \mathbf{x}_1(U_1)\cap\mathbf{x}_2(U_2)$", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD").move_to(l_panel.get_top() + DOWN * 0.36)

        c_u1 = Circle(radius=1.18, color=C_BLUE_LIGHT, fill_color=C_BLUE, fill_opacity=0.13, stroke_width=2.2).move_to(l_panel.get_center() + LEFT * 0.62 + UP * 0.12)
        c_u2 = Circle(radius=1.18, color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.12, stroke_width=2.2).move_to(l_panel.get_center() + RIGHT * 0.62 + UP * 0.12)
        lbl_u1 = MathTex(r"\mathbf{x}_1(U_1)", font_size=20, color=C_BLUE_LIGHT).move_to(c_u1.get_center() + LEFT * 0.56)
        lbl_u2 = MathTex(r"\mathbf{x}_2(U_2)", font_size=20, color=C_GREEN).move_to(c_u2.get_center() + RIGHT * 0.56)
        w_badge = MathTex(r"W", font_size=24, color=C_GOLD).move_to(l_panel.get_center() + UP * 0.44)
        sign_bg = RoundedRectangle(corner_radius=0.08, width=1.12, height=0.40, fill_color=BG_COLOR, fill_opacity=0.82, stroke_color=C_RED, stroke_width=1.0).move_to(l_panel.get_center() + DOWN * 0.08)
        sign_badge = VGroup(sign_bg, MathTex(r"\det J < 0", font_size=19, color="#FF8A8A").move_to(sign_bg.get_center()))

        lp_note = rich_zh(
            r"对比：若 $W = W_1\sqcup W_2$ 不连通（如莫比乌斯带），" + "\n" + r"换序会同时反转两块符号，$(+,-)\to(-,+)$！",
            font_size=13.2, color=C_RED, aligned_edge=ORIGIN,
        ).move_to(l_panel.get_bottom() + UP * 0.52)

        # Right: Theorem + Explicit Sphere stereographic inversion calculation
        r_top = _fixed_w_card(
            VGroup(
                rich_zh(r"双图卡连通交集定理（do Carmo 例 2）", font_size=16.2, color=C_GREEN, weight="BOLD"),
                rich_zh(r"若 $S = \mathbf{x}_1(U_1)\cup\mathbf{x}_2(U_2)$ 且 $W=\mathbf{x}_1(U_1)\cap\mathbf{x}_2(U_2)$ 连通，", font_size=13.6, color=WHITE),
                rich_zh(r"则 $\det J$ 在 $W$ 上恒同号；若恒 $<0$，令 $\tilde{\mathbf{x}}_1(u,v)=\mathbf{x}_1(v,u)$，", font_size=13.5, color=C_GOLD),
                rich_zh(r"立刻得到 $\det\tilde{J}=-\det J>0$，从而 $S$ 必可定向！", font_size=13.5, color=C_GREEN),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.065),
            6.52, C_GREEN, pad_y=0.11,
        )

        r_calc = _fixed_w_card(
            VGroup(
                rich_zh(r"显式验算：单位球面 $S^2$ 双球极投影（$W = S^2\setminus\{N,S\}$ 连通）", font_size=15, color=C_BLUE_LIGHT, weight="BOLD"),
                MathTex(
                    r"\mathbf{x}_1(u,v)=\Big(\frac{2u}{r^2+1},\frac{2v}{r^2+1},\frac{r^2-1}{r^2+1}\Big),\;\; r^2=u^2+v^2",
                    font_size=17.5, color=WHITE,
                ),
                MathTex(
                    r"\mathbf{x}_2(\bar{u},\bar{v})=\Big(\frac{2\bar{u}}{\bar{r}^2+1},\frac{2\bar{v}}{\bar{r}^2+1},\frac{1-\bar{r}^2}{\bar{r}^2+1}\Big)"
                    r"\;\Longrightarrow\; (\bar{u},\bar{v})=\Big(\frac{u}{r^2},\frac{v}{r^2}\Big)",
                    font_size=17.5, color=C_BLUE_LIGHT,
                ),
                MathTex(
                    r"\frac{\partial(\bar{u},\bar{v})}{\partial(u,v)} = \frac{1}{r^4}"
                    r"\begin{pmatrix} v^2-u^2 & -2uv \\ -2uv & u^2-v^2 \end{pmatrix}",
                    font_size=18.5, color=WHITE,
                ),
                MathTex(
                    r"\det = \frac{-(u^2-v^2)^2 - 4u^2v^2}{r^8} = \frac{-r^4}{r^8} = -\frac{1}{(u^2+v^2)^2} < 0",
                    font_size=18.5, color=C_RED,
                ),
                rich_zh(
                    r"换序 $\tilde{\mathbf{x}}_1(u,v)=\mathbf{x}_1(v,u) \Rightarrow \det\tilde{J} = +\frac{1}{(u^2+v^2)^2} > 0$（一致外法向 $N=p$！）",
                    font_size=13.5, color=C_GREEN,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.09),
            6.52, C_GOLD, pad_y=0.14,
        )

        r_grp = VGroup(r_top, r_calc).arrange(DOWN, buff=0.18).move_to(RIGHT * 3.12 + DOWN * 0.04)

        self.play(FadeIn(l_panel, lp_title, c_u1, c_u2, lbl_u1, lbl_u2, w_badge, sign_badge), run_time=0.8)
        self.play(FadeIn(r_top, shift=LEFT * 0.14), run_time=0.75)
        self.play(FadeIn(r_calc[0]), FadeIn(r_calc[1][0]), FadeIn(r_calc[1][1]), FadeIn(r_calc[1][2]), run_time=0.85)
        self.play(FadeIn(r_calc[1][3]), FadeIn(r_calc[1][4]), run_time=0.85)
        self.wait(0.6)

        cap = _swap_caption(
            self,
            cap,
            r"球极投影的圆反演变换行列式恒为 $-1/r^4 < 0$；把 $\mathbf{x}_1$ 的 $(u,v)$ 互换后，行列式立刻翻正为 $+1/r^4 > 0$！",
        )
        new_lbl_u1 = MathTex(r"\tilde{\mathbf{x}}_1(\tilde{U}_1)", font_size=20, color=C_GOLD).move_to(lbl_u1.get_center())
        new_sign_bg = RoundedRectangle(corner_radius=0.08, width=1.12, height=0.40, fill_color=BG_COLOR, fill_opacity=0.82, stroke_color=C_GREEN, stroke_width=1.0).move_to(sign_bg.get_center())
        new_sign = VGroup(new_sign_bg, MathTex(r"\det \tilde{J} > 0", font_size=19, color="#8CE99A").move_to(new_sign_bg.get_center()))
        self.play(
            lbl_u1.animate.become(new_lbl_u1),
            sign_badge.animate.become(new_sign),
            c_u1.animate.set_stroke(color=C_GOLD),
            FadeIn(r_calc[1][5]),
            run_time=0.9,
        )
        self.play(FadeIn(lp_note, shift=UP * 0.08), run_time=0.65)
        self.wait(1.8)
        self.play(FadeOut(*self.mobjects), run_time=0.6)


# ===========================================================================
# Act 5: 命题 1（单位法向量场判别法）双向完整严格证明
# ===========================================================================
class Act5Prop1NormalFieldProof(Scene):
    def construct(self):
        header = make_header("五、命题 1：单位法向量场判别法（双向证明）")
        self.play(FadeIn(header), run_time=0.35)

        cap = _swap_caption(
            self,
            None,
            r"在 $\mathbb{R}^3$ 中，检查所有图卡的 Jacobian 往往太繁琐——命题 1 把它等价转化为「全局单位法向量场」的存在性！",
        )

        # Top theorem statement
        thm = _fixed_w_card(
            VGroup(
                rich_zh(r"命题 1（do Carmo §2-6）", font_size=17.5, color=C_GOLD, weight="BOLD"),
                rich_zh(
                    r"正则曲面 $S\subset\mathbb{R}^3$ 可定向 $\iff$ $S$ 上存在一个可微的单位法向量场 $N: S\to\mathbb{R}^3$（$|N(p)|=1,\; N(p)\perp T_p(S)$）。",
                    font_size=15.5, color=WHITE,
                ),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07),
            12.2, C_GOLD, pad_x=0.30, pad_y=0.15,
        ).to_edge(UP, buff=0.86)
        self.play(FadeIn(thm, shift=DOWN * 0.10), run_time=0.75)

        # ---- Two-column full rigorous proof ----
        fwd = _top_aligned_card([
            rich_zh(r"($\Rightarrow$) 可定向 $\implies$ 存在全局可微 $N$", font_size=16.5, color=C_BLUE_LIGHT, weight="BOLD"),
            rich_zh(r"① 取相容定向图册 $\mathcal{A}=\{(\mathbf{x}_\alpha,U_\alpha)\}$，", font_size=13.5, color=WHITE),
            rich_zh(r"　在每块 $\mathbf{x}_\alpha(U_\alpha)$ 上局部定义：", font_size=13.5, color=C_MUTED),
            MathTex(r"N_\alpha(p) = \frac{\mathbf{x}_{\alpha,u}\wedge\mathbf{x}_{\alpha,v}}{|\mathbf{x}_{\alpha,u}\wedge\mathbf{x}_{\alpha,v}|}\Bigg|_{\mathbf{x}_\alpha^{-1}(p)}", font_size=19, color=C_GOLD),
            rich_zh(r"② 良定义性（重叠区无缝粘合）：", font_size=13.5, color=WHITE),
            rich_zh(r"　若 $p\in\mathbf{x}_\alpha(U_\alpha)\cap\mathbf{x}_\beta(U_\beta)$，由 $\det J_{\alpha\beta}>0$：", font_size=13.2, color=C_MUTED),
            MathTex(r"N_\beta(p) = \operatorname{sgn}(\det J_{\alpha\beta})\,N_\alpha(p) = +N_\alpha(p)!", font_size=17.2, color=C_GREEN),
            rich_zh(r"③ 全局可微性（§2-3 定义）：", font_size=13.5, color=WHITE),
            rich_zh(r"　$\mathbf{x}_\alpha\in C^\infty$ 且正则性保证 $|\mathbf{x}_{\alpha,u}\wedge\mathbf{x}_{\alpha,v}|>0$，", font_size=13.2, color=C_MUTED),
            rich_zh(r"　故 $N\circ\mathbf{x}_\alpha$ 在 $U_\alpha$ 上光滑 $\Rightarrow N$ 可微！", font_size=13.2, color=C_BLUE_LIGHT),
        ], 5.88, 3.82, C_BLUE_LIGHT, pad_x=0.24, pad_y=0.18, buff=0.10).move_to(LEFT * 3.12 + DOWN * 0.42)

        bwd = _top_aligned_card([
            rich_zh(r"($\Leftarrow$) 存在全局可微 $N$ $\implies$ 可定向", font_size=16.5, color=C_GREEN, weight="BOLD"),
            rich_zh(r"① 用一族连通坐标邻域 $\{(\mathbf{x}_\alpha,U_\alpha)\}$ 覆盖 $S$", font_size=13.5, color=WHITE),
            rich_zh(r"　（若 $U_\alpha$ 不连通，拆成开圆盘即可！）。", font_size=13.0, color=C_GOLD),
            rich_zh(r"② 在 $U_\alpha$ 上考察单位法向内积函数：", font_size=13.5, color=WHITE),
            MathTex(r"\lambda_\alpha(q) := \Big\langle N(\mathbf{x}_\alpha(q)),\;\frac{\mathbf{x}_{\alpha,u}\wedge\mathbf{x}_{\alpha,v}}{|\mathbf{x}_{\alpha,u}\wedge\mathbf{x}_{\alpha,v}|}\Big\rangle \in \{+1,-1\}", font_size=16.2, color=C_GOLD),
            rich_zh(r"③ 由连续性与 $U_\alpha$ 连通，$\lambda_\alpha$ 必为常数 $\pm 1$！", font_size=13.3, color=WHITE),
            rich_zh(r"　若 $\lambda_\alpha\equiv -1$，换序 $\tilde{\mathbf{x}}_\alpha(u,v)=\mathbf{x}_\alpha(v,u)$ 得 $\tilde{\lambda}_\alpha\equiv +1$。", font_size=13.0, color=C_MUTED),
            rich_zh(r"④ 检验任意重叠点 $p\in\tilde{\mathbf{x}}_\alpha(\tilde{U}_\alpha)\cap\tilde{\mathbf{x}}_\beta(\tilde{U}_\beta)$：", font_size=13.3, color=WHITE),
            MathTex(r"N(p)=\tilde{N}_\beta(p)=\operatorname{sgn}(\det\tilde{J}_{\alpha\beta})\,\tilde{N}_\alpha(p) \implies \det\tilde{J}_{\alpha\beta}>0!", font_size=15.5, color=C_GREEN),
        ], 5.88, 3.82, C_GREEN, pad_x=0.24, pad_y=0.18, buff=0.095).move_to(RIGHT * 3.12 + DOWN * 0.42)

        # Reveal forward proof progressively
        self.play(FadeIn(fwd[0]), FadeIn(fwd[1][0]), run_time=0.55)
        self.play(FadeIn(fwd[1][1], fwd[1][2], fwd[1][3]), run_time=0.75)
        self.play(FadeIn(fwd[1][4], fwd[1][5], fwd[1][6]), run_time=0.75)
        self.play(FadeIn(fwd[1][7], fwd[1][8], fwd[1][9]), run_time=0.70)
        self.wait(0.75)

        cap = _swap_caption(
            self,
            cap,
            r"反过来，有了全局单位法场 $N$，每张连通图卡的局部法向要么处处与 $N$ 同向，要么处处反向——反向就换序！",
        )
        self.play(FadeIn(bwd[0]), FadeIn(bwd[1][0]), run_time=0.55)
        self.play(FadeIn(bwd[1][1], bwd[1][2], bwd[1][3], bwd[1][4]), run_time=0.85)
        self.play(FadeIn(bwd[1][5], bwd[1][6]), run_time=0.75)
        self.play(FadeIn(bwd[1][7], bwd[1][8]), run_time=0.75)
        self.wait(0.6)

        # Subtle bottom remark strip: continuous N == differentiable N!
        rem = _fixed_w_card(
            VGroup(
                rich_zh(
                    r"关键备注：($\Leftarrow$) 的证明只用到了 $N$ 的连续性！因此：可定向 $\iff$ 存在可微单位法场 $\iff$ 存在连续单位法场。",
                    font_size=14.0, color=C_GOLD,
                ),
            ),
            12.2, C_PURPLE, pad_x=0.28, pad_y=0.10,
        ).move_to(DOWN * 2.68)
        self.play(FadeIn(rem, shift=UP * 0.08), run_time=0.65)
        self.wait(1.2)

        # Quick mini visual highlight: WHY U_alpha must be connected!
        self.play(FadeOut(fwd, bwd, rem), run_time=0.45)
        cap = _swap_caption(
            self,
            cap,
            r"细节检验：为何 ($\Leftarrow$) 必须先取连通的 $U_\alpha$？看一个两片不连通圆盘的反例！",
        )

        trap_box = RoundedRectangle(
            corner_radius=0.16, width=10.8, height=3.35,
            fill_color=C_PANEL_BG, fill_opacity=0.86, stroke_color=C_RED, stroke_width=1.55,
        ).move_to(DOWN * 0.38)
        tt = rich_zh(r"为什么必须要求 $U_\alpha$ 连通？（do Carmo 证明的精妙细节）", font_size=17.5, color=C_RED, weight="BOLD").move_to(trap_box.get_top() + DOWN * 0.38)

        d1 = Circle(radius=0.68, color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.16, stroke_width=2.2).move_to(trap_box.get_center() + LEFT * 2.95 + UP * 0.05)
        d2 = Circle(radius=0.68, color=C_RED, fill_color=C_RED, fill_opacity=0.12, stroke_width=2.2).move_to(trap_box.get_center() + LEFT * 0.95 + UP * 0.05)
        d1_lbl = MathTex(r"\lambda_\alpha=+1", font_size=18, color="#8CE99A").move_to(d1.get_center())
        d2_lbl = MathTex(r"\lambda_\alpha=-1", font_size=18, color="#FF9B9B").move_to(d2.get_center())
        u_lbl = MathTex(r"U_\alpha = D_1 \sqcup D_2", font_size=19, color=C_MUTED).move_to(trap_box.get_center() + LEFT * 1.95 + DOWN * 0.98)

        arrow_fix = Arrow(trap_box.get_center() + LEFT * 0.05 + UP * 0.05, trap_box.get_center() + RIGHT * 0.95 + UP * 0.05, color=C_GOLD, stroke_width=3.0)
        fix_txt = zh("拆开独立换序", font_size=13, color=C_GOLD).next_to(arrow_fix, UP, buff=0.06)

        d1b = Circle(radius=0.68, color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.24, stroke_width=2.2).move_to(trap_box.get_center() + RIGHT * 1.90 + UP * 0.05)
        d2b = Circle(radius=0.68, color=C_GREEN, fill_color=C_GREEN, fill_opacity=0.24, stroke_width=2.2).move_to(trap_box.get_center() + RIGHT * 3.85 + UP * 0.05)
        d1b_lbl = MathTex(r"\lambda_1=+1", font_size=18, color=C_GREEN).move_to(d1b.get_center())
        d2b_lbl = MathTex(r"\tilde{\lambda}_2=+1", font_size=18, color=C_GREEN).move_to(d2b.get_center())
        ub_lbl = rich_zh(r"仅对 $D_2$ 换序 $(u,v)\to(v,u)$！", font_size=14, color=C_GREEN).move_to(trap_box.get_center() + RIGHT * 2.88 + DOWN * 0.98)

        t_foot = rich_zh(
            r"提示：连通开集 $D$ 上连续函数 $\lambda: D\to\{+1,-1\}$ 必为常数（由连通性定义 / 介值定理），这就是拓扑与微分的桥梁！",
            font_size=13.8, color=C_BLUE_LIGHT,
        ).move_to(trap_box.get_bottom() + UP * 0.32)

        self.play(FadeIn(trap_box, tt, d1, d2, d1_lbl, d2_lbl, u_lbl), run_time=0.75)
        self.play(FadeIn(arrow_fix, fix_txt, d1b, d2b, d1b_lbl, d2b_lbl, ub_lbl), run_time=0.8)
        self.play(FadeIn(t_foot), run_time=0.55)
        self.wait(1.6)
        self.play(FadeOut(*self.mobjects), run_time=0.6)
