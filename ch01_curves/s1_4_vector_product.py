"""
do Carmo《曲线与曲面的微分几何》 §1-4 R^3 中的向量积 (The Vector Product in R^3)
Manim CE (Cairo CPU 2D) 幕：Act1, Act2, Act4, Act6, Act8
（Act3 3D叉积与面积、Act5 3D平行六面体有向体积、Act7 3D螺旋线Frenet标架由 ManimGL GPU 渲染）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    Angle,
    Arrow,
    Circle,
    Create,
    DOWN,
    DashedLine,
    Dot,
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
    UL,
    UP,
    UR,
    VGroup,
    WHITE,
    Write,
    config,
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
    make_caption,
    make_header,
    make_info_card,
    rich_zh,
    zh,
)

config.background_color = BG_COLOR


def _swap_caption(scene: Scene, current: VGroup | None, text: str, run_time: float = 0.45) -> VGroup:
    new_cap = make_caption(text)
    if current is None:
        scene.play(FadeIn(new_cap, shift=UP * 0.12), run_time=run_time)
    else:
        scene.play(
            FadeOut(current, shift=DOWN * 0.08),
            FadeIn(new_cap, shift=UP * 0.08),
            run_time=run_time,
        )
    return new_cap


# ===========================================================================
# Act 1: 开篇引入 & 为什么叉积之前必须先讲「定向」(Orientation of R^3)
# ===========================================================================
class Act1OrientationIntro(Scene):
    def construct(self):
        plane = NumberPlane(
            x_range=[-8, 8, 1],
            y_range=[-5, 5, 1],
            background_line_style={"stroke_color": "#1E293B", "stroke_width": 1.0, "stroke_opacity": 0.45},
            axis_config={"stroke_color": "#334155", "stroke_width": 1.2, "stroke_opacity": 0.45},
        )
        self.play(FadeIn(plane), run_time=0.6)

        # Title card
        series_tag = zh("do Carmo《曲线与曲面的微分几何》 · 第 1 章 1-4 节", font_size=22, color=C_BLUE_LIGHT)
        main_title = VGroup(
            MathTex(r"\mathbb{R}^3", font_size=76, color=C_BLUE_LIGHT),
            zh("中的向量积", font_size=64, serif=True, weight="BOLD"),
        ).arrange(RIGHT, buff=0.22)
        main_title[1].set_color_by_gradient(C_BLUE_LIGHT, WHITE, C_GOLD)
        en_title = MathTex(r"\text{The Vector Product in }\mathbb{R}^3", font_size=34, color=C_MUTED)
        divider = Line(LEFT * 3.6, RIGHT * 3.6, color=C_BLUE, stroke_width=2.0)

        title_group = VGroup(series_tag, main_title, en_title, divider).arrange(DOWN, buff=0.26).move_to(UP * 0.45)
        hook = zh(
            "三维空间独有的乘法：如何用行列式与定向，打造微分几何的立体标尺？",
            font_size=25,
            color=C_GOLD,
        ).next_to(title_group, DOWN, buff=0.5)

        backdrop = RoundedRectangle(
            corner_radius=0.25,
            width=12.0,
            height=4.85,
            fill_color=BG_COLOR,
            fill_opacity=0.82,
            stroke_color=C_PANEL_BORDER,
            stroke_width=1.2,
        ).move_to(VGroup(title_group, hook).get_center())

        self.play(FadeIn(backdrop), FadeIn(series_tag, shift=DOWN * 0.12), FadeIn(main_title, shift=UP * 0.12), run_time=1.2)
        self.play(FadeIn(en_title, shift=UP * 0.1), Create(divider), run_time=0.7)
        self.play(FadeIn(hook, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.play(FadeOut(backdrop, title_group, hook, plane), run_time=0.7)

        # --- Why orientation comes FIRST in do Carmo §1-4 ---
        header = make_header("一、三维空间的定向（Orientation）")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            "do Carmo 写这一节时没有直接甩公式，而是先讲「定向」——因为垂直于平面的方向其实有两个！",
        )

        # Top definition of same orientation via determinant sign
        det_def = VGroup(
            zh("两组有序基同定向", font_size=23, color=C_GOLD, weight="BOLD"),
            MathTex(r"\Longleftrightarrow\;\det(a_{ij}) > 0", font_size=32, color=C_BLUE_LIGHT),
        ).arrange(RIGHT, buff=0.22)
        det_card = make_info_card(det_def, border_color=C_BLUE, pad_x=0.38, pad_y=0.18)
        det_card.to_edge(UP, buff=0.88)
        self.play(FadeIn(det_card, shift=DOWN * 0.12), run_time=0.8)

        # Two clean isometric 3D-like basis diagrams side by side:
        # Left: Right-handed {e1, e2, e3} (det = +1)
        # Right: Left-handed {e2, e1, e3} (det = -1, mirror flip!)
        def build_basis_diagram(center, e1_dir, e2_dir, e3_dir, title_zh, basis_tex, det_tex, border_col):
            # Subtle base parallelogram
            base = Polygon(
                center,
                center + e1_dir,
                center + e1_dir + e2_dir,
                center + e2_dir,
                fill_color=border_col,
                fill_opacity=0.16,
                stroke_color=border_col,
                stroke_width=1.4,
            )
            a1 = Arrow(center, center + e1_dir, buff=0, color=C_BLUE, stroke_width=4.5, max_tip_length_to_length_ratio=0.2)
            a2 = Arrow(center, center + e2_dir, buff=0, color=C_GREEN, stroke_width=4.5, max_tip_length_to_length_ratio=0.2)
            a3 = Arrow(center, center + e3_dir, buff=0, color=C_RED, stroke_width=4.8, max_tip_length_to_length_ratio=0.2)

            l1 = MathTex(r"e_1", font_size=26, color=C_BLUE).next_to(a1.get_end(), DOWN + LEFT * 0.3, buff=0.12)
            l2 = MathTex(r"e_2", font_size=26, color=C_GREEN).next_to(a2.get_end(), RIGHT, buff=0.14)
            l3 = MathTex(r"e_3", font_size=26, color=C_RED).next_to(a3.get_end(), UP, buff=0.12)

            t_lbl = zh(title_zh, font_size=23, color=border_col, weight="BOLD").move_to(center + UP * 2.15)
            b_lbl = MathTex(basis_tex, font_size=26, color=WHITE).move_to(center + DOWN * 1.48)
            d_lbl = MathTex(det_tex, font_size=26, color=border_col).next_to(b_lbl, DOWN, buff=0.18)

            box = RoundedRectangle(
                corner_radius=0.2,
                width=5.6,
                height=4.85,
                fill_color=C_PANEL_BG,
                fill_opacity=0.45,
                stroke_color=border_col,
                stroke_width=1.4,
            ).move_to(center + UP * 0.12)
            return VGroup(box, base, a1, a2, a3, l1, l2, l3, t_lbl, b_lbl, d_lbl)

        # Isometric projections: right-handed has e1 front-left, e2 right, e3 up
        rh_e1 = np.array([-1.05, -0.58, 0.0])
        rh_e2 = np.array([1.35, -0.22, 0.0])
        rh_e3 = np.array([0.0, 1.55, 0.0])

        left_diag = build_basis_diagram(
            LEFT * 3.35 + DOWN * 0.52,
            rh_e1,
            rh_e2,
            rh_e3,
            "正定向（右手系）",
            r"\{e_1,\; e_2,\; e_3\}",
            r"\det(e_1, e_2, e_3) = +1 > 0",
            C_GREEN,
        )

        # Swap e1 and e2 -> left-handed mirror reflection!
        right_diag = build_basis_diagram(
            RIGHT * 3.35 + DOWN * 0.52,
            rh_e2,  # e1 now on right!
            rh_e1,  # e2 now front-left!
            rh_e3,
            "负定向（左手系 · 镜像翻转）",
            r"\{e_2,\; e_1,\; e_3\}",
            r"\det(e_2, e_1, e_3) = -1 < 0",
            C_RED,
        )
        # Swap the label positions neatly for right_diag so e1/e2 labels sit outside their arrows
        right_diag[5].next_to(right_diag[2].get_end(), RIGHT, buff=0.14)  # e1
        right_diag[6].next_to(right_diag[3].get_end(), DOWN + LEFT * 0.3, buff=0.12)  # e2

        # Center mirror dashed line
        mirror_line = DashedLine(UP * 1.85, DOWN * 2.75, color=C_MUTED, stroke_width=1.8, stroke_opacity=0.6)
        mirror_lbl = zh("镜像", font_size=19, color=C_MUTED).next_to(mirror_line, UP, buff=0.08)

        self.play(FadeIn(left_diag, shift=RIGHT * 0.2), run_time=1.0)
        self.wait(0.8)
        cap = _swap_caption(
            self,
            cap,
            r"交换任意两个基向量，过渡矩阵行列式变号为 $-1$——三维空间的所有有序基恰好分成「正、负」两类定向",
        )
        self.play(Create(mirror_line), FadeIn(mirror_lbl), FadeIn(right_diag, shift=LEFT * 0.2), run_time=1.1)
        self.wait(1.2)

        cap = _swap_caption(
            self,
            cap,
            r"约定标准基 $\{e_1, e_2, e_3\}$ 为正定向（右手系）后，我们就能唯一地规定向量积的指向！",
        )
        self.play(Indicate(left_diag[0], color=C_GOLD, scale_factor=1.03), run_time=0.9)
        self.wait(1.8)
        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 2: 内蕴定义、坐标公式、代数性质与具体计算例 (Intrinsic Def & Example)
# ===========================================================================
class Act2IntrinsicDef(Scene):
    def construct(self):
        header = make_header("二、内蕴定义、坐标公式与计算例")
        self.play(FadeIn(header), run_time=0.45)

        # Intrinsic definition via determinant (do Carmo §1-4 Definition!)
        def_inner = VGroup(
            rich_zh(r"do Carmo 内蕴定义（用 $u \wedge v$ 记叉积，常写作 $u \times v$）：", font_size=21, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"\langle u \wedge v,\; w \rangle = \det(u,\; v,\; w), \qquad \forall\, w \in \mathbb{R}^3",
                font_size=33,
                color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, buff=0.14)
        def_card = make_info_card(def_inner, border_color=C_GOLD, pad_x=0.42, pad_y=0.2)
        def_card.to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self,
            None,
            r"给定 $u, v$，行列式 $\det(u, v, w)$ 是关于 $w$ 的线性函数，因此存在唯一向量 $u \wedge v$ 与之做内积相等",
        )
        self.play(FadeIn(def_card, shift=DOWN * 0.14), run_time=0.9)
        self.wait(1.2)

        # Coordinate derivation by plugging w = e_1, e_2, e_3
        coord_title = VGroup(
            zh("分别取", font_size=22, color=C_MUTED),
            MathTex(r"w = e_1,\; e_2,\; e_3", font_size=28, color=C_GREEN),
            zh("，立刻自动导出坐标公式：", font_size=22, color=C_MUTED),
        ).arrange(RIGHT, buff=0.12).next_to(def_card, DOWN, buff=0.35)

        coord_eq = MathTex(
            r"u \wedge v = ",
            r"\begin{vmatrix} u_2 & u_3 \\ v_2 & v_3 \end{vmatrix} e_1",
            r" - ",
            r"\begin{vmatrix} u_1 & u_3 \\ v_1 & v_3 \end{vmatrix} e_2",
            r" + ",
            r"\begin{vmatrix} u_1 & u_2 \\ v_1 & v_2 \end{vmatrix} e_3",
            font_size=32,
        )
        coord_eq[1].set_color(C_BLUE_LIGHT)
        coord_eq[3].set_color(C_GREEN)
        coord_eq[5].set_color(C_PURPLE)
        coord_card = make_info_card(coord_eq, border_color=C_BLUE, pad_x=0.38, pad_y=0.22)
        coord_card.next_to(coord_title, DOWN, buff=0.22)

        cap = _swap_caption(
            self,
            cap,
            r"不需要死记硬背坐标公式——把 $w = e_1, e_2, e_3$ 代入行列式按第三行展开，三个分量自然出现！",
        )
        self.play(FadeIn(coord_title), FadeIn(coord_card, shift=UP * 0.12), run_time=1.0)
        self.wait(1.5)

        # Bottom split: Left = 4 instant properties from det; Right = concrete numerical example!
        props_inner = VGroup(
            zh("由行列式立刻得 4 条核心性质", font_size=21, color=C_GOLD, weight="BOLD"),
            VGroup(
                zh("1. 反对称：", font_size=19, color=C_RED),
                MathTex(r"u \wedge v = -\,v \wedge u", font_size=24, color=WHITE),
            ).arrange(RIGHT, buff=0.1),
            VGroup(
                zh("2. 双线性：", font_size=19, color=C_BLUE_LIGHT),
                rich_zh(r"对 $u, v$ 分别线性", font_size=19, color=WHITE),
            ).arrange(RIGHT, buff=0.1),
            VGroup(
                zh("3. 双向正交：", font_size=19, color=C_GREEN),
                MathTex(r"\langle u\wedge v,\, u\rangle = \langle u\wedge v,\, v\rangle = 0", font_size=22, color=WHITE),
            ).arrange(RIGHT, buff=0.1),
            VGroup(
                zh("4. 退化判据：", font_size=19, color=C_PURPLE),
                MathTex(r"u \wedge v = \mathbf{0} \iff", font_size=23, color=WHITE),
                zh("共线（线性相关）", font_size=19, color=C_MUTED),
            ).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)

        ex_inner = VGroup(
            rich_zh(r"具体计算例（夹角 $60^\circ$）", font_size=21, color=C_TEAL, weight="BOLD"),
            MathTex(r"u = (2,\; 0,\; 0),\quad v = (1,\; \sqrt{3},\; 0)", font_size=24, color=C_BLUE_LIGHT),
            MathTex(r"u \wedge v = \big(0,\; 0,\; 2\sqrt{3} - 0\big) = (0,\; 0,\; 2\sqrt{3})", font_size=23, color=C_RED),
            VGroup(
                zh("长度 =", font_size=19, color=C_GOLD),
                MathTex(r"2\sqrt{3} = \|u\|\|v\|\sin 60^\circ", font_size=24, color=C_GOLD),
                zh("= 平行四边形面积", font_size=19, color=C_GREEN),
            ).arrange(RIGHT, buff=0.08),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)

        props_card = make_info_card(props_inner, border_color=C_PURPLE, pad_x=0.28, pad_y=0.18)
        ex_card = make_info_card(ex_inner, border_color=C_TEAL, pad_x=0.28, pad_y=0.18)
        bottom_row = VGroup(props_card, ex_card).arrange(RIGHT, buff=0.38).next_to(coord_card, DOWN, buff=0.32)

        cap = _swap_caption(
            self,
            cap,
            r"正交性也只需一行：把 $w = u$ 代入定义，行列式出现两行相同立刻归零！右例算出的长度恰好等于面积",
        )
        self.play(FadeIn(props_card, shift=UP * 0.14), run_time=0.9)
        self.wait(0.9)
        self.play(FadeIn(ex_card, shift=UP * 0.14), run_time=0.9)
        self.wait(2.4)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 4: 拉格朗日恒等式与面积公式的严格证明 (Lagrange Identity)
# ===========================================================================
class Act4LagrangeIdentity(Scene):
    def construct(self):
        header = make_header("四、拉格朗日恒等式：为何长度恰好等于面积？")
        self.play(FadeIn(header), run_time=0.45)

        cap = _swap_caption(
            self,
            None,
            r"刚才在 3D 里直观看到了 $\|u \wedge v\|$ 等于平行四边形面积——下面用 do Carmo 的拉格朗日恒等式严格证明",
        )

        # Left visual: crisp 2D parallelogram diagram with height h = ||v|| sin theta
        p0 = LEFT * 5.05 + DOWN * 1.25
        u_vec = RIGHT * 2.95
        v_vec = RIGHT * 1.15 + UP * 2.05

        para = Polygon(
            p0,
            p0 + u_vec,
            p0 + u_vec + v_vec,
            p0 + v_vec,
            fill_color=C_TEAL,
            fill_opacity=0.22,
            stroke_color=C_TEAL,
            stroke_width=2.0,
        )
        arr_u = Arrow(p0, p0 + u_vec, buff=0, color=C_BLUE, stroke_width=5.0, max_tip_length_to_length_ratio=0.18)
        arr_v = Arrow(p0, p0 + v_vec, buff=0, color=C_GREEN, stroke_width=5.0, max_tip_length_to_length_ratio=0.18)
        lbl_u = MathTex("u", font_size=30, color=C_BLUE).next_to(arr_u, DOWN, buff=0.16)
        lbl_v = MathTex("v", font_size=30, color=C_GREEN).next_to(arr_v.get_center(), UL, buff=0.14)

        # Height drop line
        foot = p0 + RIGHT * 1.15
        h_line = DashedLine(p0 + v_vec, foot, color=C_GOLD, stroke_width=2.8)
        sq = 0.18
        rt_mark = VGroup(
            Line(foot + LEFT * sq, foot + LEFT * sq + UP * sq, color=C_GOLD, stroke_width=2.2),
            Line(foot + UP * sq, foot + LEFT * sq + UP * sq, color=C_GOLD, stroke_width=2.2),
        )
        lbl_h = MathTex(r"h = \|v\|\sin\theta", font_size=24, color=C_GOLD).next_to(h_line, RIGHT, buff=0.12).shift(UP * 0.1)

        ang = Angle(Line(p0, p0 + u_vec), Line(p0, p0 + v_vec), radius=0.52, color=C_GOLD)
        lbl_th = MathTex(r"\theta", font_size=26, color=C_GOLD).move_to(p0 + RIGHT * 0.72 + UP * 0.38)

        area_lbl = VGroup(
            zh("面积", font_size=22, color=C_TEAL, weight="BOLD"),
            MathTex(r"= \|u\|\cdot h = \|u\|\|v\|\sin\theta", font_size=26, color=C_TEAL),
        ).arrange(RIGHT, buff=0.1).next_to(para, DOWN, buff=0.66)

        left_grp = VGroup(para, arr_u, arr_v, lbl_u, lbl_v, h_line, rt_mark, lbl_h, ang, lbl_th, area_lbl)
        self.play(FadeIn(para), Create(arr_u), Create(arr_v), FadeIn(lbl_u, lbl_v), run_time=1.0)
        self.play(Create(h_line), FadeIn(rt_mark, lbl_h, ang, lbl_th, area_lbl), run_time=0.9)

        # Right side: Step-by-step algebraic derivation card
        s1_lbl = zh("步骤 1：展开拉格朗日恒等式（坐标直接验算）", font_size=20, color=C_MUTED)
        s1_eq = MathTex(
            r"\|u \wedge v\|^2 = \|u\|^2\|v\|^2 - \langle u,\, v\rangle^2",
            font_size=29,
            color=C_BLUE_LIGHT,
        )

        s2_lbl = zh("步骤 2：代入内积夹角公式", font_size=20, color=C_MUTED)
        s2_eq = MathTex(
            r"\langle u,\, v\rangle = \|u\|\|v\|\cos\theta",
            font_size=28,
            color=C_GREEN,
        )

        s3_lbl = zh("步骤 3：利用三角恒等式化简", font_size=20, color=C_MUTED)
        s3_eq = MathTex(
            r"\|u \wedge v\|^2 = \|u\|^2\|v\|^2\,(1 - \cos^2\theta) = \|u\|^2\|v\|^2\sin^2\theta",
            font_size=25,
            color=C_PURPLE,
        )

        s4_eq = MathTex(
            r"\Longrightarrow\quad \|u \wedge v\| = \|u\|\|v\|\sin\theta = \text{Area}(u, v)",
            font_size=27,
            color=C_GOLD,
        )

        proof_inner = VGroup(s1_lbl, s1_eq, s2_lbl, s2_eq, s3_lbl, s3_eq, s4_eq).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        proof_card = make_info_card(proof_inner, border_color=C_GOLD, pad_x=0.34, pad_y=0.26)
        proof_card.move_to(RIGHT * 2.85 + DOWN * 0.05)

        self.play(FadeIn(proof_card[0]), FadeIn(s1_lbl, s1_eq), run_time=0.9)
        self.wait(0.9)
        cap = _swap_caption(
            self,
            cap,
            r"把内积 $\langle u, v \rangle = \|u\|\|v\|\cos\theta$ 代入拉格朗日恒等式，$1 - \cos^2\theta$ 恰好化出 $\sin^2\theta$！",
        )
        self.play(FadeIn(s2_lbl, s2_eq), run_time=0.8)
        self.wait(0.6)
        self.play(FadeIn(s3_lbl, s3_eq), run_time=0.9)
        self.wait(0.8)
        cap = _swap_caption(
            self,
            cap,
            r"两边开方即证：$\|u \wedge v\| = \|u\|\|v\|\sin\theta$，严格等于 $u, v$ 张成的平行四边形面积！",
        )
        self.play(FadeIn(s4_eq, shift=UP * 0.1), run_time=0.8)
        self.play(Indicate(s4_eq, color=C_GOLD, scale_factor=1.06), Indicate(area_lbl, color=C_GOLD, scale_factor=1.06), run_time=0.9)
        self.wait(2.0)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 6: 向量三重积、非结合性反例 & 曲线叉积求导法则
# ===========================================================================
class Act6TripleVecAndCounterexample(Scene):
    def construct(self):
        header = make_header("六、向量三重积、非结合性反例与求导法则")
        self.play(FadeIn(header), run_time=0.45)

        # Top formula: BAC-CAB identity
        bac_inner = VGroup(
            zh("向量三重积（BAC - CAB 恒等式）：", font_size=21, color=C_GOLD, weight="BOLD"),
            MathTex(
                r"(u \wedge v) \wedge w = \langle u,\, w\rangle\, v - \langle v,\, w\rangle\, u",
                font_size=33,
                color=C_BLUE_LIGHT,
            ),
        ).arrange(DOWN, buff=0.14)
        bac_card = make_info_card(bac_inner, border_color=C_BLUE, pad_x=0.42, pad_y=0.18)
        bac_card.to_edge(UP, buff=0.86)

        cap = _swap_caption(
            self,
            None,
            r"为什么 $(u \wedge v) \wedge w$ 一定是 $u$ 和 $v$ 的线性组合？看几何直觉就一目了然！",
        )
        self.play(FadeIn(bac_card, shift=DOWN * 0.12), run_time=0.9)

        # Left diagram: span(u, v) plane with u x v pointing straight UP, so anything ⊥ (u x v) falls BACK into the plane!
        pc = LEFT * 3.55 + DOWN * 0.85
        plane_poly = Polygon(
            pc + LEFT * 2.5 + DOWN * 0.65,
            pc + RIGHT * 1.4 + DOWN * 1.05,
            pc + RIGHT * 2.6 + UP * 0.45,
            pc + LEFT * 1.3 + UP * 0.85,
            fill_color=C_BLUE,
            fill_opacity=0.16,
            stroke_color=C_BLUE,
            stroke_width=1.6,
        )
        p_lbl = MathTex(r"\operatorname{span}(u, v)", font_size=23, color=C_BLUE_LIGHT).move_to(pc + RIGHT * 0.78 + DOWN * 0.52)
        u_a = Arrow(pc, pc + LEFT * 1.55 + DOWN * 0.2, buff=0, color=C_BLUE, stroke_width=4.2, max_tip_length_to_length_ratio=0.2)
        v_a = Arrow(pc, pc + RIGHT * 1.55 + UP * 0.25, buff=0, color=C_GREEN, stroke_width=4.2, max_tip_length_to_length_ratio=0.2)
        uv_a = Arrow(pc, pc + UP * 1.95, buff=0, color=C_RED, stroke_width=4.6, max_tip_length_to_length_ratio=0.18)
        res_a = Arrow(pc, pc + LEFT * 0.75 + UP * 0.36, buff=0, color=C_GOLD, stroke_width=4.6, max_tip_length_to_length_ratio=0.22)

        lu = MathTex("u", font_size=24, color=C_BLUE).next_to(u_a.get_end(), DOWN, buff=0.1)
        lv = MathTex("v", font_size=24, color=C_GREEN).next_to(v_a.get_end(), RIGHT, buff=0.1)
        luv = MathTex(r"u \wedge v", font_size=26, color=C_RED).next_to(uv_a.get_end(), UP, buff=0.1)
        lres = MathTex(r"(u\wedge v)\wedge w", font_size=23, color=C_GOLD).move_to(pc + LEFT * 1.55 + UP * 1.18)

        geom_note = rich_zh(r"垂直于 $u \wedge v$ 的向量必落回 $u, v$ 平面内！", font_size=19, color=C_GOLD).next_to(plane_poly, DOWN, buff=0.22)

        self.play(FadeIn(plane_poly, p_lbl), Create(u_a), Create(v_a), FadeIn(lu, lv), run_time=0.9)
        self.play(Create(uv_a), FadeIn(luv), run_time=0.7)
        self.play(Create(res_a), FadeIn(lres, geom_note), run_time=0.8)
        self.wait(1.0)

        # Right side top: Non-associativity COUNTEREXAMPLE!
        ce_inner = VGroup(
            zh("重要反例：叉积不满足结合律！", font_size=21, color=C_RED, weight="BOLD"),
            MathTex(r"(e_1 \wedge e_1) \wedge e_2 = \mathbf{0} \wedge e_2 = \mathbf{0}", font_size=25, color=WHITE),
            MathTex(r"e_1 \wedge (e_1 \wedge e_2) = e_1 \wedge e_3 = -e_2 \neq \mathbf{0}", font_size=25, color=C_RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        ce_card = make_info_card(ce_inner, border_color=C_RED, pad_x=0.3, pad_y=0.18)
        ce_card.move_to(RIGHT * 3.1 + UP * 0.25)

        cap = _swap_caption(
            self,
            cap,
            r"千万注意反例：括号位置不同结果完全不同！取 $(e_1, e_1, e_2)$ 一个得 $\mathbf{0}$、一个得 $-e_2$，叉积没有结合律",
        )
        self.play(FadeIn(ce_card, shift=LEFT * 0.2), run_time=0.9)
        self.play(Indicate(ce_inner[2], color=C_GOLD, scale_factor=1.05), run_time=0.8)
        self.wait(1.2)

        # Right side bottom: Derivative rule for vector-valued curves (bridge to §1-5!)
        deriv_inner = VGroup(
            zh("曲线求导的莱布尼茨法则（下节关键武器）", font_size=20, color=C_GREEN, weight="BOLD"),
            MathTex(
                r"\frac{d}{dt}\big(u(t) \wedge v(t)\big) = u'(t)\wedge v(t) + u(t)\wedge v'(t)",
                font_size=24,
                color=C_GREEN,
            ),
            zh("注意：不可交换前后次序！", font_size=18, color=C_MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        deriv_card = make_info_card(deriv_inner, border_color=C_GREEN, pad_x=0.3, pad_y=0.18)
        deriv_card.next_to(ce_card, DOWN, buff=0.32)

        cap = _swap_caption(
            self,
            cap,
            "最后，向量值函数叉积也满足乘法求导法则（保持先后次序）——下一幕看它如何在三维曲线上大显身手！",
        )
        self.play(FadeIn(deriv_card, shift=UP * 0.14), run_time=0.9)
        self.wait(2.2)

        self.play(FadeOut(*self.mobjects), run_time=0.7)


# ===========================================================================
# Act 8: §1-4 总结与 §1-5 预告 (Summary & Teaser)
# ===========================================================================
class Act8VectorProductOutro(Scene):
    def construct(self):
        header = make_header("八、小结与预告")
        self.play(FadeIn(header), run_time=0.45)

        cards_data = [
            ("1. 定向与叉积", r"\langle u\wedge v, w\rangle=\det(u,v,w)", "由行列式唯一确定，\n右手系给出明确法向", C_BLUE),
            ("2. 面积与体积", r"\|u\wedge v\|=\|u\|\|v\|\sin\theta", "模长为平行四边形面积，\n混合积为有向体积", C_TEAL),
            ("3. 标架与求导", r"\mathbf{b} = \mathbf{t} \wedge \mathbf{n}", "不满足结合律，但满足\n保序的乘法求导法则", C_PURPLE),
        ]

        cards = VGroup()
        for title_s, math_s, desc_s, col in cards_data:
            t_mob = zh(title_s, font_size=25, color=col, weight="BOLD")
            m_mob = MathTex(math_s, font_size=23, color=WHITE)
            d_mob = zh(desc_s, font_size=20, color=C_MUTED)
            inner = VGroup(t_mob, m_mob, d_mob).arrange(DOWN, buff=0.26)
            box = RoundedRectangle(
                corner_radius=0.2,
                width=4.1,
                height=3.15,
                fill_color=C_PANEL_BG,
                fill_opacity=0.88,
                stroke_color=col,
                stroke_width=1.8,
            )
            inner.move_to(box.get_center())
            cards.add(VGroup(box, inner))

        cards.arrange(RIGHT, buff=0.4).move_to(UP * 0.82)

        cap = _swap_caption(
            self,
            None,
            "回顾 §1-4：向量积不只是代数运算，它是连接定向、面积、体积与三维活动标架的几何桥梁",
        )
        for card in cards:
            self.play(FadeIn(card, shift=UP * 0.2), run_time=0.58)
        self.wait(1.0)

        teaser_inner = VGroup(
            zh("下一节 §1-5：弧长参数化曲线的局部理论（第 1 章高潮！）", font_size=23, color=C_GOLD, weight="BOLD"),
            VGroup(
                zh("用", font_size=22, color=WHITE),
                MathTex(r"\{\mathbf{t}(s),\; \mathbf{n}(s),\; \mathbf{b}(s)\}", font_size=29, color=C_BLUE_LIGHT),
                zh("导出 Frenet 方程，揭示曲率", font_size=22, color=WHITE),
                MathTex(r"\kappa(s)", font_size=29, color=C_GREEN),
                zh("与挠率", font_size=22, color=WHITE),
                MathTex(r"\tau(s)", font_size=29, color=C_PURPLE),
            ).arrange(RIGHT, buff=0.14),
        ).arrange(DOWN, buff=0.22)
        teaser_card = make_info_card(teaser_inner, border_color=C_GOLD, pad_x=0.45, pad_y=0.24)
        teaser_card.next_to(cards, DOWN, buff=0.52)

        cap = _swap_caption(
            self,
            cap,
            "装备齐全！下一节我们将正式进入曲线论核心：Frenet 标架、曲率、挠率与曲线论基本定理！",
        )
        self.play(Indicate(cards[2], color=C_GOLD, scale_factor=1.05), run_time=0.7)
        self.play(FadeIn(teaser_card, shift=UP * 0.2), run_time=0.9)
        self.wait(2.5)

        self.play(FadeOut(*self.mobjects), run_time=0.9)
