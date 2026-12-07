# Project Guidelines — do Carmo《曲线与曲面的微分几何》Manim 视频工程

本工作区用于制作 3Blue1Brown 风格的《曲线与曲面的微分几何》（Manfredo P. do Carmo）高清数学讲解视频。每次新增章节或修改动画时，必须遵守以下原则。

---

## 1. 成片交付硬标准

- **默认成片规格**：所有最终视频必须渲染为 **4K 60fps**（`3840×2160`、`60 fps`、`H.264`、`yuv420p`），输出到 `output/do_carmo_<节号>_<英文名>_4k60.mp4`。
- **统一入口**：通过 `uv run python render.py <episode> -q k --workers 12` 渲染并拼接（默认即 `-q k` 4K60 与 12 核并行）。
- **目录整洁**：4K60 最终成片验收完成后，清理临时抽帧目录（`preview_frames*`）和中间低清预览 MP4，只保留最终 4K60 成片在 `output/`。

---

## 2. 教学内容深度与节奏原则

- **可视化与严格推导并重（既不放 PPT，也不跳步）**：本工程的核心价值是 **3Blue1Brown 风格的动态几何可视化** 与 **严谨完整的数学公式推导** 双线并行——两者同等重要。对于核心定义与定理证明，既要把每一步证明的几何/物理机制做成看得见、动起来的动画（例如条带扫面积、双向量夹角归零与形变、电荷/力矩平衡、旋转光束投影带宽同步积分、内接折线加密逼近、滚动切线与半平面、3D 高度围栏与升维柱面等），也要**完整、逐行地推导出关键公式、符号验算、边界与取等条件**；禁止只放静态小图配一整块多行公式卡片（PPT 式堆字），也禁止只演定性动画而省略严格证明，更禁止靠干等 `self.wait()` 硬拉时长。
- **时长由内容量自然决定**：严禁为了凑固定时长（如硬压进 1–2 分钟）或凑固定幕数而删减核心内容。概念较轻的小节可以精炼紧凑；内容厚重的大节（如 §1-5 Frenet 标架、§1-7 平面曲线整体性质、§2-5 第一基本形式、§3-3 高斯曲率、§4-3 高斯绝妙定理、§4-5 Gauss-Bonnet 定理等）应按需拆分更多幕（不设幕数上限），充分展开、把道理讲透。
- **例子驱动直觉**：严格贴合 do Carmo 原书，**该举例子的时候必须举例子**——每引入一个核心定义或定理，尽量配套直观的**几何正例、具体计算例、以及反例/退化情形**（例如为什么缺了某个条件结论就会失效），帮助观众真正建立几何直觉，而不只是罗列抽象公式。
- **具体数值手算与“数-色-形”强绑定（铁律）**：严禁整节停留在纯符号推导（只写 `x_u, J_h, dF_p, dφ_p, E, F, G` 而不代入任何具体数字）。每节核心定义、矩阵/行列式、定理证明与反例**必须**配套**心算友好的具体数值手算**（优先用小整数、勾股分数如 $(3/5,0,4/5)$ 或 $(2/3,2/3,1/3)$、特殊角如 $60^\circ$，避免 `0.62`、`1.38`、`0.42` 等难心算参数，且优先用同一批“老熟人曲面/点”跨节串联），并严格遵守四条可视化绑定原则：
  1. **左图右算（拒绝纯公式 PPT 卡）**：手算幕统一采用**左半屏几何图（约 52%）+ 右半屏逐行算式（约 44%）**，不堆满全屏纯文字公式卡；
  2. **同色锁定**：算式里的每个向量、分量、边长、夹角、面积与图里对应的箭头、线段、扇形、阴影使用**完全相同的颜色**；
  3. **同拍联动**：算式每亮出一行数字，图里对应对象**同一拍**生长、投影、高亮或变形；3D 镜头在需要核对数值的定格瞬间**先停转 2–3 秒**；
  4. **就近标尺 & 输入输出成对上屏**：数值标签尽量贴在对应箭头/边/阴影旁（或用细引线指向）；凡出现动态 `DecimalNumber` 跳数，**必须同时上屏显式公式与当前输入变量**（如 `(u, v)`、纬度 `φ`、半径 `a, r`），且画面几何尺寸与屏幕数字严格一致，让观众随时暂停都能按计算器验算。
- **3D 真渲染与几何一致性铁律（所讲即所见、所画即所算）**：
  - **3D 曲面/空间对象一律真 3D 渲染**：凡涉及 3D 曲面、空间曲线、切平面、法向量、空间投影的场景——**包括“左图右算”的数值手算幕**——一律使用 **ManimGL 真实 3D 渲染**（左半屏真实 3D 舞台 + 右半屏 `fix_in_frame()` 固定公式卡），并配合**适度平滑的原地旋转**（如正斜视 + 掠射侧视）展现立体深度与相切/垂直关系（旋转时将 3D 中心锁定在左半屏防撞公式卡，核对数值时停转 2–3 秒）。**严禁**用 Manim CE 2D 多边形和手填屏幕坐标凑“伪透视示意图”。
  - **实体一致（所讲即所见）**：公式与解说提到的曲面、曲线、点、切平面、法线必须在画面中真实画全且一眼可辨（例如讲抛物面 $z=x^2+y^2$ 处切平面时，必须画出带纬圈/经线/开口轮廓的抛物面本体与坐标轴，禁止只画一块孤立的切平面）。
  - **度量一致（真比例、真夹角）**：3D 坐标轴默认 **1:1 等比**，所有曲面、曲线、切平面与向量必须由真实数学坐标直接算出；若因构图需要缩短箭头，须对同组向量施加**统一缩放系数**并在画面角落注明（如“向量统一按 $1/2$ 比例绘制”），严禁长短倒置、锐角画成钝角、陡峭切面画成水平板。
  - **定向一致（真朝向、真凹凸）**：法向量正负号、叉积右手法则（如 $\mathbf{x}_u\wedge\mathbf{x}_v$ 朝内 vs $\nabla F$ 朝外）、以及曲线/曲面弯曲方向（$\alpha''(0)$ 与法向点积符号）必须与算式严格一致，杜绝“箭头画反、法向与凹凸同侧”等几何矛盾。
- **逐行推进与节奏呼吸**：关键推导配合动画逐行渐显并高亮消项（注意同一 `self.play` 中勿同时对父组 `FadeIn` 与子项 `Indicate`，需拆成顺序两步）；核心转折、对照画面与重要定理处留足消化停顿（避免整张多行卡片一闪而过、每幕仅 ~10 秒的快闪节奏）。

---

## 3. 双引擎隔离架构与智能路由

本机配备多核 CPU + **Intel Arc GPU（OpenGL 3.3）**，必须保持两套隔离的 Python 3.12 虚拟环境，**禁止**将 `manim` 和 `manimgl` 混装在同一个 venv 中：

| 环境 | 引擎 | 适用场景 | 渲染后端 |
| :--- | :--- | :--- | :--- |
| `.venv` | Manim Community (`manim`) | 2D 矢量图、公式推导、文字排版、对比动画 | Cairo CPU（多核并行，每幕独立 `--media_dir` 防 Windows MiKTeX 文件锁冲突） |
| `.venv-gl` | ManimGL (`manimgl`) | 3D 曲线、3D 曲面、切平面/法向手算幕（左 3D 右公式）、实时光照着色、相机环绕 | OpenGL GPU（走 `custom_config.yml`，提速 ~15–20×） |

- 新剧集应在 `render.py` 的 `EPISODES` 中注册为 `ActSpec` 列表；`common/smart_render.py` 会通过 AST 静态分析自动将 2D 幕分配到 CPU 并行队列、3D 幕分配到 GPU 队列，**CPU 与 GPU 并发渲染**，最后由 `ffmpeg` 自动统一规格并无缝拼接。
- 复用公共样式库：Manim CE 幕统一导入 `common/style.py`，ManimGL 幕统一导入 `common/style_gl.py`。

---

## 4. 3Blue1Brown 视觉与排版规范

- **配色体系**：深蓝黑底 `#0B1020`，主曲线青蓝 `#58C4DD` / `#93E1F5`、高亮金黄 `#F4D35E`、切向量/警示珊瑚红 `#FF6B6B`、辅助/正交薄荷绿 `#6BCB77`、映射/加速度薰衣草紫 `#C084FC`、圆柱/轨迹青绿 `#2EC4B6`。
- **字幕无边框**：底部解说字幕必须使用无边框、无底框的纯浮空文字（`make_caption` / `make_caption_gl`），紧贴底部安全区（`buff=0.32`），严禁加圆角方框或描边。
- **顶部极简**：**禁止**在左上角放置无用的章节徽章/角标；仅在右上角保留简洁的灰色小节标题（`make_header` / `make_header_gl`），左上角留空给公式卡片。
- **字体**：中文正文与字幕用 `Noto Sans SC`，开篇主标题用 `Noto Serif SC`，所有数学公式用 LaTeX（`MathTex` / `Tex`）。
- **防重叠安全区**：
  - 顶部公式卡 `to_edge(UP, buff=0.88)`；
  - 主舞台图形与标注保持在 `y ∈ [-2.6, +2.0]`；
  - 底部浮空字幕约 `y ≈ -3.50`，留足呼吸空间。

---

## 5. 关键避坑与性能规则

### 5.1 字体与 LaTeX 铁律（全行内公式统一 LaTeX）
- **行内公式一律用 LaTeX**：所有标题、卡片正文、标注与底部字幕中的数学符号、变量、向量与表达式（如 `$t = 0$`、`$\alpha'(t)$`、`$\tilde{\alpha}(s)$`、`$\mathbf{t},\mathbf{n},\mathbf{b}$`、`$A^T = -A$`、`$\mathbb{R}^3$`）**必须使用 `rich_zh(...)` / `rich_zh_gl(...)`（以及已内建 `$...$` 支持的 `make_header` / `make_caption`）渲染成真正的 LaTeX**，禁止把公式直接混写成普通中文字体 `Text(...)`！
- **禁止中文进 `MathTex` / `Tex`**：LaTeX 片段 `$...$` 内只放数学公式与标准英文记号，中文全部留在 `$...$` 外部由 `rich_zh` / `rich_zh_gl` 自动拼接对齐。
- **彻底避免缺字 Unicode 豆腐块**：由于所有行内符号均走 `$...$` LaTeX，不再需要在 `Text(...)` 中手打 `₀₁₂`、`ᵀ`、`⟨ ⟩`、`∧`、`⇔`、`ℝ`、`α̃`、`ᾱ` 等 `Noto Sans SC` 缺失的 Unicode 字符。

### 5.2 4K60 性能优化
- **动态数值严禁使用 `MathTex(f"...")` + `always_redraw`**：每帧重编译 LaTeX 会把 4K60 拖慢几十倍；动态跳动的数字（如 `t = ...`、`||α'(t)|| = ...`）必须用静态 `MathTex` 前缀 + `DecimalNumber` + `add_updater(lambda d: d.set_value(...))`。
- **3D 动态点位**：对 `Sphere` / `Dot3D` 使用 `add_updater(lambda m: m.move_to(...))`，不要在 `always_redraw` 中每帧重建球体网格。

### 5.3 ManimGL + Windows/MiKTeX 专属规则
- **LaTeX 模板**：ManimGL 1.7.2 硬编码了 `-no-pdf` 参数（仅 `xelatex` 支持，`latex` 会报错），必须统一使用 `common/style_gl.py` 中的 `tex_gl(...)`（基于 `empty_ctex` + `amsmath/amssymb/xcolor`，且显式调用 `.set_color(color)`，因为 ManimGL `Tex(..., color=...)` 会忽略 `color` 参数）。
- **配置与帧率**：ManimGL 1.7.2 命令行 `--fps` 存在字符串类型 Bug，禁止通过 CLI 传 `--fps`，统一在 `custom_config.yml` 中配置 `camera.fps: 60`；且不要在 `custom_config.yml` 写死 `camera.resolution`，让 `-l` / `--hd` / `--uhd` 原生生效。
- **3D 实体箭头与半透明面遮挡**：在 ManimGL 3D 场景中绘制向量时，必须使用 `common/style_gl.py` 的 `arrow_3d_gl(...)`（`Cylinder` 箭杆 + `Cone` 箭头，且零长度安全），避免 2D 扁平 `Arrow` 侧视消失或被默认白色描边覆盖；当 3D 箭头与半透明 `Polygon`/平面（如平行四边形、平行六面体、密切平面）共处时，务必对前景实体箭头和原点球调用 `.deactivate_depth_test()`，防止半透明多边形写入深度缓冲把前景箭头截断遮挡；`zh_gl(...)` 与 `tex_gl(...)` 均须显式 `.set_color(color)`。
- **CJK 字形飞线与反绕向发灰（已在 `.venv-gl` 底层修复）**：
  - 飞线/包围盒暴涨（如 `换`/`号` `23pt`、`与` `48pt`、`BOLD 偶` `64pt`）根因是 `VMobject.add_cubic_bezier_curve_to` 在 `use_simple_quadratic_approx=True` 时未校验前向射线相交（$s,u>0$）且 `find_intersection` 阈值 `1e-5` 未归一化，同时 `svg_mobject.PATH_TO_POINTS` 缓存键漏了 `use_simple_quadratic_approx`（对应上游补丁在 `D:\Projects\manimgl` 分支 `fix/simple-quadratic-cubic-approx`）。
  - 字形发灰（如 `NORMAL 次`）根因是 ManimGL 1.7.2 `VMobject.get_area_vector` 未按 `get_subpaths()` 分段累加，跨笔画跳边导致 `ensure_positive_orientation()` 误判（上游 `master` 已修复）。
  - `.venv-gl` 中 `manimlib/mobject/types/vectorized_mobject.py` 与 `manimlib/mobject/svg/svg_mobject.py` 已就地打入以上两处补丁；**若日后重装 `.venv-gl` 的 PyPI `manimgl==1.7.2`，需重新应用**。所有 ManimGL 中文文本仍统一走 `zh_gl` / `rich_zh_gl`，保持字体与显式 `.set_color(color)` 一致。

---

## 6. 标准制作与视觉验收流程

1. **先预渲抽帧，再出 4K60**：每次写完新节脚本后，先跑一次低清快速双引擎预渲并抽帧（耗时约 12–20 秒）：
   ```powershell
   uv run python render.py <episode> -q l --frames --workers 12
   ```
2. **逐幕视觉 QA（必须执行）**：对 `preview_frames_<episode>/` 下所有幕的关键帧做完整检查（批量审图委派给只读子代理，返回纯文本问题清单），重点核查：
   - 文字/公式/坐标轴/曲线/箭头之间是否存在重叠或出画；
   - 是否存在缺字方框（tofu）；
   - 3D 镜头下坐标轴标号、实体箭头、球体、半透明曲面层次是否清晰。
3. **修完复检全绿后，再渲染 4K60 成片**：
   ```powershell
   uv run python render.py <episode> -q k --workers 12
   ```
4. **终验**：用 `ffprobe` 核验输出 MP4 为 `3840×2160`、`60/1 fps`、`h264`，再清理临时预览文件。

---

## 7. 工程目录与上游源码

| 路径 | 用途 |
| :--- | :--- |
| `D:\Projects\videos\ch01_curves\` | 第一章《曲线》各节 Manim CE（2D）与 ManimGL（3D `*_gl.py`）动画脚本 |
| `D:\Projects\videos\ch02_surfaces\` | 第二章《正则曲面》各节 Manim CE（2D）与 ManimGL（3D `*_gl.py`）动画脚本 |
| `D:\Projects\videos\ch03_gauss_map\` | 第三章《高斯映射的几何》各节 Manim CE（2D）与 ManimGL（3D `*_gl.py`）动画脚本 |
| `D:\Projects\videos\common\` | 公共样式与渲染核心（`style.py`、`style_gl.py`、`smart_render.py`） |
| `D:\Projects\videos\render.py` | 全剧集注册表（`EPISODES`）与统一双引擎 CLI 渲染入口 |
| `D:\Projects\videos\custom_config.yml` | ManimGL OpenGL 全局配置（背景色、`60fps`、`empty_ctex`、`Noto Sans SC`） |
| `D:\Projects\videos\output\` | 最终验收通过的 4K 60fps 成片目录（仅保留最终 `*_4k60.mp4`） |
| `D:\Projects\videos\.venv` / `.venv-gl` | 隔离的两套 Python 3.12 环境（Manim CE vs ManimGL） |
| `D:\Projects\manimgl` | 上游 `3b1b/manim`（ManimGL）源码克隆，用于排查引擎 Bug（如 CJK 小字号 SVG 畸变、Windows LaTeX 模板兼容等）及提交上游 PR |

---

## 8. 全书目录与制作进度（do Carmo《曲线与曲面的微分几何》）

> 每完成一节的 4K60 成片交付，请同步勾选下方进度。

### 第一章：曲线（Chapter 1: Curves）
- [ ] **§1-1** 引言（Introduction）
- [x] **§1-2** 参数曲线（Parametrized Curves）→ `s1_2`
- [x] **§1-3** 正则曲线与弧长（Regular Curves; Arc Length）→ `s1_3`
- [x] **§1-4** $\mathbb{R}^3$ 中的向量积（The Vector Product in $\mathbb{R}^3$）→ `s1_4`
- [x] **§1-5** 以弧长为参数的曲线的局部理论（The Local Theory of Curves Parametrized by Arc Length）→ `s1_5`
- [x] **§1-6** 局部规范形式（The Local Canonical Form）→ `s1_6`
- [x] **§1-7** 平面曲线的整体性质（Global Properties of Plane Curves）→ `s1_7`

### 第二章：正则曲面（Chapter 2: Regular Surfaces）
- [ ] **§2-1** 引言（Introduction）*（核心思想已融入 `s2_2` 第 1 幕）*
- [x] **§2-2** 正则曲面与正则值的原像（Regular Surfaces; Inverse Images of Regular Values）→ `s2_2`
- [x] **§2-3** 参数变换与曲面上的可微函数（Change of Parameters; Differentiable Functions on Surfaces）→ `s2_3`
- [x] **§2-4** 切平面与映射的微分（The Tangent Plane; The Differential of a Map）→ `s2_4`
- [x] **§2-5** 第一基本形式与面积（The First Fundamental Form; Area）→ `s2_5`
- [x] **§2-6** 曲面的定向（Orientation of Surfaces）→ `s2_6`
- [x] **§2-7** 紧致可定向曲面的刻画（A Characterization of Compact Orientable Surfaces）→ `s2_7`
- [x] **§2-8** 面积的几何定义（A Geometric Definition of Area）→ `s2_8`
- [ ] *附录*：连续性与可微性简要回顾（Appendix: A Brief Review of Continuity and Differentiability）

### 第三章：高斯映射的几何（Chapter 3: The Geometry of the Gauss Map）
- [ ] **§3-1** 引言（Introduction）*（核心思想已融入 `s3_2` 第 1 幕）*
- [x] **§3-2** 高斯映射的定义及其基本性质（The Definition of the Gauss Map and Its Fundamental Properties）→ `s3_2`
- [ ] **§3-3** 局部坐标下的高斯映射（The Gauss Map in Local Coordinates）
- [ ] **§3-4** 向量场（Vector Fields）
- [ ] **§3-5** 直纹面与极小曲面（Ruled Surfaces and Minimal Surfaces）
- [ ] *附录*：自伴线性映射与二次型（Appendix: Self-Adjoint Linear Maps and Quadratic Forms）

### 第四章：曲面的内蕴几何（Chapter 4: The Intrinsic Geometry of Surfaces）
- [ ] **§4-1** 引言（Introduction）
- [ ] **§4-2** 等距映射与保角映射（Isometries; Conformal Maps）
- [ ] **§4-3** 高斯绝妙定理与相容性方程（The Gauss Theorem and the Equations of Compatibility）
- [ ] **§4-4** 平行移动与测地线（Parallel Transport; Geodesics）
- [ ] **§4-5** Gauss-Bonnet 定理及其应用（The Gauss-Bonnet Theorem and Its Applications）
- [ ] **§4-6** 指数映射与测地极坐标（The Exponential Map; Geodesic Polar Coordinates）
- [ ] **§4-7** 测地线的进一步性质与凸邻域（Further Properties of Geodesics; Convex Neighborhoods）
- [ ] *附录*：曲面局部理论基本定理的证明（Appendix: Proofs of the Fundamental Theorems of the Local Theory of Surfaces）

### 第五章：整体微分几何（Chapter 5: Global Differential Geometry）
- [ ] **§5-1** 引言（Introduction）
- [ ] **§5-2** 球面的刚性（The Rigidity of the Sphere）
- [ ] **§5-3** 完备曲面与 Hopf-Rinow 定理（Complete Surfaces. Theorem of Hopf-Rinow）
- [ ] **§5-4** 弧长的第一与第二变分；Bonnet 定理（First and Second Variations of Arc Length; Bonnet's Theorem）
- [ ] **§5-5** Jacobi 场与共轭点（Jacobi Fields and Conjugate Points）
- [ ] **§5-6** 覆盖空间与 Hadamard 定理（Covering Spaces; The Theorems of Hadamard）
- [ ] **§5-7** 曲线的整体定理：Fáry-Milnor 定理（Global Theorems for Curves: The Fary-Milnor Theorem）
- [ ] **§5-8** 零高斯曲率曲面（Surfaces of Zero Gaussian Curvature）
- [ ] **§5-9** Jacobi 定理（Jacobi's Theorems）
- [ ] **§5-10** 抽象曲面与进一步推广（Abstract Surfaces; Further Generalizations）
- [ ] **§5-11** Hilbert 定理（Hilbert's Theorem）
