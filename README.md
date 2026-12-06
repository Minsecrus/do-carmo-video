# do-carmo-video

3Blue1Brown-style **4K 60fps** Manim animations for Manfredo P. do Carmo's *Differential Geometry of Curves and Surfaces*（《曲线与曲面的微分几何》）.

Uses a dual-engine hybrid pipeline routed automatically by `render.py`:
- **Manim Community** (`.venv`): 2D vector graphics & LaTeX derivations (CPU parallel)
- **ManimGL** (`.venv-gl`): 3D curves & surfaces (OpenGL GPU)

## Episodes

- **Ch.1 Curves**: `s1_2` (§1-2), `s1_3` (§1-3), `s1_4` (§1-4), `s1_5` (§1-5), `s1_6` (§1-6), `s1_7` (§1-7)
- **Ch.2 Regular Surfaces**: `s2_2` (§2-2), `s2_3` (§2-3), `s2_4` (§2-4), `s2_5` (§2-5)

## Requirements

- Python 3.12+, [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe`
- TeX distribution (`latex`, `xelatex`, `dvisvgm`)
- Fonts: `Noto Sans SC`, `Noto Serif SC`

## Usage

```bash
# 1. Install Manim CE environment
uv sync

# 2. Optional isolated ManimGL environment for 3D GPU scenes
uv venv .venv-gl --python 3.12
uv pip install --python .venv-gl manimgl==1.7.2

# 3. Preview (480p15) + extract QA frames
uv run python render.py s2_5 -q l --frames --workers 12

# 4. Final 4K 60fps render -> output/
uv run python render.py s2_5 -q k --workers 12
```

## Structure

- `ch01_curves/` — Chapter 1 scenes (2D CE + 3D `*_gl.py`)
- `ch02_surfaces/` — Chapter 2 scenes (2D CE + 3D `*_gl.py`)
- `common/` — Shared styles (`style.py`, `style_gl.py`) and hybrid renderer (`smart_render.py`)
- `render.py` — Unified CLI & episode registry
- `custom_config.yml` — ManimGL configuration (`60fps`, `empty_ctex`, `Noto Sans SC`)

## License

[MIT](LICENSE)
