"""
Smart Dual-Engine Renderer for Manim CE (Cairo CPU) + ManimGL (OpenGL GPU).

Features:
- Detects available engines (.venv -> Manim CE, .venv-gl -> ManimGL) and hardware OpenGL GPU.
- Statically analyzes each scene via Python AST to classify framework & 3D complexity score.
- Automatically selects ManimGL (GPU) for 3D-heavy scenes when available, and Manim CE (Cairo CPU)
  with isolated per-scene media directories for rock-solid multi-core parallel 2D rendering.
- Runs CPU (2D parallel) and GPU (3D OpenGL) queues concurrently, then stitches all acts into
  a unified MP4 with matching resolution, fps, and pixel format.
"""

from __future__ import annotations

import ast
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CE_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
CE_MANIM = ROOT / ".venv" / "Scripts" / "manim.exe"
GL_PYTHON = ROOT / ".venv-gl" / "Scripts" / "python.exe"
GL_MANIM = ROOT / ".venv-gl" / "Scripts" / "manimgl.exe"
GL_CONFIG = ROOT / "custom_config.yml"

QUALITY_SPECS = {
    "l": {"ce_flag": "-ql", "gl_flag": "-l", "res": (854, 480), "fps": 15, "ce_dir": "480p15"},
    "m": {"ce_flag": "-qm", "gl_flag": "-m", "res": (1280, 720), "fps": 30, "ce_dir": "720p30"},
    "h": {"ce_flag": "-qh", "gl_flag": "--hd", "res": (1920, 1080), "fps": 60, "ce_dir": "1080p60"},
    "k": {"ce_flag": "-qk", "gl_flag": "--uhd", "res": (3840, 2160), "fps": 60, "ce_dir": "2160p60"},
}

THREE_D_SYMBOLS = {
    "ThreeDScene",
    "ThreeDAxes",
    "Surface",
    "ParametricSurface",
    "TexturedSurface",
    "SurfaceMesh",
    "Sphere",
    "Cylinder",
    "Cone",
    "Torus",
    "Arrow3D",
    "Dot3D",
    "Line3D",
    "move_camera",
    "begin_ambient_camera_rotation",
    "set_camera_orientation",
    "reorient",
    "set_euler_angles",
}


@dataclass
class Capabilities:
    has_ce: bool
    has_gl: bool
    gpu_renderer: str | None
    has_hardware_gpu: bool
    cpu_count: int


@dataclass
class SceneAnalysis:
    script: Path
    scene_name: str
    framework: str  # "manimce" | "manimgl"
    score_3d: int
    matched_3d_symbols: list[str] = field(default_factory=list)
    explicit_engine: str | None = None
    recommended_backend: str = "manimce-cairo"
    reason: str = ""


@dataclass
class ActSpec:
    """One act in an episode; may optionally provide a ManimGL GPU implementation alongside CE."""
    name: str
    ce_script: Path | None = None
    ce_scene: str | None = None
    gl_script: Path | None = None
    gl_scene: str | None = None


def detect_capabilities() -> Capabilities:
    has_ce = CE_MANIM.exists()
    has_gl = GL_MANIM.exists()
    gpu_renderer: str | None = None
    has_hw_gpu = False

    probe_py = GL_PYTHON if GL_PYTHON.exists() else (CE_PYTHON if CE_PYTHON.exists() else None)
    if probe_py is not None:
        res = subprocess.run(
            [
                str(probe_py),
                "-c",
                "import moderngl; c=moderngl.create_standalone_context(); print(c.info['GL_RENDERER'])",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_renderer = res.stdout.strip().splitlines()[-1]
            lower = gpu_renderer.lower()
            software_markers = ("llvmpipe", "swiftshader", "microsoft basic render", "softpipe")
            has_hw_gpu = not any(m in lower for m in software_markers)

    return Capabilities(
        has_ce=has_ce,
        has_gl=has_gl,
        gpu_renderer=gpu_renderer,
        has_hardware_gpu=has_hw_gpu,
        cpu_count=os.cpu_count() or 4,
    )


def analyze_scene(script: Path, scene_name: str) -> SceneAnalysis:
    source = script.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script))

    framework = "manimce"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("manimlib"):
                    framework = "manimgl"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("manimlib"):
                framework = "manimgl"

    # Find target scene class AST (fallback to whole module)
    target_node: ast.AST = tree
    explicit_engine: str | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == scene_name:
            target_node = node
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and t.id == "ENGINE" and isinstance(stmt.value, ast.Constant):
                            explicit_engine = str(stmt.value.value)
            break

    matched: set[str] = set()
    for node in ast.walk(target_node):
        if isinstance(node, ast.Name) and node.id in THREE_D_SYMBOLS:
            matched.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in THREE_D_SYMBOLS:
            matched.add(node.attr)

    score = len(matched)
    if framework == "manimgl":
        rec = "manimgl-gpu"
        reason = f"ManimGL 场景（检测到 {score} 个 3D/OpenGL 原语），走 GPU 硬件加速"
    elif score >= 2:
        rec = "manimgl-gpu"
        reason = f"高 3D 复杂度（{', '.join(sorted(matched)[:4])}），建议优先用 ManimGL GPU 渲染"
    else:
        rec = "manimce-cairo"
        reason = "2D 矢量/公式场景，Manim CE Cairo 多核并行抗锯齿最锐利"

    return SceneAnalysis(
        script=script,
        scene_name=scene_name,
        framework=framework,
        score_3d=score,
        matched_3d_symbols=sorted(matched),
        explicit_engine=explicit_engine,
        recommended_backend=rec,
        reason=reason,
    )


def select_act_route(
    act: ActSpec,
    caps: Capabilities,
    prefer_gl: bool = True,
) -> tuple[str, Path, str, str]:
    """Return (engine, script, scene_name, rationale) for an ActSpec."""
    ce_info = analyze_scene(act.ce_script, act.ce_scene) if (act.ce_script and act.ce_scene) else None
    gl_info = analyze_scene(act.gl_script, act.gl_scene) if (act.gl_script and act.gl_scene) else None

    if gl_info and not ce_info:
        if not caps.has_gl:
            raise RuntimeError(f"Act {act.name} requires ManimGL, but .venv-gl is missing.")
        return ("manimgl", gl_info.script, gl_info.scene_name, f"纯 ManimGL 场景 -> GPU ({caps.gpu_renderer})")

    if ce_info and not gl_info:
        note = ce_info.reason
        return ("manimce", ce_info.script, ce_info.scene_name, note)

    assert ce_info is not None and gl_info is not None
    # Both implementations exist -> smart decision!
    is_3d_heavy = (ce_info.score_3d >= 2) or (gl_info.score_3d >= 2)
    if prefer_gl and caps.has_gl and caps.has_hardware_gpu and is_3d_heavy:
        return (
            "manimgl",
            gl_info.script,
            gl_info.scene_name,
            f"智能路由至 ManimGL GPU ({caps.gpu_renderer})：检测到 3D 场景（3D 评分 {max(ce_info.score_3d, gl_info.score_3d)}）",
        )
    return (
        "manimce",
        ce_info.script,
        ce_info.scene_name,
        "智能路由至 Manim CE Cairo CPU：2D 矢量场景更锐利且支持多核并行",
    )


def render_manimce(script: Path, scene_name: str, quality: str) -> tuple[Path, float]:
    spec = QUALITY_SPECS[quality]
    # Per-scene media_dir eliminates Windows MiKTeX temp file collisions under parallel rendering!
    worker_media = ROOT / "media" / "workers_ce" / scene_name
    cmd = [
        str(CE_MANIM),
        spec["ce_flag"],
        "--media_dir",
        str(worker_media),
        str(script),
        scene_name,
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Manim CE failed on {scene_name} (exit {res.returncode})")
    out_mp4 = worker_media / "videos" / script.stem / spec["ce_dir"] / f"{scene_name}.mp4"
    if not out_mp4.exists():
        raise FileNotFoundError(f"Expected Manim CE output at {out_mp4}")
    return out_mp4, elapsed


def render_manimgl(script: Path, scene_name: str, quality: str) -> tuple[Path, float]:
    spec = QUALITY_SPECS[quality]
    out_dir = ROOT / "media" / "videos_gl" / f"{spec['res'][1]}p{spec['fps']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{scene_name}.mp4"
    cmd = [
        str(GL_MANIM),
        str(script),
        scene_name,
        "-w",
        spec["gl_flag"],
        "--config_file",
        str(GL_CONFIG),
        "--video_dir",
        str(out_dir),
        "--file_name",
        scene_name,
        "--quiet",
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"ManimGL failed on {scene_name} (exit {res.returncode})")
    out_mp4 = out_dir / out_name
    if not out_mp4.exists():
        # ManimGL occasionally places file in subfolder; search fallback
        candidates = list(out_dir.rglob(f"{scene_name}.mp4"))
        if not candidates:
            raise FileNotFoundError(f"Expected ManimGL output under {out_dir}")
        out_mp4 = candidates[0]
    return out_mp4, elapsed


def _probe_stream(mp4: Path) -> tuple[int, int, str]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "csv=p=0",
            str(mp4),
        ],
        capture_output=True,
        text=True,
    )
    parts = res.stdout.strip().split(",")
    return int(parts[0]), int(parts[1]), parts[2]


def concat_acts(video_paths: list[Path], output_path: Path, quality: str) -> None:
    """Concatenate acts; auto-normalize via ffmpeg if CE & GL streams differ in timebase/fps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spec = QUALITY_SPECS[quality]
    w, h = spec["res"]
    fps = spec["fps"]

    # Normalize each segment to identical H.264 / yuv420p / tbn so CE + GL splice cleanly with zero stutter
    tmp_dir = output_path.parent / "_norm_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    norm_paths: list[Path] = []

    for idx, vp in enumerate(video_paths):
        norm = tmp_dir / f"seg_{idx:02d}_{vp.stem}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(vp),
            "-vf",
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=#0B1020,fps={fps}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "15360",
            "-an",
            str(norm),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg normalize failed on {vp}")
        norm_paths.append(norm)

    list_file = tmp_dir / "_concat.txt"
    list_file.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in norm_paths),
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if res.returncode != 0:
        raise RuntimeError("ffmpeg final concat failed")

    for p in norm_paths:
        p.unlink(missing_ok=True)
    list_file.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass


def render_episode(
    acts: list[ActSpec],
    output_path: Path,
    *,
    quality: str = "k",
    workers: int | None = None,
    prefer_gl: bool = True,
    force_engine: str | None = None,
) -> dict[str, tuple[str, Path, float]]:
    caps = detect_capabilities()
    max_workers = workers or min(caps.cpu_count, 12)

    print("=" * 72)
    print(f"Smart Dual-Engine Renderer | CPU cores: {caps.cpu_count} (workers={max_workers})")
    print(f"  Manim CE (Cairo CPU): {'READY' if caps.has_ce else 'MISSING'}")
    print(f"  ManimGL (OpenGL GPU): {'READY' if caps.has_gl else 'MISSING'} | GPU: {caps.gpu_renderer or 'None'}")
    print("=" * 72)

    plan: list[tuple[int, ActSpec, str, Path, str, str]] = []
    for i, act in enumerate(acts):
        if force_engine == "manimce" and act.ce_script and act.ce_scene:
            engine, sc, sn, why = "manimce", act.ce_script, act.ce_scene, "强制指定 Manim CE (Cairo CPU)"
        elif force_engine == "manimgl" and act.gl_script and act.gl_scene:
            engine, sc, sn, why = "manimgl", act.gl_script, act.gl_scene, "强制指定 ManimGL (OpenGL GPU)"
        else:
            engine, sc, sn, why = select_act_route(act, caps, prefer_gl=prefer_gl)
        plan.append((i, act, engine, sc, sn, why))
        tag = "GPU/ManimGL" if engine == "manimgl" else "CPU/ManimCE"
        print(f"  [{i+1}] {act.name:28s} -> {tag:11s} | {why}")
    print("=" * 72)

    ce_jobs = [item for item in plan if item[2] == "manimce"]
    gl_jobs = [item for item in plan if item[2] == "manimgl"]

    results: dict[int, tuple[str, Path, float]] = {}

    def run_gpu_queue():
        for idx, act, eng, sc, sn, _ in gl_jobs:
            print(f"\n[GPU] Rendering {act.name} ({sn}) via ManimGL ...")
            mp4, dt = render_manimgl(sc, sn, quality)
            print(f"[GPU] Finished {act.name} in {dt:.1f}s -> {mp4.name}")
            results[idx] = (eng, mp4, dt)

    def run_ce_item(item):
        idx, act, eng, sc, sn, _ = item
        print(f"\n[CPU] Rendering {act.name} ({sn}) via Manim CE ...")
        mp4, dt = render_manimce(sc, sn, quality)
        print(f"[CPU] Finished {act.name} in {dt:.1f}s -> {mp4.name}")
        return idx, eng, mp4, dt

    t_wall = time.perf_counter()
    # Run GPU queue concurrently alongside the multi-core CPU pool!
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(ce_jobs))) + (1 if gl_jobs else 0)) as ex:
        gpu_fut = ex.submit(run_gpu_queue) if gl_jobs else None
        ce_futs = [ex.submit(run_ce_item, item) for item in ce_jobs]
        for f in ce_futs:
            idx, eng, mp4, dt = f.result()
            results[idx] = (eng, mp4, dt)
        if gpu_fut is not None:
            gpu_fut.result()

    ordered_paths = [results[i][1] for i in range(len(acts))]
    concat_acts(ordered_paths, output_path, quality)
    total_wall = time.perf_counter() - t_wall
    print(f"\nALL DONE in {total_wall:.1f}s! Final video: {output_path}")

    return {acts[i].name: results[i] for i in range(len(acts))}
