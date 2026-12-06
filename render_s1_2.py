"""Render and concatenate all acts of §1-2 Parametrized Curves."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "ch01_curves" / "s1_2_parametrized_curves.py"
SCENES = [
    "Act1Intro",
    "Act2Definition",
    "Act3Helix3D",
    "Act4SameTraceDiffSpeed",
    "Act5CuspsAndSelfIntersection",
    "Act6Outro",
]

QUALITY_DIRS = {
    "l": "480p15",
    "m": "720p30",
    "h": "1080p60",
}


def render_scene(scene_name: str, quality: str) -> Path:
    cmd = ["uv", "run", "manim", f"-q{quality}", str(SCRIPT), scene_name]
    print(f"\n>>> Rendering {scene_name} (-q{quality}) ...")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to render {scene_name} (exit {res.returncode})")
    qdir = QUALITY_DIRS[quality]
    out_mp4 = ROOT / "media" / "videos" / "s1_2_parametrized_curves" / qdir / f"{scene_name}.mp4"
    if not out_mp4.exists():
        raise FileNotFoundError(f"Expected rendered video at {out_mp4}")
    return out_mp4


def concat_videos(video_paths: list[Path], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = output_path.parent / "_concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in video_paths]
    list_file.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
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
        str(output_path),
    ]
    print(f"\n>>> Concatenating {len(video_paths)} acts -> {output_path}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed (exit {res.returncode})")
    list_file.unlink(missing_ok=True)


def extract_preview_frames(video_paths: list[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for vp in video_paths:
        # Probe duration
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(vp),
            ],
            capture_output=True,
            text=True,
        )
        dur = float(probe.stdout.strip()) if probe.stdout.strip() else 10.0
        for idx, frac in enumerate([0.30, 0.58, 0.82], start=1):
            ts = max(0.2, min(dur - 0.3, dur * frac))
            img = out_dir / f"{vp.stem}_f{idx}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(vp),
                    "-frames:v",
                    "1",
                    str(img),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    print(f">>> Extracted preview frames into {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--quality", choices=["l", "m", "h"], default="l")
    parser.add_argument("--scenes", nargs="*", default=SCENES)
    parser.add_argument("--frames", action="store_true", help="Extract preview PNG frames")
    parser.add_argument("--no-concat", action="store_true")
    parser.add_argument("--workers", type=int, default=12, help="Parallel scene renders")
    args = parser.parse_args()

    if args.workers > 1 and len(args.scenes) > 1:
        with ThreadPoolExecutor(max_workers=min(args.workers, len(args.scenes))) as ex:
            rendered = list(ex.map(lambda s: render_scene(s, args.quality), args.scenes))
    else:
        rendered = [render_scene(s, args.quality) for s in args.scenes]

    if args.frames:
        extract_preview_frames(rendered, ROOT / "preview_frames")

    if not args.no_concat and len(rendered) == len(SCENES):
        suffix = "" if args.quality == "h" else f"_{QUALITY_DIRS[args.quality]}"
        final_out = ROOT / "output" / f"do_carmo_1_2_parametrized_curves{suffix}.mp4"
        concat_videos(rendered, final_out)
        print(f"\nDONE! Final video: {final_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
