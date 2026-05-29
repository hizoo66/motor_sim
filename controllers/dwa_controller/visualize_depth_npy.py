from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _valid_depth(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth)
    return depth[finite & (depth > 0)]


def _limits(frames: np.ndarray, near: float | None, far: float | None) -> tuple[float, float]:
    valid = _valid_depth(frames)
    if valid.size == 0:
        return 0.0, 1.0

    lo = float(np.percentile(valid, 1)) if near is None else near
    hi = float(np.percentile(valid, 99)) if far is None else far
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def colorize_depth(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    clipped = np.clip(depth, near, far)
    norm = ((clipped - near) / (far - near) * 255).astype(np.uint8)

    color = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    color[~valid] = (0, 0, 0)
    return color


def add_hud(frame: np.ndarray, index: int, total: int, depth: np.ndarray, near: float, far: float) -> np.ndarray:
    out = frame.copy()
    valid = _valid_depth(depth)
    if valid.size:
        text = (
            f"frame {index + 1}/{total}  "
            f"valid min/median/max: {valid.min():.3f}/{np.median(valid):.3f}/{valid.max():.3f}  "
            f"scale: {near:.3f}-{far:.3f}"
        )
    else:
        text = f"frame {index + 1}/{total}  no valid depth"

    cv2.rectangle(out, (10, 10), (min(out.shape[1] - 10, 820), 44), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def load_depth_sequence(path: Path) -> np.ndarray:
    frames = np.load(path)
    if frames.ndim == 2:
        frames = frames[np.newaxis, :, :]
    if frames.ndim != 3:
        raise ValueError(f"expected a 2D frame or 3D frame sequence, got shape {frames.shape}")
    return frames.astype(np.float32, copy=False)


def write_video(frames: np.ndarray, output: Path, fps: float, near: float, far: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {output}")

    try:
        for i, depth in enumerate(frames):
            color = colorize_depth(depth, near, far)
            writer.write(add_hud(color, i, len(frames), depth, near, far))
    finally:
        writer.release()


def write_png_frames(frames: np.ndarray, output_dir: Path, near: float, far: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    digits = max(4, len(str(len(frames))))
    for i, depth in enumerate(frames):
        color = colorize_depth(depth, near, far)
        color = add_hud(color, i, len(frames), depth, near, far)
        cv2.imwrite(str(output_dir / f"depth_{i + 1:0{digits}d}.png"), color)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize frame-wise depth values from a .npy file.")
    parser.add_argument("input", type=Path, help="depth .npy path, shape HxW or FxHxW")
    parser.add_argument("--output", type=Path, default=Path("depth_visualization.mp4"))
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--near", type=float, help="minimum depth value for color scale")
    parser.add_argument("--far", type=float, help="maximum depth value for color scale")
    parser.add_argument("--frames-dir", type=Path, help="optional directory for per-frame PNG files")
    args = parser.parse_args()

    frames = load_depth_sequence(args.input)
    near, far = _limits(frames, args.near, args.far)
    write_video(frames, args.output, args.fps, near, far)
    if args.frames_dir:
        write_png_frames(frames, args.frames_dir, near, far)

    print(f"loaded: {args.input}")
    print(f"shape: {frames.shape}, dtype: {frames.dtype}")
    print(f"color scale: {near:.6f} - {far:.6f}")
    print(f"video: {args.output}")
    if args.frames_dir:
        print(f"frames: {args.frames_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
