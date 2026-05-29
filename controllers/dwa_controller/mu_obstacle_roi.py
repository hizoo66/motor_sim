from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class RoiRule:
    name: str
    y1: int
    y2: int
    stop_mm: int
    warn_mm: int


@dataclass(frozen=True)
class Zone:
    name: str
    left_frac: float
    right_frac: float
    danger_ratio_threshold: float


@dataclass(frozen=True)
class RoiResult:
    zone: str
    band: str
    bbox: tuple[int, int, int, int]
    polygon: np.ndarray
    state: str
    min_depth_mm: int | None
    danger_ratio: float
    warn_ratio: float
    valid_ratio: float


MIN_VALID_DEPTH_MM = 250
MAX_VALID_DEPTH_MM = 3000
MIN_VALID_RATIO = 0.10

BASE_WIDTH = 848
BASE_HEIGHT = 480

LANE_TOP_Y = 210
LANE_BOTTOM_Y = 450
LANE_TOP_LEFT_X = 340
LANE_TOP_RIGHT_X = 508
LANE_BOTTOM_LEFT_X = 220
LANE_BOTTOM_RIGHT_X = 628

ZONES = (
    Zone("LEFT", 0.00, 0.3333, 0.05),
    Zone("CENTER", 0.3333, 0.6667, 0.02),
    Zone("RIGHT", 0.6667, 1.00, 0.05),
)

ROI_RULES = (
    RoiRule("FAR", 210, 290, 1200, 1800),
    RoiRule("MID", 290, 370, 900, 1400),
    RoiRule("NEAR", 370, 450, 700, 1000),
)


def _scale(value: int, actual: int, base: int) -> int:
    return int(round(value * actual / base))


def _scaled_rules(height: int, scale_roi: bool) -> tuple[RoiRule, ...]:
    if not scale_roi:
        return ROI_RULES
    return tuple(
        RoiRule(
            rule.name,
            _scale(rule.y1, height, BASE_HEIGHT),
            _scale(rule.y2, height, BASE_HEIGHT),
            rule.stop_mm,
            rule.warn_mm,
        )
        for rule in ROI_RULES
    )


def _lane_edges_at_y(
    y: int,
    width: int,
    height: int,
    scale_roi: bool,
    bottom_width_scale: float = 1.0,
) -> tuple[float, float]:
    if scale_roi:
        top_y = _scale(LANE_TOP_Y, height, BASE_HEIGHT)
        bottom_y = _scale(LANE_BOTTOM_Y, height, BASE_HEIGHT)
        top_left = _scale(LANE_TOP_LEFT_X, width, BASE_WIDTH)
        top_right = _scale(LANE_TOP_RIGHT_X, width, BASE_WIDTH)
        bottom_left = _scale(LANE_BOTTOM_LEFT_X, width, BASE_WIDTH)
        bottom_right = _scale(LANE_BOTTOM_RIGHT_X, width, BASE_WIDTH)
    else:
        top_y = LANE_TOP_Y
        bottom_y = LANE_BOTTOM_Y
        top_left = LANE_TOP_LEFT_X
        top_right = LANE_TOP_RIGHT_X
        bottom_left = LANE_BOTTOM_LEFT_X
        bottom_right = LANE_BOTTOM_RIGHT_X

    if bottom_width_scale != 1.0:
        bottom_center = (bottom_left + bottom_right) / 2.0
        bottom_half_width = (bottom_right - bottom_left) * bottom_width_scale / 2.0
        bottom_left = bottom_center - bottom_half_width
        bottom_right = bottom_center + bottom_half_width

    ratio = (y - top_y) / max(bottom_y - top_y, 1)
    ratio = min(1.0, max(0.0, ratio))
    left = top_left + (bottom_left - top_left) * ratio
    right = top_right + (bottom_right - top_right) * ratio
    return left, right


def _zone_polygon(
    zone: Zone,
    rule: RoiRule,
    width: int,
    height: int,
    scale_roi: bool,
    bottom_width_scale: float = 1.0,
) -> np.ndarray:
    top_left, top_right = _lane_edges_at_y(rule.y1, width, height, scale_roi, bottom_width_scale)
    bottom_left, bottom_right = _lane_edges_at_y(rule.y2, width, height, scale_roi, bottom_width_scale)

    top_width = top_right - top_left
    bottom_width = bottom_right - bottom_left
    points = np.array(
        [
            [top_left + top_width * zone.left_frac, rule.y1],
            [top_left + top_width * zone.right_frac, rule.y1],
            [bottom_left + bottom_width * zone.right_frac, rule.y2],
            [bottom_left + bottom_width * zone.left_frac, rule.y2],
        ],
        dtype=np.float32,
    )
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    return np.rint(points).astype(np.int32)


def _polygon_bbox(polygon: np.ndarray) -> tuple[int, int, int, int]:
    x1 = int(polygon[:, 0].min())
    y1 = int(polygon[:, 1].min())
    x2 = int(polygon[:, 0].max())
    y2 = int(polygon[:, 1].max())
    return x1, y1, x2, y2


def analyze_depth(
    depth_mm: np.ndarray,
    *,
    scale_roi: bool = True,
    bottom_width_scale: float = 1.0,
    min_valid_mm: int = MIN_VALID_DEPTH_MM,
    max_valid_mm: int = MAX_VALID_DEPTH_MM,
) -> tuple[bool, list[RoiResult]]:
    if depth_mm.ndim != 2:
        raise ValueError("depth_mm must be a single-channel depth image in millimeters")

    height, width = depth_mm.shape
    rules = _scaled_rules(height, scale_roi)
    stop_detected = False
    results: list[RoiResult] = []

    for zone in ZONES:
        for rule in rules:
            polygon = _zone_polygon(zone, rule, width, height, scale_roi, bottom_width_scale)
            x1, y1, x2, y2 = _polygon_bbox(polygon)
            roi = depth_mm[y1 : y2 + 1, x1 : x2 + 1]

            if roi.size == 0:
                continue

            local_polygon = polygon.copy()
            local_polygon[:, 0] -= x1
            local_polygon[:, 1] -= y1
            mask = np.zeros(roi.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [local_polygon], 1)
            inside = mask.astype(bool)

            valid = inside & (roi > min_valid_mm) & (roi < max_valid_mm)
            valid_count = int(valid.sum())
            total_count = int(inside.sum())
            valid_ratio = valid_count / max(total_count, 1)

            if valid_count == 0:
                min_depth = None
                danger_ratio = 0.0
                warn_ratio = 0.0
            else:
                valid_depth = roi[valid]
                min_depth = int(valid_depth.min())
                danger_ratio = float((valid & (roi < rule.stop_mm)).sum() / valid_count)
                warn_ratio = float((valid & (roi < rule.warn_mm)).sum() / valid_count)

            if valid_ratio < MIN_VALID_RATIO:
                state = "UNKNOWN"
            elif danger_ratio >= zone.danger_ratio_threshold:
                state = "STOP"
                stop_detected = True
            elif warn_ratio >= zone.danger_ratio_threshold:
                state = "WARN"
            else:
                state = "SAFE"

            results.append(
                RoiResult(
                    zone=zone.name,
                    band=rule.name,
                    bbox=(x1, y1, x2, y2),
                    polygon=polygon,
                    state=state,
                    min_depth_mm=min_depth,
                    danger_ratio=danger_ratio,
                    warn_ratio=warn_ratio,
                    valid_ratio=valid_ratio,
                )
            )

    return stop_detected, results


def annotate(color_img: np.ndarray, results: Iterable[RoiResult], stop_detected: bool) -> np.ndarray:
    if color_img.ndim == 2:
        annotated = cv2.cvtColor(color_img, cv2.COLOR_GRAY2BGR)
    else:
        annotated = color_img.copy()

    colors = {
        "STOP": (0, 0, 255),
        "WARN": (0, 220, 255),
        "SAFE": (0, 180, 0),
        "UNKNOWN": (160, 160, 160),
    }

    for result in results:
        x1, y1, _, _ = result.bbox
        color = colors[result.state]
        cv2.polylines(annotated, [result.polygon], True, color, 2, cv2.LINE_AA)

        depth_text = "none" if result.min_depth_mm is None else f"{result.min_depth_mm}mm"
        label = (
            f"{result.zone}-{result.band} {result.state} "
            f"min:{depth_text} d:{result.danger_ratio:.1%}"
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    final_text = "STOP: obstacle detected" if stop_detected else "SAFE: obstacle not detected"
    final_color = colors["STOP"] if stop_detected else colors["SAFE"]
    cv2.rectangle(annotated, (12, 12), (410, 52), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        final_text,
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        final_color,
        2,
        cv2.LINE_AA,
    )
    return annotated


def depth_to_mm_array(depth: np.ndarray) -> np.ndarray:
    """Return a uint16 depth image in millimeters from meter or millimeter input."""
    depth = np.asarray(depth)
    if depth.ndim == 3:
        depth = depth[0] if depth.shape[0] != 3 else depth[:, :, 0]

    if np.issubdtype(depth.dtype, np.floating):
        valid = depth[np.isfinite(depth) & (depth > 0)]
        if valid.size and float(np.nanpercentile(valid, 99)) < 100.0:
            depth = depth * 1000.0
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

    return np.clip(depth, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def load_depth_mm(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        depth = np.load(path)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(path)

    return depth_to_mm_array(depth)


def synthetic_frame(width: int = BASE_WIDTH, height: int = BASE_HEIGHT) -> tuple[np.ndarray, np.ndarray]:
    color = np.full((height, width, 3), 235, dtype=np.uint8)
    depth = np.full((height, width), 2200, dtype=np.uint16)

    cv2.rectangle(color, (385, 315), (465, 405), (40, 40, 180), -1)
    depth[315:405, 385:465] = 620

    cv2.rectangle(color, (285, 220), (345, 285), (40, 160, 200), -1)
    depth[220:285, 285:345] = 1050

    return color, depth


def main() -> int:
    parser = argparse.ArgumentParser(description="MU D435i trapezoid ROI obstacle detector")
    parser.add_argument("--color", type=Path, help="color image path")
    parser.add_argument("--depth", type=Path, help="depth image path, uint16 PNG/TIFF or .npy in millimeters")
    parser.add_argument("--output", type=Path, default=Path("mu_obstacle_result.png"))
    parser.add_argument("--no-scale-roi", action="store_true", help="use fixed 848x480 ROI coordinates")
    parser.add_argument("--bottom-width-scale", type=float, default=1.0, help="multiply only the trapezoid bottom width")
    parser.add_argument("--synthetic", action="store_true", help="run with a generated test frame")
    args = parser.parse_args()

    if args.synthetic:
        color_img, depth_mm = synthetic_frame()
    else:
        if args.depth is None:
            parser.error("--depth is required unless --synthetic is used")
        depth_mm = load_depth_mm(args.depth)
        if args.color is None:
            color_img = cv2.convertScaleAbs(depth_mm, alpha=255 / max(int(depth_mm.max()), 1))
            color_img = cv2.cvtColor(color_img, cv2.COLOR_GRAY2BGR)
        else:
            color_img = cv2.imread(str(args.color), cv2.IMREAD_COLOR)
            if color_img is None:
                raise FileNotFoundError(args.color)

    if color_img.shape[:2] != depth_mm.shape[:2]:
        color_img = cv2.resize(color_img, (depth_mm.shape[1], depth_mm.shape[0]))

    stop_detected, results = analyze_depth(
        depth_mm,
        scale_roi=not args.no_scale_roi,
        bottom_width_scale=args.bottom_width_scale,
    )
    annotated = annotate(color_img, results, stop_detected)
    cv2.imwrite(str(args.output), annotated)

    print("STOP" if stop_detected else "SAFE")
    for result in results:
        min_depth = "none" if result.min_depth_mm is None else f"{result.min_depth_mm}mm"
        print(
            f"{result.zone:6s} {result.band:4s} {result.state:7s} "
            f"min={min_depth:>6s} danger={result.danger_ratio:6.2%} "
            f"warn={result.warn_ratio:6.2%} valid={result.valid_ratio:6.2%}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
