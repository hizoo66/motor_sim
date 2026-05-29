"""RealSense D435i OpenCV ROI viewer."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pyrealsense2 as rs


COLOR_WIDTH = 1280
COLOR_HEIGHT = 720
COLOR_FPS = 15
DEPTH_WIDTH = 848
DEPTH_HEIGHT = 480
DEPTH_FPS = 10
COLOR_ALIGNED_DEPTH_WIDTH = 640
COLOR_ALIGNED_DEPTH_HEIGHT = 480
COLOR_ALIGNED_DEPTH_FPS = 15
DEPTH_DISPLAY_MAX_M = 3.0

# ROI polygon ratios: x/y are normalized against image width/height.
ROI_TOP_LEFT_X_RATIO = 0.40
ROI_TOP_RIGHT_X_RATIO = 0.60
ROI_BOTTOM_LEFT_X_RATIO = 0.05
ROI_BOTTOM_RIGHT_X_RATIO = 0.95
ROI_TOP_Y_RATIO = 0.70
ROI_BOTTOM_Y_RATIO = 1.00

WINDOW_NAME = "RealSense D435i ROI"
CROP_WINDOW_NAME = "RealSense D435i ROI crop"


def clamp_index(value: float, min_value: int, max_value: int) -> int:
    return max(min_value, min(max_value, int(value)))


def get_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def get_float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def roi_points(height: int, width: int) -> np.ndarray:
    top_left_x = get_float_env("MU_CAM_ROI_TOP_LEFT_X", ROI_TOP_LEFT_X_RATIO)
    top_right_x = get_float_env("MU_CAM_ROI_TOP_RIGHT_X", ROI_TOP_RIGHT_X_RATIO)
    bottom_left_x = get_float_env("MU_CAM_ROI_BOTTOM_LEFT_X", ROI_BOTTOM_LEFT_X_RATIO)
    bottom_right_x = get_float_env("MU_CAM_ROI_BOTTOM_RIGHT_X", ROI_BOTTOM_RIGHT_X_RATIO)
    top_y = get_float_env("MU_CAM_ROI_TOP_Y", ROI_TOP_Y_RATIO)
    bottom_y = get_float_env("MU_CAM_ROI_BOTTOM_Y", ROI_BOTTOM_Y_RATIO)

    return np.array(
        [
            [
                clamp_index(width * top_left_x, 0, width - 1),
                clamp_index(height * top_y, 0, height - 1),
            ],
            [
                clamp_index(width * top_right_x, 0, width - 1),
                clamp_index(height * top_y, 0, height - 1),
            ],
            [
                clamp_index(width * bottom_right_x, 0, width - 1),
                clamp_index(height * bottom_y, 0, height - 1),
            ],
            [
                clamp_index(width * bottom_left_x, 0, width - 1),
                clamp_index(height * bottom_y, 0, height - 1),
            ],
        ],
        dtype=np.int32,
    )


def depth_to_bgr(depth_frame: rs.depth_frame) -> np.ndarray:
    depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    depth_m = depth * depth_frame.get_units()
    normalized = np.clip(depth_m / DEPTH_DISPLAY_MAX_M, 0.0, 1.0)
    gray = np.uint8((1.0 - normalized) * 255.0)
    gray[depth <= 0] = 0
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def draw_roi(
    frame: np.ndarray,
    pts: np.ndarray,
    last_click: tuple[int, int, float] | None = None,
) -> np.ndarray:
    output = frame.copy()
    overlay = output.copy()
    cv2.fillPoly(overlay, [pts], (0, 180, 255))
    output = cv2.addWeighted(overlay, 0.22, output, 0.78, 0.0)
    cv2.polylines(output, [pts], True, (0, 255, 255), 2)

    x, y, width, height = cv2.boundingRect(pts)
    cv2.putText(
        output,
        f"ROI x={x}:{x + width} y={y}:{y + height}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if last_click is not None:
        click_x, click_y, distance_m = last_click
        depth_text = "invalid" if distance_m <= 0.0 else f"{distance_m:.3f} m"
        cv2.circle(output, (click_x, click_y), 7, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"({click_x}, {click_y}) depth={depth_text}",
            (click_x + 12, max(28, click_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def crop_roi(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    roi_only = frame.copy()
    roi_only[mask == 0] = 0

    x, y, width, height = cv2.boundingRect(pts)
    return roi_only[y : y + height, x : x + width]


def create_pipeline(use_depth: bool) -> rs.pipeline:
    pipeline = rs.pipeline()
    config = rs.config()
    if use_depth:
        config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, DEPTH_FPS)
    else:
        config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)
        config.enable_stream(
            rs.stream.depth,
            COLOR_ALIGNED_DEPTH_WIDTH,
            COLOR_ALIGNED_DEPTH_HEIGHT,
            rs.format.z16,
            COLOR_ALIGNED_DEPTH_FPS,
        )
    pipeline.start(config)
    return pipeline


def on_mouse_click(event: int, x: int, y: int, flags: int, state: dict) -> None:
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    depth_frame = state.get("depth_frame")
    if depth_frame is None:
        print(f"[MU_CAM] pixel=({x}, {y}) depth unavailable")
        return

    if not (0 <= x < depth_frame.get_width() and 0 <= y < depth_frame.get_height()):
        print(f"[MU_CAM] pixel=({x}, {y}) outside depth frame")
        return

    distance_m = float(depth_frame.get_distance(x, y))
    state["last_click"] = (x, y, distance_m)
    if distance_m <= 0.0:
        print(f"[MU_CAM] pixel=({x}, {y}) depth=invalid")
    else:
        print(f"[MU_CAM] pixel=({x}, {y}) depth={distance_m:.3f} m")


def list_supported_profiles() -> None:
    context = rs.context()
    devices = context.query_devices()
    if len(devices) == 0:
        print("[MU_CAM] no RealSense device found")
        return

    for device_index, device in enumerate(devices):
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        print(f"[MU_CAM] device {device_index}: {name} serial={serial}")

        for sensor in device.query_sensors():
            sensor_name = sensor.get_info(rs.camera_info.name)
            print(f"\n[{sensor_name}]")
            profiles = []
            for profile in sensor.get_stream_profiles():
                video_profile = profile.as_video_stream_profile()
                if video_profile is None:
                    continue
                stream_name = str(profile.stream_type()).replace("stream.", "")
                format_name = str(profile.format()).replace("format.", "")
                profiles.append(
                    (
                        stream_name,
                        video_profile.width(),
                        video_profile.height(),
                        format_name,
                        profile.fps(),
                    )
                )

            for stream_name, width, height, format_name, fps in sorted(set(profiles)):
                print(f"  {stream_name:8s} {width:4d}x{height:<4d} {format_name:8s} {fps:3d} fps")


def main() -> None:
    if "--list-profiles" in sys.argv:
        list_supported_profiles()
        return

    use_depth = "--depth" in sys.argv
    pipeline = create_pipeline(use_depth)
    align = None if use_depth else rs.align(rs.stream.color)
    mouse_state = {"depth_frame": None, "last_click": None}
    show_crop = get_bool_env("MU_CAM_SHOW_CROP", True)
    if use_depth:
        print("[MU_CAM] streaming RealSense D435i depth 848x480 z16 10fps with ROI overlay")
    else:
        print("[MU_CAM] streaming RealSense D435i color 1280x720 bgr8 15fps with ROI overlay")
        print("[MU_CAM] depth is aligned to color for click measurements")
    print("[MU_CAM] left-click image to print depth, press q or Esc to quit")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse_click, mouse_state)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            if use_depth:
                depth_frame = frames.get_depth_frame()
                if not depth_frame:
                    continue
                mouse_state["depth_frame"] = depth_frame
                frame = depth_to_bgr(depth_frame)
            else:
                frames = align.process(frames)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                mouse_state["depth_frame"] = depth_frame
                frame = np.asanyarray(color_frame.get_data())
            height, width = frame.shape[:2]
            pts = roi_points(height, width)

            cv2.imshow(WINDOW_NAME, draw_roi(frame, pts, mouse_state.get("last_click")))
            if show_crop:
                cv2.imshow(CROP_WINDOW_NAME, crop_roi(frame, pts))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
