"""Webots controller that drives a differential robot with depth-camera ROI avoidance."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

import numpy as np
from controller import Supervisor

from mu_obstacle_roi import (
    MAX_VALID_DEPTH_MM,
    MIN_VALID_DEPTH_MM,
    RoiResult,
    analyze_depth,
    depth_to_mm_array,
)


TIME_STEP_MS = 32

WHEEL_RADIUS = 0.033
AXLE_LENGTH = 0.160
MAX_WHEEL_SPEED = 6.67
DEPTH_MIN_OBSTACLE_RANGE = MIN_VALID_DEPTH_MM / 1000.0
DEPTH_MAX_OBSTACLE_RANGE = MAX_VALID_DEPTH_MM / 1000.0
DEPTH_DOWNSAMPLE = 10
ESCAPE_FRONT_THRESHOLD = 0.90
ESCAPE_SLOW_THRESHOLD = 1.40
ESCAPE_TURN_STEPS = 28
ESCAPE_TURN_SPEED = 0.80
ESCAPE_DRIVE_STEPS = 24
ESCAPE_DRIVE_SPEED = 0.08
STUCK_TRIGGER_STEPS = 22
STUCK_POSITION_EPS = 0.025

START = (0.0, -30.5)
GOAL = (30.0, -30.5)
GOAL_TOLERANCE = 0.18

MU_BODY_LENGTH = 1.60
MU_BODY_WIDTH = 0.50
MU_BODY_SAFETY_MARGIN = 0.25
DEPTH_CAMERA_FORWARD_OFFSET = MU_BODY_LENGTH / 2.0


@dataclass
class State:
    x: float
    y: float
    yaw: float
    v: float
    w: float


@dataclass(frozen=True)
class DwaConfig:
    max_speed: float = 0.22
    min_speed: float = 0.0
    max_yaw_rate: float = 1.5
    max_accel: float = 0.45
    max_yaw_accel: float = 2.4
    v_resolution: float = 0.005
    w_resolution: float = 0.12
    predict_time: float = 4.0
    dt: float = TIME_STEP_MS / 1000.0
    body_length: float = MU_BODY_LENGTH
    body_width: float = MU_BODY_WIDTH
    body_safety_margin: float = MU_BODY_SAFETY_MARGIN
    depth_camera_forward_offset: float = DEPTH_CAMERA_FORWARD_OFFSET
    heading_weight: float = 0.8
    goal_distance_weight: float = 4.0
    speed_weight: float = 2.0
    obstacle_weight: float = 2.2
    stop_weight: float = 1.2


def normalize_angle(angle: float) -> float:
    while angle > pi:
        angle -= 2.0 * pi
    while angle < -pi:
        angle += 2.0 * pi
    return angle


def frange(start: float, stop: float, step: float):
    value = start
    if step <= 0:
        return
    while value <= stop + 1e-9:
        yield value
        value += step
    last_value = value - step
    if stop > start and last_value < stop:
        yield stop


def motion(state: State, v: float, w: float, dt: float) -> State:
    yaw = normalize_angle(state.yaw + w * dt)
    return State(
        x=state.x + v * cos(yaw) * dt,
        y=state.y + v * sin(yaw) * dt,
        yaw=yaw,
        v=v,
        w=w,
    )


def predict_trajectory(state: State, v: float, w: float, config: DwaConfig) -> list[State]:
    trajectory = [state]
    predicted = state
    elapsed = 0.0
    while elapsed <= config.predict_time:
        predicted = motion(predicted, v, w, config.dt)
        trajectory.append(predicted)
        elapsed += config.dt
    return trajectory


def calc_dynamic_window(state: State, config: DwaConfig) -> tuple[float, float, float, float]:
    velocity_limits = (
        config.min_speed,
        config.max_speed,
        -config.max_yaw_rate,
        config.max_yaw_rate,
    )
    accel_limits = (
        state.v - config.max_accel * config.dt,
        state.v + config.max_accel * config.dt,
        state.w - config.max_yaw_accel * config.dt,
        state.w + config.max_yaw_accel * config.dt,
    )
    return (
        max(velocity_limits[0], accel_limits[0]),
        min(velocity_limits[1], accel_limits[1]),
        max(velocity_limits[2], accel_limits[2]),
        min(velocity_limits[3], accel_limits[3]),
    )


def rectangle_clearance(state: State, obstacle: tuple[float, float], config: DwaConfig) -> float:
    dx = obstacle[0] - state.x
    dy = obstacle[1] - state.y
    local_x = cos(state.yaw) * dx + sin(state.yaw) * dy
    local_y = -sin(state.yaw) * dx + cos(state.yaw) * dy

    half_length = config.body_length / 2.0 + config.body_safety_margin
    half_width = config.body_width / 2.0 + config.body_safety_margin
    outside_x = max(abs(local_x) - half_length, 0.0)
    outside_y = max(abs(local_y) - half_width, 0.0)

    if outside_x == 0.0 and outside_y == 0.0:
        return 0.0
    return hypot(outside_x, outside_y)


def rotation_swept_clearance(state: State, obstacle: tuple[float, float], config: DwaConfig) -> float:
    rotation_radius = hypot(config.body_length / 2.0, config.body_width / 2.0) + config.body_safety_margin
    center_distance = hypot(obstacle[0] - state.x, obstacle[1] - state.y)
    return center_distance - rotation_radius


def obstacle_cost(trajectory: list[State], obstacles: list[tuple[float, float]], config: DwaConfig) -> float:
    if not obstacles:
        return 0.0

    min_clearance = float("inf")
    for point in trajectory:
        for obstacle in obstacles:
            clearance = rectangle_clearance(point, obstacle, config)
            if abs(point.w) > 0.12:
                clearance = min(clearance, rotation_swept_clearance(point, obstacle, config))
            if clearance <= 0.0:
                return float("inf")
            min_clearance = min(min_clearance, clearance)

    if min_clearance > 1.2:
        return 0.0
    return 1.0 / max(min_clearance, 0.03)


def dwa_control(state: State, goal: tuple[float, float], obstacles: list[tuple[float, float]], config: DwaConfig) -> tuple[float, float]:
    min_v, max_v, min_w, max_w = calc_dynamic_window(state, config)
    best_score = float("inf")
    best_command = (0.0, 0.0)

    for v in frange(min_v, max_v, config.v_resolution):
        for w in frange(min_w, max_w, config.w_resolution):
            trajectory = predict_trajectory(state, v, w, config)
            final = trajectory[-1]

            target_angle = atan2(goal[1] - final.y, goal[0] - final.x)
            heading_cost = abs(normalize_angle(target_angle - final.yaw))
            goal_distance_cost = hypot(goal[0] - final.x, goal[1] - final.y)
            speed_cost = config.max_speed - v
            obs_cost = obstacle_cost(trajectory, obstacles, config)
            stop_cost = 1.0 if v < 0.01 and abs(w) < 0.08 else 0.0

            score = (
                config.heading_weight * heading_cost
                + config.goal_distance_weight * goal_distance_cost
                + config.speed_weight * speed_cost
                + config.obstacle_weight * obs_cost
                + config.stop_weight * stop_cost
            )
            if score < best_score:
                best_score = score
                best_command = (v, w)

    return best_command


def pose_from_supervisor(robot_node, previous_state: State) -> State:
    position = robot_node.getPosition()
    orientation = robot_node.getOrientation()
    yaw = atan2(orientation[3], orientation[0])
    return State(position[0], position[1], yaw, previous_state.v, previous_state.w)


def depth_camera_origin(state: State, config: DwaConfig) -> tuple[float, float]:
    return (
        state.x + config.depth_camera_forward_offset * cos(state.yaw),
        state.y + config.depth_camera_forward_offset * sin(state.yaw),
    )


def read_depth_mm(depth_camera) -> np.ndarray | None:
    ranges = depth_camera.getRangeImage()
    if not ranges:
        return None

    width = depth_camera.getWidth()
    height = depth_camera.getHeight()
    return depth_to_mm_array(np.asarray(ranges, dtype=np.float32).reshape((height, width)))


def read_depth_obstacles(depth_camera, depth_mm: np.ndarray, state: State, config: DwaConfig) -> list[tuple[float, float]]:
    height, width = depth_mm.shape[:2]
    fov = depth_camera.getFov()
    origin_x, origin_y = depth_camera_origin(state, config)

    obstacles: list[tuple[float, float]] = []
    min_depth = int(DEPTH_MIN_OBSTACLE_RANGE * 1000.0)
    max_depth = int(DEPTH_MAX_OBSTACLE_RANGE * 1000.0)

    for y in range(int(height * 0.45), height, DEPTH_DOWNSAMPLE):
        for x in range(0, width, DEPTH_DOWNSAMPLE):
            distance_mm = int(depth_mm[y, x])
            if not (min_depth <= distance_mm <= max_depth):
                continue

            image_x = x / max(width - 1, 1)
            angle = -fov / 2.0 + fov * image_x
            distance = distance_mm / 1000.0
            world_angle = state.yaw + angle
            obstacles.append(
                (
                    origin_x + distance * cos(world_angle),
                    origin_y + distance * sin(world_angle),
                )
            )

    return obstacles


def front_min_distance(results: list[RoiResult]) -> float:
    center_depths = [
        result.min_depth_mm / 1000.0
        for result in results
        if result.zone == "CENTER" and result.min_depth_mm is not None
    ]
    if not center_depths:
        return float("inf")
    return min(center_depths)


def zone_danger_score(result: RoiResult) -> float:
    state_weight = {"STOP": 3.0, "WARN": 1.4, "UNKNOWN": 0.2, "SAFE": 0.0}[result.state]
    return state_weight + result.danger_ratio * 5.0 + result.warn_ratio * 2.0


def choose_escape_turn_direction(results: list[RoiResult]) -> int:
    left = sum(zone_danger_score(result) for result in results if result.zone == "LEFT")
    right = sum(zone_danger_score(result) for result in results if result.zone == "RIGHT")
    return 1 if left <= right else -1


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def set_diff_drive_velocity(left_motor, right_motor, v: float, w: float) -> None:
    left_speed = (v - w * AXLE_LENGTH / 2.0) / WHEEL_RADIUS
    right_speed = (v + w * AXLE_LENGTH / 2.0) / WHEEL_RADIUS

    left_motor.setVelocity(clamp(left_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
    right_motor.setVelocity(clamp(right_speed, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))


def try_get_device(robot: Supervisor, names: tuple[str, ...]):
    for name in names:
        device = robot.getDevice(name)
        if device is not None:
            return device
    raise RuntimeError(f"Could not find any Webots device from: {', '.join(names)}")


def main() -> None:
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    robot_node = robot.getFromDef("DWA_ROBOT")
    if robot_node is None:
        raise RuntimeError("Could not find DEF DWA_ROBOT in the world.")

    left_motor = try_get_device(robot, ("left wheel motor",))
    right_motor = try_get_device(robot, ("right wheel motor",))
    depth_camera = try_get_device(robot, ("depth camera", "range-finder", "range finder"))

    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    set_diff_drive_velocity(left_motor, right_motor, 0.0, 0.0)

    depth_camera.enable(timestep)

    config = DwaConfig(dt=timestep / 1000.0)
    previous_state = State(START[0], START[1], 0.0, 0.0, 0.0)
    step_count = 0
    escape_steps_remaining = 0
    escape_drive_steps_remaining = 0
    escape_turn_direction = 1
    stuck_steps = 0
    last_progress_position = START

    while robot.step(TIME_STEP_MS) != -1:
        step_count += 1
        state = pose_from_supervisor(robot_node, previous_state)
        distance_to_goal = hypot(GOAL[0] - state.x, GOAL[1] - state.y)

        if distance_to_goal < GOAL_TOLERANCE:
            set_diff_drive_velocity(left_motor, right_motor, 0.0, 0.0)
            previous_state = State(state.x, state.y, state.yaw, 0.0, 0.0)
            continue

        depth_mm = read_depth_mm(depth_camera)
        if depth_mm is None:
            obstacles = []
            roi_stop_detected = False
            roi_results: list[RoiResult] = []
        else:
            roi_stop_detected, roi_results = analyze_depth(depth_mm)
            obstacles = read_depth_obstacles(depth_camera, depth_mm, state, config)
        v, w = dwa_control(state, GOAL, obstacles, config)
        nearest_front = front_min_distance(roi_results)
        moved_since_progress = hypot(state.x - last_progress_position[0], state.y - last_progress_position[1])
        if moved_since_progress > STUCK_POSITION_EPS:
            stuck_steps = 0
            last_progress_position = (state.x, state.y)
        elif abs(v) < 0.02:
            stuck_steps += 1
        else:
            stuck_steps = 0

        if (
            (roi_stop_detected or nearest_front < ESCAPE_FRONT_THRESHOLD or stuck_steps >= STUCK_TRIGGER_STEPS)
            and escape_steps_remaining == 0
            and escape_drive_steps_remaining == 0
        ):
            escape_turn_direction = choose_escape_turn_direction(roi_results)
            escape_steps_remaining = ESCAPE_TURN_STEPS
            escape_drive_steps_remaining = ESCAPE_DRIVE_STEPS
            stuck_steps = 0

        if escape_steps_remaining > 0:
            v = 0.0
            w = ESCAPE_TURN_SPEED * escape_turn_direction
            escape_steps_remaining -= 1
        elif escape_drive_steps_remaining > 0:
            if nearest_front < ESCAPE_FRONT_THRESHOLD:
                v = 0.0
                w = ESCAPE_TURN_SPEED * escape_turn_direction
                escape_steps_remaining = ESCAPE_TURN_STEPS
            else:
                v = ESCAPE_DRIVE_SPEED
                w = 0.18 * escape_turn_direction
                escape_drive_steps_remaining -= 1
        elif nearest_front < ESCAPE_SLOW_THRESHOLD:
            v = min(v, 0.07)
            if abs(w) < 0.25:
                w = 0.45 * choose_escape_turn_direction(roi_results)
            else:
                w = clamp(w * 1.5, -1.0, 1.0)
        elif v < 0.02 and abs(w) < 0.10:
            v = 0.05
            w = 0.18 * choose_escape_turn_direction(roi_results)
        if distance_to_goal < 0.45:
            v = min(v, 0.10)
            w = clamp(w, -0.7, 0.7)
        set_diff_drive_velocity(left_motor, right_motor, v, w)
        if step_count % max(1, int(1000 / timestep)) == 0:
            print(
                f"DWA x={state.x:.2f} y={state.y:.2f} yaw={state.yaw:.2f} "
                f"v={v:.2f} w={w:.2f} obstacles={len(obstacles)} "
                f"front={nearest_front:.2f} roi_stop={int(roi_stop_detected)} escape={escape_steps_remaining} "
                f"drive={escape_drive_steps_remaining} stuck={stuck_steps}"
            )
        previous_state = State(state.x, state.y, state.yaw, v, w)


if __name__ == "__main__":
    main()
