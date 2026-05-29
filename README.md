# Webots DWA Motor Simulation

Minimal Webots project for testing DWA and visible differential-drive wheel motion
on Windows without ROS.

## Run

1. Open Webots.
2. Open `worlds/dwa_motor_sim.wbt` with `File > Open World...`.
3. Press play.

The robot reads pose and obstacles with `GPS`, `Compass`, and `Lidar`.
The controller computes linear velocity `v` and angular velocity `w`, then sends
wheel motor speeds with the differential-drive equation:

```python
left_speed = (v - w * L / 2) / R
right_speed = (v + w * L / 2) / R
```

Current values:

- Wheel radius `R = 0.033`
- Axle length `L = 0.160`
- Goal `GOAL = (1.75, 0.95)`

Change the goal in `controllers/dwa_controller/dwa_controller.py`.
Change obstacles in `worlds/dwa_motor_sim.wbt`.
