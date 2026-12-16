# 3 · Proposed Python interfaces

[Loops and control](02-loops.md) → **Python interfaces** → [Runtime architecture](04-runtime-fit.md)

These are **usage sketches for the target package**, not instructions for the current release. Each import starts at the capability the caller wants. No root runtime object, process configuration or registration step is required to make a local call.

See the [proposed package tree](04-runtime-fit.md#3--proposed-package-tree) for the files behind these imports.

```python
from physicalai.camera import Camera, Frame, UVCCamera
from physicalai.robot import Robot, RobotObservation, connect
from physicalai.inference import InferenceModel
from physicalai.depth import DepthModel
from physicalai.slam import RGBDSLAM
from physicalai.mapping import occupancy_grid
from physicalai.planning import GridPlanner
from physicalai.pose import ObjectPoseEstimator
from physicalai.kinematics import KinematicChain
from physicalai.rl import LocomotionPolicy
from physicalai.vla import SyncExecution, VLALoop
```

## Devices · `camera` and `robot`

```python
with UVCCamera(device="/dev/video0") as camera:
    frame = camera.read_latest()

with connect(arm) as robot:
    observation = robot.get_observation()
    print(robot.joint_names, observation.joint_positions)
```

- `Camera.read_latest() -> Frame` returns image `data`, a `timestamp` and a `sequence` number. Repeated reads can return the same frame. A camera timestamp belongs to its source clock; adapters must document what it measures.
- `Robot.get_observation() -> RobotObservation` returns joint positions in `robot.joint_names` order, a timestamp and the state used for inference. Drivers can expose additional sensors or embedded images.
- `Robot.send_action(action)` accepts a command in the driver's documented order, units and control mode. A driver retains its own hardware validation, calibration and safe disconnect behavior. Matching vector lengths alone does not establish compatibility.

An application can pass an existing driver satisfying the interface. A `RosCamera` adapter could satisfy `Camera`; a node that already has RGB pixels can skip that adapter entirely.

## Inference · `inference`

```python
with InferenceModel("./exports/grasp") as model:
    model.reset()
    chunk = model.predict_action_chunk(inputs)
```

`InferenceModel` loads an export, resolves its backend and runs the declared preprocessing, prediction and postprocessing. It is useful with recorded inputs and no devices.

| Call                                 | Contract                                                                                                                                                       |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model(inputs)`                      | One prediction. Named input arrays or text lists in, named output arrays out. Names and shapes follow the export.                                              |
| `model.predict_action_chunk(inputs)` | For an action-producing export, one prediction yielding `[time, action_dim]` for one observation stream. A single action has `time = 1`. No consumption queue. |
| `model.reset()`                      | Start a fresh episode without reloading weights.                                                                                                               |
| `model.close()`                      | Release model resources. The context manager calls this on exit.                                                                                               |

Passing a model to execution borrows it. The caller keeps it alive and closes it. Preprocessing defined by the export happens once inside inference, even if the host already converted a message to an array.

## Depth · `depth`

```python
with DepthModel("./exports/head-depth") as depth:
    result = depth(rgb)
    print(result.values.shape, result.units)
```

One RGB image (`uint8`, `[height, width, 3]`) yields a floating-point map aligned to that image (`[height, width]`). `result.units` distinguishes metres (`"m"`) from relative depth (`"relative"`). A relative model must document its ordering; a metric consumer must reject relative output. For the shelf example the estimator supplies metric depth with the camera calibration it requires.

The estimator owns model-specific resizing, prediction and restoring image alignment. A classical estimator with different inputs, such as a calibrated stereo pair, should expose those inputs directly. Neither estimator needs to acquire frames or run a loop.

## Robotics interfaces

These five candidates use a common naming convention: `a_from_b` transforms coordinates from frame `b` into frame `a`. Rigid transforms below are 4×4 matrices with translations in metres. This convention lets a caller supply transforms from its own calibration or middleware.

### Localization and mapping · `slam`

```python
slam = RGBDSLAM(intrinsics)
tracking = slam.track(rgb, depth_m, timestamp=t)
snapshot = slam.snapshot()
```

- `track` consumes one aligned RGB image and optical-axis depth in metres, with intrinsics for that resolution. Use the acquisition time in seconds from one clock. Reject duplicate or decreasing timestamps. Relative depth is unsuitable for this tracker.
- `tracking.status` is `initializing`, `tracking` or `lost`. Only `tracking` yields a valid `map_from_camera`. No previous pose is presented as a new measurement.
- `snapshot()` returns a consistent view of the map, including selected depth frames (keyframes), their intrinsics and their optimized camera poses. Revisiting a location can correct old poses. Rebuild derived maps from a consistent revision after such a correction.
- `reset()` clears the map and tracking history for a new sequence. The [replay example](02-loops.md) shows how a caller drives tracking.

### Occupancy mapping and route planning · `mapping` and `planning`

```python
frames = align_to_floor(snapshot.keyframes, floor_from_map)
grid = occupancy_grid(frames, resolution_m=0.05, height_range_m=(0.1, 1.8))
planner = GridPlanner(footprint=footprint_xy)
path = planner.plan(grid, start_xy, goal_xy)
```

`occupancy_grid` accepts positioned depth frames from any source, including a surveyed camera rig. This example assumes a level floor at `z = 0` in a gravity-aligned map. The application's `align_to_floor` helper transforms camera poses into that frame. The result distinguishes observed free space, obstacles and unknown cells, and carries its origin and resolution.

`GridPlanner` can also use an existing grid. Start, goal and returned waypoints are in map metres. The planner accounts for the supplied footprint and treats unknown cells as blocked. `None` means no feasible route. Selecting a goal, following the path and deciding when to replan belong to the application.

### Object pose and reachability · `pose` and `kinematics`

```python
estimator = ObjectPoseEstimator("./exports/tote-pose", intrinsics=wrist_intrinsics)
chain = KinematicChain("arm.urdf", base="base", tip="gripper")
base_from_gripper = chain.forward(joints)
base_from_camera = base_from_gripper @ gripper_from_camera

camera_from_tote = estimator(rgb, depth_m)
if camera_from_tote is not None:
    target = base_from_camera @ camera_from_tote @ tote_from_desired_gripper
    candidate = chain.inverse(target, seed=joints)
```

The estimator returns the tote's 3D position and orientation, or `None` if it cannot locate it. The application supplies the calibrated wrist mount, a joint sample aligned to the image and the desired grasp relative to the tote.

The chain derives joint order and limits from the robot description. `forward` computes the tool pose; `inverse` returns a joint vector within limits or `None` if the solver finds no solution. A solution is a candidate configuration. Checking collisions and planning a motion to it are separate jobs.

## Reinforcement learning · `rl`

```python
with LocomotionPolicy("./exports/walk") as gait:
    gait.reset()
    targets = gait(body_state, desired_velocity)
```

This is a **specific locomotion example**, not an observation format for all RL policies. For this gait, `body_state` contains the trained ordering of joint and inertial measurements. `desired_velocity` is forward and lateral velocity in metres per second and yaw rate in radians per second, in the body frame. The result is a vector of leg joint position targets in radians in the policy's declared order.

The policy owns its feature packing, normalization, recurrent state and conversion from network outputs to targets. The host maps sensor and joint conventions, ticks at the training cadence, and decides whether targets are admissible. A policy needing only named tensors and no domain conversion can use `InferenceModel` directly.

## Vision-language-action · `vla`

```python
execution = SyncExecution(model)
execution.reset(task="Pick up the blue tote")
action = execution.step(state=arm_state, images={"wrist": rgb})
```

| Call                                         | Contract                                                                                                                                                                   |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SyncExecution(model)`                       | Borrow one action-producing model. No device I/O or worker startup.                                                                                                        |
| `execution.reset(task=...)`                  | Begin an episode. Discard prior actions and observation history, reset model state and bind the instruction. Required before the first step.                               |
| `execution.step(state=..., images=...)`      | Accept one unbatched state vector and named image arrays. Record one sample, predict if needed and return one unbatched action vector. May block. Never writes to a robot. |
| `VLALoop(execution, robot=..., cameras=...)` | Borrow connected devices and execution. Camera keys identify policy views.                                                                                                 |
| `loop.run(task=..., hz=..., steps=...)`      | Reset execution and run a bounded episode. Require positive frequency and step count. Return `None` after the requested sends or raise on failure.                         |

Execution translates named views, state and the instruction into export inputs, including batch and history dimensions. If it retains an image beyond a step, it must preserve that sample even when the camera reuses its buffer. Reject missing or ambiguous views, incompatible shapes and empty predictions before dispatch. Restart with `reset` after a failed episode.

The loop passes the robot's state and frame data to this same `step` call. Use it only when the action meaning and joint order match the robot. If a whole-body controller must translate or approve proposals, call `step` directly as in the [grasp callback](02-loops.md).

## Review by substitution

These checks exercise the public interfaces without installing ROS, starting a server or moving hardware:

| Replace…                                           | Expected observation                                                                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| A head camera with a saved RGB array               | Depth inference still returns an aligned map with the same units.                                                               |
| A live SLAM stream with an ordered RGB-D recording | Lost tracking yields no pose; reset starts a fresh map.                                                                         |
| SLAM with surveyed depth frames                    | Mapping still distinguishes unknown from observed free space. A sealed goal returns no route.                                   |
| A live arm with its robot description              | Applying forward kinematics to an inverse solution reproduces the target pose within solver tolerance.                          |
| A live estimator with a recorded gait trace        | Resetting the same deterministic gait and replaying the trace reproduces the targets.                                           |
| An export with a fake returning `[a, b, c]`        | Three steps produce `a`, `b`, `c` from one prediction. Reset after `a` instead and the next step uses a new prediction.         |
| A dedicated arm with a recording driver            | Each successful tick sends exactly one command. A failed camera read causes no further sends. The caller still owns disconnect. |

Next: [The current and proposed Runtime architectures](04-runtime-fit.md).
