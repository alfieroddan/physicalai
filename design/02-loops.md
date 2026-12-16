# 2 · Who owns the loop?

[System blueprints](01-blueprints.md) → **Loops and control** → [Python interfaces](03-python.md)

First ask whether the whole loop can reasonably run on one compute node. For a VLA, one computer can often handle capture, inference and dispatch, so `physicalai` can offer a complete local loop. When those jobs span hosts, the [system blueprint](01-blueprints.md) shows how the application connects them.

Then ask who owns the clock. Even on a single computer, an existing controller may only need one policy step per tick.

| Caller wants                         | Library operation                       | Clock owner                      | Command owner                 |
| ------------------------------------ | --------------------------------------- | -------------------------------- | ----------------------------- |
| Depth from a saved image             | `depth(rgb)`                            | None                             | None                          |
| Localization from an RGB-D stream    | `slam.track(rgb, depth_m, timestamp=t)` | Camera callback or replay reader | None                          |
| A path to the shelf                  | `planner.plan(grid, start, goal)`       | Application, on demand           | Route follower and controller |
| A gait proposal on a controller tick | `gait(state, velocity)`                 | Controller                       | Controller                    |
| All actions from one prediction      | `model.predict_action_chunk(inputs)`    | Caller                           | Caller, if any                |
| One VLA action on a timer            | `execution.step(state=…, images=…)`     | Application                      | Application                   |
| One VLA episode on a dedicated arm   | `loop.run(task=…, hz=…, steps=…)`       | VLA loop                         | VLA loop via the robot driver |

## SLAM needs memory, not its own clock

The same tracking call works in a ROS callback, a Zenoh peer or a loop over a recording. The application pairs the images, converts depth to metres and feeds one tracker in capture order. The tracker retains its map between calls.

```python
from physicalai.slam import RGBDSLAM

slam = RGBDSLAM(intrinsics)
for sample in recording:
    tracking = slam.track(sample.rgb, sample.depth_m, timestamp=sample.timestamp)
    if tracking.map_from_camera is not None:
        viewer.show_pose(tracking.map_from_camera)
    else:
        viewer.show_status(tracking.status)
```

Tracking and planning need different schedules. A new frame updates localization; a changed goal or blocked route can trigger planning. If tracking is lost, the application invalidates the current navigation request while continuing to feed frames for relocalization. Resetting the tracker would discard the very map it needs to recognize the room.

## A custom VLA loop can be a single callback

On the humanoid, a VLA is one source of proposals alongside balance and locomotion. The grasp controller can take a policy step without granting the policy access to hardware.

```python
from physicalai.vla import SyncExecution

execution = SyncExecution(model)

def begin_grasp(instruction):
    execution.reset(task=instruction)

def on_grasp_tick(sample):
    action = execution.step(state=sample.arm_state, images={"wrist": sample.rgb})
    controller.propose_arm(action, episode=sample.episode, tick=sample.tick)
```

The application serializes these calls, supplies valid samples for the active task and checks the proposal again before accepting it. A rejected or interrupted sequence ends the episode; the next grasp begins with `reset`. The blocking prediction runs on the grasp worker, outside the servo loop.

For a custom scheduler that wants to score several future actions at once, drop down one more level: call `model.predict_action_chunk(inputs)` directly. The scheduler then owns the entire chunk and decides which actions to use.

## How one prediction becomes several control ticks

A vision-language-action model may predict a **chunk** of actions from one observation. A robot typically consumes one action per control tick. `SyncExecution` converts between the two, holds the instruction and maintains any observation history the export requires.

For a policy that predicts three actions, the simplest synchronous design drains a chunk before requesting another:

| Tick | Input recorded | Prediction this tick | Returned | Still queued |
| ---- | -------------- | -------------------- | -------- | ------------ |
| 0    | `s0`           | `[a0, a1, a2]`       | `a0`     | `a1, a2`     |
| 1    | `s1`           | —                    | `a1`     | `a2`         |
| 2    | `s2`           | —                    | `a2`     | empty        |
| 3    | `s3`           | `[a3, a4, a5]`       | `a3`     | `a4, a5`     |

An instruction change after tick 1 starts a new episode. Clear `a2`, clear observation history and reset model state **before** predicting from the new task. A one-action policy follows the same rules and predicts on every tick.

**One queue, one owner.** Execution requests whole chunks. It must never wrap a model call that already buffers individual actions. A direct model caller and an execution must not step the same stateful model concurrently.

## A complete loop for a dedicated arm

Here the user wants to give a local arm one task. The application opens the devices, grants the loop exclusive command authority for the call and regains control on return.

```python
from physicalai.camera import UVCCamera
from physicalai.inference import InferenceModel
from physicalai.robot import connect
from physicalai.vla import SyncExecution, VLALoop

with InferenceModel("./exports/grasp") as model, UVCCamera(device="/dev/video0") as wrist:
    with connect(arm) as robot:
        loop = VLALoop(SyncExecution(model), robot=robot, cameras={"wrist": wrist})
        loop.run(task="Pick up the blue tote", hz=20, steps=100)
```

`arm` is a configured driver. This example assumes a calibrated robot and a policy trained for that camera view, state layout, command convention and rate. The step count bounds the work; completing 100 sends does not establish that the grasp succeeded.

```mermaid
sequenceDiagram
    participant App as Caller
    participant L as VLALoop
    participant R as Robot
    participant C as Camera
    participant E as SyncExecution
    participant M as InferenceModel
    App->>L: run(task, hz, steps)
    L->>E: reset(task)
    E->>M: reset()
    loop Each scheduled tick
        L->>R: get_observation()
        R-->>L: state
        L->>C: read_latest()
        C-->>L: frame
        L->>E: step(state, images)
        opt Chunk exhausted
            E->>M: predict_action_chunk(inputs)
            M-->>E: action chunk
        end
        E-->>L: one action
        L->>R: send_action(action)
    end
    L-->>App: return after final send
```

The loop is a **blocking, best-effort** Python loop. Pace ticks against a monotonic clock. A slow prediction delays dispatch; skip missed wake-ups instead of sending a burst to catch up. Use the custom path when a controller requires deadlines, synchronized samples, arbitration or additional checks before every command.

If reading, inference, validation or dispatch fails, end the call and propagate the error. Do not replay a previous command or retry a possibly completed send. In the example, unwinding `connect` invokes the driver's safe disconnect. The loop cannot decide whether a robot should home, resume, or switch tasks.

## What about asynchronous inference?

The synchronous trace establishes the reference behavior. Overlapping prediction and consumption changes several visible facts: how old an action may be, what a tick returns while no action is ready, and how an in-flight result is invalidated on reset. Real-time chunking (RTC) also needs model support for the previous chunk and inference delay.

Those are execution concerns. Keep the worker, chunk alignment and reset logic together. Before offering an asynchronous execution to the dedicated-arm loop, define its empty-queue and deadline behavior. The humanoid controller can already implement its own scheduling with the whole-chunk call.

Next: [The proposed Python imports and call contracts](03-python.md).
