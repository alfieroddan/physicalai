# VLARuntime: the single-policy robot preset

`VLARuntime` is the design name for the preset. It takes the inference model and execution strategy directly. The standalone preset owns capture: it takes ordinary named cameras and creates one `CameraNode` per camera. A host that owns capture can supply frames through its own graph.

```python
class VLARuntime(GraphRuntime):
    def __init__(self, *, robot: Robot, model: InferenceModel, fps: float,
                 execution: ExecutionStrategy | None = None,
                 cameras: Mapping[str, Camera] | None = None,
                 interpolator: ActionInterpolator | None = None) -> None:
        ...  # Build the preset graph and pass it to GraphRuntime.

    def run(self, *, task: str | None = None, duration_s: float | None = None) -> int: ...
    def start(self, *, task: str | None = None, duration_s: float | None = None) -> RunHandle: ...
```

Omitting `execution` selects `SyncExecutionNode`. Callers opt into `AsyncExecutionNode` or `RTCExecutionNode` through the execution strategy. If the model does not support the selected mode, fail during setup before sending a command. Each execution node emits action targets; one prediction can supply several targets.

`task` belongs to one run. Pass it to `run()` or `start()` so the execution node receives the instruction before its first prediction. Omitting it starts an episode without an instruction from the caller; it does not reuse the previous run's task. The VLA preset has no callbacks argument.

```python
with runtime:
    runtime.run(task="Pick up the cup", duration_s=10)
    runtime.run(task="Put the cup down", duration_s=10)
```

```text
named CameraNodes ───┐
                     ├─ execution node ─ [ActionInterpolationNode] ─ RobotActionNode
RobotObservationNode ┘
```

## Tick rates

Without an interpolator, all nodes tick at `fps` and execution feeds the command node directly. With interpolation, cameras and execution still tick at `fps`; robot observation, interpolation and command delivery tick at `fps × multiplier`. Observation and action share one robot resource. As in `RobotRuntime`, the first target is sent directly, overdue substeps are skipped, and the multiplier is an integer of at least one.

`run()` returns the completed tick count for the robot control group from the [graph's run statistics](graph-runtime.md#run-statistics). `start()` delivers the same result through its handle on completion. When interpolation is enabled, count ticks at the command rate, not the policy rate. A tick that finishes without a command still counts; a prediction that provides several actions does not itself count as a tick.

## Empty action queue

If the execution node has no queued action for this tick, it publishes nothing. This applies both before the first prediction and when the queue later runs dry. Observation and camera nodes continue ticking, and an in-flight prediction can refill the queue. Once an execution tick produces no action, neither the interpolator nor the command node may send a retained target or remaining substep from the old action. Repeating a relative command would apply its displacement twice. Command delivery resumes only on a newly produced action, even if its numeric value equals the previous one.

## Read failures

The preset selects the following behavior. Each node owns its last good reading and tracks elapsed time since its own last successful read. A success resets only that node's failure window.

| Node                   | Attempts per tick                                                                 | When all attempts fail                                                                                                                                  |
| ---------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CameraNode`           | One `read_latest()`; handle `CaptureError`.                                       | Reuse that camera's last good frame if its last successful read was less than three seconds ago. Otherwise fail the run with the camera name and cause. |
| `RobotObservationNode` | Up to three attempts total for `ConnectionError` or `OSError`, spaced 1 ms apart. | Reuse the last good robot observation under the same three-second limit. Otherwise fail the run with the observation error.                             |

With no previous good reading, fail immediately after the allowed attempts. At exactly three seconds, fallback expires. A successful camera read returning the same frame is still a success: a slower camera can legitimately repeat a frame. These rules bound **read failures**, not frame age.

## Command failures

`RobotActionNode` uses the driver's `send_action` contract. A normal return needs no separate acknowledgement from the robot. The node records send failures locally; the executor does not log individual sends.

For transient send failures the driver treats as retryable, retry once after 1 ms. If both attempts fail, skip the command; the next tick handles its own command. A successful send resets the node's failure window; three seconds of persistent failures end the run. Handling ambiguous delivery is deferred until a driver needs it.

## Startup failure

No control tick runs until setup succeeds. If setup fails, the failing node cleans up its partial setup, then the preset or executor tears down completed setup in reverse order. Release only resources acquired by the failed operation. For example, if the front camera fails while opening a device session, close the already-opened wrist camera and robot before reporting the front-camera error. If a run fails to start inside an already-open session, tear down run-local resources and leave the session's devices open.

## Stopping a run

`with runtime:` opens a device session without starting a run. Both blocking `run()` and nonblocking `start()` reuse that session; finishing a run leaves the robot and cameras open for the next episode. Exiting the context stops and waits for any active run before closing the devices.

Outside a context, the run owns the devices it opens. Blocking `run()` releases them before returning or raising. A run launched by `start()` releases them on completion even if the caller retains its handle; `handle.wait()` confirms cleanup is complete. These device rules belong to the preset, not to `BaseRuntime`.

An in-flight driver call may finish. On shutdown the execution node discards queued actions rather than sending them. The next run starts with an empty action queue; a prediction that finishes late for the previous run must not supply targets to the new one.

Restarting the same preset begins a fresh episode without reloading model weights. Clear the execution node's observation history, the interpolator's previous target, and each input node's cached reading and failure window. The first target must come from observations made during the new run.

Stopping `VLARuntime` does not command a return to the starting pose. That option belongs to the legacy `RobotRuntime` shutdown contract; it is not part of the shared runtime lifecycle or the VLA preset.

## Worked example: follow one action chunk through an episode

Configure a fake robot, one wrist camera, async execution and `fps=30`, without interpolation. Script the model worker to finish its first prediction between ticks 1 and 2. Its chunk contains two distinct relative actions, each `+1 cm`. Delay the next prediction until after tick 4. The test clock advances four control ticks:

| Tick | Observation and camera | Execution output         | Driver call |
| ---- | ---------------------- | ------------------------ | ----------- |
| 1    | Read state and frame   | First prediction pending | None        |
| 2    | Read state and frame   | Pop first `+1 cm`        | Send once   |
| 3    | Read state and frame   | Pop second `+1 cm`       | Send once   |
| 4    | Read state and frame   | Queue empty              | None        |

Stop here. The expected result is **four completed control ticks and two sends**. Each new relative action must reach the driver even if its value equals the previous one. If the pending prediction finishes during cleanup, none of its actions may appear in the next episode.

**Interpolation variant:** use absolute targets and a 2× linear interpolator. With all deadlines met, the first target `0` is sent directly. When a later policy tick supplies `10`, the two due substeps from `0` to `10` send `5`, then `10`. If the next policy tick has no target, its command tick and the intervening 60 Hz tick send nothing. A retained `10` must not start another segment. The control counter still advances at the command group's rate.

**Failure variant:** let the last successful wrist read occur at time `t`. At `t + 2.9 s`, a `CaptureError` can reuse that reading. At `t + 3 s`, another error fails the run, even if the robot observation succeeded on both ticks. The failing tick is not completed. Inside `with runtime:`, run-local work is torn down but the devices remain open until context exit.
