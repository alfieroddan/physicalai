# Runtime graphs: standalone deployment and Studio integration

**Design draft.** Runtime runs a locally configured control loop. The host application decides when to run it and what to do with its outputs. The same loop should work in a Python script, behind a Studio button, or inside a ROS node. None of those hosts should need to discover every port in the system or subscribe to a global action topic.

| In this checkout                                                                                                      | Proposed here                                                                                          | Deferred                                                                         |
| --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| `Graph`, typed nodes, compiler, bounded `GraphExecutor.run`, `OnCaller`, `OnThread`, `InferenceModel`, device plugins | `Runtime` presets and constructor, blocking/nonblocking run lifecycle, graph YAML with named resources | Detailed S1/S2 behavior and production support for cross-process group placement |

### Implementation designs

1. [Runtime and presets: VLA and S1/S2](runtime-presets.md)
2. [CLI and graph YAML: named resources and node wiring](graph-cli.md)
3. [Studio: recording and teleop](studio-recording-teleop.md)
4. [OnProcess: group placement and cross-process data transfer](graph-on-process.md)
5. [Monitoring and interrupting graphs: ROS and Studio integration](graph-monitoring-ros.md)

**Why another interface?** Today [`RobotRuntime`](../src/physicalai/runtime/core.py) owns the control loop and [`PolicySource`](../src/physicalai/runtime/action_sources/policy.py) assembles observations and coordinates inference and queued actions. For one robot and one model that is convenient. To change only the capture schedule or insert a second model, the structure of the work should be expressible without writing a different control loop. The new interface uses the same device and inference building blocks; it does not require migrating existing `RobotRuntime` deployments. Globally discoverable topics, nested executors and rewiring a live graph are outside this design.

## The five classes

```mermaid
classDiagram
    Runtime --> Graph : configures a default graph
    Runtime --> GraphExecutor : delegates run and start
    Graph --> Node : connects ports and groups ticks
    Graph --> ExecutionPlan : compiles
    GraphExecutor --> ExecutionPlan : executes
    Node <|-- SyncExecutionNode
    SyncExecutionNode --> InferenceModel : requests a prediction
```

| Class            | Responsibility                                                                                                      | Example                                                                                                  |
| ---------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `Runtime`        | Runs the supplied graph. Construct it with `Runtime(graph=graph)` or let a preset fill in a particular graph shape. | A script calls `runtime.run()`; Studio calls `runtime.start()` and gets a handle.                        |
| `Graph`          | Describe the nodes, connections, rates and ordering. Building it does not open devices.                             | Put state → policy → send in one 30 Hz group.                                                            |
| `Node`           | Perform one scheduled operation with named inputs and outputs. Manage only resources this node acquires.            | Read a frame, estimate depth, or submit a follower target.                                               |
| `GraphExecutor`  | Run the compiled schedule, manage node setup and cleanup, report failures and timing.                               | `run()` blocks; proposed `start()` returns a run handle.                                                 |
| `InferenceModel` | Turn model inputs into predictions using the configured backend.                                                    | Predict an action chunk; the execution node chooses which tick requests it and when to emit each action. |

**API decision:** presets return a configured `Runtime`. `Runtime.vla(...).run()` and `Runtime(graph=graph).run()` delegate to the same executor. Documented preset node and port names are stable and local to the graph; discover them through `runtime.graph.nodes` and `node.ports`. S1/S2 can fill a planner → policy shape; navigation is a candidate, not an additional execution mechanism.

## A VLA, from user code to one tick

```python
# Proposed API
runtime = Runtime.vla(robot=follower, cameras={"wrist": wrist, "front": front}, model=model, fps=30)
runtime.run(task="Pick up the cup")
```

`model` is an `InferenceModel` instance; camera keys are policy input names. The optional `fps` sets the control group's `rate_hz` (default 30), independently of the camera hardware rate. Execution defaults to synchronous. Underneath, the preset wires the cameras and measured follower state to an execution node, then connects its next action to the follower sink. `run()` delegates to an executor and blocks through cleanup. A script can let the device nodes open and close its plugins.

`task` is optional and applies to this run. An execution setting incompatible with the model raises, including an RTC-only model with the default sync setting. One prediction can supply several control ticks. `fps=30` does not request 30 predictions per second.

```mermaid
flowchart LR
    W[camera_wrist.frame] -->|Frame| P[policy]
    F[camera_front.frame] -->|Frame| P
    S[state.observation] -->|RobotObservation| P
    P -->|policy.action: next target| A[send.action]
    P -->|predict when needed| M[InferenceModel]
    M -->|chunk| P
```

The model call and return above happen _inside_ the execution node. They are not a cycle in the graph.

The preset takes a model, a robot, named cameras and settings. If Studio, ROS or a simulator needs its own observation source or command sink nodes, that is a **custom graph**: connect those nodes to a Runtime policy execution node, then use `Runtime(graph=graph)`. The application owns the wiring while the execution node still handles prediction and buffering. A `SharedCamera` subscriber is a camera plugin, so it can also be used directly in the preset.

```text
Tick start     Values available                  Execution node                    Follower sink
 0.0 ms        wrist W7, front F4, state S0       predict chunk [a0, a1]            send a0
33.3 ms        wrist W8, front F5, state S1       take a1 from the existing chunk   send a1
```

**Deterministic ordering, not a deadline guarantee.** In one group, a consumer uses its producers' outputs for that tick; no policy output means no command on that tick. A synchronous prediction that takes 50 ms cannot meet a 33.3 ms period. Missed periods are not replayed. To capture at 60 Hz while controlling at 30 Hz, give capture an independent schedule and thread; control samples the latest published frame, which can repeat or be stale. Use capture timestamps if age matters. To add depth, insert `RGB → depth model → policy input` before compiling. Neither change requires another executor or changes to the robot driver.

| Choice                      | What the consumer can rely on                                                                                                                                                                                                                                     |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One control group           | Dependencies are evaluated in order. With no new `policy.action`, an in-group command sink skips that tick. Grouping reads does not synchronize physical exposures.                                                                                               |
| Independent camera schedule | At group entry control samples the latest published value. If a newer exposure hasn't been published yet, control sees the previous frame. There is no implicit expiry or queue. Compare ages and inter-camera skew on a common clock if the model requires them. |
| `OnCaller` / `OnThread`     | Placement chooses where the group runs, not how fresh its inputs must be. Thread edges hand off references; consumers retaining mutable image buffers must arrange ownership or copy.                                                                             |

See the [two-camera timeline](api.md#5-scheduling-which-observation-did-this-action-use) for concrete capture, publication and send times.

### From the preset to a custom graph

If the user only wants 20 Hz instead of 30 Hz, pass `fps=20` to the preset. If they want a depth model between the front camera and the policy, start a fresh graph. The docs should show the preset's complete wiring as YAML alongside the equivalent Python builder from Runtime source. In the YAML copy, leave the wrist, state and follower paths alone; change `front → policy` to `front → depth → policy`. Run the resulting file through the CLI. A Python host can build the same flat graph and pass it to `Runtime(graph=graph)`. The CLI graph loader is proposed; it should use the same graph validation and scheduler as Python.

**Python today:** [`vla.py`](vla.py) is the complete reference builder for the synchronous shape. It allocates one `RobotResource` shared by the read and send nodes and creates a named input per camera. With configured devices and a compatible model, use today's bounded executor:

```python
from physicalai.graph import GraphExecutor
from vla import vla_graph

graph = vla_graph(follower, {"wrist": wrist, "front": front}, model, task="Pick up the cup")
with GraphExecutor(graph.compile()) as executor:
    executor.run(duration_s=10, trace=True)
executor.export_trace("vla-trace.json")
```

**Equivalent YAML:** the [complete two-camera graph document](graph-cli.md#complete-two-camera-example) uses the existing `class_path` / `init_args` syntax. Declare `robot` once under top-level `resources:` as a `RobotResource`; both nodes use `robot: {ref: robot}`. This binds one object by identity before graph setup. The proposed loader and the Python builder produce the same typed edges and control group; neither reinterprets an existing `RobotRuntime` deployment recipe.

## Running and observing an application graph

| Proposed call                                | Contract                                                                                                                                                |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `runtime.run(...)` / `executor.run(...)`     | Block until completion and cleanup. An optional duration bounds the run; failures reach the caller.                                                     |
| `runtime.start(...)` / `executor.start(...)` | Immediately return a handle belonging to this run. On the facade, `task` supplies the VLA instruction; the executor schedules already-configured nodes. |
| `await handle.ready()`                       | Setup succeeded or raises a startup error. Does not promise a frame, a prediction or motion.                                                            |
| `handle.stop()`                              | Idempotent cooperative request, valid during setup. Does not wait, kill native inference or retract a driver command.                                   |
| `await handle.wait()`                        | Wait through node and worker cleanup; surface startup, execution or cleanup failures. A stale handle cannot stop a later run.                           |

```python
# Proposed direct executor API for a host that already built its graph.
executor = GraphExecutor(graph)
handle = executor.start(trace=True)
await handle.ready()
# A separate UI handler calls handle.stop(); this task also notices spontaneous failure.
await handle.wait()
print(handle.stats["policy"].missed_periods)
handle.export_trace("control.json")
```

Compile without opening devices. Set up nodes on their assigned threads, then start ticking only if all succeed. If setup fails, the failing node rolls back its partial acquisition; the executor tears down nodes that finished setup. A tick failure stops the run and is reported with the node name. With blocking execution the caller drives the default schedule; with `start()` a run thread drives it so the host event loop remains responsive. Each policy run begins with fresh history and an empty action queue; sharing a loaded model does not authorize concurrent use by two runs.

Timing and values answer different questions. A trace shows _when_ `policy` ran; a prewired tap of `policy.action` shows _what it requested_. To see where the follower moved, tap `state.observation`. A monitor may publish its latest sample to a UI without exposing every edge as a persistent stream.

## Studio: share observations, arbitrate commands

**Today:** the environment connects a leader driver, camera workers using `SharedCamera`, and a follower `RobotWorker`. A teleop control thread maps leader readings to targets and due times. During deployment `ModelControl` instead uses `PolicySource` to obtain targets. The follower worker interpolates and calls the driver. UI preview and the dataset worker sample the store independently. When switching controls Studio discards an open episode, joins the old control, and holds at measured position. This is the live application path; `RobotRuntime` also appears in exported deployment configurations.

**Proposed:** keep three lifetimes separate. A pane is a view onto this state, not the owner of another executor:

```text
Environment  open ───── camera and measured-state feeds; preview stays live ───── close
Control      hold |──── human teleop ────| hold |──── policy ────| hold |── teleop ──|
Episodes                [save] [discard]                               [if requested]
```

| Pane        | What Studio owns                                                 | Where a graph helps                                                                                                                                 |
| ----------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Environment | Device selection, connection lifetime and preview.               | No graph is needed to configure a device. Preview can sample a live feed before a control run exists.                                               |
| Recording   | Dataset, task, episode boundaries, save/discard and errors.      | Tap the mapped leader target and pair it with measured follower state and named RGB samples in the control group. An idle tap need not copy images. |
| Deployment  | Select model, request takeover, display confirmed control state. | Run a policy shape or a teleop shape. Only the selected source may command the follower.                                                            |

### Environment: one owner per device

Standalone device nodes connect and disconnect the plugins they own. In Studio, stopping a run releases its subscriptions and command authority; the environment still owns the open devices. For example, `CameraNode("wrist", SharedCamera.from_publisher(service_name))` attaches to the publisher Studio keeps alive for preview. Only the publisher reads hardware. A node sampling an in-process feed works too. ROS can supply a source node that reads its message cache and a sink that submits targets to its controller. None requires moving the graph into another process.

### Recording: pair the human target with observations

```text
leader joints → map to follower target ─┬→ follower sink → driver command
                                        └→ episode tap ← measured follower state + named RGB frames
                                                 └→ Studio dataset writer (only while recording)
```

Install the tap before compile; Record opens an episode, Save or Discard closes it at a tick boundary. None changes who commands the robot or restarts startup grace. Studio chooses the dataset sampling policy. For a deliberately paired demonstration row, collect `action` from the leader-derived target, `observation.state` from the follower, `observation.images.<name>` from each camera and `task` from the episode. A tick pairs reads; it does not synchronize exposures. Independent latest-value preview is fine for display but cannot reconstruct those rows later.

Keep camera availability a prerequisite of the recorder, not of leader control. When using independent feeds, sample them inside the group for the tap so an empty external input cannot stall the entire teleop group. For slow storage, hand complete rows with owned image data to a bounded writer in order. Save stops admission, drains and persists; Discard excludes pending rows from subsequent episodes. Studio reports overflow or write failure as an episode failure, rather than silently saving partial data. Episode commands still take effect if a row is missing. See the working [teleop](teleop.py) and [recording](record.py) examples; the latter records an entire bounded run inline. Policy rollouts and DAgger intervention labels are outside this recording design.

### Deployment: hand off the follower, keep preview

**Takeover decision: orderly handoff.** Studio shows _Taking over_ while it stops the policy run. An in-flight prediction may delay the transfer; preview stays live. Teleop starts on the same connected devices only after policy cleanup and follower hold are confirmed. This needs no live source selector.

```python
# Proposed Runtime API; follower_owner is an application adapter.
policy = policy_runtime.start(task="Pick up the cup")
await policy.ready()
# Later, in the Take Over handler:
policy.stop()
await policy.wait()           # Run cleanup complete; no policy worker can issue another target.
await follower_owner.hold()   # Clear downstream interpolation and confirm hold.
teleop = teleop_runtime.start()
await teleop.ready()          # Only now report that teleop is ready.
```

Studio serializes transitions for each follower and retires the old command authority. At driver dispatch the follower owner checks which run produced a target, including queued interpolation. Run cleanup accounts for work inside the graph; confirmed hold accounts for targets already accepted downstream. If shutdown or hold fails, do not start a second commanding run. If teleop setup fails, stay in hold. Starting an episode after takeover remains a separate operator decision.

### Future placement

`OnProcess` would place a whole group in a child, with an explicit representation, transport and buffer lifetime for each crossing edge. For example, keep RGB capture and depth inference together and publish only depth to control. A Python object reference or connected device cannot just be sent to another process. Process supervision would need readiness, failure propagation and joining; killing the process does not confirm follower hold or dataset persistence. Existing `SharedCamera` IPC is a device integration, not an implementation of graph process placement.

## Senior developer review

- **Keep the graph.** Changing capture rate is a scheduling change; adding depth is a wiring change. Those are strong reasons for a graph independently of Studio. Keep episode management and device discovery outside the executor.
- **Make device ownership the first integration test.** Preview → policy → hold → teleop should open the physical camera once. The existing camera subscriber supports this pattern. Today's `RobotResource` expects a disconnected driver; the follower integration needs an owner that outlives both runs and enforces exclusive commands.
- **Test the handoff promise.** Stall inference with a target already queued for interpolation, then request takeover. Verify that no policy target is dispatched after hold and that teleop is never reported ready before setup succeeds. `stop()` returning is evidence of neither.
- **Test the data boundary separately.** Use distinct leader and measured follower positions, two named cameras and a slow writer. Verify saved actions match the selected human targets and slow persistence cannot silently lose rows. Do not infer this from preview looking smooth.
- **Keep the status of the API visible.** Today's `GraphExecutor(graph.compile())` runs for a bounded duration inside a context. The `Runtime` facade, nonblocking handles and process placement described above are design work, not existing methods. See [the API sketch](api.md) for the current runnable entry points.

### Implementation order and acceptance criteria

| Deliverable                          | Accept when                                                                                                                                                                                                                                                                                     |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python preset and custom constructor | A one- and two-camera preset compile to the documented ports and one control group. A custom graph containing an extra transform uses the same executor. Incompatible sync/RTC fails before motion.                                                                                             |
| Executor lifecycle                   | Partial setup, Stop during startup, repeated Stop, tick failure and cleanup failure are observable without leaking workers. `run()` and `start()` give equivalent outputs with deterministic fake inputs. A second policy run sees no buffered actions or history from the first.               |
| Studio integration                   | Preview survives a stopped run; record/save/discard do not change the command source. Under delayed inference, command logs show one owner and a confirmed hold before teleop. Test missing camera input and a full writer queue independently of motion.                                       |
| Graph YAML and CLI                   | Compile the documented YAML and Python example with fake resources. Compare nodes, typed edges, group membership and rates; verify `resources.robot` binds one follower connection. Invalid topology fails without opening hardware. Existing `physicalai run` configurations remain supported. |

The remaining design questions include the S1/S2 planner contract, what the VLA preset does with over-age observations, and which workloads justify group-level IPC. None is required to exercise the flat Python graph and its sampling semantics today.
