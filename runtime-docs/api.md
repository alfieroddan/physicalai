# Runtime API sketch: build a graph, run it, observe it

For the full proposal, including equivalent Python/YAML wiring, Studio ownership and acceptance criteria, see [Runtime graphs: standalone deployment and Studio integration](runtime-graph.md).

Use a graph for **work that repeats on a schedule**. A VLA graph reads observations, calls a policy when it needs another chunk, and sends the next action. A teleop graph can pair the human's target with the observations for that tick. Adding a camera to an environment, showing its preview, choosing a dataset, and saving an episode can all be ordinary application code.

## 1. Run a preset (proposed API)

```python
runtime = Runtime.vla(
    robot=follower,
    cameras={"wrist": wrist_camera, "front": front_camera},
    model=InferenceModel("./exports/pick-cup"),
    fps=30,  # Optional: target control ticks per second.
)
runtime.run(task="Pick up the cup")  # Blocks until stopped, e.g. by Ctrl+C.
```

A **preset is a graph shape with the nodes filled in**. `Runtime.vla(...)` returns a configured `Runtime`. Its `runtime.graph` is an ordinary `Graph` you can inspect before execution. Construction neither opens devices nor starts inference. Key the cameras by the policy's input names. The optional `task` supplies the instruction for this run. Presets default to `fps=30` and synchronous execution; both can be overridden. An RTC-only policy with sync execution raises, including when sync was the default.

`fps` sets the control group's `rate_hz`. At `fps=30`, the group aims to select and send an action every 33.3 ms. It can use a buffered action instead of calling the model. The camera's hardware frame rate is configured on the camera itself.

```mermaid
flowchart LR
    cameras[Named camera nodes] -->|frames| step[Execution node]
    state[Follower observation] -->|measured state| step
    step -->|observation when buffer needs refilling| model[InferenceModel]
    model -->|chunk| step
    step -->|next action| send[Follower command]
```

`Runtime.s1s2(robot=..., cameras=..., model=..., planner=...)` would build a different shape: provisionally S2 supplies text and S1 acts on it. Planner timing and task-change behavior are deferred. For a custom application, construct `Graph()` directly. For example, connect an RGB source to a depth model and feed its depth output to the policy. There is one flat graph and the same executor in all three cases.

For new wiring, start a **fresh graph** from the documented preset example. The design calls for two equivalent references: the full YAML graph in the docs and the Python graph builder in Runtime source, linked from the docs. Copy the YAML, change the nodes, connections or groups, then run that file with the CLI (proposed: `physicalai run --config my-graph.yaml`). In Python, build the graph and call `Runtime(graph=graph).run()`. Neither path requires constructing `Runtime.vla(...)` first. Both use `GraphExecutor`, which compiles the graph before setup. Graph YAML support, the facade and the run handle below are proposals. [Working examples with today's API](#6-working-examples-today) are separate.

The VLA preset takes a model, a robot, named camera plugins and settings such as `fps` and `execution`. It chooses and wires the nodes. `SharedCamera` fits because it implements the camera interface. If the application supplies its own graph nodes to read measured state, publish frames or dispatch targets, build a **custom graph** and pass it to `Runtime(graph=graph)`. The graph can reuse the preset's execution node type without reimplementing model inference or action buffering.

In graph YAML, use the existing `class_path` and `init_args` syntax for built-in or application-defined nodes. Refer to node instance and port names for edges. Use top-level `resources:` for shared objects: `resources.robot` is a `RobotResource` passed to both follower nodes as `{ref: robot}`. See the [complete CLI recipe](graph-cli.md#complete-two-camera-example).

## 2. Run and observe an application graph (proposed API)

A script can block in `runtime.run(task="Pick up the cup")`. Studio can start the same run without blocking its request handler:

```python
# On Start:
handle = runtime.start(task="Pick up the cup", trace=True)  # Returns immediately.
await handle.ready()                 # Setup succeeded; not a promise of a first frame.

# On Stop, including while another task is awaiting ready():
handle.stop()                        # Requests stop; safe to repeat.
await handle.wait()                  # Cleanup finished, or the run's failure is raised.
```

**Under the hood:** `Runtime` supplies the run's instruction to the policy node and delegates blocking execution to `executor.run()` or nonblocking execution to `executor.start()`. Both forms are also public on the executor. For an already configured graph, the direct nonblocking call is `GraphExecutor(graph).start(trace=True)`. It returns the same kind of handle.

Studio keeps the handle and watches `wait()` even if nobody clicks Stop, so a failed run updates the UI. A delayed click for an old handle cannot stop its replacement. Start creates fresh node execution state for a policy run (history, queued actions, pending results). Setup, ticks and cleanup of a node stay on its assigned thread. With `start()`, the executor drives the default schedule on a run thread; the web request thread returns immediately. With `run()`, the caller drives it.

There are two different things to observe:

- **Timing:** after `wait()`, inspect `handle.stats["policy"].missed_periods` or call `handle.export_trace("control.json")` for a traced run. The handle describes that run even after another starts.
- **Values:** presets give documented nodes and ports stable names. Inspect `runtime.graph.nodes` and each `node.ports` to find them. For example, given a VLA output named `policy.action` and a monitor already added to the graph, wire it **before starting**:

```python
graph = runtime.graph
nodes = {node.name: node for node in graph.nodes}
graph.connect(nodes["policy"].output("action"), monitor.input("action"))
```

The monitor sees the requested target. The measured position comes from the observation node. A slow display should sample latest values; a reliable writer needs a different handoff.

By default a node failure stops the run. On partial setup failure, the failing node rolls back what it acquired and the executor cleans up nodes that finished setup. Stop is cooperative: it can prevent another tick but cannot interrupt an in-flight native call or retract a command already sent.

## 3. Studio: choose the action source; separately choose whether to record

### How it works today

The Environment pane's backend claims devices and connects a leader driver, a follower `RobotWorker`, and camera workers using `SharedCamera`. The WebSocket preview samples the store. For human demonstrations, `TeleopControl` reads the leader and publishes a target and due time. For deployment, `ModelControl` uses `PolicySource` with a separately loaded model to publish targets. The follower worker interpolates and calls the driver. This live path is distinct from `RobotRuntime`, which also appears in exported deployment configurations.

The dataset worker samples the latest frames, measured state and target at the dataset FPS. Switching controls discards an open episode, joins the old control and holds at measured position before starting the new control. Those are useful behaviors to compare against; the store and worker layout are not prerequisites for the design below.

### Proposed ownership: who closes what?

```text
Environment open ────────────────────────────────────────────────────────── close
Camera capture + measured follower state → preview throughout, including in hold
Follower control:   hold |──── teleop run ────────────| hold |── VLA run ──| hold
Dataset:                       [episode 1] [episode 2]
```

**Whoever opens a resource closes it.** In a standalone run, device nodes may own the plugins: setup connects, cleanup disconnects. In Studio, the environment owns long-lived device connections. A run owns its subscriptions and its right to command, never the environment's open driver. `handle.stop()` therefore stops control without turning off preview. No executor or empty graph needs to run while the operator configures the environment.

| Pane        | Ordinary Studio code                                        | Scheduled graph work                                                            |
| ----------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Environment | Add/remove devices, check compatibility, show preview.      | None required. Enabling live teleop starts leader → target → follower.          |
| Recording   | Choose dataset/task, open an episode, save or discard.      | Reuse that teleop run; sample its target and observations in one control group. |
| Deployment  | Select model and instruction, start/stop, request takeover. | Run the selected policy shape. After handoff, run the teleop shape.             |

**Camera example:** `SharedCamera` is already a `Camera`. If Studio keeps a publisher alive for preview, a graph can attach to it using today's node API:

```python
from physicalai.capture.transport import SharedCamera
from physicalai.graph.nodes import CameraNode

# service_name identifies the existing publisher; pass a new, disconnected subscriber.
wrist = CameraNode("wrist", SharedCamera.from_publisher(service_name))
```

The node connects and disconnects **its subscriber**. The publisher alone owns the hardware; Studio keeps its own subscription alive across runs. Don't also open the physical camera directly. If Studio already exposes an in-process feed of `Frame` values, a node can sample that instead. Either way, use one device reader and fan its values out. `SharedCamera`'s existing external publisher does not require the graph executor to support process placement.

**Follower example:** today's `RobotResource` expects to acquire a disconnected driver on its owning thread. It cannot simply wrap Studio's already-open follower. The Studio graph needs a source that reads the environment's measured state and a sink that submits targets to its follower owner. That owner implements hold, startup grace and any required interpolation, and serializes actual driver access. The graph does not need to know whether the owner is a Python object or a worker behind an explicit command channel.

### Recording: tap the action; don't switch it

```text
leader state → map joints → target ─┬→ follower sink
                                    └→ episode tap ← measured follower state + named RGB
                                               │ only while an episode is open
                                               ▼
                                        Studio dataset writer
```

Use the same teleop wiring in Environment and Recording. Install the tap when building Studio's teleop graph; while idle it needs no open dataset. The Record button gives it an episode and task. Apply Start/Save/Discard at a tick boundary, even if a camera has no frame that tick. None restarts teleop or re-applies initial-pose grace. Record is available only for human teleop here; a policy rollout or DAgger intervention would need its own label semantics.

At the dataset rate, assemble a complete row **in the control group**: `observation.state` is measured follower state, `observation.images.<name>` is the selected RGB sample, and `action` is the leader-derived target, not the interpolated command. The simple case runs control at dataset FPS; for a lower recording rate, select whole control ticks. If inputs come from persistent feeds, the tick pairs the values it sampled; the devices may have acquired them at different times.

Keep camera availability a prerequisite of the tap, not of teleop motion. For example, an in-group feed-sampling node can publish nothing when its camera is missing; the recorder then skips while the leader-to-follower path can run. Studio chooses when a missing or stale frame invalidates the episode. For asynchronous persistence, copy accepted rows into a bounded FIFO. Save closes admission, drains accepted rows, and acknowledges persistence; Discard excludes the pending rows for that episode. A full buffer or failed write is an episode error, not permission to silently drop rows. The writer and these commands belong to Studio.

### Deployment: switch the run that may command

```python
# Proposed Studio takeover handler; environment and preview stay open.
policy_run.stop()
await policy_run.wait()
await follower_owner.hold()  # Studio adapter: clear pending targets; confirm hold.
teleop_run = teleop_runtime.start()
await teleop_run.ready()
```

Studio serializes source changes and permits only one active command producer. The follower owner accepts targets only for the current run and checks ownership at driver dispatch. On stop, retire the old right to command, including queued interpolation; a late result cannot move the follower after handoff. If shutdown or hold fails, report it and do not start a replacement. If teleop setup fails, stay in hold. Stop must be available during startup. This sequence gives an orderly handoff, not a hard takeover latency bound.

## 4. What can Studio intercept?

| Need                                  | Use                                                                                 | Example                                                                       |
| ------------------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Observe a value                       | Fan out a named output before compile.                                              | Send the target to both the follower and a monitor.                           |
| Transform a value                     | Put a node on the path before the consumer.                                         | Map leader joints into follower order before sending or recording the target. |
| Change an application's behavior live | Give the owning node or service an explicit command, applied at a defined boundary. | Start an episode on the next tick without rewiring any ports.                 |
| Replace who drives                    | Stop and join one run, then start the next.                                         | Policy → teleop, with the follower held between runs.                         |

A process is an **isolation boundary**, not an interception API. Another process can observe only what the owner publishes and change only what its command interface accepts. Shared camera frames are a good example of an explicit read interface; they say nothing about who can command the follower. Killing a process doesn't drain a dataset writer or acknowledge hold. Start in one application process; use an external device service when its lifetime or isolation is useful.

## 5. Scheduling: which observation did this action use?

`Graph` contains nodes, typed ports, groups and rates. `compile()` checks connections, call signatures, rates and cycles before opening devices. A group runs its nodes in dependency order at one target rate. Inputs from other schedules are sampled at group entry; in-group consumers require outputs produced on this tick. Put action selection and send in the same group so a missing action means **no new command**. A latest-value edge across schedules can replay an older action. Missed periods are not replayed.

```mermaid
classDiagram
    Graph --> Node : wires and groups
    Graph --> ExecutionPlan : compiles
    GraphExecutor --> ExecutionPlan : drives
    Node <|-- CameraNode
    Node <|-- SyncExecutionNode
    SyncExecutionNode --> InferenceModel : requests chunks
```

**Two cameras, one 30 Hz synchronous policy.** Both layouts wire wrist, front and measured state into the execution node. When it needs another chunk, the node gives those inputs and the task to `InferenceModel`. Only the next action goes to the follower. Times below are milliseconds on a common clock; `@` marks acquisition time.

```text
A. One group: wrist + front + state → policy → send
Tick     Wrist     Front     State    Policy                        Send
 0.0     W7 @ -2   F4 @ -7   S0 @ 2    4 ms: predict [a0, a1]       16 ms: a0
33.3     W8 @ 31   F5 @ 27   S1 @ 35  37 ms: pop buffered a1       38 ms: a1
```

At prediction time the front frame is already 11 ms old and the exposures are 5 ms apart. Current-tick reads do not guarantee simultaneous exposures or a new frame. The second action still derives from the first prediction.

```text
B. Front camera on an independent 15 Hz thread; other nodes in the 30 Hz group
Time      Front camera                    Control group
  0.0                                     No front input yet → skip
 30.0     Capture F4
 33.3                                     Still empty → skip
 35.0     Publish F4
 66.7                                     Snapshot F4 → wrist + state → policy → send
 97.0     Capture F5
100.0                                     Snapshot F4 again: already 70 ms old
102.0     Publish F5
133.3                                     Snapshot F5 → wrist + state → policy → send
```

Choose A when work fits the 33.3 ms budget. Choose B when camera reads should progress independently and the policy tolerates reuse. A latest-value slot does not expire. If age or inter-camera skew matters, check acquisition timestamps on comparable clocks and decide whether to reuse the frame, skip the action, or stop. A frame sequence detects repeats on one camera, not alignment between cameras.

Today `OnCaller` and `OnThread` place work in one process. Thread edges hand off Python references, not image copies. A proposed `OnProcess` would place a **whole group**, with explicit transport and buffer ownership for each crossing edge. For example, keep camera and depth inference together and publish only depth to control. See [graph execution and placement](../docs/explanation/graph.md) for the current rules.

## 6. Working examples today

The proposed preset API and nonblocking handle are not implemented. Today's entry point takes a compiled plan, sets up nodes in a context and runs for a bounded duration. These examples use disconnected device plugins and the current node hooks.

**Teleop:** [`teleop.py`](teleop.py) checks matching joints, exposes the mapped target and gives the follower time to approach the initial pose.

```python
from physicalai.graph import GraphExecutor
from teleop import teleop_graph

with GraphExecutor(teleop_graph(leader, follower).compile()) as executor:
    executor.run(duration_s=10, trace=True)
executor.export_trace("teleop-trace.json")
```

**One human demonstration:** [`record.py`](record.py) reuses the teleop wiring, pairs observations with the target, and writes every tick inline for the duration of this example. Unlike the proposed Studio tap, it records the entire run. Camera names and image sizes must match the devices.

```python
from pathlib import Path
from physicalai.graph import GraphExecutor
from record import create_dataset, recording_graph

cameras = {"wrist": wrist_camera, "front": front_camera}
shapes = {"wrist": (480, 640, 3), "front": (720, 1280, 3)}
dataset = create_dataset(Path("datasets/pick-cup"), follower.joint_names, shapes, fps=30)
try:
    graph = recording_graph(leader, follower, cameras, task="Pick up the cup", dataset=dataset)
    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=10)
    dataset.save_episode()
except BaseException:
    dataset.clear_episode_buffer()
    raise
finally:
    dataset.finalize()
```
