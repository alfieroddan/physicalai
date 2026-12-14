# Runtime: VLA and S1/S2 presets

**Proposed interface, one process.** A user supplies devices, models and settings. A preset fills a particular flat graph; a `Runtime` runs it. An application with different wiring supplies `Runtime(graph=graph)`. The executor and the nodes are the same in both cases. Today's working baseline is the [synchronous graph builder](vla.py) and the [bounded executor](../src/physicalai/graph/executor.py).

## Components (C4)

```mermaid
C4Component
    Container_Boundary(app, "Python application process") {
        Component(facade, "Runtime", "Python API", "Builds a preset or accepts a graph")
        Component(graph, "Graph", "Python", "Named nodes, ports, groups and rates")
        Component(exec, "GraphExecutor", "Python", "Compiles for execution and drives node lifetimes")
        Component(step, "Execution node", "Node", "Maintains history and emits one target per tick")
        Component(model, "InferenceModel", "Python", "Runs an exported policy")
    }
    Rel(facade, graph, "Configures")
    Rel(facade, exec, "Delegates run and start")
    Rel(exec, graph, "Uses compiled plan")
    Rel(exec, step, "Schedules")
    Rel(step, model, "Requests action chunks")
```

## VLA: one policy, two views

```python
model = InferenceModel("./exports/pick-cup")
runtime = Runtime.vla(model=model, robot=follower, cameras={"wrist": wrist, "front": front}, fps=30)
runtime.run(task="Pick up the cup")
```

`model` is an instance. Camera keys match policy input names. The preset accepts camera plugins, including `SharedCamera`; it does not accept replacement state-source or command-sink nodes. `fps` is the control rate (default 30), not a camera setting or a prediction rate. Execution defaults to sync. Reject incompatible execution settings, including an RTC-only export with implicit sync, before commanding the robot. Omit `task` for a policy that does not need instructions.

```text
camera_wrist.frame ───► policy.wrist       policy.action ───► send.action
camera_front.frame ───► policy.front           ▲
state.observation ────► policy.observation ────┘
```

Use one control group by default. Reads precede policy; send requires an action published on this tick. For example, at 0 ms the model sees the two sampled frames and measured state and returns `[a0, a1]`; send gets `a0`. At 33 ms the group reads again, but send gets buffered `a1` from the first prediction. Exposure times can differ even within one group. If capture needs a separate rate, start a fresh graph from the [Python](vla.py) or [YAML](graph-cli.md) wiring. Independent schedules sample the latest published value at group entry; that value has no automatic expiry.

## S1/S2: a planner supplies text to the action policy

```python
runtime = Runtime.s1s2(model=action_model, planner=planner, robot=follower, cameras={"front": front})
handle = runtime.start()
await handle.ready()
# Later, from the operator's Stop handler:
handle.stop()
await handle.wait()
```

```text
observation ───► S2 planner ── text instruction ──► S1 execution ── next target ──► follower
observation ──────────────────────────────────────► S1 execution
```

The provisional contract is text, not a second source of robot commands. Only S1 drives the follower. A separate planner schedule could publish less often than control; S1 would then use the current text rather than calling S2 on every tick. Today's execution node has `set_task()` but no wired task input; the preset would need a node accepting text. A task change today affects the _next prediction_, not actions already buffered. Before shipping S1/S2, decide when the first instruction is required, planner cadence, behavior on failure or stale text, and whether a changed instruction invalidates a chunk. The example does not promise immediate replanning.

## Construction, execution and ownership

1. Construct the graph without connecting devices. Stable preset names such as `policy.action` are discoverable through `runtime.graph.nodes` and `node.ports`. Compile checks the typed edges, required inputs, rates and cycles. Add taps before compiling; use a fresh custom graph for a different topology.
2. `runtime.run(...)` blocks through cleanup; `runtime.start(...)` returns immediately with a run-specific handle. Both delegate to the corresponding public executor operation. With `start`, the run thread drives the default schedule; a UI event loop must remain available during startup and inference.
3. `ready()` confirms setup or raises. `stop()` requests cooperative cancellation even during setup; `wait()` joins workers, confirms cleanup and surfaces failures. Unwind partially initialized nodes on their owner threads. A stop request cannot cancel an in-flight native call. A completed handle cannot affect a new run.
4. Standalone nodes acquire and release their devices; observation and send share one follower resource. Give the run exclusive use of the supplied model until cleanup; its caller owns the model lifetime. A new run starts with fresh policy history, queues and pending-result state. An embedding with already-open drivers builds a custom graph using host-owned adapters instead.

## Implementation and evidence for release

Start with the existing [execution nodes](../src/physicalai/graph/nodes/execution.py) and `Graph.compile()`. Add a facade and one executor run lifecycle, leaving `RobotRuntime` callers intact. Ship the synchronous VLA path before making planner semantics public. Test a one-camera and two-camera preset against the reference builder; use distinct frame values and multi-action chunks to distinguish sensor reads from predictions. Exercise stop during setup, tick failure, cleanup failure and two successive tasks on the same loaded model. A failed second start must not open another driver or disturb the active run. Test S1/S2 with a slow fake planner and an instruction change while a chunk is queued once its contract is chosen.
