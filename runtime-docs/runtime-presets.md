# BaseRuntime: robot and graph-backed implementations

For the shared class's purpose, API and cancellation contract, see [BaseRuntime: the lifetime of one run](base-runtime.md). This document covers how the graph and robot runtimes implement it.

**Design proposal.** `BaseRuntime` implements the lifetime of one run, independently of what the loop does. An application can inherit it directly and write its own control loop. `GraphRuntime` inherits that lifetime and uses a `GraphExecutor` to do the work. The proposed `RobotRuntime` replaces its internal loop with this graph backend; `S1S2Runtime` is another graph-backed specialization. Both inherit **`GraphRuntime`**, not `Graph`: a graph describes work, a runtime runs it.

```mermaid
classDiagram
    BaseRuntime <|-- CustomLoopRuntime
    BaseRuntime <|-- GraphRuntime
    GraphRuntime <|-- RobotRuntime
    GraphRuntime <|-- S1S2Runtime
    RobotRuntime --> ActionSource : gets targets
    GraphRuntime --> Graph : holds definition
    GraphRuntime --> GraphExecutor : schedules nodes
```

## Python class skeleton (proposed)

**One lifecycle, one backend hook.** `run()` drives the hook on the caller; `start()` admits the same work and returns its handle immediately, driving the hook on a run thread. `BaseRuntime` owns admission, run identity, cancellation, readiness and completion. It does not prescribe a tick rate, model, graph, device connection or return value. The following is an interface skeleton; the concrete lifecycle method bodies and proposed executor hook are omitted.

```python
from __future__ import annotations

from collections.abc import Mapping


class GraphRuntime(BaseRuntime):
    def __init__(self, *, graph: Graph) -> None:
        super().__init__()
        self.graph = graph
        self._executor = GraphExecutor(graph)  # Proposed API; inert at construction.

    def _execute(self, run: RunContext) -> object:
        return self._executor.drive(run)  # Use this run's stop signal and ready barrier.


class RobotRuntime(GraphRuntime):
    # Keep today's public constructor, run options and connection context.
    # Internally build robot observation → action source → interpolation → send.
    # Translate graph completion to today's integer count of completed control ticks.
    ...


class S1S2Runtime(GraphRuntime):
    def __init__(self, *, model: InferenceModel, planner: Planner, robot: Robot,
                 cameras: Mapping[str, Camera], fps: float = 30) -> None:
        graph = build_s1s2_graph(model=model, planner=planner, robot=robot, cameras=cameras, fps=fps)
        super().__init__(graph=graph)
```

`RunContext` is the backend's view of **the same run** the host sees through `RunHandle`. It exposes the stop signal, duration/deadline and a way to mark setup ready. `ready()` on the handle confirms setup; `handle.stop()` only affects that run; `wait()` resolves after backend cleanup and surfaces startup, execution or cleanup failures. If stopped before readiness, resolve the readiness waiter with cancellation rather than leaving it waiting. Reject a concurrent start before it can touch nodes or devices. Release admission after cleanup, including on failure. The base manages run lifetime; each backend releases what it acquired, including on partial setup. A cooperative stop cannot interrupt a native call already in progress.

For direct executor callers, `executor.start()` and `executor.run()` can be conveniences over the same graph-runtime lifecycle. The internal `drive(run)` hook schedules a graph **inside an already admitted run**; it must not start another runtime or create another handle. Graph-specific public options such as `trace=True` configure that invocation before driving it; they are not required of a custom loop. `Planner` and `build_s1s2_graph` stand for the provisional planner contract and wiring.

For a handwritten backend, see the [sample-reading loop](base-runtime.md#python-skeleton-implement-one-hook); it inherits the same lifecycle without constructing a graph.

## Components (C4): who executes the work?

```mermaid
C4Component
    Container_Boundary(app, "Application process") {
        Component(base, "BaseRuntime", "Lifecycle", "Admits and stops runs; reports readiness and completion")
        Component(robot, "RobotRuntime", "GraphRuntime subclass", "Builds the robot compatibility graph")
        Component(s1s2, "S1S2Runtime", "GraphRuntime subclass", "Builds the planner and action graph")
        Component(gr, "GraphRuntime", "BaseRuntime implementation", "Runs a configured graph")
        Component(exec, "GraphExecutor", "Python", "Sets up, schedules and cleans up nodes")
    }
    Rel(base, gr, "Drives the graph backend hook")
    Rel(robot, gr, "Uses inherited graph backend")
    Rel(s1s2, gr, "Uses inherited graph lifecycle")
    Rel(gr, exec, "Schedules the admitted run")
```

## Running a VLA: two concrete paths

**Existing robot application.** Supply the application's configured `PolicySource` (including its model and instruction). `RobotRuntime` keeps its required `fps`, named cameras, connection precondition, callbacks and shutdown options:

```python
with RobotRuntime(robot=follower, action_source=policy_source, cameras={"wrist": wrist}, fps=30) as runtime:
    ticks = runtime.run(duration_s=10)
```

**Graph application.** Use the [working synchronous VLA builder](vla.py) or a [CLI graph recipe](graph-cli.md). The robot observation node, named cameras, policy execution node and command sink form one 30 Hz group by default. `task` belongs to the policy configuration, not to the base class.

```python
graph = vla_graph(follower, {"wrist": wrist, "front": front}, model, task="Pick up the cup")
runtime = GraphRuntime(graph=graph)
runtime.run(duration_s=10)
```

If the model returns `[a0, a1]`, send gets `a0` on the prediction tick and `a1` on the next tick despite newer observations. `fps` is a control rate, not a hardware or prediction rate. The reference builder is synchronous: do not use it with an RTC-only export. To change the topology, construct a fresh graph. Today it can run with `with GraphExecutor(graph.compile()) as executor: executor.run(duration_s=10)`; the graph runtime and executor handle in the skeleton are proposed.

## S1/S2: specialize the wiring, reuse the graph backend

```python
runtime = S1S2Runtime(model=action_model, planner=planner, robot=follower, cameras={"front": front})
handle = runtime.start()
await handle.ready()
# Later, on Stop:
handle.stop()
await handle.wait()
```

S2 provisionally publishes text for S1; only S1 emits follower targets. A slower planner can publish independently of control. Today's execution node has `set_task()` but no wired task input, and changing a task affects the next prediction, not already queued actions. Specify first-instruction readiness, planner cadence/failure, and chunk invalidation before shipping the subclass. None of those decisions belongs in `BaseRuntime`.

## Compatibility and acceptance

- **Migrate the backend, preserve the robot API.** Today's [`RobotRuntime`](../src/physicalai/runtime/core.py) reads cameras and calls `ActionSource.update()` on a new action cycle, but sends interpolated commands on faster control ticks. Its compatibility graph must preserve that distinction, including callback order around the driver send, transient-read retries, source lifecycle and shutdown/hold. A latest-value edge that repeatedly sends an old action is not equivalent to interpolation. Count completed robot ticks, not predictions or arbitrary node calls.
- Keep the constructor, `from_config`, exported class path, `with`/connect/disconnect, `stop_event`, `last_run_reason`, pre-run stop and `return_to_initial_state`. The base's active-run stop need not latch when idle; `RobotRuntime` must retain its documented zero-step next run on a pre-run stop. Its existing context owns device connections across runs: graph nodes borrow those devices on the owning thread instead of opening them again. Thread-affine drivers need owner-thread dispatch or compatible placement before enabling nonblocking robot runs.
- Characterize the old loop on fake devices, then compare graph command and callback traces, interpolation substeps, error reasons, connection counts and return values before switching the backend. Run the same start/stop/ready/failure/restart suite against a direct custom loop and a graph runtime. Retain the Python/YAML graph parity and S1/S2 planner tests. This is a migration design, not a change to the running implementation.
