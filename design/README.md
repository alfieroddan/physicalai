# Runtime design

Bring a control loop, bring a graph, or use a preset. All three should feel like running the same runtime from Python or the CLI. This is the proposed design; the Python skeletons describe responsibilities, not shipped APIs.

## Class boundaries

`BaseRuntime` owns the run lifecycle. A handwritten loop inherits it directly; only the `GraphRuntime` branch needs a graph.

```mermaid
classDiagram
    BaseRuntime <|-- CustomLoopRuntime
    BaseRuntime <|-- GraphRuntime
    GraphRuntime <|-- VLARuntime
    GraphRuntime <|-- S1S2Runtime

    VLARuntime --> Graph : builds single-policy preset
    S1S2Runtime --> Graph : builds two-system preset
    GraphRuntime --> Graph : accepts and exposes
    GraphRuntime --> GraphExecutor : delegates scheduling
    Graph --> Node : connects ports and groups ticks
    Graph --> ExecutionPlan : compiles to
    GraphExecutor --> ExecutionPlan : executes
    Node <|-- SyncExecutionNode
    SyncExecutionNode --> InferenceModel : requests predictions
```

## Fundamentals

| Class                            | Owns                                                           | Delegates                                                     |
| -------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| [BaseRuntime](base-runtime.md)   | The lifetime of one run, from start through cleanup            | The actual work to the subclass                               |
| [GraphRuntime](graph-runtime.md) | Running and exposing the graph it was given                    | Scheduling to the existing graph executor                     |
| [VLARuntime](vla-runtime.md)     | Single-policy robot wiring and the preset's read-failure rules | Execution to `GraphRuntime`; read recovery to each input node |
| [S1S2Runtime](s1s2-runtime.md)   | Wiring the System 1 and System 2 workloads                     | Execution to `GraphRuntime`                                   |

A graph describes a deterministic control loop. Nodes are workloads; groups and rates specify when they tick. The graph builder chooses how to connect them and what to do with their outputs. A preset builds an ordinary graph from configured components. For different wiring, a user can supply their own graph directly.

## First implementation: scope and order

1. Define the shared run contract. Exercise it with a handwritten loop that imports no graph code.
2. Connect `GraphRuntime` to the existing `Graph` and `GraphExecutor`. Run the same graph from Python and a trusted local YAML recipe.
3. Implement `VLARuntime` alongside `RobotRuntime`. Exercise the preset with fake devices, including interpolation, empty queues, recovery, teardown and per-run graph statistics.
4. Support all three paths (handwritten loop, supplied graph, VLA preset) from Python and through `physicalai run --config recipe.yaml`. YAML is part of the deliverable. Use the same runtime and executor as Python.

The first implementation is complete when the [acceptance criteria](integration.md#first-implementation-acceptance) pass. Keep the existing `RobotRuntime` backend and recipe parser working. Switching that backend, implementing S1/S2 behavior, and migrating live Studio are later work.

## Worked example: from a VLA request to a robot command

Consider a bench with one robot, one wrist camera, and a model that returns chunks of actions. The operator wants to run “pick up the cup”, then run another task on the same devices.

1. **Construct:** the caller passes the robot, `{"wrist": camera}`, model and `fps=30` to `VLARuntime`. The preset builds a camera node, observation node, synchronous execution node and command node. Inspecting `runtime.graph` shows those four nodes before any device opens.
2. **Open:** `with runtime:` opens a device session. No model prediction or robot command happens merely because the camera is open.
3. **Run:** `runtime.run(task="Pick up the cup", duration_s=10)` admits one episode. On its first tick the executor routes measured state and the wrist frame to the execution node. If the prediction contains `[a0, a1]`, the command node receives `a0` on this tick; `a1` is available on the next. The scheduler counts each completed control tick, regardless of how many predictions it took.
4. **Reuse:** the call returns the control tick count. A second run with `task="Put the cup down"` gets a new queue and observation history on the same open devices. Leaving the context closes the session.

Changing the task is a run argument. Changing the wiring is a graph decision: for a depth model between the wrist camera and policy, build that graph and pass it to `GraphRuntime`. An existing event-driven loop that does not need nodes can instead subclass `BaseRuntime` directly.
