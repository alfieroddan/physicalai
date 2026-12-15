# CLI: build a graph from YAML with named resources

**Proposed addition to `physicalai run`.** A trusted local file describes the same graph as [the Python VLA builder](vla.py). A resource is an object shared by identity within this construction, not a data stream. A graph edge carries a value between ports on ticks. In this example `resources.robot` names one `RobotResource`; `state` and `send` borrow that exact object.

## Construction path (C4)

```mermaid
C4Component
    Container_Boundary(proc, "CLI process") {
        Component(cli, "physicalai run", "CLI", "Selects graph or legacy document")
        Component(loader, "Graph document loader", "Python", "Validates names and binds references")
        Component(config, "physicalai.config", "Python", "Constructs trusted class recipes")
        Component(robot, "robot", "RobotResource", "One shared follower connection")
        Component(graph, "Graph and executor", "Python", "Compile the topology and run the schedule")
    }
    Rel(cli, loader, "Supplies graph document")
    Rel(loader, config, "Uses class_path and init_args")
    Rel(loader, robot, "Creates once per construction")
    Rel(loader, graph, "Supplies wired nodes")
    Rel(graph, robot, "Read and send nodes acquire and release")
```

## Complete two-camera example

Assume the named simulation follower is served by an existing owner, the two cameras are available and the local export accepts their names. The [existing MuJoCo CLI example](../plugins/robots/physicalai-mujoco-plugin/examples/runtime/teleop.yaml) illustrates this `SharedRobot` driver. The `RobotResource` wraps the local driver client; it does not own the external simulator process.

```yaml
resources:
  robot:
    class_path: physicalai.graph.nodes.RobotResource
    init_args:
      robot:
        class_path: physicalai.robot.SharedRobot
        init_args: { name: mujoco-so101-follow }

graph:
  groups:
    control:
      rate_hz: 30
      nodes: [camera_wrist, camera_front, state, policy, send]
  nodes:
    - class_path: physicalai.graph.nodes.CameraNode
      init_args:
        name: camera_wrist
        camera:
          class_path: physicalai.capture.UVCCamera
          init_args: { device: /dev/video0 }
    - class_path: physicalai.graph.nodes.CameraNode
      init_args:
        name: camera_front
        camera:
          class_path: physicalai.capture.UVCCamera
          init_args: { device: /dev/video1 }
    - class_path: physicalai.graph.nodes.RobotObservationNode
      init_args: { name: state, robot: { ref: robot } }
    - class_path: physicalai.graph.nodes.SyncExecutionNode
      init_args:
        name: policy
        model:
          class_path: physicalai.inference.InferenceModel
          init_args: { export_dir: ./exports/pick-cup }
        camera_names: [wrist, front]
        task: Pick up the cup
    - class_path: physicalai.graph.nodes.RobotActionNode
      init_args: { name: send, robot: { ref: robot } }
  edges:
    - [camera_wrist.frame, policy.wrist]
    - [camera_front.frame, policy.front]
    - [state.observation, policy.observation]
    - [policy.action, send.action]
```

Proposed invocation: `physicalai run --config my-graph.yaml --run.duration_s=60`. Without a duration, Ctrl+C requests stop and the CLI waits for cleanup. `resources:` is optional when no objects are shared. Resource names and node names are file-local and have separate namespaces. `{ref: robot}` is a graph loader directive in a constructor argument, not a YAML alias, a `class_path`, or a new interpretation of existing `Config` files. Writing `robot: robot` would just pass a string.

## Loader and validation

1. Inspect the document before choosing a parser. A root `graph:` selects the graph path. Keep today's [`runtime:` / `run:` and bare exported `RobotRuntime` documents](../src/physicalai/cli/run.py) on their existing parser. Reject ambiguous roots and unsupported overrides instead of silently ignoring options.
2. Validate the whole local document before setup: reject duplicate keys, unknown references, malformed ref objects, unassigned or multiply assigned nodes and unrecognized fields. For this initial format, use refs in node arguments; resource definitions are ordinary nested recipes, not a graph of references to each other. Keep existing config depth and type checks. A class path imports Python code; this is not a loader for remote UI payloads.
3. Build resources once in a table scoped to this construction. Resolve exact `{ref: name}` bindings to objects, checking constructor compatibility; do not copy the recipe into each node. Use existing config construction for ordinary recipe subtrees. Pass bound objects directly as Python constructor arguments rather than serializing them through `Config`. On failure, clean up anything the loader owns (including loaded models); pure resource construction does not call `connect()`.
4. Add groups and nodes, resolve `node.port` endpoints, connect, compile. Report errors with the document path and offending names, e.g. `graph.nodes[2].init_args.robot: unknown resource 'follower'`. Reject splitting the users of a thread-affine `RobotResource` across threads or processes before device setup. First acquisition opens a disconnected driver, last release closes it. A reference grants no right to open a second connection.
5. Execute via `GraphRuntime(graph=graph)`. Surface setup, tick and cleanup failures with nonzero exit status. Share scheduling and stop semantics with Python, including when a configured duration expires.

## Compatibility and acceptance

Keep the graph loader in the CLI/graph integration, not in every component constructor. No Studio imports, new node registry or automatic sharing by equal recipe content. Test with a counting fake driver: `state` and `send` receive the same object, connect once, disconnect once, and a second invocation gets a fresh object. Compare the example's nodes, typed edges, membership and 30 Hz plan against [vla.py](vla.py). Cover unknown refs, wrong resource type, duplicate names, bad ports, invalid rates, interrupted startup and a bad recipe following model creation. Re-run both legacy config shapes with their current flags. The example is a design contract; today's CLI has no graph-document parser.
