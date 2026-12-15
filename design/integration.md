# Integration: different entry points, one runtime contract

## Python

```python
custom_loop.run()                          # A user's BaseRuntime subclass
GraphRuntime(graph=my_graph).run()         # A user's populated Graph

runtime = VLARuntime(robot=robot, cameras=cameras, model=model, execution=execution, fps=30)
graph = runtime.graph                      # Inspect the populated preset
completed_ticks = runtime.run(task="Pick up the cup", duration_s=10)
```

`S1S2Runtime` supplies its graph the same way as the robot preset. Callers that need a different topology supply a new graph to `GraphRuntime`.

`VLARuntime` names the new design. The migration must preserve the public `RobotRuntime` entry point for existing callers and Studio exports. Mapping legacy action sources and camera recipes is a migration decision; the new preset requires neither `PolicySource` nor `SharedCamera`.

Keep `RobotRuntime.run(return_to_initial_state=True)` as an opt-in compatibility behavior. On shutdown it uses the pose measured at the start of that run for a guarded, best-effort return. With the default `False`, it does not request that movement.

## Host-owned devices

A host can supply a custom graph whose source nodes read host-owned observations and whose sink passes targets back to the host. Ending the run releases only resources acquired by the graph. This is the expected path for live Studio; its wiring and migration are outside the current implementation scope.

## CLI and YAML

The proposed CLI keeps `physicalai run --config recipe.yaml`. For a handwritten loop or the VLA preset, `runtime.class_path` names the installed subclass and `runtime.init_args` configures it. Top-level `run` contains invocation arguments. For example, given an installed `my_project.devices.Follower` driver and a local model export:

```yaml
runtime:
  class_path: physicalai.runtime.VLARuntime
  init_args:
    robot: { class_path: my_project.devices.Follower }
    model:
      class_path: physicalai.inference.InferenceModel
      init_args: { export_dir: ./exports/pick-cup }
    fps: 30
run: { task: Pick up the cup, duration_s: 10 }
```

For a handwritten loop, supply its class path and its own arguments in the same form. A root `graph:` instead describes groups, nodes and edges. For example, this graph samples one camera at 30 Hz:

```yaml
graph:
  groups:
    capture: { rate_hz: 30, nodes: [wrist] }
  nodes:
    - class_path: physicalai.graph.nodes.CameraNode
      init_args:
        name: wrist
        camera:
          class_path: physicalai.capture.UVCCamera
          init_args: { device: /dev/video0 }
  edges: []
```

For a robot graph, an edge such as `[wrist.frame, policy.wrist]` connects named ports. When the observation and command nodes share a robot, declare it once under top-level `resources:` and use `{ref: robot}` in both constructors. The loader binds both references to the same object, validates the graph before device setup, and passes it to `GraphRuntime`. Use Runtime's existing config machinery for trusted local class recipes. Reject ambiguous roots, unknown references and invalid wiring before opening devices. Keep legacy `runtime:` arguments and bare exported `RobotRuntime` documents on their current path.

## First implementation acceptance

- **Handwritten loop:** run the same installed subclass from Python and CLI/YAML. Check readiness, result, cleanup after failure and rejection of an overlapping start; no graph is required.
- **Custom graph:** compare Python and CLI/YAML runs with fake nodes. Check group rates, edges, shared resource identity and outputs. An invalid port or reference must fail before device setup.
- **VLA preset:** run the same model and fake robot through Python and CLI/YAML. Check that the task reaches the first prediction, sync is the default, and incompatible execution fails before a command. Compare traces with and without interpolation.
- **Empty queue and statistics:** drive three control ticks: one with no target and two with distinct publications of the same relative action. Expect two sends and three completed ticks in both the VLA result and graph statistics. With interpolation, verify a missed target does not replay a retained command across groups.
- **Recovery and cleanup:** use a fake clock and failing devices to exercise the [VLA failure rules](vla-runtime.md#read-failures), including the exact three-second boundary. Check reverse-order rollback, session-owned devices across runs, per-run task and history reset, and no queued action after shutdown.
- **Legacy regression:** the existing `RobotRuntime` Python entry point, CLI and saved recipes still work without changing backends.

Before a later `RobotRuntime` backend switch, compare unchanged callers on fake devices: command timing, callback order, connection lifetime, stop and return-to-start behavior, and returned tick counts. Keep S1/S2 model wiring and live Studio changes outside this milestone.

## Worked example: the same graph from Python and YAML

Take the [`Samples` and `Recorder` nodes](graph-runtime.md#worked-example-wire-a-producer-to-a-recorder) and put their class definitions in an installed example module, `bench.nodes`. In Python the caller wires `source.value` to `record.value` and calls `GraphRuntime(graph=graph).run(duration_s=1)`. To request that same run from the CLI, save the following as `samples.yaml`:

```yaml
graph:
  groups:
    sample: { rate_hz: 10, nodes: [source, record] }
  nodes:
    - class_path: bench.nodes.Samples
      init_args: { name: source }
    - class_path: bench.nodes.Recorder
      init_args: { name: record }
  edges:
    - [source.value, record.value]
run: { duration_s: 1 }
```

```sh
physicalai run --config samples.yaml
```

The loader selects the graph path, constructs the two named nodes, resolves the edge and compiles before setup. It passes `duration_s` to the run, not to the node constructors. Under the same test clock, compare the Python and CLI executions: the recorder receives `[7, 7]` in both, receives nothing on the second tick, and is skipped after the source is exhausted. For CLI tests, inspect the fake recorder from the test harness; the CLI need not print its internal values. Changing `record.value` to `record.missing` must fail validation before either node's `setup()` runs.

For the [handwritten `SumSamples` example](base-runtime.md#worked-example-a-handwritten-loop-with-a-result), the invocation is identical but the recipe selects the runtime path:

```yaml
runtime:
  class_path: bench.loops.SumSamples
  init_args: { path: samples.txt }
```

With `bench.loops` installed and `samples.txt` containing `2`, `3`, and `5` on separate lines, the CLI drives the same loop that returns `10` in Python. `10` is the runtime result, not a process failure code. The VLA recipe above uses this same dispatch path, with `task` under `run` so it belongs to the episode rather than the preset.
