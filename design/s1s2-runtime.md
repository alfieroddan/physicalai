# S1S2Runtime: the two-system preset

`S1S2Runtime` supplies a graph with a System 2 planner and a System 1 action workload. The preset's job is to choose the nodes, connect them, and assign their groups. A slower planner can run at a different rate from the robot control group.

```python
class S1S2Runtime(GraphRuntime):
    def __init__(self, *, planner: Planner, model: InferenceModel,
                 robot: Robot, cameras: Mapping[str, Camera]) -> None:
        ...  # Populate the preset graph, then call super().__init__(graph=graph).
```

`Planner` is a placeholder for the example's planner contract. Its output format and how System 1 uses a new plan belong to this preset. Neither decision changes `BaseRuntime` or `GraphRuntime`. The preset inherits graph inspection and run behavior as-is.

## Worked example: a slow planner and a fast action policy

Suppose one pair of models uses a text instruction. For this example the planner samples the front frame at 1 Hz, and the action policy consumes the latest instruction, frame and measured robot state at 30 Hz:

```text
front frame ──→ planner ── instruction ──┐
front frame ────────────────────────────┼→ action policy ── target ──→ command
robot state ────────────────────────────┘
```

Once the planner publishes “pick up the blue cup”, two successive control ticks can use that _same instruction_ with different observations. Only the action policy produces targets for the command node. Reading an instruction twice is appropriate here; sending a previous relative target twice would change the motion. One frame source can feed both models.

If the planner next publishes “place the cup down” while the action queue still contains pick-up targets, the preset needs a decision about invalidating the queue. The diagram identifies where that decision belongs (between the planner output and action execution). The example does not settle it, require text for other model pairs, or add S1/S2 behavior to the first implementation.
