# GraphRuntime: run a supplied graph

`GraphRuntime` accepts a populated `Graph`. Its `graph` property returns that same object for inspection. Accessing it does not rebuild nodes, start a run or open devices.

```python
class GraphRuntime(BaseRuntime):
    def __init__(self, *, graph: Graph) -> None:
        super().__init__()
        self._graph = graph

    @property
    def graph(self) -> Graph:
        return self._graph

    def _execute(self, run: RunContext) -> object:
        ...  # Compile the graph and drive its executor within this run.
```

The **graph builder** chooses nodes, typed connections, group membership and rates. The **executor** runs that schedule and handles node setup and teardown. `GraphRuntime` connects the executor to the run already started by `BaseRuntime`; it does not start a second lifecycle or add a scheduler of its own.

Each node records failures in its own workload. For example, the robot command node can log a failed driver call; the executor does not inspect the command or log the send again. If a node raises an error it cannot recover from, the executor surfaces the error with the node name and unwinds the run.

For example, a builder can put camera, robot observation, policy execution and command delivery in one 30 Hz group. A different builder can put a depth model in a slower group and decide how the policy uses its latest result. Both supply the same kind of `Graph`.

## Run statistics

Expose graph execution statistics after each run through `runtime.stats`. The executor counts completed ticks **per group** alongside its existing per-node scheduling statistics (steps, missing-input skips, missed periods and overruns). Start counters at zero for each invocation. Count a group tick once when its scheduled work finishes, including a tick with a skipped node. Do not count setup, a missed period that never ran, or a tick aborted by an exception. These counters describe scheduling, not model predictions or successful hardware commands.

## Worked example: wire a producer to a recorder

The producer emits a new value, publishes nothing, then emits the same numeric value again. Both nodes are in **one group**, so the recorder only runs on ticks with an output from that tick.

```python
class Samples(Node):
    outputs = {"value": int}

    def setup(self) -> None:
        self.samples = iter((7, None, 7))

    def __call__(self) -> dict[str, int] | None:
        value = next(self.samples, None)
        return None if value is None else {"value": value}


class Recorder(Node):
    inputs = {"value": int}

    def setup(self) -> None:
        self.values = []

    def __call__(self, value: int) -> None:
        self.values.append(value)


graph = Graph()
group = graph.add_group("sample", rate_hz=10)
samples = graph.add_node(Samples("source"), group=group)
recorder = graph.add_node(Recorder("record"), group=group)
graph.connect(samples.output("value"), recorder.input("value"))
runtime = GraphRuntime(graph=graph)
assert runtime.graph is graph
```

Drive exactly three scheduled ticks with a test clock. The recorder ends with `[7, 7]`; graph statistics show three completed group ticks, two recorder steps and one missing-input skip. Counting recorder calls would give the wrong tick count. Comparing numbers to decide whether a publication is new would lose the second `7`.

Across **different** groups, an edge can retain the latest value. That is useful for a slow sensor but insufficient by itself for a command that must be consumed only once; see the [VLA empty-queue contract](vla-runtime.md#empty-action-queue).
