# BaseRuntime: run a control loop

`BaseRuntime` gives a handwritten loop and a graph-backed loop the same caller interface. It owns start, readiness, stop requests and completion. It has no graph, tick rate, robot or model.

```python
class BaseRuntime(ABC):
    def run(self, *, duration_s: float | None = None) -> object: ...
    def start(self, *, duration_s: float | None = None) -> RunHandle: ...
    def stop(self) -> None: ...

    @abstractmethod
    def _execute(self, run: RunContext) -> object: ...
```

`run()` blocks and returns the loop's result. `start()` returns a handle for the same work: the caller can wait for readiness, request a stop, and wait for completion. Ready means the subclass has finished setup. Finished means cleanup has completed and the result or error is available.

Each runtime instance admits one run at a time, from the start of setup through the end of cleanup. If `run()` or `start()` is called again during that interval, reject the second call immediately, before it touches any resources. The active run continues unchanged. Once cleanup finishes, the same instance can run again.

`handle.stop()` targets only its own run; `runtime.stop()` targets the currently active run.

A user implements `_execute` once. For example, an event-driven loop can open a reader, mark the run ready, read until stopped, then close the reader. It does not need to implement a graph or a periodic `tick()`. The exact handle and cancellation mechanics are deferred.

## Worked example: a handwritten loop with a result

This example reads integer samples from a local file, so it can also serve as a hardware-free CLI acceptance case. `mark_ready()` and `should_stop()` illustrate the proposed backend view of the run.

```python
from pathlib import Path

class SumSamples(BaseRuntime):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = Path(path)

    def _execute(self, run: RunContext) -> int:
        total = 0
        with self.path.open(encoding="utf-8") as samples:
            run.mark_ready()
            for sample in samples:
                if run.should_stop():
                    break
                total += int(sample)
        return total
```

Given a file containing `2`, `3`, and `5` on separate lines, `SumSamples(path).run()` returns `10` after the file closes. A host that needs to remain responsive can use the same subclass:

```python
async def collect(path: str) -> int:
    handle = SumSamples(path).start()
    await handle.ready()
    return await handle.wait()
```

A missing file fails setup: readiness must not report success or leave the caller waiting. A malformed third line fails _after_ readiness: the file closes, then completion reports the conversion error rather than a partial sum. Neither caller implements a separate worker loop or cleanup path.
