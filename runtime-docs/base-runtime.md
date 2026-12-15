# BaseRuntime: the lifetime of one run

**Design proposal.** `BaseRuntime` gives a caller the same answer to four questions for any control loop: **Can I start it? Is it ready? How do I ask it to stop? How do I know it finished?** It is useful even for a loop with no graph, robot or model. A subclass implements the work once; the base makes that work usable from both a blocking script and an application that must stay responsive.

The unit of ownership is **one invocation on one runtime instance**. Constructing a runtime does not start a run. Completing a run does not imply disconnecting everything the runtime can access. For example, Studio's camera preview can remain live after a policy run finishes.

## The boundary

| Decision                                                                                                              | Owner                                                               |
| --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Admit at most one run on this instance; assign its handle; reject a competing start before it can modify active state | `BaseRuntime`                                                       |
| Drive the run on the caller for `run()`, or launch it and return immediately for `start()`                            | `BaseRuntime`                                                       |
| Deliver a stop request, expose readiness, and publish the result or failure after cleanup                             | `BaseRuntime`                                                       |
| Decide what setup makes this backend ready, perform the work, observe cancellation, and unwind resources it acquired  | Subclass implementing `_execute(run)`                               |
| Choose tick rates, group ordering, threads/processes, input freshness, and trace data                                 | `GraphExecutor` for a graph; the loop author for a handwritten loop |
| Choose devices and models, hold the follower, authorize a handoff, or decide whether to save an episode               | Device owner, specialized runtime, or host application              |

A useful test: **would a handwritten loop that samples a temperature sensor need this feature simply to start and stop correctly?** A run identity and a cancellation signal pass that test. An action queue, `fps`, graph ports, a device registry and an episode writer do not. In particular, one active run _per runtime_ does not guarantee one writer _per robot_ across two runtime instances. The follower owner enforces the latter.

## What the caller sees

```python
# A script, on the calling thread:
result = runtime.run(duration_s=10)

# Alternatively, in an application:
handle = runtime.start()    # Returns while setup may still be in progress.
await handle.ready()        # Backend setup succeeded; not proof of a first sample or action.
# Later, a Stop handler for this particular run:
handle.stop()               # Requests stop; an in-flight call may still finish.
await handle.wait()         # Backend cleanup finished, or its failure is raised.
```

`runtime.stop()` targets whichever run is active **at the time of the call**. It is a convenience for the owner of the runtime. Give a UI callback the **handle** if a delayed click must never stop a newer run. On the plain base, Stop while idle is a no-op. Today's `RobotRuntime.stop()` can latch a pre-run stop; that compatibility behavior belongs on `RobotRuntime`.

## Python skeleton: implement one hook

The ellipses stand for the proposed lifecycle implementation. `RunHandle` is the caller's view of an invocation; `RunContext` is the backend's view of the **same invocation**. The backend can signal readiness and read cancellation. Only the base publishes final completion.

```python
from __future__ import annotations

from abc import ABC, abstractmethod


class BaseRuntime(ABC):
    def run(self, *, duration_s: float | None = None) -> object:
        """Admit one invocation, drive it on the caller, return its result or raise."""
        ...

    def start(self, *, duration_s: float | None = None) -> RunHandle:
        """Admit one invocation, drive it on a run thread, return its handle."""
        ...

    def stop(self) -> None:
        """Request cooperative cancellation of the current invocation, if any."""
        ...

    @abstractmethod
    def _execute(self, run: RunContext) -> object:
        """Set up, mark ready, do work until done or stopped, then clean up."""
```

`run()` and `start()` use the same admission and completion code. There is no base `tick()` method: a subclass may poll a sensor, block on an interruptible queue, drive a graph, or finish naturally. A duration is a cooperative execution limit, not a promise that cleanup will have finished by that time. The base need not know what a tick is to enforce one active invocation.

```python
class SampleRuntime(BaseRuntime):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def _execute(self, run: RunContext) -> int:
        count = 0
        with self.source as reader:          # This backend owns this reader session.
            run.mark_ready()
            while not run.should_stop():     # Stop requested or duration elapsed.
                if reader.read(timeout_s=0.05) is not None:
                    count += 1
        return count                         # The reader is closed before completion.
```

The bounded read gives the loop a chance to see cancellation even if no sample arrives. A backend with an uninterruptible native call can only stop cooperatively after it returns. If the reader were borrowed from an environment, this backend would release its subscription, not close the environment's device.

## Ordering, races and failures

```text
admit → set up → mark ready → execute → clean up → publish completion / allow next run
          │                      │
          └── stop or failure ───┴────→ clean up → publish outcome
```

- **Admission:** reserve the run before launching its thread or calling backend setup. Concurrent `run()` and `start()` compete for that same slot. Never hold the admission lock while calling backend code or waiting for it. If launch itself fails, release the reservation and surface the error.
- **Readiness:** settle `ready()` exactly once. Setup failure raises the startup error. If stop wins before `mark_ready()`, readiness reports cancellation; if readiness wins, it remains successful even if execution later fails. Always let the backend unwind. `wait()` works even if nobody awaited `ready()`.
- **Stop:** repeated requests are harmless. The signal belongs to the invocation, so an old handle cannot alter its successor. Requesting Stop is not a join, proof of device hold, or permission to start a replacement.
- **Completion:** `_execute` returns only after releasing its run-owned resources and joining its workers. The base publishes that result or exception and makes the runtime reusable as one synchronized transition. `run()` returns the backend-specific result (for example a sample or robot tick count). `wait()` confirms the terminal outcome and surfaces failures, including cleanup failures. Preserve the original cause if cleanup also fails. Previous handles retain their own terminal outcome.

## How graph-backed runtimes fit

`GraphRuntime._execute(run)` asks its executor to drive **this** run. The executor does graph-specific setup, signals readiness after all nodes are ready, schedules work and joins workers before returning. It must not call `start()` internally and create a second handle. `RobotRuntime` and `S1S2Runtime` inherit that graph backend: one preserves the robot API and its compatibility behavior, the other supplies planner-to-policy wiring. See the [subclass skeletons and migration design](runtime-presets.md).

**Acceptance test for the boundary:** exercise the same lifecycle tests against a fake handwritten loop and a graph backend. Race two starts; stop during setup; raise during setup, execution and cleanup; stop twice; wait without first awaiting readiness; then start a second run and call Stop on the first handle. In each case assert which waiter completes, which failure it observes, and that no next run starts before cleanup. None of these tests should require a robot, camera, model, ROS installation or Studio session.
