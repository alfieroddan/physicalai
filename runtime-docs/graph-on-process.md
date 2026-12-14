# OnProcess: move a whole group across a process boundary

**Future placement proposal; not supported by today's executor.** Start with `OnCaller` or `OnThread`. Use a process when isolating a library or CPU-heavy work is worth startup, copies and supervision. Placement must preserve the graph's scheduling semantics. A group is the unit of ordered work; moving it does not create a nested graph or a globally subscribable service.

## Deployment (C4)

```mermaid
C4Deployment
    Deployment_Node(host, "Robot workstation", "One host") {
        Deployment_Node(parent, "Application process", "Python") {
            Container(control, "Control group", "Graph executor", "Reads state and latest depth, commands follower")
            Container(supervisor, "Run supervisor", "Executor", "Coordinates setup, cancellation and cleanup")
        }
        Deployment_Node(child, "Perception child", "Spawned process") {
            Container(perception, "Perception group", "Camera and depth nodes", "Owns camera and model; raw RGB stays local")
        }
    }
    Rel(supervisor, perception, "Setup, ready, start, stop, failure", "Control channel")
    Rel(perception, control, "Latest depth and capture metadata", "Bounded local IPC")
```

## Public shape and compile contract

```python
# Proposed placement. camera and depth are the entire 15 Hz perception group;
# state, policy and send form a separate 30 Hz control group.
plan = graph.compile(placement=[
    OnProcess("perception", nodes=("camera", "depth")),
    OnCaller(nodes=("state", "policy", "send")),
])
```

Extend the [compiler](../src/physicalai/graph/compiler.py) to assign each node once, reject split groups and identify each crossing port and its transport. Keep local typed edges and topological order intact. Initial scope: same host, explicit reconstructible recipes, one child for the assigned group. Construct child-owned objects there from recipes; do not pickle arbitrary Python nodes, callbacks, live model sessions or open drivers. Python graphs containing only live instances without a reconstruction recipe cannot use this placement for those nodes. Reject unsupported payload types or a `RobotResource` referenced in multiple processes at compile/preflight time. Keep both robot nodes with its owner; use explicit command/observation adapters for a separately managed device service.

## Data transfer: what crosses the edge?

First implementation proposal: a latest-value slot per published cross-process output, with bounded memory. Consumers snapshot values at group entry, not on notification. Local fan-out remains local. Multiple consumers of a crossing output may read the same sequence without consuming it. Control and failure messages travel separately from samples so a full frame channel cannot hide Stop.

| Payload                                                 | Representation at the boundary                                                                                                                                          | Reader behavior                                                                                                 |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Small fixed values or UTF-8 planner text                | Size-limited typed record with run ID, sequence and length                                                                                                              | Copy the latest complete record; reject wrong type, old run or excessive length.                                |
| CPU array or camera frame                               | Preallocated shared memory with declared maximum bytes; header includes dtype, shape, length and source metadata such as capture time, clock domain and frame sequence. | Read a consistent header and copy the valid bytes to a local array. Reconstruct the declared local graph value. |
| Driver object, file handle, GPU tensor or unknown class | No default encoding.                                                                                                                                                    | Reject placement; keep producer and consumer together or add an explicit supported adapter.                     |

For a simple first transport, guard a shared slot with a process-shared lock. Write the bytes and metadata, publish the sequence only once complete, then unlock. Reader copies under the same lock; the producer may immediately reuse its slot after the copy. Neither party waits indefinitely: use bounded lock acquisition, keep the previous complete snapshot on contention and count misses. An empty slot has no value. Validate shape × element size against length and capacity before allocating or decoding. A crashed writer invalidates the run; never consume a half-written frame or depend on recovering its lock. This design deliberately pays for a reader copy; zero-copy would require explicit buffer leases and crash recovery and is not assumed.

For example, at 100 ms control can snapshot depth sequence 7 while sequence 8 is computing. Publication at 102 ms affects the next tick, never the current one. Repeated, missed and stale values are possible; compare acquisition times using compatible clocks. This is unsuitable as a lossless dataset queue. Keep action selection and send in one control group so a cross-process slot cannot resend an old action merely because a producer stopped publishing.

## Process lifecycle and failure handling

1. Parent validates recipes and crossing edges, allocates bounded IPC and spawns the child with only its subplan and transport descriptors. Parent owns allocation and final unlink; each process closes its own mappings.
2. Child constructs and sets up nodes in dependency order. A ready barrier releases schedules only after every worker succeeds. A setup error includes worker and node names; roll back successful setup in each worker and join even when another child never became ready.
3. During a run watch the process exit status independently of its control channel. On exception or unexpected death cancel sibling schedules, invalidate slots and notify the host; do not keep controlling indefinitely from the last depth result. The host/follower owner handles hold, not the IPC cleanup routine.
4. On normal stop, stop scheduling new ticks, finish in-flight calls, stop nodes, close endpoints, join, then unlink storage. A blocked native call can delay cleanup. Escalation after an unresponsive child is a supervisor failure path: report incomplete child cleanup, reap before unlink and do not claim device hold. Start later runs with new IDs and empty slots; checkpoints or automatic restart are out of scope.

## Acceptance before enabling placement

Compare a deterministic group's outputs locally and in a child with fixed inputs; do not assert identical wall-clock timing. Test fan-out, empty input, repeated sequences, concurrent reads during publication, oversized/malformed metadata and bounded memory with a slow reader. Crash a child during setup, publication and teardown; check stop propagation, no stale dispatch, no orphaned processes or shared memory. Measure frame-copy time and missed periods on representative frame sizes versus `OnThread`. Keep process placement optional if the workload gains no isolation or throughput benefit.
