# Monitoring and interrupting a graph from ROS or Studio

**Host integration proposal.** Embed Runtime inside a ROS 2 node or Studio backend as a Python library. The host chooses which sensor values to expose, what can command the robot and when to stop. Runtime should work without ROS or Studio installed. Monitoring a target must not grant an observer authority to replace it.

## Components in a ROS deployment (C4)

```mermaid
C4Component
    System_Ext(sensors, "ROS sensor publishers", "Publish frames and joint state")
    System_Ext(controller, "Follower controller", "Accepts authorized targets and confirms hold")
    Container_Boundary(host, "ROS application process") {
        Component(ros, "ROS node", "Host callbacks", "Subscriptions, status and cancellation")
        Component(inputs, "Sensor adapters", "Graph source nodes", "Snapshot latest typed observations")
        Component(run, "Runtime", "Graph executor", "Runs policy and owns its run handle")
        Component(tap, "Monitor tap", "Graph sink node", "Publishes latest requested target for display")
        Component(send, "Command adapter", "Graph sink node", "Submits targets under current run authority")
    }
    Rel(sensors, ros, "Stamped measurements", "ROS topics")
    Rel(ros, inputs, "Updates local caches")
    Rel(inputs, run, "Frame and RobotObservation")
    Rel(ros, run, "Start and cooperative stop")
    Rel(run, tap, "Fan out policy.action")
    Rel(run, send, "Current tick target")
    Rel(send, controller, "Run-scoped command and hold protocol")
```

The ROS node and a Runtime `Node` have different jobs. The former participates in middleware; the latter is called by the graph scheduler. The ROS callback thread should validate joint order/units, convert image encoding, preserve acquisition timestamp and clock domain, then publish an owned sample into a synchronized cache. A graph source snapshots that cache without waiting for the next callback. Return no output until a required measurement exists. A `30 Hz` group reading a `10 Hz` topic can reuse a frame; ROS QoS and graph freshness are separate choices. If clocks are not comparable, report unavailable age rather than subtracting unrelated timestamps.

## Monitor a port without changing the action path

This example uses today's `Node` interface. `latest` is a host-supplied synchronized slot; its `publish` replaces one value without waiting for a browser or ROS subscriber. The host can publish from a timer at its own rate.

```python
import numpy as np
from physicalai.graph import Node

class TargetMonitor(Node):
    inputs = {"action": np.ndarray}

    def __init__(self, latest):
        super().__init__("target_monitor")
        self.latest = latest

    def __call__(self, action: np.ndarray) -> None:
        self.latest.publish(action.copy())

# In a custom graph builder, alongside the policy and the command sink:
monitor = graph.add_node(TargetMonitor(latest), group=control)
graph.connect(policy.output("action"), monitor.input("action"))
```

Keep the existing `policy.action → send.action` edge. The tap runs in-group, so it only sees newly emitted actions; copying and publication count against the control budget. The UI can miss intermediate targets by design. Use the measured-state port to observe motion, the sink/controller acknowledgment to observe accepted commands, and a trace to inspect scheduling. A port tap proves none of the other three. For every demonstration row use the [paired recording design](studio-recording-teleop.md) instead of a latest-value monitor. Use stable local names via `graph.nodes` and `node.ports`; no live insertion or global graph registry is required.

## Run cancellation is not a robot stop acknowledgment

Bind each host goal or UI session to a **specific run handle**. A ROS action server can use its goal ID; Studio can use its run ID. Start and cancel callbacks must return promptly so sensor delivery and status keep working. If the ROS executor does not run asyncio, bridge the awaitable operations to a host-managed event loop; do not block the ROS spin thread waiting for `ready()` or `wait()`.

```python
# Proposed graph backend inside the host; graph contains host-owned I/O adapters.
handle = GraphRuntime(graph=graph).start(trace=True)
await handle.ready()     # Report ready to the host; no first-command guarantee.
# In the cancel callback for this particular goal:
handle.stop()            # Acknowledge the request, not completion.
# In the lifecycle task, also watching for spontaneous failure:
await handle.wait()
await follower_owner.hold()  # Confirm no pending controller target from this run.
```

| Host event                                     | Required behavior                                                                                                                                                                                                                        |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cancel during setup or inference               | Request stop even before readiness. Report stopping; wait for cooperative completion. Native inference has no bounded interruption time.                                                                                                 |
| Take over with teleop                          | Serialize transitions, retire the policy's command authority, wait for cleanup and confirmed hold before starting teleop on the same connected devices. Publish teleop-ready only after its handle is ready.                             |
| A command was already queued outside the graph | At actual dispatch reject a retired run ID. Flush pending interpolation and hold at measured state. If the external controller lacks fencing/hold acknowledgment, merely stopping a ROS publisher cannot provide this handoff guarantee. |
| Node fails or controller stops responding      | Report the failed stage; request hold where possible. Do not start a replacement that could race an unknown command owner. A stale cancellation can only affect the handle it names.                                                     |

Observers can come and go on the host's exported channels. Whether a client disconnect cancels a goal is application policy. Runtime still owns orderly cleanup of its workers. In Studio the same roles can be filled by WebSocket preview, environment feeds and the existing or a new follower owner. No web request, dataset writer or ROS callback belongs on the control tick merely because it consumes a value.

## Integration and acceptance

First implement caches, sources and a command sink as application nodes, test them in one process, then add monitoring and lifecycle callbacks. Use asynchronous cancellation with a deliberately stalled fake policy to distinguish request, cleanup and confirmed hold. Inject late goal cancellation, queued commands, stale/missing sensor messages and a slow or disconnected observer. Verify a new run never dispatches an old target, the observer cannot switch control, preview survives handoff, and failure to confirm hold never reports successful takeover. Test the transport mapping in the host integration; Runtime's unit tests should not import `rclpy` or start a ROS daemon.
