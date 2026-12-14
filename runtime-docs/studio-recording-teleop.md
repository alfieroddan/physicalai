# Studio: human demonstrations without interrupting teleop

**Integration design.** An operator should be able to connect the environment, move the leader, record two demonstrations separated by unrecorded motion, and save or discard either episode. Only enabling or disabling control changes who drives. Runtime supplies device interfaces, nodes and scheduling. Studio owns the UI, device claims, target mapping, episode lifecycle, task and persistence.

## Current path and proposed components (C4)

Today the Environment backend connects the leader and holds camera and follower workers. A teleop thread publishes a target and due time to the store; the follower worker interpolates and calls the driver. UI preview and the dataset worker sample latest values independently. Switching controls discards an open episode, joins the old control and holds the follower. This design does not require the existing store, threads or processes.

```mermaid
C4Component
    Container_Boundary(app, "Studio application") {
        Component(ui, "Pane handlers", "Studio", "Environment, Recording and Deployment commands")
        Component(env, "Environment owner", "Studio", "Owns feeds, driver access and hold")
        Component(loop, "Teleop control group", "Runtime graph", "Maps leader state and submits a target")
        Component(tap, "Episode tap", "Studio Node", "Pairs named frames, measured state and target")
        Component(writer, "Dataset writer", "Studio", "Orders rows and persists or discards episodes")
    }
    Rel(ui, env, "Connect and preview")
    Rel(ui, tap, "Begin or end an episode")
    Rel(env, loop, "Leader and follower observations")
    Rel(loop, env, "Submit target for active run")
    Rel(loop, tap, "Same tick inputs and target")
    Rel(tap, writer, "Owned complete rows in order")
```

## Device, run and episode lifetimes

| Operator event        | Backend action                                                                                                                      | Completion means                                                                                    |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Load environment      | Open devices once; publish current measured state and named RGB frames.                                                             | Preview is available without a command graph.                                                       |
| Enable teleop         | Start a custom graph on the existing feeds and command sink. Validate leader/follower joint ordering and startup approach behavior. | Setup succeeded; one run may command.                                                               |
| Record                | Validate compatible dataset, task, camera schema and ready human teleop. Open the tap at a tick boundary.                           | The next eligible complete tick belongs to this episode.                                            |
| Save / Discard        | Close row admission at a tick boundary. Finish the writer operation.                                                                | Saved means persistence succeeded; discarded rows cannot enter the next episode. Teleop still runs. |
| Stop or change source | Stop accepting rows, resolve any interrupted episode in Studio, stop the run and confirm hold.                                      | No old target can dispatch; preview stays live.                                                     |

Keep one hardware reader per device. A run can attach a fresh `SharedCamera.from_publisher(...)` subscriber while Studio keeps its own subscription alive, or sample an in-process feed. With an already-connected follower supply a Studio node that reads the owner's measured state and a node that submits targets to it. Do not wrap its live driver in a new `RobotResource`. Direct standalone examples acquire disconnected plugins instead.

## What goes in a row?

```text
leader joints → map to follower joints → target ─┬→ submit to follower owner
                                                 └→ episode tap → writer
measured follower state + RGB by camera name ────────────▲
```

For example, if the leader requests `[0.8]` while the follower measures `[0.5]`, `action` is `[0.8]` and `observation.state` is `[0.5]`. The physical driver might receive an interpolated `[0.6]`; that is neither label. Include `observation.images.wrist`, `observation.images.front` and the episode task. In the paired design, sample observations and map the target in one group at the dataset rate, or select whole control ticks for a lower rate. A cached frame may have an older capture time: pairing identifies the sample used, not simultaneous exposure. The Studio team decides age/skew limits, skipped-tick policy and what to report to the operator.

An idle tap needs no dataset and copies no images. Once active, transfer complete rows with owned buffers through a bounded FIFO to the writer. A slower scheduled node reading latest values would silently miss rows. Apply episode commands at tick boundaries even when the recorder has no row. In-group feed readers may publish nothing; missing a recording input must not gate leader → target → send. On queue overflow, camera loss or storage failure, surface an episode error rather than saving an apparently complete demonstration. Do not block Stop on a large file copy; join the writer before releasing dataset resources or reporting Save success. Match commands to the run and episode IDs so a delayed Discard cannot clear a newer episode.

## Reuse and implementation sequence

[teleop.py](teleop.py) implements the leader mapping and exposes the target port. [record.py](record.py) reuses the wiring to produce LeRobot rows with copied arrays. They run today on the bounded graph executor; the recording example records the entire run inline. Start integration with the existing nodes, replacing only device endpoints with environment adapters. Add the Studio episode gate and writer next, then connect the three panes to confirmed state rather than constructing one executor per pane. Opening Recording while already in teleop needs no restart. After a policy deployment, use [orderly takeover](graph-monitoring-ros.md) before enabling human recording; a policy rollout or DAgger intervention is not a demonstration in this design.

**Acceptance:** use distinct leader/follower values and two labeled cameras. Run Record → Save → unrecorded motion → Record → Discard without a second driver connection or a second startup approach. Reload the dataset and check only the first interval, its task and correctly paired rows. Repeat with a missing frame, slow writer, duplicate Stop, late Discard and failed Save. Check UI acknowledgment and the follower command log independently: an episode failure alone must not switch the action source.
