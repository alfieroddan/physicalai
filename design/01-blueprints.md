# 1 · System blueprints

[Ecosystem](README.md) → **System blueprints** → [Loops and control](02-loops.md)

A blueprint shows how an application can combine `physicalai` modules with its own hardware, middleware and control logic. The first three blueprints use the same humanoid task so you can compare what changes across deployments.

Runnable versions belong in `examples/`. For example, a Zenoh demo could include an onboard program, a GPU worker and instructions for starting both. The example would choose the hosts, message formats and routing. The same Python modules would also work together on a single computer.

## One humanoid, three architectures

**Task: walk to a shelf, stop and pick up the blue tote.** The robot already has a whole-body controller. Its owner wants to add depth estimation, learned locomotion and language-guided manipulation independently.

### The task before choosing middleware

```mermaid
flowchart LR
    head["Head RGB"] --> depth["Depth model"]
    depth -->|metric depth| plan["Navigation planner"]
    plan -->|desired velocity| walk["RL gait policy"]
    body["Body state"] --> walk
    walk -->|leg targets| ctrl["Whole-body controller"]
    task["Task supervisor"] -->|walk goal| plan
    ctrl -->|stable stance| task
    task -->|grasp instruction| reach["VLA execution"]
    wrist["Wrist RGB + arm state"] --> reach
    reach -->|arm targets| ctrl
    ctrl --> robot["Robot hardware"]
    classDef pai fill:#dcfce7,stroke:#15803d,color:#14532d
    class depth,walk,reach pai
```

Green boxes are the **three independent `physicalai` calls**. The rest belongs to this robot. Arrows here and below carry data. The blocks can run at different rates; the drawing is not a sequential pipeline.

1. **See.** The depth model processes a head image. The planner uses the calibrated view and metric depth to choose a route. An estimator that produces relative depth alone cannot replace it here.
2. **Walk.** On each gait tick the policy consumes current body state and a desired velocity. The controller checks the proposed leg targets and maintains balance. It need not wait for another camera frame on every tick.
3. **Reach.** The supervisor waits for confirmed stable stance, then starts a grasp episode. The VLA proposes arm targets while the controller maintains stance. Only the controller writes to hardware. A change of task invalidates any remaining grasp actions.

Each addition has a useful stopping point. With depth alone the team can display a single depth image. With gait but no VLA it can walk to the shelf. With the robot already positioned, the team can develop grasping without running navigation.

### Optional robotics modules

Suppose the team now wants to visit an **unmapped room**. Expand the navigation box above. The team can adopt any of the green modules independently, keeping its existing route follower and gait controller.

```mermaid
flowchart LR
    frames["Calibrated head RGB-D"] --> slam["RGB-D SLAM"]
    slam -->|positioned keyframes| grid["Occupancy mapping"]
    slam -->|camera pose| base["Compute base pose"]
    neck["Head joint angles"] --> base
    base -->|start| plan["Grid planner"]
    grid --> plan
    goal["Shelf approach goal"] --> plan
    plan -->|waypoints| follow["Route follower"]
    follow -->|desired velocity| walk["RL gait policy"]
    classDef pai fill:#dcfce7,stroke:#15803d,color:#14532d
    class slam,grid,plan,walk pai
```

**Turning the head is not walking.** SLAM tracks the head camera. The application combines its pose with the calibrated camera mount and neck kinematics at capture time to locate the robot base. It supplies an approach goal in the same map frame. The grid planner returns a floor route; the robot's controller still decides where to place each foot.

**At the shelf**, the team can also check reachability before starting the VLA. A 6D pose estimator locates the tote in a wrist image. The application selects a grasp relative to the tote and transforms it into the arm's base frame. Inverse kinematics checks for a joint solution. If none is found, the supervisor can choose a different grasp or approach position. This check can run against a recorded scene without moving the arm.

### A · ROS 2 — add a model inside a node

The robot already publishes images and state. Keep its drivers, message types and controller. Load each model once in the node that uses it.

```mermaid
flowchart LR
    subgraph perception["Perception computer"]
        rgb["Head camera node"] -->|/head/rgb| d["Depth node<br/>DepthModel"]
        d -->|/head/depth| nav["Navigation<br/>Mapping, planning and following"]
        rgb -->|/head/rgb| loc["SLAM node<br/>RGBDSLAM"]
        d -->|/head/depth| loc
        loc -->|camera pose and map| nav
        w["Wrist camera node"] -->|/wrist/rgb| v["Grasp node<br/>SyncExecution"]
    end
    subgraph onboard["Control computer"]
        nav -->|/cmd_vel| g["Gait node<br/>LocomotionPolicy"]
        s["State estimator"] -->|/body/state| g
        s -->|/head/joints| nav
        s -->|/arm/state| v
        g -->|/targets/legs| c["Whole-body controller"]
        v -->|/targets/arm| c
    end
```

The depth node is a complete first integration. Only the middle line of its callback needs the library:

```python
def on_head_image(msg):
    rgb = decode_rgb(msg)
    result = depth(rgb)
    publish_metric_depth(result, header=msg.header)
```

The depth node checks units and preserves the source timestamp and optical frame. The SLAM node pairs each RGB image with its matching depth image and calls `slam.track` once per pair. The gait node uses its own timer. The grasp node steps the policy only during a grasp episode. ROS owns executors, topic names, QoS and lifecycle. No Python camera or robot driver is required here.

### B · Zenoh — move the expensive work off the robot

The team has an onboard computer and a nearby GPU workstation. Keep gait and command authority onboard. Move depth and grasp inference to the workstation. Send the planner's compact velocity request back instead of streaming a full depth map back.

```mermaid
flowchart LR
    subgraph robot["Onboard peer"]
        inputs["Camera + state sampling"]
        gait["Gait timer<br/>LocomotionPolicy"]
        gate["Supervisor + whole-body controller"]
        inputs -->|body state| gait
        gait -->|leg targets| gate
    end
    subgraph gpu["GPU peer"]
        dp["DepthModel + RGBDSLAM<br/>Mapping, planning and following"]
        grasp["Grasp worker<br/>SyncExecution"]
    end
    inputs -->|h1/head/rgb| dp
    dp -->|h1/nav/velocity| gait
    inputs -->|h1/grasp/observation| grasp
    gate -->|h1/grasp/task| grasp
    grasp -->|h1/grasp/target| gate
```

The GPU peer keeps one SLAM instance per camera stream and processes frames in capture order. The application sends the corresponding head joint sample with each image so it can recover the base pose. Only velocity requests need to come back for walking.

The application chooses Zenoh keys, encoding and freshness rules. For example, the onboard peer tags a grasp observation with an episode and sequence number. The GPU peer returns those identifiers with the proposal. The onboard peer can reject an old episode or expired observation using its own send-time record, without comparing monotonic clocks on two machines.

```python
def on_gait_tick():
    velocity = planner_requests.require_fresh()
    targets = gait(estimator.body_state(), velocity)
    controller.propose_legs(targets)
```

If requests expire, the onboard supervisor handles the loss of navigation input. The gait policy has no knowledge of Zenoh or network recovery. Moving the planner back onboard changes the data sent over the link, not the depth or gait interface.

### C · Custom C++ — keep the native control loop

The manufacturer already runs an estimator, gait controller and servo loop in C++. Start with just depth. A Python worker on the same machine reads a shared-memory image and writes a result. The native loop never calls Python or waits for inference.

```mermaid
flowchart LR
    subgraph cpp["Existing C++ process"]
        src["Camera acquisition"]
        plan["Planner"] --> ctrl["Gait + whole-body controller"]
        ctrl --> hw["Hardware"]
    end
    subgraph py["Application's Python worker"]
        worker["Read frame → DepthModel → write result"]
    end
    src -->|shared RGB slot + frame ID| worker
    worker -->|depth slot + frame ID + units| plan
```

```python
def process_frame(slot):
    with slot.borrow_rgb() as frame:
        result = depth(frame.rgb)
        results.write(frame.id, result.values, result.units)
```

The application keeps the input buffer valid until the read completes, defines the memory layout and decides what happens if the worker falls behind. The worker can later host a grasp policy using the same request/result pattern. The native gait implementation can stay in place indefinitely. This example uses the Python package through a process seam; it assumes no C++ bindings.

### What actually changed?

|                                             | ROS 2            | Zenoh              | Custom C++                 |
| ------------------------------------------- | ---------------- | ------------------ | -------------------------- |
| Who invokes depth?                          | Image callback   | Remote peer        | Local worker               |
| What does it call?                          | `depth(rgb)`     | `depth(rgb)`       | `depth(rgb)`               |
| Where is localization?                      | SLAM node        | Stateful GPU peer  | Existing native estimator  |
| Who ticks gait?                             | Gait node timer  | Onboard peer       | Existing native controller |
| Who accepts targets?                        | Robot controller | Onboard controller | Native controller          |
| What does the library know about transport? | Nothing          | Nothing            | Nothing                    |

The examples use application helpers such as `decode_rgb`, `controller` and `slot`. Their implementation is deliberately specific to each deployment. **The reusable seam is the local call.**

Next: [When should the application give the library a clock and a robot?](02-loops.md)
