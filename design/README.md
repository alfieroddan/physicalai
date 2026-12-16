# Physical AI Runtime · Ecosystem design

**Proposal for review** · Start here and read down. Names and Python examples describe the proposed design.

`physicalai` is a Python library you can use **one capability at a time**. A perception engineer can turn an image into depth. A controls engineer can evaluate a walking policy inside an existing controller. Someone with a camera, an arm and an exported policy can run a complete vision-language-action (VLA) loop.

The person building the robot decides how those capabilities work together.

```mermaid
flowchart TB
    subgraph systems["Applications built by users"]
        direction LR
        desk["Bench arm<br/>Python script"]
        ros["Humanoid<br/>ROS 2 nodes"]
        zen["Mobile manipulator<br/>Zenoh peers"]
        native["Existing C++ controller<br/>Python inference worker"]
    end
    subgraph lib["Physical AI Runtime · import what you need"]
        loop["VLA loop<br/>Run one task"]
        vla["VLA execution<br/>Select the next action"]
        depth["Depth<br/>Estimate a depth map"]
        slam["SLAM<br/>Track pose and build a map"]
        rl["RL<br/>Evaluate a policy"]
        camera["Camera<br/>Read a frame"]
        robot["Robot<br/>Read state · send action"]
        model["Inference model<br/>Run an exported model"]
        loop --> camera
        loop --> robot
        loop --> vla
        vla --> model
        depth -.-> model
        rl -.-> model
    end
    desk --> loop
    ros --> depth
    ros --> slam
    ros --> rl
    zen --> vla
    native --> depth
```

Arrows show **who calls whom**, with a few representative imports per application. Dotted arrows are optional: a depth estimator can use an exported neural network or a computer vision algorithm. The library never needs to import a user's application.

## What makes a module atomic?

An atomic module does **one independently useful job**. It can contain other modules. The test is whether its caller can use the result without adopting the rest of our architecture.

| I want to…                    | Give the module…                        | Get back…                                | I decide…                                            |
| ----------------------------- | --------------------------------------- | ---------------------------------------- | ---------------------------------------------------- |
| Capture an image              | A camera connection                     | A frame with capture metadata            | Where to send it                                     |
| Estimate depth                | An RGB image                            | A depth map with explicit interpretation | How to use it for navigation                         |
| Locate a moving camera        | A sequence of calibrated RGB-D frames   | Camera poses, tracking status and a map  | How to locate the robot and respond to lost tracking |
| Run an export                 | Named model inputs                      | Named outputs                            | What the outputs mean for my system                  |
| Evaluate a learned gait       | Body state and desired velocity         | Leg targets                              | When to walk and how to apply them                   |
| Drive a VLA from my own clock | State, images and an instruction        | One action per tick                      | Whether to commit the action                         |
| Run a VLA on a bench arm      | Execution, connected devices and a task | A bounded sequence of robot commands     | When the task starts and what follows                |

### Why include a VLA loop but no humanoid runtime?

A complete VLA loop can often run on **one compute node**. One computer can read the cameras and robot state, run inference and send actions. We can provide that whole loop as a useful Python module without choosing a network architecture for the caller.

A full humanoid system is less likely to fit on one node. Perception, planning, locomotion and manipulation may run on different computers. A general humanoid runtime would have to make decisions about where work runs, how data moves between hosts and what happens when a connection drops.

The distinction is about deployment, not robot type. A humanoid can use a local VLA loop for one arm, and a VLA can use remote inference. We can ship runnable [system blueprints](01-blueprints.md) in `examples/` that show how to connect the modules across hosts while keeping those deployment choices out of `physicalai`.

## Robotics modules we could add

The same design works for learned models and classical robotics algorithms. For example, **simultaneous localization and mapping (SLAM)** needs memory of earlier frames, but it can still be used independently. A recorded walk through a room is enough to build a map.

| Candidate package       | Question it answers                                         | Independently useful result                            |
| ----------------------- | ----------------------------------------------------------- | ------------------------------------------------------ |
| `physicalai.slam`       | Where is the camera as it moves through an unfamiliar room? | A tracked camera pose and a revisable map              |
| `physicalai.mapping`    | Which parts of the floor are clear, occupied or unseen?     | A 2D occupancy grid from positioned depth observations |
| `physicalai.planning`   | How could the robot get from here to the shelf?             | A route through a supplied grid, or no feasible route  |
| `physicalai.pose`       | Where is the tote and which way is it facing?               | Object position and orientation relative to the camera |
| `physicalai.kinematics` | Where is the gripper, and can the arm reach this pose?      | A tool pose or a candidate joint configuration         |

Each row is a separate entry point. A robot with a building map can start at planning. An arm bolted to a bench can use pose estimation and kinematics without any navigation modules. See [how these fit the shelf task](01-blueprints.md#optional-robotics-modules) and [the proposed calls](03-python.md#robotics-interfaces).

### How we choose implementations

- **Check license compatibility first.** What we can include depends on the licenses of the implementation, its dependencies and any model weights. Check that they permit our intended use and distribution before selecting an implementation.
- **Provide an Intel-optimized path.** Where acceleration helps, aim to ship a tuned implementation for Intel hardware. For example, run a depth model through OpenVINO on a supported Intel CPU, GPU or NPU. Measure latency and accuracy on representative workloads to verify the benefit.
- **Include widely used algorithms that support AI pipelines.** A pose model might predict image keypoints, then use OpenCV's `cv2.solvePnP` to recover a 3D pose from those keypoints and known object geometry. Reuse established implementations where they work well. When an algorithm is a good fit for Intel hardware, we can reimplement it behind the same interface and benchmark it against the existing implementation for accuracy and end-to-end performance.

## Where the library ends

| Maintained in `physicalai`                                                     | Composed by the application                                                      | Shown in examples                                            |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Device access, calibration checks, model loading, preprocessing and prediction | Device ownership across processes, task planning, command authority and recovery | A bench script and a walk-to-grasp task                      |
| Local policy state, action chunks and a focused VLA loop                       | Clocks across hosts, message schemas, transport, launch and placement            | ROS 2 nodes, Zenoh peers and a C++ host with a Python worker |

A ROS-backed camera can be a useful adapter: it turns an image subscription into `read_latest()`. A node that already has the image can pass a plain array straight to the depth estimator. Likewise, the VLA loop calls execution directly. There is no generic action-source layer.

## Read the design top down

| Layer                                         | Design question                                                        |
| --------------------------------------------- | ---------------------------------------------------------------------- |
| 1 · [System blueprints](01-blueprints.md)     | How do applications combine `physicalai` modules into working systems? |
| 2 · [Loops and control](02-loops.md)          | Who owns the clock, the queue and the right to send an action?         |
| 3 · [Python interfaces](03-python.md)         | What do I import, pass in and get back?                                |
| 4 · [Runtime architecture](04-runtime-fit.md) | What exists today, what is atomic, and how could the package evolve?   |

**First design decision:** can an existing robot adopt only depth estimation, then add a walking policy, then add manipulation, without ever giving `physicalai` control of the whole robot? The next layer traces that path.
