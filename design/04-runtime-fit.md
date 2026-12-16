# 4 · Runtime architecture

[Python interfaces](03-python.md) → **Runtime architecture** → [Ecosystem](README.md)

## 1 · The library today

This map covers all ten packages in [`physicalai`](../runtime/src/physicalai/), grouping related classes by responsibility. **Green** means the capability is useful on its own. **Red** means it depends on the application model built around `RobotRuntime`.

![Current library: RobotRuntime, action sources, runtime callbacks and the run command are red. Reusable class families are green.](diagrams/runtime-today.svg)

## 2 · What remains if we remove the red layer?

The application owns the loop. It can use the existing camera, robot, execution and inference modules directly. `RobotRuntime`, `ActionSource`, `PolicySource` and `TeleopSource` drop out, along with the session callbacks and launch path tied to them.

![An application calls the existing camera, execution and robot modules. Execution calls inference and queues the result.](diagrams/runtime-retained.svg)

This is a proposed simplification of **today's code**. Arrows show one way to compose it. A caller that needs only inference can start at `InferenceModel`.

## 3 · Proposed package tree

Both columns branch from `runtime/src/physicalai/`. **Green** marks existing packages and **blue** marks new or reorganized packages. The labels beside files show the main classes and functions they define.

![Proposed physicalai file tree. The vla package contains loop.py and execution/ alongside separate robot, camera, inference, RL, depth, robotics and supporting packages.](diagrams/runtime-proposed.svg)

For example, `vla/loop.py` defines `VLALoop` and `vla/execution/sync.py` defines `SyncExecution`. `vla/__init__.py` exposes both through `from physicalai.vla import VLALoop, SyncExecution`. Runnable [system blueprints](01-blueprints.md) live outside the package in `runtime/examples/`.
