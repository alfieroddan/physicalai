# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reference wiring for a synchronous VLA, using the existing graph and node APIs."""

from collections.abc import Mapping

from physicalai.capture import Camera
from physicalai.graph import Graph
from physicalai.graph.nodes import CameraNode, RobotActionNode, RobotObservationNode, RobotResource, SyncExecutionNode
from physicalai.inference import InferenceModel
from physicalai.robot import Robot


def vla_graph(
    robot: Robot, cameras: Mapping[str, Camera], model: InferenceModel, *, fps: float = 30, task: str | None = None
) -> Graph:
    """Build one control group. Supply disconnected devices and an already loaded model."""
    graph = Graph()
    control = graph.add_group("control", rate_hz=fps)
    follower = RobotResource(robot)
    state = graph.add_node(RobotObservationNode("state", follower), group=control)
    policy = graph.add_node(SyncExecutionNode("policy", model, camera_names=tuple(cameras), task=task), group=control)
    send = graph.add_node(RobotActionNode("send", follower), group=control)

    graph.connect(state.output("observation"), policy.input("observation"))
    for name, camera in cameras.items():
        capture = graph.add_node(CameraNode(f"camera_{name}", camera), group=control)
        graph.connect(capture.output("frame"), policy.input(name))
    graph.connect(policy.output("action"), send.input("action"))
    return graph
