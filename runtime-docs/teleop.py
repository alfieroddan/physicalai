# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One group: read the leader, then command a position-controlled follower."""

from time import monotonic

import numpy as np

from physicalai.graph import Graph, Group, Node
from physicalai.graph.nodes import RobotObservationNode, RobotResource
from physicalai.robot import Robot, RobotObservation


class LeaderTarget(Node):
    inputs = {"leader": RobotObservation}
    outputs = {"action": np.ndarray}

    def __call__(self, leader: RobotObservation) -> dict[str, np.ndarray]:
        return {"action": leader.joint_positions.copy()}


class FollowLeader(Node):
    inputs = {"action": np.ndarray}

    def __init__(self, follower: RobotResource, *, period_s: float, grace_s: float) -> None:
        super().__init__("follow")
        self.resource = follower
        self.period_s = period_s
        self.grace_s = grace_s

    def setup(self) -> None:
        self.robot = self.resource.acquire()
        self.grace_until: float | None = None

    def __call__(self, action: np.ndarray) -> None:
        now = monotonic()
        if self.grace_until is None:
            self.grace_until = now + self.grace_s
        # Give the follower time to reach the leader's initial pose.
        goal_time = max(self.period_s, self.grace_until - now)
        self.robot.send_action(action, goal_time=goal_time)

    def stop(self) -> None:
        self.resource.release()


def wire_teleop(graph: Graph, tick: Group, leader: Robot, follower: Robot, resource: RobotResource,
                *, grace_s: float = 1.0) -> LeaderTarget:
    """Expose the operator target to other consumers in this group."""
    if leader.joint_names != follower.joint_names:
        raise ValueError("Leader and follower joint names must match in order")
    if tick.rate_hz <= 0 or grace_s < 0:
        raise ValueError("fps must be positive and grace_s non-negative")

    read = graph.add_node(RobotObservationNode("leader", RobotResource(leader)), group=tick)
    target = graph.add_node(LeaderTarget("target"), group=tick)
    follow = graph.add_node(FollowLeader(resource, period_s=1 / tick.rate_hz, grace_s=grace_s), group=tick)
    graph.connect(read.output("observation"), target.input("leader"))
    graph.connect(target.output("action"), follow.input("action"))
    return target


def teleop_graph(leader: Robot, follower: Robot, *, fps: float = 30, grace_s: float = 1.0) -> Graph:
    """Use a follower driver that honors goal_time; supply disconnected robots."""
    graph = Graph()
    tick = graph.add_group("teleop", rate_hz=fps)
    wire_teleop(graph, tick, leader, follower, RobotResource(follower), grace_s=grace_s)
    return graph
