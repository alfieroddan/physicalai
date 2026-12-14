# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Record a human teleop demonstration: follower state and RGB paired with the leader target."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from teleop import wire_teleop

from physicalai.capture import Camera, Frame
from physicalai.graph import Graph, Node
from physicalai.graph.nodes import CameraNode, RobotObservationNode, RobotResource
from physicalai.robot import Robot, RobotObservation


def create_dataset(
    root: Path, joint_names: Sequence[str], camera_shapes: Mapping[str, tuple[int, int, int]], *, fps: int = 30
) -> LeRobotDataset:
    """Create a new dataset. Each camera shape is (height, width, channels)."""
    joints = {"dtype": "float32", "shape": (len(joint_names),), "names": list(joint_names)}
    features = {"observation.state": joints.copy(), "action": joints.copy()}
    for name, shape in camera_shapes.items():
        features[f"observation.images.{name}"] = {"dtype": "image", "shape": shape, "names": ["height", "width", "channels"]}
    return LeRobotDataset.create(repo_id=f"local/{root.name}", root=root, fps=fps, features=features, use_videos=False)


class RecordingNode(Node):
    def __init__(self, dataset: LeRobotDataset, task: str, cameras: Sequence[str]) -> None:
        ports = {name: Frame for name in cameras}
        if ports.keys() & {"action", "observation", "self"}:
            raise ValueError("Camera names must not shadow recording node inputs")
        super().__init__("record", inputs={"observation": RobotObservation, "action": np.ndarray, **ports})
        self.dataset = dataset
        self.task = task

    def __call__(self, observation: RobotObservation, action: np.ndarray, **frames: Frame) -> None:
        row = {
            "observation.state": observation.joint_positions.astype(np.float32, copy=True),
            "action": action.astype(np.float32, copy=True),
            "task": self.task,
        }
        for name, frame in frames.items():
            row[f"observation.images.{name}"] = frame.data.copy()
        self.dataset.add_frame(row)


def recording_graph(
    leader: Robot,
    follower: Robot,
    cameras: Mapping[str, Camera],
    *,
    task: str,
    dataset: LeRobotDataset,
) -> Graph:
    """Read follower and cameras, then send and record the same operator target."""
    graph = Graph()
    tick = graph.add_group("control", rate_hz=dataset.fps)
    resource = RobotResource(follower)
    state = graph.add_node(RobotObservationNode("state", resource), group=tick)
    names = list(cameras)
    record = graph.add_node(RecordingNode(dataset, task, names), group=tick)

    graph.connect(state.output("observation"), record.input("observation"))
    for name, camera in cameras.items():
        capture = graph.add_node(CameraNode(f"camera_{name}", camera), group=tick)
        graph.connect(capture.output("frame"), record.input(name))
    target = wire_teleop(graph, tick, leader, follower, resource)
    graph.connect(target.output("action"), record.input("action"))
    return graph
