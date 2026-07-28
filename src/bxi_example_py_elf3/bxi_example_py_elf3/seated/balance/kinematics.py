"""Small MJCF kinematics helpers used by the seated balance controller."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Mapping, Sequence

import numpy as np

from bxi_example_py_elf3.seated.config import ELF3_JOINT_NAMES
from bxi_example_py_elf3.seated.environment import (
    _body_transform_in_root,
    _optional_vector,
)


class Elf3WholeBodyKinematics:
    """Compute CoM and contact points from the original ELF3 MJCF."""

    def __init__(self, model_path: str, tactile_config: Mapping):
        self.root = ET.parse(model_path).getroot()
        self.inertials = []
        for body in self.root.iter("body"):
            name = body.get("name")
            inertial = body.find("inertial")
            if not name or inertial is None or inertial.get("mass") is None:
                continue
            mass = float(inertial.get("mass"))
            if mass <= 0.0:
                continue
            position = _optional_vector(inertial.get("pos"), 3)
            self.inertials.append((name, mass, position))
        self.total_mass = float(sum(item[1] for item in self.inertials))
        if self.total_mass <= 0.0:
            raise ValueError("ELF3 model contains no positive inertial masses")
        self.patch_config = {
            name: dict(value)
            for name, value in tactile_config["patches"].items()
        }

    @staticmethod
    def joint_mapping(joint_positions: Sequence[float]) -> dict[str, float]:
        values = np.asarray(joint_positions, dtype=np.float64)
        if values.shape != (len(ELF3_JOINT_NAMES),) or not np.all(
            np.isfinite(values)
        ):
            raise ValueError("whole-body kinematics requires 29 finite joints")
        return dict(zip(ELF3_JOINT_NAMES, values.tolist()))

    def center_of_mass(self, joint_positions: Sequence[float]) -> np.ndarray:
        joints = self.joint_mapping(joint_positions)
        weighted = np.zeros(3, dtype=np.float64)
        for body_name, mass, local_position in self.inertials:
            position, rotation = _body_transform_in_root(
                self.root, body_name, joints
            )
            weighted += mass * (position + rotation @ local_position)
        return weighted / self.total_mass

    def com_jacobian(
        self,
        joint_positions: Sequence[float],
        joint_count: int = 15,
        epsilon: float = 1e-5,
    ) -> np.ndarray:
        values = np.asarray(joint_positions, dtype=np.float64)
        jacobian = np.empty((3, joint_count), dtype=np.float64)
        for index in range(joint_count):
            plus = values.copy()
            minus = values.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            jacobian[:, index] = (
                self.center_of_mass(plus) - self.center_of_mass(minus)
            ) / (2.0 * epsilon)
        return jacobian

    def patch_point(
        self,
        patch_name: str,
        local_sensor_point: Sequence[float],
        joint_positions: Sequence[float],
    ) -> np.ndarray:
        patch = self.patch_config[patch_name]
        joints = self.joint_mapping(joint_positions)
        body_position, body_rotation = _body_transform_in_root(
            self.root, str(patch["body"]), joints
        )
        site_position = np.asarray(patch["site_position"], dtype=np.float64)
        sensor_point = np.asarray(local_sensor_point, dtype=np.float64)
        return body_position + body_rotation @ (site_position + sensor_point)

    def patch_transforms(
        self, joint_positions: Sequence[float]
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Cache body transforms for small-offset seated linearization."""

        joints = self.joint_mapping(joint_positions)
        return {
            name: _body_transform_in_root(
                self.root, str(patch["body"]), joints
            )
            for name, patch in self.patch_config.items()
        }

    def support_polygon(
        self,
        contact_state: Mapping,
        joint_positions: Sequence[float] | None = None,
        patch_transforms: Mapping[
            str, tuple[np.ndarray, np.ndarray]
        ] | None = None,
    ) -> np.ndarray:
        if patch_transforms is None and joint_positions is None:
            raise ValueError(
                "support polygon requires joints or cached patch transforms"
            )
        points = []
        for name, patch in contact_state.get("patches", {}).items():
            if name not in self.patch_config or not bool(patch.get("active", False)):
                continue
            polygon = np.asarray(patch.get("polygon_xy", []), dtype=np.float64)
            if polygon.shape != (4, 2):
                continue
            for xy in polygon:
                if patch_transforms is None:
                    point = self.patch_point(
                        name, (xy[0], xy[1], 0.0), joint_positions
                    )
                else:
                    body_position, body_rotation = patch_transforms[name]
                    site_position = np.asarray(
                        self.patch_config[name]["site_position"],
                        dtype=np.float64,
                    )
                    point = body_position + body_rotation @ (
                        site_position + np.asarray([xy[0], xy[1], 0.0])
                    )
                points.append(point[:2])
        if len(points) < 3:
            return np.empty((0, 2), dtype=np.float64)
        return convex_hull(np.asarray(points, dtype=np.float64))


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Return a counter-clockwise 2-D convex hull without repeated endpoint."""

    unique = sorted({(float(item[0]), float(item[1])) for item in points})
    if len(unique) <= 1:
        return np.asarray(unique, dtype=np.float64)

    def cross(origin, first, second):
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def signed_polygon_margin(point: Sequence[float], polygon: np.ndarray) -> float:
    """Signed distance to a counter-clockwise convex polygon boundary."""

    query = np.asarray(point, dtype=np.float64)
    vertices = np.asarray(polygon, dtype=np.float64)
    if query.shape != (2,) or vertices.ndim != 2 or vertices.shape[0] < 3:
        return float("-inf")
    margins = []
    for index in range(vertices.shape[0]):
        start = vertices[index]
        end = vertices[(index + 1) % vertices.shape[0]]
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 1e-12:
            continue
        relative = query - start
        cross_z = edge[0] * relative[1] - edge[1] * relative[0]
        margins.append(float(cross_z / length))
    return min(margins) if margins else float("-inf")
