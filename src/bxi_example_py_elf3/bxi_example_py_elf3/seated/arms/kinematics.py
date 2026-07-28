"""Lightweight ELF3 arm kinematics for the seated workcell demo."""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
from typing import Mapping, Sequence

import numpy as np

from bxi_example_py_elf3.seated.config import ELF3_JOINT_NAMES
from bxi_example_py_elf3.seated.environment import _body_transform_in_root


ARM_JOINT_NAMES = {
    "left": ELF3_JOINT_NAMES[15:22],
    "right": ELF3_JOINT_NAMES[22:29],
}
END_EFFECTOR_BODIES = {
    "left": "l_wrist_z_link",
    "right": "r_wrist_z_link",
}
END_EFFECTOR_OFFSETS = {
    "left": np.array([0.11, -0.01, 0.0], dtype=np.float64),
    "right": np.array([0.11, 0.01, 0.0], dtype=np.float64),
}


@dataclass(frozen=True)
class ArmIKResult:
    joint_positions: np.ndarray
    achieved_position: np.ndarray
    target_position: np.ndarray
    position_error: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class ArmPoseIKResult:
    joint_positions: np.ndarray
    achieved_position: np.ndarray
    achieved_rotation: np.ndarray
    target_position: np.ndarray
    target_rotation: np.ndarray
    position_error: float
    orientation_error: float
    iterations: int
    converged: bool


class Elf3ArmKinematics:
    """Position IK using a finite-difference Jacobian and damped least squares."""

    def __init__(self, model_path: str, joint_margin_rad: float = math.radians(5.0)):
        self.model_path = str(model_path)
        self.root = ET.parse(model_path).getroot()
        self.joint_margin_rad = float(joint_margin_rad)
        if self.joint_margin_rad < 0.0:
            raise ValueError("joint margin must be non-negative")
        self.joint_limits = self._load_arm_joint_limits()

    def _load_arm_joint_limits(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        elements = {
            joint.get("name"): joint
            for joint in self.root.iter("joint")
            if joint.get("name")
        }
        result = {}
        for side, names in ARM_JOINT_NAMES.items():
            low = []
            high = []
            for name in names:
                joint = elements.get(name)
                if joint is None or not joint.get("range"):
                    raise ValueError(f"arm joint range missing from model: {name}")
                joint_low, joint_high = (
                    float(value) for value in joint.get("range").split()
                )
                safe_low = joint_low + self.joint_margin_rad
                safe_high = joint_high - self.joint_margin_rad
                if safe_low >= safe_high:
                    raise ValueError(f"arm joint has no safe range: {name}")
                low.append(safe_low)
                high.append(safe_high)
            result[side] = (
                np.asarray(low, dtype=np.float64),
                np.asarray(high, dtype=np.float64),
            )
        return result

    def forward_pose(
        self, side: str, joint_positions: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        self._validate_side(side)
        q = np.asarray(joint_positions, dtype=np.float64)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("arm joint positions must contain seven finite values")
        joint_values = {name: 0.0 for name in ELF3_JOINT_NAMES}
        joint_values.update(dict(zip(ARM_JOINT_NAMES[side], q.tolist())))
        position, rotation = _body_transform_in_root(
            self.root,
            END_EFFECTOR_BODIES[side],
            joint_values,
        )
        return position + rotation @ END_EFFECTOR_OFFSETS[side], rotation

    def forward_position(self, side: str, joint_positions: Sequence[float]) -> np.ndarray:
        return self.forward_pose(side, joint_positions)[0]

    def solve_pose(
        self,
        side: str,
        target_position: Sequence[float],
        target_rotation: Sequence[Sequence[float]],
        seed: Sequence[float],
        *,
        reference: Sequence[float] | None = None,
        position_tolerance: float = 0.01,
        orientation_tolerance: float = math.radians(5.0),
        max_iterations: int = 250,
        damping: float = 0.035,
        step_limit: float = 0.10,
        posture_gain: float = 0.06,
        orientation_weight: float = 0.25,
    ) -> ArmPoseIKResult:
        """Solve position and orientation while retaining 7-DoF redundancy."""

        self._validate_side(side)
        target = np.asarray(target_position, dtype=np.float64)
        rotation_target = np.asarray(target_rotation, dtype=np.float64)
        q = np.asarray(seed, dtype=np.float64).copy()
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("IK target must contain three finite values")
        if rotation_target.shape != (3, 3) or not np.all(
            np.isfinite(rotation_target)
        ):
            raise ValueError("IK target rotation must be a finite 3x3 matrix")
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("IK seed must contain seven finite values")
        if min(
            position_tolerance,
            orientation_tolerance,
            damping,
            step_limit,
            orientation_weight,
        ) <= 0.0 or max_iterations <= 0:
            raise ValueError("pose IK parameters must be positive")

        low, high = self.joint_limits[side]
        q = np.clip(q, low, high)
        q_reference = q.copy() if reference is None else np.asarray(
            reference, dtype=np.float64
        ).copy()
        if q_reference.shape != (7,) or not np.all(np.isfinite(q_reference)):
            raise ValueError("IK reference must contain seven finite values")
        q_reference = np.clip(q_reference, low, high)

        position_error = float("inf")
        orientation_error = float("inf")
        iteration = 0
        for iteration in range(1, max_iterations + 1):
            achieved_position, achieved_rotation = self.forward_pose(side, q)
            position_delta = target - achieved_position
            rotation_delta = _rotation_vector(
                rotation_target @ achieved_rotation.T
            )
            position_error = float(np.linalg.norm(position_delta))
            orientation_error = float(np.linalg.norm(rotation_delta))
            if (
                position_error <= position_tolerance
                and orientation_error <= orientation_tolerance
            ):
                break

            jacobian = self._finite_difference_pose_jacobian(side, q)
            weighted_jacobian = jacobian.copy()
            weighted_jacobian[3:] *= orientation_weight
            weighted_error = np.concatenate(
                (position_delta, orientation_weight * rotation_delta)
            )
            regularized = (
                weighted_jacobian @ weighted_jacobian.T
                + damping * damping * np.eye(6)
            )
            jacobian_pinv = weighted_jacobian.T @ np.linalg.solve(
                regularized, np.eye(6)
            )
            primary_step = jacobian_pinv @ weighted_error
            nullspace = np.eye(7) - jacobian_pinv @ weighted_jacobian
            posture_step = nullspace @ (q_reference - q)
            delta = primary_step + posture_gain * posture_step
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > step_limit:
                delta *= step_limit / delta_norm
            q = np.clip(q + delta, low, high)

        achieved_position, achieved_rotation = self.forward_pose(side, q)
        position_error = float(np.linalg.norm(target - achieved_position))
        orientation_error = float(
            np.linalg.norm(_rotation_vector(rotation_target @ achieved_rotation.T))
        )
        return ArmPoseIKResult(
            joint_positions=q,
            achieved_position=achieved_position,
            achieved_rotation=achieved_rotation,
            target_position=target,
            target_rotation=rotation_target,
            position_error=position_error,
            orientation_error=orientation_error,
            iterations=iteration,
            converged=(
                position_error <= position_tolerance
                and orientation_error <= orientation_tolerance
            ),
        )

    def solve_position(
        self,
        side: str,
        target_position: Sequence[float],
        seed: Sequence[float],
        *,
        reference: Sequence[float] | None = None,
        tolerance: float = 0.005,
        max_iterations: int = 250,
        damping: float = 0.035,
        step_limit: float = 0.12,
        posture_gain: float = 0.08,
    ) -> ArmIKResult:
        self._validate_side(side)
        target = np.asarray(target_position, dtype=np.float64)
        q = np.asarray(seed, dtype=np.float64).copy()
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("IK target must contain three finite values")
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("IK seed must contain seven finite values")
        if tolerance <= 0.0 or max_iterations <= 0 or damping <= 0.0:
            raise ValueError("IK solver parameters must be positive")

        low, high = self.joint_limits[side]
        q = np.clip(q, low, high)
        q_reference = (
            q.copy()
            if reference is None
            else np.asarray(reference, dtype=np.float64).copy()
        )
        if q_reference.shape != (7,) or not np.all(np.isfinite(q_reference)):
            raise ValueError("IK reference must contain seven finite values")
        q_reference = np.clip(q_reference, low, high)

        achieved = self.forward_position(side, q)
        error_norm = float(np.linalg.norm(target - achieved))
        iteration = 0
        for iteration in range(1, max_iterations + 1):
            achieved = self.forward_position(side, q)
            error = target - achieved
            error_norm = float(np.linalg.norm(error))
            if error_norm <= tolerance:
                break

            jacobian = self._finite_difference_jacobian(side, q)
            regularized = (
                jacobian @ jacobian.T + damping * damping * np.eye(3)
            )
            jacobian_pinv = jacobian.T @ np.linalg.solve(
                regularized,
                np.eye(3),
            )
            primary_step = jacobian_pinv @ error
            nullspace = np.eye(7) - jacobian_pinv @ jacobian
            posture_step = nullspace @ (q_reference - q)
            delta = primary_step + posture_gain * posture_step
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > step_limit:
                delta *= step_limit / delta_norm
            q = np.clip(q + delta, low, high)

        achieved = self.forward_position(side, q)
        error_norm = float(np.linalg.norm(target - achieved))
        return ArmIKResult(
            joint_positions=q,
            achieved_position=achieved,
            target_position=target,
            position_error=error_norm,
            iterations=iteration,
            converged=error_norm <= tolerance,
        )

    def _finite_difference_jacobian(
        self, side: str, joint_positions: np.ndarray, epsilon: float = 1e-5
    ) -> np.ndarray:
        jacobian = np.empty((3, 7), dtype=np.float64)
        low, high = self.joint_limits[side]
        for index in range(7):
            plus = joint_positions.copy()
            minus = joint_positions.copy()
            plus[index] = min(high[index], plus[index] + epsilon)
            minus[index] = max(low[index], minus[index] - epsilon)
            denominator = plus[index] - minus[index]
            if denominator <= 0.0:
                jacobian[:, index] = 0.0
                continue
            jacobian[:, index] = (
                self.forward_position(side, plus)
                - self.forward_position(side, minus)
            ) / denominator
        return jacobian

    def _finite_difference_pose_jacobian(
        self, side: str, joint_positions: np.ndarray, epsilon: float = 1e-5
    ) -> np.ndarray:
        jacobian = np.empty((6, 7), dtype=np.float64)
        low, high = self.joint_limits[side]
        for index in range(7):
            plus = joint_positions.copy()
            minus = joint_positions.copy()
            plus[index] = min(high[index], plus[index] + epsilon)
            minus[index] = max(low[index], minus[index] - epsilon)
            denominator = plus[index] - minus[index]
            if denominator <= 0.0:
                jacobian[:, index] = 0.0
                continue
            plus_position, plus_rotation = self.forward_pose(side, plus)
            minus_position, minus_rotation = self.forward_pose(side, minus)
            jacobian[:3, index] = (
                plus_position - minus_position
            ) / denominator
            jacobian[3:, index] = _rotation_vector(
                plus_rotation @ minus_rotation.T
            ) / denominator
        return jacobian

    @staticmethod
    def _validate_side(side: str) -> None:
        if side not in ARM_JOINT_NAMES:
            raise ValueError(f"unknown arm side: {side}")


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Return the shortest axis-angle vector for a rotation matrix."""

    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-8:
        return 0.5 * skew
    if math.pi - angle < 1e-5:
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
        axis /= max(np.linalg.norm(axis), 1e-12)
        return angle * axis
    return angle * skew / (2.0 * math.sin(angle))


def minimum_jerk_position(
    start: Sequence[float],
    goal: Sequence[float],
    elapsed: float,
    duration: float,
) -> np.ndarray:
    """Sample a quintic minimum-jerk joint trajectory."""

    if duration <= 0.0:
        raise ValueError("trajectory duration must be positive")
    start_array = np.asarray(start, dtype=np.float64)
    goal_array = np.asarray(goal, dtype=np.float64)
    if start_array.shape != goal_array.shape:
        raise ValueError("trajectory start and goal shapes must match")
    phase = float(np.clip(elapsed / duration, 0.0, 1.0))
    blend = 10.0 * phase**3 - 15.0 * phase**4 + 6.0 * phase**5
    return start_array + blend * (goal_array - start_array)
