"""Deterministic seated-arm preview planning without commanding actuators."""

from __future__ import annotations

from dataclasses import dataclass
import math
import signal
from typing import Mapping, Sequence

import numpy as np

from bxi_example_py_elf3.seated.arms.kinematics import Elf3ArmKinematics
from bxi_example_py_elf3.seated.config import ELF3_JOINT_NAMES
from bxi_example_py_elf3.seated.environment import _body_transform_in_root
from bxi_example_py_elf3.seated.arms.trajectory import SmoothJointTrajectory


ARM_SLICES = {"left": slice(15, 22), "right": slice(22, 29)}
ARM_LINK_BODIES = {
    "left": (
        "l_shoulder_y_link", "l_shoulder_z_link", "l_elbow_y_link",
        "l_wrist_x_link", "l_wrist_z_link",
    ),
    "right": (
        "r_shoulder_y_link", "r_shoulder_z_link", "r_elbow_y_link",
        "r_wrist_x_link", "r_wrist_z_link",
    ),
}


_WORKER_PLANNER = None


def initialize_planner_worker(model_path, joint_margin_rad, config):
    """Initialize a spawned process that cannot block the ROS control loop."""

    global _WORKER_PLANNER
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    kinematics = Elf3ArmKinematics(model_path, joint_margin_rad)
    _WORKER_PLANNER = CartesianArmPlanner(kinematics, config)


def plan_in_worker(
    plan_id,
    current_q,
    base_position,
    base_rotation,
    targets,
    rotations,
    requested_duration,
):
    if _WORKER_PLANNER is None:
        return False, None, "planning_timeout", "planner worker is not initialized"
    try:
        plan = _WORKER_PLANNER.plan_to_targets(
            plan_id,
            current_q,
            base_position,
            base_rotation,
            targets,
            rotations,
            requested_duration,
        )
        return True, plan, "", ""
    except CartesianPlanningError as error:
        return False, None, error.code, str(error)


class CartesianPlanningError(ValueError):
    def __init__(self, code: str, message: str, targets=None, rotations=None):
        super().__init__(message)
        self.code = code
        self.targets = {} if targets is None else targets
        self.rotations = {} if rotations is None else rotations


@dataclass(frozen=True)
class CartesianPlan:
    plan_id: int
    move_left: bool
    move_right: bool
    target_positions: dict[str, np.ndarray]
    target_rotations: dict[str, np.ndarray]
    joint_waypoints: np.ndarray
    duration: float
    path_type: str
    start_base_position: np.ndarray
    start_base_rotation: np.ndarray


class CartesianArmPlanner:
    """Plan synchronized 6D arm waypoints and reject workcell collisions."""

    def __init__(self, kinematics: Elf3ArmKinematics, config: Mapping):
        self.kinematics = kinematics
        motion = config["workcell"]["arm_motion"]
        cartesian = motion.get("cartesian", {})
        self.max_delta = float(cartesian.get("max_relative_translation", 0.15))
        self.path_step = float(cartesian.get("path_step", 0.005))
        self.default_speed = float(cartesian.get("default_speed", 0.05))
        self.safe_world_z = float(cartesian.get("safe_world_z", 0.85))
        self.collision_margin = float(cartesian.get("collision_margin", 0.02))
        self.link_radius = float(cartesian.get("link_radius", 0.045))
        self.position_tolerance = float(cartesian.get("position_tolerance", 0.01))
        self.orientation_tolerance = math.radians(
            float(cartesian.get("orientation_tolerance_deg", 5.0))
        )
        self.ik_position_tolerance = float(
            cartesian.get("ik_position_tolerance", 0.002)
        )
        self.ik_orientation_tolerance = math.radians(
            float(cartesian.get("ik_orientation_tolerance_deg", 1.0))
        )
        self.workcell_enabled = bool(
            config["workcell"].get("enabled", True)
        )
        self.table = dict(config["workcell"]["table"])
        self.chair = dict(config["chair"])
        if min(
            self.max_delta, self.path_step, self.default_speed,
            self.collision_margin, self.link_radius,
            self.ik_position_tolerance, self.ik_orientation_tolerance,
        ) <= 0.0:
            raise ValueError("Cartesian planning limits must be positive")

    def relative_targets(
        self,
        current_q: Sequence[float],
        move_left: bool,
        left_delta: Sequence[float],
        move_right: bool,
        right_delta: Sequence[float],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if not move_left and not move_right:
            raise CartesianPlanningError("non_finite_input", "select at least one arm")
        current = np.asarray(current_q, dtype=np.float64)
        if current.shape != (29,) or not np.all(np.isfinite(current)):
            raise CartesianPlanningError("non_finite_input", "joint state is invalid")
        deltas = {
            "left": np.asarray(left_delta, dtype=np.float64),
            "right": np.asarray(right_delta, dtype=np.float64),
        }
        positions: dict[str, np.ndarray] = {}
        rotations: dict[str, np.ndarray] = {}
        oversized_side = None
        for side, enabled in (("left", move_left), ("right", move_right)):
            if not enabled:
                continue
            delta = deltas[side]
            if delta.shape != (3,) or not np.all(np.isfinite(delta)):
                raise CartesianPlanningError(
                    "non_finite_input", f"{side} delta must contain finite xyz"
                )
            position, rotation = self.kinematics.forward_pose(
                side, current[ARM_SLICES[side]]
            )
            positions[side] = position + delta
            rotations[side] = rotation
            if float(np.linalg.norm(delta)) > self.max_delta + 1e-12:
                oversized_side = side
        if oversized_side is not None:
            raise CartesianPlanningError(
                "delta_too_large",
                f"{oversized_side} delta exceeds {self.max_delta:.3f}m",
                positions,
                rotations,
            )
        return positions, rotations

    def plan_to_targets(
        self,
        plan_id: int,
        current_q: Sequence[float],
        base_position: Sequence[float],
        base_rotation: Sequence[Sequence[float]],
        targets: Mapping[str, np.ndarray],
        rotations: Mapping[str, np.ndarray],
        requested_duration: float = 0.0,
    ) -> CartesianPlan:
        current = np.asarray(current_q, dtype=np.float64)
        base = np.asarray(base_position, dtype=np.float64)
        base_rot = np.asarray(base_rotation, dtype=np.float64)
        if current.shape != (29,) or base.shape != (3,) or base_rot.shape != (3, 3):
            raise CartesianPlanningError("non_finite_input", "planning state shape is invalid")
        if (
            not np.all(np.isfinite(current))
            or not np.all(np.isfinite(base))
            or not np.all(np.isfinite(base_rot))
        ):
            raise CartesianPlanningError("non_finite_input", "planning state is non-finite")
        if not targets:
            raise CartesianPlanningError("not_ready", "planning target was cleared")
        if set(targets) != set(rotations) or not set(targets).issubset(ARM_SLICES):
            raise CartesianPlanningError(
                "non_finite_input", "planning targets and rotations do not match"
            )
        for side in targets:
            target = np.asarray(targets[side], dtype=np.float64)
            rotation = np.asarray(rotations[side], dtype=np.float64)
            if (
                target.shape != (3,)
                or rotation.shape != (3, 3)
                or not np.all(np.isfinite(target))
                or not np.all(np.isfinite(rotation))
            ):
                raise CartesianPlanningError(
                    "non_finite_input", f"{side} target pose is invalid"
                )
        if not math.isfinite(requested_duration):
            raise CartesianPlanningError(
                "non_finite_input", "duration must be finite"
            )
        if requested_duration != 0.0 and not 1.0 <= requested_duration <= 10.0:
            raise CartesianPlanningError(
                "non_finite_input", "duration must be zero or within [1, 10] seconds"
            )

        direct_error = None
        try:
            full = self._candidate_path(
                current,
                base,
                base_rot,
                targets,
                rotations,
                clearance=False,
            )
            path_type = "direct"
        except CartesianPlanningError as error:
            direct_error = error
            try:
                full = self._candidate_path(
                    current,
                    base,
                    base_rot,
                    targets,
                    rotations,
                    clearance=True,
                )
                path_type = "clearance"
            except CartesianPlanningError as clearance_error:
                raise CartesianPlanningError(
                    clearance_error.code,
                    "direct path failed "
                    f"[{direct_error.code}]: {direct_error}; "
                    "clearance path failed "
                    f"[{clearance_error.code}]: {clearance_error}",
                ) from clearance_error

        maximum_distance = 0.0
        for side, target in targets.items():
            start, _ = self.kinematics.forward_pose(side, current[ARM_SLICES[side]])
            maximum_distance = max(maximum_distance, float(np.linalg.norm(target - start)))
        duration = (
            float(requested_duration)
            if requested_duration > 0.0
            else float(np.clip(maximum_distance / self.default_speed, 1.0, 10.0))
        )
        return CartesianPlan(
            plan_id=int(plan_id),
            move_left="left" in targets,
            move_right="right" in targets,
            target_positions={name: np.asarray(value).copy() for name, value in targets.items()},
            target_rotations={name: np.asarray(value).copy() for name, value in rotations.items()},
            joint_waypoints=full,
            duration=duration,
            path_type=path_type,
            start_base_position=base.copy(),
            start_base_rotation=base_rot.copy(),
        )

    def _candidate_path(
        self,
        current,
        base,
        base_rot,
        targets,
        rotations,
        *,
        clearance,
    ):
        paths = self._solve_paths(
            current,
            base,
            base_rot,
            targets,
            rotations,
            clearance=clearance,
        )
        waypoint_count = max(path.shape[0] for path in paths.values())
        full = np.repeat(current[None, :], waypoint_count, axis=0)
        for side, path in paths.items():
            full[:, ARM_SLICES[side]] = _resample_rows(
                path, waypoint_count
            )
        collision_code = (
            "clearance_path_collision"
            if clearance
            else "direct_path_collision"
        )
        for row in full:
            self._validate_collision(
                row,
                base,
                base_rot,
                collision_code=collision_code,
            )
        self._validate_smoothed_path(
            full,
            base,
            base_rot,
            collision_code=collision_code,
        )
        return full

    def _validate_smoothed_path(
        self,
        waypoints,
        base,
        base_rot,
        *,
        collision_code,
    ):
        trajectory = SmoothJointTrajectory(waypoints[:, 15:], 1.0)
        substeps = 10
        sample_count = (waypoints.shape[0] - 1) * substeps + 1
        for path_position in np.linspace(0.0, 1.0, sample_count):
            arm_position = trajectory.sample_path(float(path_position))
            row = waypoints[0].copy()
            row[15:] = arm_position
            for side, arm_slice in ARM_SLICES.items():
                low, high = self.kinematics.joint_limits[side]
                if np.any(row[arm_slice] < low) or np.any(row[arm_slice] > high):
                    raise CartesianPlanningError(
                        "path_smoothing_error",
                        f"{side} arm smoothed path exceeds a joint limit",
                    )
            self._validate_collision(
                row,
                base,
                base_rot,
                collision_code=collision_code,
            )
            self._validate_smoothed_pose_deviation(
                row,
                waypoints,
                float(path_position),
            )

    def _validate_smoothed_pose_deviation(
        self,
        smoothed,
        waypoints,
        path_position,
    ):
        scaled = path_position * (waypoints.shape[0] - 1)
        index = min(int(math.floor(scaled)), waypoints.shape[0] - 2)
        local = scaled - index
        for side, arm_slice in ARM_SLICES.items():
            first_position, first_rotation = self.kinematics.forward_pose(
                side, waypoints[index, arm_slice]
            )
            second_position, second_rotation = self.kinematics.forward_pose(
                side, waypoints[index + 1, arm_slice]
            )
            expected_position = (
                (1.0 - local) * first_position + local * second_position
            )
            actual_position, actual_rotation = self.kinematics.forward_pose(
                side, smoothed[arm_slice]
            )
            position_deviation = float(
                np.linalg.norm(actual_position - expected_position)
            )
            first_deviation = _rotation_angle(
                actual_rotation, first_rotation
            )
            second_deviation = _rotation_angle(
                actual_rotation, second_rotation
            )
            endpoint_rotation_span = _rotation_angle(
                first_rotation, second_rotation
            )
            orientation_deviation = max(
                0.0,
                min(first_deviation, second_deviation)
                - endpoint_rotation_span,
            )
            if (
                position_deviation > self.ik_position_tolerance
                or orientation_deviation > self.ik_orientation_tolerance
            ):
                raise CartesianPlanningError(
                    "path_smoothing_error",
                    f"{side} arm smoothing deviates from the validated path "
                    f"by {position_deviation:.6f}m and "
                    f"{math.degrees(orientation_deviation):.3f}deg",
                )

    def _solve_paths(self, current, base, base_rot, targets, rotations, *, clearance):
        result = {}
        try:
            for side, target in targets.items():
                arm_slice = ARM_SLICES[side]
                seed = current[arm_slice].copy()
                start_position, _ = self.kinematics.forward_pose(side, seed)
                points = self._cartesian_points(
                    start_position, target, base, base_rot, clearance
                )
                rows = [seed.copy()]
                for point in points[1:]:
                    solved = self.kinematics.solve_pose(
                        side,
                        point,
                        rotations[side],
                        seed,
                        reference=current[arm_slice],
                        position_tolerance=self.ik_position_tolerance,
                        orientation_tolerance=self.ik_orientation_tolerance,
                    )
                    if not solved.converged:
                        raise CartesianPlanningError(
                            "ik_failed",
                            f"{side} arm IK did not converge for "
                            f"{'clearance' if clearance else 'direct'} path "
                            f"(position error {solved.position_error:.6f}m, "
                            "orientation error "
                            f"{math.degrees(solved.orientation_error):.3f}deg)",
                        )
                    seed = solved.joint_positions
                    rows.append(seed.copy())
                result[side] = np.asarray(rows)
        except CartesianPlanningError:
            raise
        except (ValueError, np.linalg.LinAlgError) as error:
            raise CartesianPlanningError(
                "ik_failed",
                f"{'clearance' if clearance else 'direct'} path IK failed: {error}",
            ) from error
        return result

    def _cartesian_points(self, start, target, base, base_rot, clearance):
        anchors = [np.asarray(start, dtype=np.float64)]
        if clearance:
            start_world = base + base_rot @ start
            target_world = base + base_rot @ target
            safe_z = max(self.safe_world_z, start_world[2], target_world[2])
            first_world = start_world.copy()
            first_world[2] = safe_z
            second_world = target_world.copy()
            second_world[2] = safe_z
            anchors.extend(
                [base_rot.T @ (first_world - base), base_rot.T @ (second_world - base)]
            )
        anchors.append(np.asarray(target, dtype=np.float64))
        points = [anchors[0]]
        for first, second in zip(anchors[:-1], anchors[1:]):
            count = max(1, int(math.ceil(np.linalg.norm(second - first) / self.path_step)))
            points.extend(
                first + (second - first) * (index / count)
                for index in range(1, count + 1)
            )
        return points

    def _validate_collision(
        self,
        q,
        base,
        base_rot,
        *,
        collision_code="direct_path_collision",
    ):
        link_points = {}
        joint_values = dict(zip(ELF3_JOINT_NAMES, q.tolist()))
        for side, bodies in ARM_LINK_BODIES.items():
            local = []
            for body in bodies:
                position, _ = _body_transform_in_root(
                    self.kinematics.root, body, joint_values
                )
                local.append(position)
            end, _ = self.kinematics.forward_pose(side, q[ARM_SLICES[side]])
            local.append(end)
            link_points[side] = np.asarray([base + base_rot @ point for point in local])

        if self.workcell_enabled:
            for side, points in link_points.items():
                for first, second in zip(points[:-1], points[1:]):
                    for phase in np.linspace(0.0, 1.0, 9):
                        point = first + phase * (second - first)
                        if self._inside_inflated_table(point):
                            raise CartesianPlanningError(
                                collision_code,
                                f"{side} arm intersects table margin",
                            )
        if _polyline_distance(link_points["left"], link_points["right"]) < 2.0 * self.link_radius:
            raise CartesianPlanningError("self_collision", "left and right arms overlap")

    def _inside_inflated_table(self, point):
        center_x = float(self.table["center_x"])
        depth = float(self.table["depth"])
        width = float(self.table["width"])
        surface = float(self.table["surface_height"])
        thickness = float(self.table["thickness"])
        margin = self.collision_margin + self.link_radius
        return (
            center_x - depth / 2.0 - margin <= point[0] <= center_x + depth / 2.0 + margin
            and -width / 2.0 - margin <= point[1] <= width / 2.0 + margin
            and surface - thickness - margin <= point[2] <= surface + margin
        )


def _resample_rows(values: np.ndarray, count: int) -> np.ndarray:
    if values.shape[0] == count:
        return values.copy()
    source = np.linspace(0.0, 1.0, values.shape[0])
    target = np.linspace(0.0, 1.0, count)
    return np.column_stack(
        [np.interp(target, source, values[:, column]) for column in range(values.shape[1])]
    )


def _segment_distance(a0, a1, b0, b1):
    # Conservative dense check is deterministic and sufficient for short links.
    first = a0[None, :] + np.linspace(0.0, 1.0, 11)[:, None] * (a1 - a0)
    second = b0[None, :] + np.linspace(0.0, 1.0, 11)[:, None] * (b1 - b0)
    return float(np.min(np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)))


def _polyline_distance(first: np.ndarray, second: np.ndarray) -> float:
    minimum = float("inf")
    for a0, a1 in zip(first[:-1], first[1:]):
        for b0, b1 in zip(second[:-1], second[1:]):
            minimum = min(minimum, _segment_distance(a0, a1, b0, b1))
    return minimum


def _rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    delta = first @ second.T
    return math.acos(
        float(np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0))
    )
