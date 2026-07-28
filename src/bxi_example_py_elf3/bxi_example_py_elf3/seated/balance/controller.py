"""Tactile admittance and constrained velocity-QP seated balance control."""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np

from bxi_example_py_elf3.seated.balance.kinematics import signed_polygon_margin


LOWER_BODY_DOF = 15


def solve_box_qp(
    hessian: np.ndarray,
    gradient: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iterations: int = 80,
    tolerance: float = 1e-7,
) -> tuple[np.ndarray, str, int]:
    """Solve a strictly convex box QP by cyclic coordinate descent."""

    hessian = np.asarray(hessian, dtype=np.float64)
    gradient = np.asarray(gradient, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    size = gradient.size
    if hessian.shape != (size, size) or lower.shape != (size,) or upper.shape != (
        size,
    ):
        raise ValueError("box QP dimensions do not match")
    if np.any(lower > upper) or np.any(np.diag(hessian) <= 0.0):
        raise ValueError("box QP bounds/Hessian are invalid")

    solution = np.clip(np.linalg.solve(hessian, -gradient), lower, upper)
    for iteration in range(1, max_iterations + 1):
        maximum_change = 0.0
        for index in range(size):
            row_without_diagonal = float(
                hessian[index] @ solution
                - hessian[index, index] * solution[index]
            )
            candidate = -(
                gradient[index] + row_without_diagonal
            ) / hessian[index, index]
            candidate = float(np.clip(candidate, lower[index], upper[index]))
            maximum_change = max(
                maximum_change, abs(candidate - solution[index])
            )
            solution[index] = candidate
        if maximum_change <= tolerance:
            return solution, "solved", iteration
    return solution, "solved_inaccurate", max_iterations


class TactileBalanceController:
    """Coordinate lower-body targets using tactile and CoM feedback."""

    def __init__(
        self,
        balance_config: Mapping,
        joint_names: Sequence[str],
        kinematics,
        seated_physical_joint_positions: Sequence[float],
    ):
        if len(joint_names) < LOWER_BODY_DOF:
            raise ValueError("balance controller requires 15 lower-body joints")
        self.config = dict(balance_config)
        self.qp = dict(balance_config["qp"])
        self.kinematics = kinematics
        self.seated_physical = np.asarray(
            seated_physical_joint_positions, dtype=np.float64
        )
        if self.seated_physical.shape != (29,):
            raise ValueError("seated physical pose must contain 29 joints")
        max_offsets = self.qp["max_offsets"]
        self.max_offsets = np.asarray(
            [float(max_offsets[name]) for name in joint_names[:LOWER_BODY_DOF]],
            dtype=np.float64,
        )
        self.max_velocity = float(self.qp["max_joint_velocity"])
        self.max_acceleration = float(self.qp["max_joint_acceleration"])
        if np.any(self.max_offsets <= 0.0) or min(
            self.max_velocity, self.max_acceleration
        ) <= 0.0:
            raise ValueError("balance QP limits must be positive")
        self.enabled = True
        # The controller only permits small offsets around this seated pose.
        # Linearizing the CoM once keeps the 100 Hz online loop deterministic;
        # recomputing a 15-column finite-difference Jacobian takes hundreds of
        # milliseconds in the pure-Python MJCF kinematics implementation.
        self.nominal_com = self.kinematics.center_of_mass(
            self.seated_physical
        )
        self.nominal_com_jacobian = self.kinematics.com_jacobian(
            self.seated_physical, LOWER_BODY_DOF
        )
        self.nominal_patch_transforms = self.kinematics.patch_transforms(
            self.seated_physical
        )
        self.offset = np.zeros(LOWER_BODY_DOF, dtype=np.float64)
        self.last_velocity = np.zeros(LOWER_BODY_DOF, dtype=np.float64)
        self.status = self._empty_status("waiting_for_contacts")

    def reset(self) -> None:
        self.offset.fill(0.0)
        self.last_velocity.fill(0.0)
        self.status = self._empty_status(
            "waiting_for_contacts" if self.enabled else "monitoring_only"
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        # The disabled state is the pure seated-joint-PD baseline used by the
        # A/B experiment.  Never freeze an old QP correction into that group.
        # Tactile processing remains active in update() so both groups expose
        # exactly the same contact and stability measurements.
        if not self.enabled:
            self.offset.fill(0.0)
            self.last_velocity.fill(0.0)
            self.status = self._empty_status("monitoring_only")
        else:
            self.last_velocity.fill(0.0)
            self.status = self._empty_status("waiting_for_contacts")

    def update(
        self,
        contact_state: Mapping | None,
        current_model_joint_positions: Sequence[float],
        roll: float,
        pitch: float,
        dt: float,
    ) -> np.ndarray:
        started = time.perf_counter()
        current_model = np.asarray(
            current_model_joint_positions, dtype=np.float64
        )
        if current_model.shape != (29,) or not np.all(np.isfinite(current_model)):
            raise ValueError("balance controller received invalid joint state")
        if dt <= 0.0:
            raise ValueError("balance controller dt must be positive")
        if contact_state is None or not bool(
            contact_state.get("contacts_valid", False)
        ):
            if not self.enabled:
                self.offset.fill(0.0)
            self.last_velocity.fill(0.0)
            sensor_age = (
                float("inf")
                if contact_state is None
                else float(contact_state.get("sensor_age_sec", float("inf")))
            )
            self.status = self._empty_status("contacts_invalid")
            self.status["sensor_age_sec"] = sensor_age
            self.status["compute_time_ms"] = (
                time.perf_counter() - started
            ) * 1000.0
            return self.offset.copy()

        physical = current_model.copy()
        physical[:LOWER_BODY_DOF] += self.seated_physical[:LOWER_BODY_DOF]
        lower_body_delta = (
            physical[:LOWER_BODY_DOF]
            - self.seated_physical[:LOWER_BODY_DOF]
        )
        center_of_mass = (
            self.nominal_com
            + self.nominal_com_jacobian @ lower_body_delta
        )
        com_jacobian = self.nominal_com_jacobian[:2]
        support_polygon = self.kinematics.support_polygon(
            contact_state,
            patch_transforms=self.nominal_patch_transforms,
        )
        if support_polygon.shape[0] < 3:
            self.last_velocity.fill(0.0)
            self.status = self._empty_status("support_polygon_invalid")
            return self.offset.copy()
        support_center = np.mean(support_polygon, axis=0)
        margin = signed_polygon_margin(center_of_mass[:2], support_polygon)
        # A seated robot does not need to chase the geometric centre whenever
        # its CoM already has adequate support margin.  Doing so continuously
        # pulled the torso forward even though all four contacts were valid.
        activation_margin = float(self.config["com_activation_margin_m"])
        if margin < activation_margin:
            com_error = support_center - center_of_mass[:2]
            margin_scale = min(
                1.0,
                max(0.0, activation_margin - margin)
                / max(activation_margin, 1e-6),
            )
            com_velocity = (
                float(self.qp["com_gain"]) * margin_scale * com_error
            )
        else:
            com_error = np.zeros(2, dtype=np.float64)
            com_velocity = np.zeros(2, dtype=np.float64)

        if not self.enabled:
            self.offset.fill(0.0)
            self.last_velocity.fill(0.0)
            self.status = {
                "qp_status": "monitoring_only",
                "qp_iterations": 0,
                "contacts_valid": True,
                "sensor_age_sec": float(contact_state["sensor_age_sec"]),
                "support_margin_m": float(margin),
                "com_xy": center_of_mass[:2].tolist(),
                "support_center_xy": support_center.tolist(),
                "com_correction_xy": [0.0, 0.0],
                "joint_offsets_rad": self.offset.tolist(),
                "joint_velocity_rad_s": self.last_velocity.tolist(),
                "compute_time_ms": (time.perf_counter() - started) * 1000.0,
            }
            return self.offset.copy()

        tactile_velocity = self._tactile_admittance(
            contact_state, roll, pitch
        )
        posture_velocity = -float(
            self.qp["posture_recovery_gain"]
        ) * self.offset
        identity = np.eye(LOWER_BODY_DOF, dtype=np.float64)
        com_weight = float(self.qp["com_weight"])
        tactile_weight = float(self.qp["tactile_weight"])
        posture_weight = float(self.qp["posture_weight"])
        smoothing_weight = float(self.qp["smoothing_weight"])
        hessian = (
            com_weight * (com_jacobian.T @ com_jacobian)
            + (tactile_weight + posture_weight + smoothing_weight) * identity
            + 1e-6 * identity
        )
        gradient = (
            -com_weight * com_jacobian.T @ com_velocity
            - tactile_weight * tactile_velocity
            - posture_weight * posture_velocity
            - smoothing_weight * self.last_velocity
        )

        acceleration_delta = self.max_acceleration * dt
        lower = np.maximum(
            -self.max_velocity,
            self.last_velocity - acceleration_delta,
        )
        upper = np.minimum(
            self.max_velocity,
            self.last_velocity + acceleration_delta,
        )
        lower = np.maximum(lower, (-self.max_offsets - self.offset) / dt)
        upper = np.minimum(upper, (self.max_offsets - self.offset) / dt)
        velocity, qp_status, iterations = solve_box_qp(
            hessian, gradient, lower, upper
        )
        self.offset = np.clip(
            self.offset + velocity * dt,
            -self.max_offsets,
            self.max_offsets,
        )
        self.last_velocity = velocity
        self.status = {
            "qp_status": qp_status,
            "qp_iterations": int(iterations),
            "contacts_valid": True,
            "sensor_age_sec": float(contact_state["sensor_age_sec"]),
            "support_margin_m": float(margin),
            "com_xy": center_of_mass[:2].tolist(),
            "support_center_xy": support_center.tolist(),
            "com_correction_xy": com_velocity.tolist(),
            "joint_offsets_rad": self.offset.tolist(),
            "joint_velocity_rad_s": velocity.tolist(),
            "compute_time_ms": (time.perf_counter() - started) * 1000.0,
        }
        return self.offset.copy()

    def _tactile_admittance(
        self, contact_state: Mapping, roll: float, pitch: float
    ) -> np.ndarray:
        command = np.zeros(LOWER_BODY_DOF, dtype=np.float64)
        seat_cop = np.asarray(
            contact_state.get("seat_cop_xy", [0.0, 0.0]), dtype=np.float64
        )
        left_ratio = float(contact_state.get("seat_left_load_ratio", 0.5))
        # waist_y/waist_x rotate the lower body relative to the torso.  The
        # lower-body correction therefore has the same sign as the measured
        # torso attitude to generate an opposing torso reaction.
        pitch_command = (
            float(self.qp["pitch_gain"]) * float(pitch)
            - float(self.qp["seat_cop_gain"]) * float(seat_cop[0])
        )
        roll_command = (
            float(self.qp["roll_gain"]) * float(roll)
            + float(self.qp["seat_cop_gain"]) * float(seat_cop[1])
            + float(self.qp["load_balance_gain"]) * (left_ratio - 0.5)
        )
        command[0] += pitch_command
        command[1] += roll_command
        command[3] -= 0.20 * pitch_command
        command[9] -= 0.20 * pitch_command
        command[4] -= 0.15 * roll_command
        command[10] -= 0.15 * roll_command

        patches = contact_state.get("patches", {})
        foot_gain = float(self.qp["foot_cop_gain"])
        for name, ankle_y, ankle_x in (
            ("left_foot", 7, 8),
            ("right_foot", 13, 14),
        ):
            cop = np.asarray(
                patches.get(name, {}).get("cop_xyz", [0.0, 0.0, 0.0]),
                dtype=np.float64,
            )
            command[ankle_y] -= foot_gain * float(cop[0])
            command[ankle_x] -= foot_gain * float(cop[1])
        return command

    @staticmethod
    def _empty_status(status: str) -> dict:
        return {
            "qp_status": status,
            "qp_iterations": 0,
            "contacts_valid": False,
            "sensor_age_sec": float("inf"),
            "support_margin_m": float("-inf"),
            "com_xy": [],
            "support_center_xy": [],
            "com_correction_xy": [],
            "joint_offsets_rad": [0.0] * LOWER_BODY_DOF,
            "joint_velocity_rad_s": [0.0] * LOWER_BODY_DOF,
            "compute_time_ms": 0.0,
        }
