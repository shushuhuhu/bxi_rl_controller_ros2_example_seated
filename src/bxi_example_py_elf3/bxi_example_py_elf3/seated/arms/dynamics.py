"""MuJoCo-model inverse dynamics for seated ELF3 arm feedforward."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ArmFeedforwardResult:
    actuator_torque: np.ndarray
    gravity_and_bias_torque: np.ndarray
    inertia_torque: np.ndarray


class MujocoArmDynamics:
    """Compute arm feedforward from the exact MJCF used by the simulator."""

    def __init__(
        self,
        model_path: str,
        joint_names: Sequence[str],
        *,
        lower_body_dof: int = 15,
        required_version: str = "3.5.0",
    ):
        path = Path(model_path)
        if not path.is_file():
            raise ValueError(f"MuJoCo dynamics model does not exist: {path}")
        try:
            mujoco = importlib.import_module("mujoco")
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "arm feedforward requires the official mujoco Python package "
                f"version {required_version}"
            ) from error
        if str(getattr(mujoco, "__version__", "")) != required_version:
            raise RuntimeError(
                "arm feedforward MuJoCo version mismatch: "
                f"required {required_version}, found "
                f"{getattr(mujoco, '__version__', 'unknown')}"
            )

        self.mujoco = mujoco
        self.model_path = str(path.resolve())
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(joint_names)
        self.lower_body_dof = int(lower_body_dof)
        if not 0 <= self.lower_body_dof < len(self.joint_names):
            raise ValueError("invalid lower-body joint count")

        self.joint_qpos_addresses = []
        self.joint_dof_addresses = []
        self.actuator_ids = []
        self.actuator_gears = []
        self.control_ranges = []
        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            actuator_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
            )
            if joint_id < 0 or actuator_id < 0:
                raise ValueError(
                    f"dynamics model is missing joint/actuator '{name}'"
                )
            transmission_joint = int(self.model.actuator_trnid[actuator_id, 0])
            if transmission_joint != joint_id:
                raise ValueError(
                    f"actuator '{name}' is not connected to its named joint"
                )
            gear = float(self.model.actuator_gear[actuator_id, 0])
            if not math.isfinite(gear) or abs(gear) < 1e-12:
                raise ValueError(f"actuator '{name}' has invalid gear {gear}")
            if not bool(self.model.actuator_ctrllimited[actuator_id]):
                raise ValueError(f"actuator '{name}' must have a control range")

            self.joint_qpos_addresses.append(
                int(self.model.jnt_qposadr[joint_id])
            )
            self.joint_dof_addresses.append(
                int(self.model.jnt_dofadr[joint_id])
            )
            self.actuator_ids.append(actuator_id)
            self.actuator_gears.append(gear)
            self.control_ranges.append(
                np.asarray(
                    self.model.actuator_ctrlrange[actuator_id],
                    dtype=np.float64,
                ).copy()
            )

        free_joints = [
            joint_id
            for joint_id in range(self.model.njnt)
            if int(self.model.jnt_type[joint_id])
            == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(free_joints) != 1:
            raise ValueError(
                "ELF3 dynamics model must contain exactly one floating-base joint"
            )
        self.free_qpos_address = int(self.model.jnt_qposadr[free_joints[0]])
        self.joint_qpos_addresses = np.asarray(
            self.joint_qpos_addresses, dtype=np.int64
        )
        self.joint_dof_addresses = np.asarray(
            self.joint_dof_addresses, dtype=np.int64
        )
        self.actuator_gears = np.asarray(
            self.actuator_gears, dtype=np.float64
        )
        self.control_ranges = np.asarray(
            self.control_ranges, dtype=np.float64
        )
        self._full_mass = np.empty(
            (self.model.nv, self.model.nv), dtype=np.float64
        )
        self._desired_dof_acceleration = np.zeros(
            self.model.nv, dtype=np.float64
        )

    def compute(
        self,
        joint_position: Sequence[float],
        joint_velocity: Sequence[float],
        desired_joint_acceleration: Sequence[float],
        base_position: Sequence[float],
        base_orientation_xyzw: Sequence[float],
    ) -> ArmFeedforwardResult:
        position = self._joint_vector(joint_position, "joint position")
        velocity = self._joint_vector(joint_velocity, "joint velocity")
        acceleration = self._joint_vector(
            desired_joint_acceleration, "desired joint acceleration"
        )
        base = np.asarray(base_position, dtype=np.float64)
        quaternion = np.asarray(base_orientation_xyzw, dtype=np.float64)
        if base.shape != (3,) or not np.all(np.isfinite(base)):
            raise ValueError("base position must contain three finite values")
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise ValueError(
                "base orientation must contain four finite xyzw values"
            )
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-12:
            raise ValueError("base orientation quaternion cannot be zero")
        quaternion = quaternion / norm

        data = self.data
        data.qpos[:] = self.model.qpos0
        data.qvel.fill(0.0)
        free = self.free_qpos_address
        data.qpos[free : free + 3] = base
        data.qpos[free + 3 : free + 7] = (
            quaternion[3],
            quaternion[0],
            quaternion[1],
            quaternion[2],
        )
        data.qpos[self.joint_qpos_addresses] = position
        data.qvel[self.joint_dof_addresses] = velocity

        self.mujoco.mj_forward(self.model, data)
        self.mujoco.mj_fullM(
            self.model, self._full_mass, data.qM
        )
        self._desired_dof_acceleration.fill(0.0)
        self._desired_dof_acceleration[self.joint_dof_addresses] = acceleration
        inertia = self._full_mass @ self._desired_dof_acceleration
        bias = np.asarray(data.qfrc_bias) - np.asarray(data.qfrc_passive)
        required_joint_torque = (
            inertia[self.joint_dof_addresses]
            + bias[self.joint_dof_addresses]
        )
        actuator_torque = required_joint_torque / self.actuator_gears

        actuator_torque[: self.lower_body_dof] = 0.0
        gravity_and_bias = (
            bias[self.joint_dof_addresses] / self.actuator_gears
        )
        gravity_and_bias[: self.lower_body_dof] = 0.0
        inertia_torque = (
            inertia[self.joint_dof_addresses] / self.actuator_gears
        )
        inertia_torque[: self.lower_body_dof] = 0.0
        return ArmFeedforwardResult(
            actuator_torque=actuator_torque.copy(),
            gravity_and_bias_torque=gravity_and_bias.copy(),
            inertia_torque=inertia_torque.copy(),
        )

    def limit_feedforward(
        self,
        feedforward: Sequence[float],
        predicted_pd_torque: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        torque = self._joint_vector(feedforward, "feedforward torque")
        pd_torque = self._joint_vector(
            predicted_pd_torque, "predicted PD torque"
        )
        minimum = self.control_ranges[:, 0] - pd_torque
        maximum = self.control_ranges[:, 1] - pd_torque
        limited = np.clip(torque, minimum, maximum)
        saturated = np.abs(limited - torque) > 1e-9
        return limited, saturated

    def _joint_vector(self, values, label):
        result = np.asarray(values, dtype=np.float64)
        if result.shape != (len(self.joint_names),):
            raise ValueError(
                f"{label} must contain {len(self.joint_names)} values"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{label} must be finite")
        return result
