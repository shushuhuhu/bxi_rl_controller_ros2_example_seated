import math
import os
import pickle
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ament_index_python.packages import get_package_share_path
from bxi_example_py_elf3.utils.robot_state_base import MotorFrame, RobotControlState
from bxi_example_py_elf3.utils.state_machine import StateBehavior, TransitionProfile
from bxi_example_py_elf3.utils.tfs import quaternion_to_euler_array
from bxi_example_py_elf3.seated.arms.kinematics import minimum_jerk_position
from bxi_example_py_elf3.seated.arms.trajectory import SmoothJointTrajectory

if TYPE_CHECKING:
    from bxi_example_py_elf3.bxi_example_demo import BxiExample
else:
    BxiExample = Any


class NormalState(RobotControlState):
    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.preheat_model(
            ctx.normal,
            with_cmd_vel=True,
            cmd_vel=self.get_cmd_vel(ctx),
        )

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(
            ctx.normal.target_dof_pos, ctx.normal.kps, ctx.normal.kds
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        cmd_vel = self.get_cmd_vel(ctx)
        qpos, vel = ctx.normal.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
            cmd_vel,
        )
        return self._motor_frame(qpos, ctx.normal.kps, ctx.normal.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            print("check safe error, zero_torque!")
            ctx.request_state("zero_torque", trigger="safety")
            return

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)


class ZeroTorqueState(RobotControlState):
    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(
            ctx.joint_nominal_pos,
            np.zeros(ctx.dof_num, dtype=np.float32),
            np.zeros(ctx.dof_num, dtype=np.float32),
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        return self._motor_frame(
            ctx.joint_nominal_pos,
            np.zeros(ctx.dof_num, dtype=np.float32),
            np.zeros(ctx.dof_num, dtype=np.float32),
        )


class PdBrakeState(RobotControlState):
    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(ctx.pd_pos, ctx.normal.kps, ctx.normal.kds)

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        return self._motor_frame(ctx.pd_pos, ctx.normal.kps, ctx.normal.kds)


class InitialPosState(RobotControlState):
    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(ctx.initial_pos, ctx.joint_kp, ctx.joint_kd)

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        return self._motor_frame(ctx.initial_pos, ctx.joint_kp, ctx.joint_kd)


# ---------------------------------------------------------------------------
# Seated hold, Cartesian arm motion, and reset-return states
# ---------------------------------------------------------------------------
class SeatedHoldState(RobotControlState):
    """Hold a configured seated lower body while leaving the arms controllable."""

    lower_body_dof = 15

    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.hold_target: Optional[np.ndarray] = None

    def on_bind(self, ctx: BxiExample) -> None:
        if not getattr(ctx, "seated_mode", False):
            raise ValueError("SeatedHoldState requires /seated_mode:=true")

    def _enter_hold(
        self, ctx: BxiExample, *, preserve_arm_target: bool
    ) -> None:
        target = ctx.seated_model_joint_pos.copy()
        current = np.asarray(ctx.current_q, dtype=np.float64)
        preserved = np.asarray(ctx.seated_arm_target, dtype=np.float64)
        if (
            preserve_arm_target
            and preserved.shape == target[self.lower_body_dof :].shape
            and np.all(np.isfinite(preserved))
        ):
            target[self.lower_body_dof :] = preserved
        elif current.shape == target.shape and np.all(np.isfinite(current)):
            target[self.lower_body_dof :] = current[self.lower_body_dof :]
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        self.hold_target = target
        ctx.seated_arm_target = target[self.lower_body_dof :].copy()

    def on_enter(self, ctx: BxiExample) -> None:
        self._enter_hold(ctx, preserve_arm_target=False)

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        if self.hold_target is None:
            self.on_enter(ctx)
        target = self.hold_target.copy()
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        return self._motor_frame(
            target,
            ctx.joint_kp,
            ctx.joint_kd,
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        if self.hold_target is None:
            self.on_enter(ctx)

        self.hold_target[: self.lower_body_dof] = (
            ctx.seated_lower_body_command()
        )
        arm_target = np.asarray(ctx.seated_arm_target, dtype=np.float64)
        if arm_target.shape != (ctx.dof_num - self.lower_body_dof,):
            raise ValueError(
                f"seated arm target must contain {ctx.dof_num - self.lower_body_dof} joints"
            )
        self.hold_target[self.lower_body_dof :] = arm_target
        ctx.current_cmd_vel.fill(0.0)
        return self._motor_frame(
            self.hold_target,
            ctx.joint_kp,
            ctx.joint_kd,
        )

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        ctx.evaluate_seated_safety()
        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)


class CartesianReadyState(SeatedHoldState):
    """Hold the robot while accepting preview-only Cartesian plans."""

    def on_enter(self, ctx: BxiExample) -> None:
        preserve_goal = False
        if ctx.cartesian_runtime is not None:
            with ctx.cartesian_runtime.lock:
                preserve_goal = (
                    ctx.cartesian_runtime.task_status == "completed"
                )
        self._enter_hold(ctx, preserve_arm_target=preserve_goal)
        if ctx.cartesian_runtime is not None:
            with ctx.cartesian_runtime.lock:
                if ctx.cartesian_runtime.task_status not in (
                    "completed", "cancelled", "aborted", "failed"
                ):
                    ctx.cartesian_runtime.task_status = "ready"
                ctx.cartesian_runtime.phase = "idle"


class CartesianMotionState(RobotControlState):
    """Execute a previously previewed arm plan while tactile QP owns the legs."""

    lower_body_dof = 15

    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.plan = None
        self.elapsed = 0.0
        self.unsafe_elapsed = 0.0
        self.settle_elapsed = 0.0
        self.last_arm_target = None
        self.trajectory = None

    def on_bind(self, ctx: BxiExample) -> None:
        if not getattr(ctx, "seated_mode", False):
            raise ValueError("CartesianMotionState requires seated mode")

    def on_enter(self, ctx: BxiExample) -> None:
        runtime = ctx.cartesian_runtime
        with runtime.lock:
            self.plan = runtime.active_plan
            runtime.task_status = "running" if self.plan is not None else "failed"
            runtime.phase = "direct" if self.plan is None else self.plan.path_type
            runtime.progress = 0.0
        self.elapsed = 0.0
        self.unsafe_elapsed = 0.0
        self.settle_elapsed = 0.0
        self.last_arm_target = np.asarray(ctx.current_q[15:], dtype=np.float64).copy()
        if self.plan is None:
            runtime.finish("failed", "not_ready", "no confirmed Cartesian plan")
            ctx.request_state("cartesian_ready", trigger="cartesian_plan_missing")
        else:
            self.trajectory = SmoothJointTrajectory(
                self.plan.joint_waypoints[:, self.lower_body_dof :],
                self.plan.duration,
            )

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        target = np.asarray(ctx.current_q, dtype=np.float64).copy()
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        return self._motor_frame(target, ctx.joint_kp, ctx.joint_kd)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if self.plan is None:
            return
        runtime = ctx.cartesian_runtime
        with runtime.lock:
            stop_requested = runtime.stop_requested
        if stop_requested:
            self._finish(ctx, "cancelled", "cancelled", "Cartesian motion cancelled")
            return

        safety_reason = self._safety_reason(ctx)
        if safety_reason:
            self.unsafe_elapsed += dt
            with runtime.lock:
                runtime.task_status = "paused"
                runtime.phase = "paused"
            self._send(ctx, self.last_arm_target)
            pause_limit = float(
                ctx.seated_config["workcell"]["arm_motion"]["cartesian"][
                    "pause_timeout_sec"
                ]
            )
            if self.unsafe_elapsed >= pause_limit:
                self._finish(ctx, "aborted", "balance_invalid", safety_reason)
            return

        self.unsafe_elapsed = 0.0
        with runtime.lock:
            runtime.task_status = "running"
            runtime.phase = self.plan.path_type

        progress = min(1.0, self.elapsed / max(self.plan.duration, 1e-6))
        sample = self.trajectory.sample(self.elapsed)
        arm_target = sample.position
        self.last_arm_target = arm_target
        self._send(
            ctx,
            arm_target,
            arm_velocity=sample.velocity,
            arm_acceleration=sample.acceleration,
        )
        self.elapsed += dt
        with runtime.lock:
            runtime.progress = progress

        if progress < 1.0:
            return
        tracking_error = float(
            np.max(np.abs(np.asarray(ctx.current_q[15:]) - arm_target))
        )
        limit = float(
            ctx.seated_config["workcell"]["arm_motion"]["cartesian"][
                "maximum_arm_tracking_error"
            ]
        )
        if tracking_error > limit:
            self.settle_elapsed += dt
            if self.settle_elapsed > 0.5:
                self._finish(
                    ctx,
                    "aborted",
                    "tracking_error",
                    f"arm tracking error {tracking_error:.3f}rad",
                )
            return
        position_error, orientation_error = self._goal_error(ctx)
        execution = ctx.seated_config["workcell"]["arm_motion"]["cartesian"]
        position_limit = float(
            execution.get(
                "execution_position_tolerance",
                ctx.cartesian_runtime.planner.position_tolerance,
            )
        )
        orientation_limit = math.radians(
            float(
                execution.get(
                    "execution_orientation_tolerance_deg",
                    math.degrees(
                        ctx.cartesian_runtime.planner.orientation_tolerance
                    ),
                )
            )
        )
        settle_duration = float(
            execution.get("execution_settle_duration_sec", 0.15)
        )
        settle_timeout = float(
            execution.get("execution_settle_timeout_sec", 1.5)
        )
        if (
            position_error <= position_limit
            and orientation_error <= orientation_limit
        ):
            self.settle_elapsed += dt
        else:
            self.settle_elapsed = 0.0
        if self.elapsed > self.plan.duration + settle_timeout:
            self._finish(
                ctx,
                "aborted",
                "goal_tolerance",
                "Cartesian goal did not settle within "
                f"{settle_timeout:.2f}s: "
                f"position={position_error:.4f}m, "
                f"orientation={math.degrees(orientation_error):.2f}deg",
            )
        elif self.settle_elapsed >= settle_duration:
            self._finish(ctx, "completed", "", "Cartesian target reached")

    def _goal_error(self, ctx: BxiExample) -> tuple[float, float]:
        maximum_position = 0.0
        maximum_orientation = 0.0
        current = np.asarray(ctx.current_q, dtype=np.float64)
        for side, joint_slice in (
            ("left", slice(15, 22)),
            ("right", slice(22, 29)),
        ):
            if side not in self.plan.target_positions:
                continue
            position, rotation = ctx.arm_kinematics.forward_pose(
                side, current[joint_slice]
            )
            maximum_position = max(
                maximum_position,
                float(np.linalg.norm(position - self.plan.target_positions[side])),
            )
            rotation_delta = self.plan.target_rotations[side] @ rotation.T
            maximum_orientation = max(
                maximum_orientation,
                math.acos(
                    float(
                        np.clip(
                            (np.trace(rotation_delta) - 1.0) * 0.5,
                            -1.0,
                            1.0,
                        )
                    )
                ),
            )
        return maximum_position, maximum_orientation

    def _send(
        self,
        ctx: BxiExample,
        arm_target: np.ndarray,
        *,
        arm_velocity: Optional[np.ndarray] = None,
        arm_acceleration: Optional[np.ndarray] = None,
    ) -> None:
        target = np.asarray(ctx.current_q, dtype=np.float64).copy()
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        target[self.lower_body_dof :] = arm_target
        ctx.seated_arm_target = arm_target.copy()
        ctx.current_cmd_vel.fill(0.0)
        gains = ctx.seated_config["workcell"]["arm_motion"]["cartesian"]
        kp = ctx.joint_kp.copy()
        kd = ctx.joint_kd.copy()
        kp[self.lower_body_dof :] *= float(gains["arm_kp_scale"])
        kd[self.lower_body_dof :] *= float(gains["arm_kd_scale"])
        desired_velocity = np.zeros(ctx.dof_num, dtype=np.float64)
        desired_acceleration = np.zeros(ctx.dof_num, dtype=np.float64)
        if arm_velocity is not None:
            desired_velocity[self.lower_body_dof :] = arm_velocity
        if arm_acceleration is not None:
            desired_acceleration[self.lower_body_dof :] = arm_acceleration
        ctx.set_motor_target(
            target,
            kp,
            kd,
            desired_velocity=desired_velocity,
            desired_acceleration=desired_acceleration,
        )

    def _safety_reason(self, ctx: BxiExample) -> str:
        reason = ctx.evaluate_seated_safety()
        if np.any(ctx.feedforward_saturated_last[self.lower_body_dof :]):
            return "arm command reached a configured actuator torque limit"
        feedback = ctx.cartesian_runtime.feedback_snapshot()
        limits = ctx.seated_config["workcell"]["arm_motion"]["cartesian"]
        if feedback["base_tilt_deg"] > float(limits["maximum_tilt_deg"]):
            return f"base tilt {feedback['base_tilt_deg']:.2f}deg"
        displacement = float(
            np.linalg.norm(ctx.current_base_position - self.plan.start_base_position)
        )
        if displacement > float(limits["maximum_base_motion"]):
            return f"base moved {displacement:.3f}m since planning"
        return reason

    def _finish(self, ctx, status, error_code, message):
        if status == "completed":
            ctx.seated_arm_target = self.plan.joint_waypoints[-1, 15:].copy()
            destination = "cartesian_ready"
        else:
            ctx.seated_arm_target = np.asarray(ctx.current_q[15:], dtype=np.float64).copy()
            destination = "seated_hold" if status == "cancelled" else "cartesian_ready"
        ctx.cartesian_runtime.finish(status, error_code, message)
        ctx.request_state(destination, trigger=f"cartesian_{status}")
        self.plan = None
        self.trajectory = None


class BimanualButtonPreposeState(RobotControlState):
    """Execute button-prepose or checked seated-return arm trajectories."""

    lower_body_dof = 15

    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.plan = None
        self.elapsed = 0.0
        self.unsafe_elapsed = 0.0
        self.recovery_elapsed = 0.0
        self.return_trajectory = None
        self.align_trajectory = None
        self.desired_velocity = None
        self.desired_acceleration = None

    def on_bind(self, ctx: BxiExample) -> None:
        if not getattr(ctx, "seated_mode", False):
            raise ValueError(
                "BimanualButtonPreposeState requires /seated_mode:=true"
            )

    def on_enter(self, ctx: BxiExample) -> None:
        self.plan = ctx.pending_bimanual_plan
        ctx.pending_bimanual_plan = None
        if self.plan is None:
            try:
                self.plan = ctx.build_button_prepose_plan()
            except (ValueError, np.linalg.LinAlgError) as error:
                ctx.bimanual_task_status = "planning_failed"
                ctx.bimanual_task_phase = "idle"
                ctx.seated_fault_code = "bimanual_planning_failed"
                ctx.seated_fault_reason = str(error)
                ctx.request_state(
                    "seated_hold",
                    trigger="button_prepose_planning_failed",
                )
                return
        self.elapsed = 0.0
        self.unsafe_elapsed = 0.0
        self.recovery_elapsed = 0.0
        self.return_trajectory = None
        self.align_trajectory = None
        self.desired_velocity = np.zeros(ctx.dof_num, dtype=np.float64)
        self.desired_acceleration = np.zeros(ctx.dof_num, dtype=np.float64)
        if "joint_waypoints" in self.plan:
            waypoints = np.asarray(
                self.plan["joint_waypoints"], dtype=np.float64
            )
            self.return_trajectory = SmoothJointTrajectory(
                waypoints,
                float(self.plan["return_path_duration"]),
            )
            self.align_trajectory = SmoothJointTrajectory(
                np.stack((waypoints[-1], self.plan["goal"])),
                float(self.plan["home_align_duration"]),
            )
        ctx.bimanual_task_elapsed = 0.0
        ctx.bimanual_task_status = "running"
        ctx.bimanual_task_phase = "lift"
        ctx.bimanual_plan_summary = self.plan["summary"]

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        target = np.asarray(
            ctx.seated_model_joint_pos
            if self.plan is None
            else self.plan["start"],
            dtype=np.float64,
        ).copy()
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        kp, kd = self._gains(ctx)
        return self._motor_frame(target, kp, kd)

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        del dt, on_translation
        if self.plan is None:
            target = ctx.seated_model_joint_pos.copy()
            target[: self.lower_body_dof] = ctx.seated_lower_body_command()
            return self._motor_frame(
                target,
                ctx.joint_kp,
                ctx.joint_kd,
            )
        if "joint_waypoints" in self.plan:
            target = self._return_waypoint_target(ctx)
        else:
            self.desired_velocity.fill(0.0)
            self.desired_acceleration.fill(0.0)
            lift_duration = self.plan["lift_duration"]
            advance_duration = self.plan["advance_duration"]
            if self.elapsed <= lift_duration:
                target = minimum_jerk_position(
                    self.plan["start"],
                    self.plan["lift"],
                    self.elapsed,
                    lift_duration,
                )
                ctx.bimanual_task_phase = "lift"
            elif self.elapsed <= lift_duration + advance_duration:
                target = minimum_jerk_position(
                    self.plan["lift"],
                    self.plan["goal"],
                    self.elapsed - lift_duration,
                    advance_duration,
                )
                ctx.bimanual_task_phase = "advance"
            else:
                target = self.plan["goal"].copy()
                ctx.bimanual_task_phase = "settle"
        target[: self.lower_body_dof] = ctx.seated_lower_body_command()
        ctx.current_cmd_vel.fill(0.0)
        kp, kd = self._gains(ctx)
        return self._motor_frame(target, kp, kd)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if self.plan is None:
            return
        safety_reason = ctx.evaluate_seated_safety()
        tactile_grace = float(self.plan.get("tactile_grace_sec", 0.0))
        if (
            safety_reason
            and self.elapsed < tactile_grace
            and "tactile state stale" in safety_reason
        ):
            safety_reason = ""
        if (
            safety_reason
            and self.plan.get("request_full_reset", False)
            and ctx.seated_fault_code == "tactile_timeout"
            and ctx.seated_live_tactile_ready()
        ):
            self.recovery_elapsed += dt
            recovery_stable = float(
                ctx.seated_config["reset"].get(
                    "arm_return_recovery_stable_sec", 0.10
                )
            )
            if self.recovery_elapsed >= recovery_stable:
                ctx.seated_fault_code = ""
                ctx.seated_fault_reason = ""
                ctx.get_logger().info(
                    "reset arm return tactile stream recovered; "
                    "resuming the frozen trajectory"
                )
                safety_reason = ""
        else:
            self.recovery_elapsed = 0.0
        if safety_reason:
            self.unsafe_elapsed += dt
            ctx.bimanual_task_status = "paused"
            ctx.bimanual_task_phase = "paused_tactile"
            frame = self.get_motor_frame(ctx, 0.0, False)
            if frame is not None:
                ctx.set_motor_target(
                    *frame,
                    desired_velocity=np.zeros(ctx.dof_num),
                    desired_acceleration=np.zeros(ctx.dof_num),
                )
            ctx.bimanual_task_phase = "paused_tactile"
            pause_timeout = float(
                ctx.seated_config["reset"].get(
                    "arm_return_pause_timeout_sec", 0.30
                )
            )
            if self.unsafe_elapsed >= pause_timeout:
                self._finish(ctx, "safety_aborted", hold_current=True)
            return

        self.unsafe_elapsed = 0.0
        self.recovery_elapsed = 0.0
        ctx.bimanual_task_status = "running"
        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(
                *frame,
                desired_velocity=self.desired_velocity,
                desired_acceleration=self.desired_acceleration,
            )
        self.elapsed += dt
        ctx.bimanual_task_elapsed = self.elapsed

        total_motion = self._total_motion_duration()
        if self.elapsed < total_motion + self.plan["settle_duration"]:
            return
        tracking_error = float(
            np.max(
                np.abs(
                    np.asarray(ctx.current_q[15:], dtype=np.float64)
                    - self.plan["goal"][15:]
                )
            )
        )
        ctx.bimanual_plan_summary["tracking_error_rad"] = tracking_error
        if tracking_error > self.plan["max_tracking_error"]:
            ctx.seated_fault_code = "bimanual_tracking_error"
            ctx.seated_fault_reason = (
                f"button-prepose arm tracking error {tracking_error:.3f}rad"
            )
            self._finish(ctx, "tracking_failed", hold_current=True)
            return
        self._finish(ctx, "completed", hold_current=False)

    def _return_waypoint_target(self, ctx: BxiExample) -> np.ndarray:
        path_duration = float(self.plan["return_path_duration"])
        align_duration = float(self.plan["home_align_duration"])
        waypoints = np.asarray(
            self.plan["joint_waypoints"], dtype=np.float64
        )
        if self.return_trajectory is None:
            self.return_trajectory = SmoothJointTrajectory(
                waypoints, path_duration
            )
        if self.align_trajectory is None:
            self.align_trajectory = SmoothJointTrajectory(
                np.stack((waypoints[-1], self.plan["goal"])),
                align_duration,
            )
        if self.desired_velocity is None:
            self.desired_velocity = np.zeros(
                waypoints.shape[1], dtype=np.float64
            )
        if self.desired_acceleration is None:
            self.desired_acceleration = np.zeros(
                waypoints.shape[1], dtype=np.float64
            )
        if self.elapsed <= path_duration:
            sample = self.return_trajectory.sample(self.elapsed)
            target = sample.position
            self.desired_velocity[:] = sample.velocity
            self.desired_acceleration[:] = sample.acceleration
            ctx.bimanual_task_phase = "cartesian_return"
            return target
        if self.elapsed <= path_duration + align_duration:
            sample = self.align_trajectory.sample(
                self.elapsed - path_duration
            )
            self.desired_velocity[:] = sample.velocity
            self.desired_acceleration[:] = sample.acceleration
            ctx.bimanual_task_phase = "home_align"
            return sample.position
        self.desired_velocity.fill(0.0)
        self.desired_acceleration.fill(0.0)
        ctx.bimanual_task_phase = "settle"
        return self.plan["goal"].copy()

    def _total_motion_duration(self) -> float:
        if "joint_waypoints" in self.plan:
            return float(
                self.plan["return_path_duration"]
                + self.plan["home_align_duration"]
            )
        return float(
            self.plan["lift_duration"] + self.plan["advance_duration"]
        )

    def _gains(self, ctx: BxiExample) -> tuple[np.ndarray, np.ndarray]:
        kp = ctx.joint_kp.copy()
        kd = ctx.joint_kd.copy()
        kp[self.lower_body_dof :] *= float(
            self.plan.get("arm_kp_scale", 1.0)
            if self.plan is not None
            else 1.0
        )
        kd[self.lower_body_dof :] *= float(
            self.plan.get("arm_kd_scale", 1.0)
            if self.plan is not None
            else 1.0
        )
        return kp, kd

    def _finish(
        self, ctx: BxiExample, status: str, *, hold_current: bool
    ) -> None:
        task = self.plan.get("task", "button_prepose")
        request_full_reset = bool(
            self.plan.get("request_full_reset", False)
        )
        if hold_current:
            ctx.seated_arm_target = np.asarray(
                ctx.current_q[15:],
                dtype=np.float64,
            ).copy()
        else:
            ctx.seated_arm_target = self.plan["goal"][15:].copy()
        ctx.bimanual_task_status = status
        ctx.bimanual_task_phase = "idle"
        if status == "completed" and request_full_reset:
            ctx.seated_preserve_arms_on_reset = True
            ctx.seated_reset_requested = True
            ctx.bimanual_task_status = "reset_pending"
            ctx.get_logger().info(
                "safe arm return complete; starting full MuJoCo seated reset"
            )
        elif (
            request_full_reset
            and ctx.seated_fault_code == "tactile_timeout"
        ):
            # Missing data alone does not prove the physical support state is
            # unsafe. Keep the measured arm pose under PD and let the CLI retry
            # a freshly planned smooth return once tactile data is live again.
            ctx.seated_preserve_arms_on_reset = False
            ctx.seated_reset_requested = False
            summary = dict(ctx.bimanual_plan_summary)
            summary.update(
                {
                    "bypassed_arm_motion": False,
                    "return_status": status,
                    "reason": "tactile_timeout",
                    "atomic_reset_started": False,
                }
            )
            ctx.bimanual_plan_summary = summary
            ctx.get_logger().warning(
                "safe arm return paused too long for tactile data; "
                "holding the current pose without an atomic state reset"
            )
        elif request_full_reset:
            # This state was entered specifically to make a requested reset
            # visually smooth.  If contact safety or tracking invalidates that
            # optional return motion, do not silently abandon the reset.  The
            # simulation-only atomic reset applies the normal non-zero PD hold
            # and is the safer recovery once support is already questionable.
            ctx.seated_arm_target = (
                ctx.seated_model_joint_pos[15:].copy()
            )
            ctx.seated_preserve_arms_on_reset = False
            ctx.seated_reset_requested = True
            ctx.bimanual_task_status = "emergency_reset_pending"
            summary = dict(ctx.bimanual_plan_summary)
            summary.update(
                {
                    "bypassed_arm_motion": True,
                    "return_status": status,
                    "reason": (
                        ctx.seated_fault_code
                        or f"return_home_{status}"
                    ),
                }
            )
            ctx.bimanual_plan_summary = summary
            ctx.get_logger().warning(
                "safe arm return did not complete "
                f"({status}); continuing with atomic full seated reset"
            )
        elif task == "return_home":
            summary = dict(ctx.bimanual_plan_summary)
            summary.update(
                {
                    "reset_mode": "soft",
                    "return_status": status,
                    "base_state_written": False,
                }
            )
            ctx.bimanual_plan_summary = summary
            if status == "completed":
                ctx.get_logger().info(
                    "soft reset complete; arms are home and the current "
                    "base/lower-body state was preserved"
                )
            else:
                ctx.get_logger().warning(
                    "soft arm return did not complete "
                    f"({status}); holding without an atomic state reset"
                )
        ctx.request_state(
            "seated_hold",
            trigger=f"{task}_{status}",
        )
        self.plan = None


# ---------------------------------------------------------------------------
# Original standing, locomotion, and playback states
# ---------------------------------------------------------------------------
class DanceState(RobotControlState):
    def __init__(self, name: str, state_id: int, start_frame: int = 100):
        super().__init__(name, state_id)
        self.start_frame = start_frame
        self.playing = True

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.dance.timestep = self.start_frame
        if hasattr(ctx.dance, "timeinit"):
            ctx.dance.timeinit = 0.0
        ctx.preheat_model(ctx.dance)

    def on_enter(self, ctx: BxiExample) -> None:
        self.playing = True
        ctx.dance.timestep = self.start_frame

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(
            ctx.dance.target_dof_pos,
            ctx.dance.kps,
            ctx.dance.kds,
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        if ctx.dance.timestep >= ctx.dance.motionpos.shape[0]:
            return None

        qpos = ctx.dance.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
        )

        if self.playing:
            ctx.dance.timestep += 50 * dt  # 模型动画是50hz播放的，dt是推理间隔

        return self._motor_frame(
            qpos,
            ctx.dance.kps,
            ctx.dance.kds,
        )

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.dance.timestep >= ctx.dance.motionpos.shape[0]:
            print("Motion replay finished, resetting simulation.")
            ctx.dance.timestep = self.start_frame
            ctx.request_state(
                "normal",
                trigger="motion_finished",
                transition={
                    "base": "dual_running_blend",
                    "duration": 0.5,
                    "data": {"run_from": False},
                },
            )
            return

        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            print("check safe error, zero_torque!")
            ctx.request_state("zero_torque", trigger="safety")
            return

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)

    def on_action(self, ctx: BxiExample, action_name: str) -> bool:
        if action_name != "toggle_dance_pause":
            return False

        self.playing = not self.playing
        return True


class MotionState(RobotControlState):
    policy_attr = ""
    finish_trigger = "flip_finished"
    end_frame_trim = 0
    end_transition = {}

    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.playing = True

    def _policy(self, ctx: BxiExample) -> Any:
        return getattr(ctx, self.policy_attr)

    def on_enter_transition(self, ctx, from_state, progress, transition):
        policy = self._policy(ctx)
        policy.timestep = policy.start_frame
        return super().on_enter_transition(ctx, from_state, progress, transition)

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        policy = self._policy(ctx)
        if hasattr(policy, "timeinit"):
            policy.timeinit = 0.0
        ctx.preheat_model(policy)

    def on_enter(self, ctx: BxiExample) -> None:
        self.playing = True
        policy = self._policy(ctx)
        policy.timestep = policy.start_frame
        if hasattr(policy, "timeinit"):
            policy.timeinit = 0.0

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        policy = self._policy(ctx)
        qpos = getattr(policy, "target_dof_pos", None)
        if qpos is None:
            qpos = getattr(policy, "default_dof_pos", None)
        if qpos is None:
            return None
        return self._motor_frame(qpos, policy.kps, policy.kds)

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        policy = self._policy(ctx)

        qpos = policy.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
        )

        if self.playing and not on_translation:
            policy.timestep += 50 * dt  # 模型动画是50hz播放的，dt是推理间隔

        return self._motor_frame(qpos, policy.kps, policy.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        policy = self._policy(ctx)

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)

        if policy.timestep > policy.end_frame - self.end_frame_trim:
            print("Motion replay finished, resetting simulation.")
            ctx.request_state(
                "normal", trigger=self.finish_trigger, transition=self.end_transition
            )


class ForwardFlipState(MotionState):
    policy_attr = "forward_flip"
    finish_trigger = "forward_flip_finished"
    end_frame_trim = 125
    end_transition = {
        "base": "dual_running_blend",
        "duration": 1.0,
        "data": {
            "curve": "smootherstep",
            "run_from": True,
        },  # 过渡的时候模型继续推理，同时推理下一个模型
    }


class HandPlayBackState(RobotControlState):
    start_frame = 0
    tail_trim_frames = 0
    return_time = 0.5
    file_name = "applause.pkl"

    def __init__(self, name, state_id):
        super().__init__(name, state_id)
        self.frame = 0.0
        self.applause_data, self.fps = self._load_applause_data()

    def _load_applause_data(self) -> tuple[np.ndarray, float]:
        data_path = os.path.join(
            get_package_share_path("bxi_example_py_elf3"),
            "data",
            self.file_name,
        )
        with open(data_path, "rb") as data_file:
            data = pickle.load(data_file)

        dof_pos = np.asarray(data["dof_pos"], dtype=np.float32)[:, -14:]
        start = min(self.start_frame, dof_pos.shape[0])
        end = max(start, dof_pos.shape[0] - self.tail_trim_frames)
        applause_data = dof_pos[start:end]
        if applause_data.shape[0] == 0:
            raise ValueError(
                f"HandPlayBack data is empty after frame trim: {data_path}"
            )

        return applause_data, float(data["fps"])

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.preheat_model(
            ctx.withoutarm,
            with_cmd_vel=True,
            cmd_vel=self.get_cmd_vel(ctx),
        )

    def on_enter(self, ctx: BxiExample) -> None:
        self.frame = 0.0
        self.playing = True

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        qpos = ctx.withoutarm.target_dof_pos.copy()
        qpos[-14:] = self.applause_data[0]
        return self._motor_frame(qpos, ctx.withoutarm.kps, ctx.withoutarm.kds)

    def get_motor_frame(self, ctx, dt, on_translation):
        cmd_vel = self.get_cmd_vel(ctx)
        qpos, vel = ctx.withoutarm.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
            cmd_vel,
        )
        if self.frame < self.applause_data.shape[0]:
            qpos[-14:] = self.applause_data[int(self.frame)]
        else:
            qpos[-14:] = self.applause_data[-1]
        if self.playing and not on_translation:
            self.frame += self.fps * dt
        return self._motor_frame(qpos, ctx.withoutarm.kps, ctx.withoutarm.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            ctx.request_state("zero_torque", trigger="safety")
            return
        if self.frame >= self.applause_data.shape[0]:
            ctx.request_state(
                "normal",
                trigger="applause_finished",
                transition={
                    "base": "dual_running_blend",
                    "duration": 1.0,
                },
            )
            return
        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)

    def on_action(self, ctx: BxiExample, action_name: str) -> bool:
        if action_name != "toggle_dance_pause":
            return False

        self.playing = not self.playing
        return True


class ApplauseState(HandPlayBackState):
    start_frame = 600
    tail_trim_frames = 600
    file_name = "isaaclab_model/applause.pkl"


class HelloState(RobotControlState):
    def __init__(self, name, state_id):
        super().__init__(name, state_id)

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.preheat_model(
            ctx.withoutarm,
            with_cmd_vel=True,
            cmd_vel=self.get_cmd_vel(ctx),
        )

    def on_enter(self, ctx: BxiExample) -> None:
        self.playing = True
        self.shaketime = 0

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        qpos = ctx.withoutarm.target_dof_pos.copy()
        qpos[22] = -0.9
        qpos[24] = 0.0
        qpos[25] = -0.3
        return self._motor_frame(qpos, ctx.withoutarm.kps, ctx.withoutarm.kds)

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        if self.shaketime < 50:
            self.kp = self.shaketime / 50 * ctx.withoutarm.kps
        cmd_vel = self.get_cmd_vel(ctx)
        qpos, vel = ctx.withoutarm.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
            cmd_vel,
        )
        qpos[22] = -0.9
        qpos[24] = math.sin(self.shaketime / 10) * 0.5
        qpos[25] = -0.3
        if self.playing:
            self.shaketime += 1
        return self._motor_frame(qpos, self.kp, ctx.withoutarm.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            ctx.request_state("zero_torque", trigger="safety")
            return
        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)

    def on_action(self, ctx: BxiExample, action_name: str) -> bool:
        if action_name != "toggle_dance_pause":
            return False

        self.playing = not self.playing
        return True


class RecoverState(RobotControlState):
    end_frame_trim = 0

    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.playing = True
        self.motion_selected = False

    def on_enter_transition(self, ctx, from_state, progress, transition):
        ctx.recover.timestep = ctx.recover.start_frame
        return super().on_enter_transition(ctx, from_state, progress, transition)

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        if self._configure_recover_motion(ctx):
            ctx.preheat_model(ctx.recover)

    def on_enter(self, ctx: BxiExample) -> None:
        self.playing = True
        if not self._configure_recover_motion(ctx):
            ctx.request_state("zero_torque", trigger="recover_pose_rejected")

    def _configure_recover_motion(self, ctx: BxiExample) -> bool:
        eu_ang = quaternion_to_euler_array(ctx.quat_xyzw)
        eu_ang[eu_ang > math.pi] -= 2 * math.pi

        if eu_ang[1] < -(math.pi / 4.0):
            # 躺地上
            ctx.recover.end_frame = 880
            ctx.recover.timestep = 600
            ctx.recover.start_frame = 600
            self.end_frame_trim = 20
            self.motion_selected = True
            return True
        elif eu_ang[1] > (math.pi / 4.0):
            # 趴地上
            ctx.recover.end_frame = 1690
            ctx.recover.timestep = 1350
            ctx.recover.start_frame = 1350
            self.end_frame_trim = 0
            self.motion_selected = True
            return True

        self.motion_selected = False
        return False

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        if not self.motion_selected:
            return None
        return self._motor_frame(
            ctx.recover.target_dof_pos, ctx.recover.kps, ctx.recover.kds
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        if ctx.recover.timestep > ctx.recover.end_frame:
            return None

        qpos = ctx.recover.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
        )

        if self.playing:
            ctx.recover.timestep += 50 * dt  # 模型动画是50hz播放的，dt是推理间隔
        return self._motor_frame(qpos, ctx.recover.kps, ctx.recover.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.recover.timestep > ctx.recover.end_frame - self.end_frame_trim:
            ctx.request_state(
                "normal",
                trigger="recover_finished",
                transition={
                    "base": "dual_running_blend",
                    "duration": 0.5,
                    "data": {"run_from": True},  #
                },
            )
            return

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)


class AmpRunState(RobotControlState):
    def __init__(self, name: str, state_id: int):
        super().__init__(name, state_id)
        self.max_vel = 0.0
        self.pre_cmd_vel_run = np.array([0.0, 0.0, 0.0])
        self.cmd_vel_run = np.array([0.0, 0.0, 0.0])

    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.preheat_model(
            ctx.amp_run,
            with_cmd_vel=True,
            cmd_vel=self.get_cmd_vel(ctx),
        )

    def on_enter(self, ctx: BxiExample) -> None:
        self.max_vel = 0.0
        self.pre_cmd_vel_run = np.array([0.0, 0.0, 0.0])
        self.cmd_vel_run = np.array([0.0, 0.0, 0.0])

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        return self._motor_frame(
            ctx.amp_run.target_dof_pos, ctx.amp_run.kps, ctx.amp_run.kds
        )

    def process_cmd_vel(
        self,
        ctx: BxiExample,
        cmd_vel: np.ndarray,
    ) -> Optional[np.ndarray]:
        self.cmd_vel_run[:2] = 0.98 * self.pre_cmd_vel_run[:2] + 0.02 * cmd_vel[:2]
        self.cmd_vel_run[2] = cmd_vel[2]
        self.pre_cmd_vel_run = self.cmd_vel_run.copy()
        return self.cmd_vel_run

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        cmd_vel = self.get_cmd_vel(ctx)
        qpos, vel = ctx.amp_run.inference_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_wxyz,
            ctx.current_omega,
            cmd_vel,
        )

        if vel[0] > self.max_vel:
            self.max_vel = vel[0]
        if ctx.loop_count >= 100 + int(0.3 / ctx.dt):
            print(self.max_vel)
            ctx.loop_count = int(0.3 / ctx.dt)
            self.max_vel = 0.0

        return self._motor_frame(qpos, ctx.amp_run.kps, ctx.amp_run.kds)

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            print("check safe error, zero_torque!")
            ctx.request_state("zero_torque", trigger="safety")
            return

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)


class NormalRunState(RobotControlState):
    def on_prepare_enter(
        self,
        ctx: BxiExample,
        from_state: StateBehavior[BxiExample],
        transition: TransitionProfile,
    ) -> None:
        super().on_prepare_enter(ctx, from_state, transition)
        ctx.preheat_model(
            ctx.normal_run,
            with_cmd_vel=True,
            cmd_vel=self.get_cmd_vel(ctx),
        )

    def on_enter(self, ctx: BxiExample) -> None:
        if hasattr(ctx.normal_run, "action"):
            ctx.normal_run.action = np.zeros_like(ctx.normal_run.action)

    def get_first_frame(self, ctx: BxiExample) -> Optional[MotorFrame]:
        qpos = ctx.normal_run.default_joint_pos.copy()
        if hasattr(ctx.normal_run, "target_q"):
            qpos += ctx.normal_run.target_q
        return self._motor_frame(
            qpos,
            ctx.normal_run.joint_stiffness,
            ctx.normal_run.joint_damping,
        )

    def get_motor_frame(
        self, ctx: BxiExample, dt: float, on_translation: bool
    ) -> Optional[MotorFrame]:
        cmd_vel = self.get_cmd_vel(ctx)
        qpos = ctx.normal_run.infer_step(
            ctx.current_q,
            ctx.current_dq,
            ctx.current_quat_xyzw,
            ctx.current_omega,
            cmd_vel,
        )
        return self._motor_frame(
            qpos,
            ctx.normal_run.joint_stiffness,
            ctx.normal_run.joint_damping,
        )

    def on_update(self, ctx: BxiExample, dt: float) -> None:
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            print("check safe error, zero_torque!")
            ctx.request_state("zero_torque", trigger="safety")
            return

        frame = self.get_motor_frame(ctx, dt, False)
        if frame is not None:
            ctx.set_motor_target(*frame)
