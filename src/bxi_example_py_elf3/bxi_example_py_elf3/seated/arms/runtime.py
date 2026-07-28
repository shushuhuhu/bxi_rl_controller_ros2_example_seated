"""ROS-facing lifecycle for previewed seated Cartesian arm plans."""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
import math
import multiprocessing
from threading import Lock
import time

import numpy as np
from geometry_msgs.msg import Pose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty
from std_srvs.srv import Trigger

from bxi_seated_interfaces.action import ExecuteArmPlan
from bxi_seated_interfaces.msg import ArmTargetPreview
from bxi_seated_interfaces.srv import PlanArmsRelative
from bxi_example_py_elf3.seated.arms.planner import (
    CartesianArmPlanner,
    CartesianPlan,
    CartesianPlanningError,
    initialize_planner_worker,
    plan_in_worker,
)
from bxi_example_py_elf3.utils.tfs import quaternion_to_rotation_matrix


TERMINAL_STATUSES = {"completed", "cancelled", "aborted", "failed"}


class CartesianRuntime:
    def __init__(self, node):
        self.node = node
        self.planner = CartesianArmPlanner(
            node.arm_kinematics, node.seated_config
        )
        self.planning_timeout = float(
            node.seated_config["workcell"]["arm_motion"]["cartesian"].get(
                "planning_timeout_sec", 10.0
            )
        )
        if self.planning_timeout <= 0.0:
            raise ValueError("Cartesian planning timeout must be positive")
        self.planning_pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_planner_worker,
            initargs=(
                node.arm_kinematics.model_path,
                node.arm_kinematics.joint_margin_rad,
                node.seated_config,
            ),
        )
        atexit.register(self._shutdown_planning_pool)
        self.lock = Lock()
        self.next_plan_id = 1
        self.current_preview_id = 0
        self.preview_plan: CartesianPlan | None = None
        self.preview_targets: dict[str, np.ndarray] = {}
        self.preview_rotations: dict[str, np.ndarray] = {}
        self.preview_valid = False
        self.preview_error_code = ""
        self.preview_reason = ""
        self.active_plan: CartesianPlan | None = None
        self.task_status = "idle"
        self.phase = "idle"
        self.progress = 0.0
        self.stop_requested = False
        self.stop_sequence = 0
        self.accepted_stop_sequence = 0
        self.ready_requested = False
        self.last_result = self._empty_result()
        self.last_cli_heartbeat = None
        self.preview_pub = None
        self.action_server = None

    def init_ros(self, callback_group):
        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.preview_pub = self.node.create_publisher(
            ArmTargetPreview, "/elf3/seated/target_preview", qos
        )
        self.plan_service = self.node.create_service(
            PlanArmsRelative,
            "/elf3/seated/cartesian/plan_relative",
            self.plan_callback,
            callback_group=callback_group,
        )
        self.ready_service = self.node.create_service(
            Trigger,
            "/elf3/seated/cartesian/ready",
            self.ready_callback,
            callback_group=callback_group,
        )
        self.stop_service = self.node.create_service(
            Trigger,
            "/elf3/seated/cartesian/stop",
            self.stop_callback,
            callback_group=callback_group,
        )
        self.clear_service = self.node.create_service(
            Trigger,
            "/elf3/seated/cartesian/clear",
            self.clear_callback,
            callback_group=callback_group,
        )
        self.heartbeat_sub = self.node.create_subscription(
            Empty,
            "/elf3/seated/cartesian/cli_heartbeat",
            self.heartbeat_callback,
            1,
            callback_group=callback_group,
        )
        self.action_server = ActionServer(
            self.node,
            ExecuteArmPlan,
            "/elf3/seated/cartesian/execute_plan",
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=callback_group,
        )
        self.publish_hidden("startup")

    def heartbeat_callback(self, _message):
        self.last_cli_heartbeat = time.monotonic()

    def ready_callback(self, _request, response):
        error = self.readiness_error(allow_hold=True)
        if error:
            response.success = False
            response.message = error
            return response
        with self.lock:
            self.stop_requested = False
        self.clear("ready")
        state = self.node.state_machine.current_state_name
        if state == "seated_hold":
            self.ready_requested = True
            with self.node.lock_in:
                self.node.pending_remote_events.append("cartesian_ready_event")
        else:
            self.ready_requested = False
        response.success = True
        response.message = "Cartesian preview ready; enter l/r/b coordinates"
        return response

    def stop_callback(self, _request, response):
        with self.lock:
            self.stop_requested = True
            self.stop_sequence += 1
            self.ready_requested = False
            task_active = self.task_status in (
                "planning", "queued", "running", "paused"
            )
            if task_active:
                self.task_status = "cancelled"
                self.phase = "idle"
                self.last_result = self._empty_result()
                self.last_result["error_code"] = "cancelled"
                self.last_result["message"] = "Cartesian motion cancelled"
        state = self.node.state_machine.current_state_name
        if state == "cartesian_ready":
            with self.node.lock_in:
                self.node.pending_remote_events.append("cartesian_stop_event")
        elif state not in ("cartesian_motion", "seated_hold"):
            response.success = False
            response.message = f"cannot stop Cartesian task from state {state}"
            return response
        self.clear("stop", preserve_task=task_active)
        response.success = True
        response.message = "Cartesian motion stop requested; arms will hold"
        return response

    def clear_callback(self, _request, response):
        if self.node.state_machine.current_state_name == "cartesian_motion":
            response.success = False
            response.message = "use ! to stop an active motion before clearing"
            return response
        self.clear("operator_clear")
        response.success = True
        response.message = "Cartesian preview cleared"
        return response

    def plan_callback(self, request, response):
        with self.lock:
            plan_id = self.next_plan_id
            self.next_plan_id += 1
            self.current_preview_id = plan_id
        response.plan_id = plan_id
        current, base, base_rotation = self.snapshot_state()
        targets = {}
        rotations = {}
        try:
            error = self.readiness_error(allow_ready_pending=True)
            if error:
                raise CartesianPlanningError("not_ready", error)
            targets, rotations = self.planner.relative_targets(
                current,
                bool(request.move_left),
                _vector(request.left_delta_m),
                bool(request.move_right),
                _vector(request.right_delta_m),
            )
            # Publish the requested location before CPU-heavy validation.  It
            # is deliberately red/non-executable until IK and collision checks
            # complete, then atomically changes to the valid side colour.
            with self.lock:
                self.preview_plan = None
                self.preview_targets = targets
                self.preview_rotations = rotations
                self.preview_valid = False
                self.preview_error_code = "planning"
                self.preview_reason = "IK and collision checks in progress"
            self.publish_preview(ArmTargetPreview.INVALID)
            plan = self.plan_isolated(
                plan_id,
                current,
                base,
                base_rotation,
                targets,
                rotations,
                float(request.duration_sec),
            )
            with self.lock:
                self.preview_plan = plan
                self.preview_targets = targets
                self.preview_rotations = rotations
                self.preview_valid = True
                self.preview_error_code = ""
                self.preview_reason = ""
            response.valid = True
            response.path_type = plan.path_type
            response.estimated_duration_sec = float(plan.duration)
            response.message = "preview valid; inspect MuJoCo and type go to execute"
            self._fill_target_response(response, targets, rotations)
            self.publish_preview(ArmTargetPreview.VALID)
        except CartesianPlanningError as error:
            if error.targets:
                targets = error.targets
                rotations = error.rotations
            with self.lock:
                self.preview_plan = None
                self.preview_targets = targets
                self.preview_rotations = rotations
                self.preview_valid = False
                self.preview_error_code = error.code
                self.preview_reason = str(error)
            response.valid = False
            response.error_code = error.code
            response.message = str(error)
            self._fill_target_response(response, targets, rotations)
            if targets:
                self.publish_preview(ArmTargetPreview.INVALID)
            else:
                self.publish_hidden(str(error))
        return response

    def goal_callback(self, goal_request):
        with self.lock:
            valid = (
                self.preview_valid
                and self.preview_plan is not None
                and self.preview_plan.plan_id == int(goal_request.plan_id)
                and self.task_status not in (
                    "planning", "queued", "running", "paused"
                )
            )
            if valid:
                self.accepted_stop_sequence = self.stop_sequence
        return GoalResponse.ACCEPT if valid else GoalResponse.REJECT

    def cancel_callback(self, _goal_handle):
        with self.lock:
            self.stop_requested = True
        return CancelResponse.ACCEPT

    def execute_callback(self, goal_handle):
        result = ExecuteArmPlan.Result()
        plan_id = int(goal_handle.request.plan_id)
        with self.lock:
            cancelled_before_start = (
                self.stop_requested
                or self.stop_sequence != self.accepted_stop_sequence
            )
            accepted_stop_sequence = self.accepted_stop_sequence
            targets = {name: value.copy() for name, value in self.preview_targets.items()}
            rotations = {name: value.copy() for name, value in self.preview_rotations.items()}
            requested_duration = (
                0.0 if self.preview_plan is None else self.preview_plan.duration
            )
            if not cancelled_before_start:
                self.task_status = "planning"
        if cancelled_before_start:
            result.error_code = "cancelled"
            result.message = "Cartesian motion cancelled before execution"
            goal_handle.canceled()
            return result
        try:
            error = self.readiness_error()
            if error:
                raise CartesianPlanningError("balance_invalid", error)
            current, base, base_rotation = self.snapshot_state()
            plan = self.plan_isolated(
                plan_id,
                current,
                base,
                base_rotation,
                targets,
                rotations,
                requested_duration,
            )
        except CartesianPlanningError as error:
            with self.lock:
                self.preview_valid = False
                self.preview_error_code = error.code
                self.preview_reason = str(error)
                self.task_status = "failed"
            self.publish_preview(ArmTargetPreview.INVALID)
            result.error_code = error.code
            result.message = f"execution replan failed: {error}"
            goal_handle.abort()
            return result

        with self.lock:
            cancelled_after_planning = (
                self.stop_requested
                or self.stop_sequence != accepted_stop_sequence
            )
            if cancelled_after_planning:
                self.task_status = "cancelled"
                self.phase = "idle"
                self.active_plan = None
                self.last_result = self._empty_result()
                self.last_result["error_code"] = "cancelled"
                self.last_result["message"] = "Cartesian motion cancelled"
        if cancelled_after_planning:
            result.error_code = "cancelled"
            result.message = "Cartesian motion cancelled during confirmation"
            goal_handle.canceled()
            return result

        with self.lock:
            self.active_plan = plan
            self.task_status = "queued"
            self.phase = "waiting"
            self.progress = 0.0
        self.publish_preview(ArmTargetPreview.EXECUTING)
        with self.node.lock_in:
            self.node.pending_remote_events.append("cartesian_execute_event")

        while True:
            if goal_handle.is_cancel_requested:
                with self.lock:
                    self.stop_requested = True
            with self.lock:
                status = self.task_status
            feedback_values = self.feedback_snapshot()
            feedback = ExecuteArmPlan.Feedback()
            feedback.phase = feedback_values["phase"]
            feedback.progress = float(feedback_values["progress"])
            feedback.support_margin_m = float(feedback_values["support_margin_m"])
            feedback.base_tilt_deg = float(feedback_values["base_tilt_deg"])
            feedback.max_arm_tracking_error_rad = float(
                feedback_values["max_arm_tracking_error_rad"]
            )
            goal_handle.publish_feedback(feedback)
            if status in TERMINAL_STATUSES:
                break
            time.sleep(0.05)

        with self.lock:
            values = dict(self.last_result)
        result.success = status == "completed"
        result.error_code = str(values["error_code"])
        result.message = str(values["message"])
        result.left_position_error_m = float(values["left_position_error_m"])
        result.right_position_error_m = float(values["right_position_error_m"])
        result.left_orientation_error_deg = float(values["left_orientation_error_deg"])
        result.right_orientation_error_deg = float(values["right_orientation_error_deg"])
        if status == "completed":
            goal_handle.succeed()
        elif status == "cancelled" or goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def readiness_error(self, allow_hold=False, allow_ready_pending=False):
        if self.node.support_mode != "contact" or self.node.balance_controller_name != "tactile_qp":
            return "Cartesian preview requires contact + tactile_qp"
        if self.node.seated_reset_phase != "idle" or self.node.step < 2:
            return "seated reset is not complete"
        allowed = {"cartesian_ready"}
        if allow_hold:
            allowed.add("seated_hold")
        state = self.node.state_machine.current_state_name
        if (
            allow_ready_pending
            and state == "seated_hold"
            and self.ready_requested
        ):
            state = "cartesian_ready"
        if state not in allowed:
            return f"Cartesian preview unavailable in state {state}"
        balance = self.node.balance_status_snapshot(
            self.node.balance_contact_state or {}
        )
        if not balance.get("enabled", False):
            return "tactile balance controller is disabled"
        if not balance.get("contacts_valid", False):
            return "tactile support contacts are invalid"
        if str(balance.get("qp_status", "")) not in ("solved", "solved_inaccurate"):
            return f"balance QP is {balance.get('qp_status', 'unknown')}"
        return ""

    def plan_isolated(
        self,
        plan_id,
        current,
        base,
        base_rotation,
        targets,
        rotations,
        requested_duration,
    ):
        """Run CPU-heavy IK outside the ROS process so tactile QP stays live."""

        future = self.planning_pool.submit(
            plan_in_worker,
            int(plan_id),
            np.asarray(current, dtype=np.float64),
            np.asarray(base, dtype=np.float64),
            np.asarray(base_rotation, dtype=np.float64),
            {name: np.asarray(value, dtype=np.float64) for name, value in targets.items()},
            {name: np.asarray(value, dtype=np.float64) for name, value in rotations.items()},
            float(requested_duration),
        )
        try:
            valid, plan, error_code, message = future.result(
                timeout=self.planning_timeout
            )
        except FutureTimeout as error:
            future.cancel()
            raise CartesianPlanningError(
                "planning_timeout",
                f"Cartesian planning exceeded {self.planning_timeout:.1f}s",
            ) from error
        except Exception as error:
            raise CartesianPlanningError(
                "planning_timeout", f"isolated planner failed: {error}"
            ) from error
        if not valid:
            raise CartesianPlanningError(error_code, message)
        return plan

    def _shutdown_planning_pool(self):
        pool = getattr(self, "planning_pool", None)
        if pool is not None:
            self.planning_pool = None
            pool.shutdown(wait=False, cancel_futures=True)

    def shutdown(self):
        """Release action and worker resources while the ROS context is valid."""

        action_server = self.action_server
        self.action_server = None
        if action_server is not None:
            action_server.destroy()
        self._shutdown_planning_pool()

    def snapshot_state(self):
        with self.node.lock_in:
            current = self.node.qpos.copy()
            base = self.node.current_base_position.copy()
            quaternion = self.node.current_base_quat_xyzw.copy()
        return current, base, quaternion_to_rotation_matrix(np.roll(quaternion, 1))

    def clear(self, reason, preserve_task=False):
        with self.lock:
            self.current_preview_id = 0
            self.preview_plan = None
            self.preview_targets = {}
            self.preview_rotations = {}
            self.preview_valid = False
            self.preview_error_code = ""
            self.preview_reason = reason
            if (
                not preserve_task
                and self.task_status not in ("running", "paused", "queued")
            ):
                self.task_status = "idle"
                self.phase = "idle"
                self.progress = 0.0
        self.publish_hidden(reason)

    def maintenance(self):
        """Expire a CLI-owned preview without touching robot commands."""

        heartbeat = self.last_cli_heartbeat
        if heartbeat is None:
            return
        timeout = float(
            self.node.seated_config["workcell"]["arm_motion"]["cartesian"][
                "preview_heartbeat_timeout_sec"
            ]
        )
        with self.lock:
            should_clear = (
                self.preview_plan is not None
                and self.task_status not in ("queued", "running", "paused")
                and time.monotonic() - heartbeat > timeout
            )
        if should_clear:
            self.clear("cli_heartbeat_timeout")

    def finish(self, status, error_code="", message=""):
        result = self.compute_result(error_code, message)
        tolerance_failure = False
        if status == "completed":
            position_limit = self.planner.position_tolerance
            orientation_limit_deg = math.degrees(
                self.planner.orientation_tolerance
            )
            with self.lock:
                plan = self.active_plan
            moved_sides = () if plan is None else plan.target_positions.keys()
            tolerance_failure = any(
                result[f"{side}_position_error_m"] > position_limit
                or result[f"{side}_orientation_error_deg"]
                > orientation_limit_deg
                for side in moved_sides
            )
            if tolerance_failure:
                status = "aborted"
                error_code = "goal_tolerance"
                message = (
                    "final Cartesian error exceeds "
                    f"{position_limit:.3f}m/{orientation_limit_deg:.1f}deg"
                )
                result["error_code"] = error_code
                result["message"] = message
        with self.lock:
            self.task_status = status
            self.phase = "idle"
            self.progress = 1.0 if status == "completed" else self.progress
            self.stop_requested = False
            self.last_result = result
            self.active_plan = None
            self.preview_valid = False
            if status != "completed":
                self.preview_error_code = error_code
                self.preview_reason = message
        if status == "completed":
            self.publish_preview(ArmTargetPreview.REACHED)
        elif tolerance_failure:
            self.publish_preview(ArmTargetPreview.INVALID)
        else:
            self.publish_hidden(message or status)

    def compute_result(self, error_code, message):
        result = self._empty_result()
        result["error_code"] = error_code
        result["message"] = message
        plan = self.active_plan
        if plan is None:
            return result
        current, _, _ = self.snapshot_state()
        for side in ("left", "right"):
            if side not in plan.target_positions:
                continue
            position, rotation = self.node.arm_kinematics.forward_pose(
                side, current[15:22] if side == "left" else current[22:29]
            )
            position_error = float(np.linalg.norm(position - plan.target_positions[side]))
            orientation_error = math.degrees(
                _rotation_angle(plan.target_rotations[side] @ rotation.T)
            )
            result[f"{side}_position_error_m"] = position_error
            result[f"{side}_orientation_error_deg"] = orientation_error
        return result

    def feedback_snapshot(self):
        metrics = self.node.seated_metrics()
        balance = self.node.balance_status_snapshot(
            self.node.balance_contact_state or {}
        )
        tracking = 0.0
        with self.lock:
            plan = self.active_plan
            phase = self.phase
            progress = self.progress
        if plan is not None:
            target = self.node.seated_arm_target
            tracking = float(np.max(np.abs(self.node.current_q[15:] - target)))
        return {
            "phase": phase,
            "progress": progress,
            "support_margin_m": float(balance.get("support_margin_m", -1.0)),
            "base_tilt_deg": math.degrees(float(metrics["tilt"])),
            "max_arm_tracking_error_rad": tracking,
        }

    def status_snapshot(self):
        with self.lock:
            plan = self.preview_plan
            return {
                "state": self.node.state_machine.current_state_name,
                "task_status": self.task_status,
                "phase": self.phase,
                "progress": float(self.progress),
                "plan_id": int(self.current_preview_id),
                "preview_valid": bool(self.preview_valid),
                "path_type": "" if plan is None else plan.path_type,
                "estimated_duration_sec": 0.0 if plan is None else float(plan.duration),
                "last_error_code": self.preview_error_code,
                "reason": self.preview_reason,
                "last_result": dict(self.last_result),
            }

    def publish_hidden(self, reason=""):
        if self.preview_pub is None:
            return
        message = ArmTargetPreview()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.header.frame_id = "torso_link"
        message.status = ArmTargetPreview.HIDDEN
        message.reason = reason
        self.preview_pub.publish(message)

    def publish_preview(self, status):
        if self.preview_pub is None:
            return
        message = ArmTargetPreview()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.header.frame_id = "torso_link"
        with self.lock:
            message.plan_id = int(self.current_preview_id)
            message.status = int(status)
            message.reason = self.preview_reason
            if "left" in self.preview_targets:
                message.left_visible = True
                message.left_pose = _pose(
                    self.preview_targets["left"], self.preview_rotations["left"]
                )
            if "right" in self.preview_targets:
                message.right_visible = True
                message.right_pose = _pose(
                    self.preview_targets["right"], self.preview_rotations["right"]
                )
        self.preview_pub.publish(message)

    def _fill_target_response(self, response, targets, rotations):
        if "left" in targets:
            response.left_target_torso = _pose(targets["left"], rotations["left"])
        if "right" in targets:
            response.right_target_torso = _pose(targets["right"], rotations["right"])

    @staticmethod
    def _empty_result():
        return {
            "error_code": "",
            "message": "",
            "left_position_error_m": 0.0,
            "right_position_error_m": 0.0,
            "left_orientation_error_deg": 0.0,
            "right_orientation_error_deg": 0.0,
        }


def _vector(message):
    return np.array([message.x, message.y, message.z], dtype=np.float64)


def _pose(position, rotation):
    result = Pose()
    result.position.x, result.position.y, result.position.z = (
        float(value) for value in position
    )
    x, y, z, w = _matrix_to_xyzw(rotation)
    result.orientation.x = x
    result.orientation.y = y
    result.orientation.z = z
    result.orientation.w = w
    return result


def _matrix_to_xyzw(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (m[2, 1] - m[1, 2]) / scale
        y = (m[0, 2] - m[2, 0]) / scale
        z = (m[1, 0] - m[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            x, y, z, w = 0.25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[2, 1] - m[1, 2]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            x, y, z, w = (m[0, 1] + m[1, 0]) / scale, 0.25 * scale, (m[1, 2] + m[2, 1]) / scale, (m[0, 2] - m[2, 0]) / scale
        else:
            scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            x, y, z, w = (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, 0.25 * scale, (m[1, 0] - m[0, 1]) / scale
    values = np.array([x, y, z, w], dtype=np.float64)
    values /= max(np.linalg.norm(values), 1e-12)
    return tuple(float(value) for value in values)


def _rotation_angle(rotation):
    return math.acos(
        float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    )
