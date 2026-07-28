"""Recorded dual-arm forward-reach demonstration for seated tactile balance."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import threading
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from bxi_seated_interfaces.action import ExecuteArmPlan
from bxi_seated_interfaces.srv import PlanArmsRelative


SAMPLE_FIELDS = (
    "elapsed_sec",
    "demo_phase",
    "controller_phase",
    "controller_progress",
    "stable",
    "fault_code",
    "base_x_m",
    "base_y_m",
    "base_z_m",
    "roll_deg",
    "pitch_deg",
    "support_margin_m",
    "seat_force_n",
    "left_foot_force_n",
    "right_foot_force_n",
    "max_qp_joint_offset_rad",
    "max_desired_arm_speed_rad_s",
    "max_desired_arm_acceleration_rad_s2",
    "max_arm_feedforward_torque_nm",
    "max_arm_bias_torque_nm",
    "max_arm_inertia_torque_nm",
    "max_arm_measured_effort_nm",
    "arm_feedforward_saturated",
    "arm_feedforward_saturation_count",
    "tilt_delta_deg",
    "base_delta_m",
)


class DemoFailure(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = str(code)


class BimanualDemo(Node):
    def __init__(self):
        super().__init__("elf3_seated_bimanual_demo")
        self.ready_client = self.create_client(
            Trigger, "/elf3/seated/cartesian/ready"
        )
        self.stop_client = self.create_client(
            Trigger, "/elf3/seated/cartesian/stop"
        )
        self.reset_client = self.create_client(Trigger, "/elf3/seated/reset")
        self.plan_client = self.create_client(
            PlanArmsRelative, "/elf3/seated/cartesian/plan_relative"
        )
        self.action_client = ActionClient(
            self, ExecuteArmPlan, "/elf3/seated/cartesian/execute_plan"
        )
        self.heartbeat_pub = self.create_publisher(
            Empty, "/elf3/seated/cartesian/cli_heartbeat", 1
        )
        self.create_timer(0.5, lambda: self.heartbeat_pub.publish(Empty()))
        self.create_subscription(String, "/elf3/seated/status", self._status, 20)
        self.latest = None
        self.recording = False
        self.demo_phase = "waiting"
        self.started = 0.0
        self.samples = []
        self.feedback = []

    def _status(self, message):
        try:
            status = json.loads(message.data)
        except json.JSONDecodeError:
            return
        self.latest = status
        if not self.recording:
            return
        base = status.get("base", {})
        balance = status.get("balance", {})
        contacts = status.get("contacts", {})
        control = status.get("control", {})
        position = list(base.get("position", [])) + [float("nan")] * 3
        offsets = [float(value) for value in balance.get("joint_offsets_rad", [])]

        def maximum_absolute(field):
            values = [float(value) for value in control.get(field, [])]
            return max((abs(value) for value in values), default=0.0)

        self.samples.append(
            {
                "elapsed_sec": time.monotonic() - self.started,
                "demo_phase": self.demo_phase,
                "controller_phase": str(
                    status.get("cartesian", {}).get("phase", "")
                ),
                "controller_progress": float(
                    status.get("cartesian", {}).get("progress", 0.0)
                ),
                "stable": int(bool(status.get("stable", False))),
                "fault_code": str(status.get("fault_code", "")),
                "base_x_m": float(position[0]),
                "base_y_m": float(position[1]),
                "base_z_m": float(position[2]),
                "roll_deg": float(base.get("roll_deg", float("nan"))),
                "pitch_deg": float(base.get("pitch_deg", float("nan"))),
                "support_margin_m": float(
                    balance.get("support_margin_m", float("nan"))
                ),
                "seat_force_n": float(contacts.get("seat", float("nan"))),
                "left_foot_force_n": float(
                    contacts.get("left_foot", float("nan"))
                ),
                "right_foot_force_n": float(
                    contacts.get("right_foot", float("nan"))
                ),
                "max_qp_joint_offset_rad": max(
                    (abs(value) for value in offsets), default=0.0
                ),
                "max_desired_arm_speed_rad_s": maximum_absolute(
                    "arm_desired_velocity_rad_s"
                ),
                "max_desired_arm_acceleration_rad_s2": maximum_absolute(
                    "arm_desired_acceleration_rad_s2"
                ),
                "max_arm_feedforward_torque_nm": maximum_absolute(
                    "arm_feedforward_torque_nm"
                ),
                "max_arm_bias_torque_nm": maximum_absolute(
                    "arm_bias_torque_nm"
                ),
                "max_arm_inertia_torque_nm": maximum_absolute(
                    "arm_inertia_torque_nm"
                ),
                "max_arm_measured_effort_nm": maximum_absolute(
                    "arm_measured_effort_nm"
                ),
                "arm_feedforward_saturated": int(
                    bool(control.get("arm_feedforward_saturated", False))
                ),
                "arm_feedforward_saturation_count": int(
                    control.get("arm_feedforward_saturation_count", 0)
                ),
            }
        )

    @staticmethod
    def wait_future(future, timeout, label):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            raise RuntimeError(f"timeout waiting for {label}")
        return future.result()

    def wait_status(self, predicate, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.latest is not None and predicate(self.latest):
                return
            time.sleep(0.05)
        raise RuntimeError(f"timeout waiting for {label}")

    def wait_stable(self, duration, timeout, label):
        """Require the complete safe seated predicate continuously."""

        stable_since = None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.latest
            balance = {} if status is None else status.get("balance", {})
            if (
                status is not None
                and status.get("reset_phase") == "idle"
                and str(status.get("fault_code", ""))
            ):
                raise DemoFailure(
                    str(status["fault_code"]),
                    f"{label} failed: {status.get('fault', '')}",
                )
            ready = bool(
                status is not None
                and status.get("support_mode") == "contact"
                and status.get("reset_phase") == "idle"
                and bool(status.get("stable", False))
                and not str(status.get("fault_code", ""))
                and bool(balance.get("enabled", False))
                and bool(balance.get("contacts_valid", False))
                and str(balance.get("qp_status", ""))
                in ("solved", "solved_inaccurate")
            )
            now = time.monotonic()
            if ready:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= duration:
                    return
            else:
                stable_since = None
            time.sleep(0.05)
        raise DemoFailure(
            "stability_timeout",
            f"timeout waiting for {duration:.1f}s continuous {label}",
        )

    def trigger(self, client, label):
        if not client.wait_for_service(timeout_sec=5.0):
            raise DemoFailure("service_unavailable", f"service unavailable: {label}")
        response = self.wait_future(client.call_async(Trigger.Request()), 10.0, label)
        if response is None or not response.success:
            message = "no response" if response is None else response.message
            raise DemoFailure("trigger_failed", f"{label} failed: {message}")
        return response

    def reset_and_wait(self, label, attempts=2):
        """Complete a seated reset, retrying one transient contact-gate failure."""

        last_error = None
        for attempt in range(1, attempts + 1):
            reset_count = int((self.latest or {}).get("reset_count", 0))
            self.trigger(self.reset_client, label)
            try:
                self.wait_status(
                    lambda status: (
                        int(status.get("reset_count", 0)) > reset_count
                        and status.get("reset_phase") == "idle"
                        and bool(status.get("stable", False))
                        and not str(status.get("fault_code", ""))
                    ),
                    30.0,
                    f"completed {label}",
                )
                return
            except RuntimeError as error:
                last_error = error
                if attempt < attempts:
                    status = self.latest or {}
                    self.get_logger().warning(
                        f"{label} attempt {attempt} did not complete; "
                        "retrying explicit reset "
                        f"(phase={status.get('reset_phase', '')}, "
                        f"fault={status.get('fault_code', '')})"
                    )
        raise last_error

    def plan(self, delta_x, delta_z, duration):
        if not self.plan_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("Cartesian planning service unavailable")
        request = PlanArmsRelative.Request()
        request.move_left = True
        request.move_right = True
        request.left_delta_m.x = delta_x
        request.left_delta_m.z = delta_z
        request.right_delta_m.x = delta_x
        request.right_delta_m.z = delta_z
        request.duration_sec = duration
        response = self.wait_future(
            self.plan_client.call_async(request), 30.0, "dual-arm plan"
        )
        if response is None or not response.valid:
            code = "no_response" if response is None else response.error_code
            message = "" if response is None else response.message
            raise DemoFailure(code, f"dual-arm plan failed ({code}): {message}")
        return response

    def execute(self, plan_id):
        if not self.action_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("Cartesian action unavailable")
        goal = ExecuteArmPlan.Goal()
        goal.plan_id = int(plan_id)
        handle = self.wait_future(
            self.action_client.send_goal_async(
                goal, feedback_callback=self._action_feedback
            ),
            10.0,
            "goal acceptance",
        )
        if handle is None or not handle.accepted:
            raise DemoFailure(
                "goal_rejected", "dual-arm execution was rejected"
            )
        wrapped = self.wait_future(
            handle.get_result_async(), 30.0, "dual-arm execution"
        )
        return wrapped.result

    def _action_feedback(self, message):
        value = message.feedback
        self.feedback.append(
            {
                "phase": value.phase,
                "progress": float(value.progress),
                "support_margin_m": float(value.support_margin_m),
                "base_tilt_deg": float(value.base_tilt_deg),
                "max_arm_tracking_error_rad": float(
                    value.max_arm_tracking_error_rad
                ),
            }
        )


def summarize(rows, result, configuration, status):
    baseline = [row for row in rows if row["demo_phase"] == "baseline"]
    active = [
        row for row in rows
        if row["demo_phase"] in ("motion", "hold")
    ]
    execution = {
        "available": result is not None,
        "success": bool(result is not None and result.success),
        "error_code": "" if result is None else str(result.error_code),
        "message": "" if result is None else str(result.message),
        "left_position_error_m": (
            float("nan")
            if result is None
            else float(result.left_position_error_m)
        ),
        "right_position_error_m": (
            float("nan")
            if result is None
            else float(result.right_position_error_m)
        ),
        "left_orientation_error_deg": (
            float("nan")
            if result is None
            else float(result.left_orientation_error_deg)
        ),
        "right_orientation_error_deg": (
            float("nan")
            if result is None
            else float(result.right_orientation_error_deg)
        ),
    }
    summary = {
        "configuration": configuration,
        "payload_mass_each_kg": float(
            status.get("experiment", {}).get("hand_payload_mass_each_kg", 0.0)
        ),
        "execution": execution,
        "metrics": {
            "available": False,
            "sample_count": len(rows),
            "baseline_sample_count": len(baseline),
            "active_sample_count": len(active),
            "fault_codes": sorted(
                {row["fault_code"] for row in rows if row["fault_code"]}
            ),
            "active_fault_codes": sorted(
                {row["fault_code"] for row in active if row["fault_code"]}
            ),
        },
    }
    if not baseline or not active:
        for row in rows:
            row["tilt_delta_deg"] = float("nan")
            row["base_delta_m"] = float("nan")
        return summary

    roll_zero = statistics.fmean(row["roll_deg"] for row in baseline)
    pitch_zero = statistics.fmean(row["pitch_deg"] for row in baseline)
    position_zero = [
        statistics.fmean(row[key] for row in baseline)
        for key in ("base_x_m", "base_y_m", "base_z_m")
    ]
    for row in rows:
        row["tilt_delta_deg"] = math.hypot(
            row["roll_deg"] - roll_zero,
            row["pitch_deg"] - pitch_zero,
        )
        row["base_delta_m"] = math.sqrt(
            sum(
                (row[key] - position_zero[index]) ** 2
                for index, key in enumerate(
                    ("base_x_m", "base_y_m", "base_z_m")
                )
            )
        )
    summary["metrics"].update(
        {
            "available": True,
            "baseline_pitch_deg": pitch_zero,
            "tilt_delta_peak_deg": max(row["tilt_delta_deg"] for row in active),
            "base_delta_peak_m": max(row["base_delta_m"] for row in active),
            "minimum_support_margin_m": min(
                row["support_margin_m"] for row in active
            ),
            "maximum_qp_joint_offset_rad": max(
                row["max_qp_joint_offset_rad"] for row in active
            ),
            "maximum_desired_arm_speed_rad_s": max(
                row["max_desired_arm_speed_rad_s"] for row in active
            ),
            "maximum_desired_arm_acceleration_rad_s2": max(
                row["max_desired_arm_acceleration_rad_s2"] for row in active
            ),
            "maximum_arm_feedforward_torque_nm": max(
                row["max_arm_feedforward_torque_nm"] for row in active
            ),
            "maximum_arm_bias_torque_nm": max(
                row["max_arm_bias_torque_nm"] for row in active
            ),
            "maximum_arm_inertia_torque_nm": max(
                row["max_arm_inertia_torque_nm"] for row in active
            ),
            "maximum_arm_measured_effort_nm": max(
                row["max_arm_measured_effort_nm"] for row in active
            ),
            "feedforward_saturation_samples": sum(
                row["arm_feedforward_saturated"] for row in active
            ),
            "feedforward_saturation_count_final": int(
                active[-1]["arm_feedforward_saturation_count"]
            ),
            "seat_force_range_n": [
                min(row["seat_force_n"] for row in active),
                max(row["seat_force_n"] for row in active),
            ],
            "left_foot_force_range_n": [
                min(row["left_foot_force_n"] for row in active),
                max(row["left_foot_force_n"] for row in active),
            ],
            "right_foot_force_range_n": [
                min(row["right_foot_force_n"] for row in active),
                max(row["right_foot_force_n"] for row in active),
            ],
            "stable_fraction": statistics.fmean(row["stable"] for row in rows),
            "active_stable_fraction": statistics.fmean(
                row["stable"] for row in active
            ),
        }
    )
    return summary


def write_artifacts(output, rows, summary):
    with (output / "samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in SAMPLE_FIELDS}
            for row in rows
        )
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(
            summary,
            stream,
            ensure_ascii=False,
            indent=2,
            allow_nan=True,
        )


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Execute and record a synchronized seated dual-arm reach."
    )
    parser.add_argument("--delta-x", type=float, default=0.08)
    parser.add_argument("--delta-z", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--baseline", type=float, default=2.0)
    parser.add_argument("--preview-pause", type=float, default=2.0)
    parser.add_argument("--hold", type=float, default=2.0)
    parser.add_argument(
        "--pre-stability-sec",
        type=float,
        default=0.5,
        help="Continuous safe state required before motion; use 600 for acceptance.",
    )
    parser.add_argument(
        "--post-stability-sec",
        type=float,
        default=0.5,
        help="Continuous safe state required after reset; use 600 for acceptance.",
    )
    parser.add_argument("--stability-timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--skip-initial-reset",
        action="store_true",
        help="Use only when an externally verified reset was just completed.",
    )
    parser.add_argument("--output-dir", default="")
    parsed = parser.parse_args(args)
    if math.hypot(parsed.delta_x, parsed.delta_z) > 0.15:
        parser.error("Cartesian displacement must not exceed 0.15 m")
    if min(
        parsed.duration,
        parsed.baseline,
        parsed.preview_pause,
        parsed.hold,
        parsed.stability_timeout_sec,
    ) <= 0.0:
        parser.error("all phase durations must be positive")
    if min(parsed.pre_stability_sec, parsed.post_stability_sec) < 0.0:
        parser.error("stability durations must be non-negative")
    return parsed


def main(args=None):
    configuration = parse_args(args)
    output = Path(
        configuration.output_dir
        or "experiment_results/bimanual_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=True)

    rclpy.init(args=[])
    node = BimanualDemo()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    result = None
    plan_details = {}
    failure = None
    cleanup_errors = []
    completed = False
    started_wall = datetime.now().astimezone().isoformat()
    try:
        node.wait_status(
            lambda status: bool(status),
            30.0,
            "first seated status",
        )
        node.started = time.monotonic()
        node.recording = True

        if not configuration.skip_initial_reset:
            node.demo_phase = "initial_reset"
            state = str(
                (node.latest or {}).get("cartesian", {}).get("state", "")
            )
            if state != "seated_hold":
                node.trigger(node.stop_client, "Cartesian stop before reset")
                node.wait_status(
                    lambda status: (
                        status.get("cartesian", {}).get("state")
                        == "seated_hold"
                    ),
                    15.0,
                    "seated hold before initial reset",
                )
            node.reset_and_wait("initial seated reset")

        node.demo_phase = "pre_stability"
        node.wait_stable(
            configuration.pre_stability_sec,
            configuration.stability_timeout_sec,
            "pre-task contact+tactile_qp state",
        )

        node.demo_phase = "baseline"
        time.sleep(configuration.baseline)
        node.trigger(node.ready_client, "Cartesian ready")
        node.demo_phase = "planning"
        plan = node.plan(
            configuration.delta_x,
            configuration.delta_z,
            configuration.duration,
        )
        plan_details = {
            "plan_id": int(plan.plan_id),
            "path_type": str(plan.path_type),
            "estimated_duration_sec": float(plan.estimated_duration_sec),
            "preview_valid": bool(plan.valid),
        }
        print(
            f"Preview {plan.plan_id} valid: path={plan.path_type}, "
            f"duration={plan.estimated_duration_sec:.2f}s"
        )
        node.demo_phase = "preview"
        time.sleep(configuration.preview_pause)
        node.demo_phase = "motion"
        result = node.execute(plan.plan_id)
        if result is None or not result.success:
            code = "no_result" if result is None else result.error_code
            message = "no Action result" if result is None else result.message
            raise DemoFailure(code, f"dual-arm execution failed: {message}")
        node.demo_phase = "hold"
        time.sleep(configuration.hold)

        node.demo_phase = "return"
        node.trigger(node.stop_client, "Cartesian stop")
        node.wait_status(
            lambda status: (
                status.get("cartesian", {}).get("state") == "seated_hold"
                and bool(status.get("stable", False))
                and bool(status.get("balance", {}).get("contacts_valid", False))
                and status.get("reset_phase") == "idle"
            ),
            15.0,
            "stable seated hold before final reset",
        )
        node.demo_phase = "final_reset"
        node.reset_and_wait("final seated reset")
        node.demo_phase = "post_stability"
        node.wait_stable(
            configuration.post_stability_sec,
            configuration.stability_timeout_sec,
            "post-task contact+tactile_qp state",
        )
        completed = True
    except Exception as error:
        failure = {
            "error_code": str(
                getattr(error, "code", type(error).__name__)
            ),
            "type": type(error).__name__,
            "message": str(error),
            "phase": node.demo_phase,
        }
        node.get_logger().error(
            f"bimanual demo failed in {node.demo_phase}: {error}"
        )
        node.demo_phase = "failure_cleanup"
        try:
            node.trigger(node.stop_client, "failure Cartesian stop")
        except Exception as cleanup_error:
            cleanup_errors.append(
                f"stop: {type(cleanup_error).__name__}: {cleanup_error}"
            )
        try:
            node.wait_status(
                lambda status: (
                    status.get("cartesian", {}).get("state")
                    == "seated_hold"
                ),
                10.0,
                "seated hold during failure cleanup",
            )
            reset_count = int((node.latest or {}).get("reset_count", 0))
            node.trigger(node.reset_client, "failure seated reset")
            node.wait_status(
                lambda status: (
                    int(status.get("reset_count", 0)) > reset_count
                    and status.get("reset_phase") == "idle"
                ),
                30.0,
                "failure cleanup reset",
            )
        except Exception as cleanup_error:
            cleanup_errors.append(
                f"reset: {type(cleanup_error).__name__}: {cleanup_error}"
            )
    finally:
        summary = summarize(
            node.samples,
            result,
            vars(configuration),
            node.latest or {},
        )
        summary.update(
            {
                "completed": bool(completed),
                "failure": failure,
                "cleanup_errors": cleanup_errors,
                "plan": plan_details,
                "feedback": list(node.feedback),
                "last_status": node.latest,
                "started_at": started_wall,
                "finished_at": datetime.now().astimezone().isoformat(),
            }
        )
        write_artifacts(output, node.samples, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True))
        print(f"RESULT_DIR={output.resolve()}")
        node.recording = False
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failure is not None:
        raise SystemExit(
            f"{failure['error_code']}: {failure['message']} "
            f"(diagnostics: {output.resolve()})"
        )


if __name__ == "__main__":
    main()
