"""Repeatable PD versus tactile-QP disturbance experiment for seated ELF3."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import time

from geometry_msgs.msg import WrenchStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger


def _finite(value, default=float("nan")):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


class BalanceExperiment(Node):
    """Drive a timed world-frame torso wrench and record seated status."""

    def __init__(self, args):
        super().__init__("elf3_seated_balance_experiment")
        self.args = args
        self.latest_status = None
        self.latest_status_time = 0.0
        self.recording = False
        self.phase = "idle"
        self.phase_started = 0.0
        self.run_started = 0.0
        self.samples = []
        self.status_sub = self.create_subscription(
            String,
            "/elf3/seated/status",
            self._status_callback,
            20,
        )
        wrench_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.wrench_pub = self.create_publisher(
            WrenchStamped,
            "/elf3/seated/experiment/wrench",
            wrench_qos,
        )
        self.balance_client = self.create_client(
            SetBool, "/elf3/seated/balance/enable"
        )
        self.reset_client = self.create_client(
            Trigger, "/elf3/seated/reset"
        )

    def _status_callback(self, message):
        try:
            status = json.loads(message.data)
        except json.JSONDecodeError:
            return
        now = time.monotonic()
        self.latest_status = status
        self.latest_status_time = now
        if self.recording:
            self.samples.append(
                self._flatten_status(
                    status,
                    now - self.run_started,
                    now - self.phase_started,
                    self.phase,
                )
            )

    @staticmethod
    def _flatten_status(status, elapsed, phase_elapsed, phase):
        base = status.get("base", {})
        balance = status.get("balance", {})
        contacts = status.get("contacts", {})
        position = list(base.get("position", [])) + [float("nan")] * 3
        offsets = [
            _finite(value, 0.0)
            for value in balance.get("joint_offsets_rad", [])
        ]
        return {
            "elapsed_sec": elapsed,
            "phase_elapsed_sec": phase_elapsed,
            "phase": phase,
            "stable": int(bool(status.get("stable", False))),
            "fault_code": str(status.get("fault_code", "")),
            "base_x_m": _finite(position[0]),
            "base_y_m": _finite(position[1]),
            "base_z_m": _finite(position[2]),
            "roll_deg": _finite(base.get("roll_deg")),
            "pitch_deg": _finite(base.get("pitch_deg")),
            "support_margin_m": _finite(balance.get("support_margin_m")),
            "seat_force_n": _finite(contacts.get("seat")),
            "left_foot_force_n": _finite(contacts.get("left_foot")),
            "right_foot_force_n": _finite(contacts.get("right_foot")),
            "contacts_valid": int(bool(balance.get("contacts_valid", False))),
            "qp_enabled": int(bool(balance.get("enabled", False))),
            "qp_status": str(balance.get("qp_status", "")),
            "max_joint_offset_rad": max(
                (abs(value) for value in offsets), default=0.0
            ),
            "joint_offset_l2_rad": math.sqrt(
                sum(value * value for value in offsets)
            ),
        }

    def spin_until(self, predicate, timeout, description):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return
        raise RuntimeError(f"timeout waiting for {description}")

    def call(self, client, request, description, timeout=10.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service unavailable: {description}")
        future = client.call_async(request)
        self.spin_until(future.done, timeout, description)
        response = future.result()
        if response is None or not bool(response.success):
            message = "no response" if response is None else response.message
            raise RuntimeError(f"{description} failed: {message}")
        return response

    def set_qp_enabled(self, enabled):
        request = SetBool.Request()
        request.data = bool(enabled)
        self.call(
            self.balance_client,
            request,
            "enable tactile QP" if enabled else "select pure PD baseline",
        )

    def reset_and_wait(self):
        previous = int((self.latest_status or {}).get("reset_count", -1))
        self.call(self.reset_client, Trigger.Request(), "seated reset")

        def reset_complete():
            status = self.latest_status or {}
            balance = status.get("balance", {})
            return (
                int(status.get("reset_count", -1)) > previous
                and status.get("reset_phase") == "idle"
                and bool(status.get("stable", False))
                and bool(balance.get("contacts_valid", False))
                and _finite(balance.get("sensor_age_sec"), 99.0) < 0.20
            )

        self.spin_until(reset_complete, 25.0, "stable post-reset contact")

    def publish_wrench(self, active):
        message = WrenchStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "world"
        scale = 1.0 if active else 0.0
        message.wrench.force.x = scale * self.args.force_x
        message.wrench.force.y = scale * self.args.force_y
        message.wrench.force.z = scale * self.args.force_z
        message.wrench.torque.x = scale * self.args.torque_x
        message.wrench.torque.y = scale * self.args.torque_y
        message.wrench.torque.z = scale * self.args.torque_z
        self.wrench_pub.publish(message)

    def run_phase(self, name, duration, publish_wrench):
        self.phase = name
        self.phase_started = time.monotonic()
        deadline = self.phase_started + duration
        period = 1.0 / self.args.command_rate
        next_publish = self.phase_started
        while rclpy.ok() and time.monotonic() < deadline:
            now = time.monotonic()
            if publish_wrench and now >= next_publish:
                self.publish_wrench(True)
                next_publish += period
            rclpy.spin_once(self, timeout_sec=min(0.01, max(0.0, deadline - now)))
        if publish_wrench:
            self.publish_wrench(False)

    def run_trial(self, mode, trial_index):
        # Reset first while the previous controller state is still active.
        # Switching QP off can legitimately move the passive-contact ankle
        # angles; doing that before a runtime reset used to trigger the arm
        # safe-return branch and made the two groups start differently.
        self.reset_and_wait()
        self.set_qp_enabled(mode == "tactile_qp")
        expected_status = "solved" if mode == "tactile_qp" else "monitoring_only"
        self.spin_until(
            lambda: (
                bool((self.latest_status or {}).get("balance", {}).get(
                    "contacts_valid", False
                ))
                and str((self.latest_status or {}).get("balance", {}).get(
                    "qp_status", ""
                )) in (
                    ("solved", "solved_inaccurate")
                    if mode == "tactile_qp"
                    else (expected_status,)
                )
            ),
            5.0,
            f"{mode} contact monitor",
        )
        self.run_phase("settle", self.args.settle, publish_wrench=False)
        self.samples = []
        self.run_started = time.monotonic()
        self.recording = True
        try:
            self.run_phase("baseline", self.args.baseline, False)
            self.run_phase("push", self.args.push, True)
            self.run_phase("recovery", self.args.recovery, False)
        finally:
            self.publish_wrench(False)
            self.recording = False
            self.phase = "idle"
        if not self.samples:
            raise RuntimeError("no seated status samples were recorded")
        summary = summarize_trial(self.samples)
        summary.update({"mode": mode, "trial": trial_index})
        return list(self.samples), summary


def _mean(values):
    finite = [value for value in values if math.isfinite(value)]
    return statistics.fmean(finite) if finite else float("nan")


def _rms(values):
    finite = [value for value in values if math.isfinite(value)]
    return math.sqrt(statistics.fmean(value * value for value in finite)) \
        if finite else float("nan")


def summarize_trial(samples):
    baseline = [row for row in samples if row["phase"] == "baseline"]
    response = [row for row in samples if row["phase"] != "baseline"]
    recovery = [row for row in samples if row["phase"] == "recovery"]
    if not baseline or not response:
        raise RuntimeError("experiment did not record every phase")

    roll_zero = _mean([row["roll_deg"] for row in baseline])
    pitch_zero = _mean([row["pitch_deg"] for row in baseline])
    position_zero = [
        _mean([row[key] for row in baseline])
        for key in ("base_x_m", "base_y_m", "base_z_m")
    ]
    for row in samples:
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

    recovery_end = recovery[-max(1, len(recovery) // 4):]
    faults = sorted(
        {row["fault_code"] for row in samples if row["fault_code"]}
    )
    return {
        "sample_count": len(samples),
        "baseline_roll_deg": roll_zero,
        "baseline_pitch_deg": pitch_zero,
        "tilt_delta_rms_deg": _rms(
            [row["tilt_delta_deg"] for row in response]
        ),
        "tilt_delta_peak_deg": max(
            row["tilt_delta_deg"] for row in response
        ),
        "recovery_tilt_delta_deg": _mean(
            [row["tilt_delta_deg"] for row in recovery_end]
        ),
        "base_delta_peak_m": max(row["base_delta_m"] for row in response),
        "minimum_support_margin_m": min(
            row["support_margin_m"] for row in response
        ),
        "maximum_qp_joint_offset_rad": max(
            row["max_joint_offset_rad"] for row in samples
        ),
        "minimum_seat_force_n": min(row["seat_force_n"] for row in response),
        "minimum_left_foot_force_n": min(
            row["left_foot_force_n"] for row in response
        ),
        "minimum_right_foot_force_n": min(
            row["right_foot_force_n"] for row in response
        ),
        "contacts_valid_fraction": _mean(
            [row["contacts_valid"] for row in samples]
        ),
        "stable_fraction": _mean([row["stable"] for row in samples]),
        "fault_codes": faults,
    }


def aggregate(summaries):
    keys = (
        "tilt_delta_rms_deg",
        "tilt_delta_peak_deg",
        "recovery_tilt_delta_deg",
        "base_delta_peak_m",
        "minimum_support_margin_m",
        "maximum_qp_joint_offset_rad",
        "contacts_valid_fraction",
        "stable_fraction",
    )
    result = {}
    for mode in ("pd", "tactile_qp"):
        group = [item for item in summaries if item["mode"] == mode]
        result[mode] = {"runs": len(group)}
        for key in keys:
            values = [_finite(item[key]) for item in group]
            result[mode][f"{key}_mean"] = _mean(values)
            result[mode][f"{key}_std"] = (
                statistics.pstdev(values) if len(values) > 1 else 0.0
            )
    pd = result["pd"]
    qp = result["tactile_qp"]

    def improvement(key, lower_is_better=True):
        baseline = pd[f"{key}_mean"]
        candidate = qp[f"{key}_mean"]
        if not math.isfinite(baseline) or abs(baseline) < 1e-12:
            return float("nan")
        delta = baseline - candidate if lower_is_better else candidate - baseline
        return 100.0 * delta / abs(baseline)

    result["comparison"] = {
        "tilt_rms_improvement_percent": improvement("tilt_delta_rms_deg"),
        "tilt_peak_improvement_percent": improvement("tilt_delta_peak_deg"),
        "base_motion_improvement_percent": improvement("base_delta_peak_m"),
        "support_margin_improvement_percent": improvement(
            "minimum_support_margin_m", lower_is_better=False
        ),
    }
    comparison = result["comparison"]
    result["effect_verified"] = bool(
        comparison["tilt_rms_improvement_percent"] >= 20.0
        and comparison["tilt_peak_improvement_percent"] >= 10.0
        and qp["contacts_valid_fraction_mean"] >= 0.95
        and qp["stable_fraction_mean"] >= 0.95
    )
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run repeatable seated PD versus tactile-QP push tests."
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--force-x", type=float, default=20.0)
    parser.add_argument("--force-y", type=float, default=0.0)
    parser.add_argument("--force-z", type=float, default=0.0)
    parser.add_argument("--torque-x", type=float, default=0.0)
    parser.add_argument("--torque-y", type=float, default=0.0)
    parser.add_argument("--torque-z", type=float, default=0.0)
    parser.add_argument("--baseline", type=float, default=2.0)
    parser.add_argument("--push", type=float, default=1.0)
    parser.add_argument("--recovery", type=float, default=5.0)
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--command-rate", type=float, default=100.0)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args(argv)
    if args.trials <= 0 or min(
        args.baseline,
        args.push,
        args.recovery,
        args.settle,
        args.command_rate,
    ) <= 0.0:
        parser.error("trial count, phase durations, and command rate must be positive")
    return args


def main(args=None):
    parsed = parse_args(args)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(parsed.output_dir or f"experiment_results/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init(args=[])
    node = BalanceExperiment(parsed)
    summaries = []
    try:
        node.spin_until(
            lambda: node.latest_status is not None,
            20.0,
            "first seated status",
        )
        status = node.latest_status
        if (
            status.get("support_mode") != "contact"
            or status.get("balance", {}).get("controller") != "tactile_qp"
        ):
            raise RuntimeError(
                "launch with support_mode:=contact balance_controller:=tactile_qp"
            )
        for trial in range(1, parsed.trials + 1):
            order = (
                ("pd", "tactile_qp")
                if trial % 2 == 1
                else ("tactile_qp", "pd")
            )
            for mode in order:
                node.get_logger().info(
                    f"starting trial {trial}/{parsed.trials}: {mode}"
                )
                rows, summary = node.run_trial(mode, trial)
                summaries.append(summary)
                write_csv(output_dir / f"trial_{trial:02d}_{mode}.csv", rows)
                node.get_logger().info(
                    f"{mode}: tilt RMS={summary['tilt_delta_rms_deg']:.3f}deg, "
                    f"peak={summary['tilt_delta_peak_deg']:.3f}deg, "
                    f"base={summary['base_delta_peak_m']:.4f}m"
                )
        result = {
            "schema_version": 1,
            "created_local": datetime.now().isoformat(timespec="seconds"),
            "configuration": vars(parsed),
            "trial_summaries": summaries,
            "aggregate": aggregate(summaries),
        }
        with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=True)
        print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
        print(f"RESULT_DIR={output_dir.resolve()}")
    finally:
        node.publish_wrench(False)
        try:
            node.set_qp_enabled(True)
        except RuntimeError:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
