"""Interactive simulation-only client for previewed seated arm motions."""

from __future__ import annotations

import json
import shlex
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


HELP = """Commands:
  1                              enter Cartesian-ready mode
  l dx dy dz [duration]          preview left-arm displacement (metres)
  r dx dy dz [duration]          preview right-arm displacement
  b ldx ldy ldz rdx rdy rdz [duration]
                                 preview synchronized dual-arm displacement
  go                             execute the latest valid preview
  clear                          clear the preview
  !                              cancel/stop and hold the arms
  2                              soft reset: return arms home, preserve base
  hard                           full MuJoCo seated reset for fault recovery
  status                         print controller status
  help                           show this help
  quit                           exit this CLI only
"""


class SeatedArmCli(Node):
    def __init__(self):
        super().__init__("seated_arm_cli")
        self.plan_client = self.create_client(
            PlanArmsRelative, "/elf3/seated/cartesian/plan_relative"
        )
        self.ready_client = self.create_client(
            Trigger, "/elf3/seated/cartesian/ready"
        )
        self.stop_client = self.create_client(
            Trigger, "/elf3/seated/cartesian/stop"
        )
        self.clear_client = self.create_client(
            Trigger, "/elf3/seated/cartesian/clear"
        )
        self.reset_client = self.create_client(Trigger, "/elf3/seated/reset")
        self.soft_reset_client = self.create_client(
            Trigger, "/elf3/seated/soft_reset"
        )
        self.action_client = ActionClient(
            self, ExecuteArmPlan, "/elf3/seated/cartesian/execute_plan"
        )
        self.heartbeat_pub = self.create_publisher(
            Empty, "/elf3/seated/cartesian/cli_heartbeat", 1
        )
        self.create_timer(0.5, lambda: self.heartbeat_pub.publish(Empty()))
        self.create_subscription(String, "/elf3/seated/status", self._status, 10)
        self.latest_status = ""
        self.plan_id = 0
        self.plan_valid = False
        self.goal_handle = None

    def _status(self, message):
        self.latest_status = message.data

    @staticmethod
    def _wait(future, timeout=15.0):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            raise TimeoutError("ROS request timed out")
        return future.result()

    def trigger(self, client, label):
        if not client.wait_for_service(timeout_sec=2.0):
            print(f"{label}: service unavailable")
            return False
        response = self._wait(client.call_async(Trigger.Request()))
        print(response.message)
        return bool(response.success)

    def preview(self, tokens):
        command = tokens[0]
        expected = 4 if command in ("l", "r") else 7
        if len(tokens) not in (expected, expected + 1):
            raise ValueError("wrong number of coordinates; type help")
        values = [float(value) for value in tokens[1:expected]]
        duration = 0.0 if len(tokens) == expected else float(tokens[-1])
        request = PlanArmsRelative.Request()
        request.duration_sec = duration
        if command == "l":
            request.move_left = True
            request.left_delta_m.x, request.left_delta_m.y, request.left_delta_m.z = values
        elif command == "r":
            request.move_right = True
            request.right_delta_m.x, request.right_delta_m.y, request.right_delta_m.z = values
        else:
            request.move_left = True
            request.move_right = True
            request.left_delta_m.x, request.left_delta_m.y, request.left_delta_m.z = values[:3]
            request.right_delta_m.x, request.right_delta_m.y, request.right_delta_m.z = values[3:]
        if not self.plan_client.wait_for_service(timeout_sec=2.0):
            print("planning service unavailable")
            return
        print("planning preview (red marker until validation completes)...")
        response = self._wait(self.plan_client.call_async(request), timeout=30.0)
        self.plan_id = int(response.plan_id)
        self.plan_valid = bool(response.valid)
        state = "VALID" if response.valid else f"INVALID/{response.error_code}"
        print(
            f"preview {response.plan_id}: {state}, path={response.path_type or '-'}, "
            f"duration={response.estimated_duration_sec:.2f}s\n{response.message}"
        )

    def execute(self):
        if not self.plan_valid:
            print("no valid preview; enter l/r/b coordinates first")
            return
        if not self.action_client.wait_for_server(timeout_sec=2.0):
            print("execute action unavailable")
            return
        goal = ExecuteArmPlan.Goal()
        goal.plan_id = self.plan_id
        future = self.action_client.send_goal_async(
            goal, feedback_callback=self._feedback
        )
        handle = self._wait(future, timeout=5.0)
        if not handle.accepted:
            print("execute request rejected")
            self.plan_valid = False
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self._result)
        print(f"go requested for preview {self.plan_id}")

    def _feedback(self, message):
        feedback = message.feedback
        print(
            f"\r{feedback.phase:10s} {feedback.progress * 100:5.1f}% "
            f"margin={feedback.support_margin_m:.3f}m "
            f"tilt={feedback.base_tilt_deg:.2f}deg "
            f"qerr={feedback.max_arm_tracking_error_rad:.3f}rad",
            end="",
            flush=True,
        )

    def _result(self, future):
        result = future.result().result
        print(
            f"\n{result.message} ({result.error_code or 'ok'})\n"
            f"  left:  position={result.left_position_error_m:.4f}m, "
            f"orientation={result.left_orientation_error_deg:.2f}deg\n"
            f"  right: position={result.right_position_error_m:.4f}m, "
            f"orientation={result.right_orientation_error_deg:.2f}deg"
        )
        self.goal_handle = None
        self.plan_valid = False

    def stop(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        return self.trigger(self.stop_client, "stop")

    def show_status(self):
        if not self.latest_status:
            print("no status received")
            return
        try:
            status = json.loads(self.latest_status)
            print(json.dumps(status, ensure_ascii=False, indent=2))
        except ValueError:
            print(self.latest_status)

    def decoded_status(self):
        try:
            return json.loads(self.latest_status)
        except (TypeError, ValueError):
            return {}

    def wait_for_state(self, target, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.decoded_status()
            state = status.get("cartesian", {}).get("state", "")
            if state == target:
                return True
            time.sleep(0.02)
        print(f"controller did not enter {target} within {timeout:.1f}s")
        return False

    def reset_and_wait(self, attempts=2, timeout=40.0):
        """Request a complete reset and report its asynchronous progress."""

        for attempt in range(1, attempts + 1):
            before = int(self.decoded_status().get("reset_count", 0))
            if not self.trigger(self.reset_client, "reset"):
                return False
            print(
                f"reset attempt {attempt}/{attempts} accepted; "
                "waiting for arm return and full seated reset..."
            )
            deadline = time.monotonic() + timeout
            last_signature = None
            retry_reason = "timeout"
            while time.monotonic() < deadline:
                status = self.decoded_status()
                cartesian = status.get("cartesian", {})
                task = status.get("workcell", {}).get("bimanual_task", {})
                count = int(status.get("reset_count", 0))
                phase = str(status.get("reset_phase", ""))
                fault = str(status.get("fault_code", ""))
                task_status = str(task.get("status", ""))
                signature = (
                    str(cartesian.get("state", "")),
                    phase,
                    task_status,
                    str(task.get("phase", "")),
                    fault,
                )
                if signature != last_signature:
                    state_name, reset_phase, task_state, task_phase, code = (
                        signature
                    )
                    print(
                        "  reset progress: "
                        f"state={state_name or '-'}, "
                        f"phase={reset_phase or '-'}, "
                        f"arm_return={task_state or '-'}/"
                        f"{task_phase or '-'}, fault={code or '-'}"
                    )
                    last_signature = signature
                if (
                    count > before
                    and phase == "idle"
                    and bool(status.get("stable", False))
                    and not fault
                ):
                    print(
                        f"reset complete: count={count}, stable=true"
                    )
                    return True
                if phase == "failed":
                    retry_reason = fault or "reset_phase_failed"
                    break
                if task_status in (
                    "safety_aborted",
                    "tracking_failed",
                    "planning_failed",
                ):
                    retry_reason = fault or task_status
                    break
                time.sleep(0.05)
            if attempt < attempts:
                print(
                    f"reset did not complete ({retry_reason}); "
                    "retrying once..."
                )
            else:
                print(
                    f"reset failed after {attempts} attempts "
                    f"({retry_reason}); use status for diagnostics"
                )
        return False

    def soft_reset_and_wait(self, timeout=20.0):
        """Return home without changing reset_count or writing MuJoCo state."""

        before = int(self.decoded_status().get("reset_count", 0))
        if not self.soft_reset_client.wait_for_service(timeout_sec=2.0):
            print("soft reset: service unavailable")
            return False
        response = self._wait(
            self.soft_reset_client.call_async(Trigger.Request())
        )
        print(response.message)
        if not response.success:
            return False
        already_home = response.message.startswith("soft reset complete;")
        print("soft reset accepted; waiting for the checked arm return...")
        deadline = time.monotonic() + timeout
        last_signature = None
        motion_observed = False
        while time.monotonic() < deadline:
            status = self.decoded_status()
            task = status.get("workcell", {}).get("bimanual_task", {})
            signature = (
                str(status.get("cartesian", {}).get("state", "")),
                str(task.get("status", "")),
                str(task.get("phase", "")),
                str(status.get("fault_code", "")),
            )
            if signature != last_signature:
                state_name, task_status, task_phase, fault = signature
                print(
                    "  soft reset progress: "
                    f"state={state_name or '-'}, "
                    f"arm_return={task_status or '-'}/"
                    f"{task_phase or '-'}, fault={fault or '-'}"
                )
                last_signature = signature
            if (
                signature[0] == "bimanual_button_prepose"
                or signature[1] in ("planned", "running", "paused")
            ):
                motion_observed = True
            if (
                signature[0] == "seated_hold"
                and signature[1] == "completed"
                and signature[2] == "idle"
                and not signature[3]
                and (already_home or motion_observed)
            ):
                after = int(status.get("reset_count", 0))
                if after != before:
                    print(
                        "soft reset rejected: reset_count changed, "
                        "indicating an unexpected hard reset"
                    )
                    return False
                print(
                    "soft reset complete: arms home, base preserved, "
                    f"reset_count={after}"
                )
                return True
            if signature[1] in (
                "safety_aborted",
                "tracking_failed",
                "planning_failed",
            ):
                print(
                    "soft reset stopped safely without changing the base "
                    f"({signature[1]})"
                )
                return False
            time.sleep(0.05)
        print("soft reset timed out; current pose remains held")
        return False


def main(args=None):
    rclpy.init(args=args)
    node = SeatedArmCli()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    print(HELP)
    try:
        while rclpy.ok():
            try:
                tokens = shlex.split(input("elf3> ").strip())
            except EOFError:
                tokens = ["quit"]
            if not tokens:
                continue
            command = tokens[0].lower()
            try:
                if command == "1":
                    if node.trigger(node.ready_client, "ready"):
                        node.plan_valid = False
                elif command in ("l", "r", "b"):
                    node.preview(tokens)
                elif command == "go":
                    node.execute()
                elif command == "clear":
                    if node.trigger(node.clear_client, "clear"):
                        node.plan_valid = False
                elif command == "!":
                    node.stop()
                    node.plan_valid = False
                elif command == "2":
                    if node.stop() and node.wait_for_state(
                        "seated_hold", timeout=5.0
                    ):
                        node.soft_reset_and_wait()
                    node.plan_valid = False
                elif command in ("hard", "hard_reset"):
                    if node.stop() and node.wait_for_state(
                        "seated_hold", timeout=5.0
                    ):
                        node.reset_and_wait()
                    node.plan_valid = False
                elif command == "status":
                    node.show_status()
                elif command in ("help", "?"):
                    print(HELP)
                elif command in ("quit", "exit"):
                    if node.goal_handle is not None:
                        node.stop()
                    break
                else:
                    print("unknown command; type help")
            except (ValueError, TimeoutError) as error:
                print(f"error: {error}")
    except KeyboardInterrupt:
        if node.goal_handle is not None:
            node.stop()
    finally:
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
