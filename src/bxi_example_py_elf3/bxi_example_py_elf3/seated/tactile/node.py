"""ROS 2 node that converts raw MuJoCo tactile grids to contact state JSON."""

from __future__ import annotations

from functools import partial
import json
import os
import time

from ament_index_python.packages import get_package_share_directory
from mujoco_tactile_sensor_plugin.msg import TactileSensorData
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

from bxi_example_py_elf3.seated.config import load_seated_config
from bxi_example_py_elf3.seated.tactile.estimator import (
    PATCH_NAMES,
    TactileContactEstimator,
)


class TactileContactEstimatorNode(Node):
    def __init__(self):
        super().__init__("elf3_tactile_contact_estimator")
        package_share = get_package_share_directory("bxi_example_py_elf3")
        self.declare_parameter(
            "seated_environment_config",
            os.path.join(package_share, "config", "seated_environment.yaml"),
        )
        config = load_seated_config(
            str(self.get_parameter("seated_environment_config").value)
        )
        self.estimator = TactileContactEstimator(config["tactile"])
        self._contact_state_publisher = self.create_publisher(
            String, "/elf3/seated/contact_state", 10
        )
        self._tactile_subscriptions = []
        for name in PATCH_NAMES:
            topic = str(config["tactile"]["patches"][name]["topic"])
            self._tactile_subscriptions.append(
                self.create_subscription(
                    TactileSensorData,
                    topic,
                    partial(self._tactile_callback, name),
                    qos_profile_sensor_data,
                )
            )
        publish_rate = float(config["tactile"]["publish_rate_hz"])
        self._publish_timer = self.create_timer(
            1.0 / publish_rate, self._publish
        )

    def _tactile_callback(self, name: str, message: TactileSensorData) -> None:
        positions = [(item.x, item.y, item.z) for item in message.positions]
        normals = [(item.x, item.y, item.z) for item in message.normals]
        try:
            self.estimator.update(
                name,
                message.forces,
                positions,
                normals,
                message.header.frame_id,
                received_monotonic=time.monotonic(),
            )
        except ValueError as error:
            self.get_logger().warning(f"discarding {name} tactile frame: {error}")

    def _publish(self) -> None:
        message = String()
        message.data = json.dumps(
            self.estimator.snapshot(),
            allow_nan=True,
            sort_keys=True,
        )
        self._contact_state_publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = TactileContactEstimatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        try:
            node.destroy_node()
        except RuntimeError:
            pass
        try:
            rclpy.try_shutdown()
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
