import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
import communication.msg as bxiMsg
import communication.srv as bxiSrv
import nav_msgs.msg
import sensor_msgs.msg
from threading import Lock
import numpy as np

# import torch
import time
import os
import math
import json
from collections import deque
from std_msgs.msg import Header, String
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger
from ament_index_python.packages import get_package_share_directory

from bxi_example_py_elf3.inference.beyondmimic import *
from bxi_example_py_elf3.inference.normal import *
from bxi_example_py_elf3.inference.amp import *
from bxi_example_py_elf3.utils.hot_reload import HotReloadMixin
from bxi_example_py_elf3.utils.state_machine import (
    RobotStateMachine,
    RemoteEventAdapter,
    load_state_machine_config,
)
from bxi_example_py_elf3.utils.robot_state_builder import build_robot_states
import bxi_example_py_elf3.robot_states  # 加载 State 类，供 build_robot_states() 自动发现
from bxi_example_py_elf3.seated.config import (
    ELF3_JOINT_NAMES,
    SUPPORTED_MODES,
    load_seated_config,
    ordered_joint_positions,
)
from bxi_example_py_elf3.seated.arms.kinematics import (
    Elf3ArmKinematics,
    minimum_jerk_position,
)
from bxi_example_py_elf3.seated.balance.controller import TactileBalanceController
from bxi_example_py_elf3.seated.reset import (
    LATCHED_SUPPORT_FAULTS,
    ResetContactGate,
    qp_ramp_scale,
    reset_contact_ready,
)
from bxi_example_py_elf3.seated.arms.runtime import CartesianRuntime
from bxi_example_py_elf3.seated.arms.dynamics import MujocoArmDynamics
from bxi_example_py_elf3.seated.balance.kinematics import (
    Elf3WholeBodyKinematics,
)
from bxi_example_py_elf3.utils.tfs import (
    quaternion_to_euler_array,
    quaternion_to_rotation_matrix,
)

robot_name = "elf3"
joint_name = ELF3_JOINT_NAMES
dof_num = len(joint_name)

joint_nominal_pos = np.array([   # 指定的固定关节角度
    0.0, 0.0, 0.0,
    -0.4,0.0,0.0,0.8,-0.4,0.0,
    -0.4,0.0,0.0,0.8,-0.4,0.0,
    0.5, 0.3,-0.1,-0.2, 0.0,0.0,0.0,     # 左臂放在大腿旁边 (Y=0 肩平, X=0 前后居中, Z=0 不旋转, 肘关节微弯)
    0.5,-0.3, 0.1,-0.2, 0.0,0.0,0.0],    # 右臂放在大腿旁边 (Y=0 肩平, X=0 前后居中, Z=0 不旋转, 肘关节微弯)
    dtype=np.float32)

joint_kp = np.array([     # 指定关节的kp，和joint_name顺序一一对应
    500,500,300,
    300,100,100,300,50,50,
    300,100,100,300,50,50,
    100,80,80,100, 20,20,20,
    100,80,80,100, 20,20,20],
    dtype=np.float32)

joint_kd = np.array([  # 指定关节的kd，和joint_name顺序一一对应
    3,3,3,
    2.5,2,2,2.5,2,2,
    2.5,2,2,2.5,2,2,
    2.5,2,2,2.5, 1,1,1,
    2.5,2,2,2.5, 1,1,1],
    dtype=np.float32)

kp_recover = np.array([     # 跌到起身腰部手部pd加大(add pd for hands and waist)
    500,500,300,
    150, 150, 150, 200, 50, 50,
    150, 150, 150, 200, 50, 50,
    80, 80, 80, 60, 20, 50, 50,
    80, 80, 80, 60, 20, 50, 50,],
    dtype=np.float32)

kd_recover = np.array([  # 跌到起身腰部手部pd加大(add pd for hands and waist)
    5,3,3,
    2,2,2,2,1,1,
    2,2,2,2,1,1,
    2,2,2,2, 1,2,2,
    2,2,2,2, 1,2,2],
    dtype=np.float32)

class BxiExample(HotReloadMixin, Node):
    hot_reload_module_path = __file__

    def __init__(self):
        super().__init__("bxi_example_py")

        # 加载运行参数
        self.load_files()

        # 加载模型
        self.load_models()

        self.initial_pos = (
            self.seated_model_joint_pos.copy()
            if self.seated_mode
            else np.zeros(dof_num, dtype=np.double)
        )
        self.seated_arm_target = self.initial_pos[15:].copy()
        self.seated_fault_reason = ""
        self.seated_fault_code = ""
        self.seated_reset_requested = self.seated_mode
        self.seated_reset_phase = "idle"
        self.seated_reset_phase_started = time.monotonic()
        self.seated_reset_count = 0
        self.seated_robot_reset_future = None
        self.seated_sim_reset_future = None
        self.seated_runtime_reset = False
        self.seated_preserve_arms_on_reset = False
        self.last_actuator_state_time = None
        self.current_touch = np.zeros(6, dtype=np.float64)
        self.touch_value_count = 0
        self.touch_received = False
        self.current_base_position = self.seated_base_position.copy()
        self.current_base_quat_xyzw = self.seated_base_orientation_xyzw.copy()
        self.seated_reference_base_position = self.seated_base_position.copy()
        self.odom_received = False
        self.pending_bimanual_plan = None
        self.last_button_prepose_plan = None
        self.bimanual_task_status = "idle"
        self.bimanual_task_phase = "idle"
        self.bimanual_task_elapsed = 0.0
        self.bimanual_plan_summary = {}
        self.seated_lower_body_target = self.seated_model_joint_pos[:15].copy()
        self.seated_last_safe_lower_body_target = (
            self.seated_lower_body_target.copy()
        )
        self.seated_reset_contact_gate = None
        self.balance_qp_output_allowed = False
        self.balance_qp_ramp_started = None
        self.balance_qp_ramp_scale = 0.0
        self.balance_contact_state = None
        self.balance_contact_received_time = None
        self.balance_started_time = time.monotonic()
        self.balance_last_update_time = None
        self.seated_balance_controller = None
        if self.seated_mode and self.balance_controller_name == "tactile_qp":
            self.seated_balance_controller = TactileBalanceController(
                self.seated_config["balance"],
                joint_name,
                self.whole_body_kinematics,
                self.seated_joint_pos,
            )

        self.lock_in = Lock()
        self.lock_ou = self.lock_in
        self.cartesian_runtime = (
            CartesianRuntime(self) if self.seated_mode else None
        )

        # 订阅发布ros主题
        self.init_pub_sub()

        # 机器人状态变量(robot states)
        self.qpos = self.initial_pos.copy()
        self.qvel = np.zeros(dof_num, dtype=np.double)
        self.omega = np.zeros(3, dtype=np.double)
        self.quat_xyzw = self.seated_base_orientation_xyzw.copy()
        self.quat_wxyz = np.roll(self.quat_xyzw, 1)

        self.pos_last = np.zeros(dof_num, dtype=np.float32)
        self.kp_last = np.zeros(dof_num, dtype=np.float32)
        self.kd_last = np.zeros(dof_num, dtype=np.float32)
        self.pos_last_state = np.zeros(dof_num, dtype=np.float32)
        self.kp_last_state = np.zeros(dof_num, dtype=np.float32)
        self.kd_last_state = np.zeros(dof_num, dtype=np.float32)

        # 状态切换参数
        self.dof_num = dof_num
        self.joint_nominal_pos = joint_nominal_pos
        self.joint_kp = joint_kp.copy()
        self.joint_kd = joint_kd.copy()
        if self.seated_mode:
            control_config = self.seated_config["control"]
            self.joint_kp[:15] *= float(
                control_config["lower_body_kp_scale"]
            )
            self.joint_kd[:15] *= float(
                control_config["lower_body_kd_scale"]
            )
        self.loop_count = 0
        self.motor_target = None
        self.speed_profiles = self.state_machine_config.get("speed_profiles", {})
        self.pending_remote_events = deque()
        self.current_q = self.initial_pos.copy()
        self.current_dq = np.zeros(dof_num, dtype=np.double)
        self.current_effort = np.zeros(dof_num, dtype=np.double)
        self.current_omega = np.zeros(3, dtype=np.double)
        self.current_quat_xyzw = self.quat_xyzw.copy()
        self.current_quat_wxyz = self.quat_wxyz.copy()
        self.raw_cmd_vel = np.zeros(3, dtype=np.float32)
        self.current_raw_cmd_vel = np.zeros(3, dtype=np.float32)
        self.current_cmd_vel = np.zeros(3, dtype=np.float32)
        self.arm_dynamics = None
        if self.seated_mode and self.arm_feedforward_enabled:
            self.arm_dynamics = MujocoArmDynamics(
                self.seated_dynamics_model_path,
                joint_name,
            )
            self.get_logger().info(
                "MuJoCo arm inverse dynamics enabled: "
                f"{self.seated_dynamics_model_path}"
            )
        self.desired_velocity_last = np.zeros(dof_num, dtype=np.float32)
        self.desired_acceleration_last = np.zeros(dof_num, dtype=np.float32)
        self.feedforward_torque_last = np.zeros(dof_num, dtype=np.float32)
        self.feedforward_bias_last = np.zeros(dof_num, dtype=np.float32)
        self.feedforward_inertia_last = np.zeros(dof_num, dtype=np.float32)
        self.feedforward_saturated_last = np.zeros(dof_num, dtype=bool)
        self.feedforward_saturation_count = 0

        robot_states = build_robot_states(self.state_machine_config)
        self.robot_states = robot_states
        self.state_id_by_name = {
            name: state.state_id for name, state in robot_states.items()
        }
        self.state_name_by_id = {
            value: key for key, value in self.state_id_by_name.items()
        }
        self.bind_robot_states(robot_states)
        self.state_machine = RobotStateMachine(
            self,
            self.state_machine_config,
            robot_states,
        )
        self.remote_event_adapter = RemoteEventAdapter(
            self.state_machine_config.get("remote_events", {})
        )
        self.init_hot_reload()

        self.state = self.state_machine.current_state_id

        # 定时器初始化
        self.step = 0
        self.dt = 0.02  # loop @50Hz
        self.inference_period = self.dt
        self.inference_timeout_tolerance = 0.005
        self.last_inference_frame_time = None
        self.inference_timeout_count = 0
        self.state_machine_info_elapsed = 0.0
        self.timer = self.create_timer(
            self.dt, self.timer_callback, callback_group=self.timer_callback_group_1
        )

    def load_files(self):
        self.declare_parameter("/topic_prefix", "default_value")
        self.topic_prefix = (
            self.get_parameter("/topic_prefix").get_parameter_value().string_value
        )

        package_share = get_package_share_directory("bxi_example_py_elf3")
        self.declare_parameter("/seated_mode", False)
        self.seated_mode = bool(self.get_parameter("/seated_mode").value)

        self.declare_parameter("/load_motion_models", True)
        self.load_motion_models_enabled = bool(
            self.get_parameter("/load_motion_models").value
        )

        self.declare_parameter("/support_mode", "welded")
        self.support_mode = (
            self.get_parameter("/support_mode").get_parameter_value().string_value
        )
        if self.support_mode not in SUPPORTED_MODES:
            raise ValueError(
                f"unsupported support mode '{self.support_mode}', "
                f"expected one of {SUPPORTED_MODES}"
            )

        self.declare_parameter("/balance_controller", "none")
        self.balance_controller_name = str(
            self.get_parameter("/balance_controller").value
        )
        if self.balance_controller_name not in ("none", "tactile_qp"):
            raise ValueError(
                "unsupported balance controller "
                f"'{self.balance_controller_name}', expected none or tactile_qp"
            )
        if (
            self.balance_controller_name == "tactile_qp"
            and self.support_mode != "contact"
        ):
            raise ValueError(
                "balance_controller:=tactile_qp requires support_mode:=contact"
            )

        self.declare_parameter(
            "/seated_environment_config",
            os.path.join(package_share, "config", "seated_environment.yaml"),
        )
        self.seated_environment_config_path = self.get_parameter(
            "/seated_environment_config"
        ).value
        self.seated_config = (
            load_seated_config(self.seated_environment_config_path)
            if self.seated_mode
            else None
        )
        if self.seated_mode:
            control_config = self.seated_config["control"]
            self.declare_parameter(
                "/lower_body_kp_scale",
                float(control_config["lower_body_kp_scale"]),
            )
            self.declare_parameter(
                "/lower_body_kd_scale",
                float(control_config["lower_body_kd_scale"]),
            )
            self.lower_body_kp_scale = float(
                self.get_parameter("/lower_body_kp_scale").value
            )
            self.lower_body_kd_scale = float(
                self.get_parameter("/lower_body_kd_scale").value
            )
            if not 1.0 <= self.lower_body_kp_scale <= 1.2:
                raise ValueError(
                    "lower_body_kp_scale must be within [1.0, 1.2]"
                )
            if not 1.0 <= self.lower_body_kd_scale <= 1.5:
                raise ValueError(
                    "lower_body_kd_scale must be within [1.0, 1.5]"
                )
            control_config["lower_body_kp_scale"] = (
                self.lower_body_kp_scale
            )
            control_config["lower_body_kd_scale"] = (
                self.lower_body_kd_scale
            )
            self.declare_parameter(
                "/workcell_enabled",
                bool(self.seated_config["workcell"].get("enabled", True)),
            )
            self.workcell_enabled = bool(
                self.get_parameter("/workcell_enabled").value
            )
            self.declare_parameter("/hand_payload_mass_kg", 0.0)
            self.hand_payload_mass_kg = float(
                self.get_parameter("/hand_payload_mass_kg").value
            )
            self.declare_parameter("/arm_feedforward_enabled", True)
            self.arm_feedforward_enabled = bool(
                self.get_parameter("/arm_feedforward_enabled").value
            )
            self.declare_parameter(
                "/seated_dynamics_model",
                os.path.join(
                    package_share,
                    "data",
                    "mujoco_simulation",
                    "elf3_hand.xml",
                ),
            )
            self.seated_dynamics_model_path = str(
                self.get_parameter("/seated_dynamics_model").value
            )
            cartesian_config = self.seated_config["workcell"]["arm_motion"][
                "cartesian"
            ]
            self.declare_parameter(
                "/cartesian_arm_kp_scale",
                float(cartesian_config["arm_kp_scale"]),
            )
            self.declare_parameter(
                "/cartesian_arm_kd_scale",
                float(cartesian_config["arm_kd_scale"]),
            )
            cartesian_config["arm_kp_scale"] = float(
                self.get_parameter("/cartesian_arm_kp_scale").value
            )
            cartesian_config["arm_kd_scale"] = float(
                self.get_parameter("/cartesian_arm_kd_scale").value
            )
            self.seated_config["workcell"]["enabled"] = (
                self.workcell_enabled
            )
        else:
            self.workcell_enabled = False
            self.hand_payload_mass_kg = 0.0
            self.lower_body_kp_scale = 1.0
            self.lower_body_kd_scale = 1.0
            self.arm_feedforward_enabled = False
            self.seated_dynamics_model_path = ""
        self.arm_kinematics = (
            Elf3ArmKinematics(
                os.path.join(
                    package_share,
                    "data",
                    "mujoco_simulation",
                    "elf3_hand.xml",
                ),
                joint_margin_rad=float(
                    self.seated_config["robot"]["joint_limit_margin_rad"]
                ),
            )
            if self.seated_mode
            else None
        )
        self.whole_body_kinematics = (
            Elf3WholeBodyKinematics(
                os.path.join(
                    package_share,
                    "data",
                    "mujoco_simulation",
                    "elf3_hand.xml",
                ),
                self.seated_config["tactile"],
            )
            if self.seated_mode
            and self.balance_controller_name == "tactile_qp"
            else None
        )
        self.seated_joint_pos = (
            ordered_joint_positions(self.seated_config, joint_name)
            if self.seated_mode
            else np.zeros(dof_num, dtype=np.float64)
        )
        self.seated_model_joint_pos = self.seated_joint_pos.copy()
        if self.seated_mode:
            # The dedicated MJCF bakes the physical seated angles into joint ref.
            self.seated_model_joint_pos[:15] = 0.0

        configured_pose = (
            self.seated_config["robot"]["base_pose"]
            if self.seated_config is not None
            else {
                "position": [0.0, 0.0, 1.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
        )
        configured_position = np.asarray(
            configured_pose["position"], dtype=np.float64
        )
        configured_orientation = np.asarray(
            configured_pose["orientation_xyzw"], dtype=np.float64
        )
        self.declare_parameter(
            "/seated_base_z",
            float(configured_position[2]),
        )
        configured_position[2] = float(self.get_parameter("/seated_base_z").value)
        self.seated_base_position = configured_position
        orientation_norm = np.linalg.norm(configured_orientation)
        if orientation_norm < 1e-9:
            raise ValueError("seated base orientation quaternion cannot be zero")
        self.seated_base_orientation_xyzw = (
            configured_orientation / orientation_norm
        )

        self.declare_parameter(
            "/state_machine_config",
            os.path.join(package_share, "config", "elf3_state_machine.yaml"),
        )
        self.state_machine_config_path = self.get_parameter(
            "/state_machine_config"
        ).value
        self.state_machine_config = load_state_machine_config(
            self.state_machine_config_path
        )

        self.declare_parameter("/state_machine_info_topic", "")
        self.state_machine_info_topic = (
            self.get_parameter("/state_machine_info_topic")
            .get_parameter_value()
            .string_value
        )

        self.declare_parameter("/state_machine_info_hz", 10.0)
        self.state_machine_info_hz = float(
            self.get_parameter("/state_machine_info_hz").value
        )

        self.declare_parameter("/hot_reload", False)
        self.hot_reload_enabled = bool(self.get_parameter("/hot_reload").value)

    def load_models(self):
        if not self.load_motion_models_enabled:
            if not self.seated_mode:
                raise ValueError(
                    "/load_motion_models:=false is only supported in seated mode"
                )
            self.model_file_paths = ()
            self.pd_pos = self.seated_model_joint_pos.copy()
            self.get_logger().info(
                "seated mode: locomotion and motion policy models are not loaded"
            )
            return

        data_dir = os.path.join(
            get_package_share_directory("bxi_example_py_elf3"),
            "data",
        )
        model_file_paths: list[str] = []

        def model_file(file_name: str) -> str:
            path = os.path.join(data_dir, file_name)
            model_file_paths.append(path)
            return path

        self.normal: HumanoidGaitPolicyLiteIsaaclab = HumanoidGaitPolicyLiteIsaaclab(
            model_file("isaaclab_model/amp_terrain.onnx")
        )
        self.recover: DanceMotionPolicyMjlab = DanceMotionPolicyMjlab(
            model_file("mjlab_model/recover.npz"),
            model_file("mjlab_model/recover.onnx"),
            start_frame=600,
        )
        self.dance: DanceMotionPolicyGravityIsaaclabV3 = DanceMotionPolicyGravityIsaaclabV3(
            model_file("isaaclab_model/shuishou.npz"),
            model_file("isaaclab_model/shuishou.onnx"),
            start_frame=60,
            fixed_pos=True
        )
        self.amp_run: HumanoidGaitPolicyLiteIsaaclab = HumanoidGaitPolicyLiteIsaaclab(
            model_file("isaaclab_model/amp_run.onnx")
        )
        self.normal_run: NormalMotionPolicyMjlab = NormalMotionPolicyMjlab(
            model_file("mjlab_model/model_normal.onnx")
        )
        self.forward_flip: DanceMotionPolicyGravityIsaaclab = (
            DanceMotionPolicyGravityIsaaclab(
                model_file("isaaclab_model/forward_flip.npz"),
                model_file("isaaclab_model/forward_flip.onnx"),
                start_frame=150,
            )
        )
        self.withoutarm: HumanoidGaitPolicyLiteIsaaclab = HumanoidGaitPolicyLiteIsaaclab(
            model_file("isaaclab_model/withoutarm.onnx")
        )
        self.model_file_paths: tuple[str, ...] = tuple(model_file_paths)
        self.pd_pos: np.ndarray = self.normal.default_dof_pos

    def bind_robot_states(self, robot_states):
        for state in robot_states.values():
            state.on_bind(self)

    # ---------------------------------------------------------------------------- #
    #                                    ROS话题部分                                   #
    # ---------------------------------------------------------------------------- #
    def init_pub_sub(self):
        # 订阅和发布主题
        self.planning_callback_group = MutuallyExclusiveCallbackGroup()
        self.cartesian_callback_group = ReentrantCallbackGroup()
        qos = QoSProfile(
            depth=1,
            durability=qos_profile_sensor_data.durability,
            reliability=qos_profile_sensor_data.reliability,
        )

        self.act_pub = self.create_publisher(
            bxiMsg.ActuatorCmds, self.topic_prefix + "actuators_cmds", qos
        )  # CHANGE
        state_machine_info_topic = self.state_machine_info_topic or (
            self.topic_prefix + "state_machine_info"
        )
        self.state_machine_info_pub = self.create_publisher(
            String, state_machine_info_topic, 10
        )

        self.odom_sub = self.create_subscription(
            nav_msgs.msg.Odometry, self.topic_prefix + "odom", self.odom_callback, qos
        )
        # self.joint_sub = self.create_subscription(sensor_msgs.msg.JointState, self.topic_prefix+'joint_states', self.joint_callback, qos)
        self.actuator_sub = self.create_subscription(
            bxiMsg.ActuatorStates,
            self.topic_prefix + "actuator_states",
            self.actuator_callback,
            qos,
        )
        self.imu_sub = self.create_subscription(
            sensor_msgs.msg.Imu, self.topic_prefix + "imu_data", self.imu_callback, qos
        )
        self.touch_sub = self.create_subscription(
            bxiMsg.TouchSensor,
            self.topic_prefix + "touch_sensor",
            self.touch_callback,
            qos,
        )
        self.joy_sub = self.create_subscription(
            bxiMsg.MotionCommands, "motion_commands", self.joy_callback, qos
        )

        self.rest_srv = self.create_client(
            bxiSrv.RobotReset, self.topic_prefix + "robot_reset"
        )
        self.sim_rest_srv = self.create_client(
            bxiSrv.SimulationReset, self.topic_prefix + "sim_reset"
        )
        self.seated_status_pub = None
        self.seated_reset_srv = None
        self.seated_soft_reset_srv = None
        self.bimanual_prepose_srv = None
        self.bimanual_cancel_srv = None
        self.balance_contact_sub = None
        self.balance_enable_srv = None
        if self.seated_mode:
            self.seated_status_pub = self.create_publisher(
                String, "/elf3/seated/status", 10
            )
            self.seated_reset_srv = self.create_service(
                Trigger,
                "/elf3/seated/reset",
                self.seated_reset_callback,
            )
            self.seated_soft_reset_srv = self.create_service(
                Trigger,
                "/elf3/seated/soft_reset",
                self.seated_soft_reset_callback,
                callback_group=self.planning_callback_group,
            )
            self.bimanual_prepose_srv = self.create_service(
                Trigger,
                "/elf3/bimanual/move_to_button_prepose",
                self.bimanual_prepose_callback,
                callback_group=self.planning_callback_group,
            )
            self.bimanual_cancel_srv = self.create_service(
                Trigger,
                "/elf3/bimanual/cancel",
                self.bimanual_cancel_callback,
                callback_group=self.planning_callback_group,
            )
            self.balance_contact_sub = self.create_subscription(
                String,
                "/elf3/seated/contact_state",
                self.balance_contact_callback,
                qos,
            )
            self.balance_enable_srv = self.create_service(
                SetBool,
                "/elf3/seated/balance/enable",
                self.balance_enable_callback,
            )
            self.cartesian_runtime.init_ros(self.cartesian_callback_group)

        self.timer_callback_group_1 = MutuallyExclusiveCallbackGroup()
        self.timer_callback_group_2 = MutuallyExclusiveCallbackGroup()

    def timer_callback(self):
        # ptyhon 与 rclpy 多线程不太友好，这里使用定时间+简易状态机运行a
        events = []
        if self.seated_mode and (
            self.step < 2
            or self.seated_reset_requested
            or self.seated_reset_phase != "idle"
        ):
            self.process_seated_reset()
            self.loop_count += 1
            self.publish_state_machine_info_if_due(events)
            return

        if self.step == 0:
            self.robot_reset(1, False)  # first reset
            print("robot reset 1!")
            self.step = 1
            return
        elif self.step == 1 and self.loop_count >= (1.0 / self.dt):  # 延迟2s
            self.robot_reset(2, True)  # first reset
            print("robot reset 2!")
            self.loop_count = 0
            self.step = 2
            self.reset_inference_timeout_monitor()
            return

        if self.step == 2:
            self.check_hot_reload(self.dt)

            with self.lock_in:
                self.current_q = self.qpos.copy()
                self.current_dq = self.qvel.copy()
                self.current_quat_xyzw = self.quat_xyzw.copy()
                self.current_quat_wxyz = self.quat_wxyz.copy()
                self.current_omega = self.omega.copy()
                self.current_raw_cmd_vel[:] = self.raw_cmd_vel
                self.current_cmd_vel.fill(0.0)
                events = list(self.pending_remote_events)
                self.pending_remote_events.clear()

            if self.seated_mode:
                self.update_seated_balance(self.dt)
                if self.cartesian_runtime is not None:
                    self.cartesian_runtime.maintenance()

            self.motor_target = None
            transition_active = self.state_machine.update(self.dt, events)
            self.state = self.state_machine.current_state_id

            if not transition_active:
                self.state_machine.update_current_state(self.dt)
                self.state = self.state_machine.current_state_id

            if self.motor_target is not None:
                (
                    qpos,
                    kp,
                    kd,
                    desired_velocity,
                    desired_acceleration,
                    feedforward_torque,
                    arm_feedforward,
                ) = self.motor_target
                self.pos_last = qpos
                self.kp_last = kp
                self.kd_last = kd
                if not self.seated_mode:
                    self.check_inference_frame_timeout()
                self.send_to_motor(
                    qpos,
                    kp,
                    kd,
                    desired_velocity=desired_velocity,
                    desired_acceleration=desired_acceleration,
                    feedforward_torque=feedforward_torque,
                    arm_feedforward=arm_feedforward,
                )

        self.loop_count += 1
        self.publish_state_machine_info_if_due(events)

    def send_to_motor(
        self,
        dof_pos_target,
        joint_kp,
        joint_kd,
        *,
        desired_velocity=None,
        desired_acceleration=None,
        feedforward_torque=None,
        arm_feedforward=None,
    ):
        position = np.asarray(dof_pos_target, dtype=np.float64)
        kp = np.asarray(joint_kp, dtype=np.float64)
        kd = np.asarray(joint_kd, dtype=np.float64)
        velocity = (
            np.zeros(dof_num, dtype=np.float64)
            if desired_velocity is None
            else np.asarray(desired_velocity, dtype=np.float64)
        )
        acceleration = (
            np.zeros(dof_num, dtype=np.float64)
            if desired_acceleration is None
            else np.asarray(desired_acceleration, dtype=np.float64)
        )
        torque = (
            np.zeros(dof_num, dtype=np.float64)
            if feedforward_torque is None
            else np.asarray(feedforward_torque, dtype=np.float64).copy()
        )
        for label, values in (
            ("position", position),
            ("kp", kp),
            ("kd", kd),
            ("desired velocity", velocity),
            ("desired acceleration", acceleration),
            ("feedforward torque", torque),
        ):
            if values.shape != (dof_num,) or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"motor {label} must contain {dof_num} finite values"
                )

        automatic_feedforward = bool(
            self.seated_mode
            and self.arm_dynamics is not None
            and np.any((kp[15:] != 0.0) | (kd[15:] != 0.0))
        )
        use_feedforward = (
            automatic_feedforward
            if arm_feedforward is None
            else bool(arm_feedforward) and automatic_feedforward
        )
        self.feedforward_bias_last.fill(0.0)
        self.feedforward_inertia_last.fill(0.0)
        saturated = np.zeros(dof_num, dtype=bool)
        if use_feedforward:
            result = self.arm_dynamics.compute(
                self.current_q,
                self.current_dq,
                acceleration,
                self.current_base_position,
                self.current_base_quat_xyzw,
            )
            requested = torque + result.actuator_torque
            predicted_pd = (
                kp * (position - self.current_q)
                + kd * (velocity - self.current_dq)
            )
            torque, saturated = self.arm_dynamics.limit_feedforward(
                requested, predicted_pd
            )
            self.feedforward_bias_last[:] = (
                result.gravity_and_bias_torque
            )
            self.feedforward_inertia_last[:] = result.inertia_torque
            if np.any(saturated[15:]):
                self.feedforward_saturation_count += 1

        self.desired_velocity_last[:] = velocity
        self.desired_acceleration_last[:] = acceleration
        self.feedforward_torque_last[:] = torque
        self.feedforward_saturated_last[:] = saturated
        msg = bxiMsg.ActuatorCmds()
        msg.header.frame_id = robot_name
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.actuators_name = joint_name
        msg.pos = position.astype(np.float32).tolist()
        msg.vel = velocity.astype(np.float32).tolist()
        msg.torque = torque.astype(np.float32).tolist()
        msg.kp = kp.astype(np.float32).tolist()
        msg.kd = kd.astype(np.float32).tolist()
        self.act_pub.publish(msg)

    def publish_state_machine_info_if_due(self, events):
        if self.state_machine_info_hz <= 0.0:
            return

        self.state_machine_info_elapsed += self.dt
        period = 1.0 / self.state_machine_info_hz
        if self.state_machine_info_elapsed + 1e-9 < period:
            return

        self.state_machine_info_elapsed = 0.0
        self.publish_state_machine_info(events)
        if self.seated_mode:
            self.publish_seated_status()

    def publish_state_machine_info(self, events):
        now = self.get_clock().now()
        current_cmd_vel = self.current_cmd_vel.tolist()
        info = self.state_machine.snapshot(include_graph=True)
        info.update(
            {
                "stamp": {
                    "sec": int(now.nanoseconds // 1000000000),
                    "nanosec": int(now.nanoseconds % 1000000000),
                },
                "step": int(self.step),
                "loop_count": int(self.loop_count),
                "events": list(events),
                "cmd_vel": {
                    "x": float(current_cmd_vel[0]),
                    "y": float(current_cmd_vel[1]),
                    "yaw": float(current_cmd_vel[2]),
                },
            }
        )

        msg = String()
        msg.data = json.dumps(info, ensure_ascii=False, sort_keys=True)
        self.state_machine_info_pub.publish(msg)

    # -------------------------------------------------------------------------
    # Seated reset lifecycle
    # -------------------------------------------------------------------------
    def robot_reset(self, reset_step, release):
        req = bxiSrv.RobotReset.Request()
        req.reset_step = reset_step
        req.release = release
        req.header.frame_id = robot_name

        while not self.rest_srv.wait_for_service(timeout_sec=1.0):
            print("service not available, waiting again...")

        return self.rest_srv.call_async(req)

    def process_seated_reset(self):
        now = time.monotonic()
        reset_config = self.seated_config["reset"]

        if self.seated_reset_phase == "idle":
            if not self.seated_reset_requested and self.step >= 2:
                return
            self.seated_reset_requested = False
            if self.cartesian_runtime is not None:
                self.cartesian_runtime.clear("seated_reset")
            self.reset_seated_balance()
            self.seated_runtime_reset = self.seated_reset_count > 0
            self.seated_robot_reset_future = (
                None
                if self.seated_runtime_reset
                else self.robot_reset(1, False)
            )
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            self.seated_reset_phase = "lock"
            self.seated_reset_phase_started = now
            self.step = 0
            if self.seated_runtime_reset:
                self.get_logger().info(
                    "runtime seated reset: holding home pose before state write"
                )
            else:
                self.get_logger().info("seated reset: actuators locked")
            return

        elapsed = now - self.seated_reset_phase_started
        if self.seated_reset_phase == "lock":
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            if not self.seated_runtime_reset:
                if not self.seated_robot_reset_future.done():
                    return
                reset_response = self.seated_robot_reset_future.result()
                if not reset_response.is_success:
                    raise RuntimeError(
                        "MuJoCo robot_reset step 1 was rejected"
                    )
            if elapsed < float(reset_config["lock_delay_sec"]):
                return
            self.seated_robot_reset_future = None
            self.seated_sim_reset_future = self.sim_robot_reset(
                preserve_runtime_arms=(
                    self.seated_runtime_reset
                    and self.seated_preserve_arms_on_reset
                    and bool(
                        reset_config.get(
                            "preserve_arm_state_on_runtime_reset", True
                        )
                    )
                )
            )
            self.seated_arm_target = self.seated_model_joint_pos[15:].copy()
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            self.seated_reset_phase = "pose"
            self.seated_reset_phase_started = now
            self.get_logger().info(
                "seated reset: base pose and 29 joint positions applied"
            )
            return

        if self.seated_reset_phase == "pose":
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            if not self.seated_sim_reset_future.done():
                return
            reset_response = self.seated_sim_reset_future.result()
            if not reset_response.is_success:
                raise RuntimeError("MuJoCo seated pose reset was rejected")
            self.seated_sim_reset_future = None
            self.seated_reset_phase = "settle"
            self.seated_reset_phase_started = now
            self.get_logger().info("seated reset: MuJoCo pose reset confirmed")
            return

        if self.seated_reset_phase == "settle":
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            if elapsed < float(reset_config["pose_settle_sec"]):
                return
            self.seated_robot_reset_future = (
                None
                if self.seated_runtime_reset
                else self.robot_reset(2, True)
            )
            self.seated_reset_phase = "release"
            self.seated_reset_phase_started = now
            self.seated_reset_contact_gate = ResetContactGate(
                stable_sec=float(reset_config["contact_stable_sec"]),
                timeout_sec=float(reset_config["contact_timeout_sec"]),
                started_at=now,
            )
            if self.seated_runtime_reset:
                self.get_logger().info(
                    "runtime seated reset: pose written with PD hold active"
                )
            else:
                self.get_logger().info("seated reset: actuators released")
            return

        if self.seated_reset_phase == "release":
            if self.seated_robot_reset_future is not None:
                if not self.seated_robot_reset_future.done():
                    self.send_to_motor(
                        self.seated_model_joint_pos,
                        self.joint_kp,
                        self.joint_kd,
                    )
                    return
                reset_response = self.seated_robot_reset_future.result()
                if not reset_response.is_success:
                    raise RuntimeError(
                        "MuJoCo robot_reset step 2 was rejected"
                    )
            release_delay = float(reset_config["release_delay_sec"])
            if self.seated_reset_count == 0:
                release_delay = float(
                    reset_config.get(
                        "startup_release_delay_sec",
                        release_delay,
                    )
                )
            if elapsed < release_delay:
                self.send_to_motor(
                    self.seated_model_joint_pos,
                    self.joint_kp,
                    self.joint_kd,
                )
                return
            state_timeout = float(
                self.seated_config["safety"]["state_timeout_sec"]
            )
            if self.actuator_feedback_age() > state_timeout:
                self.send_to_motor(
                    self.seated_model_joint_pos,
                    self.joint_kp,
                    self.joint_kd,
                )
                if (
                    self.support_mode == "contact"
                    and self.seated_balance_controller is not None
                    and self.seated_reset_contact_gate.update(now, False)
                    == "timeout"
                ):
                    self.fail_seated_reset_contact()
                return

            with self.lock_in:
                self.current_q = self.qpos.copy()
                self.current_dq = self.qvel.copy()
                self.current_quat_xyzw = self.quat_xyzw.copy()
                self.current_quat_wxyz = self.quat_wxyz.copy()
                self.current_omega = self.omega.copy()
            self.update_seated_balance(self.dt)
            reset_target = self.seated_model_joint_pos.copy()
            reset_target[:15] = self.seated_lower_body_command()
            self.send_to_motor(reset_target, self.joint_kp, self.joint_kd)

            if (
                self.support_mode == "contact"
                and self.seated_balance_controller is not None
            ):
                metrics = self.seated_metrics()
                balance = self.seated_balance_controller.status
                contact_ready = reset_contact_ready(
                    balance,
                    metrics["lower_body_max_error"],
                    self.seated_lower_body_error_limit(),
                    metrics["tilt"],
                    math.radians(
                        float(reset_config["contact_max_tilt_deg"])
                    ),
                )
                gate_state = self.seated_reset_contact_gate.update(
                    now, contact_ready
                )
                if gate_state != "ready":
                    if gate_state == "timeout":
                        self.fail_seated_reset_contact()
                    return

            self.seated_robot_reset_future = None
            if self.seated_runtime_reset:
                self.bimanual_task_status = "completed"
                self.bimanual_task_phase = "idle"
            self.seated_runtime_reset = False
            self.seated_preserve_arms_on_reset = False
            self.seated_reset_phase = "idle"
            self.step = 2
            self.loop_count = 0
            self.seated_reset_count += 1
            self.balance_started_time = now
            self.seated_fault_reason = ""
            self.seated_fault_code = ""
            self.balance_qp_output_allowed = True
            self.balance_qp_ramp_started = now
            self.balance_qp_ramp_scale = 0.0
            self.seated_reset_contact_gate = None
            with self.lock_in:
                if self.odom_received:
                    self.seated_reference_base_position = (
                        self.current_base_position.copy()
                    )
                else:
                    self.seated_reference_base_position = (
                        self.seated_base_position.copy()
                    )
            self.reset_inference_timeout_monitor()
            if self.state_machine.current_state_name != "seated_hold":
                self.request_state("seated_hold", trigger="seated_reset")
            self.get_logger().info(
                f"seated reset complete (count={self.seated_reset_count})"
            )
            return

        if self.seated_reset_phase == "failed":
            # A failed contact gate is deliberately non-zero-torque.  Keep the
            # known seated posture under PD until an explicit reset retries it.
            self.send_to_motor(
                self.seated_model_joint_pos,
                self.joint_kp,
                self.joint_kd,
            )
            return

        raise RuntimeError(f"unknown seated reset phase: {self.seated_reset_phase}")

    def fail_seated_reset_contact(self):
        timeout = float(self.seated_config["reset"]["contact_timeout_sec"])
        self.seated_fault_code = "reset_contact_timeout"
        self.seated_fault_reason = (
            "reset could not establish continuously valid seat/foot contacts, "
            f"solved QP, tracking, and tilt within {timeout:.1f}s"
        )
        self.seated_reset_phase = "failed"
        self.seated_reset_phase_started = time.monotonic()
        self.get_logger().error(self.seated_fault_reason)

    def seated_reset_callback(self, request, response):
        del request
        if self.seated_reset_phase not in ("idle", "failed") or (
            self.seated_reset_requested
        ):
            response.success = False
            response.message = "a seated reset is already in progress"
            return response
        state_age = self.actuator_feedback_age()
        state_timeout = float(
            self.seated_config["safety"]["state_timeout_sec"]
        )
        if state_age > state_timeout:
            response.success = False
            response.message = (
                "seated reset rejected: actuator feedback is stale "
                f"({state_age:.3f}s > {state_timeout:.3f}s)"
            )
            return response
        if not self.sim_rest_srv.service_is_ready():
            response.success = False
            response.message = (
                "seated reset rejected: MuJoCo sim_reset service is unavailable"
            )
            return response
        if self.seated_reset_phase == "failed":
            self.seated_reset_phase = "idle"
            self.seated_reset_requested = True
            self.seated_preserve_arms_on_reset = False
            response.success = True
            response.message = "retry of failed seated contact reset accepted"
            return response
        self.seated_preserve_arms_on_reset = False
        if self.seated_reset_count > 0:
            current_state = self.state_machine.current_state_name
            if current_state != "seated_hold":
                response.success = False
                response.message = (
                    "runtime seated reset requires seated_hold; "
                    f"current state is {current_state}"
                )
                return response
            if self.seated_fault_code == "tactile_timeout":
                if self.seated_live_tactile_ready():
                    self.get_logger().info(
                        "fresh tactile data confirmed for reset retry; "
                        "clearing the transient timeout latch"
                    )
                    self.seated_fault_code = ""
                    self.seated_fault_reason = ""
                else:
                    response.success = False
                    response.message = (
                        "seated reset is holding the current pose: tactile "
                        "data is still stale; wait for recovery and request "
                        "the hard reset again"
                    )
                    return response
            if self.seated_fault_code:
                # Once support has already been lost, moving the arms through
                # a workspace path is less safe than atomically restoring the
                # complete MuJoCo state.  This branch is simulation-only and
                # still applies the normal PD hold before and after sim_reset.
                fault_code = self.seated_fault_code
                self.seated_arm_target = (
                    self.seated_model_joint_pos[15:].copy()
                )
                self.seated_reset_requested = True
                self.bimanual_task_status = "emergency_reset_pending"
                self.bimanual_task_phase = "idle"
                self.bimanual_plan_summary = {
                    "task": "return_home",
                    "bypassed_arm_motion": True,
                    "reason": fault_code,
                }
                response.success = True
                response.message = (
                    "support is already unsafe; accepted atomic full seated "
                    f"reset instead of arm retraction ({fault_code})"
                )
                return response
            try:
                return_plan = self.build_return_home_plan()
            except (ValueError, np.linalg.LinAlgError) as error:
                response.success = False
                response.message = f"safe arm return planning failed: {error}"
                return response

            if return_plan is None:
                self.seated_arm_target = (
                    self.seated_model_joint_pos[15:].copy()
                )
                self.seated_preserve_arms_on_reset = True
                self.seated_reset_requested = True
                self.bimanual_task_status = "reset_pending"
                self.bimanual_task_phase = "idle"
                self.bimanual_plan_summary = {
                    "task": "return_home",
                    "already_home": True,
                }
                response.success = True
                response.message = (
                    "arms are already home; full MuJoCo seated reset accepted"
                )
                return response

            self.pending_bimanual_plan = return_plan
            self.bimanual_task_status = "planned"
            self.bimanual_task_phase = "waiting"
            self.bimanual_task_elapsed = 0.0
            self.bimanual_plan_summary = return_plan["summary"]
            self.request_state(
                "bimanual_button_prepose",
                trigger="seated_reset_safe_return",
            )
            response.success = True
            response.message = (
                "smooth seated return accepted; arms will follow a checked "
                "Cartesian path and blend into the exact home posture"
            )
            return response
        self.seated_reset_requested = True
        response.success = True
        response.message = "seated reset accepted"
        return response

    def seated_soft_reset_callback(self, request, response):
        """Return the arms home without rewriting the simulated base or legs."""

        del request
        if self.seated_reset_phase != "idle" or self.seated_reset_requested:
            response.success = False
            response.message = "soft reset is unavailable during a hard reset"
            return response
        current_state = self.state_machine.current_state_name
        if current_state != "seated_hold":
            response.success = False
            response.message = (
                "soft reset requires seated_hold; "
                f"current state is {current_state}"
            )
            return response
        state_age = self.actuator_feedback_age()
        state_timeout = float(
            self.seated_config["safety"]["state_timeout_sec"]
        )
        if state_age > state_timeout:
            response.success = False
            response.message = (
                "soft reset rejected: actuator feedback is stale "
                f"({state_age:.3f}s > {state_timeout:.3f}s)"
            )
            return response
        safety_reason = self.evaluate_seated_safety()
        if safety_reason or self.seated_fault_code:
            reason = self.seated_fault_code or safety_reason
            response.success = False
            response.message = (
                "soft reset rejected because seated support is unsafe "
                f"({reason}); use /elf3/seated/reset for hard recovery"
            )
            return response

        try:
            return_plan = self.build_return_home_plan(
                request_full_reset=False
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            response.success = False
            response.message = f"soft arm return planning failed: {error}"
            return response

        if self.cartesian_runtime is not None:
            self.cartesian_runtime.clear("soft_reset")
        if return_plan is None:
            self.seated_arm_target = (
                self.seated_model_joint_pos[15:].copy()
            )
            self.bimanual_task_status = "completed"
            self.bimanual_task_phase = "idle"
            self.bimanual_plan_summary = {
                "task": "return_home",
                "reset_mode": "soft",
                "already_home": True,
                "base_state_written": False,
            }
            response.success = True
            response.message = (
                "soft reset complete; arms were already home and the "
                "base/lower-body state was preserved"
            )
            return response

        return_plan["summary"].update(
            {
                "reset_mode": "soft",
                "base_state_written": False,
            }
        )
        self.pending_bimanual_plan = return_plan
        self.bimanual_task_status = "planned"
        self.bimanual_task_phase = "waiting"
        self.bimanual_task_elapsed = 0.0
        self.bimanual_plan_summary = return_plan["summary"]
        self.request_state(
            "bimanual_button_prepose",
            trigger="seated_soft_reset_return",
        )
        response.success = True
        response.message = (
            "soft reset accepted; arms will return home while the current "
            "base and tactile-balanced lower body are preserved"
        )
        return response

    def actuator_feedback_age(self):
        with self.lock_in:
            last_actuator_state_time = self.last_actuator_state_time
        if last_actuator_state_time is None:
            return float("inf")
        return max(0.0, time.monotonic() - last_actuator_state_time)

    # -------------------------------------------------------------------------
    # Seated arm task preparation and return-home planning
    # -------------------------------------------------------------------------
    def bimanual_prepose_callback(self, request, response):
        del request
        current_state = self.state_machine.current_state_name
        if current_state != "seated_hold":
            response.success = False
            response.message = (
                "button prepose requires seated_hold; "
                f"current state is {current_state}"
            )
            return response
        if self.seated_reset_phase != "idle" or self.seated_reset_requested:
            response.success = False
            response.message = "button prepose is unavailable during seated reset"
            return response
        state_age = self.actuator_feedback_age()
        state_timeout = float(
            self.seated_config["safety"]["state_timeout_sec"]
        )
        if state_age > state_timeout:
            response.success = False
            response.message = (
                "button prepose rejected: actuator feedback is stale "
                f"({state_age:.3f}s > {state_timeout:.3f}s)"
            )
            return response

        if self.support_mode == "welded" and self.odom_received:
            with self.lock_in:
                self.seated_reference_base_position = (
                    self.current_base_position.copy()
                )
            if self.seated_fault_code == "base_displacement":
                self.seated_fault_code = ""
                self.seated_fault_reason = ""

        try:
            plan = self.build_button_prepose_plan()
        except (ValueError, np.linalg.LinAlgError) as error:
            self.bimanual_task_status = "planning_failed"
            self.bimanual_task_phase = "idle"
            response.success = False
            response.message = f"button prepose planning failed: {error}"
            return response

        self.pending_bimanual_plan = plan
        self.last_button_prepose_plan = plan
        self.bimanual_task_status = "planned"
        self.bimanual_task_phase = "waiting"
        self.bimanual_task_elapsed = 0.0
        self.bimanual_plan_summary = plan["summary"]
        self.request_state(
            "bimanual_button_prepose",
            trigger="button_prepose_service",
        )
        response.success = True
        response.message = (
            "button prepose accepted; "
            f"left IK error={plan['summary']['left_ik_error_m']:.4f}m, "
            f"right IK error={plan['summary']['right_ik_error_m']:.4f}m"
        )
        return response

    def bimanual_cancel_callback(self, request, response):
        del request
        if self.state_machine.current_state_name != "bimanual_button_prepose":
            response.success = False
            response.message = "no bimanual button-prepose motion is active"
            return response
        with self.lock_in:
            self.seated_arm_target = self.current_q[15:].copy()
        self.pending_bimanual_plan = None
        self.bimanual_task_status = "cancelled"
        self.bimanual_task_phase = "idle"
        self.request_state("seated_hold", trigger="bimanual_cancel_service")
        response.success = True
        response.message = "bimanual motion cancelled and current arms held"
        return response

    def build_button_prepose_plan(self):
        if self.arm_kinematics is None:
            raise ValueError("arm kinematics is unavailable")
        workcell = self.seated_config["workcell"]
        if not bool(workcell.get("enabled", True)):
            raise ValueError("workcell is disabled")
        table = workcell["table"]
        buttons = workcell["buttons"]
        motion = workcell["arm_motion"]

        with self.lock_in:
            base_position = self.current_base_position.copy()
            base_quat_xyzw = self.current_base_quat_xyzw.copy()
            start_target = self.current_q.copy()
        if not np.all(np.isfinite(start_target)):
            raise ValueError("current joint state is non-finite")
        if np.linalg.norm(base_quat_xyzw) < 1e-9:
            raise ValueError("current base quaternion is invalid")
        base_rotation = quaternion_to_rotation_matrix(
            np.roll(base_quat_xyzw, 1)
        )

        surface_z = float(table["surface_height"])
        cap_top_z = (
            surface_z
            + float(buttons["base_height"])
            + 2.0 * float(buttons["cap_half_height"])
        )
        target_z = cap_top_z + float(motion["prepose_clearance"])
        lift_x = float(motion["lift_position_x"])
        lift_y_abs = float(motion["lift_position_y_abs"])
        lift_z = float(motion["lift_height"])

        lift_target = start_target.copy()
        goal_target = start_target.copy()
        lift_target[:15] = self.seated_model_joint_pos[:15]
        goal_target[:15] = self.seated_model_joint_pos[:15]
        ik_results = {}
        world_targets = {}
        for side, arm_slice, y_sign in (
            ("left", slice(15, 22), 1.0),
            ("right", slice(22, 29), -1.0),
        ):
            button_xy = np.asarray(
                buttons[side]["position_xy"], dtype=np.float64
            )
            lift_world = np.array(
                [lift_x, y_sign * lift_y_abs, lift_z],
                dtype=np.float64,
            )
            goal_world = np.array(
                [button_xy[0], button_xy[1], target_z],
                dtype=np.float64,
            )
            lift_local = base_rotation.T @ (lift_world - base_position)
            goal_local = base_rotation.T @ (goal_world - base_position)
            seed = start_target[arm_slice]
            lift_result = self.arm_kinematics.solve_position(
                side,
                lift_local,
                seed,
                reference=seed,
                tolerance=float(motion["ik_tolerance"]),
                max_iterations=int(motion["ik_max_iterations"]),
                damping=float(motion["ik_damping"]),
            )
            if not lift_result.converged:
                raise ValueError(
                    f"{side} lift IK did not converge "
                    f"({lift_result.position_error:.4f}m)"
                )
            goal_result = self.arm_kinematics.solve_position(
                side,
                goal_local,
                lift_result.joint_positions,
                reference=lift_result.joint_positions,
                tolerance=float(motion["ik_tolerance"]),
                max_iterations=int(motion["ik_max_iterations"]),
                damping=float(motion["ik_damping"]),
            )
            if not goal_result.converged:
                raise ValueError(
                    f"{side} goal IK did not converge "
                    f"({goal_result.position_error:.4f}m)"
                )
            lift_target[arm_slice] = lift_result.joint_positions
            goal_target[arm_slice] = goal_result.joint_positions
            ik_results[side] = (lift_result, goal_result)
            world_targets[side] = {
                "lift": lift_world,
                "goal": goal_world,
            }

        self._validate_button_prepose_clearance(
            start_target,
            lift_target,
            goal_target,
            base_position,
            base_rotation,
        )
        return {
            "task": "button_prepose",
            "start": start_target,
            "lift": lift_target,
            "goal": goal_target,
            "lift_duration": float(motion["lift_duration"]),
            "advance_duration": float(motion["advance_duration"]),
            "settle_duration": float(motion["settle_duration"]),
            "max_tracking_error": float(motion["max_tracking_error"]),
            "summary": {
                "left_ik_error_m": float(
                    ik_results["left"][1].position_error
                ),
                "right_ik_error_m": float(
                    ik_results["right"][1].position_error
                ),
                "left_target_world": world_targets["left"]["goal"].tolist(),
                "right_target_world": world_targets["right"]["goal"].tolist(),
            },
        }

    def build_return_home_plan(self, *, request_full_reset=True):
        """Plan a smooth Cartesian retreat and exact-home alignment."""

        if self.arm_kinematics is None:
            raise ValueError("arm kinematics is unavailable")
        motion = self.seated_config["workcell"]["arm_motion"]
        with self.lock_in:
            base_position = self.current_base_position.copy()
            base_quat_xyzw = self.current_base_quat_xyzw.copy()
            start_target = self.current_q.copy()
        if not np.all(np.isfinite(start_target)):
            raise ValueError("current joint state is non-finite")

        home_target = self.seated_model_joint_pos.copy()
        home_error = float(
            np.max(np.abs(start_target[15:] - home_target[15:]))
        )
        home_tolerance = float(
            self.seated_config["reset"].get(
                "arm_home_tolerance_rad", 0.08
            )
        )
        if home_error <= home_tolerance:
            return None

        if np.linalg.norm(base_quat_xyzw) < 1e-9:
            raise ValueError("current base quaternion is invalid")
        base_rotation = quaternion_to_rotation_matrix(
            np.roll(base_quat_xyzw, 1)
        )
        reset_config = self.seated_config["reset"]
        return_duration = float(
            reset_config.get("arm_return_duration_sec", 3.0)
        )
        align_duration = float(
            reset_config.get("arm_home_align_duration_sec", 1.5)
        )
        if not 1.0 <= return_duration <= 10.0 or align_duration <= 0.0:
            raise ValueError("invalid seated arm return duration")

        targets = {}
        rotations = {}
        for side, arm_slice in (
            ("left", slice(15, 22)),
            ("right", slice(22, 29)),
        ):
            position, rotation = self.arm_kinematics.forward_pose(
                side, home_target[arm_slice]
            )
            targets[side] = position
            rotations[side] = rotation

        fallback_reason = ""
        try:
            cartesian_plan = self.cartesian_runtime.plan_isolated(
                0,
                start_target,
                base_position,
                base_rotation,
                targets,
                rotations,
                return_duration,
            )
            waypoints = cartesian_plan.joint_waypoints.copy()
            path_type = f"cartesian_{cartesian_plan.path_type}"
        except (ValueError, np.linalg.LinAlgError) as error:
            # Keep reset available if the redundant-arm 6D IK worker cannot
            # find a return solution. In a table scene the legacy clearance
            # waypoint is still collision-checked before use.
            fallback_reason = str(error)
            if bool(self.seated_config["workcell"].get("enabled", True)):
                if self.last_button_prepose_plan is not None:
                    clearance_target = self.last_button_prepose_plan["lift"].copy()
                else:
                    clearance_target = self.build_button_prepose_plan()["lift"].copy()
                clearance_target[:15] = start_target[:15]
                self._validate_button_prepose_clearance(
                    start_target,
                    clearance_target,
                    home_target,
                    base_position,
                    base_rotation,
                )
                waypoints = np.stack((start_target, clearance_target))
                path_type = "joint_clearance_fallback"
            else:
                waypoints = np.stack((start_target, home_target))
                path_type = "joint_direct_fallback"

        gains = motion["cartesian"]
        return {
            "task": "return_home",
            "request_full_reset": bool(request_full_reset),
            "start": start_target,
            "goal": home_target,
            "joint_waypoints": waypoints,
            "return_path_duration": return_duration,
            "home_align_duration": align_duration,
            "settle_duration": float(
                reset_config.get("arm_return_settle_sec", 0.5)
            ),
            "max_tracking_error": float(
                reset_config.get(
                    "arm_return_max_tracking_error_rad", 0.06
                )
            ),
            "tactile_grace_sec": float(
                reset_config.get("arm_return_tactile_grace_sec", 0.35)
            ),
            "arm_kp_scale": float(gains.get("arm_kp_scale", 1.0)),
            "arm_kd_scale": float(gains.get("arm_kd_scale", 1.0)),
            "summary": {
                "task": "return_home",
                "start_home_error_rad": home_error,
                "path": ["current", path_type, "exact_home"],
                "waypoint_count": int(waypoints.shape[0]),
                "planning_fallback_reason": fallback_reason,
            },
        }

    def _validate_button_prepose_clearance(
        self,
        start_target,
        lift_target,
        goal_target,
        base_position,
        base_rotation,
    ):
        table = self.seated_config["workcell"]["table"]
        motion = self.seated_config["workcell"]["arm_motion"]
        front_edge = float(table["center_x"]) - float(table["depth"]) / 2.0
        surface_z = float(table["surface_height"])
        hand_radius = float(motion["hand_collision_radius"])
        clearance = float(motion["table_clearance"])
        for side, arm_slice in (
            ("left", slice(15, 22)),
            ("right", slice(22, 29)),
        ):
            for segment_start, segment_goal in (
                (start_target[arm_slice], lift_target[arm_slice]),
                (lift_target[arm_slice], goal_target[arm_slice]),
            ):
                for phase in np.linspace(0.0, 1.0, 101):
                    arm_q = minimum_jerk_position(
                        segment_start,
                        segment_goal,
                        phase,
                        1.0,
                    )
                    local_position = self.arm_kinematics.forward_position(
                        side,
                        arm_q,
                    )
                    world_position = (
                        base_position + base_rotation @ local_position
                    )
                    reaches_table = (
                        world_position[0] + hand_radius >= front_edge
                    )
                    clears_surface = (
                        world_position[2] - hand_radius
                        >= surface_z + clearance
                    )
                    if reaches_table and not clears_surface:
                        raise ValueError(
                            f"{side} planned hand path violates table "
                            f"clearance at x={world_position[0]:.3f}m, "
                            f"z={world_position[2]:.3f}m"
                        )

    def sim_robot_reset(self, preserve_runtime_arms=False):
        req = bxiSrv.SimulationReset.Request()
        req.header.frame_id = robot_name

        base_pose = Pose()
        base_position = (
            self.seated_base_position
            if self.seated_mode
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        base_orientation = (
            self.seated_base_orientation_xyzw
            if self.seated_mode
            else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        )
        base_pose.position.x = float(base_position[0])
        base_pose.position.y = float(base_position[1])
        base_pose.position.z = float(base_position[2])
        base_pose.orientation.x = float(base_orientation[0])
        base_pose.orientation.y = float(base_orientation[1])
        base_pose.orientation.z = float(base_orientation[2])
        base_pose.orientation.w = float(base_orientation[3])

        joint_state = JointState()
        joint_state.name = joint_name
        reset_position = (
            self.seated_model_joint_pos
            if self.seated_mode
            else np.zeros(dof_num, dtype=np.float32)
        ).copy()
        if self.seated_mode and preserve_runtime_arms:
            with self.lock_in:
                reset_position[15:] = np.asarray(
                    self.current_q[15:], dtype=np.float64
                )
        joint_state.position = reset_position.tolist()
        joint_state.velocity = np.zeros(dof_num, dtype=np.float32).tolist()
        joint_state.effort = np.zeros(dof_num, dtype=np.float32).tolist()

        req.base_pose = base_pose
        req.joint_state = joint_state

        while not self.sim_rest_srv.wait_for_service(timeout_sec=1.0):
            print("service not available, waiting again...")

        return self.sim_rest_srv.call_async(req)

    # -------------------------------------------------------------------------
    # ROS feedback callbacks
    # -------------------------------------------------------------------------
    def joint_callback(self, msg):
        joint_pos = msg.position
        joint_vel = msg.velocity
        joint_tor = msg.effort

        with self.lock_in:
            self.qpos[:] = np.array(joint_pos[:])
            self.qvel[:] = np.array(joint_vel[:])
            self.current_effort[:] = np.array(joint_tor[:])
            self.last_actuator_state_time = time.monotonic()

    def actuator_callback(self, msg):
        joint_pos = msg.position
        joint_vel = msg.velocity
        joint_tor = msg.effort
        drv_temperature = msg.driver_temperature
        motor_temperature = msg.motor_temperature

        with self.lock_in:
            self.qpos[:] = np.array(joint_pos[:])
            self.qvel[:] = np.array(joint_vel[:])
            self.current_effort[:] = np.array(joint_tor[:])
            self.last_actuator_state_time = time.monotonic()

    def joy_callback(self, msg):
        with self.lock_in:
            self.raw_cmd_vel[:] = (
                msg.vel_des.x,
                msg.vel_des.y,
                msg.yawdot_des,
            )
            events = self.remote_event_adapter.extract_events(
                msg, sync_only=self.step < 2
            )
            self.pending_remote_events.extend(events)

        if self.step < 2:
            return

    def imu_callback(self, msg):
        quat = msg.orientation
        avel = msg.angular_velocity
        acc = msg.linear_acceleration

        quat_tmp1 = np.array([quat.x, quat.y, quat.z, quat.w]).astype(np.double)
        quat_tmp2 = np.array([quat.w, quat.x, quat.y, quat.z]).astype(np.double)

        with self.lock_in:
            self.quat_xyzw = quat_tmp1
            self.quat_wxyz = quat_tmp2
            self.omega = np.array([avel.x, avel.y, avel.z])

    def touch_callback(self, msg):
        values = np.asarray(msg.value, dtype=np.float64)
        with self.lock_in:
            self.current_touch.fill(0.0)
            count = min(values.size, self.current_touch.size)
            self.current_touch[:count] = values[:count]
            self.touch_value_count = count
            self.touch_received = True

    def balance_contact_callback(self, msg):
        try:
            state = json.loads(msg.data)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self.get_logger().warning(f"invalid seated contact state: {error}")
            return
        if not isinstance(state, dict):
            self.get_logger().warning("seated contact state must be a JSON object")
            return
        with self.lock_in:
            self.balance_contact_state = state
            self.balance_contact_received_time = time.monotonic()

    def balance_enable_callback(self, request, response):
        if self.seated_balance_controller is None:
            response.success = False
            response.message = (
                "balance controller is not configured; launch with "
                "support_mode:=contact balance_controller:=tactile_qp"
            )
            return response
        self.seated_balance_controller.set_enabled(bool(request.data))
        response.success = True
        response.message = (
            "tactile balance enabled" if request.data else "tactile balance disabled"
        )
        return response

    def odom_callback(self, msg):  # 全局里程计（上帝视角，仅限仿真使用）
        pose = msg.pose.pose
        position = np.array(
            [pose.position.x, pose.position.y, pose.position.z],
            dtype=np.float64,
        )
        orientation = np.array(
            [
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ],
            dtype=np.float64,
        )
        with self.lock_in:
            self.current_base_position = position
            self.current_base_quat_xyzw = orientation
            self.odom_received = True

    # -------------------------------------------------------------------------
    # Tactile balance update and seated safety
    # -------------------------------------------------------------------------
    def reset_seated_balance(self):
        self.seated_lower_body_target = self.seated_model_joint_pos[:15].copy()
        self.seated_last_safe_lower_body_target = (
            self.seated_lower_body_target.copy()
        )
        self.seated_reset_contact_gate = None
        self.balance_qp_output_allowed = False
        self.balance_qp_ramp_started = None
        self.balance_qp_ramp_scale = 0.0
        self.balance_started_time = time.monotonic()
        self.balance_last_update_time = None
        if self.seated_balance_controller is not None:
            self.seated_balance_controller.reset()

    def update_seated_balance(self, dt):
        if self.seated_balance_controller is None:
            self.seated_lower_body_target = self.seated_model_joint_pos[:15].copy()
            return
        now = time.monotonic()
        update_rate = float(
            self.seated_config["balance"].get("update_rate_hz", 50.0)
        )
        if update_rate <= 0.0:
            raise ValueError("balance.update_rate_hz must be positive")
        update_period = 1.0 / update_rate
        if (
            self.balance_last_update_time is not None
            and now - self.balance_last_update_time < update_period
        ):
            return
        balance_dt = (
            update_period
            if self.balance_last_update_time is None
            else max(dt, now - self.balance_last_update_time)
        )
        self.balance_last_update_time = now
        with self.lock_in:
            contact_state = self.balance_contact_state
            received_time = self.balance_contact_received_time
        if contact_state is not None:
            contact_state = dict(contact_state)
            local_age = (
                float("inf")
                if received_time is None
                else max(0.0, time.monotonic() - received_time)
            )
            contact_state["sensor_age_sec"] = max(
                local_age,
                float(contact_state.get("sensor_age_sec", float("inf"))),
            )
            if contact_state["sensor_age_sec"] > float(
                self.seated_config["balance"]["sensor_timeout_sec"]
            ):
                contact_state["contacts_valid"] = False

        euler = quaternion_to_euler_array(self.current_quat_xyzw.copy())
        euler[euler > math.pi] -= 2.0 * math.pi
        try:
            offset = self.seated_balance_controller.update(
                contact_state,
                self.current_q,
                float(euler[0]),
                float(euler[1]),
                balance_dt,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            self.seated_balance_controller.last_velocity.fill(0.0)
            self.seated_balance_controller.status = (
                self.seated_balance_controller._empty_status("qp_failed")
            )
            self.seated_balance_controller.status["error"] = str(error)
            self.get_logger().error(f"seated balance QP failed: {error}")
            offset = self.seated_balance_controller.offset.copy()
        status = self.seated_balance_controller.status
        qp_valid = (
            bool(status.get("contacts_valid", False))
            and str(status.get("qp_status", ""))
            in ("solved", "solved_inaccurate")
        )
        latched_support_fault = (
            self.seated_fault_code in LATCHED_SUPPORT_FAULTS
        )
        if (
            qp_valid
            and self.balance_qp_output_allowed
            and not (
                self.seated_reset_phase == "idle" and latched_support_fault
            )
        ):
            if self.balance_qp_ramp_started is None:
                self.balance_qp_ramp_started = now
            ramp_duration = float(
                self.seated_config["reset"].get("qp_ramp_sec", 0.5)
            )
            self.balance_qp_ramp_scale = qp_ramp_scale(
                now,
                self.balance_qp_ramp_started,
                ramp_duration,
            )
            self.seated_lower_body_target = (
                self.seated_model_joint_pos[:15]
                + self.balance_qp_ramp_scale * offset
            )
            self.seated_last_safe_lower_body_target = (
                self.seated_lower_body_target.copy()
            )
        else:
            # Before the reset gate opens this is the nominal pose.  If a
            # support contact is later lost, it is the last safely issued QP
            # target.  In both cases PD remains active.
            self.seated_lower_body_target = (
                self.seated_last_safe_lower_body_target.copy()
            )

    def seated_lower_body_command(self):
        return np.asarray(self.seated_lower_body_target, dtype=np.float64).copy()

    def seated_metrics(self):
        with self.lock_in:
            base_position = self.current_base_position.copy()
            base_quat = (
                self.current_base_quat_xyzw.copy()
                if self.odom_received
                else self.quat_xyzw.copy()
            )
            current_q = self.qpos.copy()
            touch = self.current_touch.copy()
            touch_received = self.touch_received
            touch_value_count = self.touch_value_count
            odom_received = self.odom_received
            last_actuator_state_time = self.last_actuator_state_time

        quat_norm = np.linalg.norm(base_quat)
        if quat_norm > 1e-9:
            base_quat /= quat_norm
            euler = quaternion_to_euler_array(base_quat)
            euler[euler > math.pi] -= 2.0 * math.pi
            roll = float(euler[0])
            pitch = float(euler[1])
        else:
            roll = float("nan")
            pitch = float("nan")

        base_displacement = float(
            np.linalg.norm(base_position - self.seated_reference_base_position)
        )
        lower_errors = np.abs(
            current_q[:15] - self.seated_lower_body_target
        )
        lower_error_index = int(np.argmax(lower_errors))
        lower_error = float(lower_errors[lower_error_index])
        state_age = (
            float("inf")
            if last_actuator_state_time is None
            else max(0.0, time.monotonic() - last_actuator_state_time)
        )
        return {
            "base_position": base_position,
            "base_quat_xyzw": base_quat,
            "base_displacement": base_displacement,
            "roll": roll,
            "pitch": pitch,
            "tilt": max(abs(roll), abs(pitch)),
            "lower_body_max_error": lower_error,
            "lower_body_max_error_joint": joint_name[lower_error_index],
            "lower_body_errors": lower_errors,
            "state_age": state_age,
            "touch": touch,
            "touch_received": touch_received,
            "touch_value_count": touch_value_count,
            "odom_received": odom_received,
        }

    def seated_lower_body_error_limit(self):
        limit = float(self.seated_config["safety"]["lower_body_max_error"])
        if (
            self.seated_balance_controller is not None
        ):
            # Contact dynamics produce the same passive joint deflection in
            # both A/B groups.  Use one tracking threshold so disabling QP
            # changes only its commanded correction, not the safety policy.
            limit = float(
                self.seated_config["balance"].get(
                    "lower_body_max_tracking_error", limit
                )
            )
        return limit

    def seated_live_tactile_ready(self):
        """Check current tactile/QP health without consulting a latched fault."""

        controller = self.seated_balance_controller
        if controller is None or not controller.enabled:
            return False
        status = controller.status
        return bool(
            float(status.get("sensor_age_sec", float("inf")))
            <= float(self.seated_config["balance"]["sensor_timeout_sec"])
            and bool(status.get("contacts_valid", False))
            and str(status.get("qp_status", ""))
            in ("solved", "solved_inaccurate")
        )

    def evaluate_seated_safety(self):
        if not self.seated_mode or self.step < 2:
            return ""

        metrics = self.seated_metrics()
        safety = self.seated_config["safety"]
        fault_code = ""
        reason = ""
        balance_fault_code = ""
        balance_reason = ""
        if (
            self.seated_balance_controller is not None
            and self.seated_balance_controller.enabled
            and time.monotonic() - self.balance_started_time
            > float(self.seated_config["balance"]["startup_grace_sec"])
        ):
            balance = self.seated_balance_controller.status
            if float(balance["sensor_age_sec"]) > float(
                self.seated_config["balance"]["sensor_timeout_sec"]
            ):
                balance_fault_code = "tactile_timeout"
                balance_reason = (
                    "distributed tactile state stale "
                    f"({float(balance['sensor_age_sec']):.3f}s)"
                )
            elif not bool(balance["contacts_valid"]):
                balance_fault_code = "tactile_contact_lost"
                balance_reason = "one or more seated support contacts are inactive"
            elif float(balance["support_margin_m"]) < float(
                self.seated_config["balance"]["minimum_support_margin_m"]
            ):
                balance_fault_code = "support_margin"
                balance_reason = (
                    "CoM support margin "
                    f"{float(balance['support_margin_m']):.4f}m below limit"
                )
        if not np.all(np.isfinite(self.current_q)):
            fault_code = "non_finite_state"
            reason = "non-finite actuator state"
        elif metrics["state_age"] > float(safety["state_timeout_sec"]):
            fault_code = "state_timeout"
            reason = (
                f"actuator state stale ({metrics['state_age']:.3f}s > "
                f"{float(safety['state_timeout_sec']):.3f}s)"
            )
        elif balance_fault_code:
            fault_code = balance_fault_code
            reason = balance_reason
        elif metrics["lower_body_max_error"] > (
            self.seated_lower_body_error_limit()
        ):
            fault_code = "lower_body_error"
            reason = (
                "lower-body hold error "
                f"{metrics['lower_body_max_error']:.4f}rad at "
                f"{metrics['lower_body_max_error_joint']}"
            )
        elif self.support_mode == "contact" and metrics["tilt"] > math.radians(
            float(safety["contact_max_tilt_deg"])
        ):
            fault_code = "contact_tilt"
            reason = (
                f"contact-mode tilt {math.degrees(metrics['tilt']):.2f}deg"
            )
        elif metrics["odom_received"]:
            displacement_limit = float(
                safety[
                    "welded_max_base_displacement"
                    if self.support_mode == "welded"
                    else "contact_max_base_displacement"
                ]
            )
            if metrics["base_displacement"] > displacement_limit:
                fault_code = "base_displacement"
                reason = (
                    f"base displacement {metrics['base_displacement']:.4f}m "
                    f"> {displacement_limit:.4f}m"
                )

        latched_support_fault = (
            self.seated_fault_code in LATCHED_SUPPORT_FAULTS
        )
        if not fault_code and latched_support_fault:
            fault_code = self.seated_fault_code
            reason = self.seated_fault_reason
        if fault_code != self.seated_fault_code:
            if reason:
                self.get_logger().warning(f"seated safety hold: {reason}")
            elif self.seated_fault_code:
                self.get_logger().info("seated safety status recovered")
        self.seated_fault_code = fault_code
        self.seated_fault_reason = reason
        return reason

    # -------------------------------------------------------------------------
    # Seated observability/status
    # -------------------------------------------------------------------------
    def publish_seated_status(self):
        if self.seated_status_pub is None:
            return
        metrics = self.seated_metrics()
        safety = self.seated_config["safety"]
        displacement_limit = float(
            safety[
                "welded_max_base_displacement"
                if self.support_mode == "welded"
                else "contact_max_base_displacement"
            ]
        )
        contact_values = metrics["touch"]
        balance_state = self.balance_contact_state or {}
        balance_patches = balance_state.get("patches", {})
        distributed_contacts_available = bool(
            self.seated_balance_controller is not None
            and balance_state
            and all(
                bool(balance_patches.get(name, {}).get("received", False))
                for name in (
                    "seat_left",
                    "seat_right",
                    "left_foot",
                    "right_foot",
                )
            )
        )
        if distributed_contacts_available:
            seat_force = sum(
                float(balance_patches[name].get("normal_force_n", 0.0))
                for name in ("seat_left", "seat_right")
            )
            left_foot_force = float(
                balance_patches["left_foot"].get("normal_force_n", 0.0)
            )
            right_foot_force = float(
                balance_patches["right_foot"].get("normal_force_n", 0.0)
            )
        else:
            seat_force = float(contact_values[0])
            left_foot_force = float(contact_values[1])
            right_foot_force = float(contact_values[2])
        stable = (
            not self.seated_fault_reason
            and metrics["state_age"] <= float(safety["state_timeout_sec"])
            and metrics["lower_body_max_error"]
            <= self.seated_lower_body_error_limit()
            and (
                not metrics["odom_received"]
                or metrics["base_displacement"] <= displacement_limit
            )
        )
        if self.support_mode == "contact":
            stable = stable and metrics["tilt"] <= math.radians(
                float(safety["contact_max_tilt_deg"])
            )

        now = self.get_clock().now()
        status = {
            "stamp": {
                "sec": int(now.nanoseconds // 1000000000),
                "nanosec": int(now.nanoseconds % 1000000000),
            },
            "support_mode": self.support_mode,
            "reset_phase": self.seated_reset_phase,
            "reset_count": int(self.seated_reset_count),
            "stable": bool(stable),
            "fault_code": self.seated_fault_code,
            "fault": self.seated_fault_reason,
            "base": {
                "position": metrics["base_position"].tolist(),
                "orientation_xyzw": metrics["base_quat_xyzw"].tolist(),
                "displacement_m": metrics["base_displacement"],
                "roll_deg": math.degrees(metrics["roll"]),
                "pitch_deg": math.degrees(metrics["pitch"]),
                "odom_received": bool(metrics["odom_received"]),
            },
            "lower_body_max_error_rad": metrics["lower_body_max_error"],
            "lower_body_max_error_joint": metrics[
                "lower_body_max_error_joint"
            ],
            "lower_body_errors_rad": {
                joint_name[index]: float(error)
                for index, error in enumerate(metrics["lower_body_errors"])
            },
            "actuator_state_age_sec": metrics["state_age"],
            "contacts": {
                "available": bool(
                    distributed_contacts_available
                    or (
                        metrics["touch_received"]
                        and metrics["touch_value_count"] >= 3
                    )
                ),
                "seat": seat_force,
                "left_foot": left_foot_force,
                "right_foot": right_foot_force,
            },
            "balance": self.balance_status_snapshot(balance_state),
            "experiment": {
                "hand_payload_mass_each_kg": self.hand_payload_mass_kg,
            },
            "control": {
                "lower_body_kp_scale": self.lower_body_kp_scale,
                "lower_body_kd_scale": self.lower_body_kd_scale,
                "arm_trajectory": (
                    "quintic_bspline_global_minimum_jerk"
                ),
                "arm_feedforward_enabled": bool(
                    self.arm_dynamics is not None
                ),
                "arm_desired_velocity_rad_s": (
                    self.desired_velocity_last[15:].astype(float).tolist()
                ),
                "arm_desired_acceleration_rad_s2": (
                    self.desired_acceleration_last[15:].astype(float).tolist()
                ),
                "arm_feedforward_torque_nm": (
                    self.feedforward_torque_last[15:].astype(float).tolist()
                ),
                "arm_bias_torque_nm": (
                    self.feedforward_bias_last[15:].astype(float).tolist()
                ),
                "arm_inertia_torque_nm": (
                    self.feedforward_inertia_last[15:].astype(float).tolist()
                ),
                "arm_measured_effort_nm": (
                    self.current_effort[15:].astype(float).tolist()
                ),
                "arm_feedforward_saturated": bool(
                    np.any(self.feedforward_saturated_last[15:])
                ),
                "arm_feedforward_saturation_count": int(
                    self.feedforward_saturation_count
                ),
            },
            "workcell": {
                "enabled": bool(
                    self.seated_config["workcell"].get("enabled", True)
                ),
                "sensors_available": bool(
                    metrics["touch_received"]
                    and metrics["touch_value_count"] >= 6
                ),
                "left_button_touch": float(contact_values[3]),
                "right_button_touch": float(contact_values[4]),
                "central_zone_touch": float(contact_values[5]),
                "button_press_threshold_m": float(
                    self.seated_config["workcell"]["buttons"][
                        "press_threshold"
                    ]
                ),
                "bimanual_task": {
                    "status": self.bimanual_task_status,
                    "phase": self.bimanual_task_phase,
                    "elapsed_sec": float(self.bimanual_task_elapsed),
                    "plan": self.bimanual_plan_summary,
                },
            },
            "cartesian": (
                {}
                if self.cartesian_runtime is None
                else self.cartesian_runtime.status_snapshot()
            ),
        }
        message = String()
        message.data = json.dumps(status, ensure_ascii=False, sort_keys=True)
        self.seated_status_pub.publish(message)

    def balance_status_snapshot(self, contact_state):
        controller = self.seated_balance_controller
        if controller is None:
            return {
                "controller": self.balance_controller_name,
                "enabled": False,
                "contacts_valid": False,
                "seat_cop": [],
                "left_foot_cop": [],
                "right_foot_cop": [],
                "support_margin_m": float("-inf"),
                "qp_status": "disabled",
                "sensor_age_sec": float("inf"),
            }
        patches = contact_state.get("patches", {})
        result = dict(controller.status)
        result.update(
            {
                "controller": self.balance_controller_name,
                "enabled": bool(controller.enabled),
                "seat_cop": contact_state.get("seat_cop_xy", []),
                "left_foot_cop": patches.get("left_foot", {}).get(
                    "cop_xyz", []
                ),
                "right_foot_cop": patches.get("right_foot", {}).get(
                    "cop_xyz", []
                ),
            }
        )
        return result

    # ---------------------------------- ROS话题部分 --------------------------------- #
    # ---------------------------------------------------------------------------- #
    #                                     工具类函数                                    #
    # ---------------------------------------------------------------------------- #
    def set_motor_target(
        self,
        qpos,
        kp,
        kd,
        *,
        desired_velocity=None,
        desired_acceleration=None,
        feedforward_torque=None,
        arm_feedforward=None,
    ):
        frame = (
            np.asarray(qpos, dtype=np.float32).copy(),
            np.asarray(kp, dtype=np.float32).copy(),
            np.asarray(kd, dtype=np.float32).copy(),
            (
                np.zeros(dof_num, dtype=np.float32)
                if desired_velocity is None
                else np.asarray(desired_velocity, dtype=np.float32).copy()
            ),
            (
                np.zeros(dof_num, dtype=np.float32)
                if desired_acceleration is None
                else np.asarray(desired_acceleration, dtype=np.float32).copy()
            ),
            (
                np.zeros(dof_num, dtype=np.float32)
                if feedforward_torque is None
                else np.asarray(feedforward_torque, dtype=np.float32).copy()
            ),
            arm_feedforward,
        )
        self.motor_target = frame

    def hold_last_motor_target(self):
        self.set_motor_target(self.pos_last, self.kp_last, self.kd_last)

    def reset_inference_timeout_monitor(self):
        self.last_inference_frame_time = None
        self.inference_timeout_count = 0

    def check_inference_frame_timeout(self):
        now = time.perf_counter()
        last = self.last_inference_frame_time
        self.last_inference_frame_time = now
        if last is None or self.inference_period <= 0.0:
            return

        frame_delay = now - last
        timeout_threshold = self.inference_period + self.inference_timeout_tolerance
        if frame_delay <= timeout_threshold:
            return

        self.inference_timeout_count += 1
        state_name = self.state_name_by_id.get(self.state, str(self.state))
        print(
            "[INFERENCE TIMEOUT] "
            f"state={state_name}, "
            f"delay={frame_delay * 1000.0:.2f}ms, "
            f"limit={self.inference_period * 1000.0:.2f}ms "
            f"({1.0 / self.inference_period:.1f}Hz), "
            f"tolerance={self.inference_timeout_tolerance * 1000.0:.2f}ms, "
            f"over={(frame_delay - self.inference_period) * 1000.0:.2f}ms, "
            f"count={self.inference_timeout_count}"
        )

    def request_state(
        self, state_name, trigger="code", transition="instant", delay=0.0
    ):
        self.state_machine.request_transition(
            state_name, trigger=trigger, transition=transition, delay=delay
        )

    def is_orientation_unsafe(self, quat_xyzw):
        eu_ang = quaternion_to_euler_array(quat_xyzw)
        eu_ang[eu_ang > math.pi] -= 2 * math.pi
        return (np.abs(eu_ang[0]) > (math.pi / 3.0)) or (
            np.abs(eu_ang[1]) > (math.pi / 3.0)
        )

    # --- 模型切换过渡逻辑 ---
    def preheat_model(self, model, with_cmd_vel=False, cmd_vel=None):
        # 用当前观测预推理一次，不输出到电机；有历史观测的模型随后用当前观测填满历史。
        q = self.qpos.copy()
        dq = self.qvel.copy()
        omega = self.omega.copy()
        quat_xyzw = self.quat_xyzw.copy()
        quat_wxyz = self.quat_wxyz.copy()
        if cmd_vel is None:
            cmd_vel = self.current_cmd_vel.copy()
        else:
            cmd_vel = np.asarray(cmd_vel, dtype=np.float32)
        history_len = getattr(model, "obs_history_len", 1)
        for _ in range(history_len*2):
            if type(model) is NormalMotionPolicyMjlab:
                model.infer_step(q, dq, quat_xyzw, omega, cmd_vel)
            else:
                if with_cmd_vel:
                    model.inference_step(q, dq, quat_wxyz, omega, cmd_vel)
                else:
                    model.inference_step(q, dq, quat_wxyz, omega)

# ----------------------------------- 工具类函数 ---------------------------------- #


def main(args=None, startup_delay=5.0):
    if startup_delay > 0.0:
        time.sleep(startup_delay)

    rclpy.init(args=args)
    node = BxiExample()

    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node.cartesian_runtime is not None:
            node.cartesian_runtime.shutdown()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main_seated(args=None):
    main(args=args, startup_delay=0.0)


if __name__ == "__main__":
    main()
