import os

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from bxi_example_py_elf3.seated.config import ELF3_JOINT_NAMES
from bxi_example_py_elf3.seated.environment import generate_seated_scene


def _launch_setup(context):
    package_share = str(get_package_share_path("bxi_example_py_elf3"))
    support_mode = LaunchConfiguration("support_mode").perform(context)
    balance_controller = LaunchConfiguration("balance_controller").perform(context)
    workcell_setting = LaunchConfiguration("workcell_enabled").perform(context)
    seated_config = LaunchConfiguration("seated_config").perform(context)
    base_model = LaunchConfiguration("base_model").perform(context)
    hand_payload_mass_kg = float(
        LaunchConfiguration("hand_payload_mass_kg").perform(context)
    )
    arm_kp_scale = float(LaunchConfiguration("arm_kp_scale").perform(context))
    arm_kd_scale = float(LaunchConfiguration("arm_kd_scale").perform(context))
    arm_feedforward_setting = LaunchConfiguration(
        "arm_feedforward_enabled"
    ).perform(context)
    lower_body_kp_scale = float(
        LaunchConfiguration("lower_body_kp_scale").perform(context)
    )
    lower_body_kd_scale = float(
        LaunchConfiguration("lower_body_kd_scale").perform(context)
    )
    if not 0.0 <= hand_payload_mass_kg <= 5.0:
        raise RuntimeError("hand_payload_mass_kg must be between 0 and 5")
    if not 1.0 <= arm_kp_scale <= 5.0:
        raise RuntimeError("arm_kp_scale must be between 1 and 5")
    if not 0.5 <= arm_kd_scale <= 3.0:
        raise RuntimeError("arm_kd_scale must be between 0.5 and 3")
    normalized_feedforward = arm_feedforward_setting.strip().lower()
    if normalized_feedforward not in ("true", "1", "yes", "on", "false", "0", "no", "off"):
        raise RuntimeError("arm_feedforward_enabled must be true or false")
    arm_feedforward_enabled = normalized_feedforward in (
        "true", "1", "yes", "on"
    )
    if not 1.0 <= lower_body_kp_scale <= 1.2:
        raise RuntimeError("lower_body_kp_scale must be between 1.0 and 1.2")
    if not 1.0 <= lower_body_kd_scale <= 1.5:
        raise RuntimeError("lower_body_kd_scale must be between 1.0 and 1.5")
    if balance_controller not in ("none", "tactile_qp"):
        raise RuntimeError("balance_controller must be none or tactile_qp")
    tactile_enabled = balance_controller == "tactile_qp"
    normalized_workcell = workcell_setting.strip().lower()
    if normalized_workcell == "auto":
        # Cartesian tactile experiments do not need the table.  Keeping the
        # welded/button scene as the other default preserves the old demo.
        workcell_enabled = not tactile_enabled
    elif normalized_workcell in ("true", "1", "yes", "on"):
        workcell_enabled = True
    elif normalized_workcell in ("false", "0", "no", "off"):
        workcell_enabled = False
    else:
        raise RuntimeError(
            "workcell_enabled must be auto, true, or false"
        )
    if tactile_enabled and support_mode != "contact":
        raise RuntimeError(
            "balance_controller:=tactile_qp requires support_mode:=contact"
        )
    if tactile_enabled:
        tactile_plugin_path = (
            "/opt/bxi/bxi_ros2_pkg/lib/mujoco/mujoco_plugin/"
            "libBxiTactileSensorPlugin.so"
        )
        preview_plugin_path = (
            "/opt/bxi/bxi_ros2_pkg/lib/mujoco/mujoco_plugin/"
            "libBxiTargetPreviewPlugin.so"
        )
        disturbance_plugin_path = (
            "/opt/bxi/bxi_ros2_pkg/lib/mujoco/mujoco_plugin/"
            "libBxiSeatedDisturbancePlugin.so"
        )
        if not os.path.isfile(tactile_plugin_path) or not os.path.isfile(
            preview_plugin_path
        ) or not os.path.isfile(disturbance_plugin_path):
            raise RuntimeError(
                "MuJoCo tactile/preview/disturbance plugin is missing. Run "
                "scripts/install_tactile_dependencies.sh and rebuild."
            )

    generated_dir = os.path.join("/tmp", "bxi_example_py_elf3")
    generated_model = os.path.join(
        generated_dir,
        f"elf3_seated_{support_mode}_{balance_controller}_"
        f"workcell_{'on' if workcell_enabled else 'off'}_"
        f"payload_{hand_payload_mass_kg:.2f}kg.xml",
    )
    resolved = generate_seated_scene(
        base_model,
        seated_config,
        support_mode,
        generated_model,
        ELF3_JOINT_NAMES,
        tactile_enabled=tactile_enabled,
        workcell_enabled=workcell_enabled,
        hand_payload_mass_kg=hand_payload_mass_kg,
    )
    generated_dynamics_model = os.path.join(
        generated_dir,
        f"elf3_seated_dynamics_{support_mode}_"
        f"workcell_{'on' if workcell_enabled else 'off'}_"
        f"payload_{hand_payload_mass_kg:.2f}kg.xml",
    )
    if arm_feedforward_enabled:
        # The dynamics copy has identical robot inertials and payload but omits
        # ROS-facing custom plugins, so the official Python MuJoCo loader can
        # evaluate inverse dynamics in the controller process.
        generate_seated_scene(
            base_model,
            seated_config,
            support_mode,
            generated_dynamics_model,
            ELF3_JOINT_NAMES,
            tactile_enabled=False,
            workcell_enabled=workcell_enabled,
            hand_payload_mass_kg=hand_payload_mass_kg,
        )
    diagnostics = resolved["_diagnostics"]
    foot_tolerance = float(resolved["safety"]["foot_height_tolerance"])
    foot_errors = (
        abs(float(diagnostics["left_foot_bottom_z"])),
        abs(float(diagnostics["right_foot_bottom_z"])),
    )
    if max(foot_errors) > foot_tolerance:
        raise RuntimeError(
            "seated pose does not place both feet near the floor: "
            f"left={diagnostics['left_foot_bottom_z']:.4f}m, "
            f"right={diagnostics['right_foot_bottom_z']:.4f}m, "
            f"tolerance={foot_tolerance:.4f}m"
        )

    state_machine_config = os.path.join(
        package_share,
        "config",
        "elf3_seated_state_machine.yaml",
    )
    base_z = float(resolved["robot"]["base_pose"]["position"][2])
    single_thread_math_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    simulation_node = Node(
        package="mujoco",
        executable="simulation",
        name="simulation_mujoco",
        output="screen",
        parameters=[
            {"simulation/model_file": generated_model},
        ],
        emulate_tty=True,
        arguments=[generated_model],
        additional_env=single_thread_math_env,
    )
    controller_node = Node(
        package="bxi_example_py_elf3",
        executable="bxi_example_py_elf3_seated",
        name="bxi_example_py_elf3_seated",
        output="screen",
        parameters=[
            {"/topic_prefix": "simulation/"},
            {"/state_machine_config": state_machine_config},
            {"/seated_environment_config": seated_config},
            {"/seated_mode": True},
            {"/support_mode": support_mode},
            {"/balance_controller": balance_controller},
            {"/workcell_enabled": workcell_enabled},
            {"/hand_payload_mass_kg": hand_payload_mass_kg},
            {"/cartesian_arm_kp_scale": arm_kp_scale},
            {"/cartesian_arm_kd_scale": arm_kd_scale},
            {"/arm_feedforward_enabled": arm_feedforward_enabled},
            {"/seated_dynamics_model": generated_dynamics_model},
            {"/lower_body_kp_scale": lower_body_kp_scale},
            {"/lower_body_kd_scale": lower_body_kd_scale},
            {"/seated_base_z": base_z},
            {"/load_motion_models": False},
            {"/hot_reload": False},
        ],
        emulate_tty=True,
        additional_env=single_thread_math_env,
    )
    tactile_estimator_node = None
    if tactile_enabled:
        tactile_estimator_node = Node(
            package="bxi_example_py_elf3",
            executable="elf3_tactile_contact_estimator",
            name="elf3_tactile_contact_estimator",
            output="screen",
            parameters=[{"seated_environment_config": seated_config}],
            emulate_tty=True,
            additional_env=single_thread_math_env,
        )
    shutdown_when_simulation_exits = RegisterEventHandler(
        OnProcessExit(
            target_action=simulation_node,
            on_exit=[
                LogInfo(
                    msg=(
                        "MuJoCo simulation exited; shutting down the seated "
                        "controller to prevent stale commands."
                    )
                ),
                EmitEvent(
                    event=Shutdown(
                        reason="MuJoCo simulation process exited",
                    )
                ),
            ],
        )
    )
    shutdown_when_controller_exits = RegisterEventHandler(
        OnProcessExit(
            target_action=controller_node,
            on_exit=[
                LogInfo(
                    msg=(
                        "Seated controller exited; shutting down MuJoCo to "
                        "prevent an uncontrolled simulation."
                    )
                ),
                EmitEvent(
                    event=Shutdown(
                        reason="seated controller process exited",
                    )
                ),
            ],
        )
    )

    actions = [
        LogInfo(
            msg=(
                f"ELF3 seated environment: support_mode={support_mode}, "
                f"balance_controller={balance_controller}, "
                f"workcell_enabled={workcell_enabled}, "
                f"hand_payload_mass_each={hand_payload_mass_kg:.2f}kg, "
                f"arm_gain_scale=({arm_kp_scale:.2f}, {arm_kd_scale:.2f}), "
                f"arm_feedforward={arm_feedforward_enabled}, "
                "lower_body_gain_scale="
                f"({lower_body_kp_scale:.2f}, {lower_body_kd_scale:.2f}), "
                f"base_z={base_z:.4f}m, model={generated_model}"
            )
        ),
        simulation_node,
        controller_node,
        shutdown_when_simulation_exits,
        shutdown_when_controller_exits,
    ]
    if tactile_estimator_node is not None:
        actions.insert(3, tactile_estimator_node)
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=tactile_estimator_node,
                    on_exit=[
                        EmitEvent(
                            event=Shutdown(
                                reason="tactile contact estimator exited"
                            )
                        )
                    ],
                )
            )
        )
    return actions


def generate_launch_description():
    package_share = str(get_package_share_path("bxi_example_py_elf3"))
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "support_mode",
                default_value="welded",
                description="Seated support mode: welded or contact",
            ),
            DeclareLaunchArgument(
                "balance_controller",
                default_value="none",
                description="Seated balance controller: none or tactile_qp",
            ),
            DeclareLaunchArgument(
                "workcell_enabled",
                default_value="auto",
                description=(
                    "Load table/buttons: auto disables them for tactile_qp "
                    "and keeps them for the welded/button demo"
                ),
            ),
            DeclareLaunchArgument(
                "hand_payload_mass_kg",
                default_value="0.0",
                description=(
                    "Optional mass attached to each hand for the seated "
                    "bimanual balance demonstration"
                ),
            ),
            DeclareLaunchArgument(
                "arm_kp_scale",
                default_value="2.0",
                description="Cartesian arm proportional-gain scale",
            ),
            DeclareLaunchArgument(
                "arm_kd_scale",
                default_value="1.2",
                description="Cartesian arm derivative-gain scale",
            ),
            DeclareLaunchArgument(
                "arm_feedforward_enabled",
                default_value="true",
                description=(
                    "Use MuJoCo inverse-dynamics feedforward for seated arms"
                ),
            ),
            DeclareLaunchArgument(
                "lower_body_kp_scale",
                default_value="1.0",
                description="Seated lower-body proportional-gain scale",
            ),
            DeclareLaunchArgument(
                "lower_body_kd_scale",
                default_value="1.0",
                description="Seated lower-body derivative-gain scale",
            ),
            DeclareLaunchArgument(
                "seated_config",
                default_value=os.path.join(
                    package_share,
                    "config",
                    "seated_environment.yaml",
                ),
                description="Seated environment YAML configuration",
            ),
            DeclareLaunchArgument(
                "base_model",
                default_value=os.path.join(
                    package_share,
                    "data",
                    "mujoco_simulation",
                    "elf3_hand.xml",
                ),
                description="Base ELF3 MuJoCo model",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
