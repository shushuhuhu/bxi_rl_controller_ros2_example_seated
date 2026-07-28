import ctypes
import os
import xml.etree.ElementTree as ET

import pytest

from bxi_example_py_elf3.seated.config import (
    ELF3_JOINT_NAMES,
    load_seated_config,
    ordered_joint_positions,
)
from bxi_example_py_elf3.seated.environment import (
    _body_transform_in_root,
    generate_seated_scene,
)


PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
BASE_MODEL = os.path.join(
    PACKAGE_ROOT,
    "data",
    "mujoco_simulation",
    "elf3_hand.xml",
)
CONFIG = os.path.join(PACKAGE_ROOT, "config", "seated_environment.yaml")
MUJOCO_LIBRARY = (
    "/opt/bxi/bxi_ros2_pkg/lib/mujoco/lib/libmujoco.so.3.5.0"
)


def test_seated_config_has_exact_controller_joint_order():
    config = load_seated_config(CONFIG)
    positions = ordered_joint_positions(config, ELF3_JOINT_NAMES)
    assert positions.shape == (29,)
    assert positions[3] == pytest.approx(-1.45)
    assert positions[6] == pytest.approx(1.8978683951)
    assert positions[7] == pytest.approx(-0.4478683951)
    assert positions[15:].tolist() == [0.0] * 14


@pytest.mark.parametrize(
    ("support_mode", "expect_weld"),
    (("welded", True), ("contact", False)),
)
def test_generated_scene_structure(tmp_path, support_mode, expect_weld):
    output = tmp_path / f"elf3_seated_{support_mode}.xml"
    resolved = generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        support_mode,
        str(output),
        ELF3_JOINT_NAMES,
    )
    root = ET.parse(output).getroot()

    assert root.get("model") == "elf3"
    assert root.find(".//body[@name='chair_anchor']") is not None
    assert root.find(".//geom[@name='chair_seat']") is not None
    assert root.find(".//geom[@name='chair_seat_collision']") is not None
    assert root.find(".//geom[@name='chair_backrest']") is not None
    assert root.find(".//geom[@name='pelvis_seat_collision']") is not None
    assert root.find(".//touch[@name='seated_seat_touch']") is not None
    assert root.find(".//geom[@name='chair_seat']").get("group") == "0"
    assert root.find(".//geom[@name='chair_seat']").get("contype") == "0"
    assert (
        root.find(".//geom[@name='chair_seat_collision']").get("contype")
        == "0"
    )
    assert (
        root.find(".//geom[@name='chair_seat_collision']").get("conaffinity")
        == "6"
    )
    assert root.find(".//geom[@name='pelvis_seat_collision']").get(
        "contype"
    ) == "2"
    assert root.find(".//geom[@name='pelvis_seat_collision']").get(
        "conaffinity"
    ) == "0"
    for side in ("left", "right"):
        guard = root.find(
            f".//geom[@name='seated_{side}_thigh_guard_collision']"
        )
        assert guard is not None
        assert guard.get("contype") == "4"
        assert guard.get("conaffinity") == "0"
    for position in ("front_left", "front_right", "back_left", "back_right"):
        leg = root.find(f".//geom[@name='chair_leg_{position}_collision']")
        assert leg is not None
        assert leg.get("contype") == "1"
        assert leg.get("conaffinity") == "1"
    assert len(root.findall("worldbody")) == len(
        ET.parse(BASE_MODEL).getroot().findall("worldbody")
    )

    workcell_anchor = root.find(".//body[@name='workcell_anchor']")
    assert workcell_anchor is not None
    tabletop = root.find(".//geom[@name='workcell_tabletop']")
    tabletop_collision = root.find(
        ".//geom[@name='workcell_tabletop_collision']"
    )
    assert tabletop is not None
    assert tabletop.get("group") == "0"
    assert tabletop.get("contype") == "0"
    assert tabletop_collision is not None
    assert tabletop_collision.get("group") == "3"
    assert tabletop_collision.get("contype") == "1"
    assert len(root.findall(".//geom[@name='workcell_table_leg_front_left']")) == 1
    assert len(root.findall(".//geom[@name='workcell_table_leg_front_right']")) == 1
    assert len(root.findall(".//geom[@name='workcell_table_leg_back_left']")) == 1
    assert len(root.findall(".//geom[@name='workcell_table_leg_back_right']")) == 1
    assert root.find(".//geom[@name='workcell_central_zone']") is not None
    assert (
        root.find(".//site[@name='workcell_central_zone_touch_site']")
        is not None
    )
    for side in ("left", "right"):
        button_joint = root.find(
            f".//joint[@name='workcell_{side}_button_joint']"
        )
        assert button_joint is not None
        assert button_joint.get("type") == "slide"
        assert [float(value) for value in button_joint.get("range").split()] == (
            pytest.approx([-0.012, 0.0])
        )
        assert (
            root.find(f".//geom[@name='workcell_{side}_button']")
            is not None
        )
        assert (
            root.find(
                f".//geom[@name='workcell_{side}_button_collision']"
            )
            is not None
        )
        assert (
            root.find(
                f".//touch[@name='workcell_{side}_button_touch']"
            )
            is not None
        )
        assert (
            root.find(
                f".//jointpos[@name='workcell_{side}_button_position']"
            )
            is not None
        )
    assert (
        root.find(".//touch[@name='workcell_central_zone_touch']")
        is not None
    )

    workcell = resolved["workcell"]
    table = workcell["table"]
    front_edge = float(table["center_x"]) - float(table["depth"]) / 2.0
    assert front_edge == pytest.approx(0.44)

    weld = root.find(".//weld[@name='seated_support_weld']")
    assert (weld is not None) is expect_weld
    lower_locks = root.findall(".//equality/joint")
    assert len(lower_locks) == (15 if expect_weld else 0)

    torso = root.find(".//body[@name='torso_link']")
    assert [float(value) for value in torso.get("pos").split()] == pytest.approx(
        [0.0, 0.0, 0.7495]
    )
    left_hip = root.find(".//joint[@name='l_hip_y_joint']")
    assert left_hip.get("ref") is None
    left_hip_body = root.find(".//body[@name='l_hip_y_link']")
    assert [float(value) for value in left_hip_body.get("quat").split()] != [
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    left_knee = root.find(".//joint[@name='l_knee_y_joint']")
    assert left_knee.get("ref") is None

    original_root = ET.parse(BASE_MODEL).getroot()
    config = load_seated_config(CONFIG)
    seated_positions = config["robot"]["seated_joint_positions"]
    zero_positions = {name: 0.0 for name in ELF3_JOINT_NAMES}
    for body_name in (
        "waist_z_link",
        "l_ankle_x_link",
        "r_ankle_x_link",
        "l_shoulder_y_link",
        "r_shoulder_y_link",
    ):
        original_transform = _body_transform_in_root(
            original_root,
            body_name,
            seated_positions,
        )
        baked_transform = _body_transform_in_root(
            root,
            body_name,
            zero_positions,
        )
        assert baked_transform[0] == pytest.approx(
            original_transform[0], abs=1e-8
        )
        assert baked_transform[1] == pytest.approx(
            original_transform[1], abs=1e-8
        )

    actuators = list(root.find("actuator"))
    assert len(actuators) == 29
    assert [item.get("name") for item in actuators] == list(ELF3_JOINT_NAMES)

    diagnostics = resolved["_diagnostics"]
    tolerance = float(resolved["safety"]["foot_height_tolerance"])
    assert abs(diagnostics["left_foot_bottom_z"]) <= tolerance
    assert abs(diagnostics["right_foot_bottom_z"]) <= tolerance
    assert diagnostics["left_foot_bottom_z"] == pytest.approx(0.0, abs=1e-4)
    assert diagnostics["right_foot_bottom_z"] == pytest.approx(0.0, abs=1e-4)
    assert diagnostics["pelvis_preload_m"] == pytest.approx(0.002)
    assert diagnostics["left_thigh_guard_bottom_z"] == pytest.approx(0.325)
    assert diagnostics["right_thigh_guard_bottom_z"] == pytest.approx(0.325)
    assert diagnostics["thigh_guard_clearance_m"] == pytest.approx(0.005)
    assert diagnostics["minimum_foot_chair_leg_clearance_m"] >= 0.0095
    assert resolved["robot"]["base_pose"]["position"][2] == pytest.approx(0.7495)


def test_runtime_workcell_override_removes_only_table_scene(tmp_path):
    output = tmp_path / "elf3_seated_tactile_no_workcell.xml"
    resolved = generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        "contact",
        str(output),
        ELF3_JOINT_NAMES,
        tactile_enabled=True,
        workcell_enabled=False,
    )
    root = ET.parse(output).getroot()

    assert resolved["workcell"]["enabled"] is False
    assert root.find(".//body[@name='workcell_anchor']") is None
    assert root.find(".//geom[@name='workcell_tabletop']") is None
    assert root.find(".//touch[@name='workcell_left_button_touch']") is None
    assert root.find(".//geom[@name='chair_seat']") is not None
    assert root.find(".//geom[@name='pelvis_seat_collision']") is not None
    assert root.find(".//plugin[@name='seated_tactile_seat_left']") is not None
    assert root.find(".//body[@name='target_preview_left_valid']") is not None


def test_unknown_support_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="support_mode"):
        generate_seated_scene(
            BASE_MODEL,
            CONFIG,
            "unsupported",
            str(tmp_path / "invalid.xml"),
            ELF3_JOINT_NAMES,
        )


def test_optional_hand_payloads_are_visible_non_colliding_masses(tmp_path):
    output = tmp_path / "elf3_seated_payload.xml"
    generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        "contact",
        str(output),
        ELF3_JOINT_NAMES,
        tactile_enabled=True,
        hand_payload_mass_kg=1.5,
    )
    root = ET.parse(output).getroot()
    for side in ("left", "right"):
        body = root.find(
            f".//body[@name='experiment_{side}_hand_payload']"
        )
        assert body is not None
        geom = body.find("geom")
        assert geom is not None
        assert float(geom.get("mass")) == pytest.approx(1.5)
        assert geom.get("contype") == "0"
        assert geom.get("conaffinity") == "0"


def test_tactile_scene_contains_hidden_non_physical_target_markers(tmp_path):
    output = tmp_path / "elf3_seated_target_preview.xml"
    generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        "contact",
        str(output),
        ELF3_JOINT_NAMES,
        tactile_enabled=True,
    )
    root = ET.parse(output).getroot()

    assert root.find(
        ".//extension/plugin[@plugin='MujocoTargetPreviewRosPlugin']"
    ) is not None
    plugin = root.find(
        ".//sensor/plugin[@plugin='MujocoTargetPreviewRosPlugin']"
    )
    assert plugin is not None
    topic = plugin.find("config[@key='topic_name']")
    assert topic is not None
    assert topic.get("value") == "/elf3/seated/target_preview"
    plugin_site = root.find(".//site[@name='target_preview_plugin_site']")
    assert plugin_site is not None
    assert plugin_site.get("pos") == "0 0 0"

    for side in ("left", "right"):
        for state in ("valid", "invalid", "executing"):
            body = root.find(
                f".//body[@name='target_preview_{side}_{state}']"
            )
            assert body is not None
            assert body.get("mocap") == "true"
            geoms = body.findall("geom")
            assert len(geoms) == 4
            for geom in geoms:
                assert geom.get("contype") == "0"
                assert geom.get("conaffinity") == "0"
                assert float(geom.get("density")) == 0.0
                assert float(geom.get("rgba").split()[3]) == 0.0


@pytest.mark.skipif(
    not os.path.exists(MUJOCO_LIBRARY),
    reason="BXI MuJoCo runtime is not installed",
)
@pytest.mark.parametrize("support_mode", ("welded", "contact"))
def test_qpos0_steps_without_numerical_instability(tmp_path, support_mode):
    output = tmp_path / f"elf3_seated_{support_mode}.xml"
    generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        support_mode,
        str(output),
        ELF3_JOINT_NAMES,
    )

    lib = ctypes.CDLL(MUJOCO_LIBRARY)
    lib.mj_loadXML.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.mj_loadXML.restype = ctypes.c_void_p
    lib.mj_makeData.argtypes = [ctypes.c_void_p]
    lib.mj_makeData.restype = ctypes.c_void_p
    lib.mj_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mj_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mj_deleteData.argtypes = [ctypes.c_void_p]
    lib.mj_deleteModel.argtypes = [ctypes.c_void_p]

    warnings = []
    warning_callback_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)

    @warning_callback_type
    def warning_callback(message):
        warnings.append(message.decode("utf-8", errors="replace"))

    warning_pointer = ctypes.c_void_p.in_dll(lib, "mju_user_warning")
    previous_warning_pointer = warning_pointer.value
    warning_pointer.value = ctypes.cast(
        warning_callback, ctypes.c_void_p
    ).value

    error = ctypes.create_string_buffer(1024)
    model = lib.mj_loadXML(
        os.fsencode(output),
        None,
        error,
        len(error),
    )
    assert model, error.value.decode("utf-8", errors="replace")
    data = lib.mj_makeData(model)
    assert data
    try:
        lib.mj_forward(model, data)
        for _ in range(1000):
            lib.mj_step(model, data)
    finally:
        lib.mj_deleteData(data)
        lib.mj_deleteModel(model)
        warning_pointer.value = previous_warning_pointer

    numerical_warnings = [
        warning
        for warning in warnings
        if any(
            marker in warning.lower()
            for marker in ("nan", "inf", "huge value", "unstable")
        )
    ]
    assert not numerical_warnings


@pytest.mark.skipif(
    not os.path.exists(MUJOCO_LIBRARY),
    reason="BXI MuJoCo runtime is not installed",
)
def test_zero_torque_legs_cannot_pass_through_chair(tmp_path):
    output = tmp_path / "elf3_seated_contact_zero_torque.xml"
    generate_seated_scene(
        BASE_MODEL,
        CONFIG,
        "contact",
        str(output),
        ELF3_JOINT_NAMES,
    )
    tree = ET.parse(output)
    root = tree.getroot()
    actuator = root.find("actuator")
    assert actuator is not None
    root.remove(actuator)
    tree.write(output, encoding="utf-8", xml_declaration=True)

    lib = ctypes.CDLL(MUJOCO_LIBRARY)
    if not hasattr(lib, "mj_geomDistance"):
        pytest.skip("MuJoCo runtime does not export mj_geomDistance")
    lib.mj_loadXML.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.mj_loadXML.restype = ctypes.c_void_p
    lib.mj_makeData.argtypes = [ctypes.c_void_p]
    lib.mj_makeData.restype = ctypes.c_void_p
    lib.mj_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mj_name2id.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.mj_name2id.restype = ctypes.c_int
    lib.mj_geomDistance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mj_geomDistance.restype = ctypes.c_double
    lib.mj_deleteData.argtypes = [ctypes.c_void_p]
    lib.mj_deleteModel.argtypes = [ctypes.c_void_p]

    error = ctypes.create_string_buffer(1024)
    model = lib.mj_loadXML(os.fsencode(output), None, error, len(error))
    assert model, error.value.decode("utf-8", errors="replace")
    data = lib.mj_makeData(model)
    assert data

    # mjOBJ_GEOM is 5 in MuJoCo's public mjtObj enum.
    geom_object_type = 5

    def geom_id(name):
        identifier = lib.mj_name2id(
            model, geom_object_type, name.encode("utf-8")
        )
        assert identifier >= 0, name
        return identifier

    seat = geom_id("chair_seat_collision")
    guard_pairs = [
        (geom_id(f"seated_{side}_thigh_guard_collision"), seat)
        for side in ("left", "right")
    ]
    robot_geoms = [
        geom.get("name")
        for geom in root.findall(".//geom")
        if geom.get("name")
        and (
            geom.get("class") in ("collision", "foot_capsule")
            or "thigh_guard_collision" in geom.get("name")
        )
    ]
    barrier_names = [
        "chair_backrest_collision",
        *[
            f"chair_leg_{position}_collision"
            for position in (
                "front_left",
                "front_right",
                "back_left",
                "back_right",
            )
        ],
    ]
    barrier_pairs = [
        (
            geom_id(robot_name),
            geom_id(chair_name),
            robot_name,
            chair_name,
        )
        for robot_name in robot_geoms
        for chair_name in barrier_names
    ]
    fromto = (ctypes.c_double * 6)()
    minimum_guard_distance = float("inf")
    minimum_barrier_distance = float("inf")
    minimum_barrier_pair = ("", "")
    try:
        # The actuator section was removed: this is true passive, zero-torque
        # dynamics.  Sample the full fall, not only its final configuration.
        for step in range(3000):
            lib.mj_step(model, data)
            if step % 5:
                continue
            minimum_guard_distance = min(
                minimum_guard_distance,
                *[
                    lib.mj_geomDistance(
                        model, data, first, second, 1.0, fromto
                    )
                    for first, second in guard_pairs
                ],
            )
            for first, second, robot_name, chair_name in barrier_pairs:
                distance = lib.mj_geomDistance(
                    model, data, first, second, 1.0, fromto
                )
                if distance < minimum_barrier_distance:
                    minimum_barrier_distance = distance
                    minimum_barrier_pair = (robot_name, chair_name)
    finally:
        lib.mj_deleteData(data)
        lib.mj_deleteModel(model)

    # Millimetric soft-contact penetration is normal.  Crossing through a
    # 10 mm guard or a solid chair part is not.
    assert minimum_guard_distance >= -0.005
    assert minimum_barrier_distance >= -0.0075, (
        minimum_barrier_distance,
        minimum_barrier_pair,
    )
