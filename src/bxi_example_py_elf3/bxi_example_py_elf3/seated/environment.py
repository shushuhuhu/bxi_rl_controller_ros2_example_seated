"""MuJoCo scene generation for the configured seated ELF3 environment."""

from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET
from typing import Iterable, Mapping, Sequence, Tuple

import numpy as np
from bxi_example_py_elf3.seated.config import (
    ELF3_JOINT_NAMES,
    SUPPORTED_MODES,
    load_seated_config,
    ordered_joint_positions,
)


def resolve_seated_config(
    config: Mapping,
    model_root: ET.Element,
    joint_names: Sequence[str],
) -> dict:
    resolved = copy.deepcopy(dict(config))
    joint_values = ordered_joint_positions(resolved, joint_names)
    joints = dict(zip(joint_names, joint_values.tolist()))
    _validate_joint_limits(resolved, model_root, joints)

    base_pose = resolved["robot"]["base_pose"]
    position = _vector(base_pose.get("position"), 3, "robot.base_pose.position")
    orientation = _vector(
        base_pose.get("orientation_xyzw"),
        4,
        "robot.base_pose.orientation_xyzw",
    )
    if np.linalg.norm(orientation) < 1e-9:
        raise ValueError("robot.base_pose.orientation_xyzw must be a quaternion")
    orientation /= np.linalg.norm(orientation)

    if bool(base_pose.get("auto_calibrate_height", True)):
        position[2] = _calibrated_base_height(resolved, model_root, joints)

    base_pose["position"] = position.tolist()
    base_pose["orientation_xyzw"] = orientation.tolist()
    resolved["_diagnostics"] = _contact_height_diagnostics(
        resolved,
        model_root,
        joints,
        position[2],
    )
    return resolved


def generate_seated_scene(
    base_model_path: str,
    config_path: str,
    support_mode: str,
    output_path: str,
    joint_names: Sequence[str],
    tactile_enabled: bool = False,
    workcell_enabled: bool | None = None,
    hand_payload_mass_kg: float = 0.0,
) -> dict:
    if support_mode not in SUPPORTED_MODES:
        raise ValueError(
            f"unsupported support_mode '{support_mode}', expected one of {SUPPORTED_MODES}"
        )

    tree = ET.parse(base_model_path)
    root = tree.getroot()
    config = load_seated_config(config_path)
    resolved = resolve_seated_config(config, root, joint_names)
    resolved["_runtime_tactile_enabled"] = bool(tactile_enabled)
    payload_mass = float(hand_payload_mass_kg)
    if not math.isfinite(payload_mass) or not 0.0 <= payload_mass <= 5.0:
        raise ValueError("hand payload mass must be between 0 and 5 kg")
    resolved["_runtime_hand_payload_mass_kg"] = payload_mass
    if workcell_enabled is not None:
        resolved["workcell"]["enabled"] = bool(workcell_enabled)

    # Keep the model name because the vendor reset services validate frame_id=elf3.
    root.set("model", "elf3")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set(
        "meshdir",
        os.path.abspath(os.path.join(os.path.dirname(base_model_path), "meshes")),
    )

    _bake_initial_seated_pose(root, resolved)
    _add_robot_contact_geometry(root, resolved)
    _add_hand_payloads(root, resolved)
    _add_chair(root, resolved)
    _add_workcell(root, resolved)
    _add_target_preview(root, resolved)
    _add_touch_sensors(root, resolved)
    if support_mode == "welded":
        _add_weld(root, resolved)
    _validate_initial_contact_geometry(resolved)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return resolved


def _add_hand_payloads(root: ET.Element, config: Mapping) -> None:
    """Attach equal visible, non-colliding experiment payloads to both hands."""

    mass = float(config.get("_runtime_hand_payload_mass_kg", 0.0))
    if mass <= 0.0:
        return
    payload = config["experiment"].get("hand_payload", {})
    position = _vector(
        payload.get("local_position", [0.14, 0.0, 0.0]),
        3,
        "experiment.hand_payload.local_position",
    )
    dimensions = _positive_vector(
        payload.get("dimensions", [0.08, 0.06, 0.10]),
        3,
        "experiment.hand_payload.dimensions",
    )
    colors = payload.get("colors", {})
    for side in ("left", "right"):
        parent = _named_body(root, f"{side[0]}_wrist_z_link")
        child = ET.SubElement(
            parent,
            "body",
            {
                "name": f"experiment_{side}_hand_payload",
                "pos": _fmt(position),
            },
        )
        rgba = _fmt(
            _vector(
                colors.get(
                    side,
                    [0.95, 0.45, 0.05, 1.0]
                    if side == "left"
                    else [0.65, 0.20, 0.95, 1.0],
                ),
                4,
                f"experiment.hand_payload.colors.{side}",
            )
        )
        ET.SubElement(
            child,
            "geom",
            {
                "name": f"experiment_{side}_hand_payload_geom",
                "type": "box",
                "size": _fmt(0.5 * dimensions),
                "mass": _fmt((mass,)),
                "contype": "0",
                "conaffinity": "0",
                "rgba": rgba,
                "group": "0",
            },
        )


def _bake_initial_seated_pose(root: ET.Element, config: Mapping) -> None:
    """Make MuJoCo qpos0 a seated pose instead of teleporting after startup."""

    torso = _named_body(root, "torso_link")
    base_pose = config["robot"]["base_pose"]
    position = _vector(base_pose["position"], 3, "robot.base_pose.position")
    xyzw = _vector(
        base_pose["orientation_xyzw"],
        4,
        "robot.base_pose.orientation_xyzw",
    )
    torso.set("pos", _fmt(position))
    torso.set("quat", _fmt((xyzw[3], xyzw[0], xyzw[1], xyzw[2])))

    seated_positions = config["robot"]["seated_joint_positions"]
    for joint_name in ELF3_JOINT_NAMES[:15]:
        joint = None
        body = None
        for candidate_body in root.iter("body"):
            for candidate_joint in candidate_body.findall("joint"):
                if candidate_joint.get("name") == joint_name:
                    joint = candidate_joint
                    body = candidate_body
                    break
            if joint is not None:
                break
        if joint is None or body is None:
            raise ValueError(f"MuJoCo joint not found: {joint_name}")

        reference = float(seated_positions[joint_name])
        body_position = _optional_vector(body.get("pos"), 3)
        body_rotation = _element_rotation(body)
        joint_position = _optional_vector(joint.get("pos"), 3)
        joint_axis = _optional_vector(
            joint.get("axis"),
            3,
            default=(0.0, 0.0, 1.0),
        )
        reference_rotation = _axis_angle(joint_axis, reference)

        baked_position = body_position + body_rotation @ (
            joint_position - reference_rotation @ joint_position
        )
        baked_rotation = body_rotation @ reference_rotation
        body.set("pos", _fmt(baked_position))
        body.set("quat", _fmt(_matrix_to_quaternion(baked_rotation)))
        body.attrib.pop("euler", None)

        range_text = joint.get("range")
        if range_text:
            low, high = (float(item) for item in range_text.split())
            joint.set("range", _fmt((low - reference, high - reference)))


def _add_robot_contact_geometry(root: ET.Element, config: Mapping) -> None:
    pelvis = config["pelvis_contact"]
    pelvis_body = _named_body(root, pelvis["body"])
    pelvis_position = _vector(
        pelvis["position"], 3, "pelvis_contact.position"
    )
    pelvis_size = _positive_vector(pelvis["size"], 3, "pelvis_contact.size")
    ET.SubElement(
        pelvis_body,
        "geom",
        {
            "name": "pelvis_seat_collision",
            "class": "collision",
            "type": "box",
            "pos": _fmt(pelvis_position),
            "size": _fmt(pelvis_size),
            # Dedicated bit 2: collide with the chair seat but not the
            # adjacent waist/hip collision capsules.
            "contype": "2",
            "conaffinity": "0",
            "condim": "4",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.2 0.6 0.2 0.25",
        },
    )

    thigh_config = config["thigh_contacts"]
    thigh_clearance = float(thigh_config["clearance"])
    thigh_fraction = float(thigh_config["center_fraction"])
    thigh_size = _positive_vector(
        thigh_config["half_size"], 3, "thigh_contacts.half_size"
    )
    if thigh_clearance < 0.0:
        raise ValueError("thigh_contacts.clearance must be non-negative")
    if not 0.0 < thigh_fraction < 1.0:
        raise ValueError("thigh_contacts.center_fraction must be within (0, 1)")
    seat_top = (
        float(config["chair"]["seat_height"])
        + 0.5 * float(config["chair"]["seat_thickness"])
    )
    base_pose = config["robot"]["base_pose"]
    base_position = _vector(
        base_pose["position"], 3, "robot.base_pose.position"
    )
    base_rotation = _xyzw_to_rotation_matrix(
        _vector(
            base_pose["orientation_xyzw"],
            4,
            "robot.base_pose.orientation_xyzw",
        )
    )
    thigh_bottoms = {}
    for side in ("left", "right"):
        side_config = thigh_config[side]
        body_name = str(side_config["body"])
        knee_body_name = str(side_config["knee_body"])
        body = _named_body(root, body_name)
        relative_body_position, relative_body_rotation = _body_transform_in_root(
            root, body_name, {}
        )
        relative_knee_position, _ = _body_transform_in_root(
            root, knee_body_name, {}
        )
        body_position = (
            base_position + base_rotation @ relative_body_position
        )
        body_rotation = base_rotation @ relative_body_rotation
        knee_position = (
            base_position + base_rotation @ relative_knee_position
        )
        horizontal = knee_position - body_position
        horizontal[2] = 0.0
        horizontal_norm = float(np.linalg.norm(horizontal))
        if horizontal_norm <= 1e-6:
            raise ValueError(f"{side} thigh has no horizontal seated extent")
        axis_x = horizontal / horizontal_norm
        axis_z = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        axis_y = np.cross(axis_z, axis_x)
        axis_y /= np.linalg.norm(axis_y)
        desired_rotation = np.column_stack((axis_x, axis_y, axis_z))
        desired_position = (
            body_position + thigh_fraction * (knee_position - body_position)
        )
        desired_position[2] = seat_top + thigh_clearance + thigh_size[2]
        local_position = body_rotation.T @ (desired_position - body_position)
        local_rotation = body_rotation.T @ desired_rotation
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"seated_{side}_thigh_guard_collision",
                "class": "collision",
                "type": "box",
                "pos": _fmt(local_position),
                "quat": _fmt(_matrix_to_quaternion(local_rotation)),
                "size": _fmt(thigh_size),
                # Dedicated bit 4.  The seat accepts it, while the two guards
                # cannot collide with each other or ordinary robot capsules.
                "contype": "4",
                "conaffinity": "0",
                "condim": "4",
                "friction": "1.0 0.005 0.0001",
                "rgba": "0.15 0.75 0.30 0.22",
            },
        )
        thigh_bottoms[side] = float(desired_position[2] - thigh_size[2])
    config["_diagnostics"]["left_thigh_guard_bottom_z"] = thigh_bottoms["left"]
    config["_diagnostics"]["right_thigh_guard_bottom_z"] = thigh_bottoms["right"]
    config["_diagnostics"]["thigh_guard_clearance_m"] = thigh_clearance
    ET.SubElement(
        pelvis_body,
        "site",
        {
            "name": "seated_pelvis_touch_site",
            "type": "box",
            "pos": _fmt(pelvis_position),
            "size": _fmt(pelvis_size),
            "rgba": "0.9 0.2 0.2 0.08",
            "group": "4",
        },
    )

    for side in ("left", "right"):
        foot = config["foot_contacts"][side]
        body = _named_body(root, foot["body"])
        position = _vector(foot["position"], 3, f"foot_contacts.{side}.position")
        size = _positive_vector(foot["size"], 3, f"foot_contacts.{side}.size")
        ET.SubElement(
            body,
            "site",
            {
                "name": f"seated_{side}_foot_touch_site",
                "type": "box",
                "pos": _fmt(position),
                "size": _fmt(size),
                "rgba": "0.2 0.4 0.9 0.08",
                "group": "4",
            },
        )
    if not bool(config.get("_runtime_tactile_enabled", False)):
        return
    patches = config["tactile"].get("patches")
    if not isinstance(patches, Mapping):
        raise ValueError("tactile.patches must be a mapping")
    expected = ("seat_left", "seat_right", "left_foot", "right_foot")
    if tuple(patches) != expected:
        raise ValueError(
            "tactile patches must be ordered as " + ", ".join(expected)
        )
    for patch_name, patch in patches.items():
        if not isinstance(patch, Mapping):
            raise ValueError(f"tactile.patches.{patch_name} must be a mapping")
        body = _named_body(root, str(patch["body"]))
        position = _vector(
            patch["site_position"],
            3,
            f"tactile.patches.{patch_name}.site_position",
        )
        ET.SubElement(
            body,
            "site",
            {
                "name": f"seated_tactile_{patch_name}_site",
                "type": "sphere",
                "pos": _fmt(position),
                "size": "0.004",
                "rgba": "0.95 0.75 0.10 0.35",
                "group": "4",
            },
        )
        _add_tactile_patch_visualization(
            body,
            patch_name,
            position,
            patch,
            config["tactile"],
        )


def _add_tactile_patch_visualization(
    body: ET.Element,
    patch_name: str,
    site_position: np.ndarray,
    patch: Mapping,
    tactile_config: Mapping,
) -> None:
    """Draw every taxel and its array boundary without adding collisions."""

    visualization = tactile_config.get("visualization", {})
    if not bool(visualization.get("enabled", True)):
        return
    sensor_nums = np.asarray(patch["sensor_nums"], dtype=np.int64)
    if sensor_nums.shape != (2,) or np.any(sensor_nums <= 0):
        raise ValueError(
            f"tactile.patches.{patch_name}.sensor_nums must contain "
            "two positive integers"
        )
    interval = float(patch["sensor_interval"])
    half_size = float(visualization.get("cell_half_size", 0.006))
    half_thickness = float(
        visualization.get("cell_half_thickness", 0.0015)
    )
    normal_offset = float(visualization.get("normal_offset", 0.004))
    border_width = float(visualization.get("border_width", 0.002))
    if min(interval, half_size, half_thickness, border_width) <= 0.0:
        raise ValueError("tactile visualization dimensions must be positive")
    colors = visualization.get("colors", {})
    if patch_name not in colors:
        raise ValueError(f"missing tactile visualization color: {patch_name}")
    rgba = _fmt(_vector(colors[patch_name], 4, f"tactile color {patch_name}"))
    count_x, count_y = (int(item) for item in sensor_nums)
    common = {
        "type": "box",
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "rgba": rgba,
        "group": "0",
    }
    for x_index in range(count_x):
        for y_index in range(count_y):
            offset = np.asarray(
                [
                    (x_index - 0.5 * (count_x - 1)) * interval,
                    (y_index - 0.5 * (count_y - 1)) * interval,
                    normal_offset,
                ],
                dtype=np.float64,
            )
            ET.SubElement(
                body,
                "geom",
                {
                    **common,
                    "name": (
                        f"tactile_visual_{patch_name}_"
                        f"{x_index}_{y_index}"
                    ),
                    "pos": _fmt(site_position + offset),
                    "size": _fmt(
                        (half_size, half_size, half_thickness)
                    ),
                },
            )

    half_x = 0.5 * count_x * interval
    half_y = 0.5 * count_y * interval
    border_z = float(site_position[2] + normal_offset + half_thickness)
    for suffix, offset_x, offset_y, size_x, size_y in (
        ("x_negative", -half_x, 0.0, border_width, half_y),
        ("x_positive", half_x, 0.0, border_width, half_y),
        ("y_negative", 0.0, -half_y, half_x, border_width),
        ("y_positive", 0.0, half_y, half_x, border_width),
    ):
        ET.SubElement(
            body,
            "geom",
            {
                **common,
                "name": f"tactile_border_{patch_name}_{suffix}",
                "pos": _fmt(
                    (
                        float(site_position[0] + offset_x),
                        float(site_position[1] + offset_y),
                        border_z,
                    )
                ),
                "size": _fmt(
                    (size_x, size_y, 0.5 * half_thickness)
                ),
            },
        )

def _add_chair(root: ET.Element, config: Mapping) -> None:
    chair = config["chair"]
    seat_x = float(chair["seat_center_x"])
    seat_z = float(chair["seat_height"])
    width = float(chair["seat_width"])
    depth = float(chair["seat_depth"])
    thickness = float(chair["seat_thickness"])
    back_height = float(chair["backrest_height"])
    back_thickness = float(chair["backrest_thickness"])
    back_tilt = math.radians(float(chair["backrest_tilt_deg"]))
    leg_width = float(chair["leg_width"])
    rgba = _fmt(_vector(chair["rgba"], 4, "chair.rgba"))
    friction = _fmt(
        _positive_vector(chair["seat_friction"], 3, "chair.seat_friction")
    )

    for name, value in (
        ("seat_height", seat_z),
        ("seat_width", width),
        ("seat_depth", depth),
        ("seat_thickness", thickness),
        ("backrest_height", back_height),
        ("backrest_thickness", back_thickness),
        ("leg_width", leg_width),
    ):
        if value <= 0.0:
            raise ValueError(f"chair.{name} must be positive")

    chair_world = root.find("worldbody")
    if chair_world is None:
        chair_world = ET.SubElement(root, "worldbody")
    anchor = ET.SubElement(chair_world, "body", {"name": "chair_anchor"})
    visual_common = {
        "type": "box",
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "rgba": rgba,
        "group": "0",
    }
    collision_common = {
        "type": "box",
        "contype": "1",
        "conaffinity": "1",
        "condim": "4",
        "friction": friction,
        "rgba": "0 0 0 0",
        "group": "3",
    }
    chair_parts = [
        (
            "seat",
            (seat_x, 0.0, seat_z),
            (depth / 2.0, width / 2.0, thickness / 2.0),
            None,
        )
    ]

    seat_top = seat_z + thickness / 2.0
    back_x = seat_x - depth / 2.0 - back_thickness / 2.0
    chair_parts.append(
        (
            "backrest",
            (back_x, 0.0, seat_top + back_height / 2.0),
            (back_thickness / 2.0, width / 2.0, back_height / 2.0),
            (0.0, -back_tilt, 0.0),
        )
    )

    leg_height = seat_z - thickness / 2.0
    leg_center_z = leg_height / 2.0
    # Put the legs flush with the outer seat perimeter.  The previous formula
    # subtracted a full leg width, moving the front legs unnecessarily close
    # to the robot's feet.
    leg_x_offset = depth / 2.0 - leg_width / 2.0
    leg_y_offset = width / 2.0 - leg_width / 2.0
    for x_name, x_sign in (("back", -1.0), ("front", 1.0)):
        for y_name, y_sign in (("right", -1.0), ("left", 1.0)):
            chair_parts.append(
                (
                    f"leg_{x_name}_{y_name}",
                    (
                        seat_x + x_sign * leg_x_offset,
                        y_sign * leg_y_offset,
                        leg_center_z,
                    ),
                    (leg_width / 2.0, leg_width / 2.0, leg_height / 2.0),
                    None,
                )
            )

    for part_name, position, size, euler in chair_parts:
        visual_attributes = {
            **visual_common,
            "name": f"chair_{part_name}",
            "pos": _fmt(position),
            "size": _fmt(size),
        }
        collision_attributes = {
            **collision_common,
            "name": f"chair_{part_name}_collision",
            "pos": _fmt(position),
            "size": _fmt(size),
        }
        if part_name == "seat":
            # One-way mask: accept the pelvis pad (bit 2) and the initially
            # clear thigh safety guards (bit 4).  The stock waist/thigh
            # capsules remain excluded because they overlap a seated chair.
            collision_attributes["contype"] = "0"
            collision_attributes["conaffinity"] = "6"
        if euler is not None:
            visual_attributes["euler"] = _fmt(euler)
            collision_attributes["euler"] = _fmt(euler)
        ET.SubElement(anchor, "geom", visual_attributes)
        ET.SubElement(anchor, "geom", collision_attributes)

    foot_boxes = []
    base_pose = config["robot"]["base_pose"]
    base_position = _vector(
        base_pose["position"], 3, "robot.base_pose.position"
    )
    base_rotation = _xyzw_to_rotation_matrix(
        _vector(
            base_pose["orientation_xyzw"],
            4,
            "robot.base_pose.orientation_xyzw",
        )
    )
    for side in ("left", "right"):
        foot = config["foot_contacts"][side]
        relative_body_position, relative_body_rotation = _body_transform_in_root(
            root, str(foot["body"]), {}
        )
        body_position = (
            base_position + base_rotation @ relative_body_position
        )
        body_rotation = base_rotation @ relative_body_rotation
        local_position = _vector(
            foot["position"], 3, f"foot_contacts.{side}.position"
        )
        half_size = _positive_vector(
            foot["size"], 3, f"foot_contacts.{side}.size"
        )
        center = body_position + body_rotation @ local_position
        world_half_size = np.abs(body_rotation) @ half_size
        foot_boxes.append((center - world_half_size, center + world_half_size))
    minimum_leg_clearance = float("inf")
    for part_name, position, size, _ in chair_parts:
        if not part_name.startswith("leg_"):
            continue
        leg_min = np.asarray(position) - np.asarray(size)
        leg_max = np.asarray(position) + np.asarray(size)
        for foot_min, foot_max in foot_boxes:
            separation = np.maximum(
                np.maximum(leg_min - foot_max, foot_min - leg_max), 0.0
            )
            minimum_leg_clearance = min(
                minimum_leg_clearance, float(np.linalg.norm(separation))
            )
    config["_diagnostics"]["minimum_foot_chair_leg_clearance_m"] = (
        minimum_leg_clearance
    )


def _validate_initial_contact_geometry(config: Mapping) -> None:
    """Reject seated scenes whose analytically known support clearances are unsafe."""

    diagnostics = config["_diagnostics"]
    seat_top = (
        float(config["chair"]["seat_height"])
        + 0.5 * float(config["chair"]["seat_thickness"])
    )
    pelvis_preload = -float(config["pelvis_contact"]["initial_clearance"])
    diagnostics["pelvis_preload_m"] = pelvis_preload
    if not 0.0 <= pelvis_preload <= 0.005:
        raise ValueError(
            "pelvis initial preload must be within [0, 5] mm; "
            f"got {pelvis_preload:.6f} m"
        )

    for side in ("left", "right"):
        foot_bottom = float(diagnostics[f"{side}_foot_bottom_z"])
        if not -0.002 <= foot_bottom <= 0.010:
            raise ValueError(
                f"{side} foot bottom must start within [-2, 10] mm of the "
                f"floor; got {foot_bottom:.6f} m"
            )
        thigh_bottom = float(
            diagnostics[f"{side}_thigh_guard_bottom_z"]
        )
        clearance = thigh_bottom - seat_top
        if not 0.0045 <= clearance <= 0.0055:
            raise ValueError(
                f"{side} thigh guard must start 5 mm above the seat; "
                f"got {clearance:.6f} m"
            )

    leg_clearance = float(
        diagnostics["minimum_foot_chair_leg_clearance_m"]
    )
    if leg_clearance < 0.0095:
        raise ValueError(
            "initial foot/chair-leg clearance must be at least about 10 mm; "
            f"got {leg_clearance:.6f} m"
        )


def _add_workcell(root: ET.Element, config: Mapping) -> None:
    workcell = config["workcell"]
    if not bool(workcell.get("enabled", True)):
        return

    table = workcell["table"]
    center_x = float(table["center_x"])
    surface_z = float(table["surface_height"])
    width = float(table["width"])
    depth = float(table["depth"])
    thickness = float(table["thickness"])
    leg_width = float(table["leg_width"])
    table_friction = _fmt(
        _positive_vector(table["friction"], 3, "workcell.table.friction")
    )
    table_rgba = _fmt(_vector(table["rgba"], 4, "workcell.table.rgba"))
    for name, value in (
        ("surface_height", surface_z),
        ("width", width),
        ("depth", depth),
        ("thickness", thickness),
        ("leg_width", leg_width),
    ):
        if value <= 0.0:
            raise ValueError(f"workcell.table.{name} must be positive")
    if surface_z <= thickness:
        raise ValueError("workcell table surface must be above its thickness")

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    anchor = ET.SubElement(worldbody, "body", {"name": "workcell_anchor"})

    def add_static_box(
        name: str,
        position: Sequence[float],
        size: Sequence[float],
        rgba: str = table_rgba,
        friction: str = table_friction,
    ) -> None:
        ET.SubElement(
            anchor,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": _fmt(position),
                "size": _fmt(size),
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "rgba": rgba,
                "group": "0",
            },
        )
        ET.SubElement(
            anchor,
            "geom",
            {
                "name": f"{name}_collision",
                "type": "box",
                "pos": _fmt(position),
                "size": _fmt(size),
                "contype": "1",
                "conaffinity": "1",
                "condim": "4",
                "friction": friction,
                "rgba": "0 0 0 0",
                "group": "3",
            },
        )

    tabletop_center_z = surface_z - thickness / 2.0
    add_static_box(
        "workcell_tabletop",
        (center_x, 0.0, tabletop_center_z),
        (depth / 2.0, width / 2.0, thickness / 2.0),
    )

    leg_height = surface_z - thickness
    leg_center_z = leg_height / 2.0
    leg_x_offset = depth / 2.0 - leg_width
    leg_y_offset = width / 2.0 - leg_width
    for x_name, x_sign in (("front", -1.0), ("back", 1.0)):
        for y_name, y_sign in (("right", -1.0), ("left", 1.0)):
            add_static_box(
                f"workcell_table_leg_{x_name}_{y_name}",
                (
                    center_x + x_sign * leg_x_offset,
                    y_sign * leg_y_offset,
                    leg_center_z,
                ),
                (leg_width / 2.0, leg_width / 2.0, leg_height / 2.0),
            )

    zone = workcell["central_zone"]
    zone_xy = _vector(
        zone["center_xy"], 2, "workcell.central_zone.center_xy"
    )
    zone_size = _positive_vector(
        zone["size_xy"], 2, "workcell.central_zone.size_xy"
    )
    marker_thickness = float(zone["marker_thickness"])
    touch_height = float(zone["touch_height"])
    if marker_thickness <= 0.0 or touch_height <= 0.0:
        raise ValueError("workcell central-zone heights must be positive")
    ET.SubElement(
        anchor,
        "geom",
        {
            "name": "workcell_central_zone",
            "type": "box",
            "pos": _fmt(
                (zone_xy[0], zone_xy[1], surface_z + marker_thickness / 2.0)
            ),
            "size": _fmt(
                (zone_size[0] / 2.0, zone_size[1] / 2.0, marker_thickness / 2.0)
            ),
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "rgba": _fmt(
                _vector(zone["rgba"], 4, "workcell.central_zone.rgba")
            ),
            "group": "0",
        },
    )
    ET.SubElement(
        anchor,
        "site",
        {
            "name": "workcell_central_zone_touch_site",
            "type": "box",
            "pos": _fmt(
                (zone_xy[0], zone_xy[1], surface_z + touch_height / 2.0)
            ),
            "size": _fmt(
                (zone_size[0] / 2.0, zone_size[1] / 2.0, touch_height / 2.0)
            ),
            "rgba": "0.15 0.65 0.30 0.08",
            "group": "4",
        },
    )

    buttons = workcell["buttons"]
    travel = float(buttons["travel"])
    press_threshold = float(buttons["press_threshold"])
    stiffness = float(buttons["stiffness"])
    damping = float(buttons["damping"])
    density = float(buttons["density"])
    cap_radius = float(buttons["cap_radius"])
    cap_half_height = float(buttons["cap_half_height"])
    base_radius = float(buttons["base_radius"])
    base_height = float(buttons["base_height"])
    for name, value in (
        ("travel", travel),
        ("press_threshold", press_threshold),
        ("stiffness", stiffness),
        ("damping", damping),
        ("density", density),
        ("cap_radius", cap_radius),
        ("cap_half_height", cap_half_height),
        ("base_radius", base_radius),
        ("base_height", base_height),
    ):
        if value <= 0.0:
            raise ValueError(f"workcell.buttons.{name} must be positive")
    if press_threshold > travel:
        raise ValueError("workcell button press threshold exceeds its travel")

    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    base_rgba = _fmt(
        _vector(buttons["base_rgba"], 4, "workcell.buttons.base_rgba")
    )
    for side in ("left", "right"):
        button = buttons[side]
        xy = _vector(
            button["position_xy"], 2, f"workcell.buttons.{side}.position_xy"
        )
        cap_rgba = _fmt(
            _vector(button["rgba"], 4, f"workcell.buttons.{side}.rgba")
        )
        base_center_z = surface_z + base_height / 2.0
        for suffix, collision in (("", False), ("_collision", True)):
            ET.SubElement(
                anchor,
                "geom",
                {
                    "name": f"workcell_{side}_button_base{suffix}",
                    "type": "cylinder",
                    "pos": _fmt((xy[0], xy[1], base_center_z)),
                    "size": _fmt((base_radius, base_height / 2.0)),
                    "contype": "1" if collision else "0",
                    "conaffinity": "1" if collision else "0",
                    "condim": "4",
                    "friction": table_friction,
                    "density": "0",
                    "rgba": "0 0 0 0" if collision else base_rgba,
                    "group": "3" if collision else "0",
                },
            )

        cap_center_z = surface_z + base_height + cap_half_height
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"workcell_{side}_button_body",
                "pos": _fmt((xy[0], xy[1], cap_center_z)),
            },
        )
        ET.SubElement(
            body,
            "joint",
            {
                "name": f"workcell_{side}_button_joint",
                "type": "slide",
                "axis": "0 0 1",
                "range": _fmt((-travel, 0.0)),
                "limited": "true",
                "springref": "0",
                "stiffness": _fmt((stiffness,)),
                "damping": _fmt((damping,)),
                "armature": "0.0001",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"workcell_{side}_button",
                "type": "cylinder",
                "size": _fmt((cap_radius, cap_half_height)),
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "rgba": cap_rgba,
                "group": "0",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"workcell_{side}_button_collision",
                "type": "cylinder",
                "size": _fmt((cap_radius, cap_half_height)),
                "contype": "1",
                "conaffinity": "1",
                "condim": "4",
                "friction": table_friction,
                "density": _fmt((density,)),
                "rgba": "0 0 0 0",
                "group": "3",
            },
        )
        ET.SubElement(
            body,
            "site",
            {
                "name": f"workcell_{side}_button_touch_site",
                "type": "cylinder",
                "size": _fmt((cap_radius, cap_half_height)),
                "rgba": "0.9 0.8 0.1 0.08",
                "group": "4",
            },
        )
        ET.SubElement(
            contact,
            "exclude",
            {
                "name": f"workcell_{side}_button_static_exclude",
                "body1": "workcell_anchor",
                "body2": f"workcell_{side}_button_body",
            },
        )


def _add_target_preview(root: ET.Element, config: Mapping) -> None:
    """Add non-colliding mocap targets and the ROS preview plugin."""

    if not bool(config.get("_runtime_tactile_enabled", False)):
        return
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    colors = {
        ("left", "valid"): "0.05 0.95 1.0 0.95",
        ("right", "valid"): "0.90 0.15 1.0 0.95",
        ("left", "invalid"): "1.0 0.05 0.05 0.95",
        ("right", "invalid"): "1.0 0.05 0.05 0.95",
        ("left", "executing"): "0.10 1.0 0.20 0.95",
        ("right", "executing"): "0.10 1.0 0.20 0.95",
    }
    for side in ("left", "right"):
        for state in ("valid", "invalid", "executing"):
            body = ET.SubElement(
                worldbody,
                "body",
                {
                    "name": f"target_preview_{side}_{state}",
                    "mocap": "true",
                    "pos": "0 0 0",
                },
            )
            common = {
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "0",
            }
            ET.SubElement(
                body,
                "geom",
                {
                    **common,
                    "name": f"target_preview_{side}_{state}_sphere",
                    "type": "sphere",
                    "size": "0.025",
                    "rgba": " ".join(colors[(side, state)].split()[:3]) + " 0",
                },
            )
            for axis, endpoint, rgba in (
                ("x", "0.08 0 0", "1 0.1 0.1 1"),
                ("y", "0 0.08 0", "0.1 1 0.1 1"),
                ("z", "0 0 0.08", "0.1 0.3 1 1"),
            ):
                ET.SubElement(
                    body,
                    "geom",
                    {
                        **common,
                        "name": f"target_preview_{side}_{state}_{axis}",
                        "type": "capsule",
                        "fromto": f"0 0 0 {endpoint}",
                        "size": "0.004",
                        "rgba": " ".join(rgba.split()[:3]) + " 0",
                    },
                )
    ET.SubElement(
        worldbody,
        "site",
        {
            "name": "target_preview_plugin_site",
            "type": "sphere",
            "pos": "0 0 0",
            "size": "0.001",
            "rgba": "0 0 0 0",
        },
    )


def _add_touch_sensors(root: ET.Element, config: Mapping) -> None:
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    touch_sensors = [
        ("seated_seat_touch", "seated_pelvis_touch_site"),
        ("seated_left_foot_touch", "seated_left_foot_touch_site"),
        ("seated_right_foot_touch", "seated_right_foot_touch_site"),
    ]
    if bool(config["workcell"].get("enabled", True)):
        touch_sensors.extend(
            (
                (
                    "workcell_left_button_touch",
                    "workcell_left_button_touch_site",
                ),
                (
                    "workcell_right_button_touch",
                    "workcell_right_button_touch_site",
                ),
                (
                    "workcell_central_zone_touch",
                    "workcell_central_zone_touch_site",
                ),
            )
        )
    for name, site in touch_sensors:
        ET.SubElement(sensor, "touch", {"name": name, "site": site})
    if bool(config["workcell"].get("enabled", True)):
        for side in ("left", "right"):
            ET.SubElement(
                sensor,
                "jointpos",
                {
                    "name": f"workcell_{side}_button_position",
                    "joint": f"workcell_{side}_button_joint",
                },
            )

    if not bool(config.get("_runtime_tactile_enabled", False)):
        return

    extension = root.find("extension")
    if extension is None:
        extension = ET.SubElement(root, "extension")
    if extension.find("plugin[@plugin='MujocoTactileSensorRosPlugin']") is None:
        ET.SubElement(
            extension,
            "plugin",
            {"plugin": "MujocoTactileSensorRosPlugin"},
        )
    if extension.find("plugin[@plugin='MujocoTargetPreviewRosPlugin']") is None:
        ET.SubElement(
            extension,
            "plugin",
            {"plugin": "MujocoTargetPreviewRosPlugin"},
        )
    if extension.find(
        "plugin[@plugin='MujocoSeatedDisturbanceRosPlugin']"
    ) is None:
        ET.SubElement(
            extension,
            "plugin",
            {"plugin": "MujocoSeatedDisturbanceRosPlugin"},
        )

    preview_plugin = ET.SubElement(
        sensor,
        "plugin",
        {
            "name": "target_preview_ros_sensor",
            "plugin": "MujocoTargetPreviewRosPlugin",
            "objtype": "site",
            "objname": "target_preview_plugin_site",
        },
    )
    ET.SubElement(
        preview_plugin,
        "config",
        {"key": "topic_name", "value": "/elf3/seated/target_preview"},
    )
    ET.SubElement(
        preview_plugin,
        "config",
        {"key": "torso_body", "value": "torso_link"},
    )

    disturbance = config["experiment"].get("disturbance", {})
    topic = str(
        disturbance.get("topic", "/elf3/seated/experiment/wrench")
    )
    body_name = str(disturbance.get("body", "torso_link"))
    command_timeout = float(disturbance.get("command_timeout_sec", 0.15))
    if not topic.startswith("/") or not body_name or command_timeout <= 0.0:
        raise ValueError("experiment.disturbance configuration is invalid")
    disturbance_plugin = ET.SubElement(
        sensor,
        "plugin",
        {
            "name": "seated_disturbance_ros_sensor",
            "plugin": "MujocoSeatedDisturbanceRosPlugin",
            "objtype": "site",
            "objname": "target_preview_plugin_site",
        },
    )
    for key, value in (
        ("topic_name", topic),
        ("body_name", body_name),
        ("command_timeout", _fmt((command_timeout,))),
    ):
        ET.SubElement(
            disturbance_plugin,
            "config",
            {"key": key, "value": value},
        )

    tactile = config["tactile"]
    publish_rate = float(tactile["publish_rate_hz"])
    contact_margin = float(tactile["contact_margin_m"])
    if publish_rate <= 0.0 or contact_margin < 0.0:
        raise ValueError("tactile publish rate/margin is invalid")
    for patch_name, patch in tactile["patches"].items():
        sensor_nums = np.asarray(patch["sensor_nums"], dtype=np.int64)
        if sensor_nums.shape != (2,) or np.any(sensor_nums <= 0):
            raise ValueError(
                f"tactile.patches.{patch_name}.sensor_nums must contain "
                "two positive integers"
            )
        interval = float(patch["sensor_interval"])
        topic = str(patch["topic"])
        if interval <= 0.0 or not topic.startswith("/"):
            raise ValueError(
                f"invalid tactile grid/topic for patch {patch_name}"
            )
        plugin = ET.SubElement(
            sensor,
            "plugin",
            {
                "name": f"seated_tactile_{patch_name}",
                "plugin": "MujocoTactileSensorRosPlugin",
                "objtype": "site",
                "objname": f"seated_tactile_{patch_name}_site",
            },
        )
        plugin_config = {
            "sensor_nums": f"{int(sensor_nums[0])} {int(sensor_nums[1])}",
            "sensor_interval": _fmt((interval,)),
            "surface_radius": "0",
            "is_hex_grid": "false",
            "frame_id": f"seated_tactile_{patch_name}_frame",
            "topic_name": topic,
            "publish_rate": _fmt((publish_rate,)),
            "contact_margin": _fmt((contact_margin,)),
            "force_sign": "1",
        }
        for key, value in plugin_config.items():
            ET.SubElement(plugin, "config", {"key": key, "value": value})


def _add_weld(root: ET.Element, config: Mapping) -> None:
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    base_pose = config["robot"]["base_pose"]
    position = _vector(base_pose["position"], 3, "robot.base_pose.position")
    xyzw = _vector(
        base_pose["orientation_xyzw"],
        4,
        "robot.base_pose.orientation_xyzw",
    )
    wxyz = (xyzw[3], xyzw[0], xyzw[1], xyzw[2])
    solref = _positive_vector(
        config["support"]["weld_solref"],
        2,
        "support.weld_solref",
    )
    solimp = _positive_vector(
        config["support"]["weld_solimp"],
        3,
        "support.weld_solimp",
    )
    ET.SubElement(
        equality,
        "weld",
        {
            "name": "seated_support_weld",
            "body1": "chair_anchor",
            "body2": "torso_link",
            "relpose": _fmt((*position, *wxyz)),
            "solref": _fmt(solref),
            "solimp": _fmt(solimp),
        },
    )
    if bool(config["support"].get("lock_lower_body", True)):
        for joint_name in ELF3_JOINT_NAMES[:15]:
            ET.SubElement(
                equality,
                "joint",
                {
                    "name": f"seated_lock_{joint_name}",
                    "joint1": joint_name,
                    "polycoef": _fmt((0.0, 0.0, 0.0, 0.0, 0.0)),
                    "solref": _fmt(solref),
                    "solimp": _fmt(solimp),
                },
            )


def _validate_joint_limits(
    config: Mapping,
    root: ET.Element,
    joint_values: Mapping[str, float],
) -> None:
    margin = float(config["robot"].get("joint_limit_margin_rad", 0.0))
    if margin < 0.0:
        raise ValueError("robot.joint_limit_margin_rad must be non-negative")
    model_joints = {
        joint.get("name"): joint
        for joint in root.iter("joint")
        if joint.get("name") and joint.get("type", "hinge") != "free"
    }
    missing = [name for name in joint_values if name not in model_joints]
    if missing:
        raise ValueError(f"seated joints missing from MuJoCo model: {missing}")

    violations = []
    for name, value in joint_values.items():
        range_text = model_joints[name].get("range")
        if not range_text:
            continue
        low, high = (float(item) for item in range_text.split())
        if value < low + margin or value > high - margin:
            violations.append(
                f"{name}={value:.4f} outside safe range "
                f"[{low + margin:.4f}, {high - margin:.4f}]"
            )
    if violations:
        raise ValueError("invalid seated pose: " + "; ".join(violations))


def _calibrated_base_height(
    config: Mapping,
    root: ET.Element,
    joint_values: Mapping[str, float],
) -> float:
    chair = config["chair"]
    pelvis = config["pelvis_contact"]
    seat_top = float(chair["seat_height"]) + float(chair["seat_thickness"]) / 2.0
    clearance = float(pelvis["initial_clearance"])
    body_position, body_rotation = _body_transform_in_root(
        root,
        pelvis["body"],
        joint_values,
    )
    geom_position = _vector(pelvis["position"], 3, "pelvis_contact.position")
    geom_size = _positive_vector(pelvis["size"], 3, "pelvis_contact.size")
    bottom = body_position + body_rotation @ (
        geom_position + np.array([0.0, 0.0, -geom_size[2]])
    )
    return float(seat_top + clearance - bottom[2])


def _contact_height_diagnostics(
    config: Mapping,
    root: ET.Element,
    joint_values: Mapping[str, float],
    base_z: float,
) -> dict:
    diagnostics = {}
    for side in ("left", "right"):
        foot = config["foot_contacts"][side]
        body_position, body_rotation = _body_transform_in_root(
            root,
            foot["body"],
            joint_values,
        )
        site_position = _vector(
            foot["position"], 3, f"foot_contacts.{side}.position"
        )
        site_size = _positive_vector(
            foot["size"], 3, f"foot_contacts.{side}.size"
        )
        bottom = body_position + body_rotation @ (
            site_position + np.array([0.0, 0.0, -site_size[2]])
        )
        diagnostics[f"{side}_foot_bottom_z"] = float(base_z + bottom[2])
    diagnostics["base_z"] = float(base_z)
    return diagnostics


def _body_transform_in_root(
    root: ET.Element,
    target_name: str,
    joint_values: Mapping[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    torso = _named_body(root, "torso_link")

    def visit(
        body: ET.Element,
        parent_position: np.ndarray,
        parent_rotation: np.ndarray,
        is_root: bool = False,
    ):
        local_position = np.zeros(3) if is_root else _optional_vector(body.get("pos"), 3)
        local_rotation = _element_rotation(body)
        position = parent_position + parent_rotation @ local_position
        rotation = parent_rotation @ local_rotation

        for joint in body.findall("joint"):
            if joint.get("type", "hinge") == "free":
                continue
            name = joint.get("name")
            angle = float(joint_values.get(name, 0.0))
            axis = _optional_vector(joint.get("axis"), 3, default=(0.0, 0.0, 1.0))
            joint_position = _optional_vector(joint.get("pos"), 3)
            joint_rotation = _axis_angle(axis, angle)
            position = position + rotation @ (
                joint_position - joint_rotation @ joint_position
            )
            rotation = rotation @ joint_rotation

        if body.get("name") == target_name:
            return position, rotation
        for child in body.findall("body"):
            result = visit(child, position, rotation)
            if result is not None:
                return result
        return None

    result = visit(torso, np.zeros(3), np.eye(3), is_root=True)
    if result is None:
        raise ValueError(f"MuJoCo body not found below torso_link: {target_name}")
    return result


def _element_rotation(element: ET.Element) -> np.ndarray:
    if element.get("quat"):
        w, x, y, z = _optional_vector(element.get("quat"), 4)
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm < 1e-12:
            raise ValueError("MuJoCo quaternion cannot be zero")
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
    if element.get("euler"):
        roll, pitch, yaw = _optional_vector(element.get("euler"), 3)
        return (
            _axis_angle((1.0, 0.0, 0.0), roll)
            @ _axis_angle((0.0, 1.0, 0.0), pitch)
            @ _axis_angle((0.0, 0.0, 1.0), yaw)
        )
    return np.eye(3)


def _xyzw_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert a normalized-or-normalizable ROS xyzw quaternion to a matrix."""

    x, y, z, w = (float(value) for value in quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        raise ValueError("ROS quaternion cannot be zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quaternion(rotation: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a rotation matrix to a MuJoCo wxyz quaternion."""

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        diagonal = np.diag(rotation)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(
                1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]
            ) * 2.0
            w = (rotation[2, 1] - rotation[1, 2]) / scale
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(
                1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]
            ) * 2.0
            w = (rotation[0, 2] - rotation[2, 0]) / scale
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(
                1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]
            ) * 2.0
            w = (rotation[1, 0] - rotation[0, 1]) / scale
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray((w, x, y, z), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return tuple(float(value) for value in quaternion)


def _axis_angle(axis: Iterable[float], angle: float) -> np.ndarray:
    axis_array = np.asarray(tuple(axis), dtype=np.float64)
    norm = np.linalg.norm(axis_array)
    if norm < 1e-12:
        raise ValueError("joint axis cannot be zero")
    x, y, z = axis_array / norm
    c = math.cos(angle)
    s = math.sin(angle)
    one_minus_c = 1.0 - c
    return np.array(
        [
            [
                c + x * x * one_minus_c,
                x * y * one_minus_c - z * s,
                x * z * one_minus_c + y * s,
            ],
            [
                y * x * one_minus_c + z * s,
                c + y * y * one_minus_c,
                y * z * one_minus_c - x * s,
            ],
            [
                z * x * one_minus_c - y * s,
                z * y * one_minus_c + x * s,
                c + z * z * one_minus_c,
            ],
        ],
        dtype=np.float64,
    )


def _named_body(root: ET.Element, name: str) -> ET.Element:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    raise ValueError(f"MuJoCo body not found: {name}")


def _vector(value, length: int, context: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{context} must contain {length} finite numbers")
    return array


def _positive_vector(value, length: int, context: str) -> np.ndarray:
    array = _vector(value, length, context)
    if np.any(array <= 0.0):
        raise ValueError(f"{context} must contain positive values")
    return array


def _optional_vector(
    text,
    length: int,
    default: Iterable[float] | None = None,
) -> np.ndarray:
    if text is None:
        if default is None:
            return np.zeros(length, dtype=np.float64)
        return np.asarray(tuple(default), dtype=np.float64)
    values = tuple(float(item) for item in str(text).split())
    if len(values) != length:
        raise ValueError(f"expected {length} values, got: {text}")
    return np.asarray(values, dtype=np.float64)


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)
