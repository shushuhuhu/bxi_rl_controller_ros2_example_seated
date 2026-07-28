import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from bxi_example_py_elf3.seated.balance.controller import (
    TactileBalanceController,
    solve_box_qp,
)
from bxi_example_py_elf3.seated.config import (
    ELF3_JOINT_NAMES,
    load_seated_config,
    ordered_joint_positions,
)
from bxi_example_py_elf3.seated.environment import generate_seated_scene
from bxi_example_py_elf3.seated.tactile.estimator import (
    PATCH_NAMES,
    TactileContactEstimator,
)
from bxi_example_py_elf3.seated.balance.kinematics import (
    Elf3WholeBodyKinematics,
    signed_polygon_margin,
)


PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
BASE_MODEL = os.path.join(
    PACKAGE_ROOT,
    "data",
    "mujoco_simulation",
    "elf3_hand.xml",
)
CONFIG = os.path.join(PACKAGE_ROOT, "config", "seated_environment.yaml")


def tactile_grid(sensor_nums, interval):
    count_x, count_y = sensor_nums
    return np.asarray(
        [
            [
                (index_x - (count_x - 1) / 2.0) * interval,
                (index_y - (count_y - 1) / 2.0) * interval,
                0.0,
            ]
            for index_y in range(count_y)
            for index_x in range(count_x)
        ],
        dtype=np.float64,
    )


def populated_contact_snapshot(config, timestamp=10.0):
    estimator = TactileContactEstimator(config["tactile"])
    for name in PATCH_NAMES:
        patch = config["tactile"]["patches"][name]
        positions = tactile_grid(
            patch["sensor_nums"], float(patch["sensor_interval"])
        )
        forces = np.full(positions.shape[0], 5.0, dtype=np.float64)
        normals = np.tile([0.0, 0.0, 1.0], (positions.shape[0], 1))
        estimator.update(
            name,
            forces,
            positions,
            normals,
            str(patch["body"]),
            received_monotonic=timestamp,
        )
    return estimator, estimator.snapshot(timestamp + 0.01)


def test_tactile_scene_contains_four_configured_arrays(tmp_path):
    output = tmp_path / "elf3_seated_tactile.xml"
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
        ".//extension/plugin[@plugin='MujocoTactileSensorRosPlugin']"
    ) is not None
    assert root.find(
        ".//extension/plugin[@plugin='MujocoSeatedDisturbanceRosPlugin']"
    ) is not None
    assert root.find(
        ".//sensor/plugin[@plugin='MujocoSeatedDisturbanceRosPlugin']"
    ) is not None
    sensors = root.findall(
        ".//sensor/plugin[@plugin='MujocoTactileSensorRosPlugin']"
    )
    assert len(sensors) == 4
    assert {sensor.get("name") for sensor in sensors} == {
        f"seated_tactile_{name}" for name in PATCH_NAMES
    }
    topics = {
        item.get("value")
        for sensor in sensors
        for item in sensor.findall("config")
        if item.get("key") == "topic_name"
    }
    assert topics == {
        f"/simulation/tactile/{name}" for name in PATCH_NAMES
    }
    for name in PATCH_NAMES:
        assert root.find(f".//site[@name='seated_tactile_{name}_site']") is not None
        patch = load_seated_config(CONFIG)["tactile"]["patches"][name]
        expected_cells = int(np.prod(patch["sensor_nums"]))
        assert root.find(
            f".//geom[@name='tactile_visual_{name}_0_0']"
        ) is not None
        assert len(
            [
                geom
                for geom in root.findall(".//geom")
                if geom.get("name", "").startswith(
                    f"tactile_visual_{name}_"
                )
            ]
        ) == expected_cells
        assert len(
            [
                geom
                for geom in root.findall(".//geom")
                if geom.get("name", "").startswith(
                    f"tactile_border_{name}_"
                )
            ]
        ) == 4


def test_estimator_computes_contact_cop_and_detects_stale_data():
    config = load_seated_config(CONFIG)
    estimator, snapshot = populated_contact_snapshot(config)

    assert snapshot["contacts_valid"] is True
    assert snapshot["sensor_age_sec"] == pytest.approx(0.01)
    assert snapshot["seat_left_load_ratio"] == pytest.approx(0.5)
    assert snapshot["seat_cop_xy"] == pytest.approx([-0.06, 0.0])
    assert snapshot["support_margin_m"] > 0.0
    assert all(snapshot["patches"][name]["active"] for name in PATCH_NAMES)

    stale = estimator.snapshot(10.0 + config["tactile"]["timeout_sec"] + 0.01)
    assert stale["contacts_valid"] is False
    assert all(stale["patches"][name]["stale"] for name in PATCH_NAMES)


def test_box_qp_respects_bounds_and_finds_known_solution():
    solution, status, _ = solve_box_qp(
        np.diag([2.0, 4.0]),
        np.asarray([-4.0, 8.0]),
        np.asarray([-1.0, -1.0]),
        np.asarray([1.0, 1.0]),
    )
    assert status == "solved"
    assert solution == pytest.approx([1.0, -1.0])


def test_balance_controller_produces_bounded_lower_body_corrections():
    config = load_seated_config(CONFIG)
    _, snapshot = populated_contact_snapshot(config)
    seated = ordered_joint_positions(config, ELF3_JOINT_NAMES)
    kinematics = Elf3WholeBodyKinematics(BASE_MODEL, config["tactile"])
    controller = TactileBalanceController(
        config["balance"],
        ELF3_JOINT_NAMES,
        kinematics,
        seated,
    )

    offsets = controller.update(
        snapshot,
        np.zeros(29, dtype=np.float64),
        roll=0.01,
        pitch=-0.02,
        dt=0.01,
    )
    assert offsets.shape == (15,)
    assert np.all(np.isfinite(offsets))
    assert np.all(np.abs(offsets) <= controller.max_offsets + 1e-12)
    assert controller.status["qp_status"] in {"solved", "solved_inaccurate"}
    assert np.isfinite(controller.status["support_margin_m"])

    frozen = controller.update(
        {**snapshot, "contacts_valid": False, "sensor_age_sec": 0.25},
        np.zeros(29, dtype=np.float64),
        roll=0.0,
        pitch=0.0,
        dt=0.01,
    )
    assert frozen == pytest.approx(offsets)
    assert controller.status["qp_status"] == "contacts_invalid"


def test_disabled_balance_is_a_zero_output_contact_monitor():
    config = load_seated_config(CONFIG)
    _, snapshot = populated_contact_snapshot(config)
    seated = ordered_joint_positions(config, ELF3_JOINT_NAMES)
    controller = TactileBalanceController(
        config["balance"],
        ELF3_JOINT_NAMES,
        Elf3WholeBodyKinematics(BASE_MODEL, config["tactile"]),
        seated,
    )
    controller.offset[0] = 0.04

    controller.set_enabled(False)
    offsets = controller.update(
        snapshot,
        np.zeros(29, dtype=np.float64),
        roll=0.05,
        pitch=-0.05,
        dt=0.01,
    )

    assert offsets == pytest.approx(np.zeros(15))
    assert controller.status["qp_status"] == "monitoring_only"
    assert controller.status["contacts_valid"] is True
    assert np.isfinite(controller.status["support_margin_m"])
    assert controller.status["joint_offsets_rad"] == pytest.approx(
        np.zeros(15)
    )


def test_signed_support_margin_is_positive_inside_and_negative_outside():
    polygon = np.asarray(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    )
    assert signed_polygon_margin([0.0, 0.0], polygon) == pytest.approx(1.0)
    assert signed_polygon_margin([2.0, 0.0], polygon) == pytest.approx(-1.0)
