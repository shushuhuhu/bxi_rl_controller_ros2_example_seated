"""Validated configuration shared by all seated ELF3 components."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import yaml


SUPPORTED_MODES = ("welded", "contact")

ELF3_JOINT_NAMES = (
    "waist_y_joint",
    "waist_x_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
)

REQUIRED_CONFIG_SECTIONS = (
    "chair",
    "workcell",
    "robot",
    "pelvis_contact",
    "thigh_contacts",
    "foot_contacts",
    "support",
    "control",
    "tactile",
    "balance",
    "experiment",
    "reset",
    "safety",
)


def load_seated_config(path: str) -> dict:
    """Load the seated YAML and reject incomplete top-level schemas."""

    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"seated environment config must be a mapping: {path}")
    for section in REQUIRED_CONFIG_SECTIONS:
        if not isinstance(config.get(section), dict):
            raise ValueError(f"missing seated environment section: {section}")
    return config


def ordered_joint_positions(
    config: Mapping,
    joint_names: Sequence[str],
) -> np.ndarray:
    """Return configured joint positions in the controller's canonical order."""

    configured = config["robot"].get("seated_joint_positions")
    if not isinstance(configured, dict):
        raise ValueError("robot.seated_joint_positions must be a mapping")

    missing = [name for name in joint_names if name not in configured]
    extra = [name for name in configured if name not in joint_names]
    if missing or extra:
        raise ValueError(
            "seated joint mapping does not match the controller; "
            f"missing={missing}, extra={extra}"
        )
    values = np.asarray(
        [configured[name] for name in joint_names],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("seated joint positions must all be finite")
    return values
