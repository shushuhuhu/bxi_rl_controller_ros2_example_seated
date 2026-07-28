import os

import numpy as np
import pytest

pytest.importorskip("mujoco")

from bxi_example_py_elf3.seated.arms.dynamics import MujocoArmDynamics
from bxi_example_py_elf3.seated.config import ELF3_JOINT_NAMES


PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
BASE_MODEL = os.path.join(
    PACKAGE_ROOT,
    "data",
    "mujoco_simulation",
    "elf3_hand.xml",
)


def test_exact_model_computes_symmetric_gravity_feedforward():
    dynamics = MujocoArmDynamics(BASE_MODEL, ELF3_JOINT_NAMES)
    zeros = np.zeros(29)
    result = dynamics.compute(
        zeros,
        zeros,
        zeros,
        [0.0, 0.0, 0.756],
        [0.0, 0.0, 0.0, 1.0],
    )

    assert result.actuator_torque[:15] == pytest.approx(np.zeros(15))
    assert result.inertia_torque == pytest.approx(np.zeros(29), abs=1e-12)
    assert result.actuator_torque == pytest.approx(
        result.gravity_and_bias_torque
    )
    assert np.max(np.abs(result.actuator_torque[15:])) > 1.0
    assert result.actuator_torque[15] == pytest.approx(
        result.actuator_torque[22], rel=2e-4
    )
    assert result.actuator_torque[18] == pytest.approx(
        result.actuator_torque[25], rel=2e-4
    )


def test_feedforward_limit_reserves_room_for_pd_torque():
    dynamics = MujocoArmDynamics(BASE_MODEL, ELF3_JOINT_NAMES)
    requested = np.zeros(29)
    predicted_pd = np.zeros(29)
    requested[15] = 100.0
    predicted_pd[15] = 5.0

    limited, saturated = dynamics.limit_feedforward(
        requested, predicted_pd
    )

    assert limited[15] == pytest.approx(45.0)
    assert saturated[15]
    assert not np.any(saturated[:15])
