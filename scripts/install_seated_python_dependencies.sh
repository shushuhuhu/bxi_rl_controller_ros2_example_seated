#!/usr/bin/env bash
set -euo pipefail

script_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_directory="$(cd "${script_directory}/.." && pwd)"
requirements_file="${repository_directory}/src/bxi_example_py_elf3/requirements-seated.txt"

python3 -m pip install --no-cache-dir --requirement "${requirements_file}"
python3 -c '
import mujoco
import numpy
import scipy

assert mujoco.__version__ == "3.5.0", mujoco.__version__
assert numpy.__version__ == "1.24.4", numpy.__version__
print(
    "seated Python dynamics dependencies:",
    f"mujoco={mujoco.__version__}",
    f"numpy={numpy.__version__}",
    f"scipy={scipy.__version__}",
)
'
