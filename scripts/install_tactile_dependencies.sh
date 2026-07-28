#!/usr/bin/env bash
set -euo pipefail

MUJOCO_VERSION="${MUJOCO_VERSION:-3.5.0}"
MUJOCO_ROOT="${MUJOCO_ROOT:-${HOME}/.mujoco/mujoco-${MUJOCO_VERSION}}"
ARCHIVE_URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/mujoco-${MUJOCO_VERSION}-linux-x86_64.tar.gz"

if [[ -f "${MUJOCO_ROOT}/include/mujoco/mujoco.h" ]]; then
  printf 'MuJoCo headers already installed at %s\n' "${MUJOCO_ROOT}"
  exit 0
fi

temporary_dir="$(mktemp -d)"
trap 'rm -rf "${temporary_dir}"' EXIT
archive="${temporary_dir}/mujoco.tar.gz"

printf 'Downloading MuJoCo %s headers and runtime...\n' "${MUJOCO_VERSION}"
curl --fail --location --retry 3 "${ARCHIVE_URL}" --output "${archive}"
mkdir -p "${MUJOCO_ROOT}"
tar -xzf "${archive}" -C "${MUJOCO_ROOT}" --strip-components=1

test -f "${MUJOCO_ROOT}/include/mujoco/mujoco.h"
test -f "${MUJOCO_ROOT}/lib/libmujoco.so.${MUJOCO_VERSION}"
printf 'Installed MuJoCo development files at %s\n' "${MUJOCO_ROOT}"
