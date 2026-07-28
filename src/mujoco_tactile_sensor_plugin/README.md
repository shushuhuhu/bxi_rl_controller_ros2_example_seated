# ELF3 MuJoCo tactile plugin

This package implements the message and plane-grid behavior used by
[`isri-aist/MujocoTactileSensorPlugin`](https://github.com/isri-aist/MujocoTactileSensorPlugin)
and adds MuJoCo 3.5 compatibility plus finite grid bounds so multiple patches
can share one robot body without double-counting distant contacts.

Run `scripts/install_tactile_dependencies.sh` once before the normal colcon
build. The build copies the plugin entry library to the directory scanned by
the BXI MuJoCo executable.
