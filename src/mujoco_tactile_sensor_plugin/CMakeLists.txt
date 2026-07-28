cmake_minimum_required(VERSION 3.16)
project(mujoco_tactile_sensor_plugin VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(bxi_seated_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TactileSensorData.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

set(MUJOCO_ROOT_DIR "" CACHE PATH "MuJoCo release root containing include/ and lib/")
if(NOT MUJOCO_ROOT_DIR AND DEFINED ENV{HOME})
  set(MUJOCO_ROOT_DIR "$ENV{HOME}/.mujoco/mujoco-3.5.0")
endif()

find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h
  HINTS "${MUJOCO_ROOT_DIR}/include"
)
find_library(MUJOCO_LIBRARY
  NAMES mujoco libmujoco.so.3.5.0
  HINTS
    "/opt/bxi/bxi_ros2_pkg/lib/mujoco/lib"
    "${MUJOCO_ROOT_DIR}/lib"
)
if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIBRARY)
  message(FATAL_ERROR
    "MuJoCo headers/library not found. Run scripts/install_tactile_dependencies.sh first "
    "or pass -DMUJOCO_ROOT_DIR=<mujoco-release-root>.")
endif()

add_library(BxiTactileSensorPlugin SHARED src/tactile_sensor_plugin.cpp)
target_include_directories(BxiTactileSensorPlugin PRIVATE "${MUJOCO_INCLUDE_DIR}")
ament_target_dependencies(BxiTactileSensorPlugin rclcpp std_msgs geometry_msgs)
rosidl_get_typesupport_target(cpp_typesupport_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(BxiTactileSensorPlugin
  "${MUJOCO_LIBRARY}"
  "${cpp_typesupport_target}"
)
target_compile_options(BxiTactileSensorPlugin PRIVATE -Wall -Wextra -Wpedantic)

add_library(BxiTargetPreviewPlugin SHARED src/target_preview_plugin.cpp)
target_include_directories(BxiTargetPreviewPlugin PRIVATE "${MUJOCO_INCLUDE_DIR}")
ament_target_dependencies(
  BxiTargetPreviewPlugin rclcpp geometry_msgs bxi_seated_interfaces)
target_link_libraries(BxiTargetPreviewPlugin "${MUJOCO_LIBRARY}")
target_compile_options(BxiTargetPreviewPlugin PRIVATE -Wall -Wextra -Wpedantic)

add_library(BxiSeatedDisturbancePlugin SHARED src/seated_disturbance_plugin.cpp)
target_include_directories(BxiSeatedDisturbancePlugin PRIVATE "${MUJOCO_INCLUDE_DIR}")
ament_target_dependencies(BxiSeatedDisturbancePlugin rclcpp geometry_msgs)
target_link_libraries(BxiSeatedDisturbancePlugin "${MUJOCO_LIBRARY}")
target_compile_options(BxiSeatedDisturbancePlugin PRIVATE -Wall -Wextra -Wpedantic)

# The vendor simulator scans a directory next to its executable. The BXI
# installation is user-writable on the supported image, so keep the copied
# plugin synchronized with every build.
set(BXI_MUJOCO_PLUGIN_DIR
  "/opt/bxi/bxi_ros2_pkg/lib/mujoco/mujoco_plugin"
  CACHE PATH "Directory scanned by the BXI MuJoCo executable")
if(EXISTS "/opt/bxi/bxi_ros2_pkg/lib/mujoco")
  add_custom_command(TARGET BxiTactileSensorPlugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BXI_MUJOCO_PLUGIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:BxiTactileSensorPlugin>"
      "${BXI_MUJOCO_PLUGIN_DIR}/$<TARGET_FILE_NAME:BxiTactileSensorPlugin>"
  )
  add_custom_command(TARGET BxiTargetPreviewPlugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BXI_MUJOCO_PLUGIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:BxiTargetPreviewPlugin>"
      "${BXI_MUJOCO_PLUGIN_DIR}/$<TARGET_FILE_NAME:BxiTargetPreviewPlugin>"
  )
  add_custom_command(TARGET BxiSeatedDisturbancePlugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${BXI_MUJOCO_PLUGIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:BxiSeatedDisturbancePlugin>"
      "${BXI_MUJOCO_PLUGIN_DIR}/$<TARGET_FILE_NAME:BxiSeatedDisturbancePlugin>"
  )
endif()

install(
  TARGETS
    BxiTactileSensorPlugin
    BxiTargetPreviewPlugin
    BxiSeatedDisturbancePlugin
  LIBRARY DESTINATION lib)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
