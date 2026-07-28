# ELF3 坐姿触觉与双臂控制接口说明

版本：2026-07-23
适用基线：`bxirobotics/bxi_rl_controller_ros2_example`
基线提交：`3db27964f0a16841528d84dd9176c26b23ec3077`
目标平台：Ubuntu 22.04、ROS 2 Humble、BXI ROS 2 运行环境、MuJoCo 3.5.0

## 1. 文档用途

本文档描述坐姿、椅子接触、分布式触觉、腰腿触觉 QP、双臂相对笛卡尔目标预览与确认执行的公共接口和源码边界。

迁移后的 Codex 或开发者应优先阅读本文档，然后阅读：

- `docs/TACTILE_BALANCE.md`
- `docs/VERIFIED_TACTILE_QP_EXPERIMENT_20260721.md`
- `docs/VERIFIED_BIMANUAL_TORSO_MOTION_DEMO_20260721.md`
- `src/bxi_example_py_elf3/config/seated_environment.yaml`

本实现只修改坐姿入口。原站立和行走入口继续使用原来的模型、状态机和 ONNX 策略。

## 2. 功能边界

当前系统包含：

- 启动时直接写入坐姿，不模拟从站立到坐下。
- 参数化椅子以及臀部、脚底接触几何体。
- `welded` 固定基线和 `contact` 纯接触模式。
- 左右座面与左右脚底四块分布式触觉阵列。
- 触觉滤波、法向力、CoP、接触区域和数据有效性估计。
- 前 15 个腰腿关节的触觉导纳与受限速度 QP。
- 后 14 个双臂关节的轨迹控制。
- 相对手端目标的预览、重新输入、确认执行和取消。
- 10 N 躯干推力 A/B 实验接口。

当前系统不包含：

- 真机触觉传感器驱动。
- MoveIt 2。
- 完整 29 关节统一 QP。
- 在线视觉目标识别。
- ONNX 坐姿策略。
- 按压和抓取的力控制。

## 3. 运行架构

```text
MuJoCo contacts
  -> BxiTactileSensorPlugin
  -> 4 x TactileSensorData
  -> elf3_tactile_contact_estimator
  -> /elf3/seated/contact_state (JSON)
  -> bxi_example_py_elf3_seated
  -> tactile_qp lower-body target

PlanArmsRelative
  -> isolated 6D IK/collision planner
  -> ArmTargetPreview
  -> explicit ExecuteArmPlan
  -> synchronized arm trajectory

final actuator command:
  joints  0..14 = tactile QP waist/leg target
  joints 15..28 = seated hold or confirmed arm trajectory
```

## 4. ROS 2 软件包

### `bxi_example_py_elf3`

主要控制节点、环境生成器、触觉估计节点、QP、IK、规划器、CLI 和实验程序。

可执行程序：

| 可执行程序 | 用途 |
|---|---|
| `bxi_example_py_elf3_seated` | 坐姿主控制节点 |
| `elf3_tactile_contact_estimator` | 四块触觉阵列状态估计 |
| `seated_arm_cli` | 预览与确认执行 CLI |
| `seated_balance_experiment` | PD 与 tactile QP 外力对照实验 |
| `seated_bimanual_demo` | 双臂大幅运动/负载演示 |

### `bxi_seated_interfaces`

双臂目标预览、相对规划和确认执行所需的 ROS 2 接口。

### `mujoco_tactile_sensor_plugin`

生成三个 MuJoCo 插件：

| 动态库 | 功能 |
|---|---|
| `libBxiTactileSensorPlugin.so` | 将 MuJoCo 接触分配到触觉单元并发布法向力 |
| `libBxiTargetPreviewPlugin.so` | 在 MuJoCo GUI 中更新目标标记 |
| `libBxiSeatedDisturbancePlugin.so` | 向躯干施加带超时保护的实验外力 |

BXI 仿真器扫描目录：

```text
/opt/bxi/bxi_ros2_pkg/lib/mujoco/mujoco_plugin
```

## 5. Launch 接口

入口：

```text
bxi_example_py_elf3/launch/example_launch_seated.py
```

Launch 参数：

| 参数 | 类型/值 | 默认值 | 语义 |
|---|---|---:|---|
| `support_mode` | `welded` / `contact` | `welded` | 躯干固定基线或浮动基座纯接触 |
| `balance_controller` | `none` / `tactile_qp` | `none` | 是否启用触觉腰腿平衡 |
| `workcell_enabled` | `auto` / `true` / `false` | `auto` | 桌子、按钮和中央区是否进入场景 |
| `hand_payload_mass_kg` | float | `0.0` | 每只手附加实验负载的质量 |
| `arm_kp_scale` | float | `2.0` | 双臂笛卡尔轨迹比例增益缩放 |
| `arm_kd_scale` | float | `1.2` | 双臂笛卡尔轨迹微分增益缩放 |
| `lower_body_kp_scale` | float `[1.0, 1.2]` | `1.0` | 坐姿腰腿 PD 比例增益验收阶梯 |
| `lower_body_kd_scale` | float `[1.0, 1.5]` | `1.0` | 坐姿腰腿 PD 微分增益验收阶梯 |
| `seated_config` | path | 包内 YAML | 坐姿环境配置 |
| `base_model` | path | `elf3_hand.xml` | 基础 ELF3 MJCF |

约束：

- `balance_controller:=tactile_qp` 只允许与 `support_mode:=contact` 组合。
- `workcell_enabled:=auto` 在 tactile QP 模式关闭桌子，在 welded 按钮演示中保留桌子。
- `welded + none` 不加载触觉、目标预览和扰动插件。

标准运行组合：

```text
welded + none       固定坐姿回归基线
contact + tactile_qp 纯接触触觉全身平衡与双臂任务
```

## 6. 关节顺序和控制权

执行器总数为 29，顺序保持原 ELF3 模型定义。

### 前 15 个腰腿关节

```text
waist_y_joint
waist_x_joint
waist_z_joint
l_hip_y_joint
l_hip_x_joint
l_hip_z_joint
l_knee_y_joint
l_ankle_y_joint
l_ankle_x_joint
r_hip_y_joint
r_hip_x_joint
r_hip_z_joint
r_knee_y_joint
r_ankle_y_joint
r_ankle_x_joint
```

控制权：

- `welded + none`：坐姿 PD 保持。
- `contact + tactile_qp`：触觉 QP 在 YAML 规定的小范围内修改坐姿目标。

### 后 14 个双臂关节

```text
l_shoulder_y_joint
l_shoulder_x_joint
l_shoulder_z_joint
l_elbow_y_joint
l_wrist_x_joint
l_wrist_y_joint
l_wrist_z_joint
r_shoulder_y_joint
r_shoulder_x_joint
r_shoulder_z_joint
r_elbow_y_joint
r_wrist_x_joint
r_wrist_y_joint
r_wrist_z_joint
```

控制权：

- 默认由 `seated_hold` 保持。
- 只有已确认的笛卡尔计划能够覆盖其目标。
- 预览和重新输入目标不会修改双臂电机目标。

## 7. 原始触觉数据接口

话题：

| 话题 | 阵列 | 单元数 |
|---|---|---:|
| `/simulation/tactile/seat_left` | 左座面 `8 x 6` | 48 |
| `/simulation/tactile/seat_right` | 右座面 `8 x 6` | 48 |
| `/simulation/tactile/left_foot` | 左脚底 `10 x 4` | 40 |
| `/simulation/tactile/right_foot` | 右脚底 `10 x 4` | 40 |

发布频率默认 `100 Hz`，总单元数为 176。

消息类型：

```text
mujoco_tactile_sensor_plugin/msg/TactileSensorData
```

定义：

```text
std_msgs/Header header
float64[] forces
geometry_msgs/Point[] positions
geometry_msgs/Vector3[] normals

uint8 SURFACE_PLANE=1
uint8 SURFACE_CYLINDER=2
uint8 surface_type

uint8 GRID_SQUARE=1
uint8 GRID_HEX=2
uint8 grid_type

float64 sensor_interval
```

数组契约：

```text
len(forces) == len(positions) == len(normals)
```

`forces[i]` 是第 `i` 个单元的非负法向力，单位 N。`positions[i]` 和 `normals[i]` 使用 `header.frame_id`。当前阵列不能直接测量独立切向力；估计器中的合力和力矩由单元法向力推导。

## 8. 触觉融合状态

话题：

```text
/elf3/seated/contact_state
```

类型：

```text
std_msgs/msg/String
```

`data` 为 JSON：

```json
{
  "stamp_monotonic": 0.0,
  "contacts_valid": true,
  "sensor_age_sec": 0.0,
  "seat_cop_xy": [0.0, 0.0],
  "seat_left_load_ratio": 0.5,
  "support_margin_m": 0.0,
  "patches": {
    "seat_left": {},
    "seat_right": {},
    "left_foot": {},
    "right_foot": {}
  }
}
```

每个已接收 patch：

```json
{
  "name": "seat_left",
  "frame_id": "waist_z_link",
  "normal_force_n": 0.0,
  "cop_xyz": [0.0, 0.0, 0.0],
  "polygon_xy": [[0.0, 0.0]],
  "force_xyz": [0.0, 0.0, 0.0],
  "moment_xyz": [0.0, 0.0, 0.0],
  "active_cells": 0,
  "cell_count": 48,
  "active": true,
  "age_sec": 0.0,
  "received": true,
  "stale": false
}
```

有效性规则：

- 单元滤波力大于 `0.5 N` 才计为有效单元。
- patch 总法向力大于 `2.0 N` 才计为有效接触。
- 四个 patch 都必须已接收、有效且年龄不超过 `0.20 s`，`contacts_valid` 才为真。
- 数据缺失时 JSON 可能包含 `Infinity`，客户端解析器需要允许 Python JSON 的非有限浮点表示。

## 9. 坐姿总状态

话题：

```text
/elf3/seated/status
```

类型：

```text
std_msgs/msg/String
```

主要 JSON 字段：

```json
{
  "support_mode": "contact",
  "reset_phase": "idle",
  "reset_count": 1,
  "stable": true,
  "fault_code": "",
  "fault": "",
  "actuator_state_age_sec": 0.0,
  "base": {
    "position": [0.0, 0.0, 0.0],
    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
    "displacement_m": 0.0,
    "roll_deg": 0.0,
    "pitch_deg": 0.0,
    "odom_received": true
  },
  "contacts": {
    "available": true,
    "seat": 0.0,
    "left_foot": 0.0,
    "right_foot": 0.0
  },
  "balance": {},
  "cartesian": {},
  "workcell": {}
}
```

`balance`：

```json
{
  "controller": "tactile_qp",
  "enabled": true,
  "contacts_valid": true,
  "seat_cop": [0.0, 0.0],
  "left_foot_cop": [0.0, 0.0, 0.0],
  "right_foot_cop": [0.0, 0.0, 0.0],
  "support_margin_m": 0.0,
  "qp_status": "solved",
  "sensor_age_sec": 0.0
}
```

`cartesian`：

```json
{
  "state": "cartesian_ready",
  "task_status": "idle",
  "phase": "idle",
  "progress": 0.0,
  "plan_id": 0,
  "preview_valid": false,
  "path_type": "",
  "estimated_duration_sec": 0.0,
  "last_error_code": "",
  "reason": "",
  "last_result": {}
}
```

## 10. 坐姿与平衡服务

| 接口 | 类型 | 语义 |
|---|---|---|
| `/elf3/seated/reset` | `std_srvs/srv/Trigger` | 安全回臂后重置坐姿；失稳时直接原子重置 |
| `/elf3/seated/soft_reset` | `std_srvs/srv/Trigger` | 只平滑回臂并清除任务；保持当前基座、腰腿和接触状态 |
| `/elf3/seated/balance/enable` | `std_srvs/srv/SetBool` | 开启/关闭腰腿 QP 输出 |
| `/elf3/bimanual/move_to_button_prepose` | `std_srvs/srv/Trigger` | welded 工作台版本的按钮预备位 |
| `/elf3/bimanual/cancel` | `std_srvs/srv/Trigger` | 取消旧按钮预备位任务 |

关闭 `/elf3/seated/balance/enable` 不停止触觉数据发布，只将 QP 腰腿修正严格置零，用于 PD/QP 对照实验。

## 11. 相对笛卡尔规划服务

服务：

```text
/elf3/seated/cartesian/plan_relative
```

类型：

```text
bxi_seated_interfaces/srv/PlanArmsRelative
```

定义：

```text
bool move_left
geometry_msgs/Vector3 left_delta_m
bool move_right
geometry_msgs/Vector3 right_delta_m
float32 duration_sec
---
bool valid
uint64 plan_id
string error_code
string message
geometry_msgs/Pose left_target_torso
geometry_msgs/Pose right_target_torso
string path_type
float32 estimated_duration_sec
```

坐标契约：

- 增量单位为 m。
- 增量轴采用请求时 `torso_link` 坐标系。
- 目标位置等于请求时末端位置加增量。
- 目标姿态保持请求时末端姿态。
- 每只手增量模长不能超过 `0.15 m`。
- `duration_sec == 0` 表示自动估算。
- 手动持续时间范围为 `[1, 10] s`。

规划契约：

- 服务调用只规划和更新标记，不发送电机命令。
- 新请求原子替换旧计划，旧 `plan_id` 立即失效。
- 首先尝试 5 mm 采样的笛卡尔直线路径。
- 直线路径失败后尝试世界坐标 `z=0.85 m` 的抬升—平移—下降路径。
- `path_type` 为 `direct` 或 `clearance`。
- 障碍物膨胀 margin 默认 `0.02 m`。
- 检查桌面、桌沿、椅子、身体以及左右臂互撞。
- 规划在独立进程执行，超时默认 `10 s`，避免阻塞 50 Hz 触觉 QP。

实际可能返回的主要错误码：

| 错误码 | 含义 |
|---|---|
| `not_ready` | 状态机、reset、目标或控制模式不允许规划 |
| `balance_invalid` | 确认执行前触觉/QP状态失效 |
| `non_finite_input` | 输入、时长或机器人状态非法 |
| `delta_too_large` | 单手增量超过 0.15 m |
| `ik_failed` | 直线和安全高度候选中的 IK 不收敛或状态非法 |
| `direct_path_collision` | 直线路径与工作区碰撞 |
| `clearance_path_collision` | 安全高度路径与工作区碰撞 |
| `self_collision` | 左右机械臂互撞 |
| `planning_timeout` | 隔离规划器超时或异常 |
| `cancelled` | 用户或安全路径取消 |
| `goal_tolerance` | 执行完成后的末端误差超限 |

直线路径失败后仍会尝试安全高度路径；最终错误信息同时保留两次尝试的错误码和原因。

## 12. 目标预览话题

话题：

```text
/elf3/seated/target_preview
```

类型：

```text
bxi_seated_interfaces/msg/ArmTargetPreview
```

QoS：

```text
reliable + transient_local + depth 1
```

定义：

```text
uint8 HIDDEN=0
uint8 VALID=1
uint8 INVALID=2
uint8 EXECUTING=3
uint8 REACHED=4

std_msgs/Header header
uint64 plan_id
uint8 status
bool left_visible
geometry_msgs/Pose left_pose
bool right_visible
geometry_msgs/Pose right_pose
string reason
```

`header.frame_id` 固定为 `torso_link`。MuJoCo 插件每周期把该目标变换到当前世界坐标，因此躯干小幅运动时标记仍保持相对躯干一致。

显示语义：

| 状态 | 显示 |
|---|---|
| `HIDDEN` | 标记移到场景外 |
| `INVALID` | 红色 |
| `VALID` | 左手青色、右手紫色 |
| `EXECUTING` | 绿色 |
| `REACHED` | 高亮绿色 |

标记的 `contype=0`、`conaffinity=0`、`density=0`，不参与碰撞和动力学。

## 13. 确认执行 Action

Action：

```text
/elf3/seated/cartesian/execute_plan
```

类型：

```text
bxi_seated_interfaces/action/ExecuteArmPlan
```

定义：

```text
uint64 plan_id
---
bool success
string error_code
string message
float32 left_position_error_m
float32 right_position_error_m
float32 left_orientation_error_deg
float32 right_orientation_error_deg
---
string phase
float32 progress
float32 support_margin_m
float32 base_tilt_deg
float32 max_arm_tracking_error_rad
```

Goal 只接受当前最新且有效的 `plan_id`。

接受前条件：

- `support_mode == contact`
- `balance_controller == tactile_qp`
- reset 已结束
- 状态为 `cartesian_ready`
- QP 已启用
- 四块触觉接触有效
- `qp_status` 为 `solved` 或 `solved_inaccurate`
- 没有其他 reset、按钮或双臂任务运行

接受后从当前机器人状态重新规划到已经显示的固定目标位姿。重规划失败时不发送电机目标。

完成容差：

```text
位置误差 <= 0.01 m
姿态误差 <= 5 deg
```

## 14. 笛卡尔辅助接口

| 接口 | 类型 | 语义 |
|---|---|---|
| `/elf3/seated/cartesian/ready` | `std_srvs/srv/Trigger` | `seated_hold -> cartesian_ready` 并清除旧预览 |
| `/elf3/seated/cartesian/stop` | `std_srvs/srv/Trigger` | 取消动作、保持当前双臂并退出 ready |
| `/elf3/seated/cartesian/clear` | `std_srvs/srv/Trigger` | 只清除预览；运动中拒绝 |
| `/elf3/seated/cartesian/cli_heartbeat` | `std_msgs/msg/Empty` | CLI 存活心跳 |

官方 CLI 每 `0.5 s` 发布一次心跳。预览存在且超过 `5 s` 没有心跳时，控制器只清除预览，不改变机械臂状态。

## 15. 笛卡尔状态机

```text
seated_hold
  -- cartesian_ready_event -->
cartesian_ready
  -- execute accepted -->
cartesian_motion
  -- completed -->
cartesian_ready

cartesian_ready
  -- stop -->
seated_hold

cartesian_motion
  -- cancel/fault -->
seated_hold or safe hold
```

CLI 语义映射：

| CLI | ROS 行为 |
|---|---|
| `1` | 调用 `cartesian/ready` |
| `l/r/b ...` | 调用 `plan_relative` |
| `go` | 发送最新 `plan_id` Action goal |
| `clear` | 调用 `cartesian/clear` |
| `!` | 取消 Action 并调用 `cartesian/stop` |
| `2` | stop 后调用 `/elf3/seated/soft_reset`；平滑回臂但不写基座和腰腿状态 |
| `hard` | stop 后调用 `/elf3/seated/reset`；用于故障恢复的完整 MuJoCo reset |
| `quit` | 退出 CLI；不关闭仿真 |

## 16. 实验外力接口

话题：

```text
/elf3/seated/experiment/wrench
```

类型：

```text
geometry_msgs/msg/WrenchStamped
```

语义：

- `header.frame_id` 应为世界坐标系；`wrench` 中携带力/力矩。
- 默认施加到 `torso_link`。
- 命令新鲜度超过 `0.15 s` 后插件自动清零外力。
- 普通仿真中没有持续发布者时不产生外力。

## 17. 安全故障码

坐姿状态中的主要 `fault_code`：

| 故障码 | 条件 |
|---|---|
| `non_finite_state` | 关节或基座状态含 NaN/Inf |
| `state_timeout` | 执行器状态超时 |
| `tactile_timeout` | 四路触觉最大年龄超过 0.20 s |
| `tactile_contact_lost` | 任一座面/脚底接触失效 |
| `support_margin` | 支撑裕量小于 0.005 m |
| `lower_body_error` | 腰腿跟踪误差超限 |
| `contact_tilt` | contact 模式倾角超限 |
| `base_displacement` | 基座离开 reset 参考位置过远 |

关键安全阈值：

```text
触觉超时             0.20 s
最小支撑裕量         0.005 m
笛卡尔执行最大倾角   5 deg
笛卡尔执行最大基座位移 0.02 m
双臂最大跟踪误差     0.15 rad
规划/执行暂停恢复窗口 0.30 s
```

故障时：

- 双臂任务停止或保持。
- 腰腿触觉 QP 尽可能继续运行。
- 不在运行中启用/解除 MuJoCo weld。
- 不自动切换到零力矩状态。

## 18. 主要配置入口

文件：

```text
src/bxi_example_py_elf3/config/seated_environment.yaml
```

配置块：

| 块 | 内容 |
|---|---|
| `chair` | 椅子尺寸、位置、摩擦和显示 |
| `workcell` | 桌子、按钮、中央区域、双臂规划参数 |
| `robot` | 浮动基座和 29 关节坐姿 |
| `pelvis_contact` | 简化臀部碰撞体 |
| `foot_contacts` | 左右脚底接触体 |
| `support` | welded 参数 |
| `control` | 腰腿 PD 缩放 |
| `tactile` | 阵列、阈值、滤波、频率和可视化 |
| `balance` | 50 Hz QP 的权重、增益和限制 |
| `experiment` | 手部负载和躯干扰动 |
| `reset` | 回臂与坐姿 reset 时序 |
| `safety` | 超时、倾角、位移和跟踪误差限制 |

修改 YAML 后需要重新启动 Launch；场景 MJCF 在启动时由
`seated/environment.py` 生成。

## 19. 关键源码索引

| 文件 | 职责 |
|---|---|
| `bxi_example_demo.py` | 主节点、reset、命令合成、安全与状态发布 |
| `robot_states.py` | 状态机行为（含坐姿保持、笛卡尔运动和回臂） |
| `seated/config.py` | 29 关节标准顺序与坐姿 YAML 顶层校验 |
| `seated/environment.py` | 生成椅子、桌面、触觉、标记和插件 MJCF |
| `seated/reset.py` | reset 接触门控和 QP 平滑恢复 |
| `seated/tactile/node.py` | 原始触觉到 JSON 接触状态 |
| `seated/tactile/estimator.py` | 滤波、CoP、接触区域和有效性 |
| `seated/balance/controller.py` | 触觉导纳与腰腿速度 QP |
| `seated/balance/kinematics.py` | CoM、支撑多边形和腰腿雅可比 |
| `seated/balance/experiment.py` | 可复现 PD/QP 外力实验 |
| `seated/arms/kinematics.py` | 双臂 FK 和 6D DLS IK |
| `seated/arms/planner.py` | 路径采样、IK、碰撞检查和同步规划 |
| `seated/arms/trajectory.py` | 全局 B 样条与 minimum-jerk 时间律 |
| `seated/arms/dynamics.py` | MuJoCo 逆动力学前馈 |
| `seated/arms/runtime.py` | 服务、Action、预览生命周期和执行安全 |
| `seated/arms/cli.py` | 人工预览/确认客户端 |
| `seated/arms/demo.py` | 自动双臂验证与 CSV/JSON 记录 |

插件源码：

```text
src/mujoco_tactile_sensor_plugin/src/tactile_sensor_plugin.cpp
src/mujoco_tactile_sensor_plugin/src/target_preview_plugin.cpp
src/mujoco_tactile_sensor_plugin/src/seated_disturbance_plugin.cpp
```

接口源码：

```text
src/bxi_seated_interfaces/msg/ArmTargetPreview.msg
src/bxi_seated_interfaces/srv/PlanArmsRelative.srv
src/bxi_seated_interfaces/action/ExecuteArmPlan.action
src/mujoco_tactile_sensor_plugin/msg/TactileSensorData.msg
```

## 20. 已验证基准

已记录的 10 N 躯干 `+X` 推力、持续 `0.8 s`、每组 3 次实验：

```text
倾角变化 RMS：
  PD          0.718 deg
  tactile QP  0.506 deg
  改善        29.56%

恢复末段残余倾角：
  PD          0.485 deg
  tactile QP  0.084 deg
  改善        82.74%
```

原始数据：

```text
experiment_results/verified_20260721_10N/
```

判据：

```text
summary.json -> aggregate.effect_verified == true
```

## 21. 迁移注意事项

- 只迁移源码、配置、接口定义和实验数据。
- `build/`、`install/`、`log/` 和插件 `.so` 必须在目标 Ubuntu 重新生成。
- 目标环境需要能运行原始 `bxi_rl_controller_ros2_example`。
- 当前插件 ABI 目标为 MuJoCo 3.5.0、ROS 2 Humble。
- 不要用新版 `pip numpy` 覆盖 Ubuntu/ROS 使用的兼容 NumPy/SciPy 组合。
- 若接口行为与本文档不一致，以接口定义文件和源码为最终依据。
