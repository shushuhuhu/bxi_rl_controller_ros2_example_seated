# ELF3 坐姿稳定与双机械臂运动系统说明

版本：2026-07-27
适用项目：`bxirobotics/bxi_rl_controller_ros2_example`
目标环境：Ubuntu 22.04、ROS 2 Humble、BXI ROS 2、MuJoCo 3.5.0
文档性质：系统实现总结、使用说明与后续开发预留

## 1. 文档目的

本文档完整整理在原有 BXI ROS 2 示例工程上增加的 ELF3 坐姿稳定与双机械臂控制功能，重点说明：

- 该阶段要解决的主要任务；
- 在原始 BXI ROS 2 代码基础上增加和修改了什么；
- 坐姿仿真环境、触觉感知和下肢稳定控制如何工作；
- 单臂和双臂逆运动学、路径规划、轨迹执行与动力学前馈如何工作；
- 预览、确认、停止、软复位和硬复位的完整操作流程；
- 当前实现的能力边界和已知限制；
- 后续在行走、下蹲等已训练动作过程中叠加机械臂动作的可行性与推荐路线。

本文档侧重“系统为什么这样设计、各部分如何配合”。精确的 ROS 2 消息字段和参数契约另见：

- `docs/ELF3_SEATED_TACTILE_INTERFACE_SPEC.md`
- `docs/TACTILE_BALANCE.md`
- `docs/VERIFIED_BIMANUAL_TORSO_MOTION_DEMO_20260721.md`
- `docs/VERIFIED_TACTILE_QP_EXPERIMENT_20260721.md`
- `src/bxi_example_py_elf3/config/seated_environment.yaml`

若文档与当前代码行为不一致，应以接口定义、YAML 配置和源码为准。

## 2. 项目背景与总体目标

原始 BXI ROS 2 示例已经提供：

- ELF3 的 29 关节 MuJoCo 模型；
- 关节、IMU、里程计等反馈；
- `ActuatorCmds` 执行器命令接口；
- 状态机和遥控事件；
- 站立、行走、奔跑、舞蹈等 ONNX 策略；
- MuJoCo 仿真与原子状态重置能力。

原系统主要面向站立和移动动作，不具备完整的坐姿工作环境，也没有以下完整链路：

- 椅子、臀部、脚底和大腿之间的物理接触；
- 分布式座面与脚底触觉；
- 根据支点变化进行坐姿下肢补偿；
- 双手相对笛卡尔目标输入；
- 目标预览后再确认执行；
- 6D IK、碰撞检查和平滑轨迹；
- 机械臂重力及惯性前馈；
- 面向坐姿接触的 reset 和安全状态管理。

本阶段的总体目标是：

> 在不破坏原站立和行走入口的前提下，为 ELF3 增加一条独立的“纯接触坐姿稳定 + 双机械臂笛卡尔操作”控制链。

## 3. 本阶段主要任务

### 3.1 坐姿仿真环境建模

建立一个可以重复生成的 MuJoCo 坐姿场景：

- 启动时直接写入坐姿，不模拟从站立到坐下；
- 加入参数化座面、靠背和四条椅腿；
- 加入骨盆、左右大腿和左右脚底接触体；
- 防止腿部和椅子出现不合理穿透；
- 提供 `welded` 固定基线和 `contact` 纯接触模式；
- 可选择加入桌子、按钮和双臂工作区域；
- 支持给每只手附加实验负载。

### 3.2 坐姿触觉与下肢稳定

为左右座面和左右脚底建立四块分布式触觉阵列：

- 发布每个触觉单元的法向力；
- 对原始数据滤波并计算总力；
- 计算压力中心 CoP 和有效接触区域；
- 判断四块触觉是否全部有效且新鲜；
- 根据触觉和质心状态求解腰腿速度 QP；
- 在双臂运动改变支撑载荷时持续修正下肢。

### 3.3 单臂和双臂笛卡尔操作

完成从末端目标到关节命令的完整流程：

- 左手、右手或双手相对位移输入；
- 保持请求时手部姿态；
- 7 自由度手臂的 6D 阻尼最小二乘 IK；
- 直线路径和安全高度回退路径；
- 关节限位、工作台和双臂互撞检查；
- 左右手同步轨迹；
- 目标预览和人工确认；
- 运动中安全监控、停止和回臂。

### 3.4 轨迹平滑和末端精度

针对早期运行中的机械臂抖动和末端下垂进行优化：

- 用全局 B 样条连接所有 IK 路点；
- 用一个全局 minimum-jerk 时钟完成整段运动；
- 同时生成期望位置、速度和加速度；
- 根据与仿真一致的 MJCF 计算逆动力学前馈；
- 对前馈力矩按执行器范围进行限幅；
- 设置内部到达稳定窗口，避免刚进入误差边界就立即报告成功。

### 3.5 Reset 与安全

区分两种不同目的的复位：

- 软复位：平滑回臂，保留当前基座和下肢状态；
- 硬复位：重新写入基座和 29 关节状态，用于启动和故障恢复。

同时加入触觉、QP、支撑裕量、躯干倾角、基座位移、关节跟踪误差和力矩饱和检查。

## 4. 与原始 BXI ROS 2 的关系

本实现没有重新开发 BXI 底层仿真器，也没有直接替换供应商的 ROS 2 通信层，而是在原有接口上增加坐姿专用功能。

### 4.1 保留的原系统能力

- 原始 ELF3 机器人 MJCF；
- 29 个执行器及其关节顺序；
- `mujoco/simulation` 节点；
- BXI 关节、IMU 和里程计反馈；
- `communication/msg/ActuatorCmds`；
- 仿真状态重置服务；
- 原状态机框架；
- 原站立、行走、舞蹈和恢复策略。

### 4.2 新增的坐姿专用入口

坐姿使用独立 Launch：

```text
src/bxi_example_py_elf3/launch/example_launch_seated.py
```

坐姿启动时明确设置：

```text
/seated_mode = true
/load_motion_models = false
```

因此坐姿入口不会加载行走和舞蹈 ONNX，也不会让移动策略与坐姿双臂控制争夺关节。

### 4.3 原文件的主要修改

| 文件 | 主要修改 |
|---|---|
| `bxi_example_demo.py` | 坐姿模式、触觉/QP组合、双臂运行时、软硬 reset、安全、状态发布和前馈命令合成 |
| `robot_states.py` | 坐姿保持、笛卡尔 ready、笛卡尔 motion 和回臂状态 |
| `example_launch_demo.py` | 整理原仿真启动参数，继续保持站立入口独立 |
| `setup.py` | 注册坐姿主节点、触觉节点、CLI 和实验程序 |
| `package.xml` | 增加坐姿接口、Action、触觉和相关 ROS 2 依赖 |

### 4.4 新增源码结构

```text
seated/
├── config.py              关节顺序和坐姿配置校验
├── environment.py         MuJoCo 坐姿场景生成
├── reset.py               reset 接触门控与 QP 恢复
├── tactile/
│   ├── estimator.py       触觉滤波、力、CoP 和有效性
│   └── node.py            原始触觉到融合接触状态
├── balance/
│   ├── kinematics.py      质心和支撑几何
│   ├── controller.py      触觉导纳与受限速度 QP
│   └── experiment.py      PD/QP 外力对照实验
└── arms/
    ├── kinematics.py      双臂 FK、Jacobian 和 6D IK
    ├── planner.py         笛卡尔路径、IK 和碰撞检查
    ├── trajectory.py      全局平滑关节轨迹
    ├── dynamics.p该阶段要解决的主要任务；
- 在原始 BXI ROS 2 代码基础上增加和修改了什么；
- 坐姿仿真环境、触觉感知和下肢稳定控制如何工作；
- 单臂和双臂逆运动学、路径规划、轨迹执行与动力学前馈如何工作；
- 预览、确认、停止、软复位和硬复位的完整操作流程；
- 当前实现的能力边界和已知限制；
- 后续在行走、下蹲等已训练动作过程中叠加机械臂动作的可行性与推荐路线y        MuJoCo 逆动力学前馈
    ├── runtime.py         ROS 2 服务、Action 和预览
    ├── cli.py             人工遥控终端
    └── demo.py            可复现实验程序
```

另外新增：

```text
src/bxi_seated_interfaces/
src/mujoco_tactile_sensor_plugin/
src/bxi_example_py_elf3/config/seated_environment.yaml
src/bxi_example_py_elf3/config/elf3_seated_state_machine.yaml
```

## 5. 系统总体架构

```text
MuJoCo 物理接触
    │
    ▼
BxiTactileSensorPlugin
    │  四路 TactileSensorData，约 100 Hz
    ▼
elf3_tactile_contact_estimator
    │  滤波、总力、CoP、接触区域、有效性
    ▼
/elf3/seated/contact_state
    │
    ▼
TactileBalanceController
    │  约 50 Hz 腰腿 QP
    ▼
前 15 个关节目标 ──────────────────────────┐
                                           │
CLI / PlanArmsRelative                     │
    │                                      │
    ▼                                      │
独立进程 6D IK + 路径与碰撞检查             │
    │                                      ├──► 最终 29 关节命令
    ▼                                      │
ArmTargetPreview                           │
    │                                      │
    ▼ 用户 go 确认                         │
ExecuteArmPlan                             │
    │                                      │
    ▼                                      │
全局平滑轨迹 + 逆动力学前馈                  │
    │                                      │
    ▼                                      │
后 14 个关节目标 ──────────────────────────┘
                                           │
                                           ▼
                              communication/ActuatorCmds
                                           │
                                           ▼
                                      MuJoCo 执行器
```

## 6. 关节分组与控制权

ELF3 共 29 个执行器，保持原模型顺序不变。

### 6.1 前 15 个腰腿关节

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

控制方式：

```text
welded + none
    坐姿 PD 保持

contact + tactile_qp
    坐姿 PD 基准 + 触觉 QP 小范围修正
```

### 6.2 后 14 个双臂关节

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

控制方式：

- 默认由 `seated_hold` 保持；
- 规划和预览阶段不改变电机目标；
- 只有当前最新计划经过 `go` 确认后，才由平滑轨迹覆盖；
- 软复位时由经过检查的回臂轨迹控制。

最终命令可以概括为：

```text
q_cmd[0:15]  = seated_lower_body_target + tactile_qp_offset
q_cmd[15:29] = arm_hold_target 或 confirmed_arm_trajectory(t)
```

## 7. 坐姿 MuJoCo 环境建模

### 7.1 动态生成而不是复制整套机器人

系统以原始 `elf3_hand.xml` 为基础，在 Launch 时生成临时坐姿 MJCF。生成过程加入：

- 参数化椅子；
- 坐姿基座和关节初值；
- 骨盆、左右大腿和脚底接触体；
- 触觉阵列和可视化格子；
- 双手目标预览标记；
- 可选桌子、按钮和负载；
- 触觉、预览和扰动插件。

这样可以继续复用原始机器人模型，并将场景参数集中保存在 YAML 中。

### 7.2 `welded` 与 `contact`

`welded` 模式将基座固定，适合：

- 检查坐姿和双臂基本功能；
- 排除浮动基座对结果的影响；
- 进行确定性的回归测试。

`contact` 模式不依靠 weld，机器人通过：

- 左右座面接触；
- 左右脚底接触；
- 下肢 PD；
- 触觉 QP；

共同维持坐姿，是正式坐姿稳定实验使用的模式。

### 7.3 碰撞分层

碰撞位按职责分开：

```text
bit 1：普通机器人碰撞体
bit 2：骨盆座面支撑体
bit 4：左右大腿防穿透安全体
```

座面采用：

```text
contype = 0
conaffinity = 6
```

即座面只接受骨盆和大腿支撑体。大腿安全体在正常坐姿下保留约 5 mm 间隙，不分担正常触觉载荷；只有腿向下折叠时才阻止穿透。

四条椅腿启用实体碰撞，场景生成时还会检查脚底高度、骨盆预压和关键几何净空。

## 8. 分布式触觉处理

### 8.1 触觉阵列

| 话题 | 阵列 | 单元数 |
|---|---|---:|
| `/simulation/tactile/seat_left` | 左座面 `8 × 6` | 48 |
| `/simulation/tactile/seat_right` | 右座面 `8 × 6` | 48 |
| `/simulation/tactile/left_foot` | 左脚底 `10 × 4` | 40 |
| `/simulation/tactile/right_foot` | 右脚底 `10 × 4` | 40 |

总计 176 个单元，默认约 100 Hz 发布。

### 8.2 从 MuJoCo 接触到单元力

C++ 触觉插件在发布周期内读取 MuJoCo 接触：

1. 找到属于指定接触体的接触点；
2. 将接触点变换到触觉阵列局部坐标；
3. 判断接触落在哪一个网格单元；
4. 取非负法向力并累加到该单元；
5. 发布所有单元的力、位置和法向。

当前触觉模型主要输出法向力，不是每个单元独立的六维力传感器。

### 8.3 融合状态

触觉估计器执行：

- 一阶低通滤波；
- 单元力阈值去噪；
- patch 总法向力计算；
- CoP 计算；
- 合力和力矩估计；
- 有效单元外接区域计算；
- 接触与消息新鲜度判断。

默认规则包括：

```text
单元滤波力阈值      0.5 N
patch 接触力阈值    2.0 N
消息超时            0.20 s
```

只有四块 patch 都已收到、处于有效接触并且没有超时，才有：

```text
contacts_valid = true
```

## 9. 触觉腰腿 QP

### 9.1 控制目标

QP 只修改前 15 个腰腿关节，目标不是大幅改变坐姿，而是在标称坐姿附近进行小范围稳定补偿。

控制器使用：

- 躯干 roll、pitch；
- 左右座面总力比例；
- 座面 CoP；
- 左右脚底 CoP；
- 全身质心；
- 触觉形成的支撑多边形；
- 上一周期关节速度。

### 9.2 目标函数

可将 QP 简化表示为：

```text
min
    w_com      ||J_com q_dot - v_com||²
  + w_tactile  ||q_dot - v_tactile||²
  + w_posture  ||q_dot - v_posture||²
  + w_smooth   ||q_dot - q_dot_previous||²
```

含义分别为：

- 质心接近支撑边界时，将质心速度指向安全区域；
- 根据触觉压力偏移生成腰腿导纳修正；
- 避免长期偏离原始坐姿；
- 避免相邻控制周期速度突然变化。

约束包括：

```text
关节最大修正量
关节速度上限
关节加速度上限
配置允许的姿态范围
```

### 9.3 与双臂运动的关系

双臂向前运动时：

1. 上肢质心前移；
2. 座面和脚底压力重新分配；
3. CoP 和支撑裕量发生变化；
4. 触觉 QP 调整腰、髋、膝和踝；
5. 尽量保持躯干稳定且四块接触有效。

因此坐姿双臂系统不是“下肢完全不动”，而是允许下肢做受限补偿，减少手臂运动对坐姿稳定性的影响。

## 10. 单臂和双臂逆运动学

### 10.1 任务空间定义

每条手臂有 7 个关节，目标末端位姿有 6 个自由度：

```text
位置：x、y、z
姿态：roll、pitch、yaw
```

由于 7 大于 6，每条手臂存在一个冗余自由度，可用于改善肘部姿态和避开关节限位。

相对目标定义为：

```text
p_target = p_request_time + delta_p
R_target = R_request_time
```

即：

- 位移增量使用请求时的 `torso_link` 坐标系；
- 末端位置在当前值上增加增量；
- 末端姿态保持请求瞬间的姿态。

### 10.2 阻尼最小二乘 IK

IK 根据当前末端误差迭代求解：

```text
delta_q = J^T (J J^T + lambda² I)^-1 e
```

其中：

- `e` 是 3 维位置误差与 3 维姿态误差；
- `J` 是 6×7 雅可比矩阵；
- `lambda` 是阻尼系数；
- `delta_q` 是关节增量。

阻尼项可降低接近奇异位形时的关节速度放大。求解过程中同时检查：

- 位置和姿态收敛；
- 非有限数值；
- 关节上下限；
- 关节限位安全 margin；
- 最大迭代次数。

### 10.3 单臂与双臂

单臂请求只修改一侧目标，另一侧保持。

双臂请求分别计算左右手目标，并在统一的进度参数下生成同步轨迹。双臂同步并不要求两只手的关节角相同，而是要求：

```text
左手进度 s(t) = 右手进度 s(t)
```

这样两只手同时开始、同时到达。

## 11. 路径规划与碰撞检查

### 11.1 规划流程

```text
实时关节状态
    ↓
计算当前双手位姿
    ↓
构造相对目标
    ↓
按约 5 mm 间隔生成笛卡尔路点
    ↓
逐路点求解 IK
    ↓
检查关节限位和碰撞
    ↓
生成双臂关节路径
    ↓
平滑并再次密集验证
```

### 11.2 路径类型

优先尝试：

```text
当前位置 ───────► 目标
```

即 `direct` 直线路径。

直线不可行时尝试：

```text
当前位置
    ↑
安全高度 ───────► 目标上方
                     ↓
                    目标
```

即 `clearance` 抬升—平移—下降路径。

### 11.3 独立规划进程

IK 和碰撞检查可能消耗较长时间，因此规划器在独立进程中运行，并设置超时。

这样即使一次规划需要数秒，也不会阻塞：

- 约 50 Hz 主控制循环；
- 腰腿触觉 QP；
- 执行器命令发布；
- 状态与安全监控。

### 11.4 当前碰撞范围

当前实现已覆盖：

- 关节限位；
- 可选桌面和桌沿；
- 左右机械臂之间的距离；
- 平滑路径是否偏离已验证路径。

当前尚未达到 MoveIt 2 或完整几何规划器的能力。机械臂对躯干、椅子和全部机器人碰撞体的精细碰撞检查仍是后续工作。

## 12. 预览、确认和执行

### 12.1 为什么必须预览

相对位移输入可能出现：

- 坐标方向输错；
- 位移过大；
- IK 无解；
- 关节接近限位；
- 路径与工作区碰撞。

因此系统将“规划”和“执行”分开。

### 12.2 预览阶段

调用 `PlanArmsRelative` 时只会：

- 检查控制器是否 ready；
- 从实时关节状态建立种子；
- 规划路径；
- 生成新的 `plan_id`；
- 发布末端目标标记。

预览阶段不会发送新的双臂电机目标。

### 12.3 确认执行

发送 `ExecuteArmPlan` 前会再次检查：

- 当前计划仍然是最新 `plan_id`；
- 状态为 `cartesian_ready`；
- reset 已完成；
- 四块接触有效；
- QP 已启用并成功求解；
- 没有其他双臂任务；
- 当前机器人状态没有明显变化。

接受后从当前实时状态重新规划到已经显示的固定目标，再进入 `cartesian_motion`。

## 13. 轨迹平滑

### 13.1 早期抖动原因

早期方法在每两个 5 mm 路点之间分别启动一次 minimum-jerk。每段轨迹都会经历：

```text
加速 → 减速到零 → 再加速 → 再减速到零
```

大量内部路点重复出现零速度和零加速度，形成肉眼可见的小幅抖动。

### 13.2 当前方法

当前使用：

1. 一条全局 B 样条连接所有经过验证的 IK 路点；
2. 一个全局 minimum-jerk 时钟推进整条路径。

minimum-jerk 时间缩放为：

```text
s(u) = 10u³ - 15u⁴ + 6u⁵
```

轨迹每个周期同时输出：

```text
q_desired
dq_desired
ddq_desired
```

可以将它理解为：

- IK 路点是一串珠子；
- B 样条是穿过珠子的光滑线；
- minimum-jerk 决定沿这条线如何平顺起步和停止。

平滑后还会重新检查关节限位、碰撞和末端路径偏差，避免样条在路点之间产生危险过冲。

## 14. MuJoCo 逆动力学前馈

### 14.1 为什么仅靠 PD 会下垂

仅使用位置 PD 时：

```text
tau_pd = Kp(q_desired - q) + Kd(dq_desired - dq)
```

机械臂必须先被重力拉出位置误差，PD 才能产生抵抗重力的力矩。因此到达目标后可能出现末端先下降再稳定的现象。

### 14.2 当前前馈

控制器从与仿真一致的动力学 MJCF 读取：

- 连杆质量和惯量；
- 质心位置；
- 当前基座位姿；
- 当前关节位置和速度；
- 期望关节加速度；
- 手部附加负载。

通过 MuJoCo 计算近似：

```text
tau_ff = M(q) ddq_desired + C(q,dq) + g(q)
```

最终双臂命令为：

```text
tau_arm = tau_pd + tau_ff
```

前馈只作用于后 14 个双臂关节。控制器还会根据执行器控制范围限制前馈，确保预测的：

```text
PD 力矩 + 前馈力矩
```

不会超出执行器能力。

## 15. 坐姿状态机

主要状态为：

```text
seated_hold
    │ ready
    ▼
cartesian_ready
    │ execute accepted
    ▼
cartesian_motion
    │ completed
    ▼
cartesian_ready
```

说明：

- `seated_hold`：下肢稳定，双臂保持，不接受笛卡尔执行；
- `cartesian_ready`：允许规划和预览，机器人仍保持；
- `cartesian_motion`：执行已确认轨迹，下肢 QP 继续工作；
- `stop`：取消任务并保持当前双臂；
- 完成后回到 `cartesian_ready`，可继续规划。

如果在 `seated_hold` 直接输入目标，返回 `not_ready` 是状态机拒绝，而不表示 IK 无解。必须先通过 CLI 输入 `1` 或调用 ready 服务。

## 16. Soft Reset 与 Hard Reset

### 16.1 按键 `2`：软复位

软复位目标是：

> 只让双臂平滑回到坐姿初始位置，不重写 MuJoCo 中的基座和下肢状态。

流程：

```text
停止/退出 cartesian 状态
    ↓
检查当前接触和反馈是否安全
    ↓
从当前双臂状态规划回家路径
    ↓
平滑执行并完成精确回臂
    ↓
回到 seated_hold
```

软复位不会增加 `reset_count`，也不会产生基座从当前状态瞬间跳回零位的现象。

### 16.2 `hard`：完整复位

硬复位用于：

- 初始启动；
- 接触或姿态故障；
- 基座已经明显偏离；
- 软复位因支撑不安全被拒绝；
- 需要完全重建标准实验初始条件。

主要阶段：

```text
lock
  ↓
写入基座和 29 关节
  ↓
settle
  ↓
release
  ↓
等待四块触觉、QP、下肢误差和倾角稳定
  ↓
连续稳定至少 0.5 s
  ↓
idle
```

接触建立超时为 10 s。10 s 是失败上限，不是每次都必须等待 10 s，更不是等待 10 分钟。

接触未建立时保持非零 PD，QP 修正被冻结；稳定条件通过后再平滑恢复 QP。

## 17. 安全机制

主要安全检查包括：

- 关节或基座状态出现 NaN/Inf；
- 执行器状态超时；
- 触觉超时；
- 任一座面或脚底接触丢失；
- 支撑裕量过小；
- 下肢跟踪误差过大；
- contact 模式躯干倾角过大；
- 基座位移过大；
- 双臂跟踪误差过大；
- 双臂前馈或总力矩持续饱和。

双臂运动期间，腰腿 QP 尽可能继续工作。安全故障不会自动切换到零力矩，因为失去关节支撑通常会让坐姿更危险。

## 18. ROS 2 公共接口

### 18.1 主要话题

```text
/simulation/tactile/seat_left
/simulation/tactile/seat_right
/simulation/tactile/left_foot
/simulation/tactile/right_foot
/elf3/seated/contact_state
/elf3/seated/status
/elf3/seated/target_preview
/elf3/seated/cartesian/cli_heartbeat
/elf3/seated/experiment/wrench
```

### 18.2 主要服务

```text
/elf3/seated/reset
/elf3/seated/soft_reset
/elf3/seated/balance/enable
/elf3/seated/cartesian/ready
/elf3/seated/cartesian/stop
/elf3/seated/cartesian/clear
/elf3/seated/cartesian/plan_relative
```

### 18.3 Action

```text
/elf3/seated/cartesian/execute_plan
```

Action 用于确认并执行最新 `plan_id`，同时返回：

- 是否成功；
- 错误码；
- 左右手位置误差；
- 左右手姿态误差；
- 执行进度；
- 支撑裕量；
- 基座倾角；
- 最大双臂跟踪误差。

## 19. 推荐运行与操作

### 19.1 启动仿真

Docker 容器中的典型启动命令：

```bash
pkexec docker start -ai bxi-seated-organized-test
```

如果需要从 ROS 2 工作空间直接运行，使用：

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash

ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=contact \
  balance_controller:=tactile_qp \
  workcell_enabled:=false \
  hand_payload_mass_kg:=0.0
```

### 19.2 打开遥控 CLI

容器环境：

```bash
pkexec docker exec -it bxi-seated-organized-test bash -lc '
  source /opt/ros/humble/setup.bash
  source /opt/bxi/bxi_ros2_pkg/setup.bash
  source /workspace-seated/install/setup.bash
  ros2 run bxi_example_py_elf3 seated_arm_cli
'
```

### 19.3 CLI 操作

```text
1
```

进入 `cartesian_ready`。

```text
l 0.08 0.00 0.00 4
```

左手沿 `torso_link +X` 移动 8 cm，计划持续 4 s。

```text
r 0.08 0.00 0.00 4
```

右手执行对应动作。

```text
b 0.08 0.00 0.00  0.08 0.00 0.00 4
```

双手同步前伸 8 cm。

```text
go
```

执行最新有效预览。

```text
!
```

取消当前 Action，保持当前手臂位置并退出 ready。

```text
2
```

软复位：平滑回臂，保留基座和下肢状态。

```text
hard
```

完整 MuJoCo 坐姿复位。

## 20. 当前验证状态

项目内已记录以下验证：

### 20.1 触觉 QP 外力实验

10 N 躯干 `+X` 推力、持续 0.8 s、每组 3 次：

```text
倾角变化 RMS
PD          0.718 deg
tactile QP  0.506 deg
改善        29.56%

恢复末段残余倾角
PD          0.485 deg
tactile QP  0.084 deg
改善        82.74%
```

### 20.2 双臂前伸运动

项目记录中的一组验证条件：

```text
每手负载          0.5 kg
双手位移          torso +X 0.08 m
轨迹时间          4 s
左右位置误差      9.88 / 9.88 mm
左右姿态误差      1.67 / 1.67 deg
最小支撑裕量      69.7 mm
稳定样本          100%
故障码            无
```

这组结果说明双臂运动期间，下肢确实产生了接近 3° 的稳定补偿，同时保持四块接触和有限的躯干姿态变化。

## 21. 当前能力边界

当前实现不包含：

- 真机触觉驱动；
- MoveIt 2；
- 全部机器人几何体的完整自碰撞检测；
- 29 关节统一全身 QP；
- 在线视觉目标识别；
- 抓取、按压和接触力控制；
- 坐姿到站立、站立到坐姿的连续动作规划；
- 行走过程中动态笛卡尔目标跟踪。

特别需要区分：

> 当前坐姿双臂系统已经能完成“坐姿稳定状态下的目标预览、确认和轨迹执行”，但不能直接将同一条预计算关节轨迹无条件复制到行走状态。

## 22. 后续实现预留：行走或下蹲过程中叠加双臂动作

### 22.1 可行性结论

总体结论：

> 可行，但应分为“关节动作叠加”和“动态笛卡尔操作”两个难度完全不同的阶段。

当前工程中已经存在 `withoutarm.onnx`。代码会自动识别其 540 维输入：

```text
54 维单帧观测 × 10 帧历史 = 540 维
```

单帧 54 维由以下部分构成：

```text
角速度                  3
重力方向                3
速度命令                3
前15关节位置           15
前15关节速度           15
前15策略历史动作       15
合计                   54
```

该策略只控制前 15 个腰腿关节，后 14 个双臂关节可以由另一套控制器覆盖。

现有 `ApplauseState` 和 `HelloState` 已经提供了结构性验证：

```text
withoutarm.onnx → 前15个腰腿目标
预录手臂动作/指定手臂目标 → 后14个双臂目标
两者合并 → 29关节命令
```

因此，“下肢策略运行的同时让手臂做动作”在软件架构上已经可行。

### 22.2 不同任务的可行性等级

| 后续任务 | 可行性 | 说明 |
|---|---|---|
| 原地站立时缓慢单臂动作 | 高 | 基座扰动较小，最适合从坐姿模块迁移 |
| 低速行走时预录挥手/鼓掌 | 高 | 当前 `withoutarm` 与手臂覆盖已经采用这一结构 |
| 低速行走时躯干相对目标 | 中高 | 需要实时更新 FK/IK，但目标随躯干移动，问题相对简单 |
| 行走时保持世界固定手部目标 | 中 | 基座持续移动，需要在线重规划和步态相位安全窗口 |
| 下蹲过程中预录手臂动作 | 中高 | 前提是下蹲策略不控制手臂，或提供对应 no-arm 策略 |
| 下蹲过程中精确末端轨迹 | 中 | 躯干高度和姿态快速变化，需要在线 IK 与碰撞检查 |
| 快速行走时大幅非对称负载操作 | 低至中 | 对质心和角动量扰动大，通常需要策略再训练或全身控制 |
| 行走中抓取、推拉外部物体 | 低 | 外力不可忽略，需要力控、接触规划和全身稳定器 |

### 22.3 行走和下蹲不能完全照搬坐姿轨迹的原因

#### 原因一：基座不是静止的

坐姿目标以 `torso_link` 为参考时，躯干只发生小幅变化；行走中躯干持续平移、摆动和旋转。

如果直接播放坐姿预计算关节轨迹：

- 手相对躯干可能近似正确；
- 手在世界坐标中的轨迹会随身体摆动；
- 原先检查过的空间路径可能不再安全。

#### 原因二：手臂会反过来影响步态

手臂具有质量和惯量。大幅、快速或非对称运动会改变：

- 全身质心；
- 躯干角动量；
- 左右脚载荷；
- 摆动腿所需补偿。

`withoutarm.onnx` 的观测不包含后 14 个手臂关节，因此它无法直接“看到”手臂当前姿态。缓慢、轻载、小幅运动通常可以由策略鲁棒性吸收；大幅运动则可能超出训练分布。

#### 原因三：动作策略可能拥有不同的关节控制权

当前已经确认 `withoutarm.onnx` 只控制前 15 个关节。

但其他下蹲、舞蹈或恢复策略可能是 29 关节全身策略。如果策略本身输出双臂，而笛卡尔控制器又覆盖双臂，就会破坏原策略训练时的全身协调。

因此每个动作必须先判断：

```text
策略输出维度
策略观测是否包含双臂
训练时双臂是否参与平衡
运行时允许被覆盖的关节集合
```

当前仓库中没有独立命名的下蹲 ONNX 文件，因此“下蹲 + 双臂笛卡尔操作”尚不能按现有模型直接宣称通过。需要先确认下蹲动作来源，或训练/导出对应 no-arm 版本。

## 23. 推荐的后续系统架构

建议抽象一个与 `seated` 并列的动态双臂覆盖层：

```text
Locomotion / Squat Policy
    │
    └── joints 0..14：腰腿稳定目标

Dynamic Arm Task
    │
    └── joints 15..28：双臂任务目标

State Estimator
    │
    ├── 实时基座位姿
    ├── 躯干速度
    ├── 脚底接触
    └── 步态相位

Safety Supervisor
    │
    ├── 倾角与角速度
    ├── 支撑脚和接触相位
    ├── 关节/力矩余量
    ├── 全身质心变化
    └── 手臂与身体碰撞

Command Composer
    │
    ├── 合并前15和后14关节
    ├── 速度、加速度和力矩限幅
    └── 平滑接管与退出
```

建议新增而不是直接复用坐姿命名：

```text
bxi_example_py_elf3/motion_arms/
├── coordinator.py
├── online_ik.py
├── phase_scheduler.py
├── safety.py
└── runtime.py
```

坐姿已有的以下模块可以复用：

- `arms/kinematics.py`
- `arms/trajectory.py`
- `arms/dynamics.py`
- 部分 `arms/planner.py`
- `PlanArmsRelative` 的目标表达思想
- 预览、plan ID 和显式确认机制

不应直接复用的部分：

- 依赖四块坐姿触觉的 ready 条件；
- 椅子和桌面的固定碰撞环境；
- 坐姿 reset；
- 以近似静止躯干为前提的整段离线执行假设。

## 24. 动态双臂的两种目标模式

### 24.1 躯干相对模式

目标始终相对当前 `torso_link`：

```text
T_world_hand_desired(t)
    = T_world_torso(t) × T_torso_hand_target
```

适合：

- 行走时端着物体；
- 手保持在胸前；
- 行走时挥手；
- 下蹲时让手相对身体前伸。

优点：

- 目标随身体一起移动；
- 对全局定位精度要求低；
- 更容易从现有坐姿接口迁移。

### 24.2 世界固定模式

目标固定在世界坐标：

```text
T_world_hand_desired = constant
```

适合：

- 行走靠近并触碰固定按钮；
- 下蹲时手扶固定支撑物；
- 末端对准环境中的物体。

难点：

- 躯干每周期都在移动；
- 必须在线更新 IK；
- 可能需要修改步态或停步；
- 更容易接近关节限位和碰撞；
- 对定位与环境感知要求更高。

第一阶段建议优先实现躯干相对模式。

## 25. 推荐分阶段实施路线

### 阶段 A：关节动作叠加回归

目标：

- 使用 `withoutarm.onnx` 控制腰腿；
- 使用预录双臂轨迹控制后 14 关节；
- 验证站立、原地踏步和低速行走。

验收：

- 策略和手臂控制权没有冲突；
- 切入和退出无跳变；
- 无摔倒、无持续力矩饱和；
- 手臂轨迹能完整执行。

这一阶段可复用现有鼓掌和挥手状态作为基线。

### 阶段 B：动态躯干相对笛卡尔控制

目标：

- 将当前 6D IK 改成在线滚动求解；
- 每周期使用最新 torso 和关节状态；
- 使用速度/加速度/jerk 限制；
- 根据步态相位调整允许的机械臂速度。

推荐先测试：

```text
原地站立
    ↓
低速直线行走
    ↓
转向
    ↓
下蹲/起身
```

### 阶段 C：稳定性补偿

目标：

- 在线估计手臂运动造成的质心和角动量变化；
- 限制动态双臂任务对下肢策略的扰动；
- 必要时对腰部或速度命令加入小幅 residual。

可选方式：

1. 模型前馈：提前计算手臂质心变化；
2. residual controller：在策略输出外叠加受限补偿；
3. 全身 QP：统一考虑手、质心和接触任务；
4. 重新训练 no-arm 策略，使训练中随机化手臂姿态和负载。

### 阶段 D：世界固定目标和环境交互

目标：

- 引入世界目标和在线目标更新；
- 完整全身碰撞检测；
- 接触前减速和停步；
- 视觉或外部定位；
- 抓取、按压或支撑力控制。

此阶段通常需要 MoveIt 2、全身 QP/MPC 或重新训练的操作型移动策略。

## 26. 建议预留的动态接口

以下为后续建议接口，当前尚未实现。

### 26.1 模式服务

```text
/elf3/motion_arms/enable
```

建议类型：

```text
std_srvs/srv/SetBool
```

语义：

- 只在当前下肢策略声明 `arms_free=true` 时允许开启；
- 开启时从实测双臂状态平滑接管；
- 关闭时平滑交还给原状态或默认双臂姿态。

### 26.2 目标服务

```text
/elf3/motion_arms/plan_relative
```

可以复用 `PlanArmsRelative` 的字段，但需要新增目标参考模式：

```text
TORSO_RELATIVE
WORLD_FIXED
```

为保持现有接口不变，更稳妥的做法是定义新的动态目标接口，而不是修改已有坐姿接口。

### 26.3 状态话题

```text
/elf3/motion_arms/status
```

至少包含：

```text
lower_body_policy
arms_free
reference_mode
gait_phase
support_phase
tracking_error
minimum_joint_margin
torque_margin
base_tilt
task_state
fault_code
```

### 26.4 状态机能力声明

建议每个原动作状态增加能力元数据：经完成从物理环

```yaml
capabilities:
  arms_free: true
  online_cartesian_allowed: true
  world_fixed_allowed: false
  maximum_arm_speed: 0.3
  maximum_payload_each_kg: 0.0
```

控制器必须根据能力声明决定是否允许双臂覆盖，不能仅依据动作名称猜测。

## 27. 动态双臂安全规则建议

初期建议采用保守规则：

- 只允许 `arms_free=true` 的下肢策略；
- 先限制在低速行走；
- 双臂优先采用对称、低速、轻载目标；
- 摆动腿阶段降低机械臂最大加速度；
- 躯干倾角或角速度过大时冻结手臂轨迹；
- 支撑脚异常时回到当前姿态保持，不强制回家；
- 避免在失稳过程中执行长距离回臂；
- 对世界固定任务优先执行“减速—停步—操作”；
- 持续监控执行器力矩余量和手臂对全身质心的影响。

## 28. 后续验证矩阵

建议按以下顺序验证：

| 级别 | 下肢状态 | 双臂任务 | 目标 |
|---|---|---|---|
| 1 | 静止站立 | 单臂小幅关节轨迹 | 验证接管与退出 |
| 2 | 静止站立 | 单臂/双臂躯干相对 IK | 验证动态 IK |
| 3 | 原地踏步 | 对称双臂小幅轨迹 | 验证策略抗扰动 |
| 4 | 低速直行 | 躯干相对双臂目标 | 验证移动执行 |
| 5 | 转向/变速 | 躯干相对目标 | 验证状态变化 |
| 6 | 下蹲/起身 | 预录手臂动作 | 验证控制权拆分 |
| 7 | 下蹲/起身 | 在线笛卡尔目标 | 验证移动基座 IK |
| 8 | 低速行走 | 世界固定目标 | 验证在线重规划 |
| 9 | 动态移动 | 非对称负载 | 压力与鲁棒性测试 |

每一级至少记录：

- 是否完成任务；
- 基座 roll/pitch；
- 足底接触和支撑裕量；
- 关节位置、速度和力矩；
- 双臂末端位置/姿态误差；
- 最大力矩饱和时间；
- 下肢策略推理与主控制频率；
- 碰撞与安全故障码。

## 29. 最终总结

当前坐姿系统已经完成从物理环境到双臂执行的完整闭环：

```text
椅子和接触建模
    ↓
四块分布式触觉
    ↓
CoP、支撑区域和有效性
    ↓
腰腿触觉 QP
    ↓
双臂 6D IK 与碰撞路径
    ↓
预览和确认
    ↓
全局平滑轨迹
    ↓
MuJoCo 逆动力学前馈
    ↓
运动安全、软复位和硬复位
```

其核心设计是明确分离控制权：

```text
前 15 关节负责支撑和稳定
后 14 关节负责机械臂任务
```

这一设计也为后续动态运动提供了基础。仓库中 `withoutarm.onnx` 和现有鼓掌、挥手状态已经证明“下肢策略 + 独立双臂轨迹”的软件结构可行。

下一阶段不应直接把坐姿关节轨迹复制到行走或下蹲，而应在现有基础上增加：

- 动作状态的手臂控制权声明；
- 在线移动基座 IK；
- 躯干相对和世界固定两种目标模式；
- 步态相位和支撑状态约束；
- 手臂质心/角动量扰动补偿；
- 更完整的全身碰撞与动态安全监控。

按“预录关节叠加 → 躯干相对在线 IK → 稳定补偿 → 世界固定操作”的路线推进，可以在保留原有训练策略的前提下，逐步实现边走边操作或下蹲过程中执行机械臂任务。
