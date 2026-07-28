# ELF3 坐姿触觉 QP 已验证 A/B 实验（2026-07-21）

## 结论

在同一 MuJoCo 模型、同一初始坐姿、同一四块触觉阵列和同一外力下，
触觉 QP 相对纯坐姿关节 PD 明显降低了躯干倾角变化，并显著改善了卸载后的
姿态恢复：

| 指标（3 次均值） | 纯 PD | 触觉 QP | 改善 |
|---|---:|---:|---:|
| 倾角变化 RMS | 0.718 deg | 0.506 deg | 29.56% |
| 倾角变化峰值 | 2.134 deg | 1.881 deg | 11.86% |
| 恢复末段残余倾角 | 0.485 deg | 0.084 deg | 82.74% |
| 基座位移峰值 | 14.78 mm | 14.12 mm | 4.46% |
| 接触有效率 | 100% | 100% | 无退化 |
| 稳定状态占比 | 100% | 100% | 无退化 |

程序内的预设判据为：倾角 RMS 至少改善 20%、倾角峰值至少改善 10%、
QP 组接触有效率和稳定率均不低于 95%。本次结果为
`effect_verified: true`。

这不是“只有 QP 才不会倒”的实验：10 N 档位下纯 PD 也没有倾倒。
本次验证的是，在不靠 weld 的纯接触坐姿中，触觉闭环确实产生了可测、可重复的
腰腿修正，并改善了抗扰与恢复，而不是仅仅运行了一个没有作用的插件。

## 实验条件

- 系统：WSL Ubuntu 22.04、ROS 2 Humble。
- 仿真：MuJoCo 3.5.0，`support_mode:=contact`，不使用躯干 weld。
- 场景：椅子和四块分布式触觉阵列；关闭桌子，避免无关渲染负载。
- 对照变量：
  - `pd`：触觉估计继续运行并记录数据，但 QP 腰腿输出严格为零。
  - `tactile_qp`：触觉导纳加速度级受限 QP 正常输出腰腿修正。
- 扰动：在世界坐标系给 `torso_link` 施加 `+X 10 N`，持续 `0.8 s`。
- 单次时序：复位，稳定 2 s，基线 2 s，推力 0.8 s，恢复 4 s。
- 重复次数：每组 3 次。
- 执行顺序：第 1 次 PD→QP，第 2 次 QP→PD，第 3 次 PD→QP，抵消顺序偏差。
- 外力命令超时：0.15 s。记录程序退出或停止发布后，插件自动将外力清零。

## 单次结果

| 次数 | 控制 | 倾角 RMS (deg) | 倾角峰值 (deg) | 恢复残余 (deg) |
|---:|---|---:|---:|---:|
| 1 | PD | 0.7184 | 2.1160 | 0.4775 |
| 1 | 触觉 QP | 0.4997 | 1.9133 | 0.0705 |
| 2 | PD | 0.7186 | 2.1788 | 0.4780 |
| 2 | 触觉 QP | 0.5174 | 1.8410 | 0.1008 |
| 3 | PD | 0.7168 | 2.1072 | 0.5009 |
| 3 | 触觉 QP | 0.5000 | 1.8886 | 0.0801 |

QP 组最大腰腿修正量均值为 `0.02349 rad`（约 `1.35 deg`）；PD 组为
严格的 `0 rad`。这项记录直接证明两组控制输入确实不同。

QP 组的最小几何支撑裕量为 `70.22 mm`，PD 组为 `72.58 mm`。QP 没有优化
这一指标，而是以约 `2.36 mm` 的裕量变化换取更小的躯干倾角；两组仍远高于
`5 mm` 安全阈值。因此不能声称本次实验改善了支撑裕量。

## 复刻步骤

先完成一次构建：

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
colcon build --merge-install --symlink-install \
  --packages-select bxi_seated_interfaces \
  mujoco_tactile_sensor_plugin bxi_example_py_elf3
```

终端 1 启动纯接触触觉仿真：

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash
ros2 launch bxi_example_py_elf3 example_launch_seated.py \
  support_mode:=contact \
  balance_controller:=tactile_qp \
  workcell_enabled:=false
```

等待日志出现 `seated reset complete` 后，在终端 2 执行：

```bash
cd ~/robot/bxi_rl_controller_ros2_example
source /opt/ros/humble/setup.bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
source install/setup.bash
ros2 run bxi_example_py_elf3 seated_balance_experiment \
  --trials 3 \
  --force-x 10 \
  --baseline 2 \
  --push 0.8 \
  --recovery 4 \
  --settle 2 \
  --output-dir experiment_results/reproduced_10N
```

完成后检查：

```bash
python3 -m json.tool experiment_results/reproduced_10N/summary.json
```

`aggregate.effect_verified` 应为 `true`。若不是，不要只看单次画面，应检查
六个 CSV 中是否存在触觉超时、接触丢失、仿真未实时运行或外部计算负载干扰。

## 原始记录

本机已验证数据位于：

```text
experiment_results/verified_20260721_10N/
├── summary.json
├── trial_01_pd.csv
├── trial_01_tactile_qp.csv
├── trial_02_pd.csv
├── trial_02_tactile_qp.csv
├── trial_03_pd.csv
└── trial_03_tactile_qp.csv
```

CSV 包含每帧的阶段、基座位置、滚转/俯仰、支撑裕量、座面/左右脚力、
接触有效性、QP 状态以及腰腿修正量。`summary.json` 保存参数、每次结果、
均值、标准差和自动判据。
