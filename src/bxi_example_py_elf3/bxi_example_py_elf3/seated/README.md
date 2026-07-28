# 坐姿控制代码结构

坐姿实现按职责拆分如下：

```text
seated/
├── config.py            # 关节顺序和坐姿 YAML 校验
├── environment.py       # MuJoCo 场景生成
├── reset.py             # reset 接触门控和 QP 平滑恢复
├── arms/
│   ├── kinematics.py    # ELF3 双臂 FK/IK
│   ├── planner.py       # 带碰撞检查的笛卡尔规划
│   ├── trajectory.py    # 全局平滑关节轨迹
│   ├── dynamics.py      # MuJoCo 逆动力学前馈
│   ├── runtime.py       # ROS service/action/预览生命周期
│   ├── cli.py           # 人工遥控客户端
│   └── demo.py          # 可复现双臂验证程序
├── balance/
│   ├── controller.py    # 触觉导纳与约束 QP
│   ├── kinematics.py    # 全身 CoM/支撑几何
│   └── experiment.py    # PD/QP 扰动对照实验
└── tactile/
    ├── estimator.py     # 滤波、力、CoP 和有效性
    └── node.py          # 原始触觉到融合接触状态
```

依赖方向必须保持从左到右，纯算法模块不能反向依赖 ROS 节点：

```text
config -> environment
  ├── arms.kinematics -> arms.planner -> arms.runtime
  └── balance.kinematics -> balance.controller

tactile.estimator -> tactile.node
```

`bxi_example_demo.py` 是组合入口，负责把原机器人控制器与上述坐姿组件接在
一起；`robot_states.py` 继续集中声明状态行为，保证现有自动发现机制不变。后续
新增算法应放进对应的 `seated/` 子模块，不应继续把 IK、碰撞检测、轨迹或 QP
公式写进主节点。

内部整理时，以下公共接口必须保持稳定：

- ROS topic、service 和 action 名称；
- launch 参数；
- `ros2 run` 的 console command 名称；
- `config/seated_environment.yaml` 的字段契约。
