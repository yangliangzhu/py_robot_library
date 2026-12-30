# py_robot_library

Python 机器人运动学库：DH 参数、正逆运动学、Jacobian 与几何工具，NumPy 与 CasADi 两套后端可互换。

本库的 C++ 对应实现是 [robot-model-cpp](https://gitee.com/yangliangzhu_rob/robot-model-cpp)，两者实现同一套算法、互为交叉校验。Gitee 上的 README 讲的是这套**库**；本仓库（GitHub）是**逆解分支结构研究**的主场，库本身在这里只作配角。

## 逆解分支结构研究

**《机械臂解析逆运动学研究手册》**　[交互版 HTML](study/summary/handbook/index.html) · [完整 PDF](study/summary/handbook/SR5.pdf) · [可打印记录表](study/summary/handbook/SR5-worksheet.pdf) · [本地预览方法](study/summary/README.md)

**同一台珞石 SR5，为什么一般位姿没有通用根式解，法兰竖直时却能手算出十二组构型？** 关键在于长 136 mm 的腕部偏置始终垂直于末轴。末轴竖直时，偏置的高度差必须为零，几何方程分成两类可以分别闭式求解的情形。

| 想做什么 | 从这里开始 |
|---|---|
| 跟着算出一个完整目标的 12 组解 | [研究复盘](study/summary/06-sr5-closeout.md) · [切换构型看图](study/summary/sr5-vertical.html) |
| 判断另一台机械臂能否解析求解 | [解析 IK 研究 SOP](study/summary/07-analytical-ik-sop.md) · [复制研究记录表](study/summary/08-ik-template.md) |
| 复核十六次消元、几何群与两个 16 解样本 | [精确证明](study/summary/05-sr5-geometric-group.md) · [交互推导](study/summary/sr5-proof/index.html) |
| 查分支连通、指定路径、参数延拓与更正记录 | [研究索引和复现命令](study/summary/README.md) |

**固定原版 SR5，一般完整位姿。** 算术群与几何群均为 $S_{16}$，通用根式公式连一个分支也无法给出。研究求解器 [sr5_algebraic.solve](study/sr5_algebraic.py) 用数值求根与几何回代，无需关节初猜。旧回路实验改变了机械尺寸，固定臂的证明由 exp76、exp77 独立完成。

**法兰末轴竖直，绕轴角也给定。** 先撤掉基座与工具变换。非退化、按整周去重的合限孤立解上界在 SR5 为 12 组，在 v2 为 8 组。两者均有达到上界的目标。一般数值求解和竖直闭式求解共用研究入口。

**构型之间如何切换。** 同一关节域中 `det J` 异号足以排除无奇异连通。同号仍需构造并检查路径。规定末端曲线后，还要逐个起点检查能跟踪多远。单个位姿的解数不能回答这两个问题。

### 研究约定

[`study/`](study/) **只 import 库、绝不修改库**；每个实验都是可运行的模块（`python3 -m study.<module>`，位于 pytest 的 `testpaths` 之外），新实验编号先在 [`study/collab/QUESTIONS.md`](study/collab/QUESTIONS.md) 注册，每个论断都附上产生它的命令与实测数字，**失败与撤回照记不删**。

## 功能特性

- **DH 参数** —— 改进型（MDH）与标准型（SDH）两种约定，支持单位换算与逐机器人 YAML 描述。
- **正运动学** —— 由关节位置求末端位姿，两套后端都支持。
- **Jacobian 与 Hessian** —— CasADi 后端解析求导；NumPy 实现则在测试套件里与数值导数对照校验。
- **逆运动学** —— 四种求解器：阻尼最小二乘、冗余臂零空间求解器、单步伺服求解器，以及实验性的 QP 求解器。
- **可操作度** —— Yoshikawa 指标及其梯度，供冗余子任务使用。
- **两套后端** —— `RobotModelNumpy` 每次调用都现场计算稠密数组；`RobotModelCasadi` 把运动学、Jacobian 与各阶导数一次性编译好。
- **几何工具** —— 旋转矩阵、RPY 角、四元数与齐次变换。

## 环境要求

- Python >= 3.9
- [NumPy](https://numpy.org/) >= 1.21
- [CasADi](https://web.casadi.org/) >= 3.6
- [PyYAML](https://pyyaml.org/) >= 6.0

## 安装

```bash
git clone https://gitee.com/yangliangzhu_rob/py_robot_library.git
cd py_robot_library

# 可编辑安装走 PEP 660，需要 pip >= 23。
python -m pip install --upgrade pip
pip install -e .
```

开发时把测试与代码检查工具一并装上：

```bash
pip install -e ".[dev]"
```

## 快速开始

```python
import numpy as np

from model import IkType, ModelFactory

# 在 NumPy 后端上构建一台 7 自由度珞石 ER3。
robot = ModelFactory.create("er3", backend="numpy", ik_type=IkType.IK_STANDARD)
print(robot.num_dof)  # 7

# 正运动学与几何 Jacobian。
q = np.zeros(robot.num_dof)
pose = robot.fk(q)
jacobian = robot.jacobian(q)

# 逆运动学：给定目标位姿，从种子构型出发求解。
target = robot.fk(np.radians([10, 20, -15, 30, 5, -25, 40]))
solution, success = robot.ik(q, target)
assert success
print(np.allclose(robot.fk(solution), target, atol=1e-4))
```

## 使用说明

### 构建模型

`ModelFactory.create(name, backend=..., ik_type=...)` 会在 `model/configs/` 里查找机器人描述，返回一个配置好的模型。

| 名称 | 机器人 | 自由度 | 参数形式 |
|------|-------|-----|------------|
| `sr5` | ROKAE xMate SR5 | 6 | matrix |
| `sr5_v2` | ROKAE xMate SR5，限位收紧 | 6 | matrix |
| `er3` | ROKAE xMate ER3 | 7 | MDH |
| `er3_v2` | ROKAE xMate ER3，展开的 DH | 7 | MDH |
| `er3_sdh` | ROKAE xMate ER3 | 7 | SDH |
| `er3_plus` | ROKAE xMate ER3 Plus | 7 | MDH |
| `nerv_er3` | nerv ER3 | 7 | MDH |
| `aubo_c5` | AUBO C5 | 6 | MDH |
| `franka` | Franka Emika Panda | 7 | MDH |

两套后端都可用：

```python
from model import ModelFactory

numpy_robot = ModelFactory.create("er3", backend="numpy")
casadi_robot = ModelFactory.create("er3", backend="casadi")
```

两者给出的运动学在浮点精度内一致；CasADi 后端另外提供精确导数，编译表达式构建完成后速度更快。

### 手写机器人描述

```python
import numpy as np

from model import Dh, IkType, RobotModelNumpy, get_matrix_list

dh = Dh(
    [
        # [d, alpha, a, theta]
        [0.150, 0.0, 0.0, 0.0],
        [0.0, -np.pi / 2, 0.0, 0.0],
        [0.0, np.pi / 2, 0.0, 0.0],
        [0.610, -np.pi / 2, 0.0, 0.0],
        [0.0, np.pi / 2, 0.0, 0.0],
        [0.110, -np.pi / 2, 0.0, 0.0],
    ],
    dh_type="mdh",
)

config = {
    "param": dh,
    "lower": np.radians([-170, -120, -170, -170, -120, -170]),
    "upper": np.radians([170, 120, 170, 170, 120, 170]),
}

robot = RobotModelNumpy()
robot.build("dh", IkType.IK_STANDARD, config)
```

一台机器人由一条有序变换列表 `Ms = [base, link_1, ..., link_n, tool]` 描述。`get_matrix_list` 从 DH 表构造它；`"mat"` 布局则直接传入各连杆变换。

### 逆运动学

| `IkType` | 行为 |
|----------|-----------|
| `IK_STANDARD` | 带自适应步长回退的阻尼最小二乘；约束完整位姿。 |
| `IK_NORMAL` | 同上，但放松工具偏航角，有助于 7 自由度臂收敛。 |
| `IK_NULL` | 约束完整位姿，并在 Jacobian 零空间里加一个冗余子任务：先避开关节限位，再最大化可操作度。 |
| `IK_NULL_NORMAL` | `IK_NULL` 的放松偏航角版本。 |
| `IK_NAIVE` | 只做一步阻尼最小二乘；用在伺服回路里。 |
| `IK_QP` | 实验性的单步 QP 形式。 |

所有求解器调用签名相同，返回 `(joint_positions, success)`：

```python
from model import IkType, ModelFactory

robot = ModelFactory.create("er3", backend="casadi", ik_type=IkType.IK_NULL)
solution, success = robot.ik(seed, target_pose)
```

逆解是迭代且依赖种子的：请传入接近预期解的构型。`IK_NORMAL` 与 `IK_NULL_NORMAL` 两个变体只在位置上收敛，按设计不匹配目标偏航角。

### 工具变换

`set_tool` 在法兰上安装可互换工具。它替换上一件工具，而不是在其上叠加。

```python
tool = np.eye(4)
tool[2, 3] = 0.1  # 沿工具 Z 轴 10 cm
robot.set_tool(tool)
robot.set_tool(np.eye(4))  # 再把它卸掉
```

### 几何工具

```python
import numpy as np

from tools.geometry import nervCartToAffine, quat2rot, rot2quat, rot_x, rpy2rot

rot_x(np.pi / 2)                      # 绕 X 轴的 3x3 旋转
rpy2rot([0.1, 0.2, 0.3])              # ZYX 复合，弧度
quat2rot([1, 0, 0, 0])                # [w, x, y, z] -> 3x3
rot2quat(np.eye(3))                   # 3x3 -> [w, x, y, z]

# nerv 笛卡尔位姿为 [x, y, z, rx, ry, rz]，单位是毫米与度。
nervCartToAffine([100.0, 200.0, 300.0, 0.0, 0.0, 90.0])
```

## 测试

测试套件使用 [pytest](https://pytest.org/)：

```bash
pip install -e ".[dev]"

pytest                      # 全量套件
pytest tests/test_ik.py     # 单个文件
pytest -k manip             # 按名字筛选
```

模型层测试在两套后端上都做了参数化，因此 NumPy 与 CasADi 实现一旦出现分歧，构建就会失败。Jacobian 与可操作度梯度都是与数值导数对照校验的，而不是与存档的参考值比较。

各机器人模型的几何回归数据放在 `test_data/*.npz`，由 `tools/generate_test_data.py` 重新生成。

## 代码检查

```bash
ruff check .        # 检查
ruff check --fix .  # 应用安全修复
```

## 项目结构

```
py_robot_library/
├── model/                  # 包：机器人模型与运动学
│   ├── __init__.py         # 公开 API
│   ├── dh_param.py         # DH 表与连杆变换
│   ├── ik_type.py          # IkType 枚举
│   ├── ik_solver.py        # IK 求解器 + 求解器工厂
│   ├── ik_srs.py           # S-R-S 型 7 自由度臂的解析逆解
│   ├── mrobotics.py        # 旋量法刚体辅助函数
│   ├── robot_model_base.py # 共用的模型配置逻辑
│   ├── robot_model_numpy.py
│   ├── robot_model_casadi.py
│   ├── model_factory.py
│   ├── common.py           # 向后兼容的聚合出口
│   └── configs/            # 逐机器人 YAML 描述
├── tools/                  # 几何辅助函数与独立脚本
├── study/                  # 逆解分支结构研究（见上文对应章节）
│   ├── summary/            #   零上下文导读：5 篇文档 + 5 张实测图
│   ├── doc_figures.py      #   用实测数据重画 summary 的 5 张图
│   ├── taskspace.py        #   沿任务路径提升整条纤维（诞生、fold、护栏）
│   ├── chamber.py          #   关节空间里的保间隙见证走法
│   ├── sr0.py              #   可解邻机的闭式求解器
│   ├── cuspidal3r.py       #   3R 基准臂（cuspidal，且有 cusp）
│   ├── exp*.py             #   各号实验，编号登记在 collab/QUESTIONS.md
│   ├── NOTES.md            #   详细日志，含撤回
│   ├── REPORT.md           #   十分钟中文简报
│   ├── paper.typ/.pdf      #   学术版
│   └── collab/             #   双人协作记录：问题清单、轮次日志、往来信件
├── tests/                  # pytest 套件
└── test_data/              # 几何回归数据
```

## 约定

- 除函数另有说明外，角度一律用弧度。
- 旋转矩阵为 3x3；齐次变换为 4x4。
- 四元数为 `[w, x, y, z]`。
- RPY 角为 `[roll, pitch, yaw]`，对应 ZYX 复合
  `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`。
- 关节限位一律以弧度存储，不论配置文件里声明的是什么单位。
- `study/` 属于探索区：可以 import 库，但绝不修改库。实验都是 `python3 -m study.<module>` 形式的模块，
  新实验编号先到 `study/collab/QUESTIONS.md` 注册，结论写在 `study/NOTES.md` / `study/REPORT.md`。
  失败与撤回照记不删。

## 贡献

欢迎贡献。提合并请求之前，请先读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[MIT](LICENSE)
