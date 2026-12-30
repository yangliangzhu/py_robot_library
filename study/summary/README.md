# 珞石 SR5 逆运动学研究索引

**手册合订版**　[交互版 HTML](handbook/index.html) · [完整 PDF，27 页](handbook/SR5.pdf) · [可打印记录表，4 页](handbook/SR5-worksheet.pdf)

用浏览器直接打开 `handbook/index.html`，即可离线查看十二组构型和根式判定演示。填写研究记录后，请在刷新或关闭页面前导出。

也可以在仓库根目录运行以下命令，访问 [本机预览](http://127.0.0.1:8765/)。服务只提供手册目录，按 `Ctrl+C` 停止前台服务。

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory study/summary/handbook
```

**2026-12-30 收尾**　从关节的几种姿势开始，沿着几何约束推到方程，再区分哪些答案有严格证明、哪些仍依赖数值实验。下表按学习顺序排列，文档编号保留研究发生的顺序。

| 想回答的问题 | 对应材料 |
|---|---|
| 为什么一台没有通用根式解的机械臂，竖直时能直接算出 12 组解 | [06 研究复盘与手算例题](06-sr5-closeout.md) · [交互查看 12 组构型](sr5-vertical.html) |
| 换一台臂，怎么找到类似结构，什么证据才算充分 | [07 解析 IK 研究 SOP](07-analytical-ik-sop.md) · [08 研究记录表](08-ik-template.md) |
| 为什么十六次还不足以判定不可解 | [05 精确消元、群论证明与求解器](05-sr5-geometric-group.md) · [交互推导](sr5-proof/index.html) |
| 怎样从一个起点跟踪指定闭环 | [01 唯一性域与可行弧](01-uniqueness-and-planning.md) · [弧长分布图](figures/fig4_feasible_arcs.png) |
| 改变机械参数，实解和复根分别发生什么 | [02 SR0 和延拓](02-solvability-and-cusp.md) · [03 复回路](03-monodromy-and-nosolvability.md) |
| 研究曾在哪里出错，后来怎样纠正 | [04 早期实验与撤回](04-instruments-and-open-items.md) · [3R 更正与精确构造](../collab/GPT_PHYSICAL_CUSP_THEOREM_20261102.md) |

## 1　结论与证据

| 问题 | 已有结果 | 证据边界 |
|---|---|---|
| 固定原版 SR5，一般完整位姿 | [exp76](../collab/GPT_SR5_ALGEBRAIC_NONSOLVABILITY_20261103.md) 与 [exp77](../exp77_sr5_geometric_group.py) 确定算术群和几何群均为 $S_{16}$，没有通用根式分支 | 固定机械尺寸，改变位姿。不涉及任意超越表达式 |
| 同一目标可以有多少组实解 | 两个相距 1 mm 的有理位姿各有 16 个不同合限实解 | 由实根隔离和区间回代确认，使用原版限位 |
| 法兰末轴竖直向上或向下 | 绕轴角仍指定，两类闭式公式。SR5 至多 12 组，v2 至多 8 组，均可达到 | 非退化、按整周去重的合限孤立解。工具变换要先撤掉 |
| 一般数值求解 | [研究求解器](../sr5_algebraic.py) 不需要关节初猜。[exp78](../exp78_sr5_solver_check.py) 一般与竖直合计 5 万例均找回原构型 | 找回率不证明每次全解。近重根与连续族尤其需要单查 |
| 点对能否无奇异互达 | 行列式异号排除连通。旧报告 14 对采样见证中，exp63 对 seed 0 的 (1, 6) 做了 118/118 段正性检查 | 该折线的下界约 0.004983，未达 0.005。其余点对仍限于采样证据 |
| 能否跟完规定闭环 | exp52 的 10 个起点可跟踪总弧长的 100%、23.2%、30.8% 或 0.9% | 只适用于这条曲线和这些起点，未验证碰撞 |

**直接使用求解器**　调用 `study.sr5_algebraic.solve(model, target)` 得到关节数组列表。需要带分支信息的对象可调用 `study.complete_ik.solve_all(model, target, mode="algebraic", match=1e-7)`。目标是世界系工具的齐次矩阵。`solve_all` 默认仍用 `census`。

## 2　阅读早期材料时要留意的更正

1. **腕部偏置与闭式解。** 0.136 m 偏置排除经典球腕分解。一般根式不可解另有群论证明。早期清零偏置得到的 SR0 是可解对照臂，其实测阶 2 子群本身不足以证明完整群可解。
2. **中间尺寸与固定 SR5。** 延拓参数 $s=0.66,0.70$ 上测过 16 个实解。样本中约 20% 到 30% 的目标在 SR0 上没有种子。第二邻机在 7/7 盲位姿上找到起点，直线延拓仅找回 16/35 组。固定原版 SR5 的 16 解例子见 05。
3. **机械参数回路与目标位姿回路。** [早期对换图](figures/fig5_components.png)中的两个六元分量来自改变机械参数的回路。固定臂的特定复回路验证工作 Gate C 仍未完成。[exp75](../exp75_minimal_group_witness.py) 列出的 15 条提升是待证任务。精确的几何群结论不依赖这些回路。
4. **3R 位置逆解。** 默认 DEFAULT 3R 有四个无奇异连通域，早期无奇异换解见证在采样间穿过奇异面。改第三行 MDH 的 $a=1/10$ 后，[exp74](../exp74_physical_cusp_unfolding.py) 给出了四次可解且能无奇异换解的实例。早期图和论文描述的是当时的认识。
5. **仍待独立研究。** SR5 全局唯一性域划分、退化目标的完备求解、特定复路径的整段认证和七轴自运动连通分量计数均不能从当前结果推出。

## 3　最少复现命令

在仓库根目录执行，使用已安装项目、开发依赖和 SymPy、SciPy 的 Python 环境。保留断言，不用 `-O`。第一组覆盖根式证明、竖直公式、一般求解与回归。

```bash
python3 -B -m study.exp76_sr5_arithmetic_certificate \
  --verify study/exp76_sr5_arithmetic_certificate.json
python3 -B -m study.exp77_sr5_geometric_group
OPENBLAS_NUM_THREADS=1 python3 -B -m study.exp78_sr5_solver_check
python3 -B -m pytest -q -p no:cacheprovider
ruff check --no-cache .
```

exp76 应报告十六次，模 41、43 的因式次数分别为 (16)、(3, 13)。exp77 应匹配 17 个系数，两个目标的 `real_in_limits` 均为 16，`disc_mod_89` 依次为 56、34。exp78 的三组返回分支总数依次为 137643、59473、179564，耗时依机器而变。

第二组复查指定轨迹、整段正性和 3R 尖点。依次查看 10 个起点的可跟踪弧长、118 段的下界、恰为三重根的四次式。

```bash
python3 -B -m study.exp52_feasible_arcs --pose-seed 0
python3 -B -m study.exp63_segment_certificate
python3 -B -m study.exp74_physical_cusp_unfolding \
  --verify study/exp74_physical_cusp_unfolding.json
```

## 4　常用术语

| 术语 | 本研究中的含义 |
|---|---|
| 纤维 | 同一任务目标下全部关节解的集合，可能含连续曲线 |
| 奇异集与临界值 | 任务雅可比降秩的关节集合，以及它在任务空间中的像 |
| 无奇异连通域（aspect） | 关节域中去掉奇异点后得到的一个连通分量 |
| 唯一性域 | 正运动学一一对应的区域。同一个 aspect 可能包含同一目标的多组逆解 |
| 路径提升 | 给定末端路径及初始解，寻找连续的关节路径使 FK 逐点满足目标 |
| fold 与 cusp | 简单折叠处两支局部合并。普通尖点还需检查三重根及非退化条件，投影图相切不足以确认 |
| cuspidal | 存在同一目标的不同逆解，可以通过无奇异关节路径连接 |
| 单值化群 | 沿避开分歧的参数闭路延拓根所产生的置换群。必须指明参数空间，有限条回路通常只给子群 |
| 算术群与几何群 | 分别在有理常数和扩张到代数闭常数后的参数函数域上计算的伽罗瓦群 |

## 5　归档与复核

[实验日志](../NOTES.md)保留假设、反例、撤回和仪器修正。[问题清单](../collab/QUESTIONS.md)用于登记新实验。早期的[简报](../REPORT.md)、[论文 PDF](../paper.pdf)、[抽查记录](../REPRODUCTION.md)和[交接文档](../ONBOARDING.md)供追溯，涉及上述更正时请同时看新证据。可用 `git show e73c2f3:study/summary/README.md` 查收尾前的完整索引和历史命令。
