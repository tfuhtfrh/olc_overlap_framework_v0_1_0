# 开发时用过的临时脚本（2026-12-03，未整理）

为了不丢东西才存进来的。**不维护**：机器上的路径已经换成相对路径和环境变量，语法都检查过，但只抽了几个实际重跑。
整理过、有记录的版本在上一级目录（`diag/`、`cbs1190/`、`check_*.py`、`test_*.py`），优先用那里的。

路径约定：

- 程序目录：按脚本所在位置往上两级找（就是 `mimo/`）。
- complex144 数据集：默认用本仓库的 `test_data/CHM13/CHM13_complex144`，也可以用环境变量 `C144` 指定。
- 输出目录：环境变量 `SCRATCH`，默认当前目录。
- 少数脚本从命令行拿路径（开头的注释或 `sys.argv` 里能看出来）。

## `complex144_dev/`

做“两条链连在一起的图”时在 complex144 上的各种试验。

| 脚本 | 做什么 |
| --- | --- |
| `c144_mirror_check.py` | 两条链的图是不是严格镜像对称、两条链之间有多少边。输出在 `logs/c144_mirror_check.json` |
| `c144_orientation_check.py` | 能不能给每个 read 定一个朝向，让图分成两份互为镜像的图。输出在 `logs/c144_orientation_check.log` |
| `c144_full_try.py` | 朝向分配加两条链模式的压缩，第一次跑通用的 |
| `c144_full_diag.py`、`c144_full_why.py` | 哪些顶点没能隐藏、原因是成环还是证书不过 |
| `c144_full_reflabel.py` | 用参考路径的朝向当标签时压缩成什么样 |
| `c144_full_direct.py` | 不压缩直接解，做对照 |
| `c144_full_lp.py` | 线性松弛的上界，压缩前后各是多少、松在哪里 |
| `c144_full_solvelog.py`、`c144_nopresolve.py` | 带求解器日志的求解；关掉预处理的对照 |
| `c144_single_strandmode.py` | 单链图上，两条链模式和原来的压缩是否一样 |
| `describe_selection.py` | 单链图上选了哪些隐藏块，入口、出口各在参考路径的什么位置 |
| `dbg_family.py`、`dbg_milp.py` | 查 MILP 和暴力搜索不一致的随机实例：逐族去掉约束、找最小的矛盾约束集 |
| `bidirected_milp_check.py` | 双向图那条线的压缩结果交给这里的 `solve_milp` 求解，做交叉核对。需要另一个分支上的 `bidirected/` 目录（或用环境变量 `BIDIRECTED` 指定） |

## `cbs1190_dev/`

| 脚本 | 做什么 |
| --- | --- |
| `prof.py` | 压缩过程的性能分析：`python prof.py <mimo 目录> <图> <限时秒数>` |
| `reg_a.sh`、`reg_b.sh` | 证书改成按位运算、加上“只隐藏划算的块”之后各跑的一组回归测试 |
| `rerun_dense.sh` | 那个 600 秒内没证明出最优的稠密窗口，改用 3,000 秒重跑 |
| `wait_windows.sh` | 等窗口对照跑完后汇总 |

数据文件不在仓库里，`GRAPH` 要指向 CBS1190 主分量的 graphml。

## 没有放进来的

开发时还有十几个脚本是直接调用合作者的程序、或者读合作者数据文件原始格式的，内容和那套程序分不开，没有公开。
