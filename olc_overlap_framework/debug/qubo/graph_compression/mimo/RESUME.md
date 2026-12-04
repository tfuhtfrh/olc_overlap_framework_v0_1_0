# 接着做：多入多出压缩和两条链压缩（2026-12-03 记）

这份说明是给“换了机器，或者云端容器被回收以后”准备的：东西都在哪、怎么把环境和数据恢复出来、做到哪了。
研究记录以这个公开仓库为准。

## 东西在哪

| 内容 | 位置 |
| --- | --- |
| 程序、测试、结果、总说明 | 本目录（仓库分支 `claude/project-thread-eycdvf`），总说明是 `README.md` |
| CBS1190 上的脚本和记录 | `cbs1190/`、`cbs1190/results/` |
| 清洗后的 CBS1190 加新目标函数（2026-12-04） | `cbs1190_cleaned/`，说明是那里的 `README.md` |
| 开发时的临时脚本 | `dev_scratch/`（未整理，见那里的 `README.md`） |
| complex144 数据 | 本仓库 `test_data/CHM13/CHM13_complex144/` |
| CBS1190 的数据文件、较大的输出 | 不在仓库里，见下面两节 |
| 双向图压缩（另一条线，独立实现） | 分支 `claude/project-thread-tvb3r0` 的 `../bidirected/` |
| 不公开的部分：数据的存放位置、来源和校验值，和合作者程序有关的检查记录，推送前用的扫描脚本 | 项目共享文件夹，入口是其中的 `mimo_compression_private/INDEX.md` |

## 恢复环境

在本目录下：

```bash
python3.13 -m venv venv
venv/bin/pip install -r requirements.txt                                          # networkx 3.7, numpy 2.5.5, scipy 1.18.1
PYTHONHASHSEED=0 venv/bin/python -B test_strand.py 300 1 none brute selfcheck    # 应当 failures = 0
PYTHONHASHSEED=0 venv/bin/python -B test_random.py 300 1                          # 应当 failures = 0
```

选隐藏顶点是启发式，结果依赖集合遍历顺序，复现数字必须固定 `PYTHONHASHSEED=0`。

## CBS1190 的图

数据由合作者提供，不放进仓库。这里用到的只有一个文件：主分量的 graphml（11,224 个顶点、57,530 条弧、5,612 个 read），
边上有 `zero`（目标 A 用）和 `weight_b`（目标 B 用）两个权重属性。
它放在哪、原始数据包的校验值、从原始数据导出它的脚本，都记在共享文件夹的说明里（上表最后一行）。

读下载来的数据时的约定：Python 用 `-I` 跑；需要固定哈希种子时改用 `-P -s` 加干净的环境变量
（`env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 python -B -P -s ...`），脚本和数据放在不同的目录。

## 重新生成 CBS1190 上较大的输出

压缩图（6–48 MB）和朝向标签不在仓库里。共享文件夹里有压缩过的缓存（位置见那边的说明），解压就能用；没有缓存就重新生成，每条约 0.5–1 分钟。
除了统计里的用时字段，结果应当和 `cbs1190/results/` 里的记录相同。

```bash
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 <venv>/bin/python -B -P -s"
G=<yeast_cbs1190_main.graphml 的路径>
$R cbs1190/run_compress.py . $G out/mainA_greedy_min    obj=A                              # 隐藏尽量多
$R cbs1190/run_compress.py . $G out/mainA_greedy_min_sa obj=A size_aware=1                 # 只隐藏划算的块
$R cbs1190/run_compress.py . $G out/mainB_sa            obj=B size_aware=1 strategies=in
$R cbs1190/orientation_local_search.py . $G out/label_ls.json 3                           # 朝向标签（局部搜索）
$R check_walks.py $G --weight zero --lam 1 --compressed out/mainA_greedy_min.compressed.json -n 3000
```

其余记录（结构、对照实验、小分量和窗口的对照）各有脚本，见 `README.md` 里“脚本和记录”的表。

## 往这里推送之前

这个仓库是公开的。不放进来的东西：数据文件、含全部 read 名的压缩图和朝向标签、合作者程序的名字和代码、机器上的路径、个人信息。
推送前用共享文件夹里的扫描脚本把本目录查一遍（用法见那边的说明）。提交信息里不写模型名；没有被要求时不开 PR。

## 这份说明验证过（2026-12-03）

从 GitHub 重新克隆这个分支，按 `requirements.txt` 新建环境：上面两条快速测试都是 0 个失败，`dev_scratch/complex144_dev/c144_single_strandmode.py` 能直接跑。
再用共享文件夹里的图和解压出来的缓存跑 `check_walks.py`（目标 B，抽样 300）：0 个失败，压缩图规模（9,242 个节点、52,631 条边）和 `cbs1190/results/mainB_sa.stats.json` 一致。

## 做到哪了（2026-12-03）

做完的：

- 单链图和两条链连在一起的图上的精确压缩（`mimo_compress.py`、`mimo_strand.py`），随机小图和 complex144 上都和不压缩的最优值一致。
- CBS1190 主分量（11,224 个顶点）：能跑完，能核对的地方都精确，但压缩效果差（只隐藏划算的块时模型小 9%）。
  原因是约 600 个 read 和别的 read 同向、反向的重叠都有，把两条链缠在一起；去掉它们只看一条链，模型能小一半以上。
  数字、原因和核对办法都在 `README.md` 的“大图：CBS1190 主分量”一节。

没做的和没解决的：

- 那约 600 个 read 是什么序列，从图里看不出来，需要看序列或问数据来源。
- 块和它的镜像块之间冲突太多时，成对修正不够用。这是方法本身的限制，没有解决。
- 整个主分量的最优值没有求解器能证明，只做了分块对照和抽样核对。
- 朝向分配的局部搜索（604 个，贪心是 668 个）只在 `cbs1190/orientation_local_search.py` 里，没有并进 `two_face_reads`，因为对压缩结果几乎没有影响。
- 没有接进合作者的整套流程，也没有接 QUBO 求解器；压缩图现在只用 MILP 和暴力搜索解。

## 做到哪了（2026-12-04 补）

- 清洗后的 CBS1190 上重跑了两条链压缩，目标函数换成“不必经过每条 read”的那一个：模型小 95.2%，25 块全部解到最优，
  对照 S288C 参考的段数、错连、覆盖都有记录。脚本、数字、复现办法和局限在 `cbs1190_cleaned/README.md`。
- 上面“没做的”第一条（那约 600 个 read 是什么序列）由 read 清洗那条工作线回答了：见分支 `claude/project-thread-ktjdd8` 的 `read_cleaning_foldback/`。
- 这一步另外需要：`pip install mappy`、命令行的 minimap2，以及另外两个分支各检出一份（清洗 `claude/project-thread-ktjdd8`，目标函数 `claude/project-thread-s79cqs`）。
  清洗后的 read、参考序列、五张图和含 read 名的输出不在仓库里，位置记在共享文件夹的说明里。
- 仍然没做：QUBO 形式没有跑；压缩后的模型怎么写成 QUBO 没有做；清洗后还剩一个两条链连在一起的块（165 条 read，6 条染色体）；
  旧目标 A、B 没有在清洗后的图上重跑。
