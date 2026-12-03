# 从这里接着做（2026-12-03 23:30 UTC）

这份说明是为了云端容器被回收之后还能完整接上。当前没有正在跑的计算，下面列的东西都已经存好。

## 现在的状态

- 双向图精确压缩的原型已完成，结论和数字在 [`README.md`](README.md)（complex144、随机小图）和 [`cbs1190/README.md`](cbs1190/README.md)（酵母 CBS1190）。
- 分支 `claude/project-thread-tvb3r0`，基于 `claude/qubo-main`，没有开 PR。

## 东西在哪里

| 内容 | 位置 | 说明 |
| --- | --- | --- |
| 代码、测试脚本、日志、笔记 | 本文件夹（已推送） | 包括 `cbs1190/` 下的脚本和日志 |
| complex144 的图 | 仓库 `test_data/CHM13/CHM13_complex144/` | `graph_full_oriented.graphml`、`graph_with_rc.graphml` |
| complex144 的压缩图 | `results/c144_*/compressed.json` | 每个约 0.1 MB |
| CBS1190 的图（13–19 MB 一个） | **不在仓库里**，在项目共享文件夹的 CBS1190 数据目录里（容器回收后仍在） | 合作者的数据，不推送。没有它，`cbs1190/` 下的脚本跑不了 |
| CBS1190 只保留划算块的压缩图（约 4 MB 一个） | **不在仓库里**，在项目共享文件夹里这份原型的 `cbs1190/out/` 下 | 也可以重建，见下 |
| CBS1190 全部隐藏的压缩图（47–76 MB 一个） | **哪里都没有存** | 用 `cbs1190/comp_all.py` 重建，一个约 8 分钟 |

缓存没有需要保留的。

## 重建环境

Python 3.13，4 核、15 GB 内存够用。

```bash
pip install -r requirements.txt
```

## 重跑

complex144 和随机小图（数字应当和 `README.md`、`results/` 里的一致）：

```bash
PYTHONHASHSEED=0 python test_random_bi.py 1000 1
PYTHONHASHSEED=0 python check_c144_bi.py ../../../../../test_data/CHM13/CHM13_complex144/graph_full_oriented.graphml out.json
```

CBS1190：把 `yeast_cbs1190_main.graphml`、`yeast_cbs1190_all.graphml` 放到 `cbs1190/data/`，在 `cbs1190/` 里按 `cbs1190/README.md` 末尾的命令运行。
先 `comp_all.py`（重建压缩图），再 `size_aware.py`、`roundtrip.py`、`probe_pairs.py`、`pieces.py`。
`cbs1190/scratch/` 是当时用来看数据和找慢在哪里的临时脚本（在 `cbs1190/` 里用 `python scratch/prof3.py 150` 这样运行），不是流程的一部分。

## 没有做完、可以接着做的

- 清理图之后再压缩（去掉两种朝向都重叠的 read 或边），看能藏多少。这是 CBS1190 上压不动的直接原因，还没有在这个原型上试。
- “只保留划算的块”现在是事后筛选的脚本（`cbs1190/size_aware.py`），没有并进 `compress_bi`。
- CBS1190 的 300、600 个 read 的窗口没有跑完（密集的窗口每个要几分钟）；全部隐藏的压缩图没有做限时求解的对比。
- complex144 反向重复区的 63 个 read 藏不住，需要三条边的联合修正或别的块语义（见 `README.md` 的「局限」）。
- 完整定向图上只按边权求和会选错路径，这是目标函数的问题，不在这个原型里。
