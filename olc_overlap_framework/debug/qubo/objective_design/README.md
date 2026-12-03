# 放开“经过每个顶点”之后的目标函数设计（2026-12-03 起）

讨论和小规模试验的记录：不再要求布局经过每条 read 时，在没有参考序列的情况下用什么目标函数，
它写成 QUBO 是什么样，以及在几组数据上对照参考的结果。
这里只有试验脚本、结果和说明，没有接进主流程，也没有改仓库里的其他文件。

## 0. 现状一览

- 目标函数有完整定义（第 1 节）和 QUBO 系数表（第 2 节）。参数全部由数据估计，不用参考序列。
- 在 5 组数据上测过（第 4 节）。HiFi 和干净的小数据上成立，ONT 上逐边判别力弱。
- 已知问题 4 个，对早先结论的更正 4 处（第 5 节）。没做的事在第 6 节。
- 所有求解都是在等价的“路径模型”上用 CP-SAT 做的。第 2 节的 QUBO 还没有用 SQA 或其他 QUBO 求解器跑过。
- 大文件（reads、图、逐边比对缓存）不在仓库里，位置、校验值和重新生成的方法在第 8 节。

## 1. 目标函数（当前版本）

### 1.1 记号

```
ℓ_r       read r 的长度
u, v      带方向的 read（每条 read 有 + 和 − 两个顶点）
o_uv      重叠长度（两条 read 上比对区间长度的较大者）
M_uv      重叠里匹配的碱基数
D_uv      重叠里的差异位点：替换，以及 2 bp 以上的 indel。1 bp indel 不计
n_s, m_s  位点 s 处能看到的 read 数，和其中带少数碱基的 read 数
ε         单条 read 每碱基的错误率（只算上面两类差异）
δ         两份重复拷贝之间每碱基的差异率
```

投票的做法（`scripts/common.py`）：对边 (u,v) 上的差异位点 s，取所有与 u 或 v 有图上的边、并且比对区间盖住 s 的 read。
它和 u（或 v）的比对在同一位置也有差异（替换要求位置相同，长 indel 允许错开 6 bp），就算它站在另一边。
两边都出现的 read 去掉。n_s 是两组的总数，m_s 是较小一组的大小。没有第三条 read 时 n = 2、m = 1。

### 1.2 位点罚分和一对 read 的得分

```
位点罚分   b(s) = min{ ln(1 + δ / ((n_s − 1) · C(n_s, m_s) · ε^(m_s))),  ln(1/(2ε)) }
一对得分   W_uv = a · M_uv − Σ_{s∈D_uv} b(s),      a = ln((1 − 2ε) / (1 − 2ε − δ)) ≈ δ
居中得分   S_uv = W_uv − β · o_uv
```

含义：一个差异位点要么是 m 条 read 同时测错（概率 ε^m），要么是两份拷贝的真实差异
（概率 δ，再均摊到“少数一边有几条、是哪几条”的 (n−1)·C(n,m) 种分法上）。后者越可信，罚得越重，上限是 ln(1/(2ε))。
没有第三条 read 时 b₁ = ln(1 + δ/(2ε))，这时 W = a·(M − k·差异数)，k = b₁/a，和原来的 M − 49d 同形，只是 k 由数据给出。

“无投票版”指所有位点都按 n = 2、m = 1 计；“投票版”用上面的 n_s、m_s。

### 1.3 目标

```
F(布局) = Σ_{用到的 read} β·ℓ_r  +  Σ_{相邻的 (u,v)} S_uv   [ + Σ_{隔 1、2 条的 (u,v)} S_uv ]
```

只留前两项时 F = Σ_{相邻} W_uv + β × 布局长度，其中布局长度 = Σℓ − Σo。
端点自由，每条 read 至多用一次（两个方向合计），不要求用完所有 read。
没有单独的端点项，首尾 read 的全长已经由 β·ℓ 计入。
方括号里的多跳项把布局里不相邻但互相重叠的 read 对也算进来（传递边当证据），求解试验里没有用，只在事后比较候选布局时算过。

### 1.4 为什么是这个形状

- Σ重叠长度 = 所用 read 总长 − 布局长度。所以“最大化 Σ(重叠长度×质量)”等于“用尽量多的碱基拼出尽量短的序列”，
  也就是最短公共超串，会把重复的两份拷贝叠成一份。“经过每个顶点”原来在暗中挡住了这种折叠。
  β × 布局长度 这一项把它补回来，相当于把“必须经过每个顶点”换成“每条 read 按长度计价”。
- 插入恒等式：把一条几何上放得进去的 read m 插到相邻的 u、v 之间，F 的变化是 a·ℓ_m 减去多出来的位点罚分，与 β 无关。
  所以 read 用不用只看它带来的差异值不值，β 只管布局的长短。
- β 取 W/o 的中位数附近，典型的重叠得 0 分，折叠和拉长都不占便宜。

### 1.5 参数（不用参考）

| 参数 | 取法 |
|---|---|
| 2ε | 对每条边的差异数拟合两成分 Poisson 混合，差异数 ~ Poisson(λ·M)，取低成分的 λ（`scripts/objlib.py: estimate`） |
| δ | 3 × 2ε |
| β | 0.95 × 全部边 W_uv/o_uv 的中位数 |
| 下限 | 所有重叠都没有差异时，2ε 取 1/ΣM |

- δ 不用混合模型的高成分，因为它不稳定：同一区域 2× 时给 4.0×10⁻³，34× 时给 3.0×10⁻²。
- β 留 5% 余量（γ = 0.05）是为了同一组 read 下布局越紧凑得分越高。重叠全部零差异时 S 恒为 0，没有余量就定不住布局长度。
- 取了 δ = 3×2ε 之后，无投票的 b₁ = ln 4 = 1.386，k ≈ 0.46/(2ε)。

各数据集上估出的值：

| 数据 | 2ε | δ | k = b₁/a | β·(中位 read) 无投票 / 投票 |
|---|---|---|---|---|
| complex144（HiFi，2×） | 4.66×10⁻⁴ | 1.40×10⁻³ | 991 | 20 kb 的 read 值 16.6 / 19.0 |
| CHM13 chr2 区域（HiFi，34×） | 2.99×10⁻⁴ | 8.98×10⁻⁴ | 1543 | 约 11 / 15 |
| φX174，12 条（ONT） | 1.04×10⁻² | 3.11×10⁻² | 43 | |
| φX174，812 条（Illumina） | 4.30×10⁻⁴ | 1.29×10⁻³ | 1073 | |
| φX174，742 条（Illumina） | 1.22×10⁻⁶（下限） | | | |
| 恶性疟原虫（ONT） | 4.18×10⁻² | 1.26×10⁻¹ | 10 | 160 / 225 |
| 酵母 CBS1190 清洗版（ONT） | 2.73×10⁻² | 8.19×10⁻² | 16 | 1214 / 1734 |

complex144 上投票后的位点罚分：3 条里 1 条不同 0.693，4 条里 1 条 0.405，6 条里 1 条 0.182，4 条里两边各 2 条 7.27，上限 7.67。

## 2. QUBO 映射（顺序变量型）

x_{v,p} = 1 表示带方向的 read v 排在第 p 位，共 2N × P 个变量（complex144 是 288 × 144）。最小化 −F + 罚项：

| 项 | 变量 | 系数 |
|---|---|---|
| 用上 read 的奖励 | x_{v,p} | −β·ℓ_v |
| 相邻得分 | x_{u,p}·x_{v,p+1}，(u,v) 有边 | −S_uv |
| 多跳得分（可选） | x_{u,p}·x_{v,p+d}，d = 2、3，(u,v) 有比对 | −S_uv |
| 相邻必须有边 | x_{u,p}·x_{v,p+1}，(u,v) 无边 | +A |
| 每个位置至多一条 | x_{u,p}·x_{v,p}，u ≠ v | +A |
| 每条 read 至多一次（两个方向合计） | x_{v,p}·x_{v′,p′}，v、v′ 属于同一条 read，(v,p) ≠ (v′,p′) | +A |
| 不留空位：A·Σ_p y_{p+1}(1 − y_p)，y_p = Σ_v x_{v,p} | 线性：x_{v,p}，p ≥ 2；二次：全部 x_{u,p}·x_{v,p+1} | +A；−A |

- 全部是二次，约束都是“至多”型，不需要松弛变量。和 Hamilton 版相比，只是把“恰好一个”换成“至多一个”，再加“不留空位”一项。
- A 的起点取 β·ℓ_max + 2·3·S_max（一次违规能换来的最大收益）。complex144 用早先的参数时约 180，可以从 200 试起；换参数后按公式重算。
- 预处理全部在经典侧做一次：逐边比对、位点投票、参数估计、算出 ℓ_v 和 S_uv 两张表。QUBO 只接收这两张表。
- 解出后在经典侧按真实坐标重算 F，并列出数据定不了的翻转（`scripts/c144_reversal_scan.py`）。
- 顺序变量型里，多跳项不知道中间是哪条 read，“u、v 在布局里是否真的重叠”只能用“有没有比对”近似，精确值在后处理里重算。
  边变量型（CP-SAT 用的路径模型）里隔一条可以精确写成 y_um·y_mv·S_uv，隔两条是三次项，要降次。
- 这张表没有用 QUBO 求解器验证过。

## 3. 预处理和脚本

流程：

1. 图转成统一的 json（`export_graph.py`、`region_graph.py`）：`nodes` 是带方向的 read 名到长度，`arcs` 是 (u, v, 重叠跨度, …)。
2. 每条双向边做一次碱基级比对（`align_edges.py`，mappy，带 eqx 的 CIGAR），记录匹配数、差异位点和 1 bp indel 数。
   命中必须是期望的链向，并且贴着期望的两端（容差 1500 bp）。
3. 位点投票和参数估计（`common.py`、`objlib.py`）。
4. 有参考时，把 read 比到参考上当作真值（`map_truth.py`）。只用于评价，不进目标。

| 脚本 | 用途 |
|---|---|
| `objlib.py`、`common.py` | 投票、参数估计、读图和比对缓存、真值标注 |
| `align_edges.py`、`region_align.py` | 逐边比对。后者是只用于 CHM13 区域的早期版本，区域的缓存是它生成的 |
| `export_graph.py`、`region_graph.py`、`safe_pickle.py` | 图的格式转换。pickle 只用受限的反序列化器读 |
| `map_truth.py` | read 到参考的位置 |
| `eval_generic.py`、`region_eval.py` | 参数、逐边判别、参考一致的最优布局、区段翻转扫描、可选的 CP-SAT 求解。后者是早期版本（δ 取混合模型高成分） |
| `region_more.py`、`strict_rank.py`、`wrong_kinds.py` | 逐边排序的各种口径，按参考位置连成的“岛” |
| `region_layout.py` | CHM13 区域：交界 A 的跨越 read、各段的最优单次翻转、回文段求解 |
| `island_solve.py`、`island_look.py`、`island_seq.py` | 回文段无参考求解，拼出序列和参考逐碱基比较 |
| `palindrome_ref.py` | 参考序列上回文的结构：两臂、间隔区、两臂之间的差异 |
| `phix.py` | φX174 三组数据 |
| `c144_objectives.py`、`c144_longindel.py`、`c144_describe.py` | complex144 上比较几种无参考目标（最早的一轮） |
| `c144_five.py`、`c144_five2.py`、`c144_sites.py`、`c144_sites1.py`、`c144_refcopy.py` | complex144 上剩余几处错接的逐位点分析 |
| `c144_allpairs.py`、`c144_reversal_scan.py`、`c144_contig.py` | 多跳证据、区段翻转扫描、把布局拼成序列和参考比较 |
| `c144_formal.py`、`c144_formal2.py`、`c144_formal_stats.py` | 正式目标在 complex144 上求解。`formal` 用最初的参数（δ 取混合高成分，先验 2^(n−1)），`formal2` 用当前参数 |

## 4. 测试结果

真值的口径：read 至少 90%（ONT 取 80%）的长度比上参考才算有位置；一条有向边“与参考一致”指两条 read 同一条染色体、
同一行进方向，并且位置差和 ℓ_u − o 相差不超过 1000 bp + 推进量的 5%。

### 4.1 各数据集

| 数据 | 规模 | 对照参考 | 求解（CP-SAT） |
|---|---|---|---|
| φX174，ONT 12 条（2.5×） | 16 条边 | 12 条全用上，11 个接头全对 | 1 秒内最优 |
| φX174，Illumina 742 条（20.7×） | 7,137 条边，重叠全部零差异 | 741 个接头全对，但布局长 9,180，绕了 1.70 圈（无余量） | 30 秒最优 |
| φX174，812 条（22.7×） | 8,385 条边，415 条有差异 | 用 777 条，776 个接头全对，绕了 2.21 圈（无余量） | 150 秒有解，未证明最优 |
| CHM13 chr2:88.5–91.2 Mb，HiFi 34× | 5,071 条，12.5 万条边 | 逐边见 4.2；回文段见 4.4 | 回文段 339 条：150 秒有解，未证明最优。整个区域没有尝试 |
| 恶性疟原虫，ONT | 19,166 条（主分量），7.4 万条边 | 只做了逐边评估 | 没有尝试 |
| 酵母 CBS1190 清洗版，ONT | 921 条，2,159 条边 | 没有参考 | 300 秒有解，未证明最优：150 到 160 条，3.1 Mb |

- φX174 两组 Illumina 数据加上 5% 余量后，已知的一圈解严格最优（742 条：F 比 1.7 圈的解高约 0.0002），但 CP-SAT 在 150 到 180 秒内没有给出解。
- “最优”的含义见 5.2 第 4 条。
- 大肠杆菌（HiFi，13,200 条，35 万条边）没有跑：没有参考序列，逐边比对估计要 45 分钟。

### 4.2 逐边判别力

一个 read 端点同时有“与参考一致”和“明显错误”的出边时，得分最高的那条是一致的比例。
“明显错误”指不同染色体、方向相反，或位置差 5 kb 以上；差得不多的不计入。

| | 重叠长度 | M − 49d | identity | 新得分 | 新得分加投票 |
|---|---|---|---|---|---|
| CHM13，mapq 60 的 read（1,213 个端点） | 39.1% | 98.9% | 97.7% | 99.1% | 99.7% |
| CHM13，全部 read（3,630 个端点） | 57.3% | 80.7% | 83.5% | 91.4% | 93.5% |
| 疟原虫，mapq 60 的 read（258 个端点） | 74.0% | 57.8% | 70.5% | 74.8% | 78.3% |
| 疟原虫，全部 read（1,587 个端点） | 44.7% | 37.3% | 44.0% | 46.1% | 48.5% |

对应的 AUC（一致的边对明显错误的边）：CHM13 mapq 60 是 0.24 / 0.91 / 0.94 / 0.975 / 0.988，疟原虫 mapq 60 是 0.53 / 0.59 / 0.69 / 0.69 / 0.83。

- CHM13 第二行多出的 read 落在近乎相同的重复区（26% 的 read mapq 低于 60），参考位置本身不可靠，这一行的优势有水分。
  在可靠的 read 上，新得分只比 M − 49d 略好。
- 疟原虫 read 的错误率（2ε = 4.2%）盖过了拷贝差异，哪种逐边得分都分不好。CBS1190 的 2ε = 2.7%，估计类似，没有参考可查。
- HiFi 真边上的差异构成（CHM13 区域）：1 bp indel 2.2×10⁻³/碱基，替换 1.6×10⁻⁴，2 bp 以上的 indel 7.8×10⁻⁵。所以 HiFi 只数后两类。

### 4.3 complex144（CHM13 chr2 的 2× 骨架，144 条 read）

自由端点，可以跳过 read，完整定向图。最早一轮比较（质量权重沿用旧定义）：

| 目标 | reads | 与参考相邻的接头（共 143） | 跨拷贝的边 | 布局长度 |
|---|---|---|---|---|
| Σw（旧目标，去掉必经每个顶点） | 141 | 104 | 35 | 1.400 Mb |
| 只把质量零点从 0.98 提到 0.99 | 143 | 123 | 19 | 1.534 Mb |
| Σw + β×长度，β = 0.79 | 144 | 134 | 9 | 1.615 Mb |
| 同上，质量只数替换 | 144 | 138 | 5 | 1.634 Mb |
| 同上，再计入 2 bp 以上的 indel | 144 | 140 | 3 | |
| 参考路径 | 144 | 143 | 0 | 1.641 Mb |

正式目标（第 1 节）：

| 参数 | 版本 | reads | 与参考相邻 | 跨拷贝 | 备注 |
|---|---|---|---|---|---|
| 最初（δ 取混合高成分 4.0×10⁻³，先验 2^(n−1)，无余量） | 无投票 | 144 | 140 | 3 | F 比参考布局高 9.4 |
| 同上 | 投票 | 144 | 140 | 3 | 高 7.5 |
| 当前 | 无投票 | 143 | 138 | 3 | 跳过了 read 132；高 22.6 |
| 当前 | 投票 | 143 | 133 | 5 | 回文内部多了两处来回；高 20.1 |

和参考不同的地方是下面的翻转 A 和 C。2× 深度下投票没有帮助。

这段序列的结构（complex144 坐标）：0–160 kb 和 451–611 kb 是一对外层反向重复；中间 187.5–281.1 kb 和 289.9–383.3 kb 是回文的两臂，
相似度约 99.9%；281.1–289.9 kb 是 8.8 kb 的非回文间隔区；两臂外侧 170–187 kb 和 384–400 kb 是相似度约 98% 的反向重复。

三种区段翻转（reads 按参考顺序编号）：

| 翻转 | 拼出的序列相对参考 | 数据能否决定 |
|---|---|---|
| A：reads 0–48 整段 | 两份外层反向重复之间约 290 kb 倒置 | 不能，见 5.2 第 3 条 |
| B：reads 18–27 | 间隔区 8.8 kb 倒置，另有约 250 个碱基的差异 | 能。接头处有 25 到 31 bp 的 indel 是真实的拷贝差异，把 2 bp 以上的 indel 计入质量后被排除 |
| C：reads 22–24 | 间隔区 8.8 kb 倒置 | 不能，见 5.2 第 2 条 |

候选布局的比较（当前参数，F 减参考布局的 F；括号里是加上多跳项）：A +1.4（+6.8）无投票、+2.4（+7.3）投票；
B −2.8、−1.4；C +2.8（+3.1）、+2.3（+4.1）。20 kb 的 read 值 16.6 到 19.0，所以 A、C 和参考等于打平，B 被排除。

### 4.4 CHM13 chr2 区域（34×，5,071 条 read）

- 124,595 条边做了比对（4 核 2,055 秒），79.2% 与参考一致。
- 按参考位置把一致的边连起来，区域分成 4 段（complex144 坐标 −1066–178、174–393、431–1332、1323–1635 kb，read 数 2,340、338、1,502、720），
  另有 148 个很小的。断点附近是重复区，read 的参考位置不可靠，这个划分只作参考。
- 每段里参考一致的最优布局只用约三分之一的 read（780、96、462、199 条），因为被包含的 read 排不进路径。
- 单次区段翻转：第 1、4 段没有合法的翻转；第 3 段最好的翻转比参考低 203（无投票）和 262（投票），一条 read 约值 11 到 15；
  回文段最好的翻转（258–312 kb）比参考高 26.6 和 31.3，就是间隔区的倒置。
- 回文段无参考求解（339 条 read，19,822 条有向边，CP-SAT 150 秒，未证明最优）：

| | reads | 与参考相邻的接头 | 拼出的序列（217 kb）对参考 |
|---|---|---|---|
| 参考一致的最优布局，无投票（对照） | 96 | 全部 | 整段对齐，4 个替换，11 个长 indel |
| 无投票解 | 115 | 74 / 114 | 整段对齐，9 个替换，11 个长 indel |
| 参考一致的最优布局，投票（对照） | 90 | 全部 | 整段对齐，20 个替换，19 个长 indel |
| 投票解 | 103 | 80 / 102 | 两臂和两侧正确（27 个替换），间隔区 8.8 kb 倒置 |

  两个解的 F 都比参考一致的最优布局高（+197、+175），因为它们在两臂之间来回借 read，能多用十几条。
  1 bp indel 每条序列都有 220 到 250 个，是单条 HiFi read 的错误，没有做一致性校正。
- 交界 A：没有 read 同时盖住最后一处替换差异（591.0 kb）和重复区以外（612.5 kb）。越过重复区末端的 read 有 30 条，
  它们到真邻居的边和到左拷贝反向 read 的边得分一样（8.6 kb 上中位数 2 个差异）。

## 5. 已知问题和更正

### 5.1 问题

1. 环形基因组加高深度会绕圈。20× 的 read 能分成几套互不重复的铺法，“每条 read 至多一次”拦不住。
   加 5% 余量后一圈的解严格最优，但求解变难。
2. 多条染色体连成一个分量时，单条路径的形状不对。CBS1190 解出 3.1 Mb，超过酿酒酵母最长的染色体（约 1.5 Mb），应该是跨染色体了。
   这是推断，没有参考可核对。
3. “接头是否与参考相邻”在重复区会误判（4.4 的无投票解序列正确，但只有 74/114 个接头相邻）。评价应当比拼出的序列。
4. ONT 数据上逐边判别力弱（4.2）。

### 5.2 更正

1. 最初估计 complex144 上剩余的错接“拼出的序列只差约 1 kb”，不对。A 是约 290 kb 的倒置。
2. 曾经认为翻转 C“拼出的序列基本相同”，不对。C 把回文中心 8.8 kb 的间隔区倒置了，B 也含同一个倒置。
   它仍然定不了：间隔区两侧 42 kb 内两臂没有任何替换差异（只有 242.2 kb 处一个 1 bp indel，最近的替换在 239.0 kb），
   而全部 5,075 条 read 里最长的是 37.4 kb。34× 的回文段上，无投票解的方向是对的，投票解是反的，属于碰运气。
3. 曾经推断 A 在全深度下能定，不成立。够得着重复区外的 read 只能看到 597.5 kb 的一个 1 bp indel，而目标不计 1 bp indel。
4. 日志里的 `proven=True` 指对“按 1e-3 取整后的权重”证明最优：试验用的求解包装把系数乘 1000 后取整。
   每个系数的取整误差不超过 0.0005，一个布局累计不到 1（φX174 742 条约 0.7，其余不到 0.2），
   而一条 read 的奖励是十几到一千，文中比较的差值除 4.3 里“打平”的那几项外都远大于它。报告的 F 是按原始权重算的。
   公开分支上较新的包装在权重不是整数时报告“未证明”，同样的解会打印 `proven=False`（见第 7 节）。

## 6. 没做的事

- 目标允许多条路径（每多开一条扣一个固定代价），环形基因组加闭合边。
- 交界 A：把高深度下经投票确认的 1 bp indel 也计入位点。
- 进求解器之前把权重取成整数，让“证明最优”不依赖取整。
- 余量 γ 加上之后 CP-SAT 找不到解的问题（可以用贪心布局做初始解）。
- ONT：先做纠错或一致性序列再打分。酵母和大肠杆菌需要参考序列才能评价。
- 第 2 节的 QUBO 用 SQA 在小实例上验证，罚系数 A 的实际取值。
- 5,000 条 read 以上的整体求解没有尝试，需要先分段或压缩。

## 7. 复现

环境：Python 3.13，mappy 2.31，ortools 9.15，networkx 3.7，numpy 2.5。

换了机器之后接着做：

1. 检出本分支，按下面的方法取求解原型。
2. 从项目共享文件夹的 `objective-design/` 把 `data/` 和 `results/` 里的大文件拷到本目录的同名位置，用那里的 `SHA256SUMS.txt` 核对。
   拿不到的话，`graph.json`、`aln.pkl`、`truth.paf` 可以按第 8 节的脚本从输入重新生成（两组各约 35 分钟），输入本身只能从那个文件夹取。
3. φX174 和 complex144 的试验只需要仓库里的 `test_data/`，不需要第 2 步。

求解用的是双向图压缩原型里的包装（`bidirected.py`、`bi_pipeline.py`、`bi_solve.py`），在分支
`claude/project-thread-tvb3r0` 的 `olc_overlap_framework/debug/qubo/graph_compression/bidirected/`：

```
git fetch origin claude/project-thread-tvb3r0
git worktree add ../bi_src origin/claude/project-thread-tvb3r0
BI=$PWD/../bi_src/olc_overlap_framework/debug/qubo/graph_compression/bidirected
```

`results/` 里的日志是用这个原型较早的一份快照跑的，和公开版本的区别在 5.2 第 4 条说的取整和“证明”的报告方式。
用公开版本重跑 φX174 12 条，布局和 F 完全相同。快照保存在项目共享文件夹（不公开）的 `objective-design/solver_snapshot/`，sha256：

```
cc8179615be935f48cbf4aca11e14b6ccf5506a679b26450d409cd7f230b724d  bi_solve.py
7e492da386f58c3ef68033e2e95499de809114f44b1009b7914a24f7f8c1793f  bidirected.py
80abad14f850896d9980ed443c1fb0044cea524bf93933a99355827037c533b3  bi_pipeline.py
42656e663d48d3cf74ad5f01fae4f4a7f33aab556c58cd096872500d1de9f81f  mimo_compress.py
04f4bf93e4c773bb18d370df5b85abca2159dba9dd221953ce87d0b731644212  mimo_solve.py
```

下面的命令在本目录下运行，`C=<仓库根>/test_data`，`D=<放大文件的目录>`（第 8 节）。读外来数据的 Python 一律加 `-I`。

```
# φX174（FINAL=1 用当前参数；不加是最初的参数）
FINAL=1 python3 -I scripts/phix.py $BI cycle12  $C/phi174/phiX174_OLC_cycle12_SRR37543650_v2 60
FINAL=1 python3 -I scripts/phix.py $BI graph812 $C/phi174/SRR27862880_phiX174_OLC_graph812_i0.990_o80 150
python3 -I scripts/phix.py $BI cycle742 $C/phi174/SRR27862880_phiX174_OLC_cycle742_pilot 180

# complex144
python3 -I scripts/c144_formal2.py $BI $C/CHM13/CHM13_complex144 all      # 当前参数
python3 -I scripts/c144_formal.py  $BI $C/CHM13/CHM13_complex144 all      # 最初的参数
python3 -I scripts/c144_contig.py  $C/CHM13/CHM13_complex144              # 翻转 A、B、C 拼出的序列

# CHM13 chr2 区域（T = read 到参考的 PAF，FQ = reads，RF = 参考）
python3 -I scripts/region_graph.py $D/data/chm13_region/contained_removed.graphml.gz results/region/graph.json
python3 -I scripts/region_align.py results/region/graph.json $FQ results/region/aln.pkl 4          # 约 35 分钟
python3 -I scripts/region_more.py  results/region/graph.json results/region/aln.pkl $T 0.9 results/region/islands.json
python3 -I scripts/strict_rank.py  results/region/graph.json results/region/aln.pkl $T 0.9 60 5000
python3 -I scripts/region_layout.py results/region/graph.json results/region/aln.pkl $T $BI 240
python3 -I scripts/island_solve.py results/region/graph.json results/region/aln.pkl $T $BI 150 $FQ $RF 1 results/region/island1.json
python3 -I scripts/island_seq.py   results/region/graph.json results/region/aln.pkl results/region/island1.json $FQ $RF
python3 -I scripts/palindrome_ref.py $RF $FQ

# 恶性疟原虫（ONT）
python3 -I scripts/export_graph.py pkl <图的 pickle> results/pfal/graph.json <reads.fasta.gz> main
python3 -I scripts/map_truth.py   results/pfal/graph.json <reads.fasta.gz> <参考.fna.gz> results/pfal/truth.paf map-ont 4
python3 -I scripts/align_edges.py results/pfal/graph.json <reads.fasta.gz> results/pfal/aln.pkl 2 map-ont   # 约 35 分钟
python3 -I scripts/eval_generic.py results/pfal/graph.json results/pfal/aln.pkl results/pfal/truth.paf results/pfal/eval.json 2 0 - 0.8
python3 -I scripts/strict_rank.py  results/pfal/graph.json results/pfal/aln.pkl results/pfal/truth.paf 0.8 60 5000
```

`region_more.py` 的第 5 个参数是输出的岛列表；`region_layout.py` 和 `island_solve.py` 读同目录下的 `islands.json`。

## 8. 数据和缓存

仓库里有的：`test_data/phi174/` 三组、`test_data/CHM13/CHM13_complex144/`（在仓库根目录下）。

不在仓库里的大文件放在项目共享文件夹（不公开）的 `objective-design/`，目录结构和这里相同（`scripts/`、`results/`、`data/`）。
输入由合作者提供，来源记录在那个文件夹的 `PRIVATE_NOTES.md`。

| 文件（相对 `objective-design/`） | 字节 | sha256 | 说明 |
|---|---|---|---|
| `data/chm13_region/CHM13_chr2_88.5_91.2Mb.HiFi.fastq.gz` | 72,376,700 | 5145fcd4e475856b23a3211b9cbd6f672a177f922e80289a675cca1e0134124b | 输入：区域的 HiFi reads（5,075 条） |
| `data/chm13_region/CHM13_chr2_88.5_91.2Mb.reference.fa` | 2,745,026 | 0614b583b5e9f9d5da119f5be42afda5928992d8ee1c542f112de249ebc2f293 | 输入：区域的参考序列 |
| `data/chm13_region/chm13_chr2_reads_to_reference.exact.eval.paf` | 5,286,139 | 2e7efa24d7f9f1d126fc6a0f2b2df229661f1f083cc10032e94b746ad23f8582 | 输入：read 到参考的比对 |
| `data/chm13_region/contained_removed.graphml.gz` | 11,638,951 | f7cde16e6d3616f86ac2f3802a21dfaee88cf5dcab25170e5972325a5b043f13 | 输入：去掉被包含 read 之后的重叠图 |
| `data/chm13_region/chm13_chr2_hinge_i099_s1000.paf.gz` | 4,934,912 | fc2520c6c50e9cf566f0741da8551c92bd0a8c0baabeee705d891bd6a94e60b8 | 输入：建图用的重叠（没有用到） |
| `data/chm13_region/chm13_chr2_real_i099.contained_reads.txt` | 112,235 | 7e5eead96c89732f7e5bf758be14b1d6110e7c462766febf91e20d1fc5a5d926 | 输入：被包含的 read 名单（没有用到） |
| `data/pfal/hinge_reads.fasta.gz` | 88,681,980 | b9e1e164c818acaa1c36057318e993a0530ba6242034818762ae3c082cc69f67 | 输入：疟原虫 ONT reads |
| `data/pfal/GCF_000002765.6_genomic.fna.gz` | 8,207,345 | efe932249436bf5d24a733d6f337daedd8c6e2cdb7c1a387c4c0abfbba808cfe | 输入：疟原虫 3D7 参考（NCBI GCF_000002765.6） |
| `data/pfal/contained_removed.pkl.gz` | 35,176,573 | 874cc50e0e0fd97b0ffa1f1ddcb9a2231b0b5d45484b5befcfe7dae2755c90b0 | 输入：疟原虫的重叠图（networkx pickle，只用受限反序列化器读） |
| `results/region/graph.json` | 30,591,247 | 44e780a23b6cb28eae1621987685ba9b9e9c9476e36b8b90e35a6d8485b21ff4 | 可再生：`region_graph.py`，几秒 |
| `results/region/aln.pkl` | 46,861,528 | bb5e2692f5c2a91ee1f713119b074f85234b65c0d4931ea84d62a18c71f16557 | 可再生：`region_align.py`，4 核 2,055 秒 |
| `results/pfal/graph.json` | 12,385,561 | 27d28a3bc39a1ea0ff8f78b6a63bc77e8dc60017add8976daaf01851e0cd4245 | 可再生：`export_graph.py … main` |
| `results/pfal/truth.paf` | 1,501,457 | f536fc4e4639cc8a5f5c4581775e0859f729bc62fdf30491907cdf551f510467 | 可再生：`map_truth.py` |
| `results/pfal/aln.pkl` | 107,318,235 | c08bc5b65870f6ded1f104f7026e059f46c1b0b1efd3e2102e5562b8b713c3f1 | 可再生：`align_edges.py`，2 进程 2,065 秒 |

`aln.pkl` 是本目录脚本自己写出的 pickle（键是规范化的有向边，值是比对记录的字典），只含内置类型。
酵母 CBS1190 清洗版的图、缓存和日志只在项目共享文件夹里。

## 9. 结果文件

| 文件 | 来自 |
|---|---|
| `results/run_a.log` … `run_g.log`、`results/c144_obj_*.json`、`results/c144_longindel.log` | `c144_objectives.py`、`c144_longindel.py`（4.3 第一张表） |
| `results/formal_all.log`、`results/formal2_all.log` | `c144_formal.py`、`c144_formal2.py` |
| `results/c144_contig.log` | `c144_contig.py` |
| `results/phix12_final.log`、`phix812_final.log` | `phix.py`，当前参数 |
| `results/phix742.log`、`phix812.log` | `phix.py`，最初的参数。每个文件里第二种设置（加余量）没有得到解，日志以报错结束 |
| `results/region/align.log`、`eval.log`、`eval.json` | `region_align.py`、`region_eval.py`（早期版本，δ 取混合高成分） |
| `results/region/more_all.*`、`more_q60.*`、`islands*.json` | `region_more.py`（最后一个参数 0 或 60 是 mapq 下限） |
| `results/region/strict_all.log`、`strict_q60.log` | `strict_rank.py`（4.2 的表） |
| `results/region/layout.log` | `region_layout.py` |
| `results/region/island1.log`、`island1.json`、`island_look.log`、`island_seq.log` | `island_solve.py`、`island_look.py`、`island_seq.py` |
| `results/region/palindrome_ref.log` | `palindrome_ref.py` |
| `results/pfal/*` | `align_edges.py`、`map_truth.py`、`eval_generic.py`、`region_more.py`、`strict_rank.py`、`wrong_kinds.py` |

`results/pfal/eval.json`（含 read 名）和酵母的全部结果没有放进仓库，在项目共享文件夹里。

## 10. 公式的修改记录

1. `F = Σ 重叠长度×质量 + β × 布局长度`，质量是 identity 减零点，β 取每碱基权重的中位数（complex144 上 0.79）。
2. 质量只数替换；再加上 2 bp 以上的 indel。
3. 似然形式：`W = a·M − Σ b(s)`，`b(s) = min{ln(1 + δ/(2^(n−1)·ε^m)), ln(1/(2ε))}`，2ε 和 δ 都取自 Poisson 混合，β = median(W/o)。
4. 当前版本（第 1 节）：先验改成均匀分法 (n−1)·C(n,m)，δ = 3×2ε，β 留 5% 余量，零差异时加下限。
   原来的 2^(n−1) 在高深度下会把两条以上 read 共有的少数碱基也当成错误。
