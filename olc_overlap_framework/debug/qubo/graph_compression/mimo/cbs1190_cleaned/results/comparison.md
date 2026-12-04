
Graph and compression (model = vertices + arcs, after compression nodes + edges + pair terms)

| | U | C1 | U2 | C2 | C2_unvoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| reads in blocks | 5,602 | 4,811 | 867 | 670 | 670 |
| blocks (both strands in one) | 1 (1) | 10 (2) | 4 (1) | 25 (1) | 25 (1) |
| reads in the largest block | 5,602 | 4,192 | 842 | 165 | 165 |
| vertices + arcs | 11,204 + 53,354 | 9,024 + 35,909 | 1,709 + 3,640 | 835 + 1,534 | 835 + 1,534 |
| model before | 64,558 | 44,933 | 5,349 | 2,369 | 2,369 |
| after, hide as much as possible | 519,325 (+704.4%) | 116,691 (+159.7%) | 1,361 (-74.6%) | 119 (-95.0%) | 119 (-95.0%) |
| after, hide only blocks that pay | 59,390 (-8.0%) | 27,385 (-39.1%) | 1,257 (-76.5%) | 114 (-95.2%) | 114 (-95.2%) |
|   of which nodes / edges / pair terms | 9,436 / 48,900 / 1,054 | 4,389 / 22,286 / 710 | 356 / 759 / 142 | 64 / 48 / 2 | 64 / 48 / 2 |
| seconds to compress (both ways) | 92 + 45 | 378 + 121 | 63 + 55 | 1 + 0 | 2 + 0 |
| largest block: model before / after | 64,558 / 59,390 | 41,708 / 25,136 | 5,290 / 1,248 | 922 / 42 | 922 / 42 |

Solving (HiGHS, one path per block; "direct" = the uncompressed model)

| | U | C1 | U2 | C2 | C2_unvoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| time limit per model, s | 600 | 600 | 300 | 120 | 300 |
| blocks: both proven and equal / tried | 0 / 1 | 9 / 10 | 4 / 4 | 25 / 25 | 25 / 25 |
| blocks: both proven but different | 0 | 0 | 0 | 0 | 0 |
| largest block, compressed | not proven, 603.4 s | not proven, 603.3 s | proven, 0.3 s | proven, 0.0 s | proven, 0.0 s |
| largest block, direct | not proven, 603.0 s | not proven, 601.7 s | proven, 3.6 s | proven, 0.9 s | proven, 1.2 s |
| seconds, all blocks: compressed / direct | 603.4 / 603.0 | 605.0 / 604.2 | 0.3 / 3.6 | 0.0 / 0.9 | 0.0 / 1.2 |
| value, all blocks | 1919.3 | 547500.1 | 410734.2 | 980358.8 | 682082.1 |

Against the reference: the best path of each block

| | U | C1 | U2 | C2 | C2_unvoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| layouts | 1 | 10 | 4 | 25 | 25 |
| reads used | 2 | 417 | 168 | 418 | 399 |
|   of them without a reference position | 0 | 62 | 23 | 18 | 18 |
| layout length | 0.03 Mb | 3.45 Mb | 4.10 Mb | 9.57 Mb | 9.52 Mb |
| pairs consistent with the reference | 1 | 277 | 115 | 335 | 317 |
| pairs wrong | 0 | 69 | 26 | 40 | 39 |
|   other chromosome | 0 | 10 | 11 | 1 | 1 |
|   direction flips | 0 | 0 | 2 | 0 | 0 |
|   offset on the same chromosome | 0 | 59 | 13 | 39 | 38 |
|     same offset shown by >= 2 other reads | 0 | 46 | 9 | 33 | 32 |
|     not shown by other reads | 0 | 13 | 4 | 6 | 6 |
| segments, cut at every wrong pair | 1 | 79 | 30 | 65 | 64 |
|   half of the span in segments of at least | 31,907 | 207,767 | 170,496 | 186,198 | 186,198 |
| segments, shared offsets do not cut | 1 | 33 | 21 | 32 | 32 |
|   largest span | 31,907 | 859,017 | 796,252 | 861,550 | 861,550 |
|   half of the span in segments of at least | 31,907 | 596,687 | 270,782 | 537,758 | 526,975 |
|   segments spanning >= 100 kb | 0 | 4 | 14 | 28 | 28 |
| reference covered by the reads used | 0.03 Mb | 2.53 Mb | 3.63 Mb | 9.43 Mb | 9.41 Mb |
| reference covered by all reads of the blocks | 12.01 Mb | 11.91 Mb | 11.55 Mb | 11.46 Mb | 11.46 Mb |
|   share of that | 0.3% | 21.2% | 31.4% | 82.3% | 82.1% |

Against the reference: with the repeated layouts (take the best path out, solve what is left)

| | U | C1 | U2 | C2 | C2_unvoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| extra layouts | 0 | 22 | 44 | 14 | 13 |
|   both models proven and equal | 0 | 22 | 44 | 14 | 13 |
| layouts | 1 | 32 | 48 | 39 | 38 |
| reads used | 2 | 545 | 543 | 521 | 498 |
|   of them without a reference position | 0 | 71 | 94 | 46 | 44 |
| layout length | 0.03 Mb | 4.97 Mb | 13.98 Mb | 12.30 Mb | 12.15 Mb |
| pairs consistent with the reference | 1 | 368 | 349 | 394 | 374 |
| pairs wrong | 0 | 76 | 61 | 49 | 48 |
|   other chromosome | 0 | 11 | 18 | 1 | 1 |
|   direction flips | 0 | 0 | 3 | 3 | 2 |
|   offset on the same chromosome | 0 | 65 | 40 | 45 | 45 |
|     same offset shown by >= 2 other reads | 0 | 51 | 31 | 38 | 37 |
|     not shown by other reads | 0 | 14 | 9 | 7 | 8 |
| segments, cut at every wrong pair | 1 | 108 | 109 | 88 | 86 |
|   half of the span in segments of at least | 31,907 | 135,568 | 155,922 | 186,065 | 186,198 |
| segments, shared offsets do not cut | 1 | 57 | 78 | 50 | 49 |
|   largest span | 31,907 | 859,017 | 796,252 | 861,550 | 861,550 |
|   half of the span in segments of at least | 31,907 | 391,933 | 246,001 | 384,253 | 384,253 |
|   segments spanning >= 100 kb | 0 | 9 | 45 | 35 | 35 |
| reference covered by the reads used | 0.03 Mb | 2.67 Mb | 11.10 Mb | 11.30 Mb | 11.28 Mb |
| reference covered by all reads of the blocks | 12.01 Mb | 11.91 Mb | 11.55 Mb | 11.46 Mb | 11.46 Mb |
|   share of that | 0.3% | 22.4% | 96.1% | 98.6% | 98.4% |
