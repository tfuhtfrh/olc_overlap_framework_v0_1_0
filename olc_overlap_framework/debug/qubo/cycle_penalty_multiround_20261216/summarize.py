"""Tables for notes.md from the per-trial records written by run_multiround.py and run_random_graphs.py.

    python summarize.py RESULTS_DIR

Reads <name>.json or <name>.json.gz, prints Markdown tables, writes RESULTS_DIR/summary.json.
"""
from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])


def load(name):
    for p in (D / f"{name}.json", D / f"{name}.json.gz"):
        if p.exists():
            return json.loads(gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text())
    return None


def cell(rs, optimum):
    n = len(rs)
    ws = [r["best_weight"] for r in rs if r["best_weight"] is not None]
    first = sorted(r["first_round_any_read_is_optimum"] for r in rs if r["first_round_any_read_is_optimum"])
    rounds = [g for r in rs for g in r["log"]]
    exact = rs[0]["final_cycles_registered"] is not None
    lengths = Counter()
    for r in rs:
        for length in (r["final_cycle_lengths"] or [])[len(r.get("initial_cut_lengths") or []):]:
            lengths["2-3" if length <= 3 else "4-12" if length <= 12 else "13+"] += 1
    stops = [r for r in rs if r["first_round_lowest_is_path"] is not None]
    out = {
        "trials": n, "legal": len(ws), "optimum": sum(r["optimum_reached"] for r in rs),
        "first_optimum_rounds": first,
        "mean_gap_percent": round(100 * statistics.mean((optimum - w) / optimum for w in ws), 2) if ws else None,
        "lowest_read_became_path": len(stops),
        "lowest_read_path_is_optimum": sum(r["weight_at_that_round"] == optimum for r in stops),
        "feasible_reads_percent": round(100 * sum(g["reads_feasible"] for g in rounds) / sum(r["reads"] * len(r["log"]) for r in rs), 1),
        "median_lowest_read_gap": round(statistics.median(g["lowest_eff_energy_minus_optimal_path"] for g in rounds), 4),
        "rounds_lowest_read_keeps_registered_cycle_percent":
            round(100 * sum(g["registered_cycles_still_in_lowest"] > 0 for g in rounds) / len(rounds), 1) if exact else None,
        "reads_aux_not_minimised_percent":
            round(100 * sum(g["reads_aux_not_minimised"] for g in rounds) / sum(r["reads"] * len(r["log"]) for r in rs), 1) if exact else None,
        "mean_cycles_registered": round(statistics.mean(r["final_cycles_registered"] for r in rs), 1) if exact else None,
        "registered_cycle_lengths": dict(lengths) if exact else None,
        "max_variables": max(r["max_variables"] for r in rs),
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rs), 1),
    }
    return out


def rounds_text(c):
    f = c["first_optimum_rounds"]
    if not f:
        return "-"
    return f"{f[0]}" if f[0] == f[-1] else f"{f[0]}-{f[-1]} (中位 {statistics.median(f):g})"


def table(title, rows):
    print(f"\n### {title}\n")
    print("| 求解器 | 惩罚设计 | A | 登记策略 | 得到合法路径 | 到达最优 | 首次读到最优的轮次 | 最好值离最优的平均差距 | 满足约束的读出 | 登记的环（平均个数；2-3 边 / 4-12 边 / 13 边以上） | 最多变量数 | 每次试行秒数 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, c in rows:
        s, d, a, src = key
        if c["mean_cycles_registered"] is None:
            cyc = "-"
        else:
            L = c["registered_cycle_lengths"]
            cyc = f'{c["mean_cycles_registered"]}；{L.get("2-3", 0)} / {L.get("4-12", 0)} / {L.get("13+", 0)}'
        gap = "-" if c["mean_gap_percent"] is None else f'{c["mean_gap_percent"]}%'
        print(f'| {s} | {d} | {a} | {src} | {c["legal"]}/{c["trials"]} | {c["optimum"]}/{c["trials"]} | {rounds_text(c)} | {gap} | '
              f'{c["feasible_reads_percent"]}% | {cyc} | {c["max_variables"]} | {c["mean_seconds"]} |')


def main():
    summary = {}
    for name in ("main", "a_scan", "all_reads", "policy", "forced_long_cycle", "sampler_scan",
                 "tabu_budget", "tabu_a_scan", "tabu_forced_long_cycle", "tabu_policy"):
        data = load(name)
        if data is None:
            continue
        groups = {}
        for r in data["trials"]:
            src = r["cut_source"] + ("" if r.get("start", "warm") == "warm" else "，每轮随机初态")
            groups.setdefault((r["sampler_name"], r["design"], r["A"], src), []).append(r)
        rows = [(k, cell(v, data["optimum"])) for k, v in groups.items()]
        table(f"complex144: {name}", rows)
        summary[name] = {" | ".join(map(str, k)): c for k, c in rows}
    data = load("random_graphs")
    if data is not None:
        info = {(i["n"], i["generator_seed"]): i for i in data["instances"]}
        print("\n### random graphs: instances\n")
        print("| n | 生成种子 | 边数 | 最优权重 | Δ0 | A | 精确求解需要的轮数（硬约束） | 精确求解需要的轮数（这个 A） |")
        print("|---|---|---|---|---|---|---|---|")
        for (n, seed), i in info.items():
            print(f'| {n} | {seed} | {i["edges"]} | {i["optimum"]} | {i["delta0"]:.3f} | {i["A"]} | {i["exact_rounds_hard_cuts"]} | '
                  f'{i["exact_rounds_soft_A"]} ({i["exact_status_soft_A"]}) |')
        groups = {}
        for r in data["trials"]:
            groups.setdefault((tuple(r["instance"]), r["sampler_name"], r["design"], r.get("start", "warm")), []).append(r)
        summary["random_graphs"] = {}
        for inst in info:
            rows = [((k[1], k[2], info[inst]["A"], "lowest" + ("" if k[3] == "warm" else "，每轮随机初态")),
                     cell(v, info[inst]["optimum"]))
                    for k, v in groups.items() if k[0] == inst]
            table(f"random graph n={inst[0]} seed={inst[1]}", rows)
            summary["random_graphs"][f"n={inst[0]} seed={inst[1]}"] = {" | ".join(map(str, k)): c for k, c in rows}
        summary["random_graph_instances"] = data["instances"]
    (D / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
