"""Multi-round runs on complex144: samplers x penalty designs x seeds.

    python run_multiround.py OUT_DIR [--smoke] [--jobs 4] [--only NAME] [--dataset DIR]

Experiments (each writes OUT_DIR/<name>.json):
  main       : SQA / SA / Tabu  x  slack / product / mixed / cut_edge / linear_replace / linear_accumulate,
               A = 0.3, 12 rounds, 8 reads per round, 12 seeds
  a_scan     : mixed and linear_replace with A = 0.05, 0.1, 1.0 (A = 0.3 is in main)
  all_reads  : mixed and slack, registering the cycles of every feasible read instead of the lowest read only
  policy     : registration policies lowest / incumbent / short12 (see multiround.run_trial) for mixed and
               product, with SQA, Tabu 100 ms and Tabu 20 ms
  forced_long_cycle : a 97-edge cycle is registered before round 1 (the cycle of the lowest-energy feasible
               state that contains a 97-edge cycle); Tabu 100 ms and SQA with product / slack / mixed / cut_edge
  tabu_budget, tabu_a_scan, tabu_forced_long_cycle : the Tabu parts again with a budget in restarts
               (10 / 30 / 100 per read) instead of a wall-clock limit, each with warm and with random starts
  tabu_policy : registration policies short12 / incumbent with random starts, where Tabu does meet long cycles
  sampler_scan : mixed with a longer SQA (4800 sweeps) and a hand-tuned long SA; linear_replace with Tabu 20 ms
               (mixed with Tabu 20 ms is in policy)
Trials are independent processes (one core each); Tabu's time limit is wall-clock, so do not
run more jobs than cores.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multiround  # noqa: E402
from multiround import harness  # noqa: E402

OPTIMUM = harness.CERT
SAMPLERS = {
    "sqa_b5": ("sqa", dict(sweeps=1200, beta=5.0, gamma=1.0, trotter=8)),
    "sa_default": ("sa", dict(sweeps=1200)),
    "tabu_100ms": ("tabu", dict(timeout_ms=100)),
}
EXTRA_SAMPLERS = {
    "sqa_b5_4800": ("sqa", dict(sweeps=4800, beta=5.0, gamma=1.0, trotter=8)),
    "sa_tuned_120000": ("sa", dict(sweeps=120000, beta_min=0.003, beta_max=30.0)),
    "tabu_20ms": ("tabu", dict(timeout_ms=20)),
    # Tabu with a budget in restarts (independent of machine load); 30 restarts take about 0.09 s per read here
    "tabu_r10": ("tabu", dict(num_restarts=10)),
    "tabu_r30": ("tabu", dict(num_restarts=30)),
    "tabu_r100": ("tabu", dict(num_restarts=100)),
}
ALL_SAMPLERS = {**SAMPLERS, **EXTRA_SAMPLERS}
_PROBLEM = None
_FORCED = None


def long_cycle(problem, length=97):
    """The `length`-edge cycle of the lowest-energy feasible state that contains one (edge indices in cycle order)."""
    from run_shared_aux_check import cycles_in, feasible_states
    nodes, edges, _, cost, _, _ = problem
    best = None
    for state in feasible_states(nodes, edges):
        for cyc in cycles_in(state, nodes, edges):
            if len(cyc) == length:
                e = sum(cost[edges[i]] for i in state)
                if best is None or e < best[0]:
                    best = (e, state, cyc)
    bits = [0] * len(edges)
    for i in best[1]:
        bits[i] = 1
    return next(c for c in multiround.find_cycles(bits, nodes, edges) if len(c) == length)


def _init(dataset, forced):
    global _PROBLEM, _FORCED
    _PROBLEM = harness.load(dataset)
    _FORCED = forced


def _one(task):
    sampler, design, a, seed, rounds, reads, cut_source, start = task
    kind, params = ALL_SAMPLERS[sampler]
    r = multiround.run_trial(_PROBLEM, OPTIMUM, kind, params, design, a, seed, rounds, reads, cut_source,
                             initial_cuts=_FORCED, start=start)
    r["sampler_name"] = sampler
    return r


def summarize(rs):
    n = len(rs)
    ws = [r["best_weight"] for r in rs if r["best_weight"] is not None]
    opt_rounds = [r["first_round_any_read_is_optimum"] for r in rs if r["first_round_any_read_is_optimum"]]
    stops = [r for r in rs if r["first_round_lowest_is_path"] is not None]
    out = {
        "trials": n, "legal": len(ws), "optimum": sum(r["optimum_reached"] for r in rs),
        "first_optimum_round_median": statistics.median(opt_rounds) if opt_rounds else None,
        "first_optimum_rounds": sorted(opt_rounds),
        "mean_best": round(statistics.mean(ws)) if ws else None,
        "min_best": min(ws) if ws else None, "max_best": max(ws) if ws else None,
        "mean_gap_percent": round(100 * statistics.mean((OPTIMUM - w) / OPTIMUM for w in ws), 3) if ws else None,
        "lowest_read_became_path": len(stops),
        "lowest_read_path_is_optimum": sum(r["weight_at_that_round"] == OPTIMUM for r in stops),
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rs), 1),
        "max_variables": max(r["max_variables"] for r in rs),
        "feasible_reads_percent": round(100 * sum(g["reads_feasible"] for r in rs for g in r["log"])
                                        / sum(r["reads"] * len(r["log"]) for r in rs), 1),
    }
    cuts = [r["final_cycles_registered"] for r in rs if r["final_cycles_registered"] is not None]
    if cuts:
        out["mean_cycles_registered"] = round(statistics.mean(cuts), 1)
        out["max_cycles_registered"] = max(cuts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only")
    ap.add_argument("--dataset", default=str(HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [2026121601 + i for i in range(2 if args.smoke else 12)]
    rounds, reads = (3, 4) if args.smoke else (12, 8)
    samplers = list(SAMPLERS)
    experiments = {
        "main": [(s, d, 0.3, "lowest") for s in samplers
                 for d in ("slack", "product", "mixed", "cut_edge", "linear_replace", "linear_accumulate")],
        "a_scan": [(s, d, a, "lowest") for s in samplers for d in ("mixed", "linear_replace")
                   for a in (0.05, 0.1, 1.0)],
        "all_reads": [(s, d, 0.3, "all") for s in samplers for d in ("mixed", "slack")],
        "policy": [(s, d, 0.3, src) for s in ("tabu_100ms", "tabu_20ms", "sqa_b5") for d in ("mixed", "product")
                   for src in ("lowest", "incumbent", "short12")],
        "forced_long_cycle": [(s, d, 0.3, "lowest") for s in ("tabu_100ms", "sqa_b5")
                              for d in ("product", "slack", "mixed", "cut_edge")],
        "sampler_scan": [("tabu_20ms", "linear_replace", 0.3, "lowest"), ("sqa_b5_4800", "mixed", 0.3, "lowest"),
                         ("sa_tuned_120000", "mixed", 0.3, "lowest")],
        # Tabu with a restart budget; the 5th entry is the start of rounds 2.. ("warm" or "random")
        "tabu_budget": [("tabu_r30", d, 0.3, "lowest", st)
                        for d in ("mixed", "slack", "product", "cut_edge", "linear_replace") for st in ("warm", "random")]
                       + [("tabu_r10", d, 0.3, "lowest", st) for d in ("mixed", "linear_replace") for st in ("warm", "random")]
                       + [("tabu_r100", "mixed", 0.3, "lowest", st) for st in ("warm", "random")],
        "tabu_a_scan": [("tabu_r30", "mixed", a, "lowest", st) for a in (0.05, 0.1, 1.0) for st in ("warm", "random")],
        "tabu_forced_long_cycle": [("tabu_r30", d, 0.3, "lowest", st) for d in ("product", "slack", "mixed", "cut_edge")
                                   for st in ("warm", "random")],
        # registration policies where long cycles do turn up with Tabu: random starts (the "lowest" cells repeat tabu_budget)
        "tabu_policy": [(s, d, 0.3, src, "random") for s in ("tabu_r10", "tabu_r30") for d in ("mixed", "product")
                        for src in ("short12", "incumbent")] + [("tabu_r10", "product", 0.3, "lowest", "random")],
    }
    # clean timing on an otherwise idle machine, run with --jobs 1 and with --jobs 4 (only on request: --only timing)
    experiments["timing"] = [("tabu_r30", "mixed", 0.3, "lowest"), ("sqa_b5", "mixed", 0.3, "lowest")]
    experiments = {k: [c if len(c) == 5 else (*c, "warm") for c in v] for k, v in experiments.items()}
    for name, cells in experiments.items():
        if (args.only and name not in args.only.split(",")) or (name == "timing" and not args.only):
            continue
        tasks = [(s, d, a, seed, rounds, reads, src, st) for s, d, a, src, st in cells for seed in seeds]
        t0 = time.time()
        forced = [long_cycle(harness.load(args.dataset))] if "forced_long_cycle" in name else None
        with Pool(args.jobs, initializer=_init, initargs=(args.dataset, forced)) as pool:
            results = pool.map(_one, tasks, chunksize=1)
        table = {}
        for s, d, a, src, st in cells:
            rs = [r for r in results
                  if (r["sampler_name"], r["design"], r["A"], r["cut_source"], r["start"]) == (s, d, a, src, st)]
            key = f"{s} | {d} | A={a} | cuts from {src} | {st} start"
            table[key] = summarize(rs)
            print(name, key, json.dumps(table[key]), flush=True)
        wall = round(time.time() - t0, 1)
        print(name, "wall seconds", wall, "jobs", args.jobs, flush=True)
        if not args.smoke:
            (out / f"{name}.json").write_text(json.dumps(
                {"dataset": "CHM13_complex144", "optimum": OPTIMUM, "seeds": seeds, "rounds": rounds,
                 "reads_per_round": reads, "samplers": ALL_SAMPLERS, "M_ratio": multiround.M_RATIO,
                 "forced_initial_cycle": [list(c) for c in forced] if forced else None,
                 "max_new_cycles_per_round": multiround.MAX_NEW_PER_ROUND,
                 "jobs": args.jobs, "wall_seconds": wall, "summary": table, "trials": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
