"""Multi-round runs on complex144: samplers x penalty designs x seeds.

    python run_multiround.py OUT_DIR [--smoke] [--jobs 4] [--only NAME] [--dataset DIR]

Experiments (each writes OUT_DIR/<name>.json):
  main       : SQA / SA / Tabu  x  slack / product / mixed / cut_edge / linear_replace / linear_accumulate,
               A = 0.3, 12 rounds, 8 reads per round, 12 seeds
  a_scan     : mixed and linear_replace with A = 0.05, 0.1, 1.0 (A = 0.3 is in main)
  all_reads  : mixed and slack, registering the cycles of every feasible read instead of the lowest read only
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
_PROBLEM = None


def _init(dataset):
    global _PROBLEM
    _PROBLEM = harness.load(dataset)


def _one(task):
    sampler, design, a, seed, rounds, reads, cut_source = task
    kind, params = SAMPLERS[sampler]
    r = multiround.run_trial(_PROBLEM, OPTIMUM, kind, params, design, a, seed, rounds, reads, cut_source)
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
    }
    for name, cells in experiments.items():
        if args.only and name != args.only:
            continue
        tasks = [(s, d, a, seed, rounds, reads, src) for s, d, a, src in cells for seed in seeds]
        t0 = time.time()
        with Pool(args.jobs, initializer=_init, initargs=(args.dataset,)) as pool:
            results = pool.map(_one, tasks, chunksize=1)
        table = {}
        for s, d, a, src in cells:
            rs = [r for r in results if (r["sampler_name"], r["design"], r["A"], r["cut_source"]) == (s, d, a, src)]
            key = f"{s} | {d} | A={a} | cuts from {src}"
            table[key] = summarize(rs)
            print(name, key, json.dumps(table[key]), flush=True)
        print(name, "wall seconds", round(time.time() - t0, 1), flush=True)
        if not args.smoke:
            (out / f"{name}.json").write_text(json.dumps(
                {"dataset": "CHM13_complex144", "optimum": OPTIMUM, "seeds": seeds, "rounds": rounds,
                 "reads_per_round": reads, "samplers": SAMPLERS, "M_ratio": multiround.M_RATIO,
                 "max_new_cycles_per_round": multiround.MAX_NEW_PER_ROUND,
                 "summary": table, "trials": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
