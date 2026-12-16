"""Multi-round runs on small random directed graphs that need several exact cycle cuts.

    python run_random_graphs.py OUT_DIR [--explore] [--smoke] [--jobs 4]

Generator: n vertices on a line, a planted Hamilton path 0 -> 1 -> ... -> n-1, and extra edges
i -> i+d for d in {-3..3} \\ {0, 1}, each present with probability P_EXTRA. Rewards are integers
drawn uniformly from [W_LO, W_HI]; costs are (max reward - reward) / (largest difference), as for
complex144. The optimum and the number of rounds an exact solver needs are computed with HiGHS
(exact_cuts.iterate, accumulated hard cuts), so every instance has a certified optimum.

--explore prints, for a range of generator seeds, the exact number of rounds and the threshold
Delta0 = E* - (ground energy of H0); the INSTANCES list below was picked from that table.
On these graphs Delta0 is 0.5 to 3.7 (complex144: 0.0144), so A = 0.3 is below the threshold and
the iteration cannot work; each instance uses A = max(0.3, 1.25 * Delta0). This takes Delta0 from
the certified optimum; without it one would use (energy of any known path) - (ground energy of H0),
the second term being a min-cost matching.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import multiround  # noqa: E402
from multiround import harness  # noqa: E402
import exact_cuts  # noqa: E402  (same folder as harness)
from run_multiround import ALL_SAMPLERS  # noqa: E402

# (sampler, start of rounds 2..); Tabu uses the restart budget so that machine load does not matter
SAMPLER_CELLS = [("sqa_b5", "warm"), ("sa_default", "warm"), ("tabu_r30", "warm"), ("tabu_r30", "random")]

P_EXTRA, W_LO, W_HI = 0.5, 600, 1000
A_MIN, A_FACTOR = 0.3, 1.25  # per instance A = max(A_MIN, A_FACTOR * Delta0), Delta0 from the certified optimum
INSTANCES = [(30, 2), (40, 38), (40, 10)]  # picked from --explore: an exact solver with hard cuts needs 3, 8, 23 rounds
DESIGNS = ("mixed", "slack", "product", "linear_replace")


def generate(n, seed):
    rng = random.Random(1000003 * n + seed)
    nodes = [f"v{i:03d}" for i in range(n)]
    reward = {}
    for i in range(n - 1):
        reward[(nodes[i], nodes[i + 1])] = rng.randint(W_LO, W_HI)
    for i in range(n):
        for d in (-3, -2, -1, 2, 3):
            j = i + d
            if 0 <= j < n and rng.random() < P_EXTRA:
                reward[(nodes[i], nodes[j])] = rng.randint(W_LO, W_HI)
    edges = list(reward)
    shift = max(reward.values())
    norm = max(shift - reward[e] for e in edges)
    cost = {e: (shift - reward[e]) / norm for e in edges}
    return nodes, edges, reward, cost, norm


def certify(n, seed):
    """Exact optimum by accumulated hard cuts; returns (problem tuple, info dict)."""
    nodes, edges, reward, cost, norm = generate(n, seed)
    draft = (nodes, edges, reward, cost, norm, None)
    res = exact_cuts.iterate(draft, "exact", math.inf, "accumulate", max_rounds=400)
    assert res["status"] == "hamilton_path", res["status"]
    sel, energy = exact_cuts.solve(nodes, edges, cost, "exact", math.inf, res["penalised_cycles"])
    nxt = {edges[i][0]: edges[i][1] for i in sel}
    start = (set(nxt) - set(nxt.values())).pop()
    ref = [start]
    while ref[-1] in nxt:
        ref.append(nxt[ref[-1]])
    assert len(ref) == n and int(sum(reward[edges[i]] for i in sel)) == res["weight"]
    _, e0 = exact_cuts.solve(nodes, edges, cost, "exact", math.inf, [])
    # soft cuts with the A used by the samplers: how many rounds an exact solver needs
    a = max(A_MIN, math.ceil(100 * A_FACTOR * (energy - e0)) / 100)
    soft = exact_cuts.iterate(draft, "exact", a, "accumulate", max_rounds=400)
    info = {"n": n, "generator_seed": seed, "edges": len(edges), "optimum": res["weight"],
            "optimal_path_energy": energy, "delta0": energy - e0, "A": a,
            "exact_rounds_hard_cuts": res["rounds"],
            "exact_cut_lengths": sorted(len(c) for c in res["penalised_cycles"]),
            "exact_rounds_soft_A": soft["rounds"], "exact_status_soft_A": soft["status"],
            "exact_weight_soft_A": soft["weight"]}
    return (nodes, edges, reward, cost, norm, ref), info


_PROBLEMS = {}


def _init(instances):
    for n, seed in instances:
        _PROBLEMS[(n, seed)] = certify(n, seed)


def _one(task):
    inst, sampler, start, design, seed, rounds, reads = task
    problem, info = _PROBLEMS[inst]
    kind, params = ALL_SAMPLERS[sampler]
    r = multiround.run_trial(problem, info["optimum"], kind, params, design, info["A"], seed, rounds, reads,
                             start=start)
    r["sampler_name"], r["instance"] = sampler, list(inst)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.explore:
        rows = []
        for n in (30, 40, 50):
            for seed in range(40):
                _, info = certify(n, seed)
                rows.append(info)
                print(json.dumps(info), flush=True)
        (out / "random_graphs_explore.json").write_text(json.dumps(rows, indent=1) + "\n")
        return
    instances = INSTANCES[:1] if args.smoke else INSTANCES
    seeds = [2026121601 + i for i in range(2 if args.smoke else 12)]
    rounds, reads = (3, 4) if args.smoke else (20, 8)
    tasks = [(inst, s, st, d, seed, rounds, reads) for inst in instances for s, st in SAMPLER_CELLS for d in DESIGNS
             for seed in seeds]
    t0 = time.time()
    with Pool(args.jobs, initializer=_init, initargs=(instances,)) as pool:
        results = pool.map(_one, tasks, chunksize=1)
    _init(instances)
    table = {}
    for inst in instances:
        info = _PROBLEMS[inst][1]
        for s, st in SAMPLER_CELLS:
            for d in DESIGNS:
                rs = [r for r in results
                      if (tuple(r["instance"]), r["sampler_name"], r["start"], r["design"]) == (inst, s, st, d)]
                opt = info["optimum"]
                ws = [r["best_weight"] for r in rs if r["best_weight"] is not None]
                first = sorted(r["first_round_any_read_is_optimum"] for r in rs if r["first_round_any_read_is_optimum"])
                cuts = [r["final_cycles_registered"] for r in rs if r["final_cycles_registered"] is not None]
                key = f"n={inst[0]} seed={inst[1]} | {s} | {st} start | {d}"
                table[key] = {"trials": len(rs), "legal": len(ws), "optimum": sum(r["optimum_reached"] for r in rs),
                              "first_optimum_rounds": first,
                              "mean_gap_percent": round(100 * sum((opt - w) / opt for w in ws) / len(ws), 3) if ws else None,
                              "mean_cycles_registered": round(sum(cuts) / len(cuts), 1) if cuts else None,
                              "max_variables": max(r["max_variables"] for r in rs),
                              "mean_seconds": round(sum(r["seconds"] for r in rs) / len(rs), 1)}
                print(key, json.dumps(table[key]), flush=True)
    print("wall seconds", round(time.time() - t0, 1), flush=True)
    if not args.smoke:
        (out / "random_graphs.json").write_text(json.dumps(
            {"generator": {"p_extra": P_EXTRA, "w_lo": W_LO, "w_hi": W_HI}, "A_min": A_MIN, "A_factor": A_FACTOR,
             "seeds": seeds,
             "rounds": rounds, "reads_per_round": reads, "samplers": {s: ALL_SAMPLERS[s] for s, _ in SAMPLER_CELLS},
             "instances": [_PROBLEMS[i][1] for i in instances], "summary": table, "trials": results},
            indent=1) + "\n")


if __name__ == "__main__":
    main()
