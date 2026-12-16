"""Sampler comparison on the same outer loop (linear penalty, A = 0.3). About 5 minutes.

    python run_samplers.py [dataset_dir] [--smoke]

Writes results/control_stage1_linear.json and results/qubo_level_check_one_cut.json.
"""
from __future__ import annotations

import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

from dwave.samplers import TabuSampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exact_cuts  # noqa: E402
import harness  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SMOKE = "--smoke" in sys.argv
DATASET = Path(ARGS[0]) if ARGS else HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
OUT = HERE / "results"
SEEDS = [2026121601 + i for i in range(1 if SMOKE else 12)]
CONFIGS = {
    "sqa_b5": ("sqa", dict(sweeps=1200, beta=5.0, gamma=1.0, trotter=8)),
    "sqa_b20": ("sqa", dict(sweeps=1200, beta=20.0, gamma=1.0, trotter=8)),
    "sa_default": ("sa", dict(sweeps=1200)),
    "tabu_100ms": ("tabu", dict(timeout_ms=100)),
}


def summarize(rs):
    ws = [r["best_weight"] for r in rs if r["best_weight"] is not None]
    return {"trials": len(rs), "legal": len(ws), "optimum": sum(r["optimum"] for r in rs),
            "mean_best": round(statistics.mean(ws)) if ws else None,
            "max_best": max(ws) if ws else None, "min_best": min(ws) if ws else None,
            "mean_seconds": round(statistics.mean(r["seconds"] for r in rs), 1)}


def add_slack(bqm, cycles, a):
    for ci, cyc in enumerate(cycles):
        ws, rem, p = [], len(cyc) - 1, 1
        while rem > 0:
            w = min(p, rem)
            ws.append(w)
            rem -= w
            p *= 2
        terms = [(i, 1.0) for i in cyc] + [(("s", ci, k), float(w)) for k, w in enumerate(ws)]
        bqm.add_linear_equality_constraint(terms, a, -(len(cyc) - 1))


def add_cut_edge(bqm, cycles, a):
    for ci, cyc in enumerate(cycles):
        bqm.add_linear_equality_constraint([(("b", ci, k), 1.0) for k in range(len(cyc))], a, -1.0)
        for k, i in enumerate(cyc):
            bqm.add_quadratic(i, ("b", ci, k), a)


def main():
    OUT.mkdir(exist_ok=True)
    problem = harness.load(DATASET)
    nodes, edges, reward, cost, norm, ref = problem
    m = len(edges)

    results = {}
    for name, (kind, params) in CONFIGS.items():
        results[name] = [harness.run_trial(problem, kind, params, "linear", 0.3, s) for s in SEEDS]
        print(name, json.dumps(summarize(results[name])), [r["best_weight"] for r in results[name]], flush=True)
    if not SMOKE:
        (OUT / "control_stage1_linear.json").write_text(
            json.dumps({"design": "linear", "A": 0.3, "seeds": SEEDS, "results": results}, indent=1) + "\n")

    # H0 + the single cycle of H0's exact ground state, in each design: look for any state below the optimal path
    cut = exact_cuts.iterate(problem, "exact", math.inf, "accumulate")["penalised_cycles"]
    idx = {e: i for i, e in enumerate(edges)}
    opt_bits = [0] * m
    for u, v in zip(ref, ref[1:]):
        opt_bits[idx[(u, v)]] = 1
    designs = {"slack A=1": (add_slack, 1.0), "cut_edge A=0.3": (add_cut_edge, 0.3),
               "product A=0.3": (harness.add_product, 0.3)}
    check = {}
    for name, (fn, a) in designs.items():
        bqm = harness.base_bqm(nodes, edges, cost)
        fn(bqm, cut, a)
        aux = [v for v in bqm.variables if not isinstance(v, int)]
        e_opt = min(bqm.energy({**{i: opt_bits[i] for i in range(m)}, **dict(zip(aux, vals))})
                    for vals in itertools.product((0, 1), repeat=len(aux)))
        rng = random.Random(7)
        inits = [{v: rng.randrange(2) for v in bqm.variables} for _ in range(16)]
        resp = TabuSampler().sample(bqm, initial_states=inits, num_reads=16, seed=11,
                                    timeout=100 if SMOKE else 1000)
        energies = sorted(float(e) for e in resp.record.energy)
        best = resp.first.sample
        weight, _, _ = harness.path_metrics([best[i] for i in range(m)], nodes, edges, reward)
        check[name] = {"variables": len(bqm.variables), "couplings": len(bqm.quadratic),
                       "max_abs_coupling": max(abs(b) for b in bqm.quadratic.values()),
                       "energy_optimal_path": e_opt, "tabu_min_energy": energies[0],
                       "best_state_weight": weight}
        print(name, json.dumps(check[name]), flush=True)
    if not SMOKE:
        (OUT / "qubo_level_check_one_cut.json").write_text(json.dumps(check, indent=1) + "\n")


if __name__ == "__main__":
    main()
