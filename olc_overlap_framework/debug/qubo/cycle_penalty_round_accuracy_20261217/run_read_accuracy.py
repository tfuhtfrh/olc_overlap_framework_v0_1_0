"""Probability that one Tabu read is a ground state, on the Hamiltonians a perfect solver would produce.

    python run_read_accuracy.py OUT_DIR [--jobs 10] [--reads 80] [--restarts 30,300,3000] [--instances 0,1,2]

For every round t of the exact iteration (mixed design, accumulated cuts, same A as run_diag.py) the Hamiltonian
of that round is sampled with Tabu from random starts, `reads` independent reads per restart budget.  The
multi-round loop uses 8 reads per round, so the chance that a round succeeds is about 1 - (1 - p)^8.
Writes OUT_DIR/read_accuracy.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import run_diag as rd
from run_diag import exact_cuts, harness, multiround, rg


def exact_rounds(problem, info):
    """Cut set and ground energy at every round of the exact iteration."""
    nodes, edges, _, cost, _, _ = problem
    cuts, known, out = [], set(), []
    while True:
        sel, e = exact_cuts.solve(nodes, edges, cost, "exact", info["A"], cuts)
        s = set(sel)
        out.append((list(cuts), e))
        new = [c for c in multiround.find_cycles([int(i in s) for i in range(len(edges))], nodes, edges)
               if frozenset(c) not in known][:multiround.MAX_NEW_PER_ROUND]
        if not new:
            return out
        cuts += new
        known |= {frozenset(c) for c in new}


def one(task):
    inst, rnd, cuts, e_ground, restarts, seed, reads = task
    problem, info = rd._P[inst]
    nodes, edges, reward, cost, _, _ = problem
    m, n = len(edges), len(nodes)
    h0 = harness.base_bqm(nodes, edges, cost)
    bqm, _ = multiround.build(problem, rd.DESIGN, info["A"], cuts, [])
    rng = random.Random(seed)
    hits = feas = 0
    gaps, t0 = [], time.perf_counter()
    for k in range(reads):
        initial = {v: rng.randrange(2) for v in bqm.variables}
        s = multiround.sample("tabu", {"num_restarts": restarts}, bqm, initial, seed + 7919 * k, 1)[0]
        bits = [s[i] for i in range(m)]
        eff = float(h0.energy({i: bits[i] for i in range(m)})
                    + info["A"] * sum(all(bits[i] for i in c) for c in cuts))
        assert eff > e_ground - rd.TOL
        hits += eff < e_ground + rd.TOL
        _, conflicts, nsel = harness.path_metrics(bits, nodes, edges, reward)
        feas += conflicts == 0 and nsel == n - 1
        gaps.append(eff - e_ground)
    return {"instance": list(inst), "round": rnd, "cuts": len(cuts), "variables": len(bqm.variables),
            "restarts": restarts, "reads": reads, "ground": hits, "feasible": feas, "gaps": gaps,
            "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--reads", type=int, default=80)
    ap.add_argument("--restarts", default="30,300,3000")
    ap.add_argument("--instances", default="0,1,2")
    args = ap.parse_args()
    problems = {rg.INSTANCES[int(i)]: rg.certify(*rg.INSTANCES[int(i)]) for i in args.instances.split(",")}
    tasks = []
    for inst, (problem, info) in problems.items():
        for t, (cuts, e) in enumerate(exact_rounds(problem, info), 1):
            for r in (int(x) for x in args.restarts.split(",")):
                for b in range(args.reads // 10):  # blocks of 10 reads, so that long budgets spread over workers
                    tasks.append((inst, t, cuts, e, r, 1000 * b + t, 10))
    tasks.sort(key=lambda t: -t[4])
    with Pool(args.jobs, initializer=rd._init, initargs=(problems,)) as pool:
        rs = pool.map(one, tasks, chunksize=1)
    for inst in problems:
        for r in sorted({x["restarts"] for x in rs}):
            q = [x for x in rs if tuple(x["instance"]) == inst and x["restarts"] == r]
            per = [f"{sum(x['ground'] for x in q if x['round'] == t)}" for t in sorted({x["round"] for x in q})]
            n = sum(x["reads"] for x in q)
            print(json.dumps({"instance": inst, "restarts": r, "ground_reads": f"{sum(x['ground'] for x in q)}/{n}",
                              "feasible_reads": f"{sum(x['feasible'] for x in q)}/{n}",
                              "ground_reads_by_round": " ".join(per), "reads_per_round": args.reads,
                              "sec_per_read": round(sum(x["seconds"] for x in q) / n, 3)}), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "read_accuracy.json").write_text(json.dumps(rs) + "\n")


if __name__ == "__main__":
    main()
