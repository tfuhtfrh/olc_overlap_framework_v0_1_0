"""Why do multi-round Tabu runs fail on the random graphs: solver accuracy per round, or the method?

    python run_diag.py OUT_DIR --arms ARM[,ARM...] [--jobs 10] [--rounds 100] [--seeds 12] [--instances 0,1,2]

Same loop as ../cycle_penalty_multiround_20261216/multiround.py (mixed design, accumulated exact cuts,
8 reads per round, per-instance A), with three differences:
  * round cap 100 instead of 20;
  * every round the current Hamiltonian is also solved exactly (HiGHS), so each round records whether the
    lowest of the reads is a true ground state (energy equal within 1e-6), and whether that ground state
    is already the optimal Hamilton path (= the registered cycles suffice);
  * a trial stops early once the lowest read IS the optimal path (later rounds would not change anything).

The exact solve is restricted to states that satisfy the degree and count constraints.  That is the global
ground state: costs are >= 0, so every violating state has energy >= 32, and the optimal path (always
available, never penalised) is checked to lie below 32.

Arms are SOLVER:POLICY:START
  SOLVER : exact (the ground state itself is the read: the method with a perfect solver) or tabu_r<N>
  POLICY : lowest (register every new cycle of the lowest read, at most 10 per round, shortest first)
           or short12 (only those with at most 12 edges)
  START  : warm (from the previous lowest read) or random (fresh random bits every round)
Writes OUT_DIR/<arm with - for :>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle_penalty_multiround_20261216"))

import multiround  # noqa: E402
import run_random_graphs as rg  # noqa: E402
from multiround import harness  # noqa: E402
import exact_cuts  # noqa: E402

DESIGN, READS, SHORT, TOL = "mixed", 8, 12, 1e-6
_P = {}


def _init(problems):
    _P.update(problems)


def trial(task):
    inst, arm, seed, rounds = task
    solver, policy, start = arm.split(":")
    problem, info = _P[inst]
    nodes, edges, reward, cost, norm, ref = problem
    a, optimum, e_star = info["A"], info["optimum"], info["optimal_path_energy"]
    assert e_star < harness.COUNT_PENALTY
    m, n = len(edges), len(nodes)
    h0 = harness.base_bqm(nodes, edges, cost)
    rng = random.Random(seed)
    edge_bits = [rng.randrange(2) for _ in range(m)]
    cuts, known, log = [], set(), []
    ground, t_exact, t_sample = None, 0.0, 0.0
    any_opt, low_path, status = None, None, "round_cap"
    for it in range(1, rounds + 1):
        if ground is None:  # only re-solved when the cut set changed
            t0 = time.perf_counter()
            sel, e_ground = exact_cuts.solve(nodes, edges, cost, "exact", a, cuts)
            s = set(sel)
            gbits = [int(i in s) for i in range(m)]
            gcyc = multiround.find_cycles(gbits, nodes, edges)
            ground = (e_ground, gbits, gcyc)
            t_exact += time.perf_counter() - t0
        e_ground, gbits, gcyc = ground
        t0 = time.perf_counter()
        if solver == "exact":
            reads, nvars = [gbits], None
        else:
            bqm, meta = multiround.build(problem, DESIGN, a, cuts, [])
            nvars = len(bqm.variables)
            if start == "random" and it > 1:
                initial = {v: rng.randrange(2) for v in bqm.variables}
            else:
                initial = {i: edge_bits[i] for i in range(m)}
                for cid, cyc, gadget in meta:
                    initial.update(multiround.aux_values(cid, cyc, gadget, edge_bits))
            res = multiround.sample("tabu", {"num_restarts": int(solver.split("_r")[1])}, bqm, initial,
                                    seed + 1000 * it, READS)
            reads = [[r[i] for i in range(m)] for r in res]
        t_sample += time.perf_counter() - t0
        scored, n_feas, n_opt, n_ground = [], 0, 0, 0
        for bits in reads:
            full = sum(all(bits[i] for i in cyc) for cyc in cuts)
            eff = float(h0.energy({i: bits[i] for i in range(m)}) + a * full)
            assert eff > e_ground - TOL, "a read lies below the exact ground state"
            weight, conflicts, nsel = harness.path_metrics(bits, nodes, edges, reward)
            feas = conflicts == 0 and nsel == n - 1
            n_feas += feas
            n_opt += weight == optimum
            n_ground += eff < e_ground + TOL
            scored.append((eff, bits, weight, feas))
        eff, edge_bits, low_weight, low_feas = min(scored, key=lambda t: t[0])
        cycles = multiround.find_cycles(edge_bits, nodes, edges)
        fresh = [c for c in cycles if frozenset(c) not in known]
        new = [c for c in fresh if policy != "short12" or len(c) <= SHORT][:multiround.MAX_NEW_PER_ROUND]
        if n_opt and any_opt is None:
            any_opt = it
        if low_weight is not None and low_path is None:
            low_path = (it, low_weight)
        log.append({
            "round": it, "cuts": len(cuts), "variables": nvars,
            "ground_minus_path": e_ground - e_star,         # 0 when the registered cycles suffice
            "ground_is_optimal_path": e_ground > e_star - TOL,
            "ground_new_cycle_lengths": [len(c) for c in gcyc if frozenset(c) not in known],
            "lowest_minus_ground": eff - e_ground, "lowest_is_ground": eff < e_ground + TOL,
            "reads_ground": n_ground, "reads_feasible": n_feas, "reads_optimum": n_opt,
            "lowest_feasible": bool(low_feas), "lowest_weight_if_path": low_weight,
            "lowest_known_cycles": len(cycles) - len(fresh), "lowest_new_cycles": [len(c) for c in fresh],
            "registered": [len(c) for c in new],
        })
        if low_weight == optimum:
            status = "optimum"
            break
        if solver == "exact" and not new:
            status = "stuck"  # a perfect solver returns the same state for ever
            break
        if new:
            cuts += new
            known |= {frozenset(c) for c in new}
            ground = None
    return {"instance": list(inst), "arm": arm, "seed": seed, "status": status, "rounds_run": len(log),
            "first_round_any_read_optimum": any_opt, "first_round_lowest_is_path": low_path,
            "cut_lengths": [len(c) for c in cuts], "seconds_sampling": t_sample, "seconds_exact": t_exact, "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--instances", default="0,1,2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    instances = [rg.INSTANCES[int(i)] for i in args.instances.split(",")]
    _init({inst: rg.certify(*inst) for inst in instances})  # certified once, then passed to the workers
    with Pool(args.jobs, initializer=_init, initargs=(dict(_P),)) as pool:
        for arm in args.arms.split(","):
            seeds = [2026121601 + i for i in range(1 if arm.startswith("exact") else args.seeds)]
            t0 = time.time()
            rs = pool.map(trial, [(i, arm, s, args.rounds) for i in reversed(instances) for s in seeds], chunksize=1)
            for inst in instances:
                q = [r for r in rs if tuple(r["instance"]) == inst]
                rounds = [g for r in q for g in r["log"]]
                print(json.dumps({
                    "arm": arm, "instance": inst, "trials": len(q), "optimum": sum(r["status"] == "optimum" for r in q),
                    "rounds_run": sorted(r["rounds_run"] for r in q),
                    "rounds_lowest_is_ground": f"{sum(g['lowest_is_ground'] for g in rounds)}/{len(rounds)}",
                    "cuts": sorted(len(r["cut_lengths"]) for r in q),
                    "cuts_suffice_at_end": sum(r["log"][-1]["ground_is_optimal_path"] for r in q),
                    "sec_sampling": round(sum(r["seconds_sampling"] for r in q) / len(q), 1),
                    "sec_exact": round(sum(r["seconds_exact"] for r in q) / len(q), 1)}), flush=True)
            print(arm, "wall seconds", round(time.time() - t0, 1), flush=True)
            (out / (arm.replace(":", "-") + ".json")).write_text(json.dumps(
                {"arm": arm, "design": DESIGN, "reads": READS, "round_cap": args.rounds, "seeds": seeds,
                 "instances": [_P[i][1] for i in instances], "trials": rs}) + "\n")


if __name__ == "__main__":
    main()
