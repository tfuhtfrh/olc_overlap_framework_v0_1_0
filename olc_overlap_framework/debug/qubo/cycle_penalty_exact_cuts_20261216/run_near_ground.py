"""Near-ground-state version of the solver assumption (Theorem 6 of the proof), on complex144.

1. Window sizes: cycle states and Hamilton paths with cost <= E* + delta, and the cycles they contain.
2. Per-read energy gaps: fraction of independent reads within delta of the ground energy, for H0 and for
   H0 plus exact cuts on the 3-edge cycle, on the 2-edge cycle, and on both (the two cycle states of the window).
3. Sampled accumulated iteration with exact (product) cuts: every read starts from uniformly random
   bits, the cycles of the lowest-energy read are registered when it is feasible; first round in
   which the optimal path is read.

Samplers as in run_ground_state_rate.py. Writes results/near_ground_complex144.json. About 4 minutes.
"""
import json
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
from run_shared_aux_check import cycles_in, feasible_states  # noqa: E402

DATASET = HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
A = 0.3
DELTAS = [0.0, 0.015, 0.03, 0.1, 0.28]
SAMPLERS = {
    "sqa": {"beta": 5.0, "gamma": 1.0, "trotter": 8, "sweeps": 1200},
    "sa": {"sweeps": 1200},
    "tabu": {"timeout_ms": 100},
}
GAP_READS = 60
ITER = {"tabu": {"trials": 12, "rounds": 10, "reads": 4}, "sqa": {"trials": 6, "rounds": 10, "reads": 4}}


def main():
    nodes, edges, reward, cost, norm, ref = harness.load(DATASET)
    m, n = len(edges), len(nodes)
    costv = np.array([cost[e] for e in edges])
    states = feasible_states(nodes, edges)
    cyc_of = [cycles_in(s, nodes, edges) for s in states]
    energy = np.array([costv[list(s)].sum() for s in states])
    paths = [i for i in range(len(states)) if not cyc_of[i]]
    k_opt = min(paths, key=lambda i: energy[i])
    e_opt = float(energy[k_opt])
    k_cyc = int(np.argmin(energy))
    path_costs = sorted(set(round(float(energy[i]), 9) for i in paths))
    out = {"A": A, "E_opt": e_opt, "m_N-1": float(energy.min()), "gap_to_second_best_path": path_costs[1] - path_costs[0]}

    # ---- 1. windows
    windows = []
    for d in DELTAS:
        w = [i for i in range(len(states)) if cyc_of[i] and energy[i] <= e_opt + d + 1e-12]
        windows.append({
            "delta": d, "cycle_states": len(w), "their_cycles": len(set(c for i in w for c in cyc_of[i])),
            "cycle_lengths": sorted(len(c) for c in set(c for i in w for c in cyc_of[i])),
            "hamilton_paths": sum(1 for i in paths if energy[i] <= e_opt + d + 1e-12),
        })
        print(windows[-1], flush=True)
    out["windows"] = windows

    def bits_of(k):
        b = [0] * m
        for i in states[k]:
            b[i] = 1
        return b

    x_opt, x_cyc = bits_of(k_opt), bits_of(k_cyc)

    def build(cycles):
        bqm = harness.base_bqm(nodes, edges, cost)
        meta = harness.add_product(bqm, cycles, A) if cycles else []
        return bqm, meta

    def full(bits, meta):
        s = {i: bits[i] for i in range(m)}
        s.update(harness.warm_aux(meta, bits))
        return s

    def feasible(bits):
        weight, conflicts, count = harness.path_metrics(bits, nodes, edges, reward)
        return conflicts == 0 and count == n - 1, weight

    def ordered_cycles(bits):
        """Cycles of a feasible state, edges in cycle order."""
        sel = [i for i in range(m) if bits[i]]
        succ = {edges[i][0]: i for i in sel}
        res = []
        for c in cycles_in(sel, nodes, edges):
            start = min(c)
            seq, i = [start], succ[edges[start][1]]
            while i != start:
                seq.append(i)
                i = succ[edges[i][1]]
            res.append(tuple(seq))
        return res

    def describe(s, meta, gap):
        """Short description of one read: gap, feasibility, cycle lengths, whether the auxiliaries are minimising."""
        bits = [s[i] for i in range(m)]
        ok, weight = feasible(bits)
        if not ok:
            return "infeasible"
        lengths = sorted(len(c) for c in ordered_cycles(bits))
        aux_ok = all(s[k] == v for k, v in harness.warm_aux(meta, bits).items())
        what = f"Hamilton path, weight {weight}" if not lengths else f"path plus cycles of lengths {lengths}"
        return f"gap {gap:.4f}: {what}; auxiliaries {'minimising' if aux_ok else 'not minimising'}"

    # ---- 2. energy gaps of independent reads
    gap_cells = []
    first_cycle = ordered_cycles(x_cyc)
    # second cycle state of the window (path plus a 2-edge cycle), the state Tabu usually returns on H0
    k_b = [i for i in np.argsort(energy) if cyc_of[i] and i != k_cyc][0]
    assert energy[k_b] <= e_opt + 0.015
    second_cycle = ordered_cycles(bits_of(int(k_b)))
    out["second_cycle_state_gap_above_E_opt"] = float(energy[k_b] - e_opt)
    for name, cycles, x_ground in [("H0", [], x_cyc),
                                   ("H0 + cut on the 3-edge cycle", first_cycle, x_opt),
                                   ("H0 + cut on the 2-edge cycle", second_cycle, x_cyc),
                                   ("H0 + both cuts", first_cycle + second_cycle, x_opt)]:
        bqm, meta = build(cycles)
        e_ground = bqm.energy(full(x_ground, meta))
        variables = list(bqm.variables)
        for kind, params in SAMPLERS.items():
            rng = random.Random(zlib.crc32(f"{name}|{kind}".encode()))
            gaps, kinds = [], Counter()
            for r in range(GAP_READS):
                init = {v: rng.randint(0, 1) for v in variables}
                s = harness.sample(kind, params, bqm, init, 200000 + 7919 * r + rng.randint(0, 999), 1)[0]
                gaps.append(bqm.energy(s) - e_ground)
                kinds[describe(s, meta, gaps[-1])] += 1
            assert min(gaps) > -1e-9
            cell = {"hamiltonian": name, "sampler": kind, "reads": GAP_READS, "start": "random",
                    "reads_within_delta": {str(d): int(sum(g <= d + 1e-9 for g in gaps)) for d in DELTAS},
                    "gap_quantiles_min_q25_median_q75_max": [float(np.quantile(gaps, q)) for q in (0, .25, .5, .75, 1)],
                    "most_common_reads": [{"read": k, "count": c} for k, c in kinds.most_common(4)]}
            gap_cells.append(cell)
            print(cell, flush=True)
    out["energy_gaps"] = gap_cells

    # ---- 3. sampled accumulated iteration with exact cuts
    runs = []
    for kind, cfg in ITER.items():
        params = SAMPLERS[kind]
        for trial in range(cfg["trials"]):
            rng = random.Random(31337 + 101 * trial + len(kind))
            cycles, first_opt, best_w, log = [], None, None, []
            t0 = time.time()
            for rnd in range(1, cfg["rounds"] + 1):
                bqm, meta = build(cycles)
                variables = list(bqm.variables)
                reads = []
                for r in range(cfg["reads"]):
                    init = {v: rng.randint(0, 1) for v in variables}
                    s = harness.sample(kind, params, bqm, init, rng.randint(0, 10 ** 8), 1)[0]
                    bits = [s[i] for i in range(m)]
                    ok, weight = feasible(bits)
                    reads.append((bqm.energy(s), bits, ok, weight))
                    if weight is not None:
                        best_w = weight if best_w is None else max(best_w, weight)
                    if bits == x_opt and first_opt is None:
                        first_opt = rnd
                e_low, bits, ok, weight = min(reads, key=lambda t: t[0])
                new = [c for c in (ordered_cycles(bits) if ok else []) if set(c) not in [set(d) for d in cycles]]
                log.append({"round": rnd, "variables": len(variables), "lowest_read_feasible": bool(ok),
                            "lowest_read_energy_minus_E_opt": float(e_low - e_opt),
                            "lowest_read_is_path": weight is not None, "new_cycle_lengths": [len(c) for c in new]})
                cycles += new
                if first_opt is not None:
                    break
            run = {"sampler": kind, "trial": trial, "reads_per_round": cfg["reads"], "max_rounds": cfg["rounds"],
                   "first_round_with_optimal_path": first_opt, "best_path_weight": best_w,
                   "registered_cycle_lengths": [len(c) for c in cycles], "seconds": round(time.time() - t0, 1), "log": log}
            runs.append(run)
            print({k: run[k] for k in ("sampler", "trial", "first_round_with_optimal_path", "best_path_weight",
                                       "registered_cycle_lengths", "seconds")}, flush=True)
    out["accumulated_iteration"] = runs
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "near_ground_complex144.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
