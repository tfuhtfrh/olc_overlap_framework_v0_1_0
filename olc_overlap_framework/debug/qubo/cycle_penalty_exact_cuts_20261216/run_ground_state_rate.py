"""How often does one read return the ground state? (the quantity p of assumption (A) in the proof)

complex144, two Hamiltonians of the accumulated iteration:
  round 1: H0 (ground state = the path-plus-3-cycle state);
  round 2: H0 + exact cut on that 3-cycle (product design, A = 0.3; ground state = optimal path).
Samplers: SQA (beta 5, gamma 1, 8 slices, 1200 sweeps), SA (OpenJij default schedule, 1200 sweeps),
Tabu (100 ms per read). Each read is a separate call with its own seed. Starts: uniformly random
bits, and for round 2 also the round-1 ground state (what the outer loop does).

Writes results/ground_state_rate_complex144.json. About 1.5 minutes with the default 60 reads.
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
READS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
A = 0.3
SAMPLERS = [
    ("sqa", {"beta": 5.0, "gamma": 1.0, "trotter": 8, "sweeps": 1200}),
    ("sa", {"sweeps": 1200}),
    ("tabu", {"timeout_ms": 100}),
]


def main():
    nodes, edges, reward, cost, norm, ref = harness.load(DATASET)
    m = len(edges)
    costv = np.array([cost[e] for e in edges])
    states = feasible_states(nodes, edges)
    cyc_of = [cycles_in(s, nodes, edges) for s in states]
    energy = np.array([costv[list(s)].sum() for s in states])
    k_cyc = int(np.argmin(energy))                      # ground state of H0
    k_opt = min((i for i in range(len(states)) if not cyc_of[i]), key=lambda i: energy[i])
    assert len(cyc_of[k_cyc]) == 1

    def bits_of(k):
        b = [0] * m
        for i in states[k]:
            b[i] = 1
        return b

    x_cyc, x_opt = bits_of(k_cyc), bits_of(k_opt)
    # the detected cycle, edges in cycle order
    cycle = harness.current_cycles(x_cyc, nodes, edges)[0]

    h0 = harness.base_bqm(nodes, edges, cost)
    h1 = harness.base_bqm(nodes, edges, cost)
    meta = harness.add_product(h1, [cycle], A)

    def full(bits, with_aux):
        s = {i: bits[i] for i in range(m)}
        if with_aux:
            s.update(harness.warm_aux(meta, bits))
        return s

    cases = [
        ("round 1: H0", h0, False, x_cyc, [("random", None)]),
        ("round 2: H0 + one exact cut", h1, True, x_opt, [("random", None), ("previous ground state", x_cyc)]),
    ]
    out = {"reads_per_cell": READS, "A": A, "cycle_length": len(cycle), "cells": []}
    for name, bqm, with_aux, x_ground, starts in cases:
        e_ground = bqm.energy(full(x_ground, with_aux))
        variables = list(bqm.variables)
        for start_name, start_bits in starts:
            for kind, params in SAMPLERS:
                rng = random.Random(zlib.crc32(f"{name}|{start_name}|{kind}".encode()))
                t0 = time.time()
                gaps, n_edge, n_exact, n_feasible, n_path = [], 0, 0, 0, 0
                for r in range(READS):
                    if start_bits is None:
                        init = {v: rng.randint(0, 1) for v in variables}
                    else:
                        init = full(start_bits, with_aux)
                    s = harness.sample(kind, params, bqm, init, 100000 + 7919 * r + rng.randint(0, 999), 1)[0]
                    gap = bqm.energy(s) - e_ground
                    bits = [s[i] for i in range(m)]
                    weight, conflicts, count = harness.path_metrics(bits, nodes, edges, reward)
                    gaps.append(gap)
                    n_edge += bits == x_ground
                    n_exact += abs(gap) < 1e-9
                    n_feasible += (conflicts == 0 and count == len(nodes) - 1)
                    n_path += weight is not None
                cell = {
                    "hamiltonian": name, "variables": len(variables), "start": start_name, "sampler": kind, "params": params,
                    "reads": READS, "ground_state_reads": int(n_exact), "reads_with_ground_edge_bits": int(n_edge),
                    "feasible_reads": int(n_feasible), "hamilton_path_reads": int(n_path),
                    "min_energy_gap": float(min(gaps)), "median_energy_gap": float(np.median(gaps)),
                    "most_common_gaps": [[g, c] for g, c in Counter(round(g, 4) for g in gaps).most_common(4)],
                    "seconds": round(time.time() - t0, 1),
                }
                assert min(gaps) > -1e-9, "a read below the certified ground energy"
                out["cells"].append(cell)
                print({k: cell[k] for k in ("hamiltonian", "start", "sampler", "ground_state_reads", "reads_with_ground_edge_bits",
                                            "feasible_reads", "hamilton_path_reads", "min_energy_gap", "median_energy_gap",
                                            "most_common_gaps", "seconds")},
                      flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "ground_state_rate_complex144.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
