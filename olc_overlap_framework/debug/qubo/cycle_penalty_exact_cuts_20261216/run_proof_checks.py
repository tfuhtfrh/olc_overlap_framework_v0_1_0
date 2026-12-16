"""Numerical checks quoted in proof/cycle_penalty_proof.tex. Runs in a few seconds.

    python run_proof_checks.py [dataset_dir]

1. Condition (K2) on complex144: minimum cost m_k of selections with exactly k
   edges and in/out-degree at most 1, for k around N-1.
2. The four-vertex example: brute-force list of feasible states, then the
   replace and the accumulate iteration for several values of A.
Writes results/coefficient_condition_complex144.json and results/four_vertex_example.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness  # noqa: E402

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
OUT = HERE / "results"
A_COUNT, A_DEGREE = 32.0, 288.0


def min_cost_k_edges(nodes, edges, cost, k):
    """m_k: minimum cost over selections of exactly k edges with in/out-degree <= 1; None if there is none."""
    n, m = len(nodes), len(edges)
    pos = {v: i for i, v in enumerate(nodes)}
    rows, lo, hi = [{i: 1.0 for i in range(m)}], [k], [k]
    inc = [dict() for _ in range(n)]
    out = [dict() for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        out[pos[u]][i] = 1.0
        inc[pos[v]][i] = 1.0
    for d in inc + out:
        if d:
            rows.append(d)
            lo.append(0)
            hi.append(1)
    mat = lil_matrix((len(rows), m))
    for r, coeffs in enumerate(rows):
        for j, val in coeffs.items():
            mat[r, j] = val
    res = milp(np.array([cost[e] for e in edges]), constraints=LinearConstraint(mat.tocsr(), lo, hi),
               integrality=np.ones(m), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    if res.status == 0:
        return float(res.fun)
    if res.status == 2:  # infeasible
        return None
    raise RuntimeError(res.message)


def coefficient_condition():
    nodes, edges, reward, cost, norm, ref = harness.load(DATASET)
    n = len(nodes)
    e_opt = sum(cost[(u, v)] for u, v in zip(ref, ref[1:]))
    out = {"N": n, "E_opt": e_opt, "A_count": A_COUNT, "A_degree": A_DEGREE, "m": {}, "K2_terms": {}}
    for k in range(n - 3, n + 2):
        mk = min_cost_k_edges(nodes, edges, cost, k)
        out["m"][str(k)] = mk
        j = n - 1 - k
        if j != 0:
            out["K2_terms"][str(j)] = None if mk is None else A_COUNT * j * j + mk
    ok = A_DEGREE > e_opt and all(v is None or v > e_opt for v in out["K2_terms"].values()) \
        and A_COUNT * 9 > e_opt  # |j| >= 3 is covered by A_count * j^2 alone
    out["K2_holds_with_U_equal_E_opt"] = bool(ok)
    print("complex144:", json.dumps(out))
    return out


# four-vertex example of the proof: edge name -> (tail, head, cost)
EXAMPLE = {"a": (1, 3, 2), "b": (4, 2, 0), "g": (4, 1, 3), "d": (3, 1, 1), "e": (2, 4, 3)}


def example_states():
    states = []
    for sel in itertools.combinations(EXAMPLE, 3):
        tails = [EXAMPLE[x][0] for x in sel]
        heads = [EXAMPLE[x][1] for x in sel]
        if len(set(tails)) == 3 and len(set(heads)) == 3:
            nxt = {EXAMPLE[x][0]: (EXAMPLE[x][1], x) for x in sel}
            cycles = []
            for start in nxt:
                v, trail = start, []
                while v in nxt and len(trail) <= 3:
                    w, name = nxt[v]
                    trail.append(name)
                    v = w
                    if v == start:
                        cycles.append(frozenset(trail))
                        break
            states.append({"edges": sel, "cost": sum(EXAMPLE[x][2] for x in sel),
                           "cycles": sorted({c for c in cycles}, key=sorted)})
    return sorted(states, key=lambda s: s["cost"])


def example_iteration(states, a, update, rounds=12):
    """Ground-state sequence (as edge tuples); ties are reported, the first is followed."""
    penalised, seq = [], []
    for _ in range(rounds):
        energy = [s["cost"] + a * sum(c <= set(s["edges"]) for c in penalised) for s in states]
        best = min(energy)
        winners = [s for s, e in zip(states, energy) if abs(e - best) < 1e-12]
        s = winners[0]
        seq.append({"state": "".join(s["edges"]), "energy": best, "tie": len(winners) > 1})
        if not s["cycles"]:
            return seq, True
        penalised = list(s["cycles"]) if update == "replace" else penalised + [c for c in s["cycles"] if c not in penalised]
    return seq, False


def four_vertex_example():
    states = example_states()
    print("four-vertex example, feasible states:")
    for s in states:
        print("  ", "".join(s["edges"]), s["cost"], [sorted(c) for c in s["cycles"]])
    out = {"states": [{"edges": "".join(s["edges"]), "cost": s["cost"],
                       "cycles": [sorted(c) for c in s["cycles"]]} for s in states], "runs": []}
    for update in ("replace", "accumulate"):
        for a in (0.5, 2.0, 4.0, 6.0, 100.0):
            seq, reached = example_iteration(states, a, update)
            out["runs"].append({"update": update, "A": a, "reaches_hamilton_path": reached,
                                "ground_states": [x["state"] for x in seq[:6]]})
            print(f"  {update:10s} A={a:5}: reaches Hamilton path = {reached}; ground states {[x['state'] for x in seq[:6]]}")
    return out


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "coefficient_condition_complex144.json").write_text(json.dumps(coefficient_condition(), indent=1) + "\n")
    (OUT / "four_vertex_example.json").write_text(json.dumps(four_vertex_example(), indent=1) + "\n")


if __name__ == "__main__":
    main()
