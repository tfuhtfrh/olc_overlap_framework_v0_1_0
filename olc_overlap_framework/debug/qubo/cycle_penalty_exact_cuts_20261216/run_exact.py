"""Exact (solver-independent) checks for the cycle-penalty designs. Runs in about a second.

    python run_exact.py [dataset_dir]

Writes results/gadget_check.json, results/exact_iteration_complex144.json and
results/cut_closure_complex144.json next to this file.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exact_cuts  # noqa: E402
import harness  # noqa: E402

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
OUT = HERE / "results"


def gadget_check(max_len=8, a=1.0):
    """min over auxiliaries of each design = a * [all cycle edges selected], by enumeration."""
    def slack_weights(u):
        ws, rem, p = [], int(u), 1
        while rem > 0:
            w = min(p, rem)
            ws.append(w)
            rem -= w
            p *= 2
        return ws

    def rosen(x, z, m):
        if len(x) == 2:
            return a * x[0] * x[1]
        e, prev = 0.0, x[0]
        for i in range(1, len(x) - 1):
            zi = z[i - 1]
            e += m * (prev * x[i] - 2 * prev * zi - 2 * x[i] * zi + 3 * zi)
            prev = zi
        return e + a * prev * x[-1]

    rows = []
    for length in range(2, max_len + 1):
        ws = slack_weights(length - 1)
        designs = {
            "slack": (len(ws), lambda x, s: a * (sum(x) + sum(w * b for w, b in zip(ws, s)) - (length - 1)) ** 2),
            "cut_edge": (length, lambda x, b: a * (sum(b) - 1) ** 2 + a * sum(p * q for p, q in zip(b, x))),
            "product_M=4A": (max(length - 2, 0), lambda x, z: rosen(x, z, 4 * a)),
            "product_M=A": (max(length - 2, 0), lambda x, z: rosen(x, z, a)),
            "product_M=A/2": (max(length - 2, 0), lambda x, z: rosen(x, z, a / 2)),
        }
        for name, (naux, fn) in designs.items():
            worst_partial, full = 0.0, None
            for x in itertools.product((0, 1), repeat=length):
                best = min(fn(x, aux) for aux in itertools.product((0, 1), repeat=naux))
                if sum(x) == length:
                    full = best
                else:
                    worst_partial = max(worst_partial, best)
            rows.append({"cycle_length": length, "design": name, "aux": naux,
                         "max_penalty_when_some_edge_missing": worst_partial,
                         "penalty_when_all_selected": full,
                         "exact": worst_partial == 0 and full == a})
    return rows


def closure(problem, e_opt, window, max_rounds=3000):
    """Add hard cycle cuts until every state up to e_opt + window is a Hamilton path."""
    nodes, edges, reward, cost, norm, ref = problem
    cuts, paths, known = [], [], set()
    for t in range(max_rounds):
        sel, e = exact_cuts.solve(nodes, edges, cost, "exact", math.inf, cuts + [tuple(p) for p in paths])
        if e > e_opt + window + 1e-9:
            return cuts, paths, t
        cyc = exact_cuts.cycles_of(sel, edges)
        if cyc:
            new = [c for c in cyc if frozenset(c) not in known]
            assert new
            cuts += new
            known |= {frozenset(c) for c in new}
        else:
            paths.append(sorted(sel))  # excluded next round by sum_{e in path} x_e <= N-2
    raise RuntimeError("closure did not finish")


def main():
    OUT.mkdir(exist_ok=True)
    rows = gadget_check()
    (OUT / "gadget_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("gadget check:", {d: all(r["exact"] for r in rows if r["design"] == d)
                            for d in dict.fromkeys(r["design"] for r in rows)})

    problem = harness.load(DATASET)
    nodes, edges, reward, cost, norm, ref = problem
    idx = {e: i for i, e in enumerate(edges)}
    refsel = [idx[(u, v)] for u, v in zip(ref, ref[1:])]
    assert exact_cuts.cycles_of(refsel, edges) == []
    e_opt = sum(cost[edges[i]] for i in refsel)
    sel0, e0 = exact_cuts.solve(nodes, edges, cost, "exact", math.inf, [])
    print(f"optimal path energy {e_opt:.4f}; ground state of H0 alone {e0:.4f}, "
          f"weight {sum(reward[edges[i]] for i in sel0)}, cycles {[len(c) for c in exact_cuts.cycles_of(sel0, edges)]}")

    results = {"norm": norm, "optimal_path_energy": e_opt, "h0_ground_energy": e0}
    runs = [("linear", a, u) for a in (0.1, 0.3, 1.0) for u in ("replace", "accumulate")]
    runs += [("exact", a, u) for a in (0.3, 1.0, math.inf) for u in ("replace", "accumulate")]
    runs += [("vertex", math.inf, "accumulate")]
    for model, a, update in runs:
        r = exact_cuts.iterate(problem, model, a, update)
        tag = f"{model} A={a} {update}"
        results[tag] = {k: v for k, v in r.items() if k != "penalised_cycles"}
        results[tag]["aux"] = exact_cuts.aux_counts(r["penalised_cycles"])
        print(f"{tag}: {r['status']} after {r['rounds']} rounds, weight {r['weight']}")
    (OUT / "exact_iteration_complex144.json").write_text(json.dumps(results, indent=1) + "\n")

    out = {}
    for label, other in (("up_to_2nd_best_path", 1338209), ("up_to_3rd_best_path", 1336620)):
        window = (harness.CERT - other) / norm
        cuts, paths, rounds = closure(problem, e_opt, window)
        out[label] = {"window": window, "rounds": rounds, "cuts": len(cuts),
                      "cycle_length_hist": dict(sorted(collections.Counter(len(c) for c in cuts).items())),
                      "aux": exact_cuts.aux_counts(cuts),
                      "path_weights_found": sorted((int(sum(reward[edges[i]] for i in p)) for p in paths), reverse=True)}
        print(label, json.dumps(out[label]))
    (OUT / "cut_closure_complex144.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
