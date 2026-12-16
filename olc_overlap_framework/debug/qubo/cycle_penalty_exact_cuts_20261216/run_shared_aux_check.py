"""Can the cut-edge-choice design use one auxiliary variable per edge, shared by all cycles?

Checks on complex144 (about 10 s):
  * enumerate the feasible set F (N-1 edges, in/out degree <= 1) by depth-first search,
    collect every directed cycle that occurs in some state of F;
  * auxiliary-variable counts of the three designs for these cycles, one set per cycle
    ("unshared"), plus two shared variants;
  * exact minimum over shared b of
        sum_C (sum_{e in C} b_e - 1)^2 + sum_C sum_{e in C} b_e x_e        (in units of A)
    for Hamilton paths x. The per-cycle design gives 0 there; a positive value means the
    shared variant penalises a legal path.
Also brute-forces a 6-vertex example with the same effect.

Writes results/shared_aux_check_complex144.json next to this file.
"""
import collections
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
OUT = HERE / "results"


def feasible_states(nodes, edges):
    out = collections.defaultdict(list)
    for i, (u, _) in enumerate(edges):
        out[u].append(i)
    order = sorted(nodes, key=lambda v: len(out[v]))
    states, n = [], len(nodes)

    def dfs(k, heads, none_used, sel):
        if k == n:
            if none_used:
                states.append(tuple(sel))
            return
        if not none_used:
            dfs(k + 1, heads, True, sel)
        for i in out[order[k]]:
            h = edges[i][1]
            if h not in heads:
                heads.add(h)
                sel.append(i)
                dfs(k + 1, heads, none_used, sel)
                sel.pop()
                heads.discard(h)

    sys.setrecursionlimit(10000)
    dfs(0, set(), False, [])
    return states


def cycles_in(sel, nodes, edges):
    succ = {edges[i][0]: (edges[i][1], i) for i in sel}
    heads = {edges[i][1] for i in sel}
    seen = set()
    for v in nodes:
        if v not in heads:
            w = v
            while True:
                seen.add(w)
                if w not in succ:
                    break
                w = succ[w][0]
    res = []
    for v in nodes:
        if v in seen:
            continue
        cyc, w = [], v
        while w not in seen:
            seen.add(w)
            cyc.append(succ[w][1])
            w = succ[w][0]
        res.append(frozenset(cyc))
    return res


def aux_counts(lengths):
    return {
        "slack": sum(math.ceil(math.log2(L)) for L in lengths),
        "cut_edge": sum(lengths),
        "product": sum(max(L - 2, 0) for L in lengths),
        "best_design_per_cycle": sum(min(math.ceil(math.log2(L)), max(L - 2, 0)) for L in lengths),
    }


def min_shared_cut_edge(selected, cycles, per_cycle_coupling=True):
    """Exact minimum over b (one binary per edge) in units of A, by a small MILP."""
    union = sorted(set().union(*cycles))
    pos = {e: j for j, e in enumerate(union)}
    nb, nc = len(union), len(cycles)
    c = np.zeros(nb + nc)
    c[nb:] = 1.0
    for cyc in cycles:
        for e in cyc:
            if e in selected:
                c[pos[e]] = c[pos[e]] + 1.0 if per_cycle_coupling else 1.0
    rows, lo = [], []
    for ci, cyc in enumerate(cycles):
        # q_C >= n^2 for integer n = sum b - 1, written as tangents (2j-1) n - j(j-1)
        for j in range(0, len(cyc) + 1):
            row = np.zeros(nb + nc)
            row[nb + ci] = 1.0
            for e in cyc:
                row[pos[e]] = -(2 * j - 1)
            rows.append(row)
            lo.append(-j * (j - 1) - (2 * j - 1))
    res = milp(c, constraints=LinearConstraint(csr_matrix(np.array(rows)), np.array(lo), np.inf),
               integrality=np.r_[np.ones(nb), np.zeros(nc)],
               bounds=Bounds(np.zeros(nb + nc), np.r_[np.ones(nb), np.full(nc, np.inf)]))
    assert res.status == 0, res.message
    return round(float(res.fun), 6)


def zero_feasible(selected, cycles):
    """Is there b on unselected edges with exactly one b_e = 1 in every cycle?"""
    union = sorted(set().union(*cycles))
    pos = {e: j for j, e in enumerate(union)}
    rows = np.zeros((len(cycles), len(union)))
    ub = np.array([0.0 if e in selected else 1.0 for e in union])
    for ci, cyc in enumerate(cycles):
        for e in cyc:
            rows[ci, pos[e]] = 1
    res = milp(np.zeros(len(union)), constraints=LinearConstraint(csr_matrix(rows), 1, 1),
               integrality=np.ones(len(union)), bounds=Bounds(np.zeros(len(union)), ub))
    return res.status == 0


def toy_example():
    """Path 1->2->...->6 plus edges 3->1, 6->4, 1->5, 4->3; three cycles; brute force over shared b."""
    path = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    c1 = [(1, 2), (2, 3), (3, 1)]
    c2 = [(4, 5), (5, 6), (6, 4)]
    c3 = [(3, 1), (1, 5), (5, 6), (6, 4), (4, 3)]
    cycles = [c1, c2, c3]
    union = sorted(set(c1) | set(c2) | set(c3))
    x = {e: int(e in path) for e in union}
    best = {}
    for name, cl in [("C1,C2", [c1, c2]), ("C1,C2,C3", cycles)]:
        m = min(sum((sum(b[e] for e in c) - 1) ** 2 + sum(b[e] * x[e] for e in c) for c in cl)
                for bits in itertools.product((0, 1), repeat=len(union))
                for b in [dict(zip(union, bits))])
        best[name] = m
    return best


def main():
    nodes, edges, reward, cost, norm, ref = harness.load(DATASET)
    cost = np.array([cost[e] for e in edges]) if isinstance(cost, dict) else np.asarray(cost, float)
    F = feasible_states(nodes, edges)
    cyc_of = [cycles_in(s, nodes, edges) for s in F]
    allc = sorted(set(c for cs in cyc_of for c in cs), key=lambda c: (len(c), sorted(c)))
    paths = [k for k, cs in enumerate(cyc_of) if not cs]
    energy = np.array([cost[list(s)].sum() for s in F])
    best = min(paths, key=lambda k: energy[k])
    s_best = frozenset(F[best])
    lengths = [len(c) for c in allc]
    short = [c for c in allc if len(c) <= 11]
    union = set().union(*allc)
    freq = collections.Counter(e for c in allc for e in c)
    trie = set()
    for c in allc:
        seq = sorted(c, key=lambda e: (-freq[e], e))
        for d in range(2, len(seq)):
            trie.add(tuple(seq[:d]))

    # a smallest subset of the short cycles that already breaks the shared variant on the optimal path
    core = list(short)
    for c in list(core):
        trial = [d for d in core if d != c]
        if trial and not zero_feasible(s_best, trial):
            core = trial
    out = {
        "n_feasible_states": len(F),
        "n_hamilton_paths": len(paths),
        "optimal_path_energy": float(energy[best]),
        "n_cycles_in_feasible_states": len(allc),
        "cycle_length_histogram": sorted(collections.Counter(lengths).items()),
        "aux_one_set_per_cycle": {
            "3-edge cycle only": aux_counts([3]),
            "3-edge and 2-edge cycle": aux_counts([3, 2]),
            "cycle lengths 2,2,3,11,97": aux_counts([2, 2, 3, 11, 97]),
            "10 cycles of length <= 11": aux_counts([len(c) for c in short]),
            "all cycles": aux_counts(lengths),
        },
        "shared_variants_all_cycles": {
            "cut_edge_one_variable_per_edge": len(union),
            "product_shared_prefixes_frequency_order": len(trie),
        },
        "shared_cut_edge_min_penalty_over_A_on_optimal_path": {
            "10 short cycles, coupling per cycle": min_shared_cut_edge(s_best, short),
            "10 short cycles, coupling once per edge": min_shared_cut_edge(s_best, short, False),
            "all cycles, coupling per cycle": min_shared_cut_edge(s_best, allc),
            "all cycles, coupling once per edge": min_shared_cut_edge(s_best, allc, False),
        },
        "hamilton_paths_with_zero_shared_penalty": {
            "10 short cycles": sum(zero_feasible(frozenset(F[k]), short) for k in paths),
            "all cycles": sum(zero_feasible(frozenset(F[k]), allc) for k in paths),
            "of": len(paths),
        },
        "smallest_breaking_subset_of_short_cycles_on_optimal_path": [
            {"cycle_edges": sorted(c), "unselected_on_optimal_path": sorted(c - s_best)} for c in core
        ],
        "toy_example_min_penalty_over_A": toy_example(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "shared_aux_check_complex144.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
