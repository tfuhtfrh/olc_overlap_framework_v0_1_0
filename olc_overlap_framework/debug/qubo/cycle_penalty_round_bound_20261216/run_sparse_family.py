"""Sparse digraphs on which the accumulated exact cycle-penalty iteration needs exponentially many rounds.

    python run_sparse_family.py [A B C D E]      (default: all sections; about 5 minutes in total)

Family G(k, m), k >= 3, m >= 1
  layers i = 0..k-1 (cyclic), two vertices u(i,0), u(i,1) per layer
  lift edges   u(i,a) -> u(i+1 mod k, b) for all a, b      (4k edges, cost c_lift, default 0)
  chain        q(1) -> q(2) -> ... -> q(m)                  (m-1 edges, cost 0)
  bridge       q(m) -> u(0,0)                               (1 edge, cost W, larger than all other costs together)
  N = 2k + m, |E| = 4k + m, in/out-degree <= 2 except in-degree 3 at u(0,0), no antiparallel pair.

Claim checked here (see notes.md for the proof): the iteration of Definition "累积迭代" in
../cycle_penalty_exact_cuts_20261216/proof takes exactly 2^k + 1 rounds, for every tie-breaking rule,
and penalises all 3 * 2^(k-1) directed cycles of the graph.

Checks
  A  structure, by full enumeration of the feasible set F (k <= 10)
  B  the iteration itself by enumeration, independent of any solver, random tie-breaking (k <= 10)
  C  the iteration with the exact solver (HiGHS) used in ../cycle_penalty_exact_cuts_20261216
     hard cuts and finite A, plus the long-chain variants with |E| close to N
  D  same graphs, vertex-set (DFJ) cuts instead of cycle-edge cuts
  E  same graphs, i.i.d. random costs on every edge (no adversarial bridge)
Writes results/sparse_family_<section>.json next to this file.
"""
from __future__ import annotations

import functools
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle_penalty_exact_cuts_20261216"))

import exact_cuts  # noqa: E402

OUT = HERE / "results"
print = functools.partial(print, flush=True)


def family(k, m=1, w_bridge=None, lift_cost=None, rng=None):
    """Returns (nodes, edges, cost, bridge_index). lift_cost: None -> 0, 'random' -> uniform(0,1)."""
    nodes = [f"u{i}_{a}" for i in range(k) for a in (0, 1)] + [f"q{j}" for j in range(1, m + 1)]
    edges, cost = [], {}
    for i in range(k):
        for a in (0, 1):
            for b in (0, 1):
                e = (f"u{i}_{a}", f"u{(i + 1) % k}_{b}")
                edges.append(e)
                cost[e] = rng.random() if lift_cost == "random" else 0.0
    for j in range(1, m):
        e = (f"q{j}", f"q{j + 1}")
        edges.append(e)
        cost[e] = 0.0
    bridge = (f"q{m}", "u0_0")
    edges.append(bridge)
    cost[bridge] = float(w_bridge if w_bridge is not None else 4 * k + 1)
    return nodes, edges, cost, len(edges) - 1


def as_problem(nodes, edges, cost):
    reward = {e: 0 for e in edges}
    return nodes, edges, reward, cost, 1.0, None


# ------------------------------------------------------------------ enumeration (no solver)
def feasible_states(nodes, edges):
    """All x in F: N-1 edges, in/out-degree <= 1. Returned as tuples of edge indices."""
    out_edges = {v: [] for v in nodes}
    for i, (u, v) in enumerate(edges):
        out_edges[u].append(i)
    order = sorted(nodes, key=lambda v: len(out_edges[v]))
    res, sel, used_in = [], [], set()

    def rec(pos, skipped):
        if pos == len(order):
            if skipped == 1:
                res.append(tuple(sel))
            return
        v = order[pos]
        for i in out_edges[v]:
            w = edges[i][1]
            if w not in used_in:
                used_in.add(w)
                sel.append(i)
                rec(pos + 1, skipped)
                sel.pop()
                used_in.discard(w)
        if skipped == 0:
            rec(pos + 1, 1)

    rec(0, 0)
    return res


def all_cycles(nodes, edges):
    """Every directed simple cycle of the graph, as a frozenset of edge indices."""
    idx = {v: n for n, v in enumerate(nodes)}
    out = {v: [] for v in nodes}
    for i, (u, v) in enumerate(edges):
        out[u].append((v, i))
    found = set()

    def dfs(root, v, trail, on_path):
        for w, i in out[v]:
            if w == root:
                found.add(frozenset(trail + [i]))
            elif idx[w] > idx[root] and w not in on_path:
                on_path.add(w)
                dfs(root, w, trail + [i], on_path)
                on_path.discard(w)

    for root in nodes:
        dfs(root, root, [], {root})
    return found


def structure_check(k, m):
    nodes, edges, cost, bridge = family(k, m)
    states = feasible_states(nodes, edges)
    cyc_of = {s: frozenset(frozenset(c) for c in exact_cuts.cycles_of(list(s), edges)) for s in states}
    type1 = [s for s in states if bridge not in s]
    type2 = [s for s in states if bridge in s]
    paths = [s for s in states if not cyc_of[s]]
    owner = {}
    disjoint = True
    for s in type1:
        for c in cyc_of[s]:
            if c in owner:
                disjoint = False
            owner[c] = s
    z = all_cycles(nodes, edges)
    feasible = set().union(*cyc_of.values())
    n, e = len(nodes), len(edges)
    indeg = {v: 0 for v in nodes}
    outdeg = {v: 0 for v in nodes}
    for u, v in edges:
        outdeg[u] += 1
        indeg[v] += 1
    return {
        "k": k, "m": m, "N": n, "E": e, "cyclomatic_number": e - n + 1,
        "max_in_degree": max(indeg.values()), "max_out_degree": max(outdeg.values()),
        "antiparallel_pairs": sum((v, u) in set(edges) for u, v in edges) // 2,
        "feasible_states": len(states), "hamilton_paths": len(paths),
        "states_without_bridge": len(type1), "expected_2^k": 2 ** k,
        "states_without_bridge_all_have_cycles": all(cyc_of[s] for s in type1),
        "states_without_bridge_two_cycles": sum(len(cyc_of[s]) == 2 for s in type1),
        "states_without_bridge_one_long_cycle": sum(len(cyc_of[s]) == 1 for s in type1),
        "no_cycle_shared_between_two_such_states": disjoint,
        "hamilton_paths_all_use_bridge": all(bridge in s for s in paths),
        "states_with_bridge": len(type2),
        "cycles_in_states_with_bridge_all_belong_to_bridge_free_states":
            all(c in owner for s in type2 for c in cyc_of[s]),
        "directed_cycles_total": len(z), "expected_3*2^(k-1)": 3 * 2 ** (k - 1),
        "feasible_cycles": len(feasible), "bound_2^mu-1": 2 ** (e - n + 1) - 1,
    }


def brute_iteration(k, m, seed, lift_cost=None):
    """Accumulated iteration with hard exact cuts on the enumerated F; random choice among tied ground states."""
    rng = random.Random(seed)
    nodes, edges, cost, bridge = family(k, m, lift_cost=lift_cost, rng=rng)
    states = feasible_states(nodes, edges)
    info = []
    for s in states:
        cyc = frozenset(frozenset(c) for c in exact_cuts.cycles_of(list(s), edges))
        info.append((sum(cost[edges[i]] for i in s), cyc))
    penalised, rounds, cyclic_rounds_without_bridge = set(), 0, 0
    alive = list(range(len(states)))
    while True:
        rounds += 1
        alive = [j for j in alive if not (info[j][1] & penalised)]
        best = min(info[j][0] for j in alive)
        pick = rng.choice([j for j in alive if info[j][0] <= best + 1e-12])
        if not info[pick][1]:
            return {"k": k, "m": m, "seed": seed, "lift_cost": lift_cost or "zero", "rounds": rounds,
                    "expected": 2 ** k + 1, "penalised_cycles": len(penalised),
                    "cyclic_rounds_without_bridge": cyclic_rounds_without_bridge, "final_cost": info[pick][0]}
        if bridge not in states[pick]:
            cyclic_rounds_without_bridge += 1
        penalised |= info[pick][1]


# ------------------------------------------------------------------ exact solver (HiGHS)
def solver_iteration(k, m, model, a, lift_cost=None, seed=0, all_random=False):
    rng = random.Random(seed)
    nodes, edges, cost, bridge = family(k, m, lift_cost=lift_cost, rng=rng)
    if all_random:
        cost = {e: rng.random() for e in edges}
    t0 = time.time()
    res = exact_cuts.iterate(as_problem(nodes, edges, cost), model, a, "accumulate", max_rounds=20000)
    return {"k": k, "m": m, "N": len(nodes), "E": len(edges), "model": model,
            "A": "hard" if math.isinf(a) else a, "costs": "all_random" if all_random else (lift_cost or "zero"),
            "seed": seed, "status": res["status"], "rounds": res["rounds"], "expected_2^k+1": 2 ** k + 1,
            "penalised_cycles": len(res["penalised_cycles"]), "final_energy": res["log"][-1]["energy"],
            "seconds": round(time.time() - t0, 2)}


def section_a(result):
    print("A  structure by enumeration")
    result["A_structure"] = []
    for k, m in [(3, 1), (4, 1), (5, 1), (6, 1), (8, 1), (10, 1), (3, 4), (4, 6), (8, 80)]:
        row = structure_check(k, m)
        result["A_structure"].append(row)
        print("  ", {key: row[key] for key in ("k", "m", "N", "E", "feasible_states", "states_without_bridge",
                                                "directed_cycles_total", "feasible_cycles", "hamilton_paths")})
        assert row["states_without_bridge"] == 2 ** k and row["states_without_bridge_all_have_cycles"]
        assert row["no_cycle_shared_between_two_such_states"] and row["hamilton_paths_all_use_bridge"]
        assert row["directed_cycles_total"] == row["feasible_cycles"] == 3 * 2 ** (k - 1)
        assert row["antiparallel_pairs"] == 0



def section_b(result):
    print("B  iteration by enumeration, random tie-breaking")
    result["B_brute_iteration"] = []
    for k, m in [(3, 1), (4, 1), (5, 1), (6, 1), (8, 1), (10, 1), (4, 6), (8, 80)]:
        for lift_cost in (None, "random"):
            for seed in range(5):
                row = brute_iteration(k, m, seed, lift_cost)
                result["B_brute_iteration"].append(row)
                assert row["rounds"] == 2 ** k + 1 and row["penalised_cycles"] == 3 * 2 ** (k - 1)
        print(f"   k={k} m={m}: rounds = {2 ** k + 1} in all 10 runs (zero and random lift costs)")



def section_c(result):
    print("C  iteration with the exact solver")
    result["C_solver_iteration"] = []
    runs = [(k, 1, "exact", math.inf, None) for k in range(3, 10)]
    runs += [(k, 1, "exact", float(4 * k + 2), None) for k in range(3, 8)]      # finite A > Delta_0 = 4k+1
    runs += [(k, 1, "exact", math.inf, "random") for k in (4, 6, 8)]
    runs += [(k, 10 * k, "exact", math.inf, None) for k in (4, 6, 8)]           # |E| = 1.17 N
    for k, m, model, a, lift_cost in runs:
        row = solver_iteration(k, m, model, a, lift_cost)
        result["C_solver_iteration"].append(row)
        print("  ", row)
        assert row["status"] == "hamilton_path" and row["rounds"] == 2 ** k + 1



def section_d(result):
    print("D  vertex-set (DFJ) cuts on the same graphs")
    result["D_vertex_cuts"] = []
    for k in range(3, 10):
        for lift_cost, seed in [(None, 0), ("random", 0), ("random", 1), ("random", 2)]:
            row = solver_iteration(k, 1, "vertex", math.inf, lift_cost, seed)
            result["D_vertex_cuts"].append(row)
        print(f"   k={k}: rounds", [r["rounds"] for r in result["D_vertex_cuts"][-4:]])



def section_e(result):
    print("E  i.i.d. uniform(0,1) costs on every edge, cycle-edge cuts")
    result["E_random_costs"] = []
    for k in (4, 6, 8, 10):
        rounds = []
        for seed in range(20):
            row = solver_iteration(k, 1, "exact", math.inf, seed=seed, all_random=True)
            result["E_random_costs"].append(row)
            rounds.append(row["rounds"])
        rounds.sort()
        print(f"   k={k} (worst case {2 ** k + 1}): min {rounds[0]}, median {rounds[10]}, max {rounds[-1]}")



def main():
    OUT.mkdir(exist_ok=True)
    sections = {"A": section_a, "B": section_b, "C": section_c, "D": section_d, "E": section_e}
    for name in (sys.argv[1:] or list(sections)):
        result, t0 = {}, time.time()
        sections[name](result)
        result["seconds"] = round(time.time() - t0, 1)
        (OUT / f"sparse_family_{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote results/sparse_family_{name}.json  ({result['seconds']} s)")


if __name__ == "__main__":
    main()
