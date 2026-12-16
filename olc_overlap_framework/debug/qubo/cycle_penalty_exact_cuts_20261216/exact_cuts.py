"""Solver-independent check of the iterated cycle-penalty scheme (stage report 4.4).

The inner QUBO sampler is replaced by an exact integer-programming solve
(HiGHS through scipy.optimize.milp), so every round returns the true ground
state of that round's Hamiltonian restricted to H_A = 0 (N-1 edges, in- and
out-degree at most 1).  What remains is the behaviour of the penalty design
itself: does the sequence of ground states reach a Hamilton path, is that path
the optimum, and how many cycle penalties does it take.

Penalty models
  linear : every edge of a penalised cycle gets +A (report design)
  exact  : a penalised cycle costs +A only if all of its edges are selected
           (what the slack / cut-edge / product designs give after minimising
           over their auxiliary variables); A = inf means a hard constraint
  vertex : hard constraint  sum_{e inside S} x_e <= |S| - 1  for the vertex
           set S of each detected cycle (forbids every cycle cover of S)
Update rules
  replace    : only the cycles of the latest ground state are penalised
  accumulate : every cycle detected so far stays penalised
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def cycles_of(sel, edges):
    """Directed cycles of a selection with in/out-degree <= 1, as edge-index tuples in cycle order."""
    nxt = {edges[i][0]: (edges[i][1], i) for i in sel}
    has_in = {edges[i][1] for i in sel}
    seen, out = set(), []
    for start in list(nxt):
        if start in seen or start not in has_in:
            continue
        # walk; a vertex with an in-edge and an out-edge may still be on the path
        v, trail, local = start, [], set()
        while v in nxt and v not in local and v not in seen:
            local.add(v)
            w, i = nxt[v]
            trail.append(i)
            v = w
        if v == start and trail:
            out.append(tuple(trail))
        seen |= local
    return out


def solve(nodes, edges, cost, model, a, cycles):
    """Exact ground state on H_A = 0 for the given penalised cycles. Returns (selected edge indices, energy)."""
    n, m = len(nodes), len(edges)
    pos = {v: k for k, v in enumerate(nodes)}
    c = np.array([cost[e] for e in edges], dtype=float)
    soft = model == "exact" and math.isfinite(a)
    ny = len(cycles) if soft else 0
    obj = np.concatenate([c, np.full(ny, float(a))])
    if model == "linear":
        for cyc in cycles:
            for i in cyc:
                obj[i] += a
    rows, lo, hi = [], [], []

    def add(coeffs, low, high):
        rows.append(coeffs)
        lo.append(low)
        hi.append(high)

    add({i: 1.0 for i in range(m)}, n - 1, n - 1)
    inc = [dict() for _ in range(n)]
    outg = [dict() for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        outg[pos[u]][i] = 1.0
        inc[pos[v]][i] = 1.0
    for k in range(n):
        if inc[k]:
            add(inc[k], 0, 1)
        if outg[k]:
            add(outg[k], 0, 1)
    for ci, cyc in enumerate(cycles):
        if model == "exact" and soft:
            row = {i: 1.0 for i in cyc}
            row[m + ci] = -1.0  # sum x - y <= L-1  -> y = 1 when the whole cycle is selected
            add(row, -np.inf, len(cyc) - 1)
        elif model == "exact":
            add({i: 1.0 for i in cyc}, -np.inf, len(cyc) - 1)
        elif model == "vertex":
            s = {edges[i][0] for i in cyc}
            inside = {i: 1.0 for i, (u, v) in enumerate(edges) if u in s and v in s}
            add(inside, -np.inf, len(s) - 1)
    mat = lil_matrix((len(rows), m + ny))
    for r, coeffs in enumerate(rows):
        for j, val in coeffs.items():
            mat[r, j] = val
    res = milp(obj, constraints=LinearConstraint(mat.tocsr(), np.array(lo, float), np.array(hi, float)),
               integrality=np.ones(m + ny), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 120})
    if res.status != 0:
        raise RuntimeError(f"MILP not solved to optimality: {res.message}")
    sel = [i for i in range(m) if res.x[i] > 0.5]
    return sel, float(res.fun)


def iterate(problem, model, a, update, max_rounds=200):
    nodes, edges, reward, cost, norm, ref = problem
    penalised, seen_states, log = [], {}, []
    known = set()
    for t in range(1, max_rounds + 1):
        sel, energy = solve(nodes, edges, cost, model, a, penalised)
        cyc = cycles_of(sel, edges)
        weight = int(sum(reward[edges[i]] for i in sel))
        log.append({"round": t, "penalised_cycles": len(penalised), "energy": energy,
                    "selected_weight": weight, "cycles_in_ground_state": len(cyc),
                    "cycle_lengths": sorted(len(c) for c in cyc)})
        if not cyc:
            return {"status": "hamilton_path", "rounds": t, "weight": weight,
                    "penalised_cycles": penalised, "log": log}
        new = [c for c in cyc if frozenset(c) not in known]
        key = (frozenset(sel), frozenset(frozenset(c) for c in penalised))
        if update == "replace":
            if key in seen_states:
                return {"status": "loop", "rounds": t, "loop_back_to_round": seen_states[key],
                        "weight": None, "penalised_cycles": penalised, "log": log}
            seen_states[key] = t
            penalised = cyc
        elif model == "linear":
            penalised = penalised + cyc  # a cycle that comes back is penalised again
        else:
            if not new:
                return {"status": "stuck_on_penalised_cycle", "rounds": t, "weight": None,
                        "penalised_cycles": penalised, "log": log}
            penalised = penalised + new
        known |= {frozenset(c) for c in new}
    return {"status": "max_rounds", "rounds": max_rounds, "weight": None,
            "penalised_cycles": penalised, "log": log}


def aux_counts(cycles):
    """Auxiliary variables each of the three designs needs for a set of cycles."""
    def slack_bits(u):  # bounded binary encoding of 0..u
        k, rem, p = 0, int(u), 1
        while rem > 0:
            w = min(p, rem)
            rem -= w
            p *= 2
            k += 1
        return k
    return {"slack": sum(slack_bits(len(c) - 1) for c in cycles),
            "cut_edge": sum(len(c) for c in cycles),
            "product": sum(max(len(c) - 2, 0) for c in cycles)}
