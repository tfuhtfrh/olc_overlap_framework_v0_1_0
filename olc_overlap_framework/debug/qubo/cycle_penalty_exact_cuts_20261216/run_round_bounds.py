"""Numerical companions to the round-count statements of proof/cycle_penalty_proof.tex.

A. Sparse family G(k,m): enumerate the feasible set, run the accumulated iteration on it with
   exact minimisation and random tie-breaking; the number of rounds should be 2^k + 1.
B. complex144: the quantities that bound the number of rounds (cycle states not above the
   optimal path, cycles occurring in feasible states, cyclomatic number).
C. Four-vertex example with an inexact solver: mean first round in which the optimal path is
   read, against the bounds (D+1)/(1-(1-p)^R) of the two solver theorems.

Writes results/round_bounds.json next to this file. About 20 s.
"""
import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
from run_shared_aux_check import cycles_in, feasible_states  # noqa: E402

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "test_data" / "CHM13" / "CHM13_complex144"
OUT = HERE / "results"


def sparse_family(k, m, rng):
    """Layers of two vertices with all four edges between consecutive layers, a chain, one costly bridge."""
    nodes = [("u", i, a) for i in range(k) for a in (0, 1)] + [("q", j) for j in range(1, m + 1)]
    edges, cost = [], []
    for i in range(k):
        for a in (0, 1):
            for b in (0, 1):
                edges.append((("u", i, a), ("u", (i + 1) % k, b)))
                cost.append(rng.random() / (4 * k + 1) if rng is not None else 0.0)
    for j in range(1, m):
        edges.append((("q", j), ("q", j + 1)))
        cost.append(0.0)
    edges.append((("q", m), ("u", 0, 0)))
    cost.append(1.0)
    return nodes, edges, np.array(cost)


def accumulate_on_enumerated(states, cyc_of, energy, a, rng):
    """Accumulated iteration with exact minimisation over the enumerated feasible set."""
    registered, rounds = set(), 0
    while True:
        rounds += 1
        e = np.array([energy[i] + a * sum(c in registered for c in cyc_of[i]) for i in range(len(states))])
        ground = [i for i in np.flatnonzero(e <= e.min() + 1e-12)]
        g = rng.choice(ground)
        if not cyc_of[g]:
            return rounds, len(registered), float(energy[g])
        registered.update(cyc_of[g])


def part_a():
    rows = []
    for k, m in [(3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (3, 5), (5, 10)]:
        for costs in ("zero", "random"):
            rng = random.Random(1000 * k + m)
            nodes, edges, cost = sparse_family(k, m, rng if costs == "random" else None)
            states = feasible_states(nodes, edges)
            cyc_of = [cycles_in(s, nodes, edges) for s in states]
            energy = np.array([cost[list(s)].sum() for s in states])
            n_cycles = len(set(c for cs in cyc_of for c in cs))
            best_path = min(energy[i] for i in range(len(states)) if not cyc_of[i])
            a = float(cost.sum()) + 1.0  # above E* - m_{N-1}
            runs = [accumulate_on_enumerated(states, cyc_of, energy, a, random.Random(s)) for s in range(3)]
            rows.append({
                "k": k, "m": m, "layer_costs": costs, "N": len(nodes), "E": len(edges),
                "feasible_states": len(states), "cycles_in_feasible_states": n_cycles,
                "expected_rounds_2^k+1": 2 ** k + 1, "rounds_3_tie_seeds": [r[0] for r in runs],
                "registered_cycles_at_end": [r[1] for r in runs], "3*2^(k-1)": 3 * 2 ** (k - 1),
                "ends_on_optimal_path": all(abs(r[2] - best_path) < 1e-12 for r in runs),
            })
    return rows


def part_b():
    nodes, edges, reward, cost, norm, ref = harness.load(DATASET)
    cost = np.array([cost[e] for e in edges]) if isinstance(cost, dict) else np.asarray(cost, float)
    states = feasible_states(nodes, edges)
    cyc_of = [cycles_in(s, nodes, edges) for s in states]
    energy = np.array([cost[list(s)].sum() for s in states])
    e_opt = min(energy[i] for i in range(len(states)) if not cyc_of[i])
    below = [i for i in range(len(states)) if cyc_of[i] and energy[i] < e_opt - 1e-12]
    not_above = [i for i in range(len(states)) if cyc_of[i] and energy[i] <= e_opt + 1e-12]
    return {
        "N": len(nodes), "E": len(edges), "cyclomatic_number_mu": len(edges) - len(nodes) + 1,
        "feasible_states": len(states), "hamilton_paths": sum(1 for c in cyc_of if not c),
        "cycles_in_feasible_states": len(set(c for cs in cyc_of for c in cs)),
        "E_opt": float(e_opt),
        "cycle_states_strictly_below_E_opt": len(below),
        "cycle_states_not_above_E_opt": len(not_above),
        "their_cycles": len(set(c for i in not_above for c in cyc_of[i])),
        "energies_of_those_states_minus_E_opt": [float(energy[i] - e_opt) for i in not_above],
    }


def part_c():
    """Reduced model of the four-vertex example: five feasible states, two cycles, E* = 8, A = 6."""
    costs = [3, 4, 5, 6, 8]
    cyc = [{"ad"}, {"be"}, {"be"}, {"ad"}, set()]
    a, opt = 6.0, 4

    def energies(reg):
        return [costs[i] + a * len(cyc[i] & reg) for i in range(5)]

    def simulate(law, reads, trials, seed):
        rng, total = random.Random(seed), 0
        for _ in range(trials):
            reg, t = set(), 0
            while True:
                t += 1
                e = energies(reg)
                got = rng.choices(range(5), weights=law(e), k=reads)
                if opt in got:
                    break
                reg |= cyc[min(got, key=lambda i: e[i])]
            total += t
        return total / trials

    out = []
    # (A): ground state with probability p, otherwise uniform over the five states
    for p in (0.1, 0.3, 0.6):
        for reads in (1, 4):
            def law(e, p=p):
                g = [i for i in range(5) if e[i] == min(e)]
                return [(p / len(g) if i in g else 0.0) + (1 - p) / 5 for i in range(5)]
            d = 2  # min(|L|, |Z_L|) = min(4, 2)
            out.append({"condition": "A", "p": p, "reads": reads, "mean_first_round": simulate(law, reads, 20000, 7),
                        "bound": (d + 1) / (1 - (1 - p) ** reads)})
    # (C): energy-monotone law (Boltzmann weights are one example); p* = min over cut sets of P(optimal path)
    for beta in (0.2, 0.5):
        def law(e, beta=beta):
            return [math.exp(-beta * v) for v in e]
        pstar = min(law(energies(reg))[opt] / sum(law(energies(reg))) for reg in (set(), {"ad"}, {"be"}, {"ad", "be"}))
        for reads in (1, 4):
            d = 2
            out.append({"condition": "C", "beta": beta, "p_star": pstar, "reads": reads,
                        "mean_first_round": simulate(law, reads, 20000, 11),
                        "bound": (d + 1) / (1 - (1 - pstar) ** reads)})
    return out


def main():
    out = {"sparse_family": part_a(), "complex144": part_b(), "four_vertex_inexact_solver": part_c()}
    OUT.mkdir(exist_ok=True)
    (OUT / "round_bounds.json").write_text(json.dumps(out, indent=1) + "\n")
    for row in out["sparse_family"]:
        print({k: row[k] for k in ("k", "m", "layer_costs", "N", "E", "expected_rounds_2^k+1", "rounds_3_tie_seeds",
                                   "registered_cycles_at_end", "3*2^(k-1)", "ends_on_optimal_path")})
    print(json.dumps(out["complex144"], indent=1))
    for row in out["four_vertex_inexact_solver"]:
        print(row)


if __name__ == "__main__":
    main()
