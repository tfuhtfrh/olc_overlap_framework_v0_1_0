"""Multi-round iterated QUBO with exact cycle penalties and real samplers.

Outer loop (stage report section 4.4, with the two changes the proof asks for):
  1. build H = H0 + one exact penalty per registered cycle (penalties ACCUMULATE);
  2. sample it (SQA / SA / Tabu), `reads` reads per round;
  3. re-score every read classically on its edge bits only, with the auxiliary
     variables minimised out:  E_eff(x) = H0(x) + A * #{registered cycles fully selected by x};
  4. take the read with the lowest E_eff, detect its directed cycles, register the new ones;
  5. next round starts from that read (auxiliaries set consistently).
The old method is kept as a control: design "linear_replace" puts +A on every edge
of the cycles of the latest lowest read only, and forgets earlier cycles.

Designs for one cycle C with L edges (each equals A*[C fully selected] after minimising the auxiliaries):
  slack    : A (sum_{e in C} x_e + s - (L-1))^2, s in 0..L-1 in bounded binary (ceil(log2 L) bits)
  product  : A prod_{e in C} x_e through a Rosenberg chain with M = M_RATIO * A (L-2 auxiliaries)
  cut_edge : A (sum_e b_e - 1)^2 + A sum_e b_e x_e, one b per cycle edge (L auxiliaries, per cycle)
  mixed    : product for L <= 3, slack for longer cycles

Shared helpers (loading, H0, decoding, the three samplers) come from
../cycle_penalty_exact_cuts_20261216/harness.py.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle_penalty_exact_cuts_20261216"))

import harness  # noqa: E402

M_RATIO = 4.0          # Rosenberg coefficient M = M_RATIO * A (the proof needs M >= A)
MAX_NEW_PER_ROUND = 10  # at most this many new cycles are registered per round, shortest first
EXACT_DESIGNS = ("slack", "product", "cut_edge", "mixed")


# ---------------------------------------------------------------- penalty gadgets
def slack_weights(length):
    ws, rem, p = [], length - 1, 1
    while rem > 0:
        w = min(p, rem)
        ws.append(w)
        rem -= w
        p *= 2
    return ws


def gadget_of(design, length):
    if design == "mixed":
        return "product" if length <= 3 else "slack"
    return design


def add_cut(bqm, cid, cyc, a, gadget):
    """Add the exact penalty of cycle `cyc` (edge indices in cycle order). Returns its auxiliary labels."""
    length = len(cyc)
    if gadget == "slack":
        ws = slack_weights(length)
        labels = [("s", cid, k) for k in range(len(ws))]
        bqm.add_linear_equality_constraint([(i, 1.0) for i in cyc] + [(z, float(w)) for z, w in zip(labels, ws)],
                                           a, -(length - 1))
        return labels
    if gadget == "product":
        if length == 2:
            bqm.add_quadratic(cyc[0], cyc[1], a)
            return []
        m, labels, prev = M_RATIO * a, [], cyc[0]
        for k, x in enumerate(cyc[1:-1]):
            z = ("z", cid, k)
            labels.append(z)
            bqm.add_quadratic(prev, x, m)
            bqm.add_quadratic(prev, z, -2.0 * m)
            bqm.add_quadratic(x, z, -2.0 * m)
            bqm.add_linear(z, 3.0 * m)
            prev = z
        bqm.add_quadratic(prev, cyc[-1], a)
        return labels
    if gadget == "cut_edge":
        labels = [("b", cid, k) for k in range(length)]
        bqm.add_linear_equality_constraint([(z, 1.0) for z in labels], a, -1.0)
        for z, i in zip(labels, cyc):
            bqm.add_quadratic(i, z, a)
        return labels
    raise ValueError(gadget)


def aux_values(cid, cyc, gadget, bits):
    """Auxiliary values that minimise the gadget for the given edge bits."""
    length = len(cyc)
    if gadget == "slack":
        ws = slack_weights(length)
        value = max(length - 1 - sum(bits[i] for i in cyc), 0)
        out = {}
        for k in sorted(range(len(ws)), key=lambda k: -ws[k]):  # greedy is exact for this encoding
            take = int(ws[k] <= value)
            out[("s", cid, k)] = take
            value -= take * ws[k]
        assert value == 0
        return out
    if gadget == "product":
        out, prod = {}, bits[cyc[0]]
        for k, x in enumerate(cyc[1:-1]):
            prod *= bits[x]
            out[("z", cid, k)] = prod
        return out
    if gadget == "cut_edge":
        free = [k for k, i in enumerate(cyc) if not bits[i]]
        pick = free[0] if free else 0
        return {("b", cid, k): int(k == pick) for k in range(length)}
    raise ValueError(gadget)


def build(problem, design, a, cuts, linear_cycles):
    """H0 plus penalties. Returns (bqm, list of (cid, cycle, gadget))."""
    nodes, edges, _, cost, _, _ = problem
    bqm = harness.base_bqm(nodes, edges, cost)
    if design.startswith("linear"):
        for cyc in linear_cycles:
            for i in cyc:
                bqm.add_linear(i, a)
        return bqm, []
    meta = []
    for cid, cyc in enumerate(cuts):
        gadget = gadget_of(design, len(cyc))
        add_cut(bqm, cid, cyc, a, gadget)
        meta.append((cid, cyc, gadget))
    return bqm, meta


# ---------------------------------------------------------------- cycle detection
def find_cycles(bits, nodes, edges):
    """Directed cycles of the selected edges, each rotated so that its smallest edge index comes first.

    harness.current_cycles starts a cycle wherever networkx happens to, which depends on Python's
    per-process string hashing; the rotation fixes the order of the gadget variables, so that a run
    is reproducible from its seed.
    """
    out = []
    for c in harness.current_cycles(bits, nodes, edges):
        k = c.index(min(c))
        out.append(c[k:] + c[:k])
    return sorted(out, key=lambda c: (len(c), c))


# ---------------------------------------------------------------- sampling
def sample(kind, params, bqm, initial, seed, reads):
    """harness.sample, plus a Tabu whose budget is a number of restarts instead of a wall-clock limit.

    With params {"num_restarts": R} every read does R tabu restarts and stops; the wall-clock limit is
    set far above what that takes, so the result does not depend on how busy the machine is.
    """
    if kind == "tabu" and "num_restarts" in params:
        from dwave.samplers import TabuSampler
        resp = TabuSampler().sample(bqm, initial_states=initial, initial_states_generator="tile", num_reads=reads,
                                    seed=seed, timeout=60000, num_restarts=params["num_restarts"])
        return [dict(s) for s in resp.samples()]
    return harness.sample(kind, params, bqm, initial, seed, reads)


# ---------------------------------------------------------------- one trial
SHORT_LIMIT = 12       # registration policy "short12": cycles longer than this are never registered


def run_trial(problem, optimum, kind, params, design, a, seed, rounds=12, reads=8, cut_source="lowest",
              initial_cuts=None, start="warm"):
    """design: slack | product | cut_edge | mixed | linear_replace | linear_accumulate.

    cut_source is the registration policy for the exact designs:
      "lowest"    : the cycles of the lowest read only (as in the report);
      "all"       : the cycles of every read that satisfies the constraints;
      "short12"   : the cycles of the lowest read that have at most SHORT_LIMIT edges;
      "incumbent" : once some read has been a Hamilton path, only the cycles of feasible reads whose
                    energy is below the best path found so far (a cycle state above a known path
                    cannot be what keeps the ground state from being a path); before that, as "lowest".
    initial_cuts: cycles registered before round 1 (used to force a long cycle into the Hamiltonian).
    start: "warm" starts every round after the first from the previous round's lowest read (as in the report);
           "random" starts every round from fresh random bits.
    """
    nodes, edges, reward, cost, norm, ref = problem
    m, n = len(edges), len(nodes)
    exact = design in EXACT_DESIGNS
    h0 = harness.base_bqm(nodes, edges, cost)
    idx = {e: i for i, e in enumerate(edges)}
    opt_bits = [0] * m
    for u, v in zip(ref, ref[1:]):
        opt_bits[idx[(u, v)]] = 1
    e_star = h0.energy({i: opt_bits[i] for i in range(m)})

    rng = random.Random(seed)
    edge_bits = [rng.randrange(2) for _ in range(m)]  # random start, no path given
    cuts = [tuple(c) for c in (initial_cuts or [])]   # exact designs: accumulated cycles
    known = {frozenset(c) for c in cuts}
    incumbent = None                 # lowest energy of a Hamilton path read so far
    linear_cycles = []               # linear designs: currently penalised cycles (with repetition)
    best, first_legal_any, first_opt_any = None, None, None
    stop_round, stop_weight = None, None   # first round whose lowest read is a Hamilton path
    log, t0 = [], time.perf_counter()
    for it in range(1, rounds + 1):
        bqm, meta = build(problem, design, a, cuts, linear_cycles)
        if start == "random" and it > 1:
            initial = {v: rng.randrange(2) for v in bqm.variables}
        else:
            initial = {i: edge_bits[i] for i in range(m)}
            for cid, cyc, gadget in meta:
                initial.update(aux_values(cid, cyc, gadget, edge_bits))
        samples = sample(kind, params, bqm, initial, seed + 1000 * it, reads)

        scored, n_feasible, n_legal, n_opt, n_aux_not_min = [], 0, 0, 0, 0
        feasible_bits = []
        for s in samples:
            bits = [s[i] for i in range(m)]
            raw = bqm.energy(s)
            if exact:
                full = sum(all(bits[i] for i in cyc) for cyc in cuts)
                eff = h0.energy({i: bits[i] for i in range(m)}) + a * full
                assert raw > eff - 1e-6, "sampled energy below the auxiliary-minimised energy"
                n_aux_not_min += raw > eff + 1e-6
            else:
                eff = raw
            weight, conflicts, nsel = harness.path_metrics(bits, nodes, edges, reward)
            feasible = conflicts == 0 and nsel == n - 1
            n_feasible += feasible
            n_legal += weight is not None
            n_opt += weight == optimum
            if feasible:
                feasible_bits.append((eff, bits))
            if weight is not None and (incumbent is None or eff < incumbent):
                incumbent = eff
            if weight is not None and (best is None or weight > best):
                best = weight
            scored.append((eff, bits, weight, feasible))
        if best is not None and first_legal_any is None:
            first_legal_any = it
        if best == optimum and first_opt_any is None:
            first_opt_any = it

        eff, edge_bits, low_weight, low_feasible = min(scored, key=lambda t: t[0])
        cycles = find_cycles(edge_bits, nodes, edges)
        registered_in_low = sum(frozenset(c) in known for c in cycles)
        if low_weight is not None and stop_round is None:
            stop_round, stop_weight = it, low_weight
        if exact:
            if cut_source == "lowest" or (cut_source == "incumbent" and incumbent is None):
                found = list(cycles)
            elif cut_source == "all":
                found = list(cycles)
                for _, bits in feasible_bits:
                    found += find_cycles(bits, nodes, edges)
            elif cut_source == "short12":
                found = [c for c in cycles if len(c) <= SHORT_LIMIT]
            elif cut_source == "incumbent":
                found = []
                for e, bits in feasible_bits:
                    if e < incumbent - 1e-9:
                        found += find_cycles(bits, nodes, edges)
            else:
                raise ValueError(cut_source)
            new, seen = [], set()
            for c in sorted(found, key=len):
                key = frozenset(c)
                if key not in known and key not in seen:
                    seen.add(key)
                    new.append(c)
            new = new[:MAX_NEW_PER_ROUND]
            cuts += new
            known |= {frozenset(c) for c in new}
        elif design == "linear_replace":
            new, linear_cycles = cycles, list(cycles)
        else:
            new = cycles
            linear_cycles = linear_cycles + list(cycles)
        log.append({
            "round": it, "variables": len(bqm.variables), "penalised_cycles_in_h": len(meta) if exact else None,
            "reads_feasible": int(n_feasible), "reads_hamilton_path": int(n_legal), "reads_optimum": int(n_opt),
            "reads_aux_not_minimised": int(n_aux_not_min),
            "lowest_eff_energy_minus_optimal_path": eff - e_star, "lowest_is_feasible": bool(low_feasible),
            "lowest_weight_if_path": low_weight, "cycles_in_lowest": len(cycles),
            "cycle_lengths_in_lowest": sorted(len(c) for c in cycles),
            "registered_cycles_still_in_lowest": int(registered_in_low),
            "new_cycles_registered": len(new) if exact else None,
            "new_cycle_lengths": sorted(len(c) for c in new) if exact else None,
            "best_weight_so_far": best,
        })
    return {
        "sampler": kind, "params": params, "design": design, "A": a, "seed": seed, "rounds": rounds,
        "reads": reads, "cut_source": cut_source, "start": start,
        "initial_cut_lengths": [len(c) for c in (initial_cuts or [])],
        "best_weight": best, "optimum_reached": best == optimum,
        "first_round_any_read_is_path": first_legal_any, "first_round_any_read_is_optimum": first_opt_any,
        "first_round_lowest_is_path": stop_round, "weight_at_that_round": stop_weight,
        "final_cycles_registered": len(cuts) if exact else None,
        "final_cycle_lengths": sorted(len(c) for c in cuts) if exact else None,
        "final_cycles_edge_indices": [list(c) for c in cuts] if exact else None,
        "max_variables": max(r["variables"] for r in log),
        "seconds": time.perf_counter() - t0, "log": log,
    }
