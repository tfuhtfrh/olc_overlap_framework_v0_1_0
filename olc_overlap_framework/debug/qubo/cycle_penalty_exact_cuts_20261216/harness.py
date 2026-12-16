"""Control experiment for the iterated cycle-penalty QUBO (stage report section 4.4).

Same outer loop for every sampler: solve the edge-variable QUBO, take the
lowest-energy sample, detect directed cycles in it, replace the cycle penalty,
solve again.  Only the inner sampler changes (SQA, SA, Tabu), so the comparison
isolates the sampler from the penalty design.

Data: test_data/CHM13/CHM13_complex144 of the public repository (144 reads,
261 candidate edges, certified optimum 1,343,093).
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import time
from pathlib import Path

import dimod
import networkx as nx
import openjij as oj
from dwave.samplers import TabuSampler

CERT = 1_343_093
DEGREE_PENALTY, COUNT_PENALTY = 288.0, 32.0
MAX_CYCLES = 200  # guard for simple_cycles when degree constraints are violated


def load(dataset_dir):
    d = Path(dataset_dir)
    with (d / "nodes.tsv").open(encoding="utf-8") as h:
        nodes = [r["node"] for r in csv.DictReader(h, delimiter="\t")]
    with (d / "edges.tsv").open(encoding="utf-8") as h:
        rows = list(csv.DictReader(h, delimiter="\t"))
    edges = [(r["source"], r["target"]) for r in rows]
    reward = {e: int(r["weight"]) for e, r in zip(edges, rows)}
    assert len(set(edges)) == len(edges)
    shift = max(reward.values())
    norm = max(shift - reward[e] for e in edges)
    cost = {e: (shift - reward[e]) / norm for e in edges}
    ref = json.loads((d / "reference_path.json").read_text(encoding="utf-8"))["nodes"]
    return nodes, edges, reward, cost, norm, ref


# ---------------------------------------------------------------- Hamiltonians
def base_bqm(nodes, edges, cost):
    bqm = dimod.BinaryQuadraticModel({i: cost[e] for i, e in enumerate(edges)}, {}, 0.0, dimod.BINARY)
    incoming = {v: [] for v in nodes}
    outgoing = {v: [] for v in nodes}
    for i, (u, v) in enumerate(edges):
        outgoing[u].append(i)
        incoming[v].append(i)
    bqm.add_linear_equality_constraint([(i, 1) for i in range(len(edges))], COUNT_PENALTY, -(len(nodes) - 1))
    for vertex in nodes:
        for incident in (incoming[vertex], outgoing[vertex]):
            for i, j in itertools.combinations(incident, 2):
                bqm.add_quadratic(i, j, DEGREE_PENALTY)
    return bqm


def add_linear(bqm, cycles, a):
    """Report design: every edge of a detected cycle gets +a."""
    for cyc in cycles:
        for i in cyc:
            bqm.add_linear(i, a)
    return []


def add_product(bqm, cycles, a):
    """Brief design (3): a * prod_{e in C} x_e, Rosenberg chain with M = 4a."""
    meta, m = [], 4.0 * a
    for ci, cyc in enumerate(cycles):
        if len(cyc) == 2:
            bqm.add_quadratic(cyc[0], cyc[1], a)
            meta.append((cyc, []))
            continue
        labels, prev = [], cyc[0]
        for ai, x in enumerate(cyc[1:-1]):
            z = ("z", ci, ai)
            labels.append(z)
            bqm.add_quadratic(prev, x, m)
            bqm.add_quadratic(prev, z, -2.0 * m)
            bqm.add_quadratic(x, z, -2.0 * m)
            bqm.add_linear(z, 3.0 * m)
            prev = z
        bqm.add_quadratic(prev, cyc[-1], a)
        meta.append((cyc, labels))
    return meta


def warm_aux(meta, bits):
    """Auxiliary values consistent with the edge bits (prefix products)."""
    aux = {}
    for cyc, labels in meta:
        prod = bits[cyc[0]]
        for z, x in zip(labels, cyc[1:-1]):
            prod *= bits[x]
            aux[z] = prod
    return aux


DESIGNS = {"linear": add_linear, "product": add_product}


# ---------------------------------------------------------------- decoding
def path_metrics(bits, nodes, edges, reward):
    selected = [e for i, e in enumerate(edges) if bits[i]]
    indeg = dict.fromkeys(nodes, 0)
    outdeg = dict.fromkeys(nodes, 0)
    nxt = {}
    for u, v in selected:
        indeg[v] += 1
        outdeg[u] += 1
        nxt[u] = v
    conflicts = sum(d * (d - 1) // 2 for d in (*indeg.values(), *outdeg.values()))
    sources = [v for v in nodes if indeg[v] == 0]
    sinks = [v for v in nodes if outdeg[v] == 0]
    order, seen = [], set()
    if not conflicts and len(sources) == len(sinks) == 1:
        v = sources[0]
        while v not in seen:
            order.append(v)
            seen.add(v)
            if v not in nxt:
                break
            v = nxt[v]
    valid = (not conflicts and len(selected) == len(nodes) - 1 and len(sources) == len(sinks) == 1
             and len(order) == len(nodes) and order[-1] == sinks[0])
    return (int(sum(reward[e] for e in selected)) if valid else None), conflicts, len(selected)


def current_cycles(bits, nodes, edges):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(e for i, e in enumerate(edges) if bits[i])
    idx = {e: i for i, e in enumerate(edges)}
    out = []
    for c in itertools.islice(nx.simple_cycles(g), MAX_CYCLES):
        out.append(tuple(idx[e] for e in zip(c, c[1:] + c[:1])))  # edges in cycle order
    return sorted(out)


# ---------------------------------------------------------------- samplers
def _qubo(bqm, variables):
    pos = {v: k for k, v in enumerate(variables)}
    q = {(pos[v], pos[v]): float(b) for v, b in bqm.linear.items()}
    for (u, v), b in bqm.quadratic.items():
        if b:
            i, j = sorted((pos[u], pos[v]))
            q[(i, j)] = q.get((i, j), 0.0) + float(b)
    return q


def sample(kind, params, bqm, initial, seed, reads):
    """Return list of dicts variable -> bit, one per read."""
    variables = list(bqm.variables)
    if kind == "tabu":
        resp = TabuSampler().sample(bqm, initial_states=initial, initial_states_generator="tile",
                                    num_reads=reads, seed=seed, timeout=params["timeout_ms"])
        return [dict(s) for s in resp.samples()]
    q = _qubo(bqm, variables)
    init = {k: int(initial[v]) for k, v in enumerate(variables)}
    if kind == "sqa":
        resp = oj.SQASampler().sample_qubo(q, initial_state=init, reinitialize_state=True, num_reads=reads,
                                           num_sweeps=params["sweeps"], beta=params["beta"],
                                           gamma=params["gamma"], trotter=params["trotter"], seed=seed)
    elif kind == "sa":
        kw = {k: params[k] for k in ("beta_min", "beta_max") if k in params}
        resp = oj.SASampler().sample_qubo(q, initial_state=init, reinitialize_state=True, num_reads=reads,
                                          num_sweeps=params["sweeps"], seed=seed, **kw)
    else:
        raise ValueError(kind)
    return [{variables[k]: int(b) for k, b in s.items()} for s in resp.samples()]


# ---------------------------------------------------------------- outer loop
def run_trial(problem, kind, params, design, a, seed, rounds=12, reads=8):
    nodes, edges, reward, cost, norm, ref = problem
    m = len(edges)
    rng = random.Random(seed)
    edge_bits = [rng.randrange(2) for _ in range(m)]  # random start, no path given
    cycles, best, first_opt_round, log = [], None, None, []
    start = time.perf_counter()
    for it in range(rounds):
        bqm = base_bqm(nodes, edges, cost)
        meta = DESIGNS[design](bqm, cycles, a)
        initial = {i: edge_bits[i] for i in range(m)}
        initial.update(warm_aux(meta, edge_bits) if design == "product" else {})
        samples = sample(kind, params, bqm, initial, seed + 1000 * (it + 1), reads)
        energies = [bqm.energy(s) for s in samples]
        for s in samples:
            score, _, _ = path_metrics([s[i] for i in range(m)], nodes, edges, reward)
            if score is not None and (best is None or score > best):
                best = score
        if best == CERT and first_opt_round is None:
            first_opt_round = it + 1
        low = samples[min(range(len(samples)), key=energies.__getitem__)]
        edge_bits = [low[i] for i in range(m)]
        cycles = current_cycles(edge_bits, nodes, edges)
        score, conflicts, nsel = path_metrics(edge_bits, nodes, edges, reward)
        log.append({"round": it + 1, "variables": len(bqm.variables), "min_energy": min(energies),
                    "lowest_valid_score": score, "degree_conflicts": conflicts, "selected": nsel,
                    "cycles_found": len(cycles), "cycle_edges": sum(len(c) for c in cycles)})
    return {"sampler": kind, "params": params, "design": design, "A": a, "seed": seed,
            "best_weight": best, "optimum": best == CERT, "first_optimum_round": first_opt_round,
            "max_variables": max(r["variables"] for r in log), "seconds": time.perf_counter() - start,
            "rounds": log}
