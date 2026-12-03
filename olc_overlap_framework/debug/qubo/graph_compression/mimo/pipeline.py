"""Stand-alone pipeline: graph -> compress -> (compressed graph + restore table) -> exact solve -> restore -> verify.

    python pipeline.py graph.graphml outdir [--theta T] [--lam L] [--start V] [--end V] [--solver auto|brute|milp]

Edge score = weight - theta, vertex reward = lam.  Node names ending in + / - are read as the two
orientations of one physical read.  A graph whose two strands are coupled by cross edges is handled by
mimo_strand.compress_strand, everything else by mimo_compress.compress.  Writes compressed.json (graph, pair corrections, restore table) and
result.json to outdir.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimo_compress import NEG, Problem, Compressed, compress      # noqa: E402
from mimo_solve import solve_bruteforce, solve_milp, restore, solution_value   # noqa: E402
from mimo_strand import compress_strand, strand_structure        # noqa: E402


def drop_mirror_components(P):
    """Strand split: when a weak component is exactly the reverse-complement image of another one
    (same reads, every edge u->v matched by mate(v)->mate(u) with the same score), keep only one."""
    G = P.G
    comps = [set(c) for c in nx.weakly_connected_components(G)]

    def mirror(C, D):
        if len(C) != len(D): return False
        byp = {}
        for v in D:
            p = P.phys[v]
            if p is None or p in byp: return False
            byp[p] = v
        m = {}
        for v in C:
            p = P.phys[v]
            if p is None or p not in byp: return False
            m[v] = byp[p]
        if len(set(m.values())) != len(D): return False
        if any(P.c[v] != P.c[m[v]] or P.g[v] != P.h[m[v]] or P.h[v] != P.g[m[v]] for v in C): return False
        if G.subgraph(C).number_of_edges() != G.subgraph(D).number_of_edges(): return False
        return all(G.has_edge(m[v], m[u]) and P.w[(m[v], m[u])] == P.w[(u, v)] for u, v in G.subgraph(C).edges())
    keep = []; dropped = set()
    for i, C in enumerate(comps):
        if i in dropped: continue
        keep.append(C)
        for j in range(i + 1, len(comps)):
            if j not in dropped and mirror(C, comps[j]): dropped.add(j); break
    if not dropped: return P, 0
    nodes = set().union(*keep); H = G.subgraph(nodes)
    Q = Problem(H, P.w, {v: P.c[v] for v in nodes}, {v: P.phys[v] for v in nodes},
                g={v: P.g[v] for v in nodes}, h={v: P.h[v] for v in nodes})
    return Q, len(dropped)


def run(P, solver='auto', time_limit=600, roundtrip=True, **kw):
    """Compress, solve exactly, restore and verify on the original instance.
    Returns dict(value, path, compressed=K, status, seconds...)."""
    t0 = time.time()
    Q, ndrop = drop_mirror_components(P)
    two_strand = bool(strand_structure(Q)[1])        # both orientations of the reads in one coupled component
    K = compress_strand(Q, **kw) if two_strand else compress(Q, **kw)
    t1 = time.time()
    if roundtrip: K = Compressed.from_json(json.loads(json.dumps(K.to_json())))   # exercise the file format
    if solver == 'auto': solver = 'brute' if len(K.nodes) <= 14 else 'milp'
    if solver == 'brute':
        val, sol = solve_bruteforce(K); status = dict(optimal=True, status='exhaustive', bound=None)
    else:
        val, sol, status = solve_milp(K, time_limit)
    t2 = time.time()
    if sol is None:
        return dict(value=NEG, path=None, compressed=K, status=status, mirror_components_dropped=ndrop,
                    seconds=dict(compress=t1 - t0, solve=t2 - t1))
    path = restore(K, sol)
    v0, why = P.value(path)
    ok = why == 'ok' and abs(v0 - val) <= 1e-6 * max(1.0, abs(val))
    return dict(value=val, path=path, original_value=v0, check=why, consistent=ok, solution=sol, compressed=K,
                status=status, mirror_components_dropped=ndrop, seconds=dict(compress=t1 - t0, solve=t2 - t1))


def problem_from_graphml(path, theta=0.0, lam=0.0, start=None, end=None, weight='weight'):
    G = nx.read_graphml(path)
    w = {(u, v): float(d[weight]) - theta for u, v, d in G.edges(data=True) if u != v}
    phys = {v: (v[:-1] if v[-1] in '+-' else v) for v in G}
    c = {v: lam for v in G}
    return Problem(G, w, c, phys, start, end)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('graphml'); ap.add_argument('outdir')
    ap.add_argument('--theta', type=float, default=0.0); ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--start'); ap.add_argument('--end')
    ap.add_argument('--solver', default='auto'); ap.add_argument('--time-limit', type=float, default=600)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    P = problem_from_graphml(a.graphml, a.theta, a.lam, a.start, a.end)
    r = run(P, a.solver, a.time_limit)
    K = r.pop('compressed')
    (out / 'compressed.json').write_text(json.dumps(K.to_json(), ensure_ascii=False))
    r['compression'] = K.stats
    r['value'] = None if r['value'] == NEG else r['value']
    r['reads_on_path'] = len(r['path']) if r.get('path') else 0
    (out / 'result.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ('path', 'solution')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
