"""Sampled two-way check of a compressed instance, for graphs too large to solve exactly.

  1. Random feasible paths of the compressed graph are restored; each must be a legal path of the original
     graph with the same value (nothing the compressed graph offers is illegal or over-valued).
  2. Random legal paths of the original graph are mapped into the compressed graph; each must be feasible
     there with a value that is at least its own (nothing the original graph offers is lost).
  3. Random pair terms: a path that uses both edges of the pair is built, restored and its value compared.

Together these are the two halves of "same optimum", tested on samples instead of proven by a solver.

    python check_walks.py <graph.graphml> [--weight NAME] [--lam L] [--theta T] [--size-aware]
                          [--compressed compressed.json] [-n 2000] [--seed 1] [--out result.json]

Without --compressed the graph is compressed first (two-strand mode if the graph has both orientations).
"""
import argparse, json, random, sys, time
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimo_compress import NEG, Compressed, compress                 # noqa: E402
from mimo_solve import _tables, restore                             # noqa: E402
from mimo_strand import compress_strand, strand_structure           # noqa: E402
from pipeline import problem_from_graphml                           # noqa: E402


def value_compressed(K, by, partner, start, edges):
    """Value of a path of the compressed graph given as start node + edge ids (-inf if not feasible)."""
    nodes = [start] + [by[i]['v'] for i in edges]
    if len(set(nodes)) != len(nodes): return NEG
    ps = [K.nodes[v]['phys'] for v in nodes if K.nodes[v]['phys'] is not None]
    if len(ps) != len(set(ps)): return NEG
    g = K.nodes[nodes[0]]['g']; h = K.nodes[nodes[-1]]['h']
    if g == NEG or h == NEG: return NEG
    val = g + h + sum(K.nodes[v]['c'] for v in nodes) + sum(by[i]['w'] for i in edges)
    used = set(edges)
    for a in edges:
        for b, k in partner.get(a, ()):
            if b in used and a < b:
                if k == NEG: return NEG
                val += k
    return val


def from_compressed(P, K, n, rng, p_stop=0.02):
    out, partner = _tables(K); by = {e['id']: e for e in K.edges}
    starts = [v for v, d in K.nodes.items() if d['g'] != NEG]
    st = dict(paths=0, with_hidden_block=0, with_pair_term=0, failures=0, longest=0)
    for _ in range(n):
        s = rng.choice(starts); u = s; vis = {s}; used = set(); path = []
        reads = {K.nodes[s]['phys']} - {None}
        while True:
            cand = []
            for e in out[u]:
                x = e['v']; px = K.nodes[x]['phys']
                if x in vis or (px is not None and px in reads): continue
                if any(f in used and k == NEG for f, k in partner.get(e['id'], ())): continue
                cand.append(e)
            if not cand or (path and K.nodes[u]['h'] != NEG and rng.random() < p_stop): break
            via = [e for e in cand if e['via'] is not None]
            e = rng.choice(via) if via and rng.random() < 0.6 else rng.choice(cand)
            u = e['v']; vis.add(u); used.add(e['id']); path.append(e['id'])
            if K.nodes[u]['phys'] is not None: reads.add(K.nodes[u]['phys'])
        while path and K.nodes[by[path[-1]]['v']]['h'] == NEG: path.pop()
        if not path and K.nodes[s]['h'] == NEG: continue
        val = value_compressed(K, by, partner, s, path)
        try:
            orig = restore(K, dict(start=s, edges=path)); v0, why = P.value(orig)
        except AssertionError as ex:
            v0, why = NEG, 'restore failed: %s' % ex
        ok = val != NEG and why == 'ok' and abs(v0 - val) <= 1e-6 * max(1.0, abs(val))
        used = set(path)
        st['paths'] += 1; st['longest'] = max(st['longest'], len(path) + 1)
        st['with_hidden_block'] += any(by[i]['via'] is not None for i in path)
        st['with_pair_term'] += any(b in used for a in path for b, _ in partner.get(a, ()))
        if not ok:
            st['failures'] += 1
            if st['failures'] <= 3: print('FAIL compressed -> original', why, val, v0, s, path[:20], flush=True)
    return st


def pair_probe(P, K, n, rng):
    """Random pair terms (not forbidden): build a path of the compressed graph that uses both edges, joined by
    a shortest run of plain edges, restore it and compare the value.  Tests the pair corrections directly."""
    out, partner = _tables(K); by = {e['id']: e for e in K.edges}
    plain = {}
    for e in K.edges:
        if e['via'] is None: plain.setdefault(e['u'], []).append(e)

    def route(s, t, banned):
        if s == t: return []
        prev = {s: None}; q = [s]
        for u in q:
            for e in plain.get(u, ()):
                x = e['v']
                if x in prev or x in banned: continue
                prev[x] = e
                if x == t:
                    r = []
                    while prev[x] is not None: r.append(prev[x]['id']); x = prev[x]['u']
                    return r[::-1]
                q.append(x)
        return None
    pairs = sorted(k for k, v in K.pairs.items() if v != NEG)
    st = dict(pairs_sampled=0, pairs_tested=0, with_correction_below_zero=0, failures=0)
    for a, b in (rng.sample(pairs, n) if len(pairs) > n else pairs):
        st['pairs_sampled'] += 1
        for x, y in ((a, b), (b, a)):
            ex, ey = by[x], by[y]
            if K.nodes[ex['v']]['kind'] != 'orig' or K.nodes[ey['u']]['kind'] != 'orig': continue
            r = route(ex['v'], ey['u'], {ex['u'], ey['v']})
            if r is None: continue
            edges = [x] + r + [y]
            if K.nodes[ex['u']]['g'] == NEG or K.nodes[ey['v']]['h'] == NEG: continue
            val = value_compressed(K, by, partner, ex['u'], edges)
            if val == NEG: continue                                 # the joining run clashes with something
            try:
                orig = restore(K, dict(start=ex['u'], edges=edges)); v0, why = P.value(orig)
            except AssertionError as err:
                v0, why = NEG, 'restore failed: %s' % err
            st['pairs_tested'] += 1; st['with_correction_below_zero'] += K.pairs[(a, b)] < 0
            if why != 'ok' or abs(v0 - val) > 1e-6 * max(1.0, abs(val)):
                st['failures'] += 1
                if st['failures'] <= 3: print('FAIL pair', a, b, why, val, v0, flush=True)
            break
    return st


def from_original(P, K, n, rng, p_stop=0.01):
    G = P.G; out, partner = _tables(K); by = {e['id']: e for e in K.edges}
    hidden = set(G) - set(K.nodes)
    comp = {}
    for i, C in enumerate(nx.weakly_connected_components(G.subgraph(hidden))):
        for x in C: comp[x] = i
    via_of = {}
    for i, p in K.restore.items():
        for x in p:
            if x in comp: via_of[comp[x]] = by[i]['via']; break
    E = {}
    for e in K.edges: E.setdefault((e['u'], e['v']), []).append(e)

    def pick(u, v, via):
        cand = E.get((u, v), [])
        exact = [e for e in cand if e['via'] == via]
        if exact: return exact[0]
        # the edge was pruned: use the parallel edge that dominated it (no pair term below zero)
        free = [e for e in cand if all(k == 0 for _, k in partner.get(e['id'], ()))]
        return max(free, key=lambda e: e['w']) if free else None
    V = sorted(G)
    st = dict(paths=0, with_hidden_block=0, with_pair_term=0, strictly_better=0, failures=0, longest=0)
    for _ in range(n):
        v = rng.choice(V); seq = [v]; vis = {v}; reads = {P.phys[v]} - {None}
        while True:
            cand = [x for x in G.successors(seq[-1]) if x not in vis and (P.phys[x] is None or P.phys[x] not in reads)]
            if not cand or rng.random() < p_stop: break
            x = rng.choice(cand); seq.append(x); vis.add(x)
            if P.phys[x] is not None: reads.add(P.phys[x])
        v0, why = P.value(seq); assert why == 'ok'
        start = None; edges = []; k = 0; fail = None
        while k < len(seq) and fail is None:
            if seq[k] not in hidden:
                if k == 0: start = seq[0]
                else:
                    e = pick(seq[k - 1], seq[k], None)
                    if e is None: fail = 'no edge %r -> %r' % (seq[k - 1], seq[k])
                    else: edges.append(e['id'])
                k += 1; continue
            j = k
            while j < len(seq) and seq[j] in hidden: j += 1
            via = via_of.get(comp[seq[k]])
            u = seq[k - 1] if k > 0 else '__S%s__' % via
            w = seq[j] if j < len(seq) else '__T%s__' % via
            if k == 0: start = u
            e = pick(u, w, via)
            if e is None: fail = 'no edge for the hidden run %r .. %r' % (seq[k], seq[j - 1])
            else: edges.append(e['id'])
            k = j + 1 if j < len(seq) else j
        val = NEG if fail else value_compressed(K, by, partner, start, edges)
        ok = fail is None and val != NEG and val >= v0 - 1e-6 * max(1.0, abs(v0))
        used = set(edges)
        st['paths'] += 1; st['longest'] = max(st['longest'], len(seq))
        st['with_hidden_block'] += any(by[i]['via'] is not None for i in edges)
        st['with_pair_term'] += any(b in used for a in edges for b, _ in partner.get(a, ()))
        st['strictly_better'] += bool(ok and val > v0 + 1e-6 * max(1.0, abs(v0)))
        if not ok:
            st['failures'] += 1
            if st['failures'] <= 3: print('FAIL original -> compressed', fail, val, v0, seq[:12], flush=True)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('graphml'); ap.add_argument('--weight', default='weight')
    ap.add_argument('--lam', type=float, default=0.0); ap.add_argument('--theta', type=float, default=0.0)
    ap.add_argument('--size-aware', action='store_true'); ap.add_argument('--compressed')
    ap.add_argument('-n', type=int, default=2000); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--out')
    a = ap.parse_args()
    P = problem_from_graphml(a.graphml, a.theta, a.lam, weight=a.weight)
    t = time.time()
    if a.compressed: K = Compressed.from_json(json.load(open(a.compressed)))
    elif strand_structure(P)[1]: K = compress_strand(P, size_aware=a.size_aware)
    else: K = compress(P)
    K = Compressed.from_json(json.loads(json.dumps(K.to_json())))
    print('compressed graph: %d nodes, %d edges, %d pair terms (%.1fs)' % (len(K.nodes), len(K.edges), len(K.pairs), time.time() - t), flush=True)
    rng = random.Random(a.seed)
    r1 = from_compressed(P, K, a.n, rng); print('compressed -> original', json.dumps(r1), flush=True)
    r2 = from_original(P, K, a.n, rng); print('original -> compressed', json.dumps(r2), flush=True)
    r3 = pair_probe(P, K, a.n, rng); print('pair terms', json.dumps(r3), flush=True)
    if a.out: json.dump(dict(compressed_to_original=r1, original_to_compressed=r2, pair_terms=r3, stats=K.stats, n=a.n, seed=a.seed),
                        open(a.out, 'w'), indent=1)
    return r1['failures'] + r2['failures'] + r3['failures']


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
