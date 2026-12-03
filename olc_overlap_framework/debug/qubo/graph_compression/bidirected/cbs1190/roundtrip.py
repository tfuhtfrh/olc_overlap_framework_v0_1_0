"""Whole-graph exactness evidence that needs no optimal solve.
The compressed optimum equals the original optimum iff
  (S) every solution of the compressed graph restores to a legal original path with the same value, and
  (C) every legal original path has a compressed solution that is worth at least as much.
Both are sampled here with long self-avoiding paths (randomised depth-first search that backs out of dead
ends, longest path found within a budget of steps is kept):
  (S) walks on the compressed graph -> restore -> BiProblem.value must say legal and give the same value;
  (C) walks on the original graph -> project -> value must not drop; the projected solution is restored and checked too.

    python roundtrip.py <graph.graphml> <weight attribute> <lam> <compressed.json> <walks> <seed>
"""
import json, random, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
from bidirected import NEG, BiProblem, BiCompressed
from mimo_solve import solution_value, restore, _tables
from bi_solve import project

G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); N = int(sys.argv[5]); rng = random.Random(int(sys.argv[6]))
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}, {v[:-1]: lam for v in G})
K = BiCompressed.from_json(json.load(open(sys.argv[4]))); D = K.expand()
out, partner = _tables(D); TOL = 1e-6
starts = [v for v, d in D.nodes.items() if d['g'] != NEG]
stat = dict(S_walks=0, S_fail=0, S_edges=0, S_block_edges=0, S_corrections=0, S_longest=0, S_reads=0,
            C_walks=0, C_fail=0, C_lost=0, C_gain=0, C_reads=0, C_longest=0, C_hidden_stretches=0)
fails = []; t0 = time.time()


succ = {}
for (u, v) in BP.arcs: succ.setdefault(u, []).append(v)
BUDGET = int(sys.argv[7]) if len(sys.argv) > 7 else 20000


def long_original():
    """Longest path met by a randomised depth-first search from a random vertex, within BUDGET steps."""
    v = rng.choice(sorted(succ)); path = [v]; reads = {v[:-1]}; best = [v]; steps = 0
    it = [iter(rng.sample(succ.get(v, []), len(succ.get(v, []))))]
    while it and steps < BUDGET:
        steps += 1
        x = next((y for y in it[-1] if y[:-1] not in reads), None)
        if x is None:
            if len(path) > len(best): best = list(path)
            it.pop(); reads.discard(path.pop()[:-1]); continue
        path.append(x); reads.add(x[:-1]); nb = succ.get(x, []); it.append(iter(rng.sample(nb, len(nb))))
    if len(path) > len(best): best = list(path)
    return best


def long_compressed(prefer):
    """Same on the compressed graph: nodes once, visible reads once, no forbidden pair of edges."""
    v0 = rng.choice(starts); nodes = [v0]; seen = {v0}; phys = {D.nodes[v0]['phys']} - {None}; edges = []; used = set()
    best = (0, v0, []); steps = 0

    def options(v):
        if D.nodes[v]['kind'] == 'end': return iter(())
        c = rng.sample(out[v], len(out[v]))
        if rng.random() < prefer: c.sort(key=lambda e: e['via'] is None)       # block edges first
        return iter(c)
    it = [options(v0)]
    while it and steps < BUDGET:
        steps += 1; e = None
        for c in it[-1]:
            x = c['v']; p = D.nodes[x]['phys']
            if x in seen or (p is not None and p in phys): continue
            if any(k == NEG and b in used for b, k in partner.get(c['id'], [])): continue
            e = c; break
        if e is None:
            if len(edges) > best[0] and D.nodes[nodes[-1]]['h'] != NEG: best = (len(edges), v0, list(edges))
            it.pop(); x = nodes.pop(); seen.discard(x)
            if D.nodes[x]['phys'] is not None: phys.discard(D.nodes[x]['phys'])
            if edges: used.discard(edges.pop())
            continue
        x = e['v']; nodes.append(x); seen.add(x); edges.append(e['id']); used.add(e['id'])
        if D.nodes[x]['phys'] is not None: phys.add(D.nodes[x]['phys'])
        it.append(options(x))
    if len(edges) > best[0] and D.nodes[nodes[-1]]['h'] != NEG: best = (len(edges), v0, list(edges))
    return dict(start=best[1], edges=best[2])


blk = lambda j: by_id[j]['via']
by_id = {e['id']: e for e in D.edges}
stat.update(S_blocks_both_directions=0, S_forbidden_pairs_avoided=0, C_blocks_both_directions=0, C_corrections=0)
for i in range(N):
    # ---- (S) ----
    sol = long_compressed(rng.choice([0.0, 0.5, 1.0]))
    if sol['edges']:
        used = set(sol['edges']); val = solution_value(D, sol)
        stat['S_walks'] += 1; stat['S_edges'] += len(sol['edges'])
        stat['S_block_edges'] += sum(1 for j in sol['edges'] if j in D.restore)
        stat['S_corrections'] += sum(1 for j in used for b, k in partner.get(j, []) if b in used and b > j)
        dirs = {}
        for j in sol['edges']:
            if j in D.restore: dirs.setdefault(blk(j), set()).add(j % 2)
        stat['S_blocks_both_directions'] += sum(1 for d in dirs.values() if len(d) == 2)
        try: p = restore(D, sol); ov, why = BP.value(p)
        except AssertionError as ex: p = []; ov, why = NEG, 'restore: %s' % ex
        stat['S_reads'] += len(p); stat['S_longest'] = max(stat['S_longest'], len(p))
        if val == NEG or why != 'ok' or abs(ov - val) > TOL * max(1, abs(val)):
            stat['S_fail'] += 1; fails.append(dict(kind='S', value=None if val == NEG else val, original=None if ov == NEG else ov, why=why, sol=sol))
    # ---- (C) ----
    p = long_original(); ov, why = BP.value(p); assert why == 'ok'
    sol, cv = project(K, p, D)
    stat['C_walks'] += 1; stat['C_reads'] += len(p); stat['C_longest'] = max(stat['C_longest'], len(p))
    if sol is None or cv == NEG: stat['C_lost'] += 1; stat['C_fail'] += 1; fails.append(dict(kind='C lost', path=p))
    elif cv < ov - TOL * max(1, abs(ov)): stat['C_fail'] += 1; fails.append(dict(kind='C lower', original=ov, compressed=cv, path=p))
    else:
        used = set(sol['edges']); dirs = {}
        for j in sol['edges']:
            if j in D.restore: dirs.setdefault(blk(j), set()).add(j % 2)
        stat['C_hidden_stretches'] += sum(1 for j in sol['edges'] if j in D.restore)
        stat['C_blocks_both_directions'] += sum(1 for d in dirs.values() if len(d) == 2)
        stat['C_corrections'] += sum(1 for j in used for b, k in partner.get(j, []) if b in used and b > j)
        stat['C_gain'] += cv > ov + TOL * max(1, abs(ov))
        try: q = restore(D, sol); rv, why2 = BP.value(q)
        except AssertionError as ex: rv, why2 = NEG, 'restore: %s' % ex
        if why2 != 'ok' or abs(rv - cv) > TOL * max(1, abs(cv)): stat['C_fail'] += 1; fails.append(dict(kind='C restore', why=why2, path=p))
    if (i + 1) % 50 == 0: print(i + 1, json.dumps(stat), round(time.time() - t0), 's', flush=True)
stat['seconds'] = round(time.time() - t0, 1); stat['fail_examples'] = fails[:5]
print(json.dumps(stat))
