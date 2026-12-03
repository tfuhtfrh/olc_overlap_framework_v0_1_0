"""Targeted soundness probes on the compressed graph (whole CBS1190 main component).
P1  corrected pairs: for sampled pairs of block edges that carry a correction, build a compressed solution that
    uses both (edge 1, shortest connection, edge 2), restore it, and check it on the original graph.
P2  pairs without a table entry: two edges of the same block whose stored walks share a hidden read but which
    have no pair entry (the compression claims no legal path contains both).  Try to build a solution that
    contains both anyway; if one exists, restoring it would repeat a read and the compression would be wrong.

    python probe_pairs.py <graph.graphml> <weight attribute> <lam> <compressed.json> <samples> <seed>
"""
import json, random, sys, time
from collections import deque
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
from bidirected import NEG, BiProblem, BiCompressed
from mimo_solve import solution_value, restore, _tables

G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); N = int(sys.argv[5]); rng = random.Random(int(sys.argv[6]))
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}, {v[:-1]: lam for v in G})
K = BiCompressed.from_json(json.load(open(sys.argv[4]))); D = K.expand()
out, partner = _tables(D); by = {e['id']: e for e in D.edges}; TOL = 1e-6
phys = {v: d['phys'] for v, d in D.nodes.items()}


def connect(a, b):
    """Compressed solution: a, a shortest connection from head(a) to tail(b), b.  None if there is none."""
    ea, eb = by[a], by[b]
    if D.nodes[ea['u']]['g'] == NEG or D.nodes[eb['v']]['h'] == NEG: return None
    ends = [ea['u'], ea['v'], eb['u'], eb['v']]
    if ea['v'] == eb['u']: mid = []
    else:
        if len(set(ends)) < 4: return None
        ban = {phys[x] for x in ends} - {None}
        prev = {ea['v']: None}; q = deque([ea['v']])
        while q and eb['u'] not in prev:
            x = q.popleft()
            for e in out[x]:
                y = e['v']
                if y in prev or (y != eb['u'] and (y in ends or phys[y] in ban)): continue
                prev[y] = e; q.append(y)
        if eb['u'] not in prev: return None
        mid = []; y = eb['u']
        while prev[y] is not None: mid.append(prev[y]['id']); y = prev[y]['u']
        mid.reverse()
    sol = dict(start=ea['u'], edges=[a] + mid + [b])
    return sol if solution_value(D, sol) != NEG else None       # NEG: repeated read or a forbidden pair on the way


def check(sol):
    val = solution_value(D, sol)
    try: p = restore(D, sol); ov, why = BP.value(p)
    except AssertionError as ex: ov, why = NEG, 'restore: %s' % ex
    return why == 'ok' and abs(ov - val) <= TOL * max(1, abs(val)), why


t0 = time.time()
# ---- P1 ----
corr = [(a, b, k) for (a, b), k in D.pairs.items() if k != NEG]
st = dict(corrected_arc_pairs=len(corr), forbidden_arc_pairs=len(D.pairs) - len(corr), P1_tried=0, P1_built=0, P1_fail=0,
          P1_opposite=0, P1_negative_kappa=0)
fails = []
for a, b, k in rng.sample(corr, min(N, len(corr))):
    st['P1_tried'] += 1
    sol = connect(a, b) or connect(b, a)
    if sol is None: continue
    st['P1_built'] += 1; st['P1_opposite'] += (a % 2) != (b % 2); st['P1_negative_kappa'] += k < 0
    ok, why = check(sol)
    if not ok: st['P1_fail'] += 1; fails.append(dict(kind='P1', why=why, sol=sol))
print(json.dumps(st), round(time.time() - t0), 's', flush=True)
# ---- P2 ----
blocks = {}
for i in D.restore: blocks.setdefault(by[i]['via'], []).append(i)
hid = {i: {v[:-1] for v in D.restore[i]} & set(K.sigma) for i in D.restore}
multi = [ids for ids in blocks.values() if len(ids) > 1]
st.update(P2_sampled=0, P2_overlapping_without_entry=0, P2_solution_exists=0, P2_fail=0)
tries = 0
while st['P2_overlapping_without_entry'] < N and tries < 200 * N:
    tries += 1; ids = rng.choice(multi); a, b = rng.sample(ids, 2)
    st['P2_sampled'] += 1
    if (min(a, b), max(a, b)) in D.pairs or not (hid[a] & hid[b]): continue
    st['P2_overlapping_without_entry'] += 1
    sol = connect(a, b) or connect(b, a)
    if sol is None: continue
    st['P2_solution_exists'] += 1
    ok, why = check(sol)
    if not ok: st['P2_fail'] += 1; fails.append(dict(kind='P2', why=why, sol=sol))
st['seconds'] = round(time.time() - t0, 1); st['fail_examples'] = fails[:5]
print(json.dumps(st))
