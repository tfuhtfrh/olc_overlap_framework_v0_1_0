"""CBS1190 main component: how few reads must keep both faces?  spanning-forest labels -> flip local search ->
exact vertex cover of the remaining contradictions -> try to return covered reads."""
import sys, time, json, random
sys.path.insert(0, sys.argv[1])
import numpy as np
from pipeline import problem_from_graphml
from mimo_strand import strand_structure
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero'); G = P.G
mate, sym = strand_structure(P)
reads = sorted({P.phys[v] for v in sym}); ri = {r: i for i, r in enumerate(reads)}; n = len(reads)
face = {}
for v in sorted(sym):
    face[v] = 0 if mate[v] not in face else 1
cons = set()
for u in sym:
    for v in G.successors(u):
        a, b = ri[P.phys[u]], ri[P.phys[v]]
        cons.add((min(a, b), max(a, b), face[u] ^ face[v]))
both_par = {}
for a, b, par in cons: both_par.setdefault((a, b), set()).add(par)
hard = sum(1 for s in both_par.values() if len(s) == 2)
print('reads', n, 'constraints', len(cons), 'read pairs with both a same-strand and an opposite-strand overlap', hard, flush=True)
adj = [[] for _ in range(n)]
for a, b, par in cons: adj[a].append((b, par)); adj[b].append((a, par))

def bfs():
    f = [None] * n
    for s in range(n):
        if f[s] is not None: continue
        f[s] = 0; st = [s]
        while st:
            a = st.pop()
            for b, par in adj[a]:
                if f[b] is None: f[b] = f[a] ^ par; st.append(b)
    return f
nbad = lambda f: sum(1 for a, b, par in cons if f[a] ^ f[b] != par)

def local(f):
    f = list(f); changed = True
    while changed:
        changed = False
        for a in range(n):
            bad = sum(1 for b, par in adj[a] if f[a] ^ f[b] != par)
            if 2 * bad > len(adj[a]): f[a] ^= 1; changed = True
    return f

def cover(f, tl=60):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    bad = sorted({(a, b) for a, b, par in cons if f[a] ^ f[b] != par})
    V = sorted({x for e in bad for x in e}); vi = {v: i for i, v in enumerate(V)}
    A = lil_matrix((len(bad), len(V)))
    for r, (a, b) in enumerate(bad): A[r, vi[a]] = 1; A[r, vi[b]] = 1
    res = milp(np.ones(len(V)), constraints=LinearConstraint(A.tocsr(), 1, np.inf), integrality=np.ones(len(V)),
               bounds=Bounds(0, 1), options={'time_limit': tl})
    return {V[i] for i in range(len(V)) if res.x[i] > 0.5}, res.status

def give_back(f, d):
    """A covered read can come back if all its constraints towards uncovered reads agree with one label."""
    f = list(f); d = set(d); changed = True
    while changed:
        changed = False
        for a in sorted(d):
            want = {f[b] ^ par for b, par in adj[a] if b not in d}
            if len(want) <= 1:
                if want: f[a] = want.pop()
                d.discard(a); changed = True
    return f, d
t = time.time(); f0 = bfs(); print('spanning forest: contradictions', nbad(f0), flush=True)
f1 = local(f0); print('after flips: contradictions', nbad(f1), '%.1fs' % (time.time() - t), flush=True)
d1, st = cover(f1); print('vertex cover', len(d1), 'status', st, '%.1fs' % (time.time() - t), flush=True)
f2, d2 = give_back(f1, d1); print('after give-back', len(d2), flush=True)
best = (len(d2), f2, d2)
rng = random.Random(1)
for rep in range(int(sys.argv[4])):                        # restarts from random labels
    f = local([rng.randint(0, 1) for _ in range(n)]); d, st = cover(f, 30); f, d = give_back(f, d)
    print(' restart', rep, 'contradictions', nbad(f), 'both-face reads', len(d), flush=True)
    if len(d) < best[0]: best = (len(d), f, d)
_, f, d = best
deg = sorted((len(adj[a]) for a in d), reverse=True)
print('best', len(d), 'degree of those reads: median', deg[len(deg) // 2], 'max', deg[0], 'all reads median', sorted(len(x) for x in adj)[n // 2], flush=True)
side = {v: face[v] ^ f[ri[P.phys[v]]] for v in sym}
json.dump(dict(both=sorted(reads[i] for i in d), side=side), open(sys.argv[3], 'w'))
