import json, sys
import networkx as nx
sys.path.insert(0, '.')
from mimo_compress import compress, Component, START, END, NEG
from pipeline import problem_from_graphml
gp, refp = sys.argv[1], sys.argv[2]
order = json.load(open(refp))['nodes']; pos = {n: i for i, n in enumerate(order)}
P = problem_from_graphml(gp)
import mimo_compress as MC
# redo the selection that compress() picked, to look inside
best = None
rest = P.G
for name in ('greedy', 'min'):
    F = set(MC.greedy_fvs(rest) if name == 'greedy' else MC.min_fvs(rest))
    for st in ('in', 'out', 'min'):
        X, comps = MC.choose_hidden(P, set(rest) - F, st)
        row = (len(P.G) - len(X), name, st, len(F))
        print('trial', row)
        if best is None or row < best[0]: best = (row, X, comps, F)
row, X, comps, F = best
vis = sorted(pos[v] for v in P.G if v not in X)
print('visible positions', vis)
print('feedback positions', sorted(pos[v] for v in F))
for C in sorted(comps, key=lambda c: -len(c.C)):
    tails = [('S' if t == START else pos[t]) for t in C.tails]; heads = [('T' if h == END else pos[h]) for h in C.heads]
    ps = sorted(pos[x] for x in C.C)
    print('component size', len(C.C), 'positions', ps[0], '..', ps[-1], 'entries', sorted(t for t in tails if t != 'S'), 'exits', sorted(h for h in heads if h != 'T'), 'slots', len(C.slots))
