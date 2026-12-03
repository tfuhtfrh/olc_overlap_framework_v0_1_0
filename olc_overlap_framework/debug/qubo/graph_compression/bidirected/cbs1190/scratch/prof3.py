import sys, time, json, cProfile, pstats
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem, flip, BiComponent
G = nx.read_graphml('data/yeast_cbs1190_main.graphml'); attr = 'weight_b'
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)})
reaches = B.reachability(BP); start = B.choose_greedy(BP)
try: sigma = json.load(open('out/sigma_shrunk_B_min.json'))
except FileNotFoundError:
    sigma, _, _ = B.shrink_until_certified(BP, start, 'min', True, True, reaches, reabsorb=False)
    json.dump(sigma, open('out/sigma_shrunk_B_min.json', 'w'))
assert all(start[r] == s for r, s in sigma.items())
PV = BP.oriented(); Gf = PV.G
gone = {flip(r + s) for r, s in sigma.items()}; X = {r + s for r, s in sigma.items()}
PV.G = nx.subgraph_view(Gf, filter_node=lambda v: v not in gone)
cand = sorted(set(start) - set(sigma)); print('candidates', len(cand), flush=True)
rows = []; acc = 0; T = time.time; t00 = T()
pr = cProfile.Profile(); pr.enable()
for r in cand[:int(sys.argv[1])]:
    x = r + start[r]; gone.add(flip(x)); X.add(x)
    C = {x}; stack = [x]
    while stack:
        y = stack.pop()
        for z in list(Gf.pred[y]) + list(Gf.succ[y]):
            if z in X and z not in C: C.add(z); stack.append(z)
    t = T(); K = BiComponent(PV, C, True, reaches); t1 = T(); ok = K.certified(); t2 = T()
    rows.append((t2 - t, t1 - t, len(C), len(K.slots), len(K.tails), len(K.heads), ok))
    if ok: sigma[r] = start[r]; acc += 1
    else: gone.discard(flip(x)); X.discard(x)
pr.disable()
print('trials', len(rows), 'accepted', acc, 'sec', round(T() - t00, 1))
rows.sort(reverse=True); print('slowest (sec, init sec, |C|, slots, tails, heads, ok):'); [print('  ', tuple(round(a, 2) if isinstance(a, float) else a for a in r)) for r in rows[:8]]
pstats.Stats(pr).sort_stats('cumulative').print_stats(14)
