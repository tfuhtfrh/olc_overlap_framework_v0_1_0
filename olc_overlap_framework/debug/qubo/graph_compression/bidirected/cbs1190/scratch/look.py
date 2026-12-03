import sys, time, collections
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))
import networkx as nx
from bidirected import BiProblem
t = time.time(); G = nx.read_graphml(sys.argv[1]); print('load', round(time.time() - t, 1), G.number_of_nodes(), G.number_of_edges(), type(G).__name__)
print(list(G.nodes(data=True))[:2]); print(list(G.edges(data=True))[:2])
w = {(u, v): float(d['weight_b']) for u, v, d in G.edges(data=True)}
t = time.time(); BP = BiProblem.from_digraph(G, w, {v[:-1]: 0.0 for v in G}); print('fold', round(time.time() - t, 1), len(BP.reads), BP.n_edges)
same = sum(1 for (u, v) in BP.arcs if u[-1] == v[-1]); print('arcs same-sign', same, 'cross', len(BP.arcs) - same)
deg = collections.Counter(); 
for (u, v) in BP.arcs: deg[u] += 1
import numpy as np
dv = np.array([deg[v] for v in G]); print('out-degree: mean', dv.mean(), 'max', dv.max(), 'quantiles', np.quantile(dv, [.5, .9, .99]))
# reads having both same-direction and opposite-direction overlaps with the same partner
pairs = collections.defaultdict(set)
for (u, v) in BP.arcs: pairs[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
print('read pairs', len(pairs), 'with both relative orientations', sum(1 for s in pairs.values() if len(s) == 2), 'self-pairs', sum(1 for k in pairs if len(k) == 1))
sc = [len(c) for c in nx.strongly_connected_components(G)]; print('SCC: count', len(sc), 'largest', sorted(sc)[-5:])
