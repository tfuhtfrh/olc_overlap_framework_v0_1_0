import sys, time, collections
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3])
w = {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}
BP = BiProblem.from_digraph(G, w, {v[:-1]: lam for v in G})
T = time.time; t = T(); reaches = B.reachability(BP); print('reachability', round(T() - t, 1), flush=True)
t = T(); sg = B.choose_greedy(BP); print('choose_greedy', round(T() - t, 1), 'hidden candidates', len(sg), 'of', len(BP.reads), flush=True)
t = T(); P, X, comps = B._blocks(BP, sg, True, reaches); print('blocks', round(T() - t, 1), len(comps), flush=True)
sz = sorted((len(K.C), len(K.slots), len(K.tails), len(K.heads)) for K in comps)
print('largest blocks (size, slots, tails, heads):', sz[-8:])
print('block size histogram:', sorted(collections.Counter(min(len(K.C), 50) for K in comps).items()))
