"""Compress the CBS1190 main component with one shrink strategy; time each stage; save the compressed graph."""
import sys, time, json, collections, pickle
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); strategy = sys.argv[4]; out = sys.argv[5]
w = {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}
BP = BiProblem.from_digraph(G, w, {v[:-1]: lam for v in G})
T = time.time; t0 = T(); reaches = B.reachability(BP); sg0 = B.choose_greedy(BP); t1 = T()
print('candidates', len(sg0), 'sec', round(t1 - t0, 1), flush=True)
sg1, P, comps = B.shrink_until_certified(BP, sg0, strategy, True, True, reaches, reabsorb=False); t2 = T()
print('after shrink: hidden', len(sg1), 'blocks', len(comps), 'sec', round(t2 - t1, 1), flush=True)
sg, P, comps = B.shrink_until_certified(BP, sg0, strategy, True, True, reaches, reabsorb=True); t3 = T()
print('after re-absorb: hidden', len(sg), 'visible', len(BP.reads) - len(sg), 'blocks', len(comps), 'largest', max(len(K.C) for K in comps), 'sec', round(t3 - t2, 1), flush=True)
K = B._build(BP, sg, P, comps, True); t4 = T()
K.stats.update(original_reads=len(BP.reads), original_edges=BP.n_edges, hidden=len(sg), visible=len(BP.reads) - len(sg),
               hidden_candidates_before_certificate=len(sg0), hidden_blocks=len(comps), largest_hidden_block=max(len(c.C) for c in comps),
               choice=dict(method='greedy', strategy=strategy), seconds=dict(choose=t1 - t0, shrink=t2 - t1, shrink_and_reabsorb=t3 - t2, build=t4 - t3))
K.sigma = sg; K.block = {x[:-1]: ci for ci, C in enumerate(comps) for x in C.C}
print('build sec', round(t4 - t3, 1), json.dumps(K.stats), flush=True)
print('block sizes:', sorted(collections.Counter(len(c.C) for c in comps).items()))
json.dump(K.to_json(), open(out, 'w'))
