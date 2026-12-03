"""Keep only the hidden blocks that make the model smaller.
Model size = nodes + edges + pair terms of the bidirected graph.  For every hidden block of a compressed graph:
  saved = its hidden reads + the original edges that touch them
  cost  = its terminal node + the edges that replace it + the pair terms among them
Blocks with saved <= cost + margin are made visible again (always safe: the other blocks are untouched, so their
certificates still hold), then the graph is rebuilt from the remaining hidden reads.

    python size_aware.py <graph.graphml> <weight attribute> <lam> <compressed.json> <out.json> [margin=0]
"""
import sys, time, json, collections
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem, BiCompressed
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); margin = int(sys.argv[6]) if len(sys.argv) > 6 else 0
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}, {v[:-1]: lam for v in G})
K = BiCompressed.from_json(json.load(open(sys.argv[4])))
blk = K.block; nb = max(blk.values()) + 1
reads = collections.Counter(blk.values()); edges_rm = collections.Counter(); edges_add = collections.Counter(); pairs_add = collections.Counter()
for a, b, q, k in B._read_edges(BP):
    if a in blk: edges_rm[blk[a]] += 1
    elif b in blk: edges_rm[blk[b]] += 1
via = {e['id']: e['via'] for e in K.edges}
for e in K.edges:
    if e['via'] is not None: edges_add[e['via']] += 1
for (i, j) in K.pairs: pairs_add[via[i]] += 1
term = {b: int('__X%d__' % b in K.nodes) for b in range(nb)}
net = {b: reads[b] + edges_rm[b] - term[b] - edges_add[b] - pairs_add[b] for b in range(nb)}
keep = {b for b in range(nb) if net[b] > margin}
size0 = len(BP.reads) + BP.n_edges; size1 = len(K.nodes) + len(K.edges) + len(K.pairs)
print('original size', size0, '| hide-all size', size1, '| blocks', nb, 'kept', len(keep),
      '| reads in kept blocks', sum(reads[b] for b in keep), '| predicted size', size0 - sum(net[b] for b in keep), flush=True)
hist = collections.Counter((reads[b], b in keep) for b in range(nb))
print('block size -> (kept, dropped):', [(n, hist[(n, True)], hist[(n, False)]) for n in sorted({k[0] for k in hist})][:25])
sigma = {r: s for r, s in K.sigma.items() if blk[r] in keep}
t = time.time(); K2 = B.compress_bi(BP, sigma=sigma, reabsorb=False); K2.stats['seconds_rebuild'] = round(time.time() - t, 1)
K2.stats['model_size'] = dict(original=size0, hide_all=size1, size_aware=len(K2.nodes) + len(K2.edges) + len(K2.pairs))
json.dump(K2.to_json(), open(sys.argv[5], 'w')); print(json.dumps(K2.stats))
