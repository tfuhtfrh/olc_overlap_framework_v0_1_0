import sys, time, collections
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem
from mimo_compress import _frontiers
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); strategy = sys.argv[4]
w = {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}
BP = BiProblem.from_digraph(G, w, {v[:-1]: lam for v in G})
T = time.time; reaches = B.reachability(BP); sigma = B.choose_greedy(BP); t0 = T(); it = 0
while True:
    t = T(); P, X, comps = B._blocks(BP, sigma, True, reaches); t1 = T()
    Gh = P.G; sub = Gh.subgraph(X)
    bad = [K for K in comps if not K.certified()]; t2 = T()
    it += 1
    print(it, 'hidden', len(sigma), 'blocks', len(comps), 'bad', len(bad), 'largest', max(len(K.C) for K in comps),
          'max slots', max(len(K.slots) for K in comps), 'sec blocks %.1f cert %.1f total %.0f' % (t1 - t, t2 - t1, T() - t0), flush=True)
    if not bad: break
    Bs = set().union(*[K.C for K in bad])
    In, Out, _ = _frontiers(Gh, X)
    inv = {x for x in Bs if len(In[x]) >= 2}; outv = {x for x in Bs if len(Out[x]) >= 2}
    m_in = {x for x in inv if not any(p in inv for p in sub.predecessors(x))}
    m_out = {x for x in outv if not any(q in outv for q in sub.successors(x))}
    opts = [s for s in (m_in, m_out) if s]
    if not opts: pick = {max(sorted(Bs), key=lambda x: Gh.in_degree(x) + Gh.out_degree(x))}
    elif strategy == 'in': pick = m_in or m_out
    elif strategy == 'out': pick = m_out or m_in
    else: pick = min(opts, key=len)
    for x in pick: sigma.pop(x[:-1])
sz = sorted((len(K.C), len(K.slots)) for K in comps)
print('final hidden', len(sigma), 'visible', len(BP.reads) - len(sigma), 'blocks', len(comps), 'largest', sz[-5:])
print('block size histogram:', sorted(collections.Counter(len(K.C) for K in comps).items()))
