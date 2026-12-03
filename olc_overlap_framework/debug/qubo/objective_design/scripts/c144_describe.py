import sys, json
import numpy as np, networkx as nx
D = sys.argv[1]; RES = sys.argv[2]
G = nx.read_graphml(D + '/graph_full_oriented.graphml')
R = json.load(open(D + '/reference_path.json'))['nodes']
P = json.load(open(RES))['path']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}
L = {v[:-1]: d['length'] for v, d in G.nodes(data=True)}
def kind(u, v):
    a, b = u[:-1], v[:-1]; su, sv = u[-1] == rori[a], v[-1] == rori[b]
    if su and sv: return 'same+' if pos[b] > pos[a] else 'same+back'
    if (not su) and (not sv): return 'same-' if pos[b] < pos[a] else 'same-back'
    return 'cross'
def refadj(u, v):
    a, b = u[:-1], v[:-1]; su, sv = u[-1] == rori[a], v[-1] == rori[b]
    return (su and sv and pos[b] == pos[a] + 1) or ((not su) and (not sv) and pos[b] == pos[a] - 1)
def describe(name, X):
    es = [G[u][v] for u, v in zip(X, X[1:])]
    W = sum(e['weight'] for e in es); O = sum(e['overlap_span'] for e in es); M = sum(e['matching_bases'] for e in es); d = sum(e['errors'] for e in es)
    SL = sum(L[v[:-1]] for v in X); ids = np.array([e['identity'] for e in es])
    kinds = {}
    for u, v in zip(X, X[1:]): kinds[kind(u, v)] = kinds.get(kind(u, v), 0) + 1
    print('%s: reads=%d edges=%d W=%d sum_overlap=%d sum_len=%d span=%d  M=%d errors=%d pooled_id=%.5f' % (name, len(X), len(es), W, O, SL, SL - O, M, d, M / (M + d)))
    print('   identity: min=%.4f p10=%.4f med=%.4f ; edges id<0.998: %d, <0.995: %d, <0.99: %d ; ref adjacencies %d ; kinds %s' % (
        ids.min(), np.percentile(ids, 10), np.median(ids), (ids < .998).sum(), (ids < .995).sum(), (ids < .99).sum(), sum(refadj(u, v) for u, v in zip(X, X[1:])), kinds))
    return es
describe('reference', R); describe('weight-optimum', P)
print('skipped reads (ref positions):', sorted(pos[r] for r in set(pos) - {v[:-1] for v in P}))
print('optimum path as ref positions:', ' '.join(('%d%s' % (pos[v[:-1]], '' if v[-1] == rori[v[:-1]] else "'")) for v in P))
# all edges: identity by class (fold mirror arcs: count each bidirected edge once)
seen = set(); rows = []
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
for u, v, d in G.edges(data=True):
    key = min((u, v), (flip(v), flip(u)))
    if key in seen: continue
    seen.add(key); k = kind(u, v); rows.append((('cross' if k == 'cross' else 'same'), refadj(u, v) or refadj(flip(v), flip(u)), abs(pos[u[:-1]] - pos[v[:-1]]), d['identity'], d['overlap_span'], d['weight'], d['errors']))
for cls in ('same', 'cross'):
    a = np.array([r[3] for r in rows if r[0] == cls]); o = np.array([r[4] for r in rows if r[0] == cls]); w = np.array([r[5] for r in rows if r[0] == cls])
    print('%s edges: n=%d identity min=%.4f p10=%.4f p25=%.4f med=%.4f p75=%.4f p90=%.4f max=%.4f | overlap med=%d | weight med=%d, weight/overlap med=%.3f' % (cls, len(a), a.min(), *np.percentile(a, [10, 25, 50, 75, 90]), a.max(), np.median(o), np.median(w), np.median(w / o)))
a = np.array([r[3] for r in rows if r[1]]); print('reference-adjacent edges: n=%d identity min=%.4f p10=%.4f med=%.4f' % (len(a), a.min(), np.percentile(a, 10), np.median(a)))
far = np.array([r[3] for r in rows if r[0] == 'same' and not r[1]]); dist = np.array([r[2] for r in rows if r[0] == 'same' and not r[1]])
print('same-strand non-adjacent edges: n=%d identity med=%.4f, position gap med=%d max=%d' % (len(far), np.median(far), np.median(dist), dist.max()))
for th in (0.98, 0.99, 0.995, 0.997, 0.998, 0.9985, 0.999):
    c = [r for r in rows if r[0] == 'cross']; s = [r for r in rows if r[1]]
    print('theta=%.4f: cross edges below theta %d/%d ; reference-adjacent edges below theta %d/%d' % (th, sum(r[3] < th for r in c), len(c), sum(r[3] < th for r in s), len(s)))
