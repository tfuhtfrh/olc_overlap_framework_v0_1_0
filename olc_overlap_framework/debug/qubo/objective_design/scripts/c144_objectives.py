"""Read-only experiment: re-score complex144's full oriented graph with reference-free variants and
see which optimum (free endpoints, reads may be skipped) follows the reference order.
usage: python c144_objectives.py <bidirected prototype dir> <complex144 dir> <variant> [variant ...]"""
import sys, json, gzip, re, time
sys.path.insert(0, sys.argv[1])
import networkx as nx
from bidirected import BiProblem
from bi_pipeline import run_bi
D = sys.argv[2]
G = nx.read_graphml(D + '/graph_full_oriented.graphml')
R = json.load(open(D + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}
L = {v[:-1]: float(d['length']) for v, d in G.nodes(data=True)}
lines = gzip.open(D + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def paf_stats(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']:
            c = [x for x in f if x.startswith('cg:Z:')][0][5:]
            st = dict(X=0, I=0, D=0, ev=0, hp=0)
            for n, op in cg.findall(c):
                n = int(n)
                if op != '=': st[op] += n; st['ev'] += 1
            return st
    raise ValueError('paf line mismatch for %s %s' % (u, v))
for u, v, d in G.edges(data=True): d.update(paf_stats(d, u, v))

def classify(P):
    cross = jump = back = adj = 0
    for u, v in zip(P, P[1:]):
        a, b = u[:-1], v[:-1]; su, sv = u[-1] == rori[a], v[-1] == rori[b]
        if su != sv: cross += 1; continue
        step = (pos[b] - pos[a]) * (1 if su else -1)
        if step == 1: adj += 1
        elif step <= 0: back += 1
        elif step > 3: jump += 1
    return dict(reads=len(P), ref_adjacent=adj, cross=cross, long_jump=jump, backward=back)

def variant(name):
    c = {r: 0.0 for r in L}
    k, _, arg = name.partition('=')
    if k == 'base': w = {(u, v): float(d['weight']) for u, v, d in G.edges(data=True)}
    elif k == 'theta':                      # B * (identity - theta), scaled like the original (x50)
        th = float(arg); w = {(u, v): 50.0 * (d['matching_bases'] - th * d['block']) for u, v, d in G.edges(data=True)}
    elif k == 'span':                       # weight + beta * layout span  =  beta*len(read) + (weight - beta*overlap)
        b = float(arg); w = {(u, v): d['weight'] - b * d['overlap_span'] for u, v, d in G.edges(data=True)}; c = {r: b * L[r] for r in L}
    elif k == 'sub':                        # matches minus k * substitutions (indels ignored)
        kk = float(arg); w = {(u, v): d['matching_bases'] - kk * d['X'] for u, v, d in G.edges(data=True)}
    elif k == 'subspan':                    # sub=K plus span reward beta:  arg = K,beta
        kk, b = map(float, arg.split(',')); w = {(u, v): d['matching_bases'] - kk * d['X'] - b * d['overlap_span'] for u, v, d in G.edges(data=True)}; c = {r: b * L[r] for r in L}
    elif k == 'ext':                        # pure span: maximise layout length only
        w = {(u, v): -float(d['overlap_span']) for u, v, d in G.edges(data=True)}; c = dict(L)
    else: raise ValueError(name)
    return w, c

if sys.argv[3] == 'stats':
    import numpy as np
    seen = set(); rows = []
    flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
    for u, v, d in G.edges(data=True):
        key = min((u, v), (flip(v), flip(u)))
        if key in seen: continue
        seen.add(key); a, b = u[:-1], v[:-1]; su, sv = u[-1] == rori[a], v[-1] == rori[b]
        cls = 'cross' if su != sv else ('adjacent' if abs(pos[a] - pos[b]) == 1 else ('near' if abs(pos[a] - pos[b]) <= 3 else 'far-same'))
        rows.append((cls, d['X'] / d['block'] * 1e4, (d['I'] + d['D']) / d['block'] * 1e4, d['X'], d['block']))
    for cls in ('adjacent', 'near', 'far-same', 'cross'):
        x = np.array([r[1] for r in rows if r[0] == cls]); i = np.array([r[2] for r in rows if r[0] == cls])
        if len(x) == 0: continue
        print('%-9s n=%3d  substitutions per 10kb: min=%.1f p10=%.1f med=%.1f p90=%.1f max=%.1f | indel bases per 10kb: p10=%.1f med=%.1f p90=%.1f' % (
            cls, len(x), x.min(), np.percentile(x, 10), np.median(x), np.percentile(x, 90), x.max(), np.percentile(i, 10), np.median(i), np.percentile(i, 90)))
    for t in (1, 2, 3, 5, 8):
        print('substitutions per 10kb > %d: adjacent %d/%d, near %d/%d, far-same %d/%d, cross %d/%d' % ((t,) + sum(((sum(r[1] > t for r in rows if r[0] == c), sum(r[0] == c for r in rows)) for c in ('adjacent', 'near', 'far-same', 'cross')), ())))
    sys.exit()

for name in sys.argv[3:]:
    w, c = variant(name)
    BP = BiProblem.from_digraph(G, w, c)
    t0 = time.time(); r = run_bi(BP, 'cpsat', 240)
    P = r['path']; refv, why = BP.value(R)
    out = dict(variant=name, optimum=round(r['value'], 1), proven=r['status'].get('optimal'), reference_value=round(refv, 1), gap_opt_minus_ref=round(r['value'] - refv, 1),
               seconds=round(time.time() - t0, 1), check=r.get('check'), **classify(P))
    span = sum(L[v[:-1]] for v in P) - sum(G[u][v]['overlap_span'] for u, v in zip(P, P[1:])); out['span'] = int(span)
    print(json.dumps(out), flush=True)
    json.dump(dict(out, path=P), open('%s/c144_obj_%s.json' % (sys.argv[1] + '/../results', name.replace('=', '_').replace(',', '_')), 'w'))
