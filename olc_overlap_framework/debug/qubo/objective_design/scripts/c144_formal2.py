"""Formal objective on complex144 (read-only experiment).
W_uv = a*M_uv - sum_s b(s),  b(s) = min(ln(1 + delta / (2^(n-1) * eps^m)), ln(1/(2 eps)))
n = reads seen at site s, m = reads carrying the minority allele.  eps, delta estimated without the reference
(two-component Poisson mixture over per-edge difference rates).  F = sum W + beta * layout length."""
import sys, json, gzip, re, math
sys.path.insert(0, sys.argv[1])
import numpy as np, networkx as nx
from bidirected import BiProblem
from bi_pipeline import run_bi
C = sys.argv[2]; MODE = sys.argv[3] if len(sys.argv) > 3 else 'all'
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v for i, v in enumerate(R)}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = {v[:-1]: float(d['length']) for v, d in G.nodes(data=True)}
lines = gzip.open(C + '/overlaps.exact.paf.gz', 'rt').read().split('\n')
cg = re.compile(r'(\d+)([=XID])')
def paf(d, u, v):
    for off in (-1, 0):
        f = lines[int(d['paf_line']) + off].split('\t')
        if len(f) > 12 and {f[0], f[5]} == {u[:-1], v[:-1]} and int(f[9]) == d['matching_bases'] and int(f[10]) == d['block']: return f
def sites(f):
    """difference sites [(qpos, tpos, kind)] in forward coordinates of each read; 1-bp indels ignored."""
    qs, qe, sd, ts = int(f[2]), int(f[3]), f[4], int(f[7])
    c = [x for x in f if x.startswith('cg:Z:')][0][5:]
    tp, qo = ts, 0; out = []
    for n, op in cg.findall(c):
        n = int(n); qp = (qs + qo) if sd == '+' else (qe - 1 - qo)
        if op == 'X':
            for i in range(n): out.append(((qp + i) if sd == '+' else (qp - i), tp + i, 'X'))
        elif op in 'ID' and n >= 2: out.append((qp, tp, 'L'))
        if op in '=X': tp += n; qo += n
        elif op == 'I': qo += n
        else: tp += n
    return out
# one record per bidirected edge (paf line)
aln = {}
for u, v, d in G.edges(data=True):
    k = d['paf_line']
    if k in aln: continue
    f = paf(d, u, v)
    aln[k] = dict(q=f[0], t=f[5], qiv=(int(f[2]), int(f[3])), tiv=(int(f[7]), int(f[8])), sites=sites(f), M=int(f[9]))
# per-read view: partner -> (covered interval on me, {pos: kind})
view = {r: {} for r in L}
for k, a in aln.items():
    view[a['q']][a['t']] = (a['qiv'], {s[0]: s[2] for s in a['sites']})
    view[a['t']][a['q']] = (a['tiv'], {s[1]: s[2] for s in a['sites']})
TOL = 6
def vote(me, other, p, kind):
    """third reads aligned to `me` that cover position p: (agree with me, differ from me)"""
    ag, df = set(), set()
    for w, ((s, e), dd) in view[me].items():
        if w == other or not (s <= p < e): continue
        hit = (p in dd) if kind == 'X' else any(abs(x - p) <= TOL for x in dd)
        (df if hit else ag).add(w)
    return ag, df
for k, a in aln.items():
    a['nm'] = []
    for qp, tp, kind in a['sites']:
        agq, dfq = vote(a['q'], a['t'], qp, kind); agt, dft = vote(a['t'], a['q'], tp, kind)
        Sq = {a['q']} | agq | dft; St = {a['t']} | agt | dfq
        both = Sq & St; Sq -= both; St -= both
        a['nm'].append((len(Sq) + len(St), min(len(Sq), len(St))))
# reference-free parameter estimate: Poisson mixture on per-edge difference counts
D = np.array([len(a['sites']) for a in aln.values()], float); M = np.array([a['M'] for a in aln.values()], float)
lam = np.array([np.quantile(D / M, 0.25) + 1e-6, np.quantile(D / M, 0.9) + 1e-5]); pi = np.array([0.5, 0.5])
for it in range(200):
    logp = np.log(pi)[None, :] + D[:, None] * np.log(lam[None, :] * M[:, None]) - lam[None, :] * M[:, None]
    logp -= logp.max(1, keepdims=True); g = np.exp(logp); g /= g.sum(1, keepdims=True)
    pi = g.mean(0); lam = (g * D[:, None]).sum(0) / (g * M[:, None]).sum(0)
e2, delta = float(lam[0]), 3 * float(lam[0]); eps = e2 / 2
print('edges %d | per-edge difference rate: q25 %.2e median %.2e q75 %.2e q90 %.2e' % (len(D), *np.quantile(D / M, [.25, .5, .75, .9])))
print('mixture (no reference): same-locus rate 2eps = %.3e, other component = %.3e, delta = %.3e, share of low component = %.2f' % (e2, lam[1], delta, pi[0]))
# check against truth (diagnostic only)
same = []
for k, a in aln.items():
    for u, v, d in G.edges(data=True):
        if d['paf_line'] == k: same.append((u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]])); break
same = np.array(same)
print('diagnostic: pooled rate same-orientation edges %.3e (n=%d), cross edges %.3e (n=%d)' % (D[same].sum() / M[same].sum(), same.sum(), D[~same].sum() / M[~same].sum(), (~same).sum()))
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2)
def b_site(n, m, voted=True):
    if not voted: n, m = 2, 1
    return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap)
print('a = %.3e per matched base; b(n=2,m=1) = %.3f; b(3,1) = %.3f; b(4,1) = %.3f; b(6,1) = %.3f; b(4,2) = %.3f; cap = %.3f; k = b1/a = %.0f (zero point at difference rate %.2e)' % (
    a_, b_site(2, 1), b_site(3, 1), b_site(4, 1), b_site(6, 1), b_site(4, 2), cap, b_site(2, 1) / a_, a_ / b_site(2, 1)))
from collections import Counter
print('site classes (n, m):', sorted(Counter(x for a in aln.values() for x in a['nm']).items()))
def lab(v): return '%d%s' % (pos[v[:-1]], '' if v[-1] == rori[v[:-1]] else "'")
node = lambda p, rev=False: flip(byp[p]) if rev else byp[p]
def seg(a, b, rev=False): return [node(p, True) for p in range(b, a - 1, -1)] if rev else [node(p) for p in range(a, b + 1)]
cands = {'reference': seg(0, 143), 'flip A (0-48)': seg(0, 48, True) + seg(49, 143), 'flip A2 (0-49)': seg(0, 49, True) + seg(50, 143),
         'flip B (18-27)': seg(0, 17) + seg(18, 27, True) + seg(28, 143), 'flip C (22-24)': seg(0, 21) + seg(22, 24, True) + seg(25, 143)}
def allpairs(P, W, tol=400):
    idx = {v: i for i, v in enumerate(P)}; start = [0.0]
    for u, v in zip(P, P[1:]): start.append(start[-1] + L[u[:-1]] - G[u][v]['overlap_span'])
    tot = 0.0; far = 0
    for u, v, d in G.edges(data=True):
        if u in idx and v in idx and idx[u] < idx[v] and abs((start[idx[v]] - start[idx[u]]) - (L[u[:-1]] - d['overlap_span'])) <= tol:
            tot += W[(u, v)] - CEN * d['overlap_span']; far += idx[v] > idx[u] + 1
    return tot + CEN * sum(L[v[:-1]] for v in P), far, start[-1] + L[P[-1][:-1]]
for voted in (False, True):
    Wk = {k: a_ * a['M'] - sum(b_site(n, m, voted) for n, m in a['nm']) for k, a in aln.items()}
    W = {(u, v): Wk[d['paf_line']] for u, v, d in G.edges(data=True)}
    beta = float(np.median([W[(u, v)] / d['overlap_span'] for u, v, d in G.edges(data=True)])) * 0.95
    print('\n=== %s weights: beta = median W/o = %.3e per base; edges with W<0: %d of %d' % ('voted' if voted else 'unvoted', beta, sum(1 for k in Wk if Wk[k] < 0), len(Wk)))
    w = {(u, v): W[(u, v)] - beta * d['overlap_span'] for u, v, d in G.edges(data=True)}
    BP = BiProblem.from_digraph(G, w, {r: beta * L[r] for r in L})
    CEN = beta
    ref_adj, _ = BP.value(R); ref_all, _, ref_len = allpairs(cands['reference'], W)
    mu = float(np.median([sum(b_site(n, m, voted) for n, m in aln[d['paf_line']]['nm']) / d['overlap_span'] for u, v, d in G.edges(data=True)]))
    print('  mu = median penalty per overlapped base = %.3e ; rho = a - mu = %.3e ; beta = %.3e ; dropping a 20 kb read costs %.1f, i.e. %.1f undecided differences' % (mu, a_ - mu, beta, beta * 20000, beta * 20000 / b_site(2, 1)))
    for n, P in cands.items():
        va, _ = BP.value(P); vp, far, ln = allpairs(P, W)
        print('  %-16s adjacent-only F - ref = %+8.3f | centred all-pairs F - ref = %+8.3f (non-adjacent pairs %d, length %d)' % (n, va - ref_adj, vp - ref_all, far, ln))
    if MODE == 'eval': continue
    r = run_bi(BP, 'cpsat', 300); P = r['path']
    cross = sum((u[-1] == rori[u[:-1]]) != (v[-1] == rori[v[:-1]]) for u, v in zip(P, P[1:]))
    adj = sum(1 for u, v in zip(P, P[1:]) if (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]]) and (pos[v[:-1]] - pos[u[:-1]]) * (1 if u[-1] == rori[u[:-1]] else -1) == 1)
    _, _, ln = allpairs(P, W)
    print('  solved (adjacent-only): reads=%d ref_adjacent=%d cross=%d length=%d proven=%s F-ref=%+.3f' % (len(P), adj, cross, ln, r['status'].get('optimal'), r['value'] - ref_adj))
    segs = []; cur = [P[0]]
    for u, v in zip(P, P[1:]):
        if (u[-1] == rori[u[:-1]]) == (v[-1] == rori[v[:-1]]) and abs(pos[v[:-1]] - pos[u[:-1]]) == 1: cur.append(v)
        else: segs.append(cur); cur = [v]
    segs.append(cur); print('   segments:', ' | '.join('%s..%s' % (lab(s[0]), lab(s[-1])) if len(s) > 1 else lab(s[0]) for s in segs), flush=True)
