import sys, os, json, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common, objlib
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.9, minq=int(sys.argv[6]) if len(sys.argv) > 6 else 0)
print('reads with a reference position: %d of %d' % (len(d.truth), len(d.L)))
R, keys, L = d.records, d.keys, d.L
# 1. site kinds on true / wrong edges
c = collections.Counter()
for k in keys:
    for (qp, tp, kind), (n, m) in zip(R[k]['sites'], R[k]['nm']):
        c[(kind, 'm=1' if m == 1 else 'm=2' if m == 2 else 'm>=3', 'true' if d.ktrue[k] else 'wrong')] += 1
print('sites by kind:'); [print('   ', kk, vv) for kk, vv in sorted(c.items())]
n1t = sum(R[k]['n1'] for k in keys if d.ktrue[k]); Mt = sum(R[k]['M'] for k in keys if d.ktrue[k])
print('true edges: 1-bp indels per base %.2e, substitutions %.2e, long indels %.2e' % (n1t / Mt, sum(1 for k in keys if d.ktrue[k] for s in R[k]['sites'] if s[2] == 'X') / Mt, sum(1 for k in keys if d.ktrue[k] for s in R[k]['sites'] if s[2] == 'L') / Mt))
# 2. islands of reference-consistent arcs
V = sorted([v for v in d.nodes if d.travel(v) is not None and d.travel(v)[0] == 1], key=lambda v: (d.travel(v)[2], d.travel(v)[1]))
pos = {v: d.travel(v)[1] for v in V}
reach = -1e18; islands = []; cur = None
ends = {v: pos[v] + L[v[:-1]] for v in V}
far = {}
for (u, v), k in d.arcs.items():
    if d.arc_true[(u, v)] and u in pos and v in pos: far[u] = max(far.get(u, pos[u]), pos[v])
for v in V:
    if pos[v] > reach:
        if cur: islands.append(cur)
        cur = [pos[v], ends[v], 0]
    cur[1] = max(cur[1], ends[v]); cur[2] += 1; reach = max(reach, far.get(v, pos[v]))
islands.append(cur)
print('islands of reads linked by reference-consistent arcs (start, end, reads):', [(round(a), round(b), n) for a, b, n in islands if n > 5], '| small islands:', sum(1 for i in islands if i[2] <= 5))
json.dump(dict(islands=islands), open(sys.argv[5], 'w'))
# 3. vertex-level: is the best-scoring out-arc a reference-consistent one?
D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
e2, dmix, share = objlib.estimate(D, M); eps = e2 / 2
def weights(delta, mode, gamma):
    a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2); b1 = min(math.log(1 + delta / (2 * eps)), cap)
    def b(n, m, kind):
        if mode == 'none' or (mode == 'xonly' and kind == 'L'): return b1
        if mode == 'xdrop' and kind == 'L': return 0.0
        return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap)
    Wk = {k: a_ * R[k]['M'] - sum(b(n, m, s[2]) for s, (n, m) in zip(R[k]['sites'], R[k]['nm'])) for k in keys}
    beta = float(np.median([Wk[k] / R[k]['o'] for k in keys])) * (1 - gamma)
    return a_, b1, beta, {k: Wk[k] - beta * R[k]['o'] for k in keys}
def auc(x, y):
    ys = np.sort(y); lo = np.searchsorted(ys, x, side='left'); hi = np.searchsorted(ys, x, side='right')
    return (lo.sum() + 0.5 * (hi - lo).sum()) / (len(x) * len(y))
tr = np.array([bool(d.ktrue[k]) for k in keys]); known = np.array([R[k]['q'] in d.truth and R[k]['t'] in d.truth for k in keys])
def report(name, Sk):
    Sv = np.array([Sk[k] for k in keys]); ok = tot = mixed = okm = 0
    for u, lst in d.out_adj.items():
        if d.travel(u) is None: continue
        lst = [(v, k) for v, k in lst if d.travel(v) is not None]
        if not lst: continue
        best = max(lst, key=lambda t: Sk[t[1]]); tot += 1; good = d.arc_true[(u, best[0])]; ok += good
        if any(d.arc_true[(u, v)] for v, k in lst) and any(not d.arc_true[(u, v)] for v, k in lst): mixed += 1; okm += good
    print('  %-34s AUC %.3f | best out-arc is reference-consistent: %d of %d read ends (%.1f%%); among ends that have both kinds: %d of %d (%.1f%%)' % (
        name, auc(Sv[tr], Sv[known & ~tr]), ok, tot, 100 * ok / tot, okm, mixed, 100 * okm / max(mixed, 1)))
print('2eps = %.3e ; delta(mixture) = %.3e ; delta(3x) = %.3e' % (e2, dmix, 3 * e2))
report('overlap length', {k: R[k]['o'] for k in keys})
report('M - 49*(all differences)', {k: R[k]['M'] - 49 * (len(R[k]['sites']) + R[k]['n1']) for k in keys})
report('identity (all differences)', {k: 1 - (len(R[k]['sites']) + R[k]['n1']) / R[k]['M'] for k in keys})
for dn, delta in (('3x', 3 * e2),):
    for mode in ('none', 'unif', 'xonly'):
        for gamma in (0.05,):
            a_, b1, beta, Sk = weights(delta, mode, gamma)
            report('S delta=%s vote=%s gamma=%.2f (k=%.0f)' % (dn, mode, gamma, b1 / a_), Sk)
