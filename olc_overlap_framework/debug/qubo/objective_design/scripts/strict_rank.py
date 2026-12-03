"""Edge ranking with a strict definition of wrong edges: different contig, opposite direction, or position offset >= FAR.
Near misses (offset between the tolerance and FAR) are left out.  usage: strict_rank.py graph.json aln.pkl truth.paf RELY MINQ FAR"""
import sys, os, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common, objlib
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), minq=int(sys.argv[5]), nproc=2)
FAR = float(sys.argv[6]); R, keys, L = d.records, d.keys, d.L
cls = {}
for (u, v), k in d.arcs.items():
    a, b = d.travel(u), d.travel(v)
    if a is None or b is None: cls[(u, v)] = 'U'
    elif d.arc_true[(u, v)]: cls[(u, v)] = 'T'
    elif a[2] != b[2] or a[0] != b[0]: cls[(u, v)] = 'W'
    else:
        off = abs((b[1] - a[1]) - (L[u[:-1]] - R[k]['o'])); cls[(u, v)] = 'W' if off >= FAR else 'U'
c = collections.Counter(cls.values()); print('arcs: consistent %d, clearly wrong %d, left out (unplaced or near miss) %d' % (c['T'], c['W'], c['U']))
D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
e2, dmix, share = objlib.estimate(D, M); e2 = max(e2, 1.0 / M.sum()); eps = e2 / 2; delta = 3 * e2
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2); b1 = min(math.log(1 + delta / (2 * eps)), cap)
def S(voted):
    def b(n, m): return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap) if voted else b1
    Wk = {k: a_ * R[k]['M'] - sum(b(n, m) for n, m in R[k]['nm']) for k in keys}
    beta = float(np.median([Wk[k] / R[k]['o'] for k in keys])) * 0.95
    return {k: Wk[k] - beta * R[k]['o'] for k in keys}
def auc(x, y):
    ys = np.sort(y); lo = np.searchsorted(ys, x, side='left'); hi = np.searchsorted(ys, x, side='right')
    return (lo.sum() + 0.5 * (hi - lo).sum()) / (len(x) * len(y))
def report(name, Sk):
    ok = mixed = 0
    for u, lst in d.out_adj.items():
        lst = [(v, k) for v, k in lst if cls[(u, v)] in 'TW']
        if not lst or len({cls[(u, v)] for v, k in lst}) < 2: continue
        bst = max(lst, key=lambda t: Sk[t[1]]); mixed += 1; ok += cls[(u, bst[0])] == 'T'
    seen = {}
    for uv, k in d.arcs.items(): seen[k] = cls[uv]
    t = np.array([Sk[k] for k, x in seen.items() if x == 'T']); w = np.array([Sk[k] for k, x in seen.items() if x == 'W'])
    print('  %-28s AUC %.3f | read ends with both a consistent and a clearly wrong arc: best arc is consistent at %d of %d (%.1f%%)' % (name, auc(t, w), ok, mixed, 100.0 * ok / max(mixed, 1)))
print('2eps %.3e, delta %.3e, k %.0f' % (e2, delta, b1 / a_))
report('overlap length', {k: R[k]['o'] for k in keys})
report('M - 49*(all differences)', {k: R[k]['M'] - 49 * (len(R[k]['sites']) + R[k]['n1']) for k in keys})
report('identity (all differences)', {k: 1 - (len(R[k]['sites']) + R[k]['n1']) / R[k]['M'] for k in keys})
report('new score, unvoted', S(False)); report('new score, voted', S(True))
