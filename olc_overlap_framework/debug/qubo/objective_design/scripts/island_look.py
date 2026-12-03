import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common, objlib
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], 0.9)
res = json.load(open(sys.argv[4])); OFF = 1065221
R, keys, L = d.records, d.keys, d.L
D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
e2, dmix, share = objlib.estimate(D, M); eps = e2 / 2; delta = 3 * e2
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2); b1 = math.log(1 + delta / (2 * eps))
def bv(n, m): return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap)
for tag in ('unvoted', 'voted'):
    P = res[tag]['path']; off = 0
    print('==', tag, len(P), 'reads')
    tot_u = tot_v = 0
    for i, (u, v) in enumerate(zip(P, P[1:])):
        r = R[d.arcs[(u, v)]]; nm = r['nm']; pu = sum(b1 for _ in nm); pv = sum(bv(n, m) for n, m in nm)
        tu, tv = d.travel(u), d.travel(v)
        adv = L[u[:-1]] - r['o']
        flag = d.arc_true[(u, v)]
        tot_u += pu; tot_v += pv
        if len(nm) >= 4 or i < 4 or i >= len(P) - 5:
            print('  join %3d at contig %7d: ref-consistent=%s  u at %.1f kb dir %+d -> v at %.1f kb dir %+d | overlap %d, sites %d, penalty unvoted %.1f voted %.1f | (n,m): %s' % (
                i, off, flag, (abs(tu[1]) - OFF) / 1e3, tu[0], (abs(tv[1]) - OFF) / 1e3, tv[0], r['o'], len(nm), pu, pv, sorted(nm)[:14]))
        off += adv
    print('  total penalty along the path: unvoted rule %.1f, voted rule %.1f; sites %d' % (tot_u, tot_v, sum(len(R[d.arcs[e]]['nm']) for e in zip(P, P[1:]))))
