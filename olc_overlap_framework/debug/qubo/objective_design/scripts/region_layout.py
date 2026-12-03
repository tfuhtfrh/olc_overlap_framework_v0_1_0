import sys, os, json, math, collections, bisect, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common, objlib
flip = common.flip
d = common.load(sys.argv[1], sys.argv[2], sys.argv[3], 0.9)
R7 = sys.argv[4]; TL = int(sys.argv[5])
R, keys, L = d.records, d.keys, d.L
OFF = 1065221      # complex144 position 0 in region coordinates
D = np.array([len(R[k]['sites']) for k in keys], float); M = np.array([R[k]['M'] for k in keys], float)
e2, dmix, share = objlib.estimate(D, M); eps = e2 / 2; delta = 3 * e2; GAMMA = 0.05
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2); b1 = math.log(1 + delta / (2 * eps))
def weights(voted):
    def b(n, m): return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap) if voted else b1
    Wk = {k: a_ * R[k]['M'] - sum(b(n, m) for n, m in R[k]['nm']) for k in keys}
    beta = float(np.median([Wk[k] / R[k]['o'] for k in keys])) * (1 - GAMMA)
    return beta, {k: Wk[k] - beta * R[k]['o'] for k in keys}
print('2eps %.3e delta %.3e a %.3e b1 %.3f cap %.3f k %.0f' % (e2, delta, a_, b1, cap, b1 / a_))
V = sorted([v for v in d.nodes if d.travel(v) is not None and d.travel(v)[0] == 1], key=lambda v: d.travel(v)[1])
pos = {v: d.travel(v)[1] for v in V}; end = {v: pos[v] + L[v[:-1]] for v in V}
W = {False: weights(False), True: weights(True)}
# ---- (a) evidence at junction A: reads that span from the last copy differences to beyond the repeat end
lo, hi = OFF + 591000, OFF + 612500
span = [v for v in V if pos[v] <= lo and end[v] >= hi]
print('\n(a) junction A, right copy: reads covering both the copy differences (complex144 591.0 kb) and sequence beyond the repeat end (612.5 kb): %d' % len(span))
near = [v for v in V if pos[v] <= OFF + 611000 and end[v] >= OFF + 612500]
print('    reads crossing the repeat end at all: %d' % len(near))
def cross_stats(vs, label):
    for voted in (False, True):
        beta, Sk = W[voted]; t, w = [], []
        for v in vs:
            for u, k in d.in_adj[v] + [(x, k) for x, k in d.out_adj[v]]:
                if d.travel(u) is None: continue
                uv = (u, v) if (u, v) in d.arcs else (v, u)
                tu = d.travel(u)
                if d.arc_true[uv]: t.append(Sk[k])
                elif tu[0] == -1 and abs(tu[1]) < OFF + 60000 and abs(tu[1]) > OFF - 40000: w.append((Sk[k], len(R[k]['sites']), R[k]['o'], sum(1 for n, m in R[k]['nm'] if m >= 3)))
        if w:
            ws = np.array([x[0] for x in w])
            print('    %s, %s: arcs to true neighbours %d (median S %.1f, S<0: %.0f%%) | arcs to reads of the left copy in reverse %d (median S %.1f, S<0: %.0f%%; median differences %d over %d bp, of which seen by >=3 reads on both sides: %d)' % (
                label, 'voted' if voted else 'unvoted', len(t), np.median(t), 100 * np.mean(np.array(t) < 0), len(w), np.median(ws), 100 * np.mean(ws < 0), np.median([x[1] for x in w]), np.median([x[2] for x in w]), np.median([x[3] for x in w])))
        else: print('    %s: no arcs to the left copy' % label)
cross_stats(span, 'spanning reads'); cross_stats([v for v in near if v not in set(span)], 'non-spanning reads at the repeat end')
# ---- (b) per island: best reference-consistent layout and the best layout with one reversed segment
isl = [i for i in json.load(open(os.path.dirname(sys.argv[2]) + '/islands.json'))['islands'] if i[2] > 5]
def island_dp(Vi, beta, Sk):
    inset = set(Vi); Pre = {}; prev = {}
    for v in Vi:
        b, p = 0.0, None
        for u, k in d.in_adj[v]:
            if u in Pre and d.arc_true[(u, v)] and Pre[u] + Sk[k] > b: b, p = Pre[u] + Sk[k], u
        Pre[v] = b + beta * L[v[:-1]]; prev[v] = p
    Suf = {}
    for v in reversed(Vi):
        b = 0.0
        for w, k in d.out_adj[v]:
            if w in inset and w in Suf and d.arc_true[(v, w)] and Suf[w] + Sk[k] > b: b = Suf[w] + Sk[k]
        Suf[v] = b + beta * L[v[:-1]]
    e = max(Pre, key=Pre.get); P = [e]
    while prev[P[-1]] is not None: P.append(prev[P[-1]])
    return Pre, Suf, P[::-1]
for (s0, e0, n0) in isl:
    Vi = [v for v in V if s0 - 1 <= pos[v] and end[v] <= e0 + 1]
    for voted in (False, True):
        beta, Sk = W[voted]; Pre, Suf, P = island_dp(Vi, beta, Sk); n = len(P); Ft = Pre[P[-1]]
        cum = [beta * L[P[0][:-1]]]
        for u, v in zip(P, P[1:]): cum.append(cum[-1] + beta * L[v[:-1]] + Sk[d.arcs[(u, v)]])
        inset = set(Vi); A = {}; B = {}
        for j in range(n):
            lst = sorted((pos[u], Pre[u] + Sk[k], u) for u, k in d.in_adj[flip(P[j])] if u in inset)
            if lst:
                best = -1e18; pm = []
                for p_, val, u in lst: best = max(best, val); pm.append(best)
                A[j] = ([x[0] for x in lst], pm)
        for i in range(n):
            lst = sorted((pos[u], Sk[k] + Suf[u], u) for u, k in d.out_adj[flip(P[i])] if u in inset)
            if lst:
                best = -1e18; sm = [0.0] * len(lst)
                for t in range(len(lst) - 1, -1, -1): best = max(best, lst[t][1]); sm[t] = best
                B[i] = ([x[0] for x in lst], sm)
        bestalt = None
        for i in B:
            for j in A:
                if j <= i: continue
                ia = bisect.bisect_left(A[j][0], pos[P[i]]) - 1
                ib = bisect.bisect_right(B[i][0], pos[P[j]])
                if ia < 0 or ib >= len(B[i][0]): continue
                sc = A[j][1][ia] + (cum[j] - cum[i] + beta * L[P[i][:-1]]) + B[i][1][ib]
                if bestalt is None or sc > bestalt[0]: bestalt = (sc, i, j)
        msg = 'none possible' if bestalt is None else 'F - F(reference) = %+.1f (reversed segment complex144 %.0f-%.0f kb, %d reads)' % (bestalt[0] - Ft, (pos[P[bestalt[1]]] - OFF) / 1e3, (end[P[bestalt[2]]] - OFF) / 1e3, bestalt[2] - bestalt[1] + 1)
        print('(b) island complex144 %.0f-%.0f kb (%d reads), %s: reference-consistent layout uses %d reads, F = %.0f (one read is worth about %.0f); best layout with one reversed segment: %s' % (
            (s0 - OFF) / 1e3, (e0 - OFF) / 1e3, n0, 'voted' if voted else 'unvoted', n, Ft, beta * 17241, msg), flush=True)
# ---- (c) reference-free solve on the palindrome island
sys.path.insert(0, R7)
import networkx as nx
from bidirected import BiProblem
from bi_pipeline import run_bi
s0, e0, n0 = isl[1]
reads = {v[:-1] for v in V if s0 - 1 <= pos[v] and end[v] <= e0 + 1}
sub = {uv: k for uv, k in d.arcs.items() if uv[0][:-1] in reads and uv[1][:-1] in reads}
print('\n(c) palindrome island: %d reads, %d arcs (%d reference-consistent)' % (len(reads), len(sub), sum(1 for uv in sub if d.arc_true[uv])))
for voted in (False, True):
    beta, Sk = W[voted]; sc = 1000.0 / (beta * 17241)
    G = nx.DiGraph(); G.add_nodes_from([r + s for r in reads for s in '+-']); G.add_edges_from(sub)
    BP = BiProblem.from_digraph(G, {uv: Sk[k] * sc for uv, k in sub.items()}, {r: beta * L[r] * sc for r in reads})
    t1 = time.time(); r = run_bi(BP, 'cpsat', TL, sigma={}, use_reach=False); el = time.time() - t1; P = r['path']
    if P is None: print('    %s: CP-SAT found no layout in %.0fs' % ('voted' if voted else 'unvoted', el)); continue
    ok = sum(1 for u, v in zip(P, P[1:]) if d.arc_true[(u, v)])
    st = 0.0
    for u, v in zip(P, P[1:]): st += L[u[:-1]] - R[d.arcs[(u, v)]]['o']
    Vi = [v for v in V if v[:-1] in reads]; Pre, Suf, Pt = island_dp(Vi, beta, Sk)
    print('    %s: CP-SAT %.0fs proven=%s: %d reads, joins consistent with reference %d of %d, length %.0f (island %.0f), F - F(reference-consistent) = %+.1f' % (
        'voted' if voted else 'unvoted', el, r['status'].get('optimal'), len(P), ok, len(P) - 1, st + L[P[-1][:-1]], e0 - s0, r['value'] / sc - Pre[Pt[-1]]), flush=True)
    bad = [(round((abs(d.travel(u)[1]) - OFF) / 1e3), d.travel(u)[0], round((abs(d.travel(v)[1]) - OFF) / 1e3), d.travel(v)[0]) for u, v in zip(P, P[1:]) if not d.arc_true[(u, v)]]
    print('      joins not consistent with the reference (complex144 kb, direction):', bad[:12])
