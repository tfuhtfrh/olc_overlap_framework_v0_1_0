"""Test the proposed objective on a read overlap graph, against a reference when there is one.
usage: eval_generic.py graph.json aln.pkl reads_to_ref.paf|none out.json [nproc] [solve time limit, 0 = no solve] [bidirected prototype dir] [rely]"""
import sys, os, json, pickle, math, time, collections, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import objlib
gj, alnp, tpaf, outp = sys.argv[1:5]; NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 4
SOLVE_TL = int(sys.argv[6]) if len(sys.argv) > 6 else 0; R7 = sys.argv[7] if len(sys.argv) > 7 else None; RELY = float(sys.argv[8]) if len(sys.argv) > 8 else 0.9
t0 = time.time()
g = json.load(open(gj)); nodes = g['nodes']; flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
L = {v[:-1]: float(n) for v, n in nodes.items()}
records = pickle.load(open(alnp, 'rb'))
for r in records.values(): r['o'] = max(r['qiv'][1] - r['qiv'][0], r['tiv'][1] - r['tiv'][0])
arcs = {}
for a in g['arcs']:
    u, v = a[0], a[1]; k = min((u, v), (flip(v), flip(u)))
    if k in records: arcs[(u, v)] = k
print('reads %d, arcs %d (of %d in the graph; %d bidirected edges aligned)' % (len(L), len(arcs), len(g['arcs']), len(records)), flush=True)
# ---- votes (parallel)
view = {}
for k, a in records.items():
    view.setdefault(a['q'], []).append((a['t'], a['qiv'][0], a['qiv'][1], {s[0] for s in a['sites'] if s[2] == 'X'}, sorted(s[0] for s in a['sites'])))
    view.setdefault(a['t'], []).append((a['q'], a['tiv'][0], a['tiv'][1], {s[1] for s in a['sites'] if s[2] == 'X'}, sorted(s[1] for s in a['sites'])))
import bisect
def vote(me, other, p, kind):
    ag, df = set(), set()
    for w, s, e, xs, allp in view[me]:
        if w == other or not (s <= p < e): continue
        if kind == 'X': hit = p in xs
        else:
            i = bisect.bisect_left(allp, p - objlib.TOL); hit = i < len(allp) and allp[i] <= p + objlib.TOL
        (df if hit else ag).add(w)
    return ag, df
def vote_chunk(keys):
    out = {}
    for k in keys:
        a = records[k]; nm = []
        for qp, tp, kind in a['sites']:
            agq, dfq = vote(a['q'], a['t'], qp, kind); agt, dft = vote(a['t'], a['q'], tp, kind)
            Sq = {a['q']} | agq | dft; St = {a['t']} | agt | dfq
            both = Sq & St; Sq -= both; St -= both
            nm.append((len(Sq) + len(St), min(len(Sq), len(St))))
        out[k] = nm
    return out
keys = list(records)
with mp.Pool(NPROC) as pool:
    for res in pool.imap_unordered(vote_chunk, [keys[i:i + 500] for i in range(0, len(keys), 500)]):
        for k, nm in res.items(): records[k]['nm'] = nm
print('votes done %.0fs' % (time.time() - t0), flush=True)
# ---- truth
best = {}
for l in (open(tpaf) if tpaf != 'none' else []):
    f = l.split('\t'); ql, qs, qe, ts, te = int(f[1]), int(f[2]), int(f[3]), int(f[7]), int(f[8])
    if f[0] not in best or qe - qs > best[f[0]][0]:
        st = ts - qs if f[4] == '+' else ts - (ql - qe); en = te + (ql - qe) if f[4] == '+' else te + qs
        best[f[0]] = (qe - qs, ql, st, en, 1 if f[4] == '+' else -1, f[5])
truth = {r: b for r, b in best.items() if b[0] >= RELY * b[1] and r in L}
HAVE_T = len(truth) > 0
print('reads with a reliable reference position: %d of %d' % (len(truth), len(L)))
def travel(v):
    b = truth.get(v[:-1])
    if b is None: return None
    d = b[4] * (1 if v[-1] == '+' else -1)
    return d, (b[2] if d == 1 else -b[3]), b[5]
TOLP = 1000
def consistent(u, v, o):
    a, b = travel(u), travel(v)
    if a is None or b is None or a[0] != b[0] or a[2] != b[2]: return False
    adv = L[u[:-1]] - o
    return abs((b[1] - a[1]) - adv) <= TOLP + 0.05 * adv
arc_true = {uv: consistent(uv[0], uv[1], records[k]['o']) for uv, k in arcs.items()}
ktrue = {}
for uv, k in arcs.items(): ktrue[k] = arc_true[uv]
keys = [k for k in keys if k in ktrue]
nt = sum(ktrue[k] for k in keys)
if HAVE_T:
    both = sum(1 for k in keys if records[k]['q'] in truth and records[k]['t'] in truth)
    print('bidirected edges consistent with the reference: %d of %d (%.1f%%); edges with both reads placed: %d' % (nt, len(keys), 100 * nt / len(keys), both))
# ---- parameters (no reference)
D = np.array([len(records[k]['sites']) for k in keys], float); M = np.array([records[k]['M'] for k in keys], float)
print(objlib.poisson_mix_summary(D, M))
e2, dmix, share = objlib.estimate(D, M); floor = 1.0 / M.sum(); e2 = max(e2, floor); delta = 3 * e2; eps = e2 / 2
print('mixture: 2eps = %.3e (upper component would give delta = %.3e, share of low component %.2f); using delta = 3 x 2eps = %.3e' % (e2, dmix, share, delta))
tr = np.array([bool(ktrue[k]) for k in keys])
known = np.array([records[k]['q'] in truth and records[k]['t'] in truth for k in keys]) if HAVE_T else tr
if HAVE_T: print('diagnostic (uses reference): pooled difference rate of true edges %.3e, of wrong edges %.3e' % (D[tr].sum() / M[tr].sum(), D[known & ~tr].sum() / max(M[known & ~tr].sum(), 1)))
a_ = math.log((1 - e2) / (1 - e2 - delta)); cap = math.log(1 / e2)
def b_unif(n, m): return min(math.log(1 + delta / ((n - 1) * math.comb(n, m) * eps ** m)), cap)
def b_none(n, m): return min(math.log(1 + delta / (2 * eps)), cap)
print('a = %.3e, b1 = %.3f, cap = %.3f, k = %.0f (zero point at difference rate %.2e)' % (a_, b_none(2, 1), cap, b_none(2, 1) / a_, a_ / b_none(2, 1)))
cls = collections.Counter()
for k in keys:
    for n, m in records[k]['nm']: cls[('m=1' if m == 1 else 'm=2' if m == 2 else 'm>=3', 'n<=3' if n <= 3 else 'n 4-9' if n < 10 else 'n>=10', ('true' if ktrue[k] else 'wrong') if HAVE_T else '-')] += 1
print('difference sites by (minority reads, reads seen, edge):'); [print('   ', kk, vv) for kk, vv in sorted(cls.items())]
res = dict(e2=e2, delta=delta, a=a_, variants={})
GAMMA = 0.05
def build(bfun):
    Wk = {k: a_ * records[k]['M'] - sum(bfun(n, m) for n, m in records[k]['nm']) for k in keys}
    beta = float(np.median([Wk[k] / records[k]['o'] for k in keys])) * (1 - GAMMA)
    Sk = {k: Wk[k] - beta * records[k]['o'] for k in keys}
    return beta, Sk
out_adj = collections.defaultdict(list); in_adj = collections.defaultdict(list)
for (u, v), k in arcs.items(): out_adj[u].append((v, k)); in_adj[v].append((u, k))
def true_dp(beta, Sk):
    V = [v for v in nodes if travel(v) is not None and travel(v)[0] == 1]
    V.sort(key=lambda v: (travel(v)[2], travel(v)[1])); best = {}; prev = {}
    for v in V:
        b, p = 0.0, None
        for u, k in in_adj[v]:
            if arc_true[(u, v)] and u in best and best[u] + Sk[k] > b: b, p = best[u] + Sk[k], u
        best[v] = b + beta * L[v[:-1]]; prev[v] = p
    end = max(best, key=best.get); P = [end]
    while prev[P[-1]] is not None: P.append(prev[P[-1]])
    return best[end], P[::-1]
def layout_coords(P):
    st = [0.0]
    for u, v in zip(P, P[1:]): st.append(st[-1] + L[u[:-1]] - records[arcs[(u, v)]]['o'])
    return st
def Fval(P, beta, Sk): return sum(beta * L[v[:-1]] for v in P) + sum(Sk[arcs[(u, v)]] for u, v in zip(P, P[1:]))
def allpairs_local(P, st, window, Sk, tol=TOLP):
    idx = {v: i for i, v in enumerate(P)}; tot = 0.0; seen = set()
    for x in window:
        if x not in idx: x = flip(x)
        if x not in idx: continue
        for y, k in out_adj[x]:
            if y in idx and idx[y] > idx[x] and (x, y) not in seen and abs((st[idx[y]] - st[idx[x]]) - (L[x[:-1]] - records[k]['o'])) <= tol:
                tot += Sk[k]; seen.add((x, y))
        for w, k in in_adj[x]:
            if w in idx and idx[w] < idx[x] and (w, x) not in seen and abs((st[idx[x]] - st[idx[w]]) - (L[w[:-1]] - records[k]['o'])) <= tol:
                tot += Sk[k]; seen.add((w, x))
    return tot
def auc(x, y):
    ys = np.sort(y); lo = np.searchsorted(ys, x, side='left'); hi = np.searchsorted(ys, x, side='right')
    return (lo.sum() + 0.5 * (hi - lo).sum()) / (len(x) * len(y))
def judge(P):
    ok = sum(1 for u, v in zip(P, P[1:]) if arc_true[(u, v)]); unk = sum(1 for u, v in zip(P, P[1:]) if travel(u) is None or travel(v) is None)
    return ok, unk
def top1(name, Sk):
    ok = tot = mixed = okm = 0
    for u, lst in out_adj.items():
        if travel(u) is None: continue
        lst = [(v, k) for v, k in lst if travel(v) is not None]
        if not lst: continue
        bst = max(lst, key=lambda t: Sk[t[1]]); tot += 1; good = arc_true[(u, bst[0])]; ok += good
        if any(arc_true[(u, v)] for v, k in lst) and any(not arc_true[(u, v)] for v, k in lst): mixed += 1; okm += good
    Sv = np.array([Sk[k] for k in keys])
    print('  %-28s AUC %.3f | best out-arc is reference-consistent at %d of %d read ends (%.1f%%); among ends that have both kinds: %d of %d (%.1f%%)' % (name, auc(Sv[tr], Sv[known & ~tr]), ok, tot, 100 * ok / max(tot, 1), okm, mixed, 100 * okm / max(mixed, 1)))
if HAVE_T:
    top1('overlap length', {k: records[k]['o'] for k in keys})
    top1('M - 49*(all differences)', {k: records[k]['M'] - 49 * (len(records[k]['sites']) + records[k]['n1']) for k in keys})
    top1('identity (all differences)', {k: 1 - (len(records[k]['sites']) + records[k]['n1']) / records[k]['M'] for k in keys})
for name, bfun in (('unvoted', b_none), ('voted', b_unif)):
    beta, Sk = build(bfun)
    if HAVE_T: top1('new score, ' + name, Sk)
    Sv = np.array([Sk[k] for k in keys]); medL = float(np.median(list(L.values())))
    print('\n=== %s: beta = %.3e, beta*median read = %.2f, S quantiles (5%%, 50%%, 95%%) = %.2f %.2f %.2f' % (name, beta, beta * medL, *np.quantile(Sv, [.05, .5, .95])))
    var = dict(beta=beta)
    if HAVE_T:
        w_ = known & ~tr
        print('  edge level: true edges S<0: %.1f%% (median S %.2f) | wrong edges S<0: %.1f%% (median S %.2f) | AUC = %.3f | n true %d wrong %d' % (
            100 * (Sv[tr] < 0).mean(), np.median(Sv[tr]), 100 * (Sv[w_] < 0).mean(), np.median(Sv[w_]), auc(Sv[tr], Sv[w_]), tr.sum(), w_.sum()))
        Ft, P = true_dp(beta, Sk); st = layout_coords(P); n = len(P); pidx = {v: i for i, v in enumerate(P)}
        tpos = [travel(v)[1] for v in P]
        print('  best reference-consistent layout: %d reads (contig %s), length %.0f (reference span %.0f), F = %.2f' % (n, travel(P[0])[2], st[-1] + L[P[-1][:-1]], tpos[-1] + L[P[-1][:-1]] - tpos[0], Ft))
        Sadj = [Sk[arcs[(u, v)]] for u, v in zip(P, P[1:])]
        cand = []
        for i in range(n - 1):
            for y, k in out_adj[P[i]]:
                fy = flip(y)
                if fy in pidx and pidx[fy] > i + 1:
                    j = pidx[fy]
                    if j == n - 1: cand.append((Sk[k] - Sadj[i], i, j)); continue
                    k2 = arcs.get((flip(P[i + 1]), P[j + 1]))
                    if k2 is not None: cand.append((Sk[k] + Sk[k2] - Sadj[i] - Sadj[j], i, j))
        for y, k in out_adj[flip(P[0])]:
            if y in pidx and pidx[y] > 1: j = pidx[y] - 1; cand.append((Sk[k] - Sadj[j], -1, j))
        cand.sort(key=lambda c: -c[0]); npos = sum(1 for c in cand if c[0] > 0)
        print('  segment reversals that keep a valid path: %d ; with higher adjacent-only F than the reference layout: %d' % (len(cand), npos))
        rows = []; W = 150
        for dF, i, j in cand[:600]:
            newP = P[:i + 1] + [flip(v) for v in reversed(P[i + 1:j + 1])] + P[j + 1:]
            try: nst = layout_coords(newP)
            except KeyError: continue
            window = set(P[max(0, i - W):i + W + 2] + P[max(0, j - W):j + W + 2])
            dall = allpairs_local(newP, nst, window, Sk) - allpairs_local(P, st, window, Sk)
            rows.append(dict(dF_adj=round(dF, 2), dF_all=round(dall, 2), i=i, j=j, left=round(tpos[i + 1]), right=round(tpos[j] + L[P[j][:-1]]), reads=j - i))
        print('  of the %d reversals with the best adjacent-only score, all-pairs F higher than reference: %d' % (len(rows), sum(1 for r in rows if r['dF_all'] > 0)))
        for r in sorted(rows, key=lambda r: -r['dF_adj'])[:10]: print('    by adjacent: ', r)
        for r in sorted(rows, key=lambda r: -r['dF_all'])[:10]: print('    by all-pairs:', r)
        var.update(F_true=Ft, n_true=n, cand=len(cand), cand_pos=npos, rows=rows, path=P)
    if SOLVE_TL and R7:
        sys.path.insert(0, R7)
        import networkx as nx
        from bidirected import BiProblem
        from bi_pipeline import run_bi
        G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(arcs)
        sc = 1000.0 / (beta * medL)
        BP = BiProblem.from_digraph(G, {uv: Sk[k] * sc for uv, k in arcs.items()}, {r: beta * L[r] * sc for r in L})
        t1 = time.time()
        try:
            r = run_bi(BP, 'cpsat', SOLVE_TL, sigma={}, use_reach=False); el = time.time() - t1; Ps = r['path']
            if Ps is None: print('  CP-SAT: no layout found in %.0fs (status %s)' % (el, r['status']))
            else:
                ln = layout_coords(Ps)[-1] + L[Ps[-1][:-1]]; msg = ''
                if HAVE_T: ok, unk = judge(Ps); msg = ', joins consistent with reference %d of %d (%d not checkable), F - F(reference-consistent) = %+.2f' % (ok, len(Ps) - 1, unk, r['value'] / sc - var['F_true'])
                print('  CP-SAT %.0fs proven=%s bound_gap=%s: reads %d of %d, length %.0f, F = %.2f%s' % (el, r['status'].get('optimal'), r['status'].get('bound'), len(Ps), len(L), ln, r['value'] / sc, msg))
                var.update(solved=dict(seconds=el, proven=bool(r['status'].get('optimal')), reads=len(Ps), length=ln, F=r['value'] / sc, path=Ps))
        except Exception as ex: print('  CP-SAT failed: %r after %.0fs' % (ex, time.time() - t1))
    res['variants'][name] = var; sys.stdout.flush()
json.dump(res, open(outp, 'w'))
print('total %.0fs' % (time.time() - t0))
