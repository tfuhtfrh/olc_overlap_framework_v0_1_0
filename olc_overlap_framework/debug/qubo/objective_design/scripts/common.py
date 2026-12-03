"""Common loading for the objective tests: graph + base-level alignments + votes + optional reference truth."""
import sys, os, json, pickle, math, time, collections, bisect, multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objlib
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
_view = {}; _records = {}
def _vote(me, other, p, kind):
    ag, df = set(), set()
    for w, s, e, xs, allp in _view[me]:
        if w == other or not (s <= p < e): continue
        if kind == 'X': hit = p in xs
        else:
            i = bisect.bisect_left(allp, p - objlib.TOL); hit = i < len(allp) and allp[i] <= p + objlib.TOL
        (df if hit else ag).add(w)
    return ag, df
def _vote_chunk(keys):
    out = {}
    for k in keys:
        a = _records[k]; nm = []
        for qp, tp, kind in a['sites']:
            agq, dfq = _vote(a['q'], a['t'], qp, kind); agt, dft = _vote(a['t'], a['q'], tp, kind)
            Sq = {a['q']} | agq | dft; St = {a['t']} | agt | dfq
            both = Sq & St; Sq -= both; St -= both
            nm.append((len(Sq) + len(St), min(len(Sq), len(St))))
        out[k] = nm
    return out
class Data: pass
def load(gj, alnp, tpaf='none', rely=0.9, nproc=4, tolp=1000, minq=0):
    global _view, _records
    d = Data(); g = json.load(open(gj)); d.nodes = g['nodes']
    d.L = {v[:-1]: float(n) for v, n in d.nodes.items()}
    d.records = pickle.load(open(alnp, 'rb')); _records = d.records
    for r in d.records.values(): r['o'] = max(r['qiv'][1] - r['qiv'][0], r['tiv'][1] - r['tiv'][0])
    d.arcs = {}
    for a in g['arcs']:
        u, v = a[0], a[1]; k = min((u, v), (flip(v), flip(u)))
        if k in d.records: d.arcs[(u, v)] = k
    d.n_graph_arcs = len(g['arcs'])
    _view = {}
    for k, a in d.records.items():
        _view.setdefault(a['q'], []).append((a['t'], a['qiv'][0], a['qiv'][1], {s[0] for s in a['sites'] if s[2] == 'X'}, sorted(s[0] for s in a['sites'])))
        _view.setdefault(a['t'], []).append((a['q'], a['tiv'][0], a['tiv'][1], {s[1] for s in a['sites'] if s[2] == 'X'}, sorted(s[1] for s in a['sites'])))
    keys = list(d.records)
    with mp.Pool(nproc) as pool:
        for res in pool.imap_unordered(_vote_chunk, [keys[i:i + 500] for i in range(0, len(keys), 500)]):
            for k, nm in res.items(): d.records[k]['nm'] = nm
    best = {}
    for l in (open(tpaf) if tpaf != 'none' else []):
        f = l.split('\t'); ql, qs, qe, ts, te = int(f[1]), int(f[2]), int(f[3]), int(f[7]), int(f[8])
        if f[0] not in best or qe - qs > best[f[0]][0]:
            st = ts - qs if f[4] == '+' else ts - (ql - qe); en = te + (ql - qe) if f[4] == '+' else te + qs
            best[f[0]] = (qe - qs, ql, st, en, 1 if f[4] == '+' else -1, f[5], int(f[11]))
    d.truth = {r: b for r, b in best.items() if b[0] >= rely * b[1] and r in d.L and b[6] >= minq}
    def travel(v):
        b = d.truth.get(v[:-1])
        if b is None: return None
        dd = b[4] * (1 if v[-1] == '+' else -1)
        return dd, (b[2] if dd == 1 else -b[3]), b[5]
    d.travel = travel
    def consistent(u, v, o):
        a, b = travel(u), travel(v)
        if a is None or b is None or a[0] != b[0] or a[2] != b[2]: return False
        adv = d.L[u[:-1]] - o
        return abs((b[1] - a[1]) - adv) <= tolp + 0.05 * adv
    d.arc_true = {uv: consistent(uv[0], uv[1], d.records[k]['o']) for uv, k in d.arcs.items()}
    d.ktrue = {}
    for uv, k in d.arcs.items(): d.ktrue[k] = d.arc_true[uv]
    d.keys = [k for k in keys if k in d.ktrue]
    d.out_adj = collections.defaultdict(list); d.in_adj = collections.defaultdict(list)
    for (u, v), k in d.arcs.items(): d.out_adj[u].append((v, k)); d.in_adj[v].append((u, k))
    return d
