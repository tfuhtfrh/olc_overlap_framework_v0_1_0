"""Shared pieces of the proposed objective (read-only experiments).
records: {key: dict(q, t, qiv, tiv, M, sites=[(qpos, tpos, kind)])}  (forward coordinates of both reads)."""
import math, numpy as np
TOL = 6
def add_votes(records):
    view = {}
    for k, a in records.items():
        view.setdefault(a['q'], []).append((a['t'], a['qiv'], {s[0]: s[2] for s in a['sites']}))
        view.setdefault(a['t'], []).append((a['q'], a['tiv'], {s[1]: s[2] for s in a['sites']}))
    sorted_keys = {}
    def vote(me, other, p, kind):
        ag, df = set(), set()
        for w, (s, e), dd in view[me]:
            if w == other or not (s <= p < e): continue
            hit = (p in dd) if kind == 'X' else any((p + x) in dd for x in range(-TOL, TOL + 1))
            (df if hit else ag).add(w)
        return ag, df
    for k, a in records.items():
        nm = []
        for qp, tp, kind in a['sites']:
            agq, dfq = vote(a['q'], a['t'], qp, kind); agt, dft = vote(a['t'], a['q'], tp, kind)
            Sq = {a['q']} | agq | dft; St = {a['t']} | agt | dfq
            both = Sq & St; Sq -= both; St -= both
            nm.append((len(Sq) + len(St), min(len(Sq), len(St))))
        a['nm'] = nm
def estimate(D, M):
    """two-component Poisson mixture on per-edge difference counts -> (2*eps, delta, share_low, note)"""
    D = np.asarray(D, float); M = np.asarray(M, float); r = D / M
    lam = np.array([max(np.quantile(r, 0.25), 0.2 * D.sum() / M.sum()) + 1e-9, np.quantile(r, 0.9) + 2 * D.sum() / M.sum() + 1e-8]); pi = np.array([0.5, 0.5])
    for it in range(500):
        logp = np.log(pi + 1e-300)[None, :] + D[:, None] * np.log(lam[None, :] * M[:, None]) - lam[None, :] * M[:, None]
        logp -= logp.max(1, keepdims=True); g = np.exp(logp); g /= g.sum(1, keepdims=True)
        pi = g.mean(0); lam = np.maximum((g * D[:, None]).sum(0) / np.maximum((g * M[:, None]).sum(0), 1e-9), 1e-12)
    lo, hi = sorted(lam); share = float(pi[int(np.argmin(lam))])
    return float(lo), float(hi - lo), share
def make_b(e2, delta):
    eps = e2 / 2; cap = math.log(1 / e2)
    def b(n, m, voted=True):
        if not voted: n, m = 2, 1
        return min(math.log(1 + delta / (2 ** (n - 1) * eps ** m)), cap)
    a = math.log((1 - e2) / (1 - e2 - delta))
    return a, b
def poisson_mix_summary(D, M):
    D = np.asarray(D, float); M = np.asarray(M, float); r = D / M
    return 'difference rate per edge: q25 %.2e median %.2e q75 %.2e q90 %.2e pooled %.2e' % (*np.quantile(r, [.25, .5, .75, .9]), D.sum() / M.sum())
