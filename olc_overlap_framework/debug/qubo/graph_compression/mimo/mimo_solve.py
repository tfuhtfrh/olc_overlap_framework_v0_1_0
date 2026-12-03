"""Exact solvers for a Compressed instance (see mimo_compress.py) and the restore step.

A solution is dict(start=<node id>, edges=[edge ids in path order]).  Its value is

    g(start) + sum_v c_v + sum_e w_e + h(end) + sum of kappa over corrected pairs with both edges used.

The same objective is what a QUBO for the compressed graph has to encode: edge variables with linear
terms w_e, start / end indicator terms g and h, and one quadratic term per corrected pair.
"""
import warnings

from mimo_compress import NEG, Compressed


def _tables(K):
    out = {v: [] for v in K.nodes}
    for e in K.edges: out[e['u']].append(e)
    partner = {}
    for (a, b), k in K.pairs.items():
        partner.setdefault(a, []).append((b, k)); partner.setdefault(b, []).append((a, k))
    return out, partner


def solution_value(K, sol):
    by = {e['id']: e for e in K.edges}
    nodes = [sol['start']] + [by[i]['v'] for i in sol['edges']]
    for i, a in zip(sol['edges'], nodes):
        if by[i]['u'] != a: return NEG
    if len(set(nodes)) != len(nodes): return NEG
    ps = [K.nodes[v]['phys'] for v in nodes if K.nodes[v]['phys'] is not None]
    if len(ps) != len(set(ps)): return NEG
    g = K.nodes[nodes[0]]['g']; h = K.nodes[nodes[-1]]['h']
    if g == NEG or h == NEG: return NEG
    val = g + h + sum(K.nodes[v]['c'] for v in nodes) + sum(by[i]['w'] for i in sol['edges'])
    used = set(sol['edges'])
    for (a, b), k in K.pairs.items():
        if a in used and b in used:
            if k == NEG: return NEG
            val += k
    return val


def solve_bruteforce(K):
    """Exhaustive search over simple paths.  Returns (value, solution) or (-inf, None)."""
    out, partner = _tables(K)
    c = {v: d['c'] for v, d in K.nodes.items()}; h = {v: d['h'] for v, d in K.nodes.items()}
    ph = {v: d['phys'] for v, d in K.nodes.items()}
    best = [NEG, None]

    def dfs(s, u, val, vis, reads, used, path):
        if h[u] != NEG and val + h[u] > best[0]: best[0] = val + h[u]; best[1] = dict(start=s, edges=list(path))
        for e in out[u]:
            x = e['v']
            if x in vis: continue
            px = ph[x]
            if px is not None and px in reads: continue
            add = e['w'] + c[x]; ok = True
            for f, k in partner.get(e['id'], ()):
                if f in used:
                    if k == NEG: ok = False; break
                    add += k
            if not ok: continue
            vis.add(x); used.add(e['id']); path.append(e['id'])
            if px is not None: reads.add(px)
            dfs(s, x, val + add, vis, reads, used, path)
            vis.discard(x); used.discard(e['id']); path.pop()
            if px is not None: reads.discard(px)

    for s, d in K.nodes.items():
        if d['g'] == NEG: continue
        dfs(s, s, d['g'] + c[s], {s}, {ph[s]} if ph[s] is not None else set(), set(), [])
    return best[0], best[1]


def solve_milp(K, time_limit=600, cuts=True, presolve=False):
    """MILP (HiGHS through scipy) with MTZ ordering variables.  Returns (value, solution, status dict).
    The answer is proven optimal only if status['optimal'] is True.

    cuts=True adds constraints that do not change the set of solutions but make the LP relaxation much
    tighter: every hidden read is used at most once (read off the restore tables), and the `exclusive`
    pairs.  Without them the relaxation can count a hidden block several times at half weight.

    presolve is off by default: with these cuts HiGHS 1.12.0 presolve reported "infeasible" on 7 of 1,300
    random instances that have a solution (checked by fixing the brute-force optimum, and by solving the
    same model with presolve off).  On complex144 the model solves as fast without presolve."""
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    V = list(K.nodes); E = K.edges; n = len(V); m = len(E)
    if n == 0: return NEG, None, dict(optimal=True, status='empty', bound=None)
    vi = {v: i for i, v in enumerate(V)}; ei = {e['id']: k for k, e in enumerate(E)}
    PR = [(a, b, k) for (a, b), k in K.pairs.items() if k != 0 or cuts]
    oy = m; os_ = oy + n; ot = os_ + n; ou = ot + n; oz = ou + n; N = oz + len(PR)
    cobj = np.zeros(N); lb = np.zeros(N); ub = np.ones(N); integ = np.ones(N)
    for k, e in enumerate(E): cobj[k] = e['w']
    for v in V:
        i = vi[v]; d = K.nodes[v]
        cobj[oy + i] = d['c']
        if d['g'] == NEG: ub[os_ + i] = 0
        else: cobj[os_ + i] = d['g']
        if d['h'] == NEG: ub[ot + i] = 0
        else: cobj[ot + i] = d['h']
        ub[ou + i] = n; integ[ou + i] = 0
    rows = []; lo = []; hi = []

    def row(entries, l, u):
        rows.append(entries); lo.append(l); hi.append(u)
    row([(os_ + i, 1) for i in range(n)], 1, 1)                      # exactly one start, one end
    row([(ot + i, 1) for i in range(n)], 1, 1)
    inn = {v: [] for v in V}; out = {v: [] for v in V}
    for k, e in enumerate(E): out[e['u']].append(k); inn[e['v']].append(k)
    for v in V:
        i = vi[v]
        row([(k, 1) for k in inn[v]] + [(os_ + i, 1), (oy + i, -1)], 0, 0)
        row([(k, 1) for k in out[v]] + [(ot + i, 1), (oy + i, -1)], 0, 0)
    for k, e in enumerate(E):                                        # MTZ: no subtours
        row([(ou + vi[e['u']], 1), (ou + vi[e['v']], -1), (k, n + 1)], -np.inf, n)
    groups = {}
    for v in V:
        p = K.nodes[v]['phys']
        if p is not None: groups.setdefault(p, []).append(vi[v])
    for idx in groups.values():
        if len(idx) > 1: row([(oy + i, 1) for i in idx], -np.inf, 1)
    for j, (a, b, k) in enumerate(PR):
        if k == NEG:
            row([(ei[a], 1), (ei[b], 1)], -np.inf, 1); ub[oz + j] = 0
        else:
            cobj[oz + j] = k                                         # k < 0: z = 1 exactly when both edges are used
            row([(oz + j, 1), (ei[a], -1), (ei[b], -1)], -1, np.inf)
    if cuts:
        for a, b in getattr(K, 'exclusive', ()):                     # pairs no path contains anyway
            if a in ei and b in ei: row([(ei[a], 1), (ei[b], 1)], -np.inf, 1)
        part = {}
        for j, (a, b, k) in enumerate(PR):
            if k == NEG: continue
            row([(oz + j, 1), (ei[a], -1)], -np.inf, 0); row([(oz + j, 1), (ei[b], -1)], -np.inf, 0)
            part.setdefault(a, []).append(j); part.setdefault(b, []).append(j)
        for e, js in part.items():                                   # an edge is in at most one used pair
            if len(js) > 1: row([(oz + j, 1) for j in js] + [(ei[e], -1)], -np.inf, 0)
        # every hidden read at most once: an edge uses its own restore path, or the pair path if its partner is used
        hp = getattr(K, 'hidden_phys', {})
        hid = lambda path: {(hp[v] if v in hp else ('v', v)) for v in path if v not in K.nodes}
        base = {i: hid(p) for i, p in K.restore.items() if i in ei}
        use = {}
        for i, rs in base.items():
            for r in rs: use.setdefault(r, {})[ei[i]] = 1
        for j, (a, b, k) in enumerate(PR):
            if k == NEG: continue
            pa, pb = K.pair_restore[(a, b)]; cnt = {}
            for rs, sg in ((hid(pa), 1), (hid(pb), 1), (base[a], -1), (base[b], -1)):
                for r in rs: cnt[r] = cnt.get(r, 0) + sg
            for r, cf in cnt.items():
                if cf: use.setdefault(r, {})[oz + j] = cf
        for cols in use.values():
            if len(cols) > 1: row(list(cols.items()), -np.inf, 1)
    A = lil_matrix((len(rows), N))
    for r, ent in enumerate(rows):
        for j, val in ent: A[r, j] += val
    res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ,
               bounds=Bounds(lb, ub), options={'time_limit': time_limit, 'mip_rel_gap': 0, 'presolve': presolve})
    names = {0: 'optimal', 1: 'limit_reached', 2: 'infeasible', 3: 'unbounded', 4: 'other'}
    dual = getattr(res, 'mip_dual_bound', None)
    status = dict(optimal=res.status in (0, 2), status=names.get(res.status, str(res.status)),
                  bound=None if dual is None or not np.isfinite(dual) else -float(dual))
    if res.status not in (0, 2):
        warnings.warn('solve_milp: HiGHS stopped with status %r; the returned path is not proven optimal' % res.status)
    if res.x is None: return NEG, None, status
    x = res.x
    sel = {E[k]['u']: E[k] for k in range(m) if x[k] > 0.5}
    start = [V[i] for i in range(n) if x[os_ + i] > 0.5][0]
    edges = []; cur = start
    while cur in sel: edges.append(sel[cur]['id']); cur = sel[cur]['v']
    sol = dict(start=start, edges=edges)
    return solution_value(K, sol), sol, status


def restore(K, sol):
    """Expand a solution of the compressed instance into original vertices."""
    by = {e['id']: e for e in K.edges}
    if not sol['edges']: return [sol['start']]
    used = set(sol['edges']); exp = {}
    for (a, b), (pa, pb) in K.pair_restore.items():
        if a in used and b in used:
            assert a not in exp and b not in exp, 'an edge is in two corrected pairs at once'
            exp[a] = pa; exp[b] = pb
    seq = []
    for i in sol['edges']:
        e = by[i]
        p = exp.get(i) or K.restore.get(i) or [e['u'], e['v']]
        if not seq: seq = list(p)
        else:
            assert seq[-1] == p[0]; seq += p[1:]
    return seq
