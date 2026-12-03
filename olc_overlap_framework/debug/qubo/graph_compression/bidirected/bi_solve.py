"""Exact MILP written directly on the (compressed) bidirected graph, and a projection helper.

solve_milp_bi: one variable per bidirected edge and per read, so a path and its reverse complement are
one solution (no mirror symmetry) and nothing is doubled.  Degree constraints sit on read ends:

    for every read r and end e:   (used edges at that end) + free[r, e] = used[r]
    number of free ends (terminal nodes count the edges that reach them) = 2

Cycles are removed by cuts added between solves (sum of edges inside S <= |S| - 1).
Pair corrections: z >= x_a + x_b - 1 with cost kappa < 0; forbidden pairs: x_a + x_b <= 1.

project: turn a legal path of the original instance into a solution of the compressed one.  Used to
check on real data that nothing is lost: value(compressed solution) >= value(original path).
"""
import warnings

from bidirected import NEG, PORT, flip, OUT, IN
from mimo_solve import solution_value


def _to_arcs(K, used, free):
    """Order the used bidirected edges into a walk.  Returns dict(start, edges) in the arc numbering
    of K.expand() (edge i -> arc 2i from a to b, arc 2i+1 the other way)."""
    E = K.edges
    term = {k for k, d in K.nodes.items() if d['kind'] == 'terminal'}
    at = {}
    for i in used:
        e = E[i]
        at.setdefault((e['a'], e['ea']), []).append((i, 0)); at.setdefault((e['b'], e['eb']), []).append((i, 1))
    other = {'L': 'R', 'R': 'L'}
    tused = [i for i in used if E[i]['a'] in term or E[i]['b'] in term]
    if tused:
        i = tused[0]; e = E[i]
        side = 0 if e['a'] in term else 1                  # leave the terminal through this edge
        start = (e['a'] if side == 0 else e['b']) + '>'
        cur = None; nxt = (i, side)
    else:
        r, fe = free[0]
        start = r + ('+' if fe == 'L' else '-')
        cur = (r, other[fe]); nxt = None
    arcs = []
    while True:
        if nxt is None:
            cand = at.get(cur, [])
            if not cand: break
            nxt = cand[0]
        i, side = nxt; e = E[i]
        arcs.append(2 * i + side)
        n2, e2 = (e['b'], e['eb']) if side == 0 else (e['a'], e['ea'])
        if n2 in term: break
        cur = (n2, other[e2]); nxt = None
    return dict(start=start, edges=arcs)


def solve_milp_bi(K, time_limit=600, max_rounds=2000):
    """Returns (value, solution in K.expand() arc numbering, status).  Proven optimal iff status['optimal']."""
    import time
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    t0 = time.time()
    E = K.edges; m = len(E)
    R = [k for k, d in K.nodes.items() if d['kind'] == 'read']; nr = len(R); ri = {r: i for i, r in enumerate(R)}
    term = {k for k, d in K.nodes.items() if d['kind'] == 'terminal'}
    PR = [(a, b, k) for (a, b), k in K.pairs.items() if k != 0]
    oy = m; of = oy + nr; oz = of + 2 * nr; N = oz + len(PR)
    if N == 0: return NEG, None, dict(optimal=True, status='empty', bound=None, rounds=0)
    cobj = np.zeros(N); ub = np.ones(N)
    for i, e in enumerate(E): cobj[i] = e['w']
    for r in R:
        d = K.nodes[r]; cobj[oy + ri[r]] = d['c']
        for j, t in enumerate((d['tauL'], d['tauR'])):
            if t == NEG: ub[of + 2 * ri[r] + j] = 0
            else: cobj[of + 2 * ri[r] + j] = t
    rows = []; lo = []; hi = []

    def row(ent, l, u):
        rows.append(ent); lo.append(l); hi.append(u)
    ends = {}
    for i, e in enumerate(E):
        for n, x in ((e['a'], e['ea']), (e['b'], e['eb'])):
            if n not in term: ends.setdefault((n, x), []).append(i)
    for r in R:
        for j, x in enumerate('LR'):
            row([(i, 1) for i in ends.get((r, x), [])] + [(of + 2 * ri[r] + j, 1), (oy + ri[r], -1)], 0, 0)
    tcount = {}
    for i, e in enumerate(E):
        c = (e['a'] in term) + (e['b'] in term)
        if c: tcount[i] = c
    row([(of + j, 1) for j in range(2 * nr)] + [(i, c) for i, c in tcount.items()], 2, 2)
    for j, (a, b, k) in enumerate(PR):
        if k == NEG: row([(a, 1), (b, 1)], -np.inf, 1); ub[oz + j] = 0
        else: cobj[oz + j] = k; row([(oz + j, 1), (a, -1), (b, -1)], -1, np.inf)
    inside = lambda S: [i for i, e in enumerate(E) if e['a'] in S and e['b'] in S]
    names = {0: 'optimal', 1: 'limit_reached', 2: 'infeasible', 3: 'unbounded', 4: 'other'}
    rounds = 0; status = None
    while True:
        rounds += 1
        left = time_limit - (time.time() - t0)
        if left <= 0 or rounds > max_rounds:
            status = dict(optimal=False, status='limit_reached', bound=None, rounds=rounds, cuts=len(rows)); break
        A = lil_matrix((len(rows), N))
        for q, ent in enumerate(rows):
            for j, val in ent: A[q, j] += val
        res = milp(-cobj, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(N),
                   bounds=Bounds(np.zeros(N), ub), options={'time_limit': left, 'mip_rel_gap': 0})
        if res.x is None:
            status = dict(optimal=res.status == 2, status=names.get(res.status, str(res.status)), bound=None, rounds=rounds)
            return NEG, None, status
        x = res.x
        used = [i for i in range(m) if x[i] > 0.5]
        free = [(R[j // 2], 'LR'[j % 2]) for j in range(2 * nr) if x[of + j] > 0.5]
        adj = {}
        for i in used:
            a, b = E[i]['a'], E[i]['b']
            adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
        anchor = {r for r, _ in free} | {n for n in adj if n in term}
        seen = set(); cycles = []
        for s in adj:
            if s in seen: continue
            comp = {s}; stack = [s]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in comp: comp.add(v); stack.append(v)
            seen |= comp
            if not (comp & anchor): cycles.append(comp)
        if not cycles:
            dual = getattr(res, 'mip_dual_bound', None)
            status = dict(optimal=res.status == 0, status=names.get(res.status, str(res.status)),
                          bound=None if dual is None or not np.isfinite(dual) else -float(dual), rounds=rounds,
                          cuts=len(rows))
            break
        if res.status != 0:                      # ran out of time inside a round that still has cycles
            status = dict(optimal=False, status=names.get(res.status, str(res.status)), bound=None, rounds=rounds, cuts=len(rows))
            warnings.warn('solve_milp_bi: stopped before the cycles were removed'); return NEG, None, status
        for S in cycles: row([(i, 1) for i in inside(S)], -np.inf, len(S) - 1)
    if status['status'] == 'limit_reached' and not status.get('bound'):
        warnings.warn('solve_milp_bi: time or round limit reached'); return NEG, None, status
    if not status['optimal']: warnings.warn('solve_milp_bi: the returned path is not proven optimal')
    sol = _to_arcs(K, used, free)
    return solution_value(K.expand(), sol), sol, status


def project(K, path, D=None):
    """Original legal path (oriented names) -> (solution of the compressed instance in K.expand() arc
    numbering, its value).  Every stretch of hidden reads between two visible ones becomes the arc of
    its block and direction; if that arc was pruned as dominated, the best parallel arc is taken.
    Returns (None, -inf) if a stretch has no arc, which would mean the compression lost a path."""
    D = D or K.expand(); sg = K.sigma
    by = {}
    for e in D.edges: by.setdefault((e['u'], e['v']), []).append(e)
    block = K.block
    vis = [k for k, v in enumerate(path) if v[:-1] not in sg]
    segs = []                                                # (tail or None, hidden stretch, head or None)
    if not vis: segs.append((None, path, None))
    else:
        if vis[0] > 0: segs.append((None, path[:vis[0]], path[vis[0]]))
        for a, b in zip(vis, vis[1:]): segs.append((path[a], path[a + 1:b], path[b]))
        if vis[-1] < len(path) - 1: segs.append((path[vis[-1]], path[vis[-1] + 1:], None))
    start = path[0] if vis and vis[0] == 0 else None
    arcs = []
    for t, hid, h in segs:
        via = None; parity = None
        if hid:
            bl = {block.get(v[:-1]) for v in hid}; fw = {sg[v[:-1]] == v[-1] for v in hid}
            if len(bl) != 1 or None in bl or len(fw) != 1: return None, NEG
            via = bl.pop(); parity = 0 if fw.pop() else 1
        u = '__X%d__>' % via if t is None else t
        v = '__X%d__<' % via if h is None else h
        if t is None: start = u
        cand = by.get((u, v), [])
        if not cand: return None, NEG
        exact = [e for e in cand if e['via'] == via and (via is None or e['id'] % 2 == parity)]
        arcs.append(exact[0] if exact else max(cand, key=lambda e: e['w']))
    sol = dict(start=start, edges=[e['id'] for e in arcs])
    return sol, solution_value(D, sol)


def solve_cpsat(D, time_limit=600, workers=4, hint=None):
    """CP-SAT (OR-Tools) on a doubled-digraph instance (mimo_compress.Compressed, e.g. K.expand()):
    circuit constraint with optional nodes, read-once groups, pair corrections.
    Returns (value, solution, status); proven optimal iff status['optimal'].  Needs `pip install ortools`."""
    from ortools.sat.python import cp_model
    if not D.nodes: return NEG, None, dict(optimal=True, status='empty', bound=None)
    V = list(D.nodes); vi = {v: i + 1 for i, v in enumerate(V)}        # node 0 = depot (end -> depot -> start)
    coef = [e['w'] for e in D.edges] + [d[k] for d in D.nodes.values() for k in ('c', 'g', 'h') if d[k] != NEG] \
        + [k for k in D.pairs.values() if k != NEG]
    # CP-SAT needs integer coefficients.  Look for a scale that makes every coefficient an integer; if there is
    # none (or the integers would get too large) the weights are rounded and the result is NOT reported as proven.
    top = max([abs(x) for x in coef], default=0.0) or 1.0
    scales = [s for s in (1, 2, 4, 5, 10, 20, 100, 1000, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9)
              if top * s * (len(coef) + 1) < 2**60]
    scale = next((s for s in scales if all(abs(x * s - round(x * s)) < (1e-9 if s <= 1000 else 1e-6) for x in coef)), None)
    exact = scale is not None
    if not exact: scale = scales[-1]
    I = lambda x: int(round(x * scale))
    m = cp_model.CpModel(); arcs = []; obj = []
    skip = {}; s_lit = {}; t_lit = {}
    for v in V:
        d = D.nodes[v]; skip[v] = m.NewBoolVar('skip'); arcs.append((vi[v], vi[v], skip[v]))
        if d['c']: obj.append((I(d['c']), skip[v].Not()))
        if d['g'] != NEG:
            s_lit[v] = m.NewBoolVar('s'); arcs.append((0, vi[v], s_lit[v]))
            if d['g']: obj.append((I(d['g']), s_lit[v]))
        if d['h'] != NEG:
            t_lit[v] = m.NewBoolVar('t'); arcs.append((vi[v], 0, t_lit[v]))
            if d['h']: obj.append((I(d['h']), t_lit[v]))
    x = {}; group = {}
    for e in D.edges:
        x[e['id']] = m.NewBoolVar('x'); group.setdefault((e['u'], e['v']), []).append(e['id'])
        if e['w']: obj.append((I(e['w']), x[e['id']]))
    for (u, v), ids in group.items():
        if len(ids) == 1: arcs.append((vi[u], vi[v], x[ids[0]]))
        else:                                                           # parallel arcs share one circuit literal
            L = m.NewBoolVar('p'); arcs.append((vi[u], vi[v], L)); m.Add(sum(x[i] for i in ids) == L)
    if not s_lit or not t_lit: return NEG, None, dict(optimal=True, status='INFEASIBLE', bound=None, scale=scale)
    m.AddCircuit(arcs); m.AddExactlyOne(list(s_lit.values())); m.AddExactlyOne(list(t_lit.values()))
    byp = {}
    for v in V:
        p = D.nodes[v]['phys']
        if p is not None: byp.setdefault(p, []).append(v)
    for vs in byp.values():
        if len(vs) > 1: m.AddAtMostOne([skip[v].Not() for v in vs])
    for (a, b), k in D.pairs.items():
        if k == NEG: m.AddBoolOr([x[a].Not(), x[b].Not()])
        elif k != 0:
            z = m.NewBoolVar('z'); m.AddBoolOr([x[a].Not(), x[b].Not(), z]); obj.append((I(k), z))
    m.Maximize(sum(c * l for c, l in obj))
    if hint is not None:
        hs = set(hint['edges'])
        for i, var in x.items(): m.AddHint(var, int(i in hs))
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = time_limit; sv.parameters.num_workers = workers
    st = sv.Solve(m)
    slack = 0.0 if exact else 0.5 * len(obj) / scale                  # what rounding the weights can hide
    status = dict(optimal=st == cp_model.INFEASIBLE or (st == cp_model.OPTIMAL and exact), status=sv.StatusName(st),
                  bound=sv.BestObjectiveBound() / scale + slack if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
                  scale=scale, exact_scale=exact)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return NEG, None, status
    if not status['optimal']: warnings.warn('solve_cpsat: the returned path is not proven optimal')
    start = [v for v in s_lit if sv.Value(s_lit[v])][0]
    nxt = {D_e['u']: D_e for D_e in D.edges if sv.Value(x[D_e['id']])}
    edges = []; cur = start
    while cur in nxt: edges.append(nxt[cur]['id']); cur = nxt[cur]['v']
    sol = dict(start=start, edges=edges)
    return solution_value(D, sol), sol, status
