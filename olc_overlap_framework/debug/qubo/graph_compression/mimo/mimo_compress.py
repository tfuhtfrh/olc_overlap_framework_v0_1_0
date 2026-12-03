"""Exact graph compression with multi-entry / multi-exit hidden regions and free path endpoints.

Problem.  Directed graph, vertex reward c_v, edge score w_e, start prize g_v and end prize h_v
(-inf = the path may not start / end there), physical read id per vertex.  Maximise over simple
paths that use every physical read at most once

    val(P) = g(first) + sum_v c_v + sum_e w_e + h(last).

Idea (block semantics follow a collaborator's compression design, which is not part of this repository;
certificate and endpoint handling new).
Split the vertices into visible ones and hidden ones so that the hidden part is acyclic.
Every weakly connected hidden component C is replaced by

  * one edge  u -> v  for every visible u entering C and visible v leaving C
    (score = best hidden path between them),
  * a virtual start vertex  S_C  with edges  S_C -> v   (the path starts inside C and leaves at v),
  * a virtual end vertex    T_C  with edges  u  -> T_C  (the path enters at u and ends inside C),
  * an edge  S_C -> T_C  (the whole path lies inside C),
  * pair corrections kappa(e1, e2) <= 0 for two such edges used together: their best hidden paths
    may overlap, kappa makes the sum equal to the best pair of vertex-disjoint hidden paths.

The result is an ordinary weighted multigraph plus a list of edge-pair corrections, and a restore
table mapping every new edge (and every corrected pair) back to original vertices.

Certificate for a component (what makes the replacement exact).  Call two of its edges
"co-usable" if they have different tails and different heads (a simple path can contain both)
and "conflicting" if in addition some hidden vertex can lie on both.  The component is accepted
iff no edge conflicts with two edges that are themselves co-usable.  Then, in any path, the
conflicts among the used edges form a matching and pair corrections are exact.  Special cases:
a component with at most one visible entry or at most one visible exit is always accepted
(free endpoints); with fixed endpoints two entries or two exits are fine.
Which vertices get hidden is a heuristic; correctness only depends on the certificate.
"""
import functools
import sys

import networkx as nx

NEG = float('-inf')
sys.setrecursionlimit(1000000)


# ----------------------------------------------------------------------------------------------
# problem / compressed instance containers
# ----------------------------------------------------------------------------------------------
class Problem:
    """Original instance.  w: {(u, v): score}; c, g, h, phys: {v: value}."""

    def __init__(self, G, w, c=None, phys=None, start=None, end=None, g=None, h=None):
        self.G = nx.DiGraph()
        self.G.add_nodes_from(G.nodes())
        self.G.add_edges_from((u, v) for u, v in G.edges() if u != v)
        self.w = {(u, v): float(w[(u, v)]) for u, v in self.G.edges()}
        self.c = {v: float((c or {}).get(v, 0.0)) for v in self.G}
        self.phys = {v: (phys or {}).get(v) for v in self.G}
        self.g = g if g is not None else {v: (0.0 if start is None or v == start else NEG) for v in self.G}
        self.h = h if h is not None else {v: (0.0 if end is None or v == end else NEG) for v in self.G}

    def value(self, path):
        """(value, reason).  value = -inf if the path is not a legal solution."""
        if not path: return NEG, 'empty'
        if len(set(path)) != len(path): return NEG, 'repeated vertex'
        ps = [self.phys[v] for v in path if self.phys[v] is not None]
        if len(ps) != len(set(ps)): return NEG, 'repeated physical read'
        for a, b in zip(path, path[1:]):
            if not self.G.has_edge(a, b): return NEG, 'missing edge %r -> %r' % (a, b)
        if self.g[path[0]] == NEG: return NEG, 'start not allowed'
        if self.h[path[-1]] == NEG: return NEG, 'end not allowed'
        return (self.g[path[0]] + self.h[path[-1]] + sum(self.c[v] for v in path)
                + sum(self.w[(a, b)] for a, b in zip(path, path[1:]))), 'ok'


class Compressed:
    """nodes: {id: dict(c, g, h, phys, kind)}  kind in 'orig' | 'start' | 'end'
    edges: [dict(id, u, v, w, via)]            via = hidden component number or None (original edge)
    pairs: {(id1, id2): kappa}  id1 < id2      kappa <= 0, -inf = the two edges may not be used together
    restore: {edge id: [original vertices]}    pair_restore: {(id1, id2): ([..], [..])}
    exclusive: [(id1, id2)]                    optional and redundant: pairs that no legal path contains anyway
                                               (a solver may use them as cuts; they carry no score)
    hidden_phys: {hidden vertex: read}         read of the hidden vertices named in the restore tables"""

    def __init__(self):
        self.nodes = {}; self.edges = []; self.pairs = {}
        self.restore = {}; self.pair_restore = {}; self.stats = {}; self.exclusive = []; self.hidden_phys = {}

    def to_json(self):
        return dict(
            nodes=[dict(id=k, **{a: (None if d[a] == NEG else d[a]) for a in ('c', 'g', 'h')},
                        phys=d['phys'], kind=d['kind']) for k, d in self.nodes.items()],
            edges=[dict(e) for e in self.edges],
            pairs=[dict(e1=a, e2=b, kappa=(None if k == NEG else k)) for (a, b), k in self.pairs.items()],
            restore=[dict(edge=k, path=v) for k, v in self.restore.items()],
            pair_restore=[dict(e1=a, e2=b, path1=p, path2=q) for (a, b), (p, q) in self.pair_restore.items()],
            exclusive=[list(x) for x in self.exclusive],
            hidden_phys=[[v, r] for v, r in self.hidden_phys.items()], stats=self.stats)

    @staticmethod
    def from_json(d):
        K = Compressed()
        for n in d['nodes']:
            K.nodes[n['id']] = dict(c=n['c'], g=NEG if n['g'] is None else n['g'],
                                    h=NEG if n['h'] is None else n['h'], phys=n['phys'], kind=n['kind'])
        K.edges = [dict(e) for e in d['edges']]
        K.pairs = {(p['e1'], p['e2']): (NEG if p['kappa'] is None else p['kappa']) for p in d['pairs']}
        K.restore = {r['edge']: list(r['path']) for r in d['restore']}
        K.pair_restore = {(r['e1'], r['e2']): (list(r['path1']), list(r['path2'])) for r in d['pair_restore']}
        K.exclusive = [tuple(x) for x in d.get('exclusive', [])]
        K.hidden_phys = {v: r for v, r in d.get('hidden_phys', [])}
        K.stats = d.get('stats', {})
        return K


# ----------------------------------------------------------------------------------------------
# feedback vertex sets (heuristic input; any set that leaves the hidden part acyclic is valid)
# ----------------------------------------------------------------------------------------------
def greedy_fvs(H):
    F = []; R = H.copy()
    while True:
        cyc = [c for c in nx.strongly_connected_components(R) if len(c) > 1]
        if not cyc: return F
        c = max(cyc, key=len); sub = R.subgraph(c)
        v = max(sorted(c, key=str), key=lambda n: sub.in_degree(n) * sub.out_degree(n))
        F.append(v); R.remove_node(v)


def min_fvs(H, max_rounds=300, max_nodes=4000):
    """Minimum feedback vertex set by MILP with lazily added cycle constraints.  Falls back to greedy."""
    if H.number_of_nodes() > max_nodes: return greedy_fvs(H)
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    V = [v for c in nx.strongly_connected_components(H) if len(c) > 1 for v in c]
    if not V: return []
    idx = {v: i for i, v in enumerate(V)}; core = H.subgraph(V)
    cycles = []

    def short_cycles(R):
        out = []
        for comp in nx.strongly_connected_components(R):
            if len(comp) < 2: continue
            sub = R.subgraph(comp); seen = set()
            for v in sorted(comp, key=str):
                if v in seen: continue
                best = None                                    # shortest cycle through v
                for s in sub.successors(v):
                    try: p = nx.shortest_path(sub, s, v)
                    except nx.NetworkXNoPath: continue
                    if best is None or len(p) < len(best): best = p
                if best: out.append(best); seen.update(best)
        return out
    cycles += short_cycles(core)
    sol = set()
    for _ in range(max_rounds):
        A = lil_matrix((len(cycles), len(V)))
        for r, cyc in enumerate(cycles):
            for v in set(cyc): A[r, idx[v]] = 1
        res = milp(np.ones(len(V)), constraints=LinearConstraint(A.tocsr(), 1, np.inf),
                   integrality=np.ones(len(V)), bounds=Bounds(0, 1), options={'time_limit': 60})
        if res.x is None: return greedy_fvs(H)
        sol = {V[i] for i in range(len(V)) if res.x[i] > 0.5}
        new = short_cycles(core.subgraph([v for v in V if v not in sol]))
        if not new: return sorted(sol, key=str)
        cycles += new
    return greedy_fvs(H)


# ----------------------------------------------------------------------------------------------
# slots of a hidden component
# ----------------------------------------------------------------------------------------------
START, END = '__start__', '__end__'


class Component:
    """One weakly connected hidden component with its slots.

    A slot is a pair (tail, head): tail = visible vertex with an edge into the component, or START
    (path starts inside); head = visible vertex with an edge out of it, or END (path ends inside)."""

    def __init__(self, P, C):
        G = P.G; self.P = P; self.C = set(C)
        sub = G.subgraph(self.C)
        self.order = list(nx.topological_sort(sub)); self.idx = {x: i for i, x in enumerate(self.order)}
        self.succ = {x: [y for y in G.successors(x) if y in self.C] for x in self.order}
        self.pred = {x: [y for y in G.predecessors(x) if y in self.C] for x in self.order}
        self.tails = {}; self.heads = {}                 # tail -> {x: start gain}; head -> {y: end gain}
        for x in self.order:
            for u in G.predecessors(x):
                if u not in self.C: self.tails.setdefault(u, {})[x] = P.w[(u, x)]
            for v in G.successors(x):
                if v not in self.C: self.heads.setdefault(v, {})[x] = P.w[(x, v)]
            if P.g[x] != NEG: self.tails.setdefault(START, {})[x] = P.g[x]
            if P.h[x] != NEG: self.heads.setdefault(END, {})[x] = P.h[x]
        self.desc = {t: self._closure(s, self.succ) for t, s in self.tails.items()}
        self.anc = {h: self._closure(s, self.pred) for h, s in self.heads.items()}
        self.slots = [(t, h) for t in self.tails for h in self.heads if t != h and self.desc[t] & self.anc[h]]
        self.reach = {s: self.desc[s[0]] & self.anc[s[1]] for s in self.slots}

    def _closure(self, seeds, nbr):
        m = 0; stack = list(seeds); seen = set(seeds)
        while stack:
            x = stack.pop(); m |= 1 << self.idx[x]
            for y in nbr[x]:
                if y not in seen: seen.add(y); stack.append(y)
        return m

    @staticmethod
    def co_usable(s, t):
        if s[0] == t[0] or s[1] == t[1]: return False
        if s == (START, END) or t == (START, END): return False
        return True

    def conflicts(self):
        """{slot: [slots that are co-usable with it and may share a hidden vertex]}"""
        N = {s: [] for s in self.slots}
        for i, s in enumerate(self.slots):
            for t in self.slots[i + 1:]:
                if self.co_usable(s, t) and self.reach[s] & self.reach[t]:
                    N[s].append(t); N[t].append(s)
        return N

    def certified(self, max_slots=2500):
        nt, nh = len(self.tails), len(self.heads)
        if nt <= 2 or nh <= 2: return True               # at most two slots can be used together
        if len(self.slots) > max_slots: return False     # too many to check; treat as not certified
        N = self.conflicts()
        for s, ns in N.items():
            for i, a in enumerate(ns):
                for b in ns[i + 1:]:
                    if self.co_usable(a, b): return False
        return True

    # ---- exact values on the component DAG ----
    def best_single(self, slot):
        """Best hidden path for one slot: (value, [hidden vertices])."""
        P = self.P; sg = self.tails[slot[0]]; eg = self.heads[slot[1]]
        val = {}; back = {}
        for x in self.order:
            b = sg.get(x, NEG); bk = None
            for p in self.pred[x]:
                if val[p] != NEG and val[p] + P.w[(p, x)] > b: b = val[p] + P.w[(p, x)]; bk = p
            val[x] = b + P.c[x] if b != NEG else NEG; back[x] = bk
        best = NEG; arg = None
        for y, e in eg.items():
            if val[y] != NEG and val[y] + e > best: best = val[y] + e; arg = y
        if arg is None: return NEG, None
        path = [arg]
        while back[path[-1]] is not None: path.append(back[path[-1]])
        return best, path[::-1]

    def best_pair(self, s1, s2):
        """Best pair of vertex-disjoint hidden paths, one per slot: (value, path1, path2) or (-inf, None, None).

        Two tokens walk the DAG; the token at the topologically earlier vertex always moves first, so a
        newly entered vertex can only collide with the other token's current vertex."""
        return self.best_pair_gains(self.tails[s1[0]], self.heads[s1[1]], self.tails[s2[0]], self.heads[s2[1]])

    def best_pair_gains(self, sA, eA, sB, eB):
        """Same as best_pair, with the start gains {x: gain} and end gains {y: gain} of the two paths given
        explicitly (mimo_strand.py uses this for a path of the mirror component, mapped into this one)."""
        P = self.P; idx = self.idx; succ = self.succ; w = P.w; c = P.c

        @functools.lru_cache(maxsize=None)
        def best(u, v, fa, fb):
            if fa and fb: return 0.0, None
            a_moves = (not fa) and (fb or idx[u] < idx[v])
            cur, other, eg = (u, v, eA) if a_moves else (v, u, eB)
            top = NEG; act = None
            if cur in eg:
                r = best(u, v, True, fb)[0] if a_moves else best(u, v, fa, True)[0]
                if r != NEG and eg[cur] + r > top: top = eg[cur] + r; act = ('fin',)
            for x in succ[cur]:
                if x == other: continue
                r = best(x, v, fa, fb)[0] if a_moves else best(u, x, fa, fb)[0]
                if r != NEG and w[(cur, x)] + c[x] + r > top: top = w[(cur, x)] + c[x] + r; act = ('go', x)
            return top, act

        top = NEG; arg = None
        for xa, ga in sA.items():
            for xb, gb in sB.items():
                if xa == xb: continue
                r = best(xa, xb, False, False)[0]
                if r != NEG and ga + c[xa] + gb + c[xb] + r > top: top = ga + c[xa] + gb + c[xb] + r; arg = (xa, xb)
        if arg is None: return NEG, None, None
        u, v = arg; pa = [u]; pb = [v]; fa = fb = False
        while not (fa and fb):
            a_moves = (not fa) and (fb or idx[u] < idx[v])
            act = best(u, v, fa, fb)[1]
            if act[0] == 'fin':
                if a_moves: fa = True
                else: fb = True
            elif a_moves: u = act[1]; pa.append(u)
            else: v = act[1]; pb.append(v)
        return top, pa, pb


# ----------------------------------------------------------------------------------------------
# choosing the hidden set (heuristic)
# ----------------------------------------------------------------------------------------------
def _frontiers(G, X):
    """For hidden x: up to two visible vertices that reach x / are reached from x through hidden vertices."""
    sub = G.subgraph(X); order = list(nx.topological_sort(sub)); In = {}; Out = {}

    def cap(s):
        return s if len(s) <= 2 else set(sorted(s, key=str)[:2])
    for x in order:
        s = set()
        for p in G.predecessors(x): s |= In[p] if p in X else {p}
        In[x] = cap(s)
    for x in reversed(order):
        s = set()
        for q in G.successors(x): s |= Out[q] if q in X else {q}
        Out[x] = cap(s)
    return In, Out, sub


def choose_hidden(P, candidates, strategy='min'):
    """Shrink `candidates` (acyclic) until every hidden component is certified.  Returns (hidden set, components)."""
    G = P.G; X = set(candidates)
    while True:
        sub = G.subgraph(X)
        comps = [Component(P, C) for C in nx.weakly_connected_components(sub)]
        bad = [K for K in comps if not K.certified()]
        if not bad: return X, comps
        B = set().union(*[K.C for K in bad])
        In, Out, _ = _frontiers(G, X)
        inv = {x for x in B if len(In[x]) >= 2}; outv = {x for x in B if len(Out[x]) >= 2}
        m_in = {x for x in inv if not any(p in inv for p in sub.predecessors(x))}      # first merge points
        m_out = {x for x in outv if not any(q in outv for q in sub.successors(x))}     # last split points
        opts = [s for s in (m_in, m_out) if s]
        if not opts: pick = {max(sorted(B, key=str), key=lambda x: G.in_degree(x) + G.out_degree(x))}
        elif strategy == 'in': pick = m_in or m_out
        elif strategy == 'out': pick = m_out or m_in
        else: pick = min(opts, key=len)
        X -= pick


# ----------------------------------------------------------------------------------------------
# compression
# ----------------------------------------------------------------------------------------------
def compress(P, hidden=None, fvs=('greedy', 'min'), strategies=('in', 'out', 'min'), prune=True):
    """Return a Compressed instance equivalent to P.  `hidden` forces a hidden set (must be certifiable:
    it is shrunk until it is); otherwise several heuristic choices are tried and the smallest result kept."""
    G = P.G
    count = {}
    for v in G:
        if P.phys[v] is not None: count[P.phys[v]] = count.get(P.phys[v], 0) + 1
    forced = {v for v in G if P.phys[v] is not None and count[P.phys[v]] > 1}   # reads with two orientations stay visible
    trials = []
    if hidden is not None:
        cand = set(hidden) - forced
        if not nx.is_directed_acyclic_graph(G.subgraph(cand)): raise ValueError('hidden set is not acyclic')
        trials.append(('given', 'min', cand))
    else:
        rest = G.subgraph([v for v in G if v not in forced])
        seen = set()
        for name in fvs:
            F = frozenset(greedy_fvs(rest) if name == 'greedy' else min_fvs(rest))
            if F in seen: continue
            seen.add(F)
            for st in strategies: trials.append((name, st, set(rest) - F))
    best = None
    for name, st, cand in trials:
        X, comps = choose_hidden(P, cand, st)
        key = (len(G) - len(X), name, st)
        if best is None or key < best[0]: best = (key, X, comps)
    (_, name, st), X, comps = best
    K = _build(P, X, comps, prune)
    K.stats.update(original_vertices=len(G), original_edges=G.number_of_edges(), hidden=len(X),
                   visible=len(G) - len(X), forced_visible_shared_read=len(forced), hidden_components=len(comps),
                   largest_hidden_component=max([len(c.C) for c in comps], default=0),
                   choice=dict(fvs=name, strategy=st))
    return K


def _build(P, X, comps, prune=True):
    G = P.G; K = Compressed()
    K.hidden_phys = {x: P.phys[x] for x in sorted(X, key=str) if P.phys[x] is not None}
    for v in G:
        if v not in X: K.nodes[v] = dict(c=P.c[v], g=P.g[v], h=P.h[v], phys=P.phys[v], kind='orig')
    opts = []          # candidate edges: dict(u, v, w, via, path, slot)
    for u, v in G.edges():
        if u not in X and v not in X: opts.append(dict(u=u, v=v, w=P.w[(u, v)], via=None, path=[u, v], slot=None))
    pair_raw = []      # (option index 1, option index 2, kappa, path1, path2)
    n_conf = 0
    for ci, C in enumerate(comps):
        loc = {}
        for s in C.slots:
            val, path = C.best_single(s)
            if val == NEG: continue
            t, h = s
            u = '__S%d__' % ci if t == START else t; v = '__T%d__' % ci if h == END else h
            full = ([] if t == START else [t]) + path + ([] if h == END else [h])
            loc[s] = len(opts); opts.append(dict(u=u, v=v, w=val, via=ci, path=full, slot=s, hid=set(path)))
        for s, ns in C.conflicts().items():
            for t in ns:
                if s not in loc or t not in loc or loc[s] > loc[t]: continue
                n_conf += 1
                a, b = opts[loc[s]], opts[loc[t]]
                if not (a['hid'] & b['hid']): continue               # the two best paths are already disjoint
                val, pa, pb = C.best_pair(s, t)
                if val == NEG: pair_raw.append((loc[s], loc[t], NEG, None, None)); continue
                kap = min(0.0, val - a['w'] - b['w'])               # 0: same total, but only with these two paths
                fa = ([] if s[0] == START else [s[0]]) + pa + ([] if s[1] == END else [s[1]])
                fb = ([] if t[0] == START else [t[0]]) + pb + ([] if t[1] == END else [t[1]])
                pair_raw.append((loc[s], loc[t], kap, fa, fb))
    return _assemble(K, opts, pair_raw, n_conf, prune)


def _assemble(K, opts, pair_raw, n_conf, prune=True, excl_raw=()):
    """Turn candidate edges and raw pair corrections into the final edge list (shared with mimo_strand.py)."""
    # prune dominated parallel edges: an edge without corrections dominates every parallel edge that is not better
    keep = set(range(len(opts)))
    if prune:
        has_pair = {i for a, b, kap, *_ in pair_raw if kap < 0 for i in (a, b)}   # edges with a real correction
        groups = {}
        for i, o in enumerate(opts): groups.setdefault((o['u'], o['v']), []).append(i)
        for ids in groups.values():
            if len(ids) == 1: continue
            free = [i for i in ids if i not in has_pair]
            fb = max(free, key=lambda i: opts[i]['w']) if free else None
            for i in ids:
                if i == fb: continue
                if fb is not None and opts[i]['w'] <= opts[fb]['w']: keep.discard(i)
                elif i not in has_pair: keep.discard(i)
    new_id = {}
    for i in sorted(keep):
        o = opts[i]; new_id[i] = len(K.edges)
        if o['slot'] is not None:
            for end, virt, kind in ((o['u'], o['slot'][0] == START, 'start'), (o['v'], o['slot'][1] == END, 'end')):
                if virt and end not in K.nodes:
                    K.nodes[end] = dict(c=0.0, g=0.0 if kind == 'start' else NEG, h=0.0 if kind == 'end' else NEG,
                                        phys=None, kind=kind)
        K.edges.append(dict(id=new_id[i], u=o['u'], v=o['v'], w=o['w'], via=o['via']))
        if o['via'] is not None: K.restore[new_id[i]] = o['path']
    for a, b, kap, pa, pb in pair_raw:
        if a in new_id and b in new_id:
            k = (new_id[a], new_id[b])
            K.pairs[k] = kap
            if kap != NEG: K.pair_restore[k] = (pa, pb)
    K.exclusive = sorted((new_id[a], new_id[b]) for a, b in excl_raw if a in new_id and b in new_id)
    K.stats = dict(nodes=len(K.nodes), virtual_start=sum(1 for d in K.nodes.values() if d['kind'] == 'start'),
                   virtual_end=sum(1 for d in K.nodes.values() if d['kind'] == 'end'), edges=len(K.edges),
                   edges_via_hidden=sum(1 for e in K.edges if e['via'] is not None),
                   conflicting_slot_pairs=n_conf, pair_corrections=sum(1 for k in K.pairs.values() if k < 0),
                   forbidden_pairs=sum(1 for k in K.pairs.values() if k == NEG))
    return K
