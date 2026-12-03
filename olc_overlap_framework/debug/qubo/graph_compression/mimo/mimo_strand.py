"""Two-strand mode: compression of a graph that holds both orientations of every read, with the two
strands joined by cross edges (for example complex144 graph_full_oriented).

mimo_compress.compress keeps both vertices of such a read visible, so nothing is hidden.  Here:

  1. Find the weak components that are mirror symmetric (every edge u -> v has the edge
     mate(v) -> mate(u) with the same score; mate = the other orientation of the same read).
  2. Give every read one orientation ("side 0") so that as few reads as possible have an overlap that
     contradicts the choice.  Those reads keep both vertices visible; every other edge then joins two
     vertices of the same side, so the rest of the graph is two mirror copies.
  3. Hide vertices on side 0 as in the one-strand case, and hide their mates as well.  A hidden
     component C therefore comes with its mirror image D on the other side.
  4. A path may use C and D in the same solution, and then the read-once rule couples them.  So pair
     corrections are also computed between an edge through C and an edge through D: the path through D,
     reversed and mapped by mate, is a path in C, and the two paths must be vertex-disjoint there.
  5. Certificate: the same rule as before, checked over the edges of C and D together.  Two edges are
     "co-usable" unless a necessary condition shows that no simple read-once path contains both
     (shared endpoint read, two starts, two ends, or neither head reaches the other tail in the
     original graph); "conflicting" if in addition they can use the same read inside C / D.  The
     pair (C, D) is accepted iff no edge conflicts with two edges that are co-usable with each other
     and can be put in one order together with it.  Then the conflicts among the edges of any path
     form a matching and pair corrections are exact.

Start / end prizes do not have to be symmetric, so fixed endpoints work too.  Which vertices are hidden
(orientation step, feedback set, the 'cut' strategy, the re-hide pass) is heuristic and only affects the
size of the result; every group that is returned has passed the certificate.
"""
import networkx as nx

from mimo_compress import (NEG, START, END, Compressed, Component, greedy_fvs, min_fvs, _frontiers, _assemble)


def read_key(P, v):
    p = P.phys[v]
    return ('v', v) if p is None else ('p', p)


# ----------------------------------------------------------------------------------------------
# 1. mirror-symmetric part
# ----------------------------------------------------------------------------------------------
def strand_structure(P):
    """(mate, sym): sym = vertices of the weak components that contain both orientations of all their reads
    and are symmetric under  u -> v  <=>  mate(v) -> mate(u)  (same edge score, same vertex reward)."""
    G = P.G; by = {}
    for v in G:
        if P.phys[v] is not None: by.setdefault(P.phys[v], []).append(v)
    mate = {}; sym = set()
    for W in nx.weakly_connected_components(G):
        m = {}; ok = True
        for v in W:
            grp = by.get(P.phys[v], ())
            if len(grp) != 2: ok = False; break
            o = grp[0] if grp[1] == v else grp[1]
            if o not in W or P.c[o] != P.c[v]: ok = False; break
            m[v] = o
        if ok:
            for u in W:
                for v in G.successors(u):
                    if not G.has_edge(m[v], m[u]) or P.w[(m[v], m[u])] != P.w[(u, v)]: ok = False; break
                if not ok: break
        if ok: mate.update(m); sym |= W
    return mate, sym


# ----------------------------------------------------------------------------------------------
# 2. one orientation per read; the reads that cannot get one keep both faces
# ----------------------------------------------------------------------------------------------
def two_face_reads(P, mate, sym, exact_limit=3000, time_limit=120):
    """Returns (side, both, info).  side[v] in {0, 1} with side[mate(v)] = 1 - side[v]; `both` = set of reads
    that keep both vertices visible.  Every edge whose two reads are not in `both` joins vertices of the
    same side.  The number of reads in `both` is minimised (MILP), or approximated on large graphs."""
    G = P.G
    reads = sorted({P.phys[v] for v in sym}, key=str); ri = {r: i for i, r in enumerate(reads)}
    face = {}                                                # vertex -> 0 / 1 (arbitrary reference face)
    for v in sorted(sym, key=str):
        if mate[v] not in face: face[v] = 0
        else: face[v] = 1
    cons = set(); must = set()
    for u in sym:
        for v in G.successors(u):
            a, b = ri[P.phys[u]], ri[P.phys[v]]
            if a == b: must.add(a); continue                 # a read overlapping its own other orientation
            cons.add((min(a, b), max(a, b), face[u] ^ face[v]))
    n = len(reads)
    # quick labelling over a spanning forest
    adj = {i: [] for i in range(n)}
    for a, b, par in cons: adj[a].append((b, par)); adj[b].append((a, par))
    f = [None] * n
    for s in range(n):
        if f[s] is not None: continue
        f[s] = 0; stack = [s]
        while stack:
            a = stack.pop()
            for b, par in adj[a]:
                if f[b] is None: f[b] = f[a] ^ par; stack.append(b)
    bad = lambda ff: [(a, b) for a, b, par in cons if ff[a] ^ ff[b] != par]

    def greedy_cover(ff, d):
        d = set(d)
        while True:
            cnt = {}
            for a, b in bad(ff):
                if a in d or b in d: continue
                cnt[a] = cnt.get(a, 0) + 1; cnt[b] = cnt.get(b, 0) + 1
            if not cnt: return d
            d.add(max(sorted(cnt), key=lambda r: cnt[r]))
    info = dict(reads=n, constraints=len(cons), method='balanced')
    d = set(must)
    if bad(f):
        d = None
        if n <= exact_limit:
            import numpy as np
            from scipy.optimize import milp, LinearConstraint, Bounds
            from scipy.sparse import lil_matrix
            cl = sorted(cons); A = lil_matrix((2 * len(cl), 2 * n)); hi = []
            for j, (a, b, par) in enumerate(cl):
                for k, (sa, sb) in enumerate(((1, -1), (-1, 1)) if par == 0 else ((1, 1), (-1, -1))):
                    r = 2 * j + k
                    A[r, a] = sa; A[r, b] = sb; A[r, n + a] = -1; A[r, n + b] = -1
                    hi.append(0 if par == 0 else (1 if sa == 1 else -1))
            lb = np.zeros(2 * n)
            for a in must: lb[n + a] = 1
            obj = np.concatenate([np.zeros(n), np.ones(n)])
            res = milp(obj, constraints=LinearConstraint(A.tocsr(), -np.inf, hi), integrality=np.ones(2 * n),
                       bounds=Bounds(lb, 1), options={'time_limit': time_limit})
            if res.x is not None:
                f = [int(res.x[i] > 0.5) for i in range(n)]
                d = greedy_cover(f, {i for i in range(n) if res.x[n + i] > 0.5} | must)
                info['method'] = 'milp' if res.status == 0 else 'milp_time_limit'
        if d is None:
            d = greedy_cover(f, must); info['method'] = 'greedy'
    side = {v: face[v] ^ f[ri[P.phys[v]]] for v in sym}
    both = {reads[i] for i in d}
    for u in sym:                                            # the property everything below relies on
        for v in G.successors(u):
            assert P.phys[u] in both or P.phys[v] in both or side[u] == side[v]
    info['reads_with_both_faces'] = len(both)
    return side, both, info


# ----------------------------------------------------------------------------------------------
# reachability in the original graph (used to rule out edge combinations no path can contain)
# ----------------------------------------------------------------------------------------------
class Reach:
    """before(u, v): True if v can be reached from u in the original graph (u == v counts).
    On graphs with more than max_nodes vertices nothing is computed and every answer is True."""

    def __init__(self, G, max_nodes=20000):
        self.idx = None
        if len(G) > max_nodes: return
        self.idx = {v: i for i, v in enumerate(G)}
        cond = nx.condensation(G); mask = {}
        for c in reversed(list(nx.topological_sort(cond))):
            m = 0
            for v in cond.nodes[c]['members']: m |= 1 << self.idx[v]
            for d in cond.successors(c): m |= mask[d]
            mask[c] = m
        self.mask = {v: mask[cond.graph['mapping'][v]] for v in G}

    def before(self, u, v):
        return self.idx is None or bool(self.mask[u] >> self.idx[v] & 1)


# ----------------------------------------------------------------------------------------------
# 4. / 5.  a hidden component together with its mirror image
# ----------------------------------------------------------------------------------------------
class Group:
    """One hidden component, or a hidden component and its mirror image.
    An instance is (k, slot): slot of component number k (0 or 1)."""

    def __init__(self, P, comps, mate, reach=None):
        self.P = P; self.comps = comps; self.mate = mate; self.R = reach
        bit = {}
        for K in comps:
            for x in K.order: bit.setdefault(read_key(P, x), 1 << len(bit))
        self.inst = []; self.reach = {}                      # reach: bitmask over the reads of the group
        for k, K in enumerate(comps):
            def remap(m, K=K):
                out = 0; i = 0
                while m:
                    if m & 1: out |= bit[read_key(P, K.order[i])]
                    m >>= 1; i += 1
                return out
            pd = {t: remap(m) for t, m in K.desc.items()}; pa = {h: remap(m) for h, m in K.anc.items()}
            for s in K.slots: self.inst.append((k, s)); self.reach[(k, s)] = pd[s[0]] & pa[s[1]]
        self._key = {}

    def _rk(self, v):
        r = self._key.get(v)
        if r is None: r = self._key[v] = read_key(self.P, v)
        return r

    def co_usable(self, a, b):
        """False only if no simple path that uses every read once can contain both edges."""
        (ta, ha), (tb, hb) = a[1], b[1]
        if (ta == START and ha == END) or (tb == START and hb == END): return False
        sa, sb, ea, eb = ta == START, tb == START, ha == END, hb == END
        if sa and sb: return False                           # a path has one start ...
        if ea and eb: return False                           # ... and one end
        rk = self._rk
        if not sa and not sb and rk(ta) == rk(tb): return False
        if not ea and not eb and rk(ha) == rk(hb): return False
        if not sa and not eb and ta != hb and rk(ta) == rk(hb): return False
        if not ea and not sb and ha != tb and rk(ha) == rk(tb): return False
        return self.follows(a, b) or self.follows(b, a)

    def follows(self, a, b):
        """Can edge b come after edge a on one path?  (necessary condition: the head of a reaches the tail of b)"""
        ha, tb = a[1][1], b[1][0]
        if ha == END or tb == START: return False
        return self.R is None or self.R.before(ha, tb)

    def jointly_usable(self, a, b, c):
        """For three pairwise co-usable edges: is there an order in which a path could contain all three?"""
        f = self.follows
        return ((f(a, b) and (f(b, c) or f(c, a))) or (f(b, a) and (f(a, c) or f(c, b)))
                or (f(a, c) and f(c, b)) or (f(b, c) and f(c, a)))

    def conflicts(self):
        N = {a: [] for a in self.inst}
        for i, a in enumerate(self.inst):
            ra = self.reach[a]
            for b in self.inst[i + 1:]:
                if ra & self.reach[b] and self.co_usable(a, b): N[a].append(b); N[b].append(a)
        return N

    def exclusive(self):
        """Pairs of edges that could share a read but that no path can contain together because of their order
        (neither can follow the other).  Redundant for an exact solver; useful as cuts for an LP-based one."""
        out = []
        for i, a in enumerate(self.inst):
            ra = self.reach[a]
            for b in self.inst[i + 1:]:
                if not ra & self.reach[b] or a[1][0] == b[1][0] or a[1][1] == b[1][1]: continue
                if not self.follows(a, b) and not self.follows(b, a): out.append((a, b))
        return out

    def certified(self, max_inst=2500):
        if len(self.comps) == 1 and (len(self.comps[0].tails) <= 2 or len(self.comps[0].heads) <= 2): return True
        if len(self.inst) > max_inst: return False
        for a, ns in self.conflicts().items():
            for i, b in enumerate(ns):
                for c in ns[i + 1:]:
                    if self.co_usable(b, c) and self.jointly_usable(a, b, c): return False
        return True

    def best_pair(self, a, b):
        """Best pair of hidden paths that share no read: (value, path for a, path for b)."""
        (ka, sa), (kb, sb) = a, b
        if ka == kb: return self.comps[ka].best_pair(sa, sb)
        C, D, m = self.comps[ka], self.comps[kb], self.mate
        # a path of D, reversed and mapped by mate, is a path of C with the same score; it starts where the D path ends
        sB = {m[y]: gv for y, gv in D.heads[sb[1]].items()}
        eB = {m[y]: gv for y, gv in D.tails[sb[0]].items()}
        val, pa, pb = C.best_pair_gains(C.tails[sa[0]], C.heads[sa[1]], sB, eB)
        if val == NEG: return NEG, None, None
        return val, pa, [m[x] for x in reversed(pb)]


def _group(P, C, mate, reach=None):
    comps = [Component(P, C)]
    if next(iter(C)) in mate: comps.append(Component(P, {mate[x] for x in C}))
    return Group(P, comps, mate, reach)


def _shape_ok(P, C, paired):
    """Cheap sufficient shapes (only used to rank cut candidates; acceptance always uses Group.certified)."""
    G = P.G; tails = set(); heads = set(); s = e = 0
    for x in C:
        for u in G.predecessors(x):
            if u not in C: tails.add(u)
        for v in G.successors(x):
            if v not in C: heads.add(v)
        if P.g[x] != NEG: s = 1
        if P.h[x] != NEG: e = 1
    rt, rh = len(tails), len(heads)
    if paired: return rt == 0 or rh == 0 or rt + rh <= 3, rt + rh
    return rt + s <= 2 or rh + e <= 2, rt + rh


def choose_hidden_strand(P, candidates, mate, strategy='min', certify=True, rehide=True, pool=None, reach=None,
                         max_cut=600):
    """candidates: acyclic set of vertices, at most one side of every symmetric read.  Their mates are hidden
    with them.  Shrinks the set until every group is certified, then (rehide) tries to hide visible vertices
    of `pool` again one at a time.  Returns (hidden set, groups).

    strategy 'in' / 'out' / 'min': make the first merge points / last split points of a rejected component
    visible (as in mimo_compress).  'cut': make visible the single vertex that leaves the fewest hidden
    vertices in pieces of a bad shape.  All of this is heuristic; every group returned is certified."""
    G = P.G; X0 = set(candidates)
    good = {}                                                # frozenset(component on the canonical side) -> Group
    todo = [frozenset(C) for C in nx.weakly_connected_components(G.subgraph(X0))]
    shape = {}

    def proxy_ok(C):
        C = frozenset(C)
        if C not in shape: shape[C] = _shape_ok(P, C, next(iter(C)) in mate)
        return shape[C]
    while todo:
        C = todo.pop()
        g = _group(P, C, mate, reach)
        if not certify or g.certified(): good[C] = g; continue
        if strategy == 'cut' and len(C) <= max_cut:
            best = None
            for x in sorted(C, key=str):
                mass = bnd = 0
                pieces = [frozenset(p) for p in nx.weakly_connected_components(G.subgraph(C - {x}))]
                for p in pieces:
                    ok, b = proxy_ok(p)
                    if not ok: mass += len(p); bnd += b
                if best is None or (mass, bnd) < best[0]: best = ((mass, bnd), x, pieces)
            pick = {best[1]}
        else:
            X = X0 | {mate[x] for x in X0 if x in mate}
            In, Out, _ = _frontiers(G, X); sub = G.subgraph(C)
            inv = {x for x in C if len(In[x]) >= 2}; outv = {x for x in C if len(Out[x]) >= 2}
            m_in = {x for x in inv if not any(q in inv for q in sub.predecessors(x))}
            m_out = {x for x in outv if not any(q in outv for q in sub.successors(x))}
            opts = [s for s in (m_in, m_out) if s]
            if not opts: pick = {max(sorted(C, key=str), key=lambda x: G.in_degree(x) + G.out_degree(x))}
            elif strategy == 'in': pick = m_in or m_out
            elif strategy == 'out': pick = m_out or m_in
            else: pick = min(opts, key=len)
        X0 -= pick
        todo += [frozenset(p) for p in nx.weakly_connected_components(G.subgraph(C - pick))]
    if rehide and certify and pool is not None:
        comp = {x: C for C in good for x in C}
        changed = True
        while changed:
            changed = False
            for v in sorted(set(pool) - X0, key=str):
                near = {comp[y] for y in list(G.predecessors(v)) + list(G.successors(v)) if y in comp}
                C = frozenset({v}.union(*near))
                if not nx.is_directed_acyclic_graph(G.subgraph(C)): continue
                g = _group(P, C, mate, reach)
                if not g.certified(): continue
                for D in near: del good[D]
                good[C] = g; X0.add(v); changed = True
                for x in C: comp[x] = C
    X = X0 | {mate[x] for x in X0 if x in mate}
    return X, [good[C] for C in sorted(good, key=lambda C: min(map(str, C)))]


# ----------------------------------------------------------------------------------------------
# compression
# ----------------------------------------------------------------------------------------------
def compress_strand(P, fvs=('greedy', 'min'), strategies=('in', 'out', 'min', 'cut'), prune=True, certify=True,
                    rehide=True, use_reach=True, labeling=None):
    """Like mimo_compress.compress, for graphs that contain both orientations of their reads."""
    G = P.G
    mate, sym = strand_structure(P)
    count = {}
    for v in G:
        if P.phys[v] is not None: count[P.phys[v]] = count.get(P.phys[v], 0) + 1
    forced = {v for v in G if v not in sym and P.phys[v] is not None and count[P.phys[v]] > 1}
    if labeling is not None: side, both = labeling; info = dict(method='given')        # for experiments
    else: side, both, info = two_face_reads(P, mate, sym) if sym else ({}, set(), {})
    two_face = {v for v in sym if P.phys[v] in both}
    rest = G.subgraph([v for v in G if v not in forced and v not in two_face and side.get(v, 0) == 0])
    reach = Reach(G) if use_reach else None
    trials = []; seen = set()
    for name in fvs:
        F = frozenset(greedy_fvs(rest) if name == 'greedy' else min_fvs(rest))
        if F in seen: continue
        seen.add(F)
        for st in strategies: trials.append((name, st, set(rest) - F))
    best = None
    for name, st, cand in trials:
        X, groups = choose_hidden_strand(P, cand, mate, st, certify, rehide, set(rest), reach)
        key = (len(G) - len(X), name, st)
        if best is None or key < best[0]: best = (key, X, groups)
    (_, name, st), X, groups = best
    K = _build_strand(P, X, groups, prune)
    sizes = [len(c.C) for g in groups for c in g.comps]
    K.stats.update(mode='two_strand', original_vertices=len(G), original_edges=G.number_of_edges(), hidden=len(X),
                   visible=len(G) - len(X), symmetric_vertices=len(sym), reads_with_both_faces=len(both),
                   orientation=info, forced_visible_shared_read=len(forced), hidden_components=len(sizes),
                   mirror_pairs=sum(1 for g in groups if len(g.comps) == 2),
                   largest_hidden_component=max(sizes, default=0), choice=dict(fvs=name, strategy=st))
    return K


def _build_strand(P, X, groups, prune=True):
    G = P.G; K = Compressed()
    K.hidden_phys = {x: P.phys[x] for x in sorted(X, key=str) if P.phys[x] is not None}
    for v in G:
        if v not in X: K.nodes[v] = dict(c=P.c[v], g=P.g[v], h=P.h[v], phys=P.phys[v], kind='orig')
    opts = []
    for u, v in G.edges():
        if u not in X and v not in X: opts.append(dict(u=u, v=v, w=P.w[(u, v)], via=None, path=[u, v], slot=None))
    pair_raw = []; excl_raw = []; n_conf = 0; ci = 0

    def full(s, path):
        return ([] if s[0] == START else [s[0]]) + path + ([] if s[1] == END else [s[1]])
    for grp in groups:
        loc = {}
        for k, C in enumerate(grp.comps):
            for s in C.slots:
                val, path = C.best_single(s)
                if val == NEG: continue
                u = '__S%d__' % ci if s[0] == START else s[0]; v = '__T%d__' % ci if s[1] == END else s[1]
                loc[(k, s)] = len(opts)
                opts.append(dict(u=u, v=v, w=val, via=ci, path=full(s, path), slot=s,
                                 hid=frozenset(read_key(P, x) for x in path)))
            ci += 1
        excl_raw += [(loc[a], loc[b]) for a, b in grp.exclusive() if a in loc and b in loc]
        for a, ns in grp.conflicts().items():
            for b in ns:
                if a not in loc or b not in loc or loc[a] > loc[b]: continue
                n_conf += 1
                oa, ob = opts[loc[a]], opts[loc[b]]
                if not (oa['hid'] & ob['hid']): continue             # the two best paths already share no read
                val, pa, pb = grp.best_pair(a, b)
                if val == NEG: pair_raw.append((loc[a], loc[b], NEG, None, None)); continue
                kap = min(0.0, val - oa['w'] - ob['w'])
                pair_raw.append((loc[a], loc[b], kap, full(a[1], pa), full(b[1], pb)))
    K = _assemble(K, opts, pair_raw, n_conf, prune, excl_raw)
    via = {e['id']: e['via'] for e in K.edges}
    K.stats['pairs_between_mirror_components'] = sum(1 for (a, b), k in K.pairs.items() if via[a] != via[b])
    K.stats['exclusive_pairs'] = len(K.exclusive)
    return K
