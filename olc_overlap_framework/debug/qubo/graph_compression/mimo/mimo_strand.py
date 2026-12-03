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


SELF_CHECK = False                                           # tests: compare the bit-mask certificate with the plain one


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
        self._key = {}; self._m = None; self._conf = None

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

    # ---- the same rules as bit masks over the instances (bit i = self.inst[i]); this is what the code below uses.
    # co_usable / follows / jointly_usable above are the definition; SELF_CHECK compares the two.
    def _masks(self):
        if self._m is not None: return self._m
        inst = self.inst; rk = self._rk; R = self.R
        m_start = m_end = m_se = 0
        by_tail = {}; by_head = {}; by_tread = {}; by_hread = {}
        for i, (_, (t, h)) in enumerate(inst):
            b = 1 << i
            if t == START: m_start |= b
            else: by_tail[t] = by_tail.get(t, 0) | b; r = rk(t); by_tread[r] = by_tread.get(r, 0) | b
            if h == END: m_end |= b
            else: by_head[h] = by_head.get(h, 0) | b; r = rk(h); by_hread[r] = by_hread.get(r, 0) | b
            if t == START and h == END: m_se |= b
        after = dict.fromkeys(by_head, 0)                    # head vertex -> edges that can follow an edge ending there
        prior = dict.fromkeys(by_tail, 0)                    # tail vertex -> edges that an edge starting there can follow
        for hv, mh in by_head.items():
            for tv, mt in by_tail.items():
                if R is None or R.before(hv, tv): after[hv] |= mt; prior[tv] |= mh
        fol = []; pre = []; cou = []; same_t = []; same_h = []
        for i, (_, (t, h)) in enumerate(inst):
            f = 0 if h == END else after[h]; p = 0 if t == START else prior[t]
            fol.append(f); pre.append(p)
            same_t.append(m_start if t == START else by_tail[t]); same_h.append(m_end if h == END else by_head[h])
            if t == START and h == END: cou.append(0); continue
            m = (f | p) & ~m_se
            if t == START: m &= ~m_start
            else: r = rk(t); m &= ~by_tread[r]; m &= ~(by_hread.get(r, 0) & ~by_head.get(t, 0))
            if h == END: m &= ~m_end
            else: r = rk(h); m &= ~by_hread[r]; m &= ~(by_tread.get(r, 0) & ~by_tail.get(h, 0))
            cou.append(m & ~(1 << i))
        self._m = dict(fol=fol, pre=pre, cou=cou, same_t=same_t, same_h=same_h, reach=[self.reach[a] for a in inst])
        return self._m

    def _conflict_masks(self):
        """conf[i] = edges that are co-usable with edge i and can share a read with it."""
        if self._conf is None:
            M = self._masks(); cou = M['cou']; reach = M['reach']; conf = [0] * len(self.inst)
            for i, ri in enumerate(reach):
                m = cou[i] >> (i + 1); j = i + 1
                while m:
                    low = (m & -m).bit_length() - 1
                    j += low; m >>= low + 1
                    if ri & reach[j]: conf[i] |= 1 << j; conf[j] |= 1 << i
                    j += 1
            self._conf = conf
        return self._conf

    @staticmethod
    def _bits(m):
        while m:
            low = m & -m; yield low.bit_length() - 1; m ^= low

    def conflicts(self):
        """{edge: [edges that are co-usable with it and may share a read with it]}"""
        inst = self.inst
        return {a: [inst[j] for j in self._bits(c)] for a, c in zip(inst, self._conflict_masks())}

    def exclusive(self):
        """Pairs of edges that could share a read but that no path can contain together because of their order
        (neither can follow the other).  Redundant for an exact solver; useful as cuts for an LP-based one."""
        M = self._masks(); reach = M['reach']; inst = self.inst; out = []
        full = (1 << len(inst)) - 1
        for i, ri in enumerate(reach):
            m = (full & ~(M['same_t'][i] | M['same_h'][i] | M['fol'][i] | M['pre'][i])) >> (i + 1)
            for d in self._bits(m):
                if ri & reach[i + 1 + d]: out.append((inst[i], inst[i + 1 + d]))
        return out

    def certified(self, max_inst=2500):
        """No edge conflicts with two edges that are co-usable with each other and jointly usable with it."""
        if len(self.comps) == 1 and (len(self.comps[0].tails) <= 2 or len(self.comps[0].heads) <= 2): return True
        if len(self.inst) > max_inst: return False
        conf = self._conflict_masks(); M = self._masks(); cou = M['cou']; fol = M['fol']; ok = True
        for a, ca in enumerate(conf):
            if ok and ca & (ca - 1):                         # at least two conflicts
                fa = fol[a]; m = ca
                while m and ok:
                    low = m & -m; b = low.bit_length() - 1; m ^= low
                    fb = fol[b]; ab = fa >> b & 1; ba = fb >> a & 1
                    for c in self._bits(m & cou[b]):         # c > b, conflicts with a, co-usable with b
                        fc = fol[c]; bc = fb >> c & 1; cb = fc >> b & 1; ac = fa >> c & 1; ca_ = fc >> a & 1
                        if (ab and (bc or ca_)) or (ba and (ac or cb)) or (ac and cb) or (bc and ca_): ok = False; break
        if SELF_CHECK: assert ok == self._certified_reference(max_inst)
        return ok

    def _certified_reference(self, max_inst=2500):
        """Plain version of certified() and of the masks, straight from the definitions (slow; for tests)."""
        inst = self.inst; M = self._masks()
        for i, a in enumerate(inst):
            for j, b in enumerate(inst):
                if i == j: continue
                assert bool(M['cou'][i] >> j & 1) == self.co_usable(a, b), (a, b)
                assert bool(M['fol'][i] >> j & 1) == self.follows(a, b), (a, b)
        N = {a: [] for a in inst}
        for i, a in enumerate(inst):
            for b in inst[i + 1:]:
                if self.reach[a] & self.reach[b] and self.co_usable(a, b): N[a].append(b); N[b].append(a)
        assert N == self.conflicts()
        ex = [(a, b) for i, a in enumerate(inst) for b in inst[i + 1:]
              if self.reach[a] & self.reach[b] and a[1][0] != b[1][0] and a[1][1] != b[1][1]
              and not self.follows(a, b) and not self.follows(b, a)]
        assert ex == self.exclusive()
        for a, ns in N.items():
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


def _boundary(P, C):
    """(number of entries, number of exits) of a hidden component, counting 'the path starts / ends inside'."""
    G = P.G; tails = set(); heads = set(); s = e = 0
    for x in C:
        for u in G.predecessors(x):
            if u not in C: tails.add(u)
        for v in G.successors(x):
            if v not in C: heads.add(v)
        if P.g[x] != NEG: s = 1
        if P.h[x] != NEG: e = 1
    return len(tails) + s, len(heads) + e


def _hopeless(P, C, paired, max_pairs):
    """Cheap pre-test for large graphs: with this many entry / exit pairs the group is treated as not certified
    without building it (Group.certified gives up above max_inst edges anyway).  Only affects speed and
    which vertices end up hidden."""
    nt, nh = _boundary(P, C)
    return nt * nh * (2 if paired else 1) > max_pairs


def _net_saving(P, C, g):
    """Size of what hiding the group removes (vertices and edges) minus what it adds (edges, virtual vertices and
    pair terms; every conflicting pair is counted as a pair term).  Only used by size_aware selection."""
    G = P.G
    removed = len(C) + sum(G.in_degree(x) + G.out_degree(x) for x in C) - G.subgraph(C).number_of_edges()
    added = len(g.inst) + sum(c.bit_count() for c in g._conflict_masks()) // 2 + 2 * len(g.comps)
    return removed * len(g.comps) - added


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
                         max_cut=600, max_pairs=10000, log=None, size_aware=False):
    """candidates: acyclic set of vertices, at most one side of every symmetric read.  Their mates are hidden
    with them.  Shrinks the set until every group is certified, then (rehide) tries to hide visible vertices
    of `pool` again one at a time.  Returns (hidden set, groups).

    strategy 'in' / 'out' / 'min': make the first merge points / last split points of a rejected component
    visible (as in mimo_compress).  'cut': make visible the single vertex that leaves the fewest hidden
    vertices in pieces of a bad shape.  All of this is heuristic; every group returned is certified.

    size_aware: keep a group only if hiding it makes the model smaller (_net_saving > 0), and re-hide a vertex
    only if that increases the total saving.  Default off: hide as many vertices as possible."""
    G = P.G; X0 = set(candidates)
    good = {}                                                # frozenset(component on the canonical side) -> Group
    todo = [frozenset(C) for C in nx.weakly_connected_components(G.subgraph(X0))]
    shape = {}

    def proxy_ok(C):
        C = frozenset(C)
        if C not in shape: shape[C] = _shape_ok(P, C, next(iter(C)) in mate)
        return shape[C]
    n_iter = 0
    while todo:
        C = todo.pop(); n_iter += 1
        if log and n_iter % 500 == 0:
            log('  shrink: %d steps, %d pieces waiting, %d accepted, %d candidates left' % (n_iter, len(todo), len(good), len(X0)))
        g = None
        if not (certify and _hopeless(P, C, next(iter(C)) in mate, max_pairs)):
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
            In, Out, sub = _frontiers(G, C)                  # every hidden neighbour of C is in C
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
    gain = {}
    if size_aware:
        for C in list(good):
            gain[C] = _net_saving(P, C, good[C])
            if gain[C] <= 0: del good[C], gain[C]; X0 -= C
        if log: log('  size-aware: %d pieces kept after shrinking, %d hidden' % (len(good), len(X0)))
    if rehide and certify and pool is not None:
        comp = {x: C for C in good for x in C}
        changed = True; n_pass = 0; failed = set()           # failed: candidate components already rejected
        while changed:
            changed = False; n_pass += 1
            if log: log('  re-hide pass %d: %d hidden, %d to try' % (n_pass, len(X0), len(set(pool) - X0)))
            for v in sorted(set(pool) - X0, key=str):
                near = {comp[y] for y in list(G.predecessors(v)) + list(G.successors(v)) if y in comp}
                C = frozenset({v}.union(*near))
                if C in failed: continue
                failed.add(C)
                if _hopeless(P, C, v in mate, max_pairs): continue
                if not nx.is_directed_acyclic_graph(G.subgraph(C)): continue
                g = _group(P, C, mate, reach)
                if not g.certified(): continue
                if size_aware:
                    gn = _net_saving(P, C, g)
                    if gn <= sum(gain[D] for D in near): continue
                    for D in near: del gain[D]
                    gain[C] = gn
                for D in near: del good[D]
                good[C] = g; X0.add(v); changed = True
                for x in C: comp[x] = C
    X = X0 | {mate[x] for x in X0 if x in mate}
    return X, [good[C] for C in sorted(good, key=lambda C: min(map(str, C)))]


# ----------------------------------------------------------------------------------------------
# compression
# ----------------------------------------------------------------------------------------------
def compress_strand(P, fvs=('greedy', 'min'), strategies=('in', 'out', 'min', 'cut'), prune=True, certify=True,
                    rehide=True, use_reach=True, labeling=None, max_cut=600, max_pairs=10000,
                    orient_exact_limit=3000, orient_time_limit=120, log=None, size_aware=False):
    """Like mimo_compress.compress, for graphs that contain both orientations of their reads.
    max_cut, max_pairs, orient_*: speed limits for large graphs (see choose_hidden_strand, two_face_reads);
    size_aware: hide a block only when that makes the model smaller, and pick the trial with the largest saving
    (default: hide as many vertices as possible);
    log: optional function(str) for progress messages."""
    import time
    t0 = time.time()
    say = (lambda s: log('[%6.1fs] %s' % (time.time() - t0, s))) if log else (lambda s: None)
    G = P.G
    mate, sym = strand_structure(P)
    count = {}
    for v in G:
        if P.phys[v] is not None: count[P.phys[v]] = count.get(P.phys[v], 0) + 1
    forced = {v for v in G if v not in sym and P.phys[v] is not None and count[P.phys[v]] > 1}
    if labeling is not None: side, both = labeling; info = dict(method='given')        # for experiments
    else: side, both, info = two_face_reads(P, mate, sym, orient_exact_limit, orient_time_limit) if sym else ({}, set(), {})
    say('orientation: %s' % info)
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
        X, groups = choose_hidden_strand(P, cand, mate, st, certify, rehide, set(rest), reach, max_cut, max_pairs,
                                         log and say, size_aware)
        say('trial fvs=%s strategy=%s: %d vertices hidden, %d visible' % (name, st, len(X), len(G) - len(X)))
        key = (len(G) - len(X), name, st)
        if size_aware: key = (-sum(_net_saving(P, g.comps[0].C, g) for g in groups), name, st)
        if best is None or key < best[0]: best = (key, X, groups)
    (_, name, st), X, groups = best
    K = _build_strand(P, X, groups, prune)
    say('built: %d nodes, %d edges, %d pair terms' % (len(K.nodes), len(K.edges), len(K.pairs)))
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
