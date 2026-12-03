"""Exact compression on a bidirected overlap graph (one node per read, orientation marks on edge ends).

Model.  Every read r has two ends, L and R.  A bidirected edge joins one end of a read to one end of
another read.  A path enters a read through one end and leaves it through the other; every read is
used at most once.  Value of a path:

    val = tau(first read, its free end) + sum_r c_r + sum_e w_e + tau(last read, its free end)

tau(r, end) = -inf means the path may not terminate at r with that end free.  A path and its
reverse complement are the same object here, so nothing is counted twice.

Relation to the oriented ("doubled") digraph used so far: read r becomes r+ and r-; an arc a^s -> b^t
and its mirror b^-t -> a^-s are ONE bidirected edge between end OUT[s] of a and end IN[t] of b
(OUT = {+: R, -: L}, IN = {+: L, -: R}).  g(r+) = h(r-) = tau(r, L), h(r+) = g(r-) = tau(r, R).

Compression.  Reads are split into visible and hidden.  Hidden reads get one orientation sigma each
so that (1) every edge between two hidden reads agrees with sigma and (2) the hidden reads, oriented
by sigma, form an acyclic digraph.  A weakly connected hidden block C is then a DAG that a path can
cross forwards (as C) or backwards (as its mirror image), any number of times.  The block is replaced by

  * one bidirected edge per (entry, exit) slot, valued by the best hidden path (DAG dynamic program),
  * one terminal node per block for paths that start or end inside it,
  * pair corrections kappa(e1, e2) <= 0 for two block edges used together.  The same number is valid
    whether the two edges are crossed in the same or in opposite directions, because two hidden
    paths, one in C and one in the mirror of C, share a read exactly when their images in C share a
    vertex.  So the correction table lives on bidirected edges.

Certificate.  Work with the oriented edges of the block: every slot (tail, head) and its mirror
(mirror(head), mirror(tail)).  Two oriented edges are "co-usable" unless a legal path can never contain
both (same tail, same head, a 2-cycle, a whole-path slot, or the two edges touch the two sides of
one visible read).  They "conflict" if they are co-usable and some hidden read can lie on both.  The
block is accepted iff no oriented edge conflicts with two edges that are themselves co-usable.  Then
the conflicts among the edges of any legal path form a matching and pair corrections are exact.

The block DP (best path, best pair of disjoint paths) is reused from mimo_compress.py (the single-strand compressor);
the solvers and the restore step are reused from mimo_solve.py through BiCompressed.expand().
"""
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))      # mimo_compress.py / mimo_solve.py next to this file
from mimo_compress import NEG, START, END, Problem, Compressed, Component, greedy_fvs, _frontiers   # noqa: E402

OUT = {'+': 'R', '-': 'L'}        # end through which an oriented read is left
IN = {'+': 'L', '-': 'R'}         # end through which an oriented read is entered
PORT = 'P'                        # the only end of a terminal node


def flip(v):
    return v[:-1] + ('-' if v[-1] == '+' else '+')


def flip_path(p):
    return [flip(v) for v in reversed(p)]


def _leave(node, end):            # oriented vertex that leaves `node` through `end`
    return node + ('+' if end == 'R' else '-')


def _enter(node, end):            # oriented vertex that enters `node` through `end`
    return node + ('+' if end == 'L' else '-')


# ----------------------------------------------------------------------------------------------
# the bidirected instance
# ----------------------------------------------------------------------------------------------
class BiProblem:
    """reads: list of names.  edges: iterable of (a, end_a, b, end_b, w) with ends in 'L' / 'R'.
    c: {read: reward}.  tau: {(read, end): prize}; tau=None means every end is free (0);
    with a dict, missing entries are -inf.  Parallel edges on the same pair of ends keep the larger w."""

    def __init__(self, reads, edges, c=None, tau=None):
        self.reads = list(reads)
        rs = set(self.reads)
        self.c = {r: float((c or {}).get(r, 0.0)) for r in self.reads}
        self.tau = {(r, e): (0.0 if tau is None else float(tau.get((r, e), NEG))) for r in self.reads for e in 'LR'}
        self.arcs = {}                                    # (u, v) -> w on oriented names, closed under mirror
        for a, ea, b, eb, w in edges:
            if a == b or a not in rs or b not in rs: continue
            u, v = _leave(a, ea), _enter(b, eb)
            w = float(w)
            if (u, v) in self.arcs and self.arcs[(u, v)] >= w: continue
            self.arcs[(u, v)] = w; self.arcs[(flip(v), flip(u))] = w
        self.adj = {(r, e): [] for r in self.reads for e in 'LR'}   # (read, end) -> [(read2, end2, w)]
        for (u, v), w in self.arcs.items():
            self.adj[(u[:-1], OUT[u[-1]])].append((v[:-1], IN[v[-1]], w))

    @property
    def n_edges(self):
        return len(self.arcs) // 2

    @staticmethod
    def from_digraph(G, w, c=None, tau=None):
        """Fold an oriented digraph (nodes named read+ / read-) into a bidirected instance.
        Raises if the digraph is not closed under reverse complement."""
        reads = sorted({v[:-1] for v in G})
        edges = []
        for u, v in G.edges():
            if u[:-1] == v[:-1]: continue
            m = (flip(v), flip(u))
            if not G.has_edge(*m): raise ValueError('arc %r -> %r has no mirror' % (u, v))
            if float(w[(u, v)]) != float(w[m]): raise ValueError('arc %r -> %r: mirror has another score' % (u, v))
            edges.append((u[:-1], OUT[u[-1]], v[:-1], IN[v[-1]], w[(u, v)]))
        return BiProblem(reads, edges, c, tau)

    def oriented(self):
        """The same instance as a doubled digraph (mimo_compress.Problem)."""
        G = nx.DiGraph()
        G.add_nodes_from(r + s for r in self.reads for s in '+-')
        G.add_edges_from(self.arcs)
        V = list(G)
        return Problem(G, self.arcs, {v: self.c[v[:-1]] for v in V}, {v: v[:-1] for v in V},
                       g={v: self.tau[(v[:-1], IN[v[-1]])] for v in V},
                       h={v: self.tau[(v[:-1], OUT[v[-1]])] for v in V})

    def value(self, path):
        """path = oriented names in order.  (value, reason); -inf if the path is not legal."""
        if not path: return NEG, 'empty'
        rd = [v[:-1] for v in path]
        if len(set(rd)) != len(rd): return NEG, 'repeated read'
        val = self.tau[(rd[0], IN[path[0][-1]])]
        if val == NEG: return NEG, 'start not allowed'
        t = self.tau[(rd[-1], OUT[path[-1][-1]])]
        if t == NEG: return NEG, 'end not allowed'
        val += t + sum(self.c[r] for r in rd)
        for a, b in zip(path, path[1:]):
            if (a, b) not in self.arcs: return NEG, 'missing edge %r -> %r' % (a, b)
            val += self.arcs[(a, b)]
        return val, 'ok'

    def brute(self):
        """Exhaustive search written directly on read ends (does not use the doubled digraph).
        Returns (value, path as oriented names)."""
        adj = self.adj; c = self.c; tau = self.tau
        other = {'L': 'R', 'R': 'L'}
        best = [NEG, None]

        def dfs(r, out_end, val, used, path):
            t = tau[(r, out_end)]
            if t != NEG and val + t > best[0]: best[0] = val + t; best[1] = list(path)
            for r2, e2, w in adj[(r, out_end)]:
                if r2 in used: continue
                used.add(r2); path.append(_enter(r2, e2))
                dfs(r2, other[e2], val + w + c[r2], used, path)
                used.discard(r2); path.pop()

        for r in self.reads:
            for free in 'LR':
                if tau[(r, free)] == NEG: continue
                dfs(r, other[free], tau[(r, free)] + c[r], {r}, [_enter(r, free)])
        return best[0], best[1]


def tau_fixed(reads, start, end):
    """tau for a path that runs from oriented vertex `start` to oriented vertex `end`
    (equivalently from mirror(end) to mirror(start)): only those two read ends may stay free."""
    tau = {(r, e): NEG for r in reads for e in 'LR'}
    tau[(start[:-1], IN[start[-1]])] = 0.0
    tau[(end[:-1], OUT[end[-1]])] = 0.0
    return tau


# ----------------------------------------------------------------------------------------------
# half view: hidden reads in orientation sigma, visible reads in both orientations
# ----------------------------------------------------------------------------------------------
def half_view(BP, sigma):
    """sigma: {hidden read: '+' | '-'}.  Returns (Problem, set of hidden oriented vertices).
    Every arc of the doubled digraph is either in this view or the mirror of an arc in it."""
    keep = []
    for r in BP.reads:
        if r in sigma: keep.append(r + sigma[r])
        else: keep += [r + '+', r + '-']
    ks = set(keep)
    G = nx.DiGraph(); G.add_nodes_from(keep)
    w = {}
    for (u, v), x in BP.arcs.items():
        if u in ks and v in ks: G.add_edge(u, v); w[(u, v)] = x
        elif u[:-1] in sigma and v[:-1] in sigma and ((u in ks) != (v in ks)):
            raise ValueError('hidden reads %r and %r are joined by an edge that disagrees with sigma' % (u[:-1], v[:-1]))
    P = Problem(G, w, {v: BP.c[v[:-1]] for v in keep}, {v: v[:-1] for v in keep},
                g={v: BP.tau[(v[:-1], IN[v[-1]])] for v in keep},
                h={v: BP.tau[(v[:-1], OUT[v[-1]])] for v in keep})
    return P, {r + s for r, s in sigma.items()}


# ----------------------------------------------------------------------------------------------
# block with the bidirected certificate
# ----------------------------------------------------------------------------------------------
def _real(x):
    return x != START and x != END


def mirror_slot(s):
    t, h = s
    return (START if h == END else flip(h), END if t == START else flip(t))


def co_usable(e1, e2, reaches=None):
    """May a legal path contain both oriented edges?  False only when that is impossible.
    All virtual starts count as one tail and all virtual ends as one head (a path has one of each).
    reaches(u, v): can oriented vertex u reach v in the original doubled digraph (None = assume yes)."""
    (t1, h1), (t2, h2) = e1, e2
    if t1 == t2 or h1 == h2: return False
    if (t1 == START and h1 == END) or (t2 == START and h2 == END): return False
    if t1 == h2 and t2 == h1: return False                     # 2-cycle
    for a in (t1, h1):
        if not _real(a): continue
        for b in (t2, h2):
            if _real(b) and a != b and a[:-1] == b[:-1]: return False   # both sides of one read
    if reaches is not None:                                    # one of the two edges has to come first
        if not ((h1 != END and t2 != START and (h1 == t2 or reaches(h1, t2))) or
                (h2 != END and t1 != START and (h2 == t1 or reaches(h2, t1)))): return False
    return True


def reachability(BP):
    """reaches(u, v) on the doubled digraph, through its strongly connected components."""
    G = nx.DiGraph(); G.add_nodes_from(r + s for r in BP.reads for s in '+-'); G.add_edges_from(BP.arcs)
    Cd = nx.condensation(G); scc = Cd.graph['mapping']; bits = {}
    for c in reversed(list(nx.topological_sort(Cd))):
        b = 1 << c
        for d in Cd.successors(c): b |= bits[d]
        bits[c] = b
    return lambda u, v: bool((bits[scc[u]] >> scc[v]) & 1)


class BiComponent(Component):
    """Hidden block in its sigma orientation.  Slots are the forward ones; every slot also stands for its
    mirror (the same bidirected edge crossed the other way).

    conflicts() and certified() work on bit masks over slot numbers (one Python integer per slot), which is
    what makes blocks with hundreds of slots affordable.  conflicts_reference() / certified_reference() are
    the direct pair-by-pair versions; they define the result and are kept for testing."""

    def __init__(self, P, C, mirror_aware=True, reaches=None):
        super().__init__(P, C)
        self.mirror_aware = mirror_aware; self.reaches = reaches
        self.slots = [s for s in self.slots if not (_real(s[0]) and _real(s[1]) and s[0][:-1] == s[1][:-1])]
        self.reach = {s: self.reach[s] for s in self.slots}
        self._tables = None

    # ---- reference versions: one co_usable() call per pair ----
    def conflicts_reference(self):
        """{slot: [(slot2, mode)]}  mode 'same': both forward; 'opp': slot forward, slot2 mirrored."""
        N = {s: [] for s in self.slots}
        S = self.slots; R = self.reaches
        for i, s in enumerate(S):
            for t in S[i + 1:]:
                if not (self.reach[s] & self.reach[t]): continue
                if co_usable(s, t, R): N[s].append((t, 'same')); N[t].append((s, 'same'))
                if self.mirror_aware and co_usable(s, mirror_slot(t), R): N[s].append((t, 'opp')); N[t].append((s, 'opp'))
        return N

    def certified_reference(self, max_slots=2500):
        if len(self.slots) > max_slots: return False
        for s, ns in self.conflicts_reference().items():
            part = [t if mode == 'same' else mirror_slot(t) for t, mode in ns]
            for i, a in enumerate(part):
                for b in part[i + 1:]:
                    if co_usable(a, b, self.reaches): return False
        return True

    # ---- the same on bit masks ----
    def _co_usable_masks(self, E):
        """[mask]: bit j of entry i is set iff forward slot i and oriented edge E[j] are co-usable.
        Follows co_usable() rule by rule, a whole row at a time."""
        R = self.reaches; byT = {}; byH = {}
        for j, (t, h) in enumerate(E):
            byT[t] = byT.get(t, 0) | (1 << j); byH[h] = byH.get(h, 0) | (1 << j)
        whole = byT.get(START, 0) & byH.get(END, 0); every = (1 << len(E)) - 1
        after = {}; before = {}                          # edges that can follow head h / precede tail t

        def can_follow(h):
            if h not in after:
                after[h] = 0 if h == END else sum_or(m for t2, m in byT.items() if t2 != START and (t2 == h or R(h, t2)))
            return after[h]

        def can_precede(t):
            if t not in before:
                before[t] = 0 if t == START else sum_or(m for h2, m in byH.items() if h2 != END and (h2 == t or R(h2, t)))
            return before[t]
        out = []
        for (t, h) in self.slots:
            if t == START and h == END: out.append(0); continue
            ex = byT.get(t, 0) | byH.get(h, 0) | whole | (byT.get(h, 0) & byH.get(t, 0))
            for a in (t, h):
                if _real(a): f = flip(a); ex |= byT.get(f, 0) | byH.get(f, 0)        # both sides of one read
            ok = every if R is None else (can_follow(h) | can_precede(t))
            out.append(ok & ~ex)
        return out

    def _masks(self):
        """(FF, FM, NF, NM): co-usable with forward slot j / with the mirror of slot j, and the same
        restricted to slots that share a hidden read (= conflicts)."""
        if self._tables is None:
            S = self.slots
            FF = self._co_usable_masks(S)
            FM = self._co_usable_masks([mirror_slot(s) for s in S]) if self.mirror_aware else [0] * len(S)
            through = {}; share = {}                    # hidden vertex -> slots that can pass it
            for j, s in enumerate(S):
                for x in _bits(self.reach[s]): through[x] = through.get(x, 0) | (1 << j)
            NF = []; NM = []
            for j, s in enumerate(S):
                r = self.reach[s]
                if r not in share: share[r] = sum_or(through[x] for x in _bits(r)) 
                sh = share[r] & ~(1 << j)
                NF.append(FF[j] & sh); NM.append(FM[j] & sh)
            self._tables = (FF, FM, NF, NM)
        return self._tables

    def conflicts(self):
        """{slot: [(slot2, mode)]}  mode 'same': both forward; 'opp': slot forward, slot2 mirrored."""
        S = self.slots; _, _, NF, NM = self._masks(); N = {}
        for i, s in enumerate(S):
            both = NF[i] | NM[i]; N[s] = ns = []
            for j in _bits(both):
                if (NF[i] >> j) & 1: ns.append((S[j], 'same'))
                if (NM[i] >> j) & 1: ns.append((S[j], 'opp'))
        return N

    def certified(self, max_slots=2500):
        if len(self.slots) > max_slots: return False
        FF, FM, NF, NM = self._masks()
        for i in range(len(self.slots)):
            nf, nm = NF[i], NM[i]
            for j in _bits(nf):                           # forward j against forward / mirrored partners of i
                if (FF[j] & nf) or (FM[j] & nm): return False
            for j in _bits(nm):                           # two mirrored edges are co-usable iff the forward ones are
                if FF[j] & nm: return False
        return True


def sum_or(masks):
    m = 0
    for x in masks: m |= x
    return m


def _bits(m):
    while m:
        low = m & -m; yield low.bit_length() - 1; m ^= low


# ----------------------------------------------------------------------------------------------
# choosing sigma and the hidden set (heuristics; correctness only depends on the certificate)
# ----------------------------------------------------------------------------------------------
def _read_edges(BP):
    """[(a, b, parity, arc)] one per bidirected edge; parity 0 = the two reads have the same sign on the arc."""
    out = []; seen = set()
    for (u, v) in BP.arcs:
        k = min((u, v), (flip(v), flip(u)))
        if k in seen: continue
        seen.add(k)
        out.append((k[0][:-1], k[1][:-1], int(k[0][-1] != k[1][-1]), k))
    return out


def _hidden_digraph(BP, sigma):
    H = nx.DiGraph(); H.add_nodes_from(r + s for r, s in sigma.items())
    for (u, v) in BP.arcs:
        if u in H and v in H: H.add_edge(u, v)
    return H


def choose_greedy(BP, rng=None):
    """sigma by a maximum-weight spanning forest of the signed read graph plus single-read flips;
    then a greedy vertex cover of the edges that still disagree, then a greedy feedback vertex set."""
    RE = _read_edges(BP)
    T = nx.Graph(); T.add_nodes_from(BP.reads)
    for a, b, q, k in RE:
        wt = abs(BP.arcs[k])
        if not T.has_edge(a, b) or T[a][b]['weight'] < wt: T.add_edge(a, b, weight=wt, q=q)
    F = nx.maximum_spanning_tree(T)
    sg = {}
    for r in BP.reads:
        if r in sg: continue
        sg[r] = 0; stack = [r]
        while stack:
            x = stack.pop()
            for y in F[x]:
                if y not in sg: sg[y] = sg[x] ^ F[x][y]['q']; stack.append(y)
    inc = {r: [] for r in BP.reads}
    for a, b, q, k in RE: inc[a].append((b, q)); inc[b].append((a, q))
    improved = True
    while improved:
        improved = False
        for r in BP.reads:
            bad = sum(1 for b, q in inc[r] if sg[r] ^ sg[b] != q)
            if 2 * bad > len(inc[r]): sg[r] ^= 1; improved = True
    badE = [(a, b) for a, b, q, k in RE if sg[a] ^ sg[b] != q]
    vis = set()
    while badE:
        deg = {}
        for a, b in badE: deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        x = max(sorted(deg), key=lambda r: deg[r])
        vis.add(x); badE = [(a, b) for a, b in badE if a != x and b != x]
    sigma = {r: '+-'[sg[r]] for r in BP.reads if r not in vis}
    F = greedy_fvs(_hidden_digraph(BP, sigma))
    for v in F: sigma.pop(v[:-1])
    return sigma


def choose_milp(BP, max_rounds=200, time_limit=60, max_reads=3000):
    """Fewest visible reads such that the hidden ones admit sigma (all hidden-hidden edges agree) and are
    acyclic: MILP with lazily added cycle rows.  Falls back to choose_greedy."""
    if len(BP.reads) > max_reads or not BP.arcs: return choose_greedy(BP)
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    R = BP.reads; n = len(R); ix = {r: i for i, r in enumerate(R)}
    RE = _read_edges(BP)
    rows = []; lo = []
    for a, b, q, k in RE:                       # v_a + v_b >= [s_a xor s_b != q]
        i, j = ix[a], ix[b]
        if q == 0:
            rows.append({i: 1, j: 1, n + i: -1, n + j: 1}); lo.append(0)
            rows.append({i: 1, j: 1, n + i: 1, n + j: -1}); lo.append(0)
        else:
            rows.append({i: 1, j: 1, n + i: -1, n + j: -1}); lo.append(-1)
            rows.append({i: 1, j: 1, n + i: 1, n + j: 1}); lo.append(1)
    cost = np.concatenate([np.ones(n), np.zeros(n)])
    ub = np.ones(2 * n); ub[n] = 0              # fix the sign of one read (global flip symmetry)

    def short_cycles(H):
        out = []
        for comp in nx.strongly_connected_components(H):
            if len(comp) < 2: continue
            sub = H.subgraph(comp); seen = set()
            for v in sorted(comp):
                if v in seen: continue
                best = None
                for s in sub.successors(v):
                    try: p = nx.shortest_path(sub, s, v)
                    except nx.NetworkXNoPath: continue
                    if best is None or len(p) < len(best): best = p
                if best: out.append(best); seen.update(best)
        return out
    for _ in range(max_rounds):
        A = lil_matrix((len(rows), 2 * n))
        for r, ent in enumerate(rows):
            for j, val in ent.items(): A[r, j] = val
        res = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, np.inf), integrality=np.ones(2 * n),
                   bounds=Bounds(np.zeros(2 * n), ub), options={'time_limit': time_limit})
        if res.x is None: return choose_greedy(BP)
        sigma = {R[i]: '+-'[int(res.x[n + i] > 0.5)] for i in range(n) if res.x[i] < 0.5}
        cyc = short_cycles(_hidden_digraph(BP, sigma))
        if not cyc: return sigma
        for cy in cyc:
            rows.append({ix[r]: 1 for r in {v[:-1] for v in cy}}); lo.append(1)
    return choose_greedy(BP)


def _blocks(BP, sigma, mirror_aware=True, reaches=None):
    P, X = half_view(BP, sigma)
    return P, X, [BiComponent(P, C, mirror_aware, reaches) for C in nx.weakly_connected_components(P.G.subgraph(X))]


def shrink_until_certified(BP, sigma, strategy='min', mirror_aware=True, certify=True, reaches=None, reabsorb=True):
    """Make reads visible until every hidden block passes the certificate, then try to hide each of the
    removed reads again, one at a time.  Returns (sigma, P, comps)."""
    start = dict(sigma); sigma = dict(sigma)
    while True:
        P, X, comps = _blocks(BP, sigma, mirror_aware, reaches)
        G = P.G; sub = G.subgraph(X)
        bad = [K for K in comps if not K.certified()] if certify else []
        if not bad: break
        B = set().union(*[K.C for K in bad])
        In, Out, _ = _frontiers(G, X)
        inv = {x for x in B if len(In[x]) >= 2}; outv = {x for x in B if len(Out[x]) >= 2}
        m_in = {x for x in inv if not any(p in inv for p in sub.predecessors(x))}
        m_out = {x for x in outv if not any(q in outv for q in sub.successors(x))}
        opts = [s for s in (m_in, m_out) if s]
        if not opts: pick = {max(sorted(B), key=lambda x: G.in_degree(x) + G.out_degree(x))}
        elif strategy == 'in': pick = m_in or m_out
        elif strategy == 'out': pick = m_out or m_in
        else: pick = min(opts, key=len)
        for x in pick: sigma.pop(x[:-1])
    if reabsorb and certify:
        # Same test as building half_view(BP, trial) for every trial, but local: the half view is the doubled
        # digraph without the mirror vertices of the hidden reads, so hiding one more read removes one vertex.
        PV = BP.oriented(); Gf = PV.G
        gone = {flip(r + s) for r, s in sigma.items()}; X = {r + s for r, s in sigma.items()}
        PV.G = nx.subgraph_view(Gf, filter_node=lambda v: v not in gone)
        changed = True; failed = {}                          # read -> the block it was last rejected with
        while changed:
            changed = False
            for r in sorted(set(start) - set(sigma)):
                x = r + start[r]; gone.add(flip(x)); X.add(x)
                C = {x}; stack = [x]                         # the hidden block that x would belong to
                while stack:
                    y = stack.pop()
                    for z in list(Gf.pred[y]) + list(Gf.succ[y]):
                        if z in X and z not in C: C.add(z); stack.append(z)
                # the verdict depends on the block only (its visible neighbours cannot change without it)
                if failed.get(r) != C and BiComponent(PV, C, mirror_aware, reaches).certified():
                    sigma[r] = start[r]; changed = True
                else: gone.discard(flip(x)); X.discard(x); failed[r] = C
        P, X, comps = _blocks(BP, sigma, mirror_aware, reaches)
    return sigma, P, comps


# ----------------------------------------------------------------------------------------------
# compressed bidirected instance
# ----------------------------------------------------------------------------------------------
class BiCompressed:
    """nodes: {id: dict(c, tauL, tauR, kind)}   kind 'read' | 'terminal' (a terminal has one end, PORT,
                                               carries no read and may absorb both ends of the path)
    edges: [dict(id, a, ea, b, eb, w, via)]    via = block number, None for an original edge
    pairs: {(id1, id2): kappa}                 id1 < id2; -inf = the two edges may not be used together
    restore: {edge id: [oriented reads]}       the hidden walk when the edge is crossed from a to b
    pair_restore: {(id1, id2): ([..], [..])}   the walks to use when both edges are in the solution"""

    def __init__(self):
        self.nodes = {}; self.edges = []; self.pairs = {}
        self.restore = {}; self.pair_restore = {}; self.stats = {}
        self.sigma = {}; self.block = {}                    # hidden read -> orientation / block number

    def to_json(self):
        f = lambda x: None if x == NEG else x
        return dict(
            nodes=[dict(id=k, c=d['c'], tauL=f(d['tauL']), tauR=f(d['tauR']), kind=d['kind']) for k, d in self.nodes.items()],
            edges=[dict(e) for e in self.edges],
            pairs=[dict(e1=a, e2=b, kappa=f(k)) for (a, b), k in self.pairs.items()],
            restore=[dict(edge=k, path=v) for k, v in self.restore.items()],
            pair_restore=[dict(e1=a, e2=b, path1=p, path2=q) for (a, b), (p, q) in self.pair_restore.items()],
            hidden_orientation=self.sigma, hidden_block=self.block, stats=self.stats)

    @staticmethod
    def from_json(d):
        K = BiCompressed(); f = lambda x: NEG if x is None else x
        for n in d['nodes']: K.nodes[n['id']] = dict(c=n['c'], tauL=f(n['tauL']), tauR=f(n['tauR']), kind=n['kind'])
        K.edges = [dict(e) for e in d['edges']]
        K.pairs = {(p['e1'], p['e2']): f(p['kappa']) for p in d['pairs']}
        K.restore = {r['edge']: list(r['path']) for r in d['restore']}
        K.pair_restore = {(r['e1'], r['e2']): (list(r['path1']), list(r['path2'])) for r in d['pair_restore']}
        K.stats = d.get('stats', {}); K.sigma = d.get('hidden_orientation', {}); K.block = d.get('hidden_block', {})
        return K

    def expand(self):
        """Doubled digraph form (mimo_compress.Compressed) for the existing solvers.  Bidirected edge i
        becomes arc 2i (a to b) and arc 2i+1 (its mirror); a correction applies to all four arc pairs."""
        D = Compressed()
        term = {k for k, d in self.nodes.items() if d['kind'] == 'terminal'}
        for k, d in self.nodes.items():
            if k in term:
                D.nodes[k + '>'] = dict(c=0.0, g=0.0, h=NEG, phys=None, kind='start')
                D.nodes[k + '<'] = dict(c=0.0, g=NEG, h=0.0, phys=None, kind='end')
            else:
                D.nodes[k + '+'] = dict(c=d['c'], g=d['tauL'], h=d['tauR'], phys=k, kind='orig')
                D.nodes[k + '-'] = dict(c=d['c'], g=d['tauR'], h=d['tauL'], phys=k, kind='orig')
        leave = lambda n, e: n + '>' if n in term else _leave(n, e)
        enter = lambda n, e: n + '<' if n in term else _enter(n, e)
        arcs = {}
        for e in self.edges:
            i = e['id']
            D.edges.append(dict(id=2 * i, u=leave(e['a'], e['ea']), v=enter(e['b'], e['eb']), w=e['w'], via=e['via']))
            arcs[i] = [2 * i]
            if i in self.restore: D.restore[2 * i] = list(self.restore[i])
            if e['a'] in term and e['b'] in term: continue          # whole path inside a block: one arc
            D.edges.append(dict(id=2 * i + 1, u=leave(e['b'], e['eb']), v=enter(e['a'], e['ea']), w=e['w'], via=e['via']))
            arcs[i].append(2 * i + 1)
            if i in self.restore: D.restore[2 * i + 1] = flip_path(self.restore[i])
        for (i, j), k in self.pairs.items():
            for p in arcs[i]:
                for q in arcs[j]:
                    D.pairs[(p, q)] = k
                    if (i, j) in self.pair_restore:
                        pa, pb = self.pair_restore[(i, j)]
                        D.pair_restore[(p, q)] = (pa if p % 2 == 0 else flip_path(pa), pb if q % 2 == 0 else flip_path(pb))
        # which hidden oriented vertices are the same read: lets mimo_solve.solve_milp write one capacity
        # row per hidden read instead of one per orientation (much tighter LP relaxation)
        D.hidden_phys = {v: v[:-1] for p in list(D.restore.values()) + [q for pq in D.pair_restore.values() for q in pq]
                         for v in p if v not in D.nodes}
        D.stats = dict(self.stats)
        return D


def compress_bi(BP, sigma=None, methods=('greedy', 'milp'), strategies=('in', 'out', 'min'), prune=True,
                mirror_aware=True, certify=True, use_reach=True, reabsorb=True):
    """Return a BiCompressed instance equivalent to BP.  `sigma` forces the hidden reads and their
    orientation (shrunk until certified); otherwise several heuristic choices are tried, smallest kept."""
    reaches = reachability(BP) if use_reach else None
    trials = []
    if sigma is not None: trials.append(('given', 'min', dict(sigma)))
    else:
        seen = set()
        for name in methods:
            sg = choose_greedy(BP) if name == 'greedy' else choose_milp(BP)
            key = frozenset(sg.items())
            if key in seen: continue
            seen.add(key)
            for st in strategies: trials.append((name, st, sg))
    best = None
    for name, st, sg in trials:
        sg2, P, comps = shrink_until_certified(BP, sg, st, mirror_aware, certify, reaches, reabsorb)
        key = (len(BP.reads) - len(sg2) + len(comps), len(BP.reads) - len(sg2), name, st)
        if best is None or key < best[0]: best = (key, sg2, P, comps, len(sg))
    (_, _, name, st), sg, P, comps, cand = best
    K = _build(BP, sg, P, comps, prune)
    K.stats.update(original_reads=len(BP.reads), original_edges=BP.n_edges, hidden=len(sg),
                   visible=len(BP.reads) - len(sg), hidden_candidates_before_certificate=cand,
                   hidden_blocks=len(comps), largest_hidden_block=max([len(c.C) for c in comps], default=0),
                   hidden_flipped=sum(1 for s in sg.values() if s == '-'), choice=dict(method=name, strategy=st))
    K.sigma = sg; K.block = {x[:-1]: ci for ci, C in enumerate(comps) for x in C.C}
    return K


def _build(BP, sigma, P, comps, prune=True):
    K = BiCompressed()
    for r in BP.reads:
        if r not in sigma: K.nodes[r] = dict(c=BP.c[r], tauL=BP.tau[(r, 'L')], tauR=BP.tau[(r, 'R')], kind='read')
    opts = []                                              # dict(a, ea, b, eb, w, via, path, hid)
    for a, b, q, k in _read_edges(BP):
        if a in sigma or b in sigma: continue
        u, v = k
        opts.append(dict(a=a, ea=OUT[u[-1]], b=b, eb=IN[v[-1]], w=BP.arcs[k], via=None, path=None, hid=set()))
    pair_raw = []; n_conf = 0; n_opp = 0                   # (option 1, option 2, kappa, walk 1, walk 2)
    for ci, C in enumerate(comps):
        tn = '__X%d__' % ci; loc = {}
        for s in C.slots:
            val, path = C.best_single(s)
            if val == NEG: continue
            t, h = s
            a, ea = (tn, PORT) if t == START else (t[:-1], OUT[t[-1]])
            b, eb = (tn, PORT) if h == END else (h[:-1], IN[h[-1]])
            full = ([] if t == START else [t]) + path + ([] if h == END else [h])
            loc[s] = len(opts)
            opts.append(dict(a=a, ea=ea, b=b, eb=eb, w=val, via=ci, path=full, hid=set(path)))
        modes = {}
        for s, ns in C.conflicts().items():
            for t, mode in ns:
                if s in loc and t in loc and loc[s] < loc[t]: modes.setdefault((s, t), set()).add(mode)
        for (s1, s2), md in modes.items():
            n_conf += 1; n_opp += md == {'opp'}
            i, j = loc[s1], loc[s2]; x, y = opts[i], opts[j]
            if not (x['hid'] & y['hid']): continue           # the two best walks are already disjoint
            val, pa, pb = C.best_pair(s1, s2)
            if val == NEG: pair_raw.append((i, j, NEG, None, None)); continue
            kap = min(0.0, val - x['w'] - y['w'])           # 0: same total, but only with these two walks
            fa = ([] if s1[0] == START else [s1[0]]) + pa + ([] if s1[1] == END else [s1[1]])
            fb = ([] if s2[0] == START else [s2[0]]) + pb + ([] if s2[1] == END else [s2[1]])
            pair_raw.append((i, j, kap, fa, fb))
    keep = set(range(len(opts)))
    if prune:                                              # same rule as in mimo_compress, on bidirected parallel edges
        has_pair = {i for a, b, kap, *_ in pair_raw if kap < 0 for i in (a, b)}
        groups = {}
        for i, o in enumerate(opts): groups.setdefault(frozenset([(o['a'], o['ea']), (o['b'], o['eb'])]), []).append(i)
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
        for n in (o['a'], o['b']):
            if n not in K.nodes: K.nodes[n] = dict(c=0.0, tauL=NEG, tauR=NEG, kind='terminal')
        K.edges.append(dict(id=new_id[i], a=o['a'], ea=o['ea'], b=o['b'], eb=o['eb'], w=o['w'], via=o['via']))
        if o['via'] is not None: K.restore[new_id[i]] = o['path']
    for a, b, kap, pa, pb in pair_raw:
        if a in new_id and b in new_id:
            k = (new_id[a], new_id[b]); K.pairs[k] = kap
            if kap != NEG: K.pair_restore[k] = (pa, pb)
    nt = sum(1 for d in K.nodes.values() if d['kind'] == 'terminal')
    K.stats = dict(nodes=len(K.nodes), read_nodes=len(K.nodes) - nt, terminal_nodes=nt, edges=len(K.edges),
                   edges_via_hidden=sum(1 for e in K.edges if e['via'] is not None),
                   conflicting_edge_pairs=n_conf, of_which_only_in_opposite_directions=n_opp,
                   pair_corrections=sum(1 for k in K.pairs.values() if k < 0 and k != NEG),
                   forbidden_pairs=sum(1 for k in K.pairs.values() if k == NEG))
    return K
