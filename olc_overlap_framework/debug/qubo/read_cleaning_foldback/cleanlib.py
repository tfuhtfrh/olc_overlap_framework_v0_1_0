"""Graph building and cleaning rules shared by s6 and s7 (no reference genome anywhere).

The graph is rebuilt from an all-vs-all PAF (minimap2 -x ava-ont) with the collaborator's dovetail logic
(not part of this repository: identity = 1 - dv, aln_span = min(q span, t span), end tolerance "slop").
"""
import collections
import networkx as nx
from common import read_paf

flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')

def find_foldback(paf, min_len=500, max_gap=300):
    """Reads that align to their own reverse complement.  {read: dict(c=centre, lo, hi, arm, gap, idn, frac, kind)}"""
    best = {}; L = {}
    for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(paf):
        L[q] = ql; L[t] = tl
        if q != t or sd != '-' or qe - qs < min_len: continue
        lo, hi = min(qs, ts), max(qe, te)
        rec = dict(c=round((qs + qe + ts + te) / 4.0), lo=lo, hi=hi, arm=round((hi - lo) / 2.0),
                   gap=max(0, max(qs, ts) - min(qe, te)), idn=round(idn, 4), frac=round((hi - lo) / ql, 3))
        if q not in best or hi - lo > best[q]['hi'] - best[q]['lo']: best[q] = rec
    for r, b in best.items(): b['kind'] = 'foldback' if b['gap'] <= max_gap else 'inverted_repeat_with_spacer'
    return best, L

class Overlaps:
    def __init__(self, paf):
        self.E = []      # overlap rows usable as dovetails at the loosest setting (identity 0.92, span 1000, slop 1000)
        self.C = []      # (inner, outer, larger uncovered end of inner)
        for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(paf):
            if q == t or idn < 0.92: continue
            span = min(qe - qs, te - ts)
            if span >= 1000:
                if sd == '+': ok = (ql - qe <= 1000 and ts <= 1000) or (qs <= 1000 and tl - te <= 1000)
                else:         ok = (ql - qe <= 1000 and tl - te <= 1000) or (qs <= 1000 and ts <= 1000)
                if ok: self.E.append((q, ql, qs, qe, sd, t, tl, ts, te, idn, span))
            uq, ut = max(qs, ql - qe), max(ts, tl - te)
            if uq <= 1000 and (tl > ql or (tl == ql and t < q)): self.C.append((q, t, uq))
            if ut <= 1000 and (ql > tl or (ql == tl and q < t)): self.C.append((t, q, ut))

    def build(self, alive, smin=1000, imin=0.92, slop=1000):
        G = nx.DiGraph(); G.add_nodes_from(r + o for r in alive for o in '+-')
        def add(u, v, idn, span):
            wb = (idn - 0.9595) * span / 1000.0
            for a, b in ((u, v), (flip(v), flip(u))):
                if not G.has_edge(a, b) or wb > G[a][b]['weight_b']:
                    G.add_edge(a, b, identity=idn, aln_span=span, weight_b=wb, zero=0.0)
        for q, ql, qs, qe, sd, t, tl, ts, te, idn, span in self.E:
            if q not in alive or t not in alive or span < smin or idn < imin: continue
            if sd == '+':
                if ql - qe <= slop and ts <= slop: add(q + '+', t + '+', idn, span)
                if qs <= slop and tl - te <= slop: add(t + '+', q + '+', idn, span)
            else:
                if ql - qe <= slop and tl - te <= slop: add(q + '+', t + '-', idn, span)
                if qs <= slop and ts <= slop: add(t + '-', q + '+', idn, span)
        return G

    def contained(self, alive, tol):
        return {i for i, o, u in self.C if u <= tol and i in alive and o in alive}

def stats(G, seqlen, gc, foldback):
    P = collections.defaultdict(set)
    for u, v in G.edges(): P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
    dual = [p for p, o in P.items() if len(o) == 2]
    wcc = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    Cm = wcc[0]; cr = {x[:-1] for x in Cm}; H = G.subgraph(Cm)
    S = max(nx.strongly_connected_components(H), key=len); sr = {x[:-1] for x in S}
    dm = [p for p in dual if p <= cr]
    return dict(reads=G.number_of_nodes() // 2, reads_with_overlaps=len({r for p in P for r in p}), arcs=G.number_of_edges(),
                adjacent_pairs=len(P), dual_pairs=len(dual), dual_reads=len({r for p in dual for r in p}),
                main_reads=len(cr), main_arcs=H.number_of_edges(),
                main_reads_with_both_strands=sum(1 for r in cr if r + '+' in Cm and r + '-' in Cm),
                main_dual_pairs=len(dm), main_dual_reads=len({r for p in dm for r in p}),
                main_AT_rich=sum(1 for r in cr if gc[r] < 0.27), main_foldback=len(cr & foldback),
                largest_scc_reads=len(sr), largest_scc_reads_both_faces=sum(1 for r in sr if r + '+' in S and r + '-' in S),
                bases_in_main=sum(seqlen[r] for r in cr),
                components_100plus=sum(1 for c in wcc if len(c) >= 200))

class Runner:
    def __init__(self, ov, seqlen, gc, foldback, gdir=None):
        self.ov, self.seqlen, self.gc, self.foldback, self.gdir, self.res = ov, seqlen, gc, foldback, gdir, []
    def run(self, name, start, rule0=False, lmin=0, tol=None, smin=1000, imin=0.92, slop=1000, tag=None):
        alive = set(start); rem = {}
        if rule0: x = alive & self.foldback; rem['rule0_foldback'] = len(x); alive -= x
        if lmin: x = {r for r in alive if self.seqlen[r] < lmin}; rem['rule1_short'] = len(x); alive -= x
        if tol is not None: x = self.ov.contained(alive, tol); rem['rule2_contained'] = len(x); alive -= x
        G = self.ov.build(alive, smin, imin, slop); s = stats(G, self.seqlen, self.gc, self.foldback)
        print('\n== %s\n   removed: %s' % (name, rem))
        print('   reads %(reads)d (%(reads_with_overlaps)d with overlaps), arcs %(arcs)d, adjacent pairs %(adjacent_pairs)d, DUAL pairs %(dual_pairs)d on %(dual_reads)d reads' % s)
        print('   main component: %(main_reads)d reads (%(bases_in_main)d bp), arcs %(main_arcs)d, reads with both strands in it %(main_reads_with_both_strands)d, '
              'dual pairs %(main_dual_pairs)d on %(main_dual_reads)d reads, AT-rich %(main_AT_rich)d, fold-back %(main_foldback)d' % s)
        print('   largest strongly connected part: %(largest_scc_reads)d reads, %(largest_scc_reads_both_faces)d with both faces inside; components with >= 100 reads: %(components_100plus)d' % s, flush=True)
        if self.gdir and tag:
            Cm = max(nx.weakly_connected_components(G), key=len)
            nx.write_graphml(G.subgraph(sorted(Cm)).copy(), '%s/cbs1190_%s_main.graphml' % (self.gdir, tag))
        self.res.append(dict(config=name, removed=rem, **s)); return G

def orientation_assign(G):
    """Give every read one direction so that as many overlaps as possible agree (spanning forest, longest overlaps
    first, then single-read flips).  Returns (pairs, direction, pairs that still disagree); the last is an upper bound."""
    P = collections.defaultdict(lambda: [0, 0])          # pair -> [best overlap saying "same strand", best saying "opposite"]
    for u, v, d in G.edges(data=True):
        a, b = u[:-1], v[:-1]
        if a == b: continue
        k = (a, b) if a < b else (b, a); i = 0 if u[-1] == v[-1] else 1; P[k][i] = max(P[k][i], d['aln_span'])
    root = {}; sgn = {}
    def fnd(x):
        if x not in root: root[x] = x; sgn[x] = 1
        stack = []
        while root[x] != x: stack.append(x); x = root[x]
        acc = 1
        for y in reversed(stack): acc *= sgn[y]; root[y] = x; sgn[y] = acc
        return x
    for (a, b), (ss, so) in sorted(P.items(), key=lambda kv: -max(kv[1])):
        sign = 1 if ss >= so else -1; ra = fnd(a); rb = fnd(b)
        if ra != rb: root[ra] = rb; sgn[ra] = sgn[a] * sgn[b] * sign
    for r in list(root): fnd(r)
    sig = dict(sgn); nb = collections.defaultdict(list)
    for (a, b), (ss, so) in P.items():
        for sign, sp in ((1, ss), (-1, so)):
            if sp: nb[a].append((b, sign)); nb[b].append((a, sign))
    improved = True
    while improved:
        improved = False
        for r in nb:
            if 2 * sum(1 for o, sign in nb[r] if sig[r] * sig[o] != sign) > len(nb[r]): sig[r] = -sig[r]; improved = True
    bad = [(a, b) for (a, b), (ss, so) in P.items() if (ss and sig[a] * sig[b] != 1) or (so and sig[a] * sig[b] != -1)]
    return P, sig, bad
