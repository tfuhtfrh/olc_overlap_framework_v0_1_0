"""Step 19: (a) what a pair that "disagrees in direction" looks like, with examples; (b) the blocks of the cleaned graph.

    python -I s19_conflict_examples_blocks.py <scratch_dir>

Reads after cut + flag + split (r2).  (a) on the collaborator read set (D2), (b) with contained reads recomputed (D2c).
An overlap says "same strand" (read+ -> read+) or "opposite strands" (read+ -> read-) about its two reads.  Directions
are assigned as in s17; a pair disagrees when its overlap says the opposite of what the assignment says.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
S = sys.argv[1]; base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
gc = BaseKey(json.load(open('out/s4_gc.json')))
T3 = json.load(open('out/s11_turn_support_round3.json'))['fold']
real = {r for r, f in T3.items() if f['class'] != 'artefact_cut'}; unsup = {r for r, f in T3.items() if f['class'] == 'artefact_cut'}
L = {}
for line in open(S + '/r2/reads_r2.fa'):
    if line[0] == '>': name = line[1:].strip()
    else: L[name] = len(line.strip())
ov = Overlaps(S + '/r2/ava_r2.paf')
def assign(G):
    P = collections.defaultdict(lambda: [0, 0])
    for u, v, d in G.edges(data=True):
        a, b = u[:-1], v[:-1]
        if a == b: continue
        k = (a, b) if a < b else (b, a); i = 0 if u[-1] == v[-1] else 1; P[k][i] = max(P[k][i], d['aln_span'])
    par = {}
    def find(x):
        path = []; s = 1
        while x in par and par[x][0] != x: path.append(x); x = par[x][0]
        # recompute signs along the path
        return x
    # iterative union-find with parity
    root = {}; sgn = {}
    def fnd(x):
        if x not in root: root[x] = x; sgn[x] = 1
        stack = []
        while root[x] != x: stack.append(x); x = root[x]
        r = x; acc = 1
        for y in reversed(stack): acc *= sgn[y]; root[y] = r; sgn[y] = acc
        return r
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
    return P, sig, nb, bad

# ---------------------------------------------------------------- (a)
alive = {r for r in L if base(r) in graph_reads}; G = ov.build(alive); P, sig, nb, bad = assign(G)
flag = real | unsup
print('(a) D2: adjacent pairs %d, pairs that disagree %d; not touching a flagged read %d' % (len(P), len(bad), sum(1 for a, b in bad if a not in flag and b not in flag)))
rows = {}
for q, ql, qs, qe, sd, t, tl, ts, te, idn, span in ov.E:
    k = (q, t) if q < t else (t, q); rows.setdefault(k, []).append((q, ql, qs, qe, sd, t, tl, ts, te, idn, span))
ex = []; kinds = collections.Counter()
for a, b in bad:
    ss, so = P[(a, b)]
    if ss and so: kinds['the pair itself has both orientations'] += 1; continue
    direct = 1 if ss else -1
    na = dict(nb[a]); nbb = dict(nb[b]); common = [z for z in na if z in nbb and z not in (a, b)]
    multi = {z for z in common if sum(1 for o, s in nb[a] if o == z) > 1 or sum(1 for o, s in nb[b] if o == z) > 1}
    common = [z for z in common if z not in multi]
    agree = sum(1 for z in common if na[z] * nbb[z] == direct); against = len(common) - agree
    kinds['overlap contradicted by >= 3 shared neighbours, supported by none' if against >= 3 and agree == 0 else
          'shared neighbours split' if agree and against else 'fewer than 3 shared neighbours'] += 1
    if against >= 4 and agree == 0 and a not in flag and b not in flag and gc[a] >= 0.27 and gc[b] >= 0.27: ex.append((against, a, b, direct))
print('    kinds:', dict(kinds))
for against, a, b, direct in sorted(ex, reverse=True)[:4]:
    print('    example: read X (%d bp) and read Y (%d bp): their overlap says "%s"; %d reads overlap both X and Y, and every one of them implies "%s"' % (
        L[a], L[b], 'same strand' if direct == 1 else 'opposite strands', against, 'opposite strands' if direct == 1 else 'same strand'))
    for q, ql, qs, qe, sd, t, tl, ts, te, idn, span in rows[(a, b)]:
        print('        the overlap: %d bp, identity %.3f, strand %s; on the %d bp read at %d-%d, on the %d bp read at %d-%d' % (span, idn, sd, ql, qs, qe, tl, ts, te))
    print('        X is %s; Y is %s' % ('a later part of a split read' if '~' in a else 'a whole or cut read', 'a later part of a split read' if '~' in b else 'a whole or cut read'))

# the smallest contradiction: three reads that overlap one another, where the three overlaps cannot all be right
tri = []
sgn1 = lambda x, y: (lambda v: None if (v[0] and v[1]) else (1 if v[0] else -1))(P[(x, y) if x < y else (y, x)])
for a, b in bad:
    if sgn1(a, b) is None or a in flag or b in flag or gc[a] < 0.27 or gc[b] < 0.27: continue
    for z in {o for o, s_ in nb[a]} & {o for o, s_ in nb[b]}:
        if z in flag or gc[z] < 0.27 or sgn1(a, z) is None or sgn1(b, z) is None: continue
        if sgn1(a, b) * sgn1(a, z) * sgn1(b, z) == -1:
            tri.append((min(max(P[(x, y) if x < y else (y, x)]) for x, y in ((a, b), (a, z), (b, z))), a, b, z))
print('    triangles of three ordinary (unflagged, not AT-rich) reads whose three overlaps contradict each other: %d' % len({frozenset(t[1:]) for t in tri}))
word = {1: 'same strand', -1: 'opposite strands'}
for m, a, b, z in sorted(tri, reverse=True)[:2]:
    name = {a: 'X', b: 'Y', z: 'Z'}
    print('    example: X %d bp, Y %d bp, Z %d bp' % (L[a], L[b], L[z]))
    for x, y in ((a, b), (a, z), (b, z)):
        for q, ql, qs, qe, sd, t, tl, ts, te, idn, span in rows[(x, y) if x < y else (y, x)]:
            print('        %s-%s: %-16s overlap %5d bp, identity %.3f; on %s at %d-%d of %d, on %s at %d-%d of %d' % (
                name[x], name[y], word[sgn1(x, y)], span, idn, name[q], qs, qe, ql, name[t], ts, te, tl))

# ---------------------------------------------------------------- (b)
def blocks(G, label):
    P, sig, nb, bad = assign(G); out = []
    seen = set()
    for C in sorted(nx.weakly_connected_components(G), key=len, reverse=True):
        reads = frozenset(x[:-1] for x in C)
        if len(reads) < 5 or reads in seen: continue
        seen.add(reads); glued = len(reads) * 2 == len(C)
        out.append(dict(reads=len(reads), bases=sum(L[r] for r in reads), glued=glued, at_rich=sum(1 for r in reads if gc[r] < 0.27),
                        real=len(reads & real), unsupported=len(reads & unsup), longest=max(L[r] for r in reads),
                        conflicts=sum(1 for a, b in bad if a in reads), conflicts_unflagged=sum(1 for a, b in bad if a in reads and a not in flag and b not in flag)))
    print('\n(b) %s: blocks of >= 5 reads: %d glued (both strands in one piece), %d clean (two separate mirror copies)' % (label, sum(x['glued'] for x in out), sum(not x['glued'] for x in out)))
    print('    %-6s %6s %9s %8s %6s %12s %10s %s' % ('', 'reads', 'bases Mb', 'AT-rich', 'REAL', 'unsupported', 'conflicts', '(not touching a flagged read)'))
    for x in sorted(out, key=lambda x: (-x['glued'], -x['reads'])):
        print('    %-6s %6d %9.2f %8d %6d %12d %10d %d' % ('glued' if x['glued'] else 'clean', x['reads'], x['bases'] / 1e6, x['at_rich'], x['real'], x['unsupported'], x['conflicts'], x['conflicts_unflagged']))
    cl = [x for x in out if not x['glued']]; gl = [x for x in out if x['glued']]
    print('    clean blocks together: %d reads, %.1f Mb; glued blocks together: %d reads, %.1f Mb' % (sum(x['reads'] for x in cl), sum(x['bases'] for x in cl) / 1e6, sum(x['reads'] for x in gl), sum(x['bases'] for x in gl) / 1e6))
    return out
res = {'D2': blocks(G, 'D2 (collaborator read set)')}
al = {r for r in L if L[r] >= 1000}; al -= ov.contained(al, 1000); Gc = ov.build(al)
res['D2c'] = blocks(Gc, 'D2c (contained reads recomputed)')
# what it takes to unglue the glued blocks of D2c: drop flagged reads, then the remaining conflicting pairs
H = ov.build(al - flag); res['D2c_without_flagged'] = blocks(H, 'D2c without the %d flagged reads' % len(flag & al))
json.dump(res, open('out/s19_blocks.json', 'w'), indent=1)
