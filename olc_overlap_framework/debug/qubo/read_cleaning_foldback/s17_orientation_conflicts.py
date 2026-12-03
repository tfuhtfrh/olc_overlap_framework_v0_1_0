"""Step 17: can every read be given ONE direction so that all its overlaps agree?  (No reference used.)

    python -I s17_orientation_conflicts.py <scratch_dir>

In a clean graph each read can be assigned "forward" or "reverse" so that every overlap joins the two reads the way the
assignment says; the graph then falls into two mirror copies.  Every chimeric join, fold-back or inverted repeat makes
some overlaps disagree.  Here: assign directions along a spanning forest (longest overlaps first), then flip single
reads while that lowers the number of disagreeing pairs.  The count is an upper bound on the true minimum.
Dual pairs disagree with themselves whatever the assignment; they are counted in.
"""
import sys, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
S = sys.argv[1]; base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
gc = BaseKey(json.load(open('out/s4_gc.json')))
T1 = json.load(open('out/s11_turn_support.json'))['fold']; T3 = json.load(open('out/s11_turn_support_round3.json'))['fold']
art1 = {r for r, f in T1.items() if f['class'] == 'artefact_cut' and f['kind'] == 'foldback'}
def fa_len(path):
    L = {}
    for line in open(path):
        if line[0] == '>': name = line[1:].strip()
        else: L[name] = len(line.strip())
    return L
def conflicts(G, label, flagged=frozenset()):
    P = collections.defaultdict(lambda: [0, 0])     # pair -> [best span same, best span opposite]
    for u, v, d in G.edges(data=True):
        a, b = u[:-1], v[:-1]
        if a == b: continue
        k = (a, b) if a < b else (b, a); i = 0 if u[-1] == v[-1] else 1
        P[k][i] = max(P[k][i], d['aln_span'])
    par = {}
    def find(x):                                    # union-find with parity (relative direction to the root)
        p, s = par.get(x, (x, 1))
        if p == x: return x, 1
        r, s2 = find(p); par[x] = (r, s * s2); return r, s * s2
    sys.setrecursionlimit(100000)
    for (a, b), (ss, so) in sorted(P.items(), key=lambda kv: -max(kv[1])):
        sign = 1 if ss >= so else -1
        ra, sa = find(a); rb, sb = find(b)
        if ra != rb: par[ra] = (rb, sa * sb * sign)
    sig = {r: find(r)[1] for k in P for r in k}
    nb = collections.defaultdict(list)
    for (a, b), (ss, so) in P.items():
        for sign, sp in ((1, ss), (-1, so)):
            if sp: nb[a].append((b, sign)); nb[b].append((a, sign))
    improved = True
    while improved:
        improved = False
        for r in nb:
            bad = sum(1 for o, sign in nb[r] if sig[r] * sig[o] != sign)
            if 2 * bad > len(nb[r]): sig[r] = -sig[r]; improved = True
    badp = [(a, b) for (a, b), (ss, so) in P.items() if (ss and sig[a] * sig[b] != 1) or (so and sig[a] * sig[b] != -1)]
    rd = {r for p in badp for r in p}
    nuc = [p for p in badp if gc[p[0]] >= 0.27 and gc[p[1]] >= 0.27]
    print('%-62s adjacent pairs %6d | pairs that disagree %5d (%.1f%%) on %4d reads | both reads not AT-rich: %4d | touching a flagged read: %4d' % (
        label, len(P), len(badp), 100.0 * len(badp) / max(1, len(P)), len(rd), len(nuc), sum(1 for p in badp if p[0] in flagged or p[1] in flagged)), flush=True)
    return badp
ov = Overlaps(S + '/work/ava.paf')
conflicts(ov.build(graph_reads), 'A0  collaborator graph as it is', art1)
conflicts(ov.build(graph_reads - art1), 'A4  artefact fold-back reads deleted')
del ov
ov = Overlaps(S + '/r1/ava_r1.paf'); L = fa_len(S + '/r1/reads_r1.fa')
conflicts(ov.build({r for r in L if r in graph_reads}), 'D1  artefact fold-backs cut and flagged, real ones kept')
del ov
ov = Overlaps(S + '/r2/ava_r2.paf'); L = fa_len(S + '/r2/reads_r2.fa'); alive = {r for r in L if base(r) in graph_reads}
fl = set(T3)
bad = conflicts(ov.build(alive), 'D2  + second pass + "A joined to B" reads split', fl)
conflicts(ov.build(alive, smin=2000), 'D2  with overlap >= 2 kb', fl)
conflicts(ov.build(alive - fl), 'D2  without the reads still flagged self-inverted (%d)' % len(fl & alive))
conflicts(ov.build(alive - fl, smin=2000), 'D2  without them, overlap >= 2 kb')
al = {r for r in L if L[r] >= 1000}; al -= ov.contained(al, 1000)
conflicts(ov.build(al), 'D2c contained reads recomputed', fl)
conflicts(ov.build(al - fl), 'D2c without the reads still flagged self-inverted (%d)' % len(fl & al))
json.dump(bad, open('out/s17_conflict_pairs_D2.json', 'w'))
