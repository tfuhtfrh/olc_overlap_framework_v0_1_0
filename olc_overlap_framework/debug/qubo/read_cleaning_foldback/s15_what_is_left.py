"""Step 15: after cut-and-flag and chimera splitting - is the junction test believable, and what still couples the strands?

    python -I s15_what_is_left.py <scratch_dir> <flags_dir>

(a) Independent check of the "A joined to B" junction test (s13) with base composition, which the test never looks at:
    mitochondrial DNA is AT-rich (GC ~0.17), nuclear DNA is not (GC ~0.38).  If the junctions are joins of two random
    molecules, a predictable share of them must join a mitochondrial piece to a nuclear piece, and the composition must
    switch at the called position.
(b) What still lets a walk change strand in D2 (collaborator read set, cut + flag + split): leave out groups of reads,
    raise the overlap length, and find the smallest set of reads whose removal ends the coupling (greedy).
(c) Components before / after splitting the chimeras when contained reads are recomputed.
"""
import sys, json, collections, csv
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import networkx as nx
S, FD = sys.argv[1:3]
base = lambda r: r.split('~')[0]
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
gc = BaseKey(json.load(open('out/s4_gc.json')))
T3 = json.load(open('out/s11_turn_support_round3.json'))['fold']
junc = json.load(open('out/s13_junctions_round2.json'))
flags = {}
for k in (1, 2):
    for row in csv.DictReader(open('%s/flags_round%d.tsv' % (FD, k)), delimiter='\t'): flags.setdefault(row['read'], []).append(row)
def fa(path):
    L = {}
    for line in open(path):
        if line[0] == '>': name = line[1:].strip()
        else: L[name] = line.strip()
    return L
gcf = lambda s: (s.count('G') + s.count('C')) / max(1, len(s))

# ---------------------------------------------------------------- (a)
R1 = fa(S + '/r1/reads_r1.fa')
cls = lambda g: 'mito-like' if g < 0.24 else 'nuclear-like' if g > 0.33 else 'between'
tab = collections.Counter(); nj = 0
for r, ps in junc.items():
    s = R1[r]
    for p in ps:
        a, b = s[max(0, p - 2100):p - 100], s[p + 100:p + 2100]
        if len(a) < 500 or len(b) < 500: continue
        nj += 1; tab[tuple(sorted((cls(gcf(a)), cls(gcf(b)))))] += 1
print('(a) junctions with >= 500 bp on both sides: %d' % nj)
for k, v in tab.most_common(): print('      %-12s | %-12s  %4d  (%.0f%%)' % (k[0], k[1], v, 100.0 * v / nj))
# expectation for random joins: share of mito-like sequence among the bases of reads >= 2 kb, by 2 kb windows
w = collections.Counter()
for r, s in R1.items():
    if len(s) < 2000: continue
    for i in range(0, len(s) - 1999, 2000): w[cls(gcf(s[i:i + 2000]))] += 1
tot = sum(w.values()); pm, pn = w['mito-like'] / tot, w['nuclear-like'] / tot
print('    2 kb windows of all reads >= 2 kb: mito-like %.1f%%, nuclear-like %.1f%%, between %.1f%%' % (100 * pm, 100 * pn, 100 * (1 - pm - pn)))
print('    two random pieces would be mito | nuclear in %.0f%% of joins, mito | mito in %.0f%%, nuclear | nuclear in %.0f%%' % (200 * pm * pn, 100 * pm * pm, 100 * pn * pn))
# control: the same composition test at random interior points of reads without a junction
import random
random.seed(1); ctl = collections.Counter(); nc = 0
pool = [r for r, s in R1.items() if len(s) >= 6000 and r not in junc]
for r in random.sample(pool, min(3000, len(pool))):
    s = R1[r]; p = random.randrange(2500, len(s) - 2500)
    ctl[tuple(sorted((cls(gcf(s[p - 2100:p - 100])), cls(gcf(s[p + 100:p + 2100])))))] += 1; nc += 1
print('    control, random interior points of %d reads without a junction: mito | nuclear %.1f%%' % (nc, 100.0 * ctl[('mito-like', 'nuclear-like')] / nc))
sw = set(json.load(open('out/s9_other_chimeras.json'))['gc_switch'])
sw_alive = {r for r in sw if r in R1 and all(row['action'] != 'cut_at_turn' for row in flags.get(r, []))}
print('    yesterday\'s reads with a mito-like and a nuclear-like part, not cut as fold-back: %d; the junction test splits %d of them' % (len(sw_alive), len(sw_alive & set(junc))))

# ---------------------------------------------------------------- (b)
def coupled(G):
    n = 0
    for C in nx.strongly_connected_components(G):
        if len(C) > 1: n += sum(1 for x in C if x[-1] == '+' and x[:-1] + '-' in C)
    return n
L2 = {r: len(s) for r, s in fa(S + '/r2/reads_r2.fa').items()}
ov = Overlaps(S + '/r2/ava_r2.paf'); alive = {r for r in L2 if base(r) in graph_reads}
real = {r for r, f in T3.items() if f['class'] != 'artefact_cut'}; unsup = {r for r, f in T3.items() if f['class'] == 'artefact_cut'}
G = ov.build(alive)
print('\n(b) D2: strand-coupled reads %d of %d with overlaps' % (coupled(G), sum(1 for r in alive if G.degree(r + '+') > 0)))
print('    without the %d reads kept as REAL inverted structures: %d' % (len(real & alive), coupled(ov.build(alive - real))))
print('    without the %d self-inverted reads that have no support: %d' % (len(unsup & alive), coupled(ov.build(alive - unsup))))
print('    without both: %d' % coupled(ov.build(alive - real - unsup)))
for smin in (2000, 3000, 5000, 8000):
    H = ov.build(alive, smin=smin)
    print('    overlap >= %d bp: coupled %d of %d reads with overlaps; without REAL + unsupported: %d' % (
        smin, coupled(H), sum(1 for r in alive if H.degree(r + '+') > 0), coupled(ov.build(alive - real - unsup, smin=smin))))
# greedy: which reads carry the coupling?
H = G.copy(); removed = []
while True:
    best = None
    sccs = [C for C in nx.strongly_connected_components(H) if len(C) > 1 and any(x[:-1] + ('-' if x[-1] == '+' else '+') in C for x in C)]
    if not sccs: break
    C = max(sccs, key=len); sub = H.subgraph(C).copy(); now = coupled(sub)
    cand = sorted({x[:-1] for x in C}, key=lambda r: -(sub.degree(r + '+') if r + '+' in sub else 0))[:150]
    for r in cand:
        K = sub.copy(); K.remove_nodes_from([r + '+', r + '-']); c = coupled(K)
        if best is None or c < best[0]: best = (c, r)
    removed.append((best[1], now, best[0])); H.remove_nodes_from([best[1] + '+', best[1] + '-'])
    if len(removed) >= 60: break
print('    greedy: reads whose removal ends the coupling (largest part first): %d reads removed, coupled reads left %d' % (len(removed), coupled(H)))
jl = json.load(open('out/s13_junctions_round2.json'))
def describe(r):
    tags = []
    if r in real: tags.append('REAL inverted structure')
    if r in unsup: tags.append('self-inverted, no support')
    for row in flags.get(base(r), []):
        if row['action'] != 'kept_whole': tags.append(row['action'])
    return ', '.join(tags) or 'plain'
kinds = collections.Counter()
for r, a, b in removed:
    kinds[describe(r)] += 1
for r, a, b in removed[:25]: print('       %-22s %6d bp  GC %.2f  coupled %4d -> %4d   %s' % (r, L2[r], gc[r], a, b, describe(r)))
print('    kinds of the removed reads:', dict(kinds))
json.dump([r for r, a, b in removed], open('out/s15_coupling_hubs.json', 'w'))

# ---------------------------------------------------------------- (c)
def comps(G, L, label):
    wcc = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    seen = set(); own = pair = 0; sizes = []
    for C in wcc:
        reads = {x[:-1] for x in C}
        if len(reads) < 5: continue
        key = frozenset(reads)
        if key in seen: continue
        seen.add(key); selfm = len(reads) * 2 == len(C)
        own += selfm; pair += not selfm; sizes.append((len(reads), sum(L[r] for r in reads), selfm))
    print('    %s: groups of >= 5 reads: %d with both strands glued together, %d clean (two separate mirror copies); largest: %s' % (
        label, own, pair, ', '.join('%d reads/%.1f Mb%s' % (n, b / 1e6, '*' if m else '') for n, b, m in sizes[:8])))
print('\n(c) components (* = both strands glued together)')
comps(G, L2, 'D2  collaborator read set')
al = {r for r in L2 if L2[r] >= 1000}; al -= ov.contained(al, 1000); G2c = ov.build(al); comps(G2c, L2, 'D2c contained reads recomputed')
del ov
L1 = {r: len(s) for r, s in R1.items()}; ov = Overlaps(S + '/r1/ava_r1.paf')
comps(ov.build({r for r in L1 if r in graph_reads}), L1, 'D1  collaborator read set')
al = {r for r in L1 if L1[r] >= 1000}; al -= ov.contained(al, 1000); comps(ov.build(al), L1, 'D1c contained reads recomputed')
comps(ov.build(al - set(junc)), L1, 'D1c minus the %d reads with a junction (deleted, not split)' % len(set(junc) & al))
