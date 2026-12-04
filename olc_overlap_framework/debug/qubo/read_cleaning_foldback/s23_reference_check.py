"""Step 23: check the cleaning against a reference genome.

THE REFERENCE IS USED FOR CHECKING ONLY.  No step that finds, cuts or drops reads ever sees it (rule 4 stays unused).

    minimap2 -x map-ont -c --secondary=no -t 4 ref.fa <reads of the set>.fa > <ref_dir>/<label>.paf     # A0 P2 T1k1 TD
    python -I s23_reference_check.py <scratch_dir> <ref_dir> [labels...]      # default A0 P2 T1k1 TD; also T2 T3 TD3

<scratch_dir> as in s22 (work/, r2/, trim/).  The reference here is S. cerevisiae S288C (R64, GCF_000146045.2); the
strain that was sequenced is a different one, so a difference from the reference is not always an error of the read.

What is measured
(0) how well the reads fit this reference at all;
(1) reference positions covered by reads before and after cleaning.  The pieces of a cleaned read are found in the
    original read (exact substring), and the original read's alignment tells which reference positions the kept
    parts cover - so a difference is a real loss, not alignment noise.  The same from aligning the pieces afresh is
    printed beside it to show how large that noise is;
(2) every cut: does the original read run straight on in the reference there (a real connection was cut), does it
    turn round (fold-back), or does it jump (two molecules joined)?  And the other way: which turns and jumps that
    the reference shows were cut;
(3) blocks of the graph (contained reads recomputed, mitochondrial-like pieces set aside, as in s22): is a block one
    stretch of the reference; do neighbouring blocks overlap in the reference and why are they not joined;
(4) overlaps of the graph: do the two reads lie on top of each other in the reference, in the stated orientation;
    which right overlaps of the original graph are gone after cleaning;
(5) the reads called "real inverted structure" and "artefact fold-back" by s11: what the reference says;
(6) with two or more sets: the turns and jumps seen in one read only - which method cuts which, how long the shorter
    side of the read is, and whether other reads run straight on there (so that reads alone could have told).
"""
import sys, os, re, json, collections
sys.path.insert(0, '.')
from common import *
from cleanlib import *
import numpy as np
import networkx as nx
S, RD = sys.argv[1:3]; only = set(sys.argv[3:])
MITO = set(os.environ.get('REF_MITO', 'NC_001224.1').split(','))
ROMAN = 'I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI'.split()
NCS = 'NC_001133 NC_001134 NC_001135 NC_001136 NC_001137 NC_001138 NC_001139 NC_001140 NC_001141 NC_001142 NC_001143 NC_001144 NC_001145 NC_001146 NC_001147 NC_001148'.split()
def chrom(t): return 'mito' if t in MITO else dict(zip(NCS, ROMAN)).get(t.split('.')[0], t)
base = lambda r: r.split('~')[0]
MARGIN, TOL, UNIQ = 300, 1000, 20
_CG = re.compile(r'(\d+)([MIDNSHP=X])')

def read_ref_paf(path, keep_cg=False, min_block=300):
    """{query: alignments sorted along the query}; primary and supplementary alignments only."""
    A = collections.defaultdict(list); TL = {}
    for line in open(path):
        c = line.rstrip('\n').split('\t'); tp = cg = de = None
        for x in c[12:]:
            if x.startswith('tp:A:'): tp = x[5:]
            elif x.startswith('de:f:'): de = float(x[5:])
            elif keep_cg and x.startswith('cg:Z:'): cg = x[5:]
        TL[c[5]] = int(c[6])
        if tp == 'S' or int(c[3]) - int(c[2]) < min_block: continue
        A[c[0]].append(dict(ql=int(c[1]), qs=int(c[2]), qe=int(c[3]), sd=c[4], t=c[5], ts=int(c[7]), te=int(c[8]), mq=int(c[11]), de=de, cg=cg))
    for q in A: A[q].sort(key=lambda a: (a['qs'], -a['qe']))
    return A, TL

def q2t(a, x1, x2):
    """Reference interval under read positions [x1, x2) of alignment a - exact, walked along the CIGAR."""
    x1, x2 = max(x1, a['qs']), min(x2, a['qe'])
    if x2 <= x1: return None
    if x1 == a['qs'] and x2 == a['qe']: return a['ts'], a['te']
    o1, o2 = (x1 - a['qs'], x2 - a['qs']) if a['sd'] == '+' else (a['qe'] - x2, a['qe'] - x1)
    t = a['ts']; q = 0; t1 = t2 = None
    for n, op in _CG.findall(a['cg']):
        n = int(n)
        if op in 'M=X':
            if t1 is None and q + n > o1: t1 = t + (o1 - q)
            if q + n >= o2: t2 = t + (o2 - q); break
            q += n; t += n
        elif op == 'I':
            if t1 is None and q + n > o1: t1 = t
            if q + n >= o2: t2 = t; break
            q += n
        elif op in 'DN': t += n
    if t1 is None: t1 = a['ts']
    if t2 is None: t2 = a['te']
    return (t1, t2) if t2 > t1 else None

def indels(a, x1, x2):
    """(bases inserted or deleted, longest single one) of the read against the reference inside read positions [x1, x2)."""
    x1, x2 = max(x1, a['qs']), min(x2, a['qe'])
    o1, o2 = (x1 - a['qs'], x2 - a['qs']) if a['sd'] == '+' else (a['qe'] - x2, a['qe'] - x1)
    q = 0; tot = big = 0
    for n, op in _CG.findall(a['cg']):
        n = int(n)
        if op in 'M=X': q += n
        elif op == 'I':
            if q + n > o1 and q < o2: tot += min(q + n, o2) - max(q, o1); big = max(big, n)
            q += n
        elif op in 'DN':
            if o1 <= q < o2: tot += n; big = max(big, n)
        if q >= o2: break
    return tot, big

def junctions(al):
    """Where a read stops being one straight piece of the reference: between two consecutive alignments.
    kind: foldback (comes back on the other strand within 2 kb of where it stopped), inversion (other strand, 2-50 kb
    away), join (another chromosome, or the same one far away or out of order), indel (straight on, but >= 1 kb of
    sequence more or less than the reference has)."""
    out = []; prev = None
    for a in al:
        if prev is not None and a['qe'] <= prev['qe'] + 100: continue                    # nested in the previous one
        if prev is not None:
            b = a; a0 = prev
            ea = a0['te'] if a0['sd'] == '+' else a0['ts']; sb = b['ts'] if b['sd'] == '+' else b['te']
            if a0['t'] != b['t']: kind = 'join'
            elif a0['sd'] != b['sd']:
                d = abs(ea - sb)
                if a0['t'] in MITO: d = min(d, TLEN[a0['t']] - d)                      # the mitochondrial genome is a circle
                kind = 'foldback' if d <= 2000 else 'inversion' if d <= 50000 else 'join'
            else:
                g_ref = (sb - ea) if b['sd'] == '+' else (ea - sb); g_q = b['qs'] - a0['qe']
                if a0['t'] in MITO and g_ref < -1000: g_ref += TLEN[a0['t']]           # ... so running over its end is straight on
                kind = 'join' if (g_ref < -1000 or g_ref > 50000) else 'indel' if abs(g_ref - g_q) >= 1000 else None
            if kind:
                m = {a0['t'] in MITO, b['t'] in MITO}
                out.append(dict(lo=min(a0['qe'], b['qs']), hi=max(a0['qe'], b['qs']), kind=kind, ends=tuple(sorted(((a0['t'], ea), (b['t'], sb)))),
                                where='mito' if m == {True} else 'nuclear' if m == {False} else 'mito|nuclear',
                                uniq=min(a0['mq'], b['mq']) >= UNIQ, de=(a0['de'], b['de'])))
        prev = a
    return out

def zones(K, n):
    """Cut places of one read from its kept parts: a dropped stretch between two parts, the border between two parts
    that touch, or the inner border of a dropped end."""
    K = sorted(K); out = []
    if not K: return out
    if K[0][0] > 0: out.append((K[0][0], K[0][0]))
    for (a1, e1), (a2, e2) in zip(K, K[1:]): out.append((e1, max(e1, a2)))
    if K[-1][1] < n: out.append((K[-1][1], K[-1][1]))
    return out

def depth(TL): return {t: np.zeros(n + 1, dtype=np.int32) for t, n in TL.items()}
def cov(D): return {t: np.cumsum(d)[:-1] for t, d in D.items()}
def breadth(C, k=1, mito=False): return sum(int((c >= k).sum()) for t, c in C.items() if (t in MITO) == mito)
def runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))); return list(zip(e[::2].tolist(), e[1::2].tolist()))
def n50(xs):
    xs = sorted(xs, reverse=True); h = sum(xs) / 2.0; s = 0
    for x in xs:
        s += x
        if s >= h: return x
    return 0
def read_fa(path):
    Q = {}
    for line in open(path):
        if line[0] == '>': name = line[1:].strip()
        else: Q[name] = line.strip()
    return Q

# ------------------------------------------------------------------ original reads on the reference
seqs = {r: s for r, s in load_reads().items() if len(s) >= 500}; L0 = {r: len(s) for r, s in seqs.items()}
A0s, TL = read_ref_paf(RD + '/A0.paf', keep_cg=True, min_block=100)     # with short pieces (second arms of small structures)
TLEN = TL
A0 = {r: [a for a in al if a['qe'] - a['qs'] >= 300] for r, al in A0s.items()}; A0 = {r: al for r, al in A0.items() if al}
NUC = sum(n for t, n in TL.items() if t not in MITO); MT = sum(n for t, n in TL.items() if t in MITO)
print('reference: %d sequences, nuclear %d bp, mitochondrial %d bp' % (len(TL), NUC, MT))
def union(al):
    n = 0; e0 = 0
    for a in al:
        if a['qe'] > e0: n += a['qe'] - max(a['qs'], e0); e0 = a['qe']
    return n
al_b = sum(union(al) for al in A0.values()); tot = sum(L0.values())
de = np.array([a['de'] for al in A0.values() for a in al if a['de'] is not None]); w = np.array([a['qe'] - a['qs'] for al in A0.values() for a in al if a['de'] is not None])
o = np.argsort(de); med = de[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2.0)]
mt_b = sum(union([a for a in al if a['t'] in MITO]) for al in A0.values())
print('\n(0) fit of the reads to this reference')
print('    reads %d (%.1f Mb); with an alignment %d; aligned bases %.1f Mb (%.1f%%); of these on the mitochondrial genome %.1f Mb' % (
    len(L0), tot / 1e6, len(A0), al_b / 1e6, 100.0 * al_b / tot, mt_b / 1e6))
print('    difference between read and reference inside alignments (per-base, gaps counted once): median %.3f, quartiles %.3f / %.3f' % (
    med, de[o][np.searchsorted(np.cumsum(w[o]), w.sum() * 0.25)], de[o][np.searchsorted(np.cumsum(w[o]), w.sum() * 0.75)]))
un = [r for r in L0 if r not in A0]
print('    reads without any alignment: %d (%.2f Mb)' % (len(un), sum(L0[r] for r in un) / 1e6))
D0 = depth(TL)
for r, al in A0.items():
    for a in al: D0[a['t']][a['ts']] += 1; D0[a['t']][a['te']] -= 1
C0 = cov(D0)
nd = np.concatenate([c for t, c in C0.items() if t not in MITO]); md = np.concatenate([c for t, c in C0.items() if t in MITO] or [np.zeros(1)])
print('    depth on the nuclear genome: median %d, mean %.1f; on the mitochondrial genome: median %d' % (np.median(nd), nd.mean(), np.median(md)))
J0 = {r: junctions(al) for r, al in A0.items()}
_bins = collections.defaultdict(set)
for r, js in J0.items():
    for j in js: _bins[(j['ends'][0][0], j['ends'][0][1] // 500, j['ends'][1][0], j['ends'][1][1] // 500)].add(r)
for r, js in J0.items():
    for j in js:
        (t1, p1), (t2, p2) = j['ends']; oth = set()
        for d1 in (-1, 0, 1):
            for d2 in (-1, 0, 1): oth |= _bins.get((t1, p1 // 500 + d1, t2, p2 // 500 + d2), set())
        j['shared'] = len(oth - {r})          # other reads with the same turn or jump (both ends within ~0.5 kb)
del _bins
import random
random.seed(7); ctl = []
for r in random.sample(sorted(A0), min(4000, len(A0))):
    a = max(A0[r], key=lambda a: a['qe'] - a['qs'])
    if a['qe'] - a['qs'] < 3000 or a['t'] in MITO: continue
    p = random.randrange(a['qs'] + 1000, a['qe'] - 1000); ctl.append(indels(a, p - 200, p + 200)[0] / 400.0)
ctl = np.array(ctl)
print('    for later: in a 400 bp window at a random place of a read, %.1f%% of the bases (median) are inserted or deleted against the reference; 95%% of the windows have less than %.1f%%' % (
    100 * np.median(ctl), 100 * np.percentile(ctl, 95)))
BAD = float(np.percentile(ctl, 99))
# other reads lying across a reference position (for the cuts where the read itself runs straight on)
byt = collections.defaultdict(list)
for r, al in A0.items():
    for a in al: byt[a['t']].append((a['ts'], a['te'], r))
byt = {t: (np.array([x[0] for x in v]), np.array([x[1] for x in v]), np.array([x[2] for x in v])) for t, v in byt.items()}
def others_across(t, t1, t2, r, pad=500):
    s, e, names = byt[t]; m = (s <= t1 - pad) & (e >= t2 + pad); return int((m & (names != r)).sum())

# why the plain rule of s21 leaves a turn or jump uncut: the same support count as s21, on the original reads
_h = collections.defaultdict(list)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(S + '/work/ava.paf'):
    if q == t or idn < 0.90 or qe - qs < 600: continue
    _h[q].append((qs, qe)); _h[t].append((ts, te))
def why_not(r, lo, hi):
    n = L0[r]; d = np.zeros(n + 1, dtype=np.int32)
    for s_, e_ in _h.get(r, []):
        s2 = s_ if s_ <= 100 else s_ + 200; e2 = e_ if e_ >= n - 100 else e_ - 200
        if e2 > s2: d[s2] += 1; d[e2] -= 1
    c = np.cumsum(d)[:n]; a_, b_ = min(lo, n - 1), min(n, max(hi, lo + 1))
    if c[a_:b_].min() >= 1: return 'alignments of %s run through it' % ('1 other read' if c[a_:b_].min() == 1 else '2 or more other reads'), None
    left = c[:a_].max() if a_ > 0 else 0; right = c[b_:].max() if b_ < n else 0
    if left == 0 or right == 0: return 'no other read aligns to the read on %s' % ('either side' if left == 0 and right == 0 else 'one side'), (None if left == 0 and right == 0 else 0 if left == 0 else 1)
    return 'nothing runs through and both sides have reads', None

# ------------------------------------------------------------------ the sets
T1 = json.load(open('out/s11_turn_support.json')); FOLD, SITE = T1['fold'], T1['site']
M = load_graph(); graph_reads = {d['physical_read'] for _, d in M.nodes(data=True)}
SETS = [('A0', 'original reads', None, S + '/work/ava.paf'),
        ('P2', 'special cases (cut fold-backs at the centre, drop the shorter half, split joins)', S + '/r2/reads_r2.fa', S + '/r2/ava_r2.paf'),
        ('T1k1', 'one rule: cut where no other read runs through', S + '/trim/reads_T1k1.fa', S + '/trim/ava_T1k1.paf'),
        ('TD', 'one rule, relative to the local depth', S + '/trim/reads_TD.fa', S + '/trim/ava_TD.paf'),
        ('T2', 'one rule, cut only where reads on BOTH sides stop and go on', S + '/trim/reads_T2.fa', S + '/trim/ava_T2.paf'),
        ('T3', 'one rule, cut only where a read on EITHER side stops and goes on', S + '/trim/reads_T3.fa', S + '/trim/ava_T3.paf'),
        ('TD3', 'one rule, relative to the local depth, cut only where a read on EITHER side stops and goes on', S + '/trim/reads_TD3.fa', S + '/trim/ava_TD3.paf')]
res = {}; EDGE0 = None; HITS = {}
for lab, title, fa, ava in SETS:
    if lab not in (only or {'A0', 'P2', 'T1k1', 'TD'}) and lab != 'A0': continue
    print('\n' + '=' * 110 + '\n== %s  %s' % (lab, title)); out = res[lab] = {}
    Q = seqs if fa is None else read_fa(fa)
    L = {r: len(s) for r, s in Q.items()}; gc = {r: (s.count('G') + s.count('C')) / max(1, len(s)) for r, s in Q.items()}
    # kept parts of every original read
    K = collections.defaultdict(list); POS = {}
    if fa is not None:
        for p, s in Q.items():
            i = seqs[base(p)].find(s)
            if i < 0: sys.exit('piece %s is not a substring of its read' % p)
            K[base(p)].append((i, i + len(s))); POS[p] = (i, i + len(s))
    else:
        for r in L0: K[r].append((0, L0[r])); POS[r] = (0, L0[r])
    gone = [r for r in L0 if r not in K]
    cutreads = {r for r in K if sorted(K[r]) != [(0, L0[r])]}
    kept_b = sum(e - a for r in K for a, e in K[r])
    if gone: print('   (original reads left out completely: median length %d bp; %d of them are fold-back calls of s11, %d shorter than 1 kb)' % (
        np.median([L0[r] for r in gone]), sum(r in FOLD for r in gone), sum(L0[r] < 1000 for r in gone)))
    print('   pieces %d, %.2f Mb kept of %.2f Mb | original reads left out completely: %d (%.2f Mb) | reads cut or shortened: %d' % (
        len(L), kept_b / 1e6, tot / 1e6, len(gone), sum(L0[r] for r in gone) / 1e6, len(cutreads)))

    # (1) coverage of the reference, by projection through the original alignment
    D = depth(TL)
    for r, al in A0.items():
        if r not in K: continue
        whole = r not in cutreads
        for a in al:
            if whole: D[a['t']][a['ts']] += 1; D[a['t']][a['te']] -= 1; continue
            for x1, x2 in K[r]:
                iv = q2t(a, x1, x2)
                if iv: D[a['t']][iv[0]] += 1; D[a['t']][iv[1]] -= 1
    C = cov(D)
    print('   (1) reference positions covered (kept parts placed by the original alignment)')
    for mito, name, glen in ((False, 'nuclear', NUC), (True, 'mitochondrial', MT)):
        row = []
        for k in (1, 2, 3, 5):
            b0, b = breadth(C0, k, mito), breadth(C, k, mito); row.append('>=%d reads: %d (%.2f%%), original %d, lost %d' % (k, b, 100.0 * b / glen, b0, b0 - b))
        print('       %-13s %s' % (name, ' | '.join(row)))
    lost = []
    for t in TL:
        for s, e in runs((C0[t] >= 1) & (C[t] == 0)): lost.append((t, s, e))
    ln = [e - s for t, s, e in lost if t not in MITO]
    print('       nuclear positions that lose their last read: %d bp in %d stretches (sizes: %s)' % (sum(ln), len(ln), ', '.join(map(str, sorted(ln, reverse=True)[:12])) + (' ...' if len(ln) > 12 else '')))
    out['coverage'] = dict(nuclear={k: breadth(C, k) for k in (1, 2, 3, 5)}, mito={k: breadth(C, k, True) for k in (1, 2, 3, 5)}, lost_nuclear_bp=sum(ln), lost_stretches=len(ln))
    # the same from aligning the pieces afresh
    AX, _ = (A0, None) if fa is None else read_ref_paf('%s/%s.paf' % (RD, lab))
    if fa is not None:
        Dx = depth(TL)
        for r, al in AX.items():
            for a in al: Dx[a['t']][a['ts']] += 1; Dx[a['t']][a['te']] -= 1
        Cx = cov(Dx)
        print('       for comparison, pieces aligned afresh: nuclear positions with >= 1 read %d (by projection %d, difference %+d = alignment noise)' % (
            breadth(Cx), breadth(C), breadth(Cx) - breadth(C)))
        alb = sum(a['qe'] - a['qs'] for al in AX.values() for a in al)
        print('       pieces with an alignment %d of %d; aligned bases %.1f Mb of %.1f Mb (%.1f%%)' % (len(AX), len(L), alb / 1e6, sum(L.values()) / 1e6, 100.0 * alb / sum(L.values())))

    # (2) the cuts
    if fa is not None:
        tab = collections.Counter(); thr = []; thr_at = []; cutz = {}; shr = collections.Counter()
        for r in cutreads:
            al = A0.get(r, []); zs = zones(K[r], L0[r]); cutz[r] = zs
            for z1, z2 in zs:
                js = [j for j in J0.get(r, []) if j['lo'] <= z2 + TOL and j['hi'] >= z1 - TOL]
                if js:
                    j = min(js, key=lambda j: abs((j['lo'] + j['hi']) / 2.0 - (z1 + z2) / 2.0)); tab[(j['kind'], j['where'])] += 1
                    if j['kind'] != 'indel': shr[(j['kind'], j['where'], j['shared'] > 0)] += 1
                    continue
                a = next((a for a in al if a['qs'] <= z1 - MARGIN and a['qe'] >= z2 + MARGIN), None)
                if a is not None:
                    where = 'mito' if a['t'] in MITO else 'nuclear'; iv = q2t(a, z1, max(z2, z1 + 1))
                    k = others_across(a['t'], iv[0], iv[1], r) if iv else -1
                    bad = indels(a, z1 - 200, z2 + 200)[0] / float(z2 - z1 + 400)
                    tab[('runs straight on in the reference', where)] += 1; thr.append((where, k, z2 - z1, round(bad, 3))); thr_at.append((where, k, r, z1, z2, a['de'])); continue
                lf = sum(min(a['qe'], z1) - max(a['qs'], z1 - 1000) for a in al if a['qe'] > z1 - 1000 and a['qs'] < z1)
                rt = sum(min(a['qe'], z2 + 1000) - max(a['qs'], z2) for a in al if a['qe'] > z2 and a['qs'] < z2 + 1000)
                wh = 'mito' if al and all(a['t'] in MITO for a in al) else 'nuclear' if al else 'unplaced'
                tab[('one side does not align to the reference' if min(lf, rt) < 300 else 'other', wh)] += 1
        print('   (2) cut places: %d on %d reads.  What the original read does there in the reference:' % (sum(tab.values()), len(cutreads)))
        for kind in ('foldback', 'join', 'inversion', 'indel', 'runs straight on in the reference', 'one side does not align to the reference', 'other'):
            row = {w: tab[(kind, w)] for w in ('nuclear', 'mito', 'mito|nuclear', 'unplaced') if tab[(kind, w)]}
            if row: print('       %-42s %5d   %s' % (kind, sum(row.values()), row))
        for where in ('nuclear', 'mito'):
            ks = [k for w, k, z, b in thr if w == where]
            if not ks: continue
            print('       ... runs straight on, %s: %d cuts; other reads lying across that place in the reference: none %d, one %d, 2-4 %d, 5 or more %d' % (
                where, len(ks), sum(k == 0 for k in ks), sum(k == 1 for k in ks), sum(2 <= k <= 4 for k in ks), sum(k >= 5 for k in ks)))
            for name, sel in (('no other read across', lambda k: k == 0), ('one other read across', lambda k: k == 1), ('2 or more across', lambda k: k >= 2)):
                bs = [b for w, k, z, b in thr if w == where and sel(k)]
                if bs: print('             %-22s %4d cuts; the read itself is bad there (more inserted/deleted bases than 99%% of ordinary windows, i.e. > %.0f%%): %d' % (
                    name, len(bs), 100 * BAD, sum(b > BAD for b in bs)))
        for kk, name in ((0, 'no other read'), (1, 'one other read')):
            sel = sorted((r, z1, z2) for w, k, r, z1, z2, d in thr_at if w == 'nuclear' and k == kk); grp = 0; prev = None
            for r, z1, z2 in sel:                                     # two cut places at the two ends of one unsupported stretch are one break
                if prev is None or prev[0] != r or z1 - prev[2] > 20000: grp += 1
                prev = (r, z1, z2)
            print('       ... nuclear, runs straight on with %s across: %d cut places on %d reads, %d separate places (cut places of one read within 20 kb of each other counted once)' % (
                name, len(sel), len({x[0] for x in sel}), grp))
        for name, sel in (('no other read', lambda k: k == 0), ('one other read', lambda k: k == 1), ('2 or more', lambda k: k >= 2)):
            ds = [d for w, k, r, z1, z2, d in thr_at if w == 'nuclear' and sel(k) and d is not None]
            if ds: print('       ... nuclear, runs straight on with %s across: the cut read differs from the reference by %.3f (median; all reads %.3f)' % (name, np.median(ds), med))
        print('       cuts at a turn or jump: also seen in another read (the strain itself, or a repeat) / in this read only: %s' % (
            ', '.join('%s %s %d / %d' % (k, w, shr[(k, w, True)], shr[(k, w, False)]) for k in ('foldback', 'inversion', 'join') for w in ('nuclear', 'mito', 'mito|nuclear') if shr[(k, w, True)] + shr[(k, w, False)])))
        out['cuts'] = {'%s|%s' % k: v for k, v in tab.items()}; out['straight_on'] = thr
        # the other way round: turns and jumps the reference shows - were they cut?
        rec = collections.Counter()
        for r, js in J0.items():
            for j in js:
                if j['kind'] == 'indel': continue
                key = (j['kind'], j['where'], 'unique' if j['uniq'] else 'repeat', 'graph' if r in graph_reads else 'not in graph', 'shared' if j['shared'] else 'single')
                hit = r not in K or any(j['lo'] <= z2 + TOL and j['hi'] >= z1 - TOL for z1, z2 in cutz.get(r, []))
                rec[key + ('n',)] += 1; rec[key + ('cut',)] += hit
                if hit: HITS.setdefault(lab, set()).add((r, j['lo'], j['hi']))
        print('       turns and jumps that the reference shows in the original reads, and how many of them are cut (or the read left out).')
        print('       "in one read only" = no other read has the same turn or jump (both ends within ~0.5 kb): the candidates for artefacts;')
        print('       "also in another read" = the strain itself may differ from the reference there, or it is a repeat:')
        for kind in ('foldback', 'inversion', 'join'):
            for where in ('nuclear', 'mito', 'mito|nuclear'):
                def cnt(what, kw={}):
                    return sum(v for k, v in rec.items() if k[0] == kind and k[1] == where and k[5] == what and all(k[i] == x for i, x in kw.items()))
                if not cnt('n'): continue
                row = []
                for name, kw in (('in one read only', {4: 'single'}), ('  of these: reads of the graph, placed uniquely', {4: 'single', 2: 'unique', 3: 'graph'}), ('also in another read', {4: 'shared'})):
                    n, c = cnt('n', kw), cnt('cut', kw); row.append('%s %d, cut %d (%.0f%%)' % (name, n, c, 100.0 * c / max(1, n)))
                print('         %-10s %-13s %s' % (kind, where, ' | '.join(row)))
        out['recall'] = {'|'.join(k): v for k, v in rec.items()}

    # placement of the pieces
    place = {p: max(al, key=lambda a: a['qe'] - a['qs']) for p, al in AX.items()}
    ov = Overlaps(ava)
    nuc = {r for r in L if gc[r] >= 0.27}

    # (4) overlaps of the graph against the reference (collaborator read set, mitochondrial-like pieces set aside)
    def relations(G):
        P = collections.defaultdict(set)
        for u, v in G.edges():
            if u[:-1] != v[:-1]: P[frozenset((u[:-1], v[:-1]))].add(u[-1] == v[-1])
        return P
    def judge(P):
        """Every (pair, orientation): right = the two reads lie on top of each other in the reference (>= 300 bp) in
        that orientation."""
        J = {}
        for p, o in P.items():
            a, b = tuple(p); X, Y = AX.get(a), AX.get(b)
            for same in o:
                if not X or not Y: J[(p, same)] = 'not placed'; continue
                ovl = [(x, y) for x in X for y in Y if x['t'] == y['t'] and min(x['te'], y['te']) - max(x['ts'], y['ts']) >= 300]
                if any((x['sd'] == y['sd']) == same for x, y in ovl): J[(p, same)] = 'right'
                elif ovl: J[(p, same)] = 'wrong orientation'
                else: J[(p, same)] = 'wrong place' if min(place[a]['mq'], place[b]['mq']) >= UNIQ else 'a read in a repeat, cannot be judged'
        return J
    alive = {r for r in L if base(r) in graph_reads and r in nuc}
    G = ov.build(alive); P = relations(G); JU = judge(P); cnt = collections.Counter(JU.values())
    print('   (4) overlaps of the graph (collaborator read set, mitochondrial-like pieces set aside): %d' % len(JU))
    print('       ' + ' | '.join('%s %d (%.2f%%)' % (k, cnt[k], 100.0 * cnt[k] / len(JU)) for k in ('right', 'wrong orientation', 'wrong place', 'a read in a repeat, cannot be judged', 'not placed')))
    out['overlaps'] = dict(cnt)
    right = {(frozenset(base(x) for x in p), same) for (p, same), v in JU.items() if v == 'right'}
    present = {(frozenset(base(x) for x in p), same) for (p, same) in JU}
    if lab == 'A0': EDGE0 = right
    else:
        lostr = EDGE0 - present
        print('       right overlaps of the original graph: %d; still there %d (%.2f%%), gone %d' % (len(EDGE0), len(EDGE0 & present), 100.0 * len(EDGE0 & present) / len(EDGE0), len(lostr)))
        out['right_overlaps_gone'] = len(lostr)

    # (3) blocks: contained reads recomputed, mitochondrial-like pieces set aside (the graph of the s22 block table)
    st = {r for r in L if L[r] >= 1000 and r in nuc}; st -= ov.contained(st, 1000); G = ov.build(st)
    JU = judge(relations(G)); cnt = collections.Counter(JU.values())
    print('   (3) blocks (contained reads recomputed, mitochondrial-like pieces set aside): %d reads' % len(st))
    print('       overlaps %d: %s' % (len(JU), ' | '.join('%s %d' % (k, cnt[k]) for k in ('right', 'wrong orientation', 'wrong place', 'a read in a repeat, cannot be judged', 'not placed'))))
    blocks = []; seen = set()
    for Cc in nx.weakly_connected_components(G):
        reads = frozenset(x[:-1] for x in Cc)
        if len(reads) < 5 or reads in seen: continue
        seen.add(reads); blocks.append((reads, len(reads) * 2 == len(Cc)))
    blocks.sort(key=lambda b: -len(b[0])); allst = []; kinds = collections.Counter(); spans = []
    for i, (reads, glued) in enumerate(blocks):
        iv = collections.defaultdict(list); amb = unpl = 0
        for r in reads:
            a = place.get(r)
            if a is None: unpl += 1
            elif a['mq'] < UNIQ: amb += 1
            else: iv[a['t']].append((a['ts'], a['te']))
        stt = []
        for t, v in iv.items():
            v.sort(); s, e, n = v[0][0], v[0][1], 1
            for a, b in v[1:]:
                if a <= e: e = max(e, b); n += 1
                else: stt.append((t, s, e, n)); s, e, n = a, b, 1
            stt.append((t, s, e, n))
        big = [x for x in stt if x[3] >= 2]
        kind = 'one stretch of the reference' if len(stt) == 1 else 'one stretch plus single stray reads' if len(big) == 1 else \
               'several stretches of one chromosome' if len({x[0] for x in big}) == 1 else 'several chromosomes' if big else 'not placed'
        kinds[(kind, 'glued' if glued else 'clean')] += 1; spans.append(sum(e - s for t, s, e, n in big if t not in MITO))
        for t, s, e, n in big: allst.append((t, s, e, n, i))
        if kind not in ('one stretch of the reference',) or glued:
            print('       block %2d %s: %d reads (%d in repeats, %d not placed) - %s: %s' % (
                i + 1, 'GLUED' if glued else 'clean', len(reads), amb, unpl, kind,
                '; '.join('%s:%d-%d kb (%d reads)' % (chrom(t), s // 1000, e // 1000, n) for t, s, e, n in sorted(stt, key=lambda x: -x[3])[:8])))
    print('       %d blocks of >= 5 reads: %s' % (len(blocks), dict(('%s, %s' % k, v) for k, v in kinds.items())))
    print('       reference covered by the blocks: %.2f Mb of %.2f Mb nuclear; half of it lies in blocks spanning >= %d kb' % (sum(spans) / 1e6, NUC / 1e6, n50(spans) // 1000))
    out['blocks'] = dict(n=len(blocks), kinds={'%s, %s' % k: v for k, v in kinds.items()}, span=sum(spans), n50=n50(spans))
    # what holds the mixed blocks together: reads that still carry a turn or jump, or overlaps the reference does not confirm?
    def holds(p):
        a, e = POS[p]; js = [j for j in J0.get(base(p), []) if j['kind'] != 'indel' and j['lo'] >= a + 300 and j['hi'] <= e - 300]
        return None if not js else 'single' if any(not j['shared'] for j in js) else 'shared'
    def summ(H):
        nb_ = ng = nm = 0; seen_ = set()
        for Cc in nx.weakly_connected_components(H):
            reads = frozenset(x[:-1] for x in Cc)
            if len(reads) < 5 or reads in seen_: continue
            seen_.add(reads); nb_ += 1; ng += len(reads) * 2 == len(Cc)
            ch = collections.Counter(place[r]['t'] for r in reads if r in place and place[r]['mq'] >= UNIQ)
            nm += sum(v >= 2 for v in ch.values()) >= 2
        return '%d blocks of >= 5 reads, %d glued, %d with reads of two or more chromosomes (>= 2 reads each)' % (nb_, ng, nm)
    inb = set().union(*[b[0] for b in blocks]) if blocks else set()
    hold = {r: holds(r) for r in inb}; h1 = {r for r, h in hold.items() if h == 'single'}; h2 = {r for r, h in hold.items() if h == 'shared'}
    nr = [(u, v) for u, v in G.edges() if u[:-1] != v[:-1] and JU.get((frozenset((u[:-1], v[:-1])), u[-1] == v[-1])) != 'right']
    print('       what holds mixed blocks together.  Reads of the blocks that still carry a turn or jump of the reference (>= 300 bp on both sides):')
    print('         seen in that read only %d, also seen in other reads %d (of %d reads in blocks)' % (len(h1), len(h2), len(inb)))
    wh = collections.Counter(); cls = collections.defaultdict(set)
    for r in h1:
        a_, e_ = POS[r]
        for j in J0.get(base(r), []):
            if j['kind'] != 'indel' and not j['shared'] and j['lo'] >= a_ + 300 and j['hi'] <= e_ - 300:
                w_ = why_not(base(r), j['lo'], j['hi'])[0]; wh[('%s%s' % (j['kind'], '' if j['uniq'] else ', one side in a repeat of the reference'), w_)] += 1
                cls['other reads run through the turn or jump' if 'run through' in w_ else 'no other read aligns on one side of it' if 'no other read' in w_ else 'reads on both sides, none through'].add(r)
    for k_, v_ in sorted(wh.items(), key=lambda kv: -kv[1]): print('           %3d  %-52s in the original reads: %s' % (v_, k_[0], k_[1]))
    print('         as it is:                                             %s' % summ(G))
    H = G.subgraph([x for x in G if x[:-1] not in h1]).copy()
    print('         without the %4d reads with a turn or jump of their own: %s' % (len(h1), summ(H)))
    for c_ in ('other reads run through the turn or jump', 'no other read aligns on one side of it', 'reads on both sides, none through'):
        if cls[c_]: print('           without only the %3d where %-42s %s' % (len(cls[c_]), c_ + ':', summ(G.subgraph([x for x in G if x[:-1] not in cls[c_]]))))
    H = G.subgraph([x for x in G if x[:-1] not in h1 and x[:-1] not in h2]).copy()
    print('         ... and without the %4d with one that others share:     %s' % (len(h2), summ(H)))
    H.remove_edges_from([e_ for e_ in nr if H.has_edge(*e_)])
    print('         ... and without the overlaps the reference does not confirm (%d oriented edges in all): %s' % (len(nr), summ(H)))
    H = G.copy(); H.remove_edges_from(nr)
    print('         only the unconfirmed overlaps removed, all reads kept:  %s' % summ(H))
    out['holds'] = dict(single=len(h1), shared=len(h2), in_blocks=len(inb))
    # what the reads could give at best: stretches of reads that overlap >= 1 kb in the reference
    def best(rs):
        iv = collections.defaultdict(list)
        for r in rs:
            a = place.get(r)
            if a is not None and a['mq'] >= UNIQ and a['t'] not in MITO: iv[a['t']].append((a['ts'], a['te']))
        ideal = []
        for t, v in iv.items():
            v.sort(); s, e, n = v[0][0], v[0][1], 1
            for a, b in v[1:]:
                if a <= e - 1000: e = max(e, b); n += 1
                else: ideal.append((s, e, n)); s, e, n = a, b, 1
            ideal.append((s, e, n))
        i5 = [e - s for s, e, n in ideal if n >= 5]
        return dict(n=len(i5), span=sum(i5), n50=n50(i5))
    for key, name, rs in (('ideal', 'the reads of these blocks (contained reads removed)', st), ('ideal_all', 'all pieces of the set, contained ones included', set(L))):
        o = out[key] = best(rs)
        print('       at best, from where the reads lie in the reference (overlap >= 1 kb), %s: %d stretches of >= 5 reads, %.2f Mb, half of it in stretches >= %d kb' % (
            name, o['n'], o['span'] / 1e6, o['n50'] // 1000))
    # neighbouring blocks along the reference
    Dall = depth(TL)
    for r, al in AX.items():
        for a in al: Dall[a['t']][a['ts']] += 1; Dall[a['t']][a['te']] -= 1
    Call = cov(Dall); allst.sort(); nb = collections.Counter(); want = set(); gaps = []
    for x, y in zip(allst, allst[1:]):
        if x[0] != y[0] or x[4] == y[4]: continue
        d = y[1] - x[2]
        if d <= -1000: nb['overlap >= 1 kb in the reference'] += 1; want.add(frozenset((x[4], y[4])))
        elif d <= 0: nb['touch or overlap < 1 kb'] += 1
        else:
            m = int(Call[x[0]][x[2]:y[1]].min()); m0 = int(C0[x[0]][x[2]:y[1]].min()); gaps.append(d)
            nb['a gap that other reads of the set cover' if m >= 1 else 'a gap that no read covers, made by the cleaning' if m0 >= 1 else 'a gap that no read covers, already in the original reads'] += 1
    print('       neighbouring blocks along a chromosome: %s' % dict(nb))
    out['neighbours'] = dict(nb)
    if want:
        bid = {r: i for i, (reads, glued) in enumerate(blocks) for r in reads}; why = {}
        for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
            if q == t or q not in bid or t not in bid: continue
            k = frozenset((bid[q], bid[t]))
            if k not in want: continue
            span = min(qe - qs, te - ts)
            if sd == '+': dove = (ql - qe <= 1000 and ts <= 1000) or (qs <= 1000 and tl - te <= 1000)
            else:         dove = (ql - qe <= 1000 and tl - te <= 1000) or (qs <= 1000 and ts <= 1000)
            cont = max(qs, ql - qe) <= 1000 or max(ts, tl - te) <= 1000
            score = (idn >= 0.92) + (span >= 1000) + (dove and not cont)
            reason = 'passes every threshold' if score == 3 else 'identity < 0.92' if idn < 0.92 and span >= 1000 and dove else \
                     'overlap < 1 kb' if span < 1000 and idn >= 0.92 else 'one read lies inside the other' if cont else \
                     'overlap stops > 1 kb before a read end' if not dove else 'several thresholds'
            if k not in why or score > why[k][0]: why[k] = (score, reason)
        rc_ = collections.Counter(why[k][1] if k in why else 'the aligner reports no overlap between the two blocks' for k in want)
        print('       ... of those that overlap >= 1 kb in the reference, the best alignment between reads of the two blocks: %s' % dict(rc_))
        out['why_not_joined'] = dict(rc_)

    # (5) calls of s11 against the reference (original reads only)
    if lab == 'A0':
        print('   (5) fold-back calls of s11 (no reference used) against the reference')
        def verdict(r, f):
            al = A0s.get(r)
            if not al: return 'read does not align to the reference'
            js = [j for j in junctions(al) if f['lo'] - 300 <= (j['lo'] + j['hi']) / 2.0 <= f['hi'] + 300]
            turn = [j for j in js if j['kind'] in ('foldback', 'inversion')]
            if turn: return 'the read comes back on the other strand of the reference (%s)' % ('within 2 kb of where it stopped' if any(j['kind'] == 'foldback' for j in turn) else '2-50 kb away')
            c = union([dict(qs=max(a['qs'], f['lo']), qe=min(a['qe'], f['hi'])) for a in al if a['qe'] > f['lo'] and a['qs'] < f['hi']]) / max(1.0, f['hi'] - f['lo'])
            if c >= 0.9 and not any(j['kind'] == 'join' for j in js):
                big = max([indels(a, f['lo'], f['hi'])[1] for a in al if a['qe'] > f['lo'] and a['qs'] < f['hi']] + [1000 if any(j['kind'] == 'indel' for j in js) else 0])
                return 'read runs straight through: the reference has the same structure' if big < 150 else 'read runs straight through, but with %s bp more or less than the reference' % ('150-999' if big < 1000 else '>= 1000')
            return 'part of the structure does not align to the reference' + (' (a jump to another place)' if any(j['kind'] == 'join' for j in js) else '')
        for name, sel in (('REAL inverted structure', lambda f: f['class'] != 'artefact_cut'), ('artefact fold-back', lambda f: f['class'] == 'artefact_cut')):
            vt = collections.Counter();
            for r, f in FOLD.items():
                if sel(f) and r in L0:
                    al = A0.get(r); wh = 'unplaced' if not al else 'mito' if max(al, key=lambda a: a['qe'] - a['qs'])['t'] in MITO else 'nuclear'
                    vt[(verdict(r, f), wh)] += 1
            print('       called %s: %d reads' % (name, sum(vt.values())))
            for (v, wh), n in sorted(vt.items(), key=lambda kv: -kv[1]): print('         %5d  %-8s %s' % (n, wh, v))
            out['calls ' + name] = {'%s|%s' % k: v for k, v in vt.items()}
        sites = collections.defaultdict(list)
        for r, s in SITE.items(): sites[s].append(r)
        print('       the sites of real structures, largest first (reads | where the reads lie | verdicts):')
        for s, rs in sorted(sites.items(), key=lambda kv: -len(kv[1])):
            loc = collections.Counter(); vd = collections.Counter()
            for r in rs:
                al = A0.get(r)
                if al:
                    a = max(al, key=lambda a: a['qe'] - a['qs']); loc['%s:%d kb' % (chrom(a['t']), (a['ts'] + a['te']) // 2 // 20000 * 20)] += 1
                else: loc['not aligned'] += 1
                vd[verdict(r, FOLD[r]).split(' (')[0].split(':')[0]] += 1
            print('         %3d reads | %s | %s' % (len(rs), ', '.join('%s x%d' % kv for kv in loc.most_common(3)), dict(vd)))
    del ov
    sys.stdout.flush()

# (6) the turns and jumps seen in one read only: which of them does each method cut, and could reads have told?
if len(HITS) >= 2:
    labs = [l for l, _, _, _ in SETS if l in HITS]
    print('\n' + '=' * 110 + '\n(6) turns and jumps seen in one read only: who cuts which, and what the other reads show there')
    print('    "reads across an end" = other original reads whose reference alignment runs straight on (>= 500 bp both ways) at the')
    print('    reference position where this read turns or jumps: reads that contradict it.  Mitochondrial ends are not counted (depth ~290).')
    print('    "shorter side" = bases of the read on the shorter side of the turn or jump.')
    for kind, where in (('foldback', 'nuclear'), ('join', 'nuclear'), ('join', 'mito|nuclear')):
        rows = []; wn = collections.Counter(); noisy = []
        for r, js in J0.items():
            for j in js:
                if j['kind'] != kind or j['where'] != where or j['shared']: continue
                acr = [others_across(t, p, p, r) for t, p in j['ends'] if t not in MITO]
                if kind == 'foldback': acr = [max(acr)]                                   # one place, seen from both arms
                a_cat = 'reads across every end' if min(acr) >= 1 else 'reads across one end only' if max(acr) >= 1 else 'no read across any end'
                sh = min(j['lo'], L0[r] - j['hi']); s_cat = '< 1 kb' if sh < 1000 else '1-3 kb' if sh < 3000 else '>= 3 kb'
                rows.append((a_cat, s_cat, {l for l in labs if (r, j['lo'], j['hi']) in HITS[l]}))
                if 'T1k1' in labs and (r, j['lo'], j['hi']) not in HITS['T1k1']:
                    w_, bare = why_not(r, j['lo'], j['hi']); wn[('shorter side ' + ('< 1 kb' if sh < 1000 else '>= 1 kb'), w_)] += 1
                    if bare is not None and sh >= 1000 and None not in j['de']: noisy.append((j['de'][bare], j['de'][1 - bare]))
        if not rows: continue
        n = len(rows); print('\n    %s, %s: %d' % (kind, where, n))
        def line(name, sel):
            xs = [h for a_, s_, h in rows if sel(a_, s_)]
            if xs: print('      %-46s %4d | cut by %s | by none %d' % (name, len(xs), ', '.join('%s %d (%.0f%%)' % (l, sum(l in h for h in xs), 100.0 * sum(l in h for h in xs) / len(xs)) for l in labs), sum(not h for h in xs)))
        line('all', lambda a_, s_: True)
        for c in ('reads across every end', 'reads across one end only', 'no read across any end'): line(c, lambda a_, s_, c=c: a_ == c)
        for c in ('< 1 kb', '1-3 kb', '>= 3 kb'): line('shorter side ' + c, lambda a_, s_, c=c: s_ == c)
        line('shorter side >= 1 kb and reads across every end', lambda a_, s_: s_ != '< 1 kb' and a_ == 'reads across every end')
        line('shorter side >= 1 kb, no read across any end', lambda a_, s_: s_ != '< 1 kb' and a_ == 'no read across any end')
        if 'P2' in labs:
            print('      cut by the special cases (P2) or by the rule: %s' % ', '.join('P2 or %s %d (%.0f%%)' % (l, sum(('P2' in h) or (l in h) for _, _, h in rows), 100.0 * sum(('P2' in h) or (l in h) for _, _, h in rows) / n) for l in labs if l != 'P2'))
        for c in ('shorter side < 1 kb', 'shorter side >= 1 kb'):
            sub = {k[1]: v for k, v in wn.items() if k[0] == c}
            if sub: print('      not cut by the plain rule (T1k1), %s: %d - %s' % (c, sum(sub.values()), '; '.join('%s %d' % kv for kv in sorted(sub.items(), key=lambda kv: -kv[1]))))
        print('        ("nothing runs through and both sides have reads": the cut lies > 1 kb from the place, or the piece was too short to keep)')
        if noisy: print('        shorter side >= 1 kb, no other read aligns on one side: on that side the read differs from the reference by %.3f (median), on the other side by %.3f; all reads %.3f; that side differs by more than 0.10 in %d of %d' % (
            np.median([x for x, y in noisy]), np.median([y for x, y in noisy]), med, sum(x > 0.10 for x, y in noisy), len(noisy)))
        res.setdefault('who_cuts', {})['%s|%s' % (kind, where)] = [(a_, s_, sorted(h)) for a_, s_, h in rows]
json.dump(res, open('out/s23_reference_check%s.json' % ('_' + '_'.join(sorted(only)) if only else ''), 'w'), indent=1, default=str)
