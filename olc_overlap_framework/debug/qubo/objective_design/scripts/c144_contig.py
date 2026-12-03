"""Diagnostic with the reference: spell the contig a layout implies (error-free reads cut from the reference) and compare with the truth."""
import sys, json
import mappy as mp, networkx as nx
C = sys.argv[1]
G = nx.read_graphml(C + '/graph_full_oriented.graphml')
R = json.load(open(C + '/reference_path.json'))['nodes']
T = {x['id']: x for x in json.load(open(C + '/truth.json'))}
name, ref = next((n, s) for n, s, _ in mp.fastx_read(C + '/reference.fasta'))
s0 = min(x['start'] for x in T.values())
pos = {v[:-1]: i for i, v in enumerate(R)}; rori = {v[:-1]: v[-1] for v in R}; byp = {i: v for i, v in enumerate(R)}
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
node = lambda p, rev=False: flip(byp[p]) if rev else byp[p]
seg = lambda a, b, rev=False: [node(p, True) for p in range(b, a - 1, -1)] if rev else [node(p) for p in range(a, b + 1)]
def readseq(v):
    t = T[v[:-1]]; s = ref[t['start'] - s0:t['end'] - s0]
    return s if v[-1] == rori[v[:-1]] else mp.revcomp(s)
def contig(P):
    s = readseq(P[0])
    for u, v in zip(P, P[1:]):
        r = readseq(v); s += r[G[u][v]['overlap_span']:]
    return s
cands = {
 'reference': seg(0, 143),
 'flip A only (0-48 reversed)': seg(0, 48, True) + seg(49, 143),
 'flip B only (18-27)': seg(0, 17) + seg(18, 27, True) + seg(28, 143),
 'flip C only (22-24)': seg(0, 21) + seg(22, 24, True) + seg(25, 143),
 'model-5 (A+B+C)': seg(28, 48, True) + seg(18, 21) + seg(22, 24, True) + seg(25, 27) + seg(0, 17, True) + seg(49, 143),
 'model-3 (0-49 reversed, 22-24 kept)': seg(25, 49, True) + seg(22, 24) + seg(0, 21, True) + seg(50, 143),
}
a = mp.Aligner(seq=ref, preset='asm5', best_n=1)
for n, P in cands.items():
    c = contig(P)
    hits = sorted((h for h in a.map(c) if h.is_primary and h.blen >= 3000), key=lambda h: h.q_st)
    print('\n%s: contig %d bp (truth %d)' % (n, len(c), len(ref)))
    cov = 0
    for h in hits:
        print('   contig %8d-%8d  %s  ref %8d-%8d  aligned %7d  differences %d' % (h.q_st, h.q_en, '+' if h.strand == 1 else '-', h.r_st, h.r_en, h.blen, h.NM)); cov += h.q_en - h.q_st
    # forced collinear comparison: windows of 5 kb, forward strand, within 30 kb of the collinear position
    W = 5000; bad = 0; nm = 0; ok = 0
    b = mp.Aligner(seq=ref, preset='asm5', best_n=20)
    shift = len(ref) - len(c)
    for st in range(0, len(c) - W + 1, W):
        best = None
        for h in b.map(c[st:st + W]):
            exp = st + (shift if st > len(c) // 2 else 0)
            if h.strand == 1 and abs(h.r_st - h.q_st - exp) <= 30000 and h.blen >= 0.9 * W:
                if best is None or h.NM < best: best = h.NM
        if best is None: bad += W
        else: ok += W; nm += best
    print('   forward-collinear view (5 kb windows): %d bp align in place with %d differences; %d bp have no in-place forward match' % (ok, nm, bad))
