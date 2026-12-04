"""Step 21: one rule instead of three special cases - cut a read wherever no other read runs through it.

    python -I s21_support_trim.py <ava.paf> <reads.fa|-> <out_dir> [variants, e.g. T1k1,TD]

A position of a read is SUPPORTED when at least k other reads have an alignment that runs through it (alignments with
identity >= 0.90 and >= 600 bp, shortened by 200 bp at each end unless that end sits within 100 bp of the read's end).
An interior stretch that is not supported is where the read stops being one piece of the genome as far as the other
reads can tell: the turn of a fold-back, a join of two molecules, or a place nobody else covers.  The read is cut
there.  No self-alignment, no symmetry centre, no separate junction test.  A real inverted repeat is not cut, because
other reads run through it.

Nothing but the cut zone is thrown away: an unsupported stretch of <= 1 kb is dropped (it holds the join), a longer
one is kept as a piece of its own; unsupported read ends stay attached.  Pieces are named <read>, <read>~2, ... and
pieces shorter than 500 bp are not written.  Reads that no other read aligns to are written unchanged.

Variants written in one go (reads_<name>.fa and pieces_<name>.tsv in <out_dir>):
  T1k1  k = 1
  T1k2  k = 2
  T2    k = 1, and cut only where at least one other read on each side stops aligning at the stretch while it goes on
        itself for >= 500 bp (a join seen from both sides); elsewhere the stretch is taken for a coverage gap and left.
  TD    k relative to the local depth: a position is unsupported when fewer reads run through it than HALF of what
        runs through the read 0.4-1.5 kb to its left and to its right (and always when none does).  Needed where the
        depth is in the hundreds and fold-back reads are dense: there a few other fold-backs that turn close by are
        chained through the turn by the aligner (minimap2 ava-ont allows a 2 kb shift inside one alignment).
  T3    k = 1, and cut only where at least one other read, on EITHER side, stops aligning at the stretch while it goes
        on itself for >= 500 bp.  Such a read says "the genome continues differently here".  Where the reads on both
        sides simply end, the stretch is a thin place of the coverage and the read is the only link across it: not cut.
        (Added after the check against a reference, s23: T1k1 and TD cut 38 such single links.)
  TD3   TD with the same condition.
"""
import sys, os, json, collections
sys.path.insert(0, '.')
from common import *
import numpy as np
RATIO = 0.5
def flank_max(c, B=50, W=22):
    """For every position x: the largest depth in x-1500 .. x-400 (left) and in x+400 .. x+1500 (right), 50 bp steps."""
    n = len(c); nb = (n + B - 1) // B
    pad = np.zeros(nb * B, dtype=np.int32); pad[:n] = c; bm = pad.reshape(nb, B).max(axis=1)
    if nb < W: return np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
    win = np.lib.stride_tricks.sliding_window_view(bm, W).max(axis=1)       # win[i]: positions i*50 .. i*50+1100
    x = np.arange(n); li = (x - 1500) // B; ri = (x + 400) // B; k = len(win)
    left = np.where((li >= 0) & (li < k), win[np.clip(li, 0, k - 1)], 0)
    right = np.where((ri >= 0) & (ri < k), win[np.clip(ri, 0, k - 1)], 0)
    return left, right
ava, src, outd = sys.argv[1:4]
T, END, DROP, MINLEN = 200, 100, 1000, 500
if src == '-': seqs = {r: s for r, s in load_reads().items() if len(s) >= 500}
else:
    seqs = {}
    for line in open(src):
        if line[0] == '>': name = line[1:].strip()
        else: seqs[name] = line.strip()
hits = collections.defaultdict(list)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(ava):
    if q == t or idn < 0.90 or qe - qs < 600: continue
    ob, oa = (ts, tl - te) if sd == '+' else (tl - te, ts); hits[q].append((qs, qe, ob >= 500, oa >= 500))
    ob, oa = (qs, ql - qe) if sd == '+' else (ql - qe, qs); hits[t].append((ts, te, ob >= 500, oa >= 500))

def pieces(r, k, need_stops):
    n = len(seqs[r]); hs = hits.get(r)
    if not hs: return [(0, n)], 0
    d = np.zeros(n + 1, dtype=np.int32)
    for s, e, cb, ca in hs:
        s2 = s if s <= END else s + T; e2 = e if e >= n - END else e - T
        if e2 > s2: d[s2] += 1; d[e2] -= 1
    c = np.cumsum(d)[:n]
    if k == 'depth':
        left, right = flank_max(c)                                            # 0 where there is no full window: plain k = 1 there
        sup = ((c >= 1) & (c >= RATIO * np.minimum(left, right))).astype(np.int8)
    else: sup = (c >= k).astype(np.int8)
    edge = np.flatnonzero(np.diff(np.concatenate(([0], sup, [0]))))
    iv = list(zip(edge[::2].tolist(), edge[1::2].tolist()))          # supported intervals
    if len(iv) <= 1: return [(0, n)], 0
    out = []; a = 0; ncut = 0
    for (s1, e1), (s2, e2) in zip(iv, iv[1:]):                        # the unsupported stretch is [e1, s2)
        if need_stops:
            left = sum(1 for s, e, cb, ca in hs if e1 - 100 <= e <= e1 + 500 and ca)
            right = sum(1 for s, e, cb, ca in hs if s2 - 500 <= s <= s2 + 100 and cb)
            if need_stops == 'either':
                if left + right < 1: continue
            elif left < need_stops or right < need_stops: continue
        ncut += 1; out.append((a, e1))
        if s2 - e1 > DROP: out.append((e1, s2))
        a = s2
    out.append((a, n))
    return out, ncut

os.makedirs(outd, exist_ok=True); summary = {}
ONLY = sys.argv[4].split(',') if len(sys.argv) > 4 else None
for name, k, need in (('T1k1', 1, 0), ('T1k2', 2, 0), ('T2', 1, 1), ('TD', 'depth', 0), ('T3', 1, 'either'), ('TD3', 'depth', 'either')):
    if ONLY and name not in ONLY: continue
    st = collections.Counter()
    with open('%s/reads_%s.fa' % (outd, name), 'w') as f, open('%s/pieces_%s.tsv' % (outd, name), 'w') as g:
        g.write('read\tlength\tpiece\tfrom\tto\n')
        for r, s in seqs.items():
            ps, ncut = pieces(r, k, need); st['reads'] += 1; st['bases_in'] += len(s); st['cuts'] += ncut; st['reads_cut'] += ncut > 0
            j = 0
            for a, e in ps:
                if e - a < MINLEN: st['pieces_dropped_short'] += 1; continue
                j += 1; nm = r if j == 1 else '%s~%d' % (r, j)
                f.write('>%s\n%s\n' % (nm, s[a:e])); st['written'] += 1; st['bases_out'] += e - a
                if ncut: g.write('%s\t%d\t%s\t%d\t%d\n' % (r, len(s), nm, a, e))
    summary[name] = dict(st); print(name, dict(st), flush=True)
json.dump(summary, open('%s/summary_%s.json' % (outd, '_'.join(summary)), 'w'), indent=1)
