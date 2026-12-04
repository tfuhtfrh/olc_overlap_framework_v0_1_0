"""Cleaning of the reads of one high-copy element (here: the mitochondrial reads) before contained reads are removed.

    python clean_high_depth.py <read_cleaning_foldback dir> <depth_classes .reads.tsv> <reads .fa> <all-vs-all PAF> <out prefix>
                               [select=depth|gc] [level=1] [group=0] [ratio=0.5] [floor=0.1] [min_piece=1000] [min_idn=0.92] [clean=1]

Why a step of its own.  At a depth in the hundreds every ordinary read is contained in some other read, so "keep the
reads that are not contained" keeps the longest reads AND every read that carries something nobody else has: a turn
that was not cut, a join of two molecules, a tail of other DNA, a badly read stretch.  At nuclear depth these are a
small share of what is kept; here they are most of it.  The same depth gives the remedy: a stretch of a read that
is really part of the element is followed by many other reads.

Rule (the local-depth variant "TD" of the read-cleaning notes, s21_support_trim.py, with three changes for high depth):
  support(x)  = number of other selected reads with an overlap (identity >= min_idn, >= 600 bp) that runs through x,
                every overlap shortened by 200 bp at each end unless the end sits within 100 bp of the read's end
  unsupported = support(x) < ratio * (the smaller of the largest support 0.4-1.5 kb to the left and to the right), or
                support(x) < floor * (median support of all selected reads)            <- new: an absolute floor
  pieces      = the supported stretches.  Unsupported stretches are dropped, also at the two ends of a read
                                                                                        <- new: s21 keeps the ends
  min_idn     0.92 instead of the 0.90 of s21 = the threshold of the graph              <- new.  This genome is 83 % A+T and
                false overlaps sit at low identity (overlap_truth.py, uncleaned reads, judged on the reference: of the
                overlaps of 600-1000 bp 82 % are false at 0.86-0.88, 22 % at 0.88-0.90, 7 % at 0.90-0.92, 2 % from 0.92 up;
                of those >= 1 kb 13 %, 2 %, 0.8 % and 0.5 %).  With min_idn=0.90 the circle comes out the same, but 28 reads
                instead of 12 survive the removal of contained reads, 13 of them without any arc (README).
Pieces shorter than min_piece are dropped.  The first piece of a read keeps its name, later ones get ~2, ~3 ... appended.
clean=0 writes the selected reads >= min_piece unchanged (the comparison "what if this step is left out").
Only overlaps among the selected reads count, so reads that got into the selection by accident (other high-copy
sequence at a similar depth) have no support here and drop out.

Writes <prefix>.fa (pieces), <prefix>.pieces.tsv (read, piece, from, to: private) and <prefix>.clean.json (numbers only).
"""
import sys, json, collections
import numpy as np
LIB, TSV, FA, PAF, PREFIX = sys.argv[1:6]
sys.path.insert(0, LIB)
from common import read_paf                                     # noqa: E402
opt = dict(select='depth', level='1', group='0', ratio='0.5', floor='0.1', min_piece='1000', min_idn='0.92', clean='1'); opt.update(a.split('=', 1) for a in sys.argv[6:])
RATIO = float(opt['ratio']); FLOOR = float(opt['floor']); MINP = int(opt['min_piece'])
T, END, MIN_ALN, MIN_IDN = 200, 100, 600, float(opt['min_idn'])


def flank_max(c, B=50, W=22):
    """For every position x: the largest support in x-1500 .. x-400 (left) and in x+400 .. x+1500 (right).  (as in s21)"""
    n = len(c); nb = (n + B - 1) // B
    pad = np.zeros(nb * B, dtype=np.int32); pad[:n] = c; bm = pad.reshape(nb, B).max(axis=1)
    if nb < W: return np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
    win = np.lib.stride_tricks.sliding_window_view(bm, W).max(axis=1)
    x = np.arange(n); li = (x - 1500) // B; ri = (x + 400) // B; k = len(win)
    left = np.where((li >= 0) & (li < k), win[np.clip(li, 0, k - 1)], 0)
    right = np.where((ri >= 0) & (ri < k), win[np.clip(ri, 0, k - 1)], 0)
    return left, right


rows = [l.rstrip('\n').split('\t') for l in open(TSV)]; col = {h: i for i, h in enumerate(rows[0])}; rows = rows[1:]
if opt['select'] == 'depth': S = {r[0] for r in rows if r[col['level']] == opt['level'] and r[col['group']] == opt['group']}
else: S = {r[0] for r in rows if r[col['low_gc']] == '1'}
seqs = {}; name = None
for line in open(FA):
    if line[0] == '>': name = line[1:].strip().split()[0]; keep = name in S; seqs[name] = [] if keep else None
    elif seqs[name] is not None: seqs[name].append(line.strip())
seqs = {r: ''.join(v) for r, v in seqs.items() if v is not None}
diff = {r: np.zeros(len(s) + 1, np.int32) for r, s in seqs.items()}
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(PAF):
    if q == t or idn < MIN_IDN or qe - qs < MIN_ALN or q not in S or t not in S: continue
    for r, s, e, n in ((q, qs, qe, ql), (t, ts, te, tl)):
        s2 = s if s <= END else s + T; e2 = e if e >= n - END else e - T
        if e2 > s2: diff[r][s2] += 1; diff[r][e2] -= 1
sup = {r: np.cumsum(diff[r])[:len(seqs[r])] for r in seqs}
typical = float(np.median(np.concatenate([c[::50] for c in sup.values()])))
floor = max(1.0, FLOOR * typical)

st = collections.Counter(); out = []; kinds = collections.Counter()
for r in sorted(seqs):
    c = sup[r]; n = len(c); st['reads'] += 1; st['bases_in'] += n
    left, right = flank_max(c)
    ok = (c >= floor) & (c >= RATIO * np.minimum(left, right))
    if opt['clean'] == '0': ok = np.ones(n, bool)
    edge = np.flatnonzero(np.diff(np.concatenate(([0], ok.astype(np.int8), [0]))))
    iv = list(zip(edge[::2].tolist(), edge[1::2].tolist()))
    if not iv: st['reads_without_support'] += 1; st['bases_without_support'] += n; continue
    if iv[0][0] > 0: st['left_ends_trimmed'] += 1; st['bases_trimmed_at_ends'] += iv[0][0]
    if iv[-1][1] < n: st['right_ends_trimmed'] += 1; st['bases_trimmed_at_ends'] += n - iv[-1][1]
    st['interior_cuts'] += len(iv) - 1; st['reads_cut_inside'] += len(iv) > 1
    for (s1, e1), (s2, e2) in zip(iv, iv[1:]):
        st['bases_dropped_inside'] += s2 - e1
        # what the stretch looks like: nobody runs through (join / other DNA), or fewer than the neighbourhood (turn that the overlapper chained through)
        kinds['nobody runs through' if int(c[e1:s2].max()) < floor else 'fewer than half of the neighbourhood'] += 1
    j = 0
    for a, e in iv:
        if e - a < MINP: st['pieces_dropped_short'] += 1; st['bases_dropped_short'] += e - a; continue
        j += 1; nm = r if j == 1 else '%s~%d' % (r, j)
        out.append((nm, r, a, e)); st['pieces'] += 1; st['bases_out'] += e - a
with open(PREFIX + '.fa', 'w') as f, open(PREFIX + '.pieces.tsv', 'w') as g:
    g.write('read\tlength\tpiece\tfrom\tto\n')
    for nm, r, a, e in out:
        f.write('>%s\n%s\n' % (nm, seqs[r][a:e])); g.write('%s\t%d\t%s\t%d\t%d\n' % (r, len(seqs[r]), nm, a, e))
info = dict(options=opt, selected_reads=len(S), typical_support=typical, floor=floor, **st, interior_cut_kinds=dict(kinds),
            piece_length_quantiles=[int(v) for v in np.quantile([e - a for _, _, a, e in out], [0, .25, .5, .75, 1])])
json.dump(info, open(PREFIX + '.clean.json', 'w'), indent=1); print(json.dumps(info, indent=1))
