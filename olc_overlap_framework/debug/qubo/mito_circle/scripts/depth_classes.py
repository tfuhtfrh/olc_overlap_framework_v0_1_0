"""Sort the reads into depth levels from the all-vs-all overlaps alone, and compare with the GC rule.

    python depth_classes.py <reads .fa> <all-vs-all PAF> <reads-to-reference PAF | none> <mito contig name> <out prefix>
                            [win=200] [min_aln=500] [min_idn=0.85] [gc=0.27] [min_len=1000]

No reference and no base composition enter the split.  For every read:
  depth profile   number of OTHER reads whose overlap covers each 200 bp window of the read (a pair counts once per window)
  read depth      median of the profile over the windows of the read
Depth levels: histogram of log2(depth + 1), every read weighted by its length, bins of 0.25, smoothed over 3 bins.
A level is a peak that holds >= 1 % of the bases under it and is separated from its neighbour by a valley that is at
most half as high as the lower of the two peaks; the cuts are put in the valleys.  Level 0 is the ordinary
(single-copy) depth; every higher level is a class of high-copy sequence (organelle, rDNA array, plasmid ...).
Inside each high level the reads are grouped by their overlaps with one another (connected components), because two
unrelated elements can have the same depth.  Which element a group is cannot be read off the depth.
Reads shorter than min_len get a depth that is too low (an overlap has to be >= min_aln long and the overlapper
misses many short overlaps), so the levels are fitted on the reads >= min_len; shorter reads are classified with the
same cuts and reported separately.

The reference and GC are only used afterwards, to say how the two ways of splitting compare:
  truth   "mito" when >= 50 % of the read aligns to the mitochondrial contig and < 20 % elsewhere, "nuclear" the other
          way round, "mixed" when both parts are >= 20 % (or >= 1 kb each), otherwise "unplaced".
Writes <prefix>.reads.tsv (per read, with names: private) and <prefix>.summary.json (numbers only).
"""
import sys, json, math, collections
import numpy as np

FA, PAF, RPAF, MITO, PREFIX = sys.argv[1:6]
opt = dict(win='200', min_aln='500', min_idn='0.85', gc='0.27', min_len='1000'); opt.update(a.split('=', 1) for a in sys.argv[6:])
WIN = int(opt['win']); MIN_ALN = int(opt['min_aln']); MIN_IDN = float(opt['min_idn']); GC_CUT = float(opt['gc']); MIN_LEN = int(opt['min_len'])
BIN = 0.25


def read_fa(path):
    L = {}; gc = {}; name = None; buf = []
    def flush():
        if name is not None:
            s = ''.join(buf).upper(); L[name] = len(s); gc[name] = (s.count('G') + s.count('C')) / max(1, len(s))
    for line in open(path):
        if line[0] == '>': flush(); name = line[1:].strip().split()[0]; buf = []
        else: buf.append(line.strip())
    flush(); return L, gc


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out


def profiles(L, paf):
    """{read: depth per window}, {read: set of overlap partners}, rows used"""
    nwin = {r: max(1, L[r] // WIN) for r in L}
    prof = {r: np.zeros(nwin[r] + 1, np.int32) for r in L}
    pair_iv = collections.defaultdict(lambda: ([], [])); nrow = 0
    for line in open(paf):
        c = line.split('\t', 12); q, t = c[0], c[5]
        if q == t: continue
        qs, qe, ts, te = int(c[2]), int(c[3]), int(c[7]), int(c[8])
        if min(qe - qs, te - ts) < MIN_ALN: continue
        dv = None
        for x in c[12].split('\t'):
            if x.startswith('dv:f:'): dv = float(x[5:]); break
        idn = 1.0 - dv if dv is not None else int(c[9]) / max(1, int(c[10]))
        if idn < MIN_IDN: continue
        a, b = pair_iv[(q, t)]; a.append((qs, qe)); b.append((ts, te)); nrow += 1
    NB = collections.defaultdict(set)
    for (q, t), (a, b) in pair_iv.items():
        NB[q].add(t); NB[t].add(q)
        for r, iv in ((q, a), (t, b)):
            p = prof[r]; n = nwin[r]
            for s, e in union(iv):
                i = min(n, (s + WIN // 2) // WIN); j = min(n, (e + WIN // 2) // WIN)     # windows whose centre is covered
                if j > i: p[i] += 1; p[j] -= 1
    return {r: np.cumsum(prof[r][:-1]) for r in L}, NB, nrow


def levels(x, w):
    """cuts between depth levels from a weighted histogram of x = log2(depth + 1); returns (cuts in x, peaks in x, histogram)"""
    nb = int(math.ceil((x.max() + 1e-9) / BIN)) + 1
    h = np.bincount(np.minimum((x / BIN).astype(int), nb - 1), weights=w, minlength=nb)
    s = np.convolve(h, np.ones(3) / 3, mode='same'); tot = h.sum()
    peaks = [i for i in range(nb) if s[i] >= 0.01 * tot / 3 and s[i] >= s[max(0, i - 1)] and s[i] >= s[min(nb - 1, i + 1)] and (i == 0 or s[i] > s[i - 1] or i == nb - 1 or s[i] > s[i + 1])]
    keep = []                                                    # merge peaks that are not separated by a deep valley
    for p in peaks:
        if not keep: keep.append(p); continue
        q = keep[-1]; v = q + int(np.argmin(s[q:p + 1]))
        if s[v] <= 0.5 * min(s[q], s[p]): keep.append(p)
        elif s[p] > s[q]: keep[-1] = p
    cuts = []
    for q, p in zip(keep, keep[1:]):
        v = q + int(np.argmin(s[q:p + 1])); cuts.append((v + 0.5) * BIN)
    out = [k for k in keep]
    # a level must hold >= 1 % of the bases: drop the cut on its lighter side otherwise
    while True:
        edges = [-1] + cuts + [1e9]; mass = [w[(x >= a) & (x < b)].sum() / tot for a, b in zip(edges, edges[1:])]
        small = [i for i, m in enumerate(mass) if m < 0.01]
        if not small: break
        i = small[0]; del cuts[i - 1 if i == len(mass) - 1 or (i > 0 and mass[i - 1] < mass[i + 1]) else i]; del out[i]
    return cuts, [(k + 0.5) * BIN for k in out], h


L, GC = read_fa(FA)
prof, NB, nrow = profiles(L, PAF)
depth = {r: float(np.median(prof[r])) for r in L}
names = sorted(L); fit = [r for r in names if L[r] >= MIN_LEN and depth[r] >= 1]      # reads nobody overlaps are left out of the fit
cuts_x, peaks_x, hist = levels(np.array([math.log2(depth[r] + 1.0) for r in fit]), np.array([L[r] for r in fit], float))
cuts = [2 ** c - 1 for c in cuts_x]
nlev = len(cuts) + 1
_mass = [sum(L[r] for r in fit if sum(depth[r] > c for c in cuts) == lv) for lv in range(nlev)]
BASE = int(np.argmax(_mass))                                    # the level that holds most bases is the ordinary depth; numbered 0
level = {r: int(sum(depth[r] > c for c in cuts)) - BASE for r in L}
# reads that are high on one part and ordinary on the other (two molecules joined, or the edge of an array)
share = {r: float(np.mean(prof[r] > cuts[BASE])) if len(cuts) > BASE else 0.0 for r in L}
partly = {r for r in L if 0.2 <= share[r] <= 0.8 and L[r] >= 2000}

# ---- groups inside every high level -------------------------------------------------------------------------------
gid = {}; groups = []
for lv in range(1, nlev - BASE):
    S = {r for r in L if level[r] == lv}; parent = {r: r for r in S}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for r in S:
        for o in NB[r]:
            if o in S:
                ra, rb = find(r), find(o)
                if ra != rb: parent[ra] = rb
    comp = collections.defaultdict(list)
    for r in S: comp[find(r)].append(r)
    for g in sorted(comp.values(), key=lambda g: -sum(L[r] for r in g)):
        for r in g: gid[r] = len(groups)
        groups.append((lv, g))

# ---- truth from the reference (judging only) ----------------------------------------------------------------------
truth = {}
if RPAF != 'none':
    cov = collections.defaultdict(lambda: ([], []))
    for line in open(RPAF):
        c = line.split('\t', 12)
        if int(c[3]) - int(c[2]) < 300: continue
        cov[c[0]][0 if c[5] == MITO else 1].append((int(c[2]), int(c[3])))
    for r in L:
        m, n = cov[r] if r in cov else ([], [])
        bm = sum(e - s for s, e in union(m)); bn = sum(e - s for s, e in union(n)); fm, fn = bm / L[r], bn / L[r]
        if (fm >= 0.2 and fn >= 0.2) or (bm >= 1000 and bn >= 1000): truth[r] = 'mixed'
        elif fm >= 0.5 and fn < 0.2: truth[r] = 'mito'
        elif fn >= 0.5 and fm < 0.2: truth[r] = 'nuclear'
        else: truth[r] = 'unplaced'

with open(PREFIX + '.reads.tsv', 'w') as f:
    f.write('read\tlength\tgc\tdepth\tshare_of_windows_above_first_cut\tlevel\tgroup\tlow_gc\ttruth\n')
    for r in names:
        f.write('%s\t%d\t%.4f\t%.1f\t%.3f\t%d\t%s\t%d\t%s\n' % (r, L[r], GC[r], depth[r], share[r], level[r], gid.get(r, ''), GC[r] < GC_CUT, truth.get(r, '')))


def tab(sel):
    c = collections.Counter(truth.get(r, 'no reference') for r in sel)
    return dict(reads=len(sel), bases=int(sum(L[r] for r in sel)), by_truth=dict(c), bases_by_truth={k: int(sum(L[r] for r in sel if truth.get(r, 'no reference') == k)) for k in c})


def describe(sel):
    d = np.array([depth[r] for r in sel]) if sel else np.zeros(1)
    return dict(tab(sel), depth_quartiles=[float(v) for v in np.quantile(d, [.25, .5, .75])], gc_median=round(float(np.median([GC[r] for r in sel])), 4) if sel else None,
                low_gc_reads=sum(1 for r in sel if GC[r] < GC_CUT), longest_read=int(max((L[r] for r in sel), default=0)))


lowgc = {r for r in L if GC[r] < GC_CUT}; longr = {r for r in L if L[r] >= MIN_LEN}
S = dict(options=opt, reads=len(L), bases=int(sum(L.values())), reads_at_least_min_len=len(longr), overlap_rows_used=nrow,
         histogram_log2_depth_bin_0_25_bases=[int(v) for v in hist],
         level_peaks_depth=[round(2 ** p - 1, 1) for p in peaks_x], cuts_depth=[round(c, 1) for c in cuts], ordinary_level_is_peak_number=BASE,
         levels=[dict(level=lv, **describe({r for r in longr if level[r] == lv})) for lv in range(-BASE, nlev - BASE)],
         levels_short_reads=[dict(level=lv, **describe({r for r in set(L) - longr if level[r] == lv})) for lv in range(-BASE, nlev - BASE)],
         partly_high_reads=tab(partly),
         groups=[dict(level=lv, **describe(set(g))) for lv, g in groups[:15]], groups_total=len(groups),
         groups_by_level={str(lv): sum(1 for l2, g in groups if l2 == lv) for lv in range(1, nlev - BASE)},
         low_gc=tab(lowgc), low_gc_at_least_min_len=tab(lowgc & longr))
if truth:
    T = {k: {r for r in L if truth[r] == k} for k in ('mito', 'nuclear', 'mixed', 'unplaced')}
    S['truth'] = {k: dict(reads=len(v), bases=int(sum(L[r] for r in v))) for k, v in T.items()}
    def score(sel, name, universe):
        sel = sel & universe; tm = T['mito'] & universe
        tp = len(sel & tm); fn = len(tm - sel)
        return dict(rule=name, selected=len(sel), true_mito_found=tp, true_mito_missed=fn, nuclear_taken=len(sel & T['nuclear']), mixed_taken=len(sel & T['mixed']), unplaced_taken=len(sel & T['unplaced']),
                    share_of_true_mito_found=round(tp / max(1, tp + fn), 4), share_of_true_mito_bases_found=round(sum(L[r] for r in sel & tm) / max(1, sum(L[r] for r in tm)), 4),
                    nuclear_bases_taken=int(sum(L[r] for r in sel & T['nuclear'])), mito_bases_missed=int(sum(L[r] for r in tm - sel)))
    # the depth rule for "mitochondrial": the group of high-depth reads that holds most true-mito reads is NOT used to
    # pick it (that would be circular); instead every level and every large group is scored and listed
    rules = []
    for uni, tag in ((set(L), 'all reads'), (longr, 'reads >= %d bp' % MIN_LEN)):
        rules.append(dict(score(lowgc, 'GC < %.2f' % GC_CUT, uni), among=tag))
        for lv in range(1, nlev - BASE): rules.append(dict(score({r for r in L if level[r] == lv}, 'depth level %d' % lv, uni), among=tag))
        rules.append(dict(score({r for r in L if level[r] >= 1}, 'any high depth level', uni), among=tag))
        for i, (lv, g) in enumerate(groups[:4]): rules.append(dict(score(set(g), 'group %d (level %d)' % (i, lv), uni), among=tag))
    S['rules_against_truth'] = rules
json.dump(S, open(PREFIX + '.summary.json', 'w'), indent=1)
print(json.dumps(S, indent=1))
