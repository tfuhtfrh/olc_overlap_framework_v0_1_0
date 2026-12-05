"""Rows of an all-vs-all PAF whose two reads are both in a read set and whose identity (1 - dv) is at least a minimum.

    python subset_paf.py <in .paf> <reads .fa (names are taken from it)> <out .paf> [min_identity=0]

Also prints a histogram of dv (steps of 0.0005, up to 0.03) for the kept-read rows with an overlap of >= 5 kb, before
the identity cut: the place to read off where the overlaps of one and the same sequence end.  `valley_dv` is the lower
edge of the emptiest bin between the peak of the histogram and dv = 0.01.
"""
import sys, json, collections
PAF, FA, OUT = sys.argv[1:4]; MINI = float(dict(a.split('=') for a in sys.argv[4:]).get('min_identity', 0))
names = {l[1:].strip().split()[0] for l in open(FA) if l[0] == '>'}
h = collections.Counter(); n = k = 0
with open(OUT, 'w') as g:
    for l in open(PAF):
        f = l.split('\t', 9)
        if f[0] not in names or f[5] not in names: continue
        n += 1; i = l.find('dv:f:'); dv = float(l[i + 5:].split('\t', 1)[0]) if i >= 0 else 1.0
        if min(int(f[3]) - int(f[2]), int(f[8]) - int(f[7])) >= 5000: h[min(60, int(dv * 2000 + 1e-9))] += 1
        if 1.0 - dv >= MINI: g.write(l); k += 1
peak = max(range(20), key=lambda b: h[b]); valley = min(range(peak, 20), key=lambda b: h[b])
print(json.dumps(dict(reads=len(names), rows_between_these_reads=n, rows_written=k, min_identity=MINI, peak_dv=peak / 2000, valley_dv=valley / 2000,
                      dv_histogram_overlaps_5kb_plus={'%.4f' % (b / 2000): h[b] for b in range(61)})))
