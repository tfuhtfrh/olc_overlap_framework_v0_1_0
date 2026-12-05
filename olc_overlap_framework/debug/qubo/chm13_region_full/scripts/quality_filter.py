"""Keep the HiFi reads whose own quality values promise at most <max_err> errors per base.

    python quality_filter.py <reads .fastq.gz> <out .fa> <out .json> [max_err=0.001]

A HiFi read comes with a quality value per base (Q = -10 log10 of the error probability).  The expected error rate of
a read is the mean of these probabilities; 0.001 is "Q30 on average".  Nothing but the read's own quality values is
used.  Writes the kept reads (one line per sequence) and numbers only to the .json.
"""
import sys, gzip, json
import numpy as np
FQ, OUT, OUTJ = sys.argv[1:4]; MAXE = float(dict(a.split('=') for a in sys.argv[4:]).get('max_err', 0.001))
P = 10 ** (-(np.arange(256) - 33) / 10.0)
errs = []; kept = 0; bases = 0; bases_kept = 0
with gzip.open(FQ, 'rt') as f, open(OUT, 'w') as g:
    while True:
        h = f.readline()
        if not h: break
        s = f.readline().strip(); f.readline(); q = f.readline().rstrip('\n')
        e = float(P[np.frombuffer(q.encode(), dtype=np.uint8)].mean()); errs.append(e); bases += len(s)
        if e <= MAXE: g.write('>%s\n%s\n' % (h[1:].split()[0], s)); kept += 1; bases_kept += len(s)
e = np.array(errs)
info = dict(max_err=MAXE, reads=len(e), bases=bases, kept=kept, bases_kept=bases_kept,
            expected_error_quantiles={str(q): float(np.quantile(e, q)) for q in (.05, .25, .5, .75, .9, .95, .99)},
            reads_above={str(t): int((e > t).sum()) for t in (0.001, 0.002, 0.003, 0.005, 0.01)})
json.dump(info, open(OUTJ, 'w'), indent=1); print(json.dumps(info))
