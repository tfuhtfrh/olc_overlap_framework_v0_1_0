"""Step 2: all-vs-all overlaps were recomputed with  minimap2 -x ava-ont  (2.26, Ubuntu package) on the reads >= 500 bp.
This script checks how well that reproduces the overlaps stored on the collaborator's graph edges.

    python -I s2_check_paf.py <ava.paf>
"""
import sys, collections
sys.path.insert(0, '.')
from common import *
M = load_graph(); rows = paf_rows(M)
mine = collections.defaultdict(list)
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(sys.argv[1]):
    if q != t: mine[(q, t, sd)].append((qs, qe, ts, te, idn)); mine[(t, q, sd)].append((ts, te, qs, qe, idn))
print('collaborator PAF rows on graph edges:', len(rows), '| my ava rows (pair directions):', sum(len(v) for v in mine.values()) // 2)
hit = near = 0; did = []
for d in rows.values():
    c = mine.get((d['q'], d['t'], d['strand']), [])
    best = min(c, key=lambda x: abs(x[0] - d['qstart']) + abs(x[1] - d['qend']) + abs(x[2] - d['tstart']) + abs(x[3] - d['tend']), default=None)
    if best is None: continue
    hit += 1
    if max(abs(best[0] - d['qstart']), abs(best[1] - d['qend']), abs(best[2] - d['tstart']), abs(best[3] - d['tend'])) <= 100:
        near += 1; did.append(abs(best[4] - d['identity']))
did.sort()
print('same pair and strand found:', hit, '| all four coordinates within 100 bp:', near,
      '| identity difference median / 95%%: %.4f / %.4f' % (did[len(did) // 2], did[int(len(did) * .95)]))
