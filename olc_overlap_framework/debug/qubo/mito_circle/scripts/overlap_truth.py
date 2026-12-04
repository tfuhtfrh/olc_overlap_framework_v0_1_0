"""How many read-to-read overlaps of a high-copy, A+T-rich element join two different places of it, by identity.

    python overlap_truth.py <read_cleaning_foldback dir> <all-vs-all PAF of the reads> <reads against the DOUBLED reference, PAF>
                            <mito contig> <its length> <out .json> [min_span=1000] [min_share=0.9]

The reference is used only to judge.  A read is "placed" when one alignment to the contig covers at least <min_share>
of it (reads across a difference between the strain and the reference fall out here, on purpose).  For an overlap of
two placed reads the middle of the overlap is carried to the reference through each read's placement; the overlap is
  true           same direction, the two reference points at most 1 kb apart (on the circle)
  nearby         same direction, 1 - 10 kb apart
  another place  same direction, more than 10 kb apart
  wrong strand   the overlap joins the reads in the direction the reference does not
Counted per identity class (identity = 1 - dv of minimap2, as everywhere in these notes), overlaps of at least <min_span>.
Output: numbers only.
"""
import sys, json, collections
LIB, AVA, RPAF, MITO, GLEN, OUT = sys.argv[1:7]; GLEN = int(GLEN)
sys.path.insert(0, LIB)
from common import read_paf                                     # noqa: E402
o = dict(min_span='1000', min_share='0.9'); o.update(a.split('=', 1) for a in sys.argv[7:])
MINS = int(o['min_span']); SHARE = float(o['min_share'])

hits = collections.defaultdict(list)
for line in open(RPAF):
    c = line.split('\t', 12)
    hits[c[0]].append((int(c[3]) - int(c[2]), c[5], int(c[1]), int(c[2]), int(c[3]), int(c[7]), int(c[8]), c[4]))
place = {}
for r, hs in hits.items():
    ln, ctg, ql, qs, qe, ts, te, sd = max(hs)
    if ctg == MITO and ln >= SHARE * ql: place[r] = (qs, ts, te, 1 if sd == '+' else -1)


def ref(r, x):
    qs, ts, te, d = place[r]
    return ts + (x - qs) if d == 1 else te - (x - qs)


EDGES = [0.86, 0.88, 0.90, 0.92, 0.94, 0.96]
LABEL = ['< 0.86'] + ['%.2f - %.2f' % (a, b) for a, b in zip(EDGES, EDGES[1:])] + ['>= 0.96']
T = [collections.Counter() for _ in LABEL]; rows = used = 0
for q, ql, qs, qe, sd, t, tl, ts, te, idn in read_paf(AVA):
    if q == t or min(qe - qs, te - ts) < MINS: continue
    rows += 1
    if q not in place or t not in place: continue
    used += 1; k = sum(1 for e in EDGES if idn >= e)
    same = place[q][3] * (1 if sd == '+' else -1) == place[t][3]
    if not same: T[k]['wrong strand'] += 1; continue
    d = (ref(q, (qs + qe) / 2) - ref(t, (ts + te) / 2)) % GLEN; d = min(d, GLEN - d)
    T[k]['true' if d <= 1000 else 'nearby' if d <= 10000 else 'another place'] += 1
table = []
for lab, c in zip(LABEL, T):
    n = sum(c.values())
    table.append(dict(identity=lab, overlaps=n, true=c['true'], nearby_1_to_10_kb=c['nearby'], another_place=c['another place'], wrong_strand=c['wrong strand'],
                      share_not_true=round(1 - c['true'] / n, 4) if n else None))
info = dict(options=o, reads_in_reference_file=len(hits), reads_placed=len(place), overlaps_at_least_min_span=rows, overlaps_between_placed_reads=used, by_identity=table)
json.dump(info, open(OUT, 'w'), indent=1); print(json.dumps(info, indent=1))
