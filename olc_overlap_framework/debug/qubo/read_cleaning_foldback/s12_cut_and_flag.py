"""Step 12: cut-and-flag instead of delete.

    python -I s12_cut_and_flag.py <in.fa|-> <turn_support.json> <out.fa> <flags.tsv> [junctions.json]

For every read whose self-inverted structure is NOT supported by other reads (class artefact_cut in s11), fold-back kind:
cut at the place where the molecule switches strand, drop MARGIN bp on each side of it, keep the longer side under the
same read name.  The switch point is often not the centre of symmetry (s20): the read can be "piece + a stretch present
once + the piece reversed", with the switch at one end of the middle stretch.  So (CUT_MODE=junction, the default):
  reads_stop_here : inside the unpaired middle (+- 300 bp), the 200 bp window where most other reads stop aligning
                    while they go on themselves (>= 2 reads, from s11) - cut there;
  middle_dropped  : no such evidence - keep one arm only, the unpaired middle is dropped (found by comparing the read
                    with itself at base level, as in s20);
  centre          : the arms match right from the centre - cut at the centre.
CUT_MODE=centre in the environment gives the first version (always cut at the centre).  Nothing is deleted
silently: flags.tsv lists every touched read with the turn, the kept interval, and the evidence; reads whose structure
other reads share (real_supported / real_same_site) are kept whole and listed as such.
With a junctions file (from s13) reads are also split at chimeric junctions; both parts are kept, the second and later
parts are named <read>~2, <read>~3 ...   A part shorter than 500 bp is not written (listed in flags.tsv).
Input '-' means the original reads.
"""
import sys, json, os
sys.path.insert(0, '.')
from common import *
src, sup, out, flags = sys.argv[1:5]; junc = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
MARGIN = 150
MODE = os.environ.get('CUT_MODE', 'junction')
import edlib
W, STEP = 100, 50
def arm_start(s, c):
    """Distance from the centre at which the two arms start to match (3 of 4 consecutive 100 bp windows); None = never."""
    maxd = min(c, len(s) - c); on = []
    for b in range((maxd - W) // STEP + 1):
        d = b * STEP; tol = 300 + int(0.05 * d)
        t = s[max(0, c + d - tol):min(len(s), c + d + W + tol)]
        on.append(1 - edlib.align(rc(s[c - d - W:c - d]), t, mode='HW', task='distance')['editDistance'] / W >= 0.75)
    return next((b * STEP for b in range(len(on) - 3) if sum(on[b:b + 4]) >= 3), None)
def switch_point(f, s):
    """(left end, right start, rule, position) of the cut."""
    c = f['c']
    if MODE == 'centre': return max(0, c - MARGIN), min(len(s), c + MARGIN), 'centre', c
    d0 = arm_start(s, c); reach = (d0 if d0 is not None else (f['hi'] - f['lo']) // 2 - 200) + 300
    st = dict((int(k), v) for k, v in f.get('stops', [])); best = None
    for b in range(max(0, c - reach) // 50, (c + reach) // 50 + 1):
        n = sum(st.get(b + i, 0) for i in range(4)); pos = b * 50 + 100
        if n >= 2 and (best is None or n > best[0] or (n == best[0] and abs(pos - c) < abs(best[1] - c))): best = (n, pos)
    if best: return max(0, best[1] - MARGIN), min(len(s), best[1] + MARGIN), 'reads_stop_here', best[1]
    if d0 is not None and d0 > MARGIN - 50: return max(0, c - d0 - 50), min(len(s), c + d0 + 50), 'middle_dropped', c
    return max(0, c - MARGIN), min(len(s), c + MARGIN), 'centre', c
F = json.load(open(sup))['fold']
if src == '-': seqs = {r: s for r, s in load_reads().items() if len(s) >= 500}
else:
    seqs = {}
    for line in open(src):
        if line[0] == '>': name = line[1:].strip()
        else: seqs[name] = line.strip()
new = not os.path.exists(flags)
n = dict(cut=0, kept_real=0, split=0, parts_dropped=0, written=0, bases_in=0, bases_out=0)
with open(out, 'w') as f, open(flags, 'a') as g:
    if new: g.write('read\tlength\taction\tposition\tkept_from\tkept_to\tkind\tspan_support\treads_stopping_at_turn\tclass\tcut_rule\tcentre\n')
    for r, s in seqs.items():
        n['bases_in'] += len(s); pieces = [(0, len(s))]; b = F.get(r)
        if b and b['class'] != 'artefact_cut':
            g.write('%s\t%d\tkept_whole\t%d\t0\t%d\t%s\t%d\t%d\t%s\n' % (r, len(s), b['c'], len(s), b['kind'], b['span_support'], b['straight'], b['class'])); n['kept_real'] += 1
        elif b and b['kind'] == 'foldback':
            le, rs, rule, pos = switch_point(b, s); left, right = (0, le), (rs, len(s))
            keep = left if left[1] - left[0] >= right[1] - right[0] else right
            pieces = [keep]; n['cut'] += 1; n['rule_' + rule] = n.get('rule_' + rule, 0) + 1
            g.write('%s\t%d\tcut_at_turn\t%d\t%d\t%d\t%s\t%d\t%d\t%s\t%s\t%d\n' % (r, len(s), pos, keep[0], keep[1], b['kind'], b['span_support'], b['straight'], b['class'], rule, b['c']))
        if r in junc and len(pieces) == 1 and pieces[0] == (0, len(s)):
            cuts = sorted(junc[r]); pieces = []; a = 0
            for p in cuts: pieces.append((a, p - 100)); a = p + 100
            pieces.append((a, len(s))); n['split'] += 1
            g.write('%s\t%d\tsplit_at_junction\t%s\t0\t%d\tchimera\t\t\t\n' % (r, len(s), ','.join(map(str, cuts)), len(s)))
        k = 0
        for a, e in pieces:
            if e - a < 500: n['parts_dropped'] += 1; continue
            k += 1; name = r if k == 1 else '%s~%d' % (r, k)
            f.write('>%s\n%s\n' % (name, s[a:e])); n['written'] += 1; n['bases_out'] += e - a
print(n)
