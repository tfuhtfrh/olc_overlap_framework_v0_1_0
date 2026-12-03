"""Step 12: cut-and-flag instead of delete.

    python -I s12_cut_and_flag.py <in.fa|-> <turn_support.json> <out.fa> <flags.tsv> [junctions.json]

For every read whose self-inverted structure is NOT supported by other reads (class artefact_cut in s11), fold-back kind:
cut at the turn, drop MARGIN bp on each side of it, keep the longer side under the same read name.  Nothing is deleted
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
    if new: g.write('read\tlength\taction\tposition\tkept_from\tkept_to\tkind\tspan_support\treads_stopping_at_turn\tclass\n')
    for r, s in seqs.items():
        n['bases_in'] += len(s); pieces = [(0, len(s))]; b = F.get(r)
        if b and b['class'] != 'artefact_cut':
            g.write('%s\t%d\tkept_whole\t%d\t0\t%d\t%s\t%d\t%d\t%s\n' % (r, len(s), b['c'], len(s), b['kind'], b['span_support'], b['straight'], b['class'])); n['kept_real'] += 1
        elif b and b['kind'] == 'foldback':
            c = b['c']; left, right = (0, max(0, c - MARGIN)), (min(len(s), c + MARGIN), len(s))
            keep = left if left[1] - left[0] >= right[1] - right[0] else right
            pieces = [keep]; n['cut'] += 1
            g.write('%s\t%d\tcut_at_turn\t%d\t%d\t%d\t%s\t%d\t%d\t%s\n' % (r, len(s), c, keep[0], keep[1], b['kind'], b['span_support'], b['straight'], b['class']))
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
