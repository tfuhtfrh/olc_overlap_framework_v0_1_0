"""Step 7a: cut every fold-back read at its turning point and keep the longer side (minus MARGIN bp next to the turn).

    python -I s7a_split_reads.py <out.fa> [margin=150]

Read names are unchanged.  Reads shorter than 500 bp after cutting are dropped.
"""
import sys, json
sys.path.insert(0, '.')
from common import *
out = sys.argv[1]; MARGIN = int(sys.argv[2]) if len(sys.argv) > 2 else 150
F = json.load(open('out/s5_foldback.json'))['fold']; seqs = load_reads()
n = cut = kept_bp = lost_bp = dropped = 0; table = {}
with open(out, 'w') as f:
    for r, s in seqs.items():
        if len(s) < 500: continue
        b = F.get(r)
        if b and b['kind'] == 'foldback':
            c = b['c']; left, right = s[:max(0, c - MARGIN)], s[c + MARGIN:]
            t = left if len(left) >= len(right) else right
            cut += 1; lost_bp += len(s) - len(t)
            table[r] = [len(s), c, 'left' if t is left else 'right', len(t)]
            if len(t) < 500: dropped += 1; continue
            s = t
        f.write('>%s\n%s\n' % (r, s)); n += 1; kept_bp += len(s)
json.dump(table, open('out/s7a_split_table.json', 'w'))
print('reads written %d (%d bp); fold-back reads cut %d, of which %d fell below 500 bp and were dropped; bases removed by cutting %d' % (n, kept_bp, cut, dropped, lost_bp))
