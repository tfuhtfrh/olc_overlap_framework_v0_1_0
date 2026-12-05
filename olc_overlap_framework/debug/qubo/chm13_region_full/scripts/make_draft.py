"""Draft sequence of a linear layout: the reads of the path spliced at their base-level overlaps (no consensus).

    python make_draft.py <voted.json of solve_blocks.py> <aln.pkl> <reads .fa> <out .fa> [block=0] [more=-1]

Adapted from mito_circle/scripts/make_draft.py (branch claude/project-thread-trhif4) for a path with two free ends.
For every join u -> v of the path the base-level alignment of the overlap (align_edges.py) gives where the overlap
starts on u and on v.  The draft takes the first read from its start, every read from the point where the previous read
handed over to the point where its overlap with the next read starts, and the last read to its end.
It is one read deep everywhere, so it carries the errors of single reads; it is there to be compared with the reference.
block = index of the block in voted.json; more = index of an additional layout of that block (-1: the block's best path).
Writes one record ('draft') and <out .fa>.json with numbers only.
"""
import sys, json, pickle
import mappy
VOTED, ALN, FA, OUT = sys.argv[1:5]; opt = dict(a.split('=') for a in sys.argv[5:])
BLOCK = int(opt.get('block', 0)); MORE = int(opt.get('more', -1))
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
J = json.load(open(VOTED))
path = J['layouts'][BLOCK]['path'] if MORE < 0 else J['more_layouts'][BLOCK][MORE]['path']
need = {v[:-1] for v in path}
seqs = {n: s for n, s, _ in mappy.fastx_read(FA) if n in need}
rec = pickle.load(open(ALN, 'rb'))
ori = lambda v: seqs[v[:-1]] if v[-1] == '+' else mappy.revcomp(seqs[v[:-1]])


def overlap_starts(u, v):
    """(start of the overlap on oriented u, start of the overlap on oriented v)"""
    k = (u, v) if (u, v) in rec else (flip(v), flip(u)); r = rec[k]; a, b = k           # the record is for arc a -> b: q = a's read, t = b's read
    la, lb = len(seqs[a[:-1]]), len(seqs[b[:-1]])
    sa = r['qiv'][0] if a[-1] == '+' else la - r['qiv'][1]                             # overlap start on oriented a (its suffix)
    sb = r['tiv'][0] if b[-1] == '+' else lb - r['tiv'][1]                             # overlap start on oriented b (its prefix)
    if k == (u, v): return sa, sb
    ea = r['qiv'][1] if a[-1] == '+' else la - r['qiv'][0]; eb = r['tiv'][1] if b[-1] == '+' else lb - r['tiv'][0]
    return lb - eb, la - ea                                                            # mirrored record: u = flip(b), v = flip(a)


n = len(path); parts = []; segs = []; skipped = 0
starts = [overlap_starts(path[i], path[i + 1]) for i in range(n - 1)]
for i, v in enumerate(path):
    ent = 0 if i == 0 else starts[i - 1][1]
    ext = len(seqs[v[:-1]]) if i == n - 1 else starts[i][0]
    if ext <= ent: skipped += 1; segs.append(0); continue                              # this read adds nothing between its two neighbours
    parts.append(ori(v)[ent:ext]); segs.append(ext - ent)
seq = ''.join(parts)
with open(OUT, 'w') as f: f.write('>draft\n%s\n' % seq)
info = dict(reads=n, length=len(seq), reads_that_add_nothing=skipped, gc=round((seq.count('G') + seq.count('C')) / len(seq), 4),
            bases_taken_from_each_read=segs)
json.dump(info, open(OUT + '.json', 'w'), indent=1); print(json.dumps({k: v for k, v in info.items() if k != 'bases_taken_from_each_read'}))
