"""Draft sequence of the circular layout: the reads of the tour spliced at their base-level overlaps (no consensus).

    python make_draft.py <objective_design/scripts dir> <voted.json of solve_circle.py> <aln.pkl> <reads .fa> <out .fa> [block=0]

For every join u -> v of the tour the base-level alignment of the overlap (align_edges.py) gives where the overlap
starts on u and on v.  The draft takes each read from the point where the previous read handed over to the point where
its overlap with the next read starts.  It is one read deep everywhere, so it carries the errors of single reads; it is
there to measure the length of the circle and to be polished and compared (check_circle.sh).
Writes the sequence (one record, 'circle_draft') and <out .fa>.json with numbers only.
"""
import sys, json, pickle
sys.path.insert(0, sys.argv[1])
import mappy                                                     # noqa: E402
VOTED, ALN, FA, OUT = sys.argv[2:6]; BLOCK = int(dict(a.split('=') for a in sys.argv[6:]).get('block', 0))
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
tour = [l for l in json.load(open(VOTED))['layouts'] if l['block'] == BLOCK][0]['tour']
need = {v[:-1] for v in tour}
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
    # mirrored record: u = flip(b), v = flip(a); positions count from the other end
    return lb - eb, la - ea


n = len(tour); parts = []; entry = None; segs = []
starts = [overlap_starts(tour[i], tour[(i + 1) % n]) for i in range(n)]
for i in range(n):
    v = tour[i]; ent = starts[i - 1][1]; ext = starts[i][0]
    assert ext > ent, 'a read of the tour ends before it begins: join %d' % i
    parts.append(ori(v)[ent:ext]); segs.append(ext - ent)
seq = ''.join(parts)
with open(OUT, 'w') as f: f.write('>circle_draft\n%s\n' % seq)
gc = (seq.count('G') + seq.count('C')) / len(seq)
info = dict(reads=n, length=len(seq), gc=round(gc, 4), bases_taken_from_each_read=segs, read_lengths=[len(seqs[v[:-1]]) for v in tour])
json.dump(info, open(OUT + '.json', 'w'), indent=1); print(json.dumps(info))
