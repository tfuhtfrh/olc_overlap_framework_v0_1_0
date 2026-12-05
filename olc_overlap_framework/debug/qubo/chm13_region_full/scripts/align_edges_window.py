"""Base-level alignment for every bidirected edge of a read overlap graph: align_edges.py of the objective-design notes
(branch claude/project-thread-s79cqs, objective_design/scripts/) with one change in WHERE the alignment is looked for.

    python align_edges_window.py <graph.json> <reads .fa/.fq> <out aln.pkl> [processes=4] [preset=map-hifi]

For arc u->v (suffix of oriented u overlaps prefix of oriented v) the original aligns the two whole reads and keeps the
LONGEST hit with the expected strand that touches the expected ends.  In a tandem repeat that is the wrong one: besides
the true overlap (say 6 kb, identical) the aligner reports longer, shifted alignments through the diverged repeat units,
and they also touch both ends; with many such alignments the true one may not even be among those reported.
Here only the part of each read where the overlap lies is aligned: the last (span + 3 kb) bases of oriented u against
the first (span + 3 kb) bases of oriented v, where `span` is the length of the overlap that made the arc (stored with
the arc by the graph builder).  Among the hits with the expected strand that touch the expected ends, the one whose
length is closest to `span` is kept.  The records (coordinates on the whole reads, difference sites) and the output
format are those of the original, so score.py and everything after it run unchanged.
"""
import sys, json, re, pickle, time, multiprocessing as mp
import mappy
graph_json, fastq, out = sys.argv[1], sys.argv[2], sys.argv[3]
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 4
PRESET = sys.argv[5] if len(sys.argv) > 5 else 'map-hifi'
g = json.load(open(graph_json)); nodes = g['nodes']
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
need = {v[:-1] for v in nodes}
seqs = {name: seq for name, seq, _ in mappy.fastx_read(fastq) if name in need}
canon = {}
for a in g['arcs']:
    u, v = a[0], a[1]; m = (flip(v), flip(u))
    k = min((u, v), m)
    if k not in canon: canon[k] = a[2]
tasks = sorted(canon.items())
cg = re.compile(r'(\d+)([=XID])')
SLOP = 1500; MARGIN = 3000


def work(chunk):
    res = []
    for (u, v), span in chunk:
        q, t = u[:-1], v[:-1]; ql, tl = len(seqs[q]), len(seqs[t]); W = span + MARGIN
        q0, q1 = (max(0, ql - W), ql) if u[-1] == '+' else (0, min(ql, W))           # where oriented u's suffix lies on the forward read
        t0, t1 = (0, min(tl, W)) if v[-1] == '+' else (max(0, tl - W), tl)           # where oriented v's prefix lies on the forward read
        a = mappy.Aligner(seq=seqs[t][t0:t1], preset=PRESET, best_n=20, extra_flags=0x4000000)
        want = 1 if u[-1] == v[-1] else -1; best = None
        for h in a.map(seqs[q][q0:q1]):
            if h.strand != want: continue
            q_st, q_en, r_st, r_en = h.q_st + q0, h.q_en + q0, h.r_st + t0, h.r_en + t0
            okt = (r_st <= SLOP) if v[-1] == '+' else (tl - r_en <= SLOP)
            okq = (ql - q_en <= SLOP) if u[-1] == '+' else (q_st <= SLOP)
            d = abs(max(q_en - q_st, r_en - r_st) - span)
            if okt and okq and (best is None or d < best[0]): best = (d, h, q_st, q_en, r_st, r_en)
        if best is None: res.append((u, v, None)); continue
        _, h, q_st, q_en, r_st, r_en = best; tp, qo = r_st, 0; sites = []; n1 = 0
        for n, op in cg.findall(h.cigar_str):
            n = int(n); qp = (q_st + qo) if h.strand == 1 else (q_en - 1 - qo)
            if op == 'X':
                for i in range(n): sites.append(((qp + i) if h.strand == 1 else (qp - i), tp + i, 'X'))
            elif op in 'ID':
                if n >= 2: sites.append((qp, tp, 'L'))
                else: n1 += 1
            if op in '=X': tp += n; qo += n
            elif op == 'I': qo += n
            else: tp += n
        res.append((u, v, dict(q=q, t=t, strand=h.strand, qiv=(q_st, q_en), tiv=(r_st, r_en), M=h.mlen, blen=h.blen, sites=sites, n1=n1, span=span)))
    return res


if __name__ == '__main__':
    t0_ = time.time(); out_d = {}; miss = 0
    chunks = [tasks[i:i + 50] for i in range(0, len(tasks), 50)]
    with mp.Pool(NPROC) as pool:
        for res in pool.imap_unordered(work, chunks):
            for u, v, r in res:
                if r is None: miss += 1
                else: out_d[(u, v)] = r
    print('done: edges %d aligned, %d without a hit at the expected ends, %.0fs' % (len(out_d), miss, time.time() - t0_), flush=True)
    pickle.dump(out_d, open(out, 'wb'))
