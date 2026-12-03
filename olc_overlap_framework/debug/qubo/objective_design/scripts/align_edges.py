"""Base-level alignment for every bidirected edge of a read overlap graph (mappy, map-hifi, eqx).
For arc u->v (suffix of oriented u overlaps prefix of oriented v) align the two forward read sequences and keep the hit with the
expected strand that touches the expected ends.  Output: one record per bidirected edge with difference sites in forward
coordinates of both reads (substitutions and indels >= 2 bp; 1-bp indels only counted)."""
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
tasks = {}
for (u, v), span in canon.items(): tasks.setdefault(v[:-1], []).append((u, v, span))
cg = re.compile(r'(\d+)([=XID])')
SLOP = 1500
def work(item):
    t, lst = item; a = mappy.Aligner(seq=seqs[t], preset=PRESET, best_n=20, extra_flags=0x4000000)
    tl = len(seqs[t]); res = []
    for u, v, span in lst:
        q = u[:-1]; ql = len(seqs[q]); want = 1 if u[-1] == v[-1] else -1
        best = None
        for h in a.map(seqs[q]):
            if h.strand != want: continue
            # oriented v prefix: target start if v is '+', target end if v is '-'
            okt = (h.r_st <= SLOP) if v[-1] == '+' else (tl - h.r_en <= SLOP)
            # oriented u suffix: query end if u is '+', query start if u is '-'
            okq = (ql - h.q_en <= SLOP) if u[-1] == '+' else (h.q_st <= SLOP)
            if okt and okq and (best is None or h.blen > best.blen): best = h
        if best is None: res.append((u, v, None)); continue
        h = best; tp, qo = h.r_st, 0; sites = []; n1 = 0
        for n, op in cg.findall(h.cigar_str):
            n = int(n); qp = (h.q_st + qo) if h.strand == 1 else (h.q_en - 1 - qo)
            if op == 'X':
                for i in range(n): sites.append(((qp + i) if h.strand == 1 else (qp - i), tp + i, 'X'))
            elif op in 'ID':
                if n >= 2: sites.append((qp, tp, 'L'))
                else: n1 += 1
            if op in '=X': tp += n; qo += n
            elif op == 'I': qo += n
            else: tp += n
        res.append((u, v, dict(q=q, t=t, strand=h.strand, qiv=(h.q_st, h.q_en), tiv=(h.r_st, h.r_en), M=h.mlen, blen=h.blen, sites=sites, n1=n1, span=span)))
    return res
if __name__ == '__main__':
    t0 = time.time(); items = sorted(tasks.items(), key=lambda kv: -len(kv[1])); out_d = {}; miss = 0
    with mp.Pool(NPROC) as pool:
        for i, res in enumerate(pool.imap_unordered(work, items, chunksize=8)):
            for u, v, r in res:
                if r is None: miss += 1
                else: out_d[(u, v)] = r
            if i % 500 == 0: print('targets %d/%d edges %d missing %d  %.0fs' % (i, len(items), len(out_d), miss, time.time() - t0), flush=True)
    print('done: edges %d aligned, %d without a hit at the expected ends, %.0fs' % (len(out_d), miss, time.time() - t0), flush=True)
    pickle.dump(out_d, open(out, 'wb'))
