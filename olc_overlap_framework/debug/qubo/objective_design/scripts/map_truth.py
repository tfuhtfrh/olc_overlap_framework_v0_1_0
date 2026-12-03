"""Map the reads of a graph to a reference (mappy) and write the best hit per read as PAF-like lines (diagnostic truth)."""
import sys, json, multiprocessing as mp, mappy
gj, reads, ref, out, preset = sys.argv[1:6]; NPROC = int(sys.argv[6]) if len(sys.argv) > 6 else 4
need = {v[:-1] for v in json.load(open(gj))['nodes']}
seqs = [(n, s) for n, s, _ in mappy.fastx_read(reads) if n in need]
al = mappy.Aligner(ref, preset=preset)
def work(item):
    n, s = item; hs = list(al.map(s))
    if not hs: return None
    h = max(hs, key=lambda h: h.q_en - h.q_st)
    return '\t'.join(map(str, (n, len(s), h.q_st, h.q_en, '+' if h.strand == 1 else '-', h.ctg, h.ctg_len, h.r_st, h.r_en, h.mlen, h.blen, h.mapq)))
if __name__ == '__main__':
    with mp.Pool(NPROC) as pool, open(out, 'w') as f:
        k = 0
        for r in pool.imap_unordered(work, seqs, chunksize=200):
            if r: f.write(r + '\n'); k += 1
    print('mapped %d of %d reads' % (k, len(seqs)))
