"""Step 3b: direct test, read by read: does the read align to its own reverse complement?  (mappy, preset ava-ont so that
all chains are kept; the trivial + strand self hit is ignored).  Run on the dual reads and on a random control sample."""
import sys, json, random, collections
sys.path.insert(0, '.')
from common import *
import mappy
seqs = load_reads(); M = load_graph(); main = main_component_reads(M)
J = json.load(open('out/s1_dual_pairs.json')); dual = set(J['dual_reads']); gc = json.load(open('out/s4_gc.json'))
def selfrc(s):
    a = mappy.Aligner(seq=s, preset='ava-ont')
    best = None
    for h in a.map(s):
        if h.strand != -1 or h.q_en - h.q_st < 500: continue
        lo, hi = min(h.q_st, h.r_st), max(h.q_en, h.r_en)
        gap = max(0, max(h.q_st, h.r_st) - min(h.q_en, h.r_en))
        rec = (hi - lo, lo, hi, gap, round(h.mlen / h.blen, 3))
        if best is None or rec > best: best = rec
    return best
random.seed(3)
ctrl = random.sample(sorted(main - dual), 600)
out = {}
for name, rs in (('dual', sorted(dual)), ('control', ctrl)):
    n = collections.Counter(); fr = []
    for r in rs:
        s = seqs[r]; b = selfrc(s); out[r] = b
        cls = 'AT' if gc[r] < 0.27 else 'other'
        n[cls + '_total'] += 1
        if b:
            n[cls + ('_foldback' if b[3] <= 300 else '_inverted_spacer')] += 1; fr.append(b[0] / len(s))
    fr.sort()
    print(name, dict(n), 'palindromic fraction of read (quartiles):', [round(fr[i * (len(fr) - 1) // 4], 2) for i in range(5)] if fr else [], flush=True)
json.dump(out, open('out/s3b_selfrc_direct.json', 'w'))
