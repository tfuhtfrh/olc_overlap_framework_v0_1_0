import sys, os, json, re, pickle
import mappy
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
gj, alnp, resj, FQ, REF = sys.argv[1:6]
R = pickle.load(open(alnp, 'rb')); res = json.load(open(resj)); OFF = 1065221
need = {v[:-1] for t in res for key in ('path', 'ref_path') for v in res[t].get(key, [])}
seqs = {n: s for n, s, _ in mappy.fastx_read(FQ) if n in need}
ref = [s for n, s, _ in mappy.fastx_read(REF)][0]
cg = re.compile(r'(\d+)([=XID])')
def oriented(v): return seqs[v[:-1]] if v[-1] == '+' else mappy.revcomp(seqs[v[:-1]])
def spell(P):
    s = [oriented(P[0])]; bounds = [0]
    for u, v in zip(P, P[1:]):
        k = min((u, v), (flip(v), flip(u))); r = R[k]; iv = r['tiv'] if r['t'] == v[:-1] else r['qiv']; lv = len(seqs[v[:-1]])
        ev = iv[1] if v[-1] == '+' else lv - iv[0]
        bounds.append(sum(len(x) for x in s)); s.append(oriented(v)[ev:])
    return ''.join(s), bounds
lo, hi = OFF + 170000, OFF + 400000
a = mappy.Aligner(seq=ref[lo:hi], preset='asm5', best_n=5, extra_flags=0x4000000 | 0x100000)
def best(c):
    hs = [h for h in a.map(c) if h.strand == 1]
    return sorted(hs, key=lambda h: -(h.q_en - h.q_st))
def describe(c, label):
    for h in best(c)[:3]:
        if h.q_en - h.q_st < 3000: continue
        qp = h.q_st; bins = {}; x = i1 = 0; i2 = []
        for n, op in cg.findall(h.cigar_str):
            n = int(n)
            if op == 'X': bins[qp // 10000] = bins.get(qp // 10000, 0) + n; x += n
            elif op in 'ID':
                if n >= 2: bins[qp // 10000] = bins.get(qp // 10000, 0) + 1; i2.append(n)
                else: i1 += 1
            if op in '=XI': qp += n
        print('    %s: contig %d-%d of %d on complex144 %.1f-%.1f kb: substitutions %d, 1-bp indels %d, longer indels %d (%d bp)' % (label, h.q_st, h.q_en, len(c), (lo + h.r_st - OFF) / 1e3, (lo + h.r_en - OFF) / 1e3, x, i1, len(i2), sum(i2)))
        print('      substitutions + longer indels per 10 kb of contig:', ' '.join('%d:%d' % (b, n) for b, n in sorted(bins.items())))
for tag in res:
    for key in ('ref_path', 'path'):
        if key not in res[tag]: continue
        c, b = spell(res[tag][key]); print('%s %s: %d reads, %d bp' % (tag, key, len(res[tag][key]), len(c)))
        describe(c, 'as spelled'); describe(mappy.revcomp(c), 'reverse complement')
