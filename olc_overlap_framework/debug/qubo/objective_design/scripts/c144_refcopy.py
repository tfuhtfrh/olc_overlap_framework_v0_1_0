"""Diagnostic only: list all differences between the two outer repeat copies near the A junction, in right-copy reference coordinates."""
import sys, re, mappy as mp
C = sys.argv[1]
name, seq = next((n, s) for n, s, _ in mp.fastx_read(C + '/reference.fasta'))
lo, hi = 575000, 615000
a = mp.Aligner(seq=seq[lo:hi], preset='asm20')
q = mp.revcomp(seq[0:36000])
cg = re.compile(r'(\d+)([=XID])')
for h in a.map(q, cs=False, extra_flags=0x4000000):  # eqx
    print('hit', h.q_st, h.q_en, h.strand, h.r_st + lo, h.r_en + lo, 'NM', h.NM, 'mapq', h.mapq)
    tp = h.r_st + lo; out = []
    for n, op in cg.findall(h.cigar_str):
        n = int(n)
        if op == 'X': out += [(tp + i, 'X') for i in range(n)]
        elif op in 'ID': out.append((tp, op + str(n)))
        if op in '=XD': tp += n
    print('differences at ref >= 588000:', [(p, k) for p, k in out if p >= 588000])
