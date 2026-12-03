"""Structure of the palindrome in the reference of the CHM13 chr2 region (diagnostic, uses the reference only).
1. reverse complement of complex144 170-400 kb aligned to itself: arms, flanks and the part in the middle that does not
   match its own reverse complement (the spacer);  2. differences between the two arms, listed by distance to the spacer;
3. the longest reads.   usage: palindrome_ref.py reference.fa reads.fastq.gz"""
import sys, re
import mappy
OFF = 1065221          # complex144 position 0 in the coordinates of the region reference
ref = [s for n, s, _ in mappy.fastx_read(sys.argv[1])][0]
cg = re.compile(r'(\d+)([=XID])')
EQX, FOR_ONLY = 0x4000000, 0x100000
lo, hi = OFF + 170000, OFF + 400000; seg = ref[lo:hi]
for preset in ('asm5', 'asm20'):
    a = mappy.Aligner(seq=seg, preset=preset, best_n=10, extra_flags=EQX | FOR_ONLY)
    print('self reverse complement, preset', preset)
    for h in sorted(a.map(mappy.revcomp(seg)), key=lambda h: h.q_st):
        if h.q_en - h.q_st < 500: continue
        x = sum(int(n) for n, op in cg.findall(h.cigar_str) if op == 'X'); ind = sum(1 for n, op in cg.findall(h.cigar_str) if op in 'ID')
        print('  rc of %.1f-%.1f kb aligns to %.1f-%.1f kb: %d bp, substitutions %d, indels %d' % (
            (lo + len(seg) - h.q_en - OFF) / 1e3, (lo + len(seg) - h.q_st - OFF) / 1e3, (lo + h.r_st - OFF) / 1e3, (lo + h.r_en - OFF) / 1e3, h.q_en - h.q_st, x, ind))
L0, L1, R0, R1 = OFF + 187000, OFF + 282000, OFF + 289000, OFF + 385000
left = ref[L0:L1]; right_rc = mappy.revcomp(ref[R0:R1])
a = mappy.Aligner(seq=left, preset='asm5', best_n=1, extra_flags=EQX | FOR_ONLY)
for h in a.map(right_rc):
    if h.blen < 50000: continue
    tp = h.r_st; qp = h.q_st; diffs = []
    for n, op in cg.findall(h.cigar_str):
        n = int(n)
        if op == 'X': diffs += [((L0 + tp + i - OFF) / 1e3, (R1 - 1 - (qp + i) - OFF) / 1e3, 'sub') for i in range(n)]
        elif op in 'ID': diffs.append(((L0 + tp - OFF) / 1e3, (R1 - 1 - qp - OFF) / 1e3, 'indel%d' % n))
        if op in '=X': tp += n; qp += n
        elif op == 'I': qp += n
        else: tp += n
    print('arms: left %.1f-%.1f kb against the mirror of right %.1f-%.1f kb; differences %d' % (
        (L0 + h.r_st - OFF) / 1e3, (L0 + h.r_en - OFF) / 1e3, (R1 - h.q_en - OFF) / 1e3, (R1 - h.q_st - OFF) / 1e3, len(diffs)))
    print('differences with left-arm position 200-281 kb (left kb, right kb, type):')
    for d in diffs:
        if 200 < d[0] < 281.0: print('   %.2f  %.2f  %s' % d)
if len(sys.argv) > 2:
    ls = sorted(len(s) for n, s, _ in mappy.fastx_read(sys.argv[2]))
    print('reads %d, longest %s, median %d' % (len(ls), ls[-5:], ls[len(ls) // 2]))
