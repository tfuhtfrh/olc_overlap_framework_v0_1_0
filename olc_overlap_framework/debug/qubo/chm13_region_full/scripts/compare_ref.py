"""How a draft sequence compares with the reference.  Numbers only.

    python compare_ref.py <draft against the reference, PAF with cg (minimap2 -x asm5 -c --eqx ref.fa draft.fa)> <reference length> [min_block=5000]

Keeps a non-redundant set of alignment blocks along the draft (longest first; a block mostly covered by kept ones is
dropped), then reports, in the order of the draft: each block (draft interval, reference interval, strand, identity,
differences), and what happens between consecutive blocks: "continues" (same strand, the reference goes on where the draft
goes on, within 1 kb), "reversal" (the strand changes), "jump" (same strand, the reference position jumps).
Also: how much of the reference the blocks cover, and identity counted without 1-base insertions/deletions (the
typical error of a single HiFi read) next to the plain one.
"""
import sys, re, json
PAF, G = sys.argv[1], int(sys.argv[2]); MINB = int(dict(a.split('=') for a in sys.argv[3:]).get('min_block', 5000))
cg = re.compile(r'(\d+)([=XIDM])')
al = []; qlen = 0
for line in open(PAF):
    c = line.rstrip('\n').split('\t'); qlen = int(c[1])
    if int(c[3]) - int(c[2]) < MINB: continue
    cig = [x for x in c[12:] if x.startswith('cg:Z:')][0][5:]
    al.append(dict(qs=int(c[2]), qe=int(c[3]), ts=int(c[7]), te=int(c[8]), sd=c[4], cig=cig, mapq=int(c[11])))
al.sort(key=lambda a: -(a['qe'] - a['qs'])); keep = []
for a in al:
    cov = sum(max(0, min(a['qe'], b['qe']) - max(a['qs'], b['qs'])) for b in keep)
    if cov < 0.5 * (a['qe'] - a['qs']): keep.append(a)
keep.sort(key=lambda a: a['qs']); blocks = []; tot = dict(match=0, mismatch=0, indel1=0, indel_longer_events=0, indel_longer_bases=0); big = []
for a in keep:
    m = x = i1 = il = ilb = 0; tp = a['ts']
    for n, op in cg.findall(a['cig']):
        n = int(n)
        if op in '=M': m += n; tp += n
        elif op == 'X': x += n; tp += n
        else:
            if n == 1: i1 += 1
            else:
                il += 1; ilb += n
                if n >= 100: big.append(dict(kind='draft has extra' if op == 'I' else 'reference has extra', size=n, reference_at=tp))
            if op == 'D': tp += n
    for k, v in (('match', m), ('mismatch', x), ('indel1', i1), ('indel_longer_events', il), ('indel_longer_bases', ilb)): tot[k] += v
    blocks.append(dict(draft_from=a['qs'], draft_to=a['qe'], reference_from=a['ts'], reference_to=a['te'], strand=a['sd'], mapq=a['mapq'],
                       matches=m, mismatches=x, one_base_indels=i1, longer_indels=il, identity=round(m / max(1, m + x + i1 + ilb), 5)))
joins = []
for a, b in zip(keep, keep[1:]):
    qgap = b['qs'] - a['qe']
    if a['sd'] != b['sd']: kind = 'reversal'; rgap = None
    else:
        rgap = (b['ts'] - a['te']) if a['sd'] == '+' else (a['ts'] - b['te'])
        kind = 'continues' if abs(rgap - qgap) <= 1000 else 'jump'
    joins.append(dict(kind=kind, draft_at=a['qe'], draft_gap=qgap, reference_gap=rgap,
                      reference_leaves_at=a['te'] if a['sd'] == '+' else a['ts'], reference_enters_at=b['ts'] if b['sd'] == '+' else b['te']))
iv = sorted((b['reference_from'], b['reference_to']) for b in blocks); cov = 0; end = 0
for s, e in iv:
    if e > end: cov += e - max(s, end); end = e
covq = sum(b['draft_to'] - b['draft_from'] for b in blocks)
print(json.dumps(dict(draft_length=qlen, reference_length=G, blocks=len(blocks), draft_bases_in_blocks=covq, share_of_draft_in_blocks=round(covq / max(1, qlen), 4),
                      reference_covered=cov, share_of_reference_covered=round(cov / G, 4),
                      joins={k: sum(1 for j in joins if j['kind'] == k) for k in ('continues', 'reversal', 'jump')},
                      totals=tot, identity_plain=round(tot['match'] / max(1, tot['match'] + tot['mismatch'] + tot['indel1'] + tot['indel_longer_bases']), 5),
                      identity_without_one_base_indels=round(tot['match'] / max(1, tot['match'] + tot['mismatch'] + tot['indel_longer_bases']), 5),
                      block_list=blocks, between_blocks=joins, differences_100bp_or_more_inside_blocks=big), indent=1))
