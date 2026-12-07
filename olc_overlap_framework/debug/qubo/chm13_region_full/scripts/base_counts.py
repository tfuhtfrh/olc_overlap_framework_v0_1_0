"""Base-by-base account of a draft against the reference, for every long alignment of a PAF.  Numbers only.

    python base_counts.py <draft against the reference, PAF with cg (minimap2 -x asm5 -c --eqx ref.fa draft.fa)> [min_aligned=1000000]

For each alignment of at least min_aligned draft bases: how many reference positions have the identical base in the draft,
how many carry another base, how many reference bases are absent from the draft and how many draft bases are absent from
the reference (both by size of the event), and the identity over all alignment columns with and without the largest
missing piece.
"""
import sys, re, json, collections
PAF = sys.argv[1]; MINA = int(dict(a.split('=') for a in sys.argv[2:]).get('min_aligned', 1000000))
cg = re.compile(r'(\d+)([=XID])'); out = []
classes = lambda d: {'1': d[1], '2-9': sum(v for k, v in d.items() if 2 <= k <= 9), '10-99': sum(v for k, v in d.items() if 10 <= k <= 99),
                     '100+': sorted(k for k in d for _ in range(d[k]) if k >= 100)}
for line in open(PAF):
    c = line.rstrip('\n').split('\t')
    if int(c[3]) - int(c[2]) < MINA: continue
    cig = [x for x in c[12:] if x.startswith('cg:Z:')][0][5:]
    m = x = 0; ins = collections.Counter(); dele = collections.Counter()
    for n, op in cg.findall(cig):
        n = int(n)
        if op == '=': m += n
        elif op == 'X': x += n
        elif op == 'I': ins[n] += 1
        else: dele[n] += 1
    ib = sum(k * v for k, v in ins.items()); db = sum(k * v for k, v in dele.items()); big = max(dele, default=0); span = int(c[8]) - int(c[7])
    out.append(dict(draft_from=int(c[2]), draft_to=int(c[3]), strand=c[4], reference_from=int(c[7]), reference_to=int(c[8]), mapq=int(c[11]),
                    reference_positions=span, identical=m, share_identical=round(m / span, 5), substituted=x,
                    reference_bases_absent_from_draft=db, absent_events_by_size=classes(dele),
                    draft_bases_absent_from_reference=ib, extra_events_by_size=classes(ins),
                    one_base_insertions_and_deletions=ins[1] + dele[1],
                    events_2_to_99=sum(v for d in (ins, dele) for k, v in d.items() if 2 <= k <= 99),
                    bases_in_events_2_to_99=sum(k * v for d in (ins, dele) for k, v in d.items() if 2 <= k <= 99),
                    identity_all_columns=round(m / (m + x + ib + db), 5), largest_missing_piece=big,
                    identity_without_largest_missing_piece=round(m / (m + x + ib + db - big), 5),
                    per_10kb=dict(substitutions=round(x / m * 1e4, 2), one_base=round((ins[1] + dele[1]) / m * 1e4, 2))))
out.sort(key=lambda r: r['draft_from']); print(json.dumps(out, indent=1))
