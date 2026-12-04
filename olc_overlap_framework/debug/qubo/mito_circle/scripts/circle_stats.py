"""How the cleaned reads sit on a circular sequence, and how two circular sequences compare.  Numbers only.

    python circle_stats.py reads <reads to the DOUBLED target, PAF with cg> <target name> <target length (single)> [min_len=1000]
    python circle_stats.py compare <circle to the DOUBLED reference, PAF with cg (--eqx)> <reference name> <reference length (single)> <circle length>

reads:   share of reads that lie on the target in one piece (one alignment over >= 90 % of the read), depth along the
         target (positions folded onto one copy), and the places where many reads stop aligning although they go on
         (>= 10 reads within 50 bp with >= 300 bp of the read left over): on a correct circle there should be none.
compare: the aligned blocks in the order of the circle, identity inside them, and every place where one of the two
         has >= 100 bp that the other lacks (between blocks or inside a block).
"""
import sys, re, json, collections
mode = sys.argv[1]
cg = re.compile(r'(\d+)([=XIDM])')
if mode == 'reads':
    PAF, NAME, G = sys.argv[2], sys.argv[3], int(sys.argv[4]); MINL = int(dict(a.split('=') for a in sys.argv[5:]).get('min_len', 1000))
    best = {}; ql_of = {}
    for line in open(PAF):
        c = line.rstrip('\n').split('\t'); ql = int(c[1]); ql_of[c[0]] = ql
        if c[5] != NAME: continue
        ln = int(c[3]) - int(c[2])
        if c[0] not in best or ln > best[c[0]][0]: best[c[0]] = (ln, int(c[2]), int(c[3]), int(c[7]), int(c[8]), c[4], ql, int(c[9]), int(c[10]))
    reads = [r for r in ql_of if ql_of[r] >= MINL]
    full = sum(1 for r in reads if r in best and best[r][0] >= 0.9 * ql_of[r]); part = sum(1 for r in reads if r in best and best[r][0] >= 0.5 * ql_of[r])
    depth = [0] * (G // 100 + 1); stops = collections.Counter()
    for r in reads:
        if r not in best: continue
        ln, qs, qe, ts, te, sd, ql, nm, bl = best[r]
        for k in range(ts // 100, te // 100 + 1): depth[k % len(depth)] += 1
        left, right = (qs, ql - qe) if sd == '+' else (ql - qe, qs)                    # read bases left over before ts / after te
        if left >= 300: stops[(ts % G) // 50] += 1
        if right >= 300: stops[(te % G) // 50] += 1
    d = sorted(depth[:-1]); piles = sorted(((k * 50, n) for k, n in stops.items() if n >= 10), key=lambda x: -x[1])
    ident = sum(best[r][7] for r in reads if r in best) / max(1, sum(best[r][8] for r in reads if r in best))
    print(json.dumps(dict(reads=len(reads), on_target=sum(1 for r in reads if r in best), in_one_piece_90=full, share_in_one_piece_90=round(full / len(reads), 4),
                          at_least_half_50=part, depth_min=d[0], depth_q05=d[len(d) // 20], depth_median=d[len(d) // 2], depth_max=d[-1],
                          windows_without_reads=sum(1 for x in d if x == 0), identity_of_best_alignments=round(ident, 4),
                          places_where_10_or_more_reads_stop=len(piles), largest_such_places=piles[:8])))
else:
    PAF, NAME, G, CL = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    al = []
    for line in open(PAF):
        c = line.rstrip('\n').split('\t')
        if c[5] != NAME or int(c[3]) - int(c[2]) < 500: continue
        cig = [x for x in c[12:] if x.startswith('cg:Z:')][0][5:]
        al.append(dict(qs=int(c[2]), qe=int(c[3]), ts=int(c[7]), te=int(c[8]), sd=c[4], cig=cig, tp=[x for x in c[12:] if x.startswith('tp:')][0]))
    # keep a non-redundant chain along the circle: longest first, drop what is mostly covered already (the reference is doubled)
    al.sort(key=lambda a: -(a['qe'] - a['qs'])); keep = []
    for a in al:
        cov = sum(max(0, min(a['qe'], b['qe']) - max(a['qs'], b['qs'])) for b in keep)
        if cov < 0.5 * (a['qe'] - a['qs']): keep.append(a)
    keep.sort(key=lambda a: a['qs']); blocks = []; events = []; M = X = I = D = 0
    for a in keep:
        tp, qp = a['ts'], 0; m = x = 0
        for n, op in cg.findall(a['cig']):
            n = int(n)
            if op in '=M': m += n; tp += n; qp += n
            elif op == 'X': x += n; tp += n; qp += n
            elif op == 'I':
                if n >= 100: events.append(dict(kind='circle has extra', size=n, reference_at=(tp if a['sd'] == '+' else a['te'] - (tp - a['ts'])) % G, where='inside a block'))
                else: I += n
                qp += n
            else:
                if n >= 100: events.append(dict(kind='reference has extra', size=n, reference_at=(tp if a['sd'] == '+' else a['te'] - (tp - a['ts']) - n) % G, where='inside a block'))
                else: D += n
                tp += n
        M += m; X += x
        blocks.append(dict(circle_from=a['qs'], circle_to=a['qe'], reference_from=a['ts'] % G, reference_to=a['te'] % G, strand=a['sd'], matches=m, mismatches=x))
    for a, b in zip(keep, keep[1:] + keep[:1]):
        qgap = (b['qs'] - a['qe']) % CL
        if qgap > CL / 2: qgap -= CL
        if a['sd'] == b['sd']:
            rgap = ((b['ts'] - a['te']) if a['sd'] == '+' else (a['ts'] - b['te'])) % G
            if rgap > G / 2: rgap -= G
            if abs(qgap - rgap) >= 100: events.append(dict(kind='between blocks', circle_bases=qgap, reference_bases=rgap, circle_minus_reference=qgap - rgap,
                                                         reference_at=(a['te'] if a['sd'] == '+' else a['ts']) % G, where='between blocks'))
        else: events.append(dict(kind='strand changes between blocks', reference_at=a['te'] % G, where='between blocks'))
    covq = sum(b['circle_to'] - b['circle_from'] for b in blocks)
    print(json.dumps(dict(circle_length=CL, reference_length=G, blocks=blocks, circle_bases_in_blocks=covq, share_of_circle_in_blocks=round(covq / CL, 4),
                          identity_in_blocks=round(M / max(1, M + X + I + D), 4), matches=M, mismatches=X, short_insertion_bases=I, short_deletion_bases=D,
                          strands={s: sum(1 for b in blocks if b['strand'] == s) for s in '+-'},
                          differences_100bp_or_more=sorted(events, key=lambda e: e['reference_at'])), indent=1))
