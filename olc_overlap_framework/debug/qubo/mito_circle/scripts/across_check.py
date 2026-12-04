"""Does "the reads across the cut point" (solve_circle.py) miss reads?  Judged on the finished circle.

    python across_check.py <mimo dir> <scored.json> <all-vs-all PAF of the reads> <summary of solve_circle.py for this graph>
                           <reads against the DOUBLED finished circle, PAF> <circle length> <out .json> [solve_circle options ...]

For every anchor that gave a tour, the cut point is carried to the finished circle through the anchor's own placement
there, and every other read of the block whose placement covers that point by at least 1,300 bp on each side is "truly
across".  Missed = truly across but not among the reads solve_circle.py took out (the options must be the ones the
summary was made with, e.g. across_idn=0.92 across_full=0 for the strict reading).  For every missed read the overlaps
it has with its anchor are listed (extent on the anchor, strand, identity): this is how the cause of a miss is read off.
The finished circle is the judge here, so this is a check after the fact, not a step of the method.  Numbers only.
"""
import sys, os, json, runpy, collections
MIMO, SCORED, AVA, SUMMARY, CIRC, GL, OUT = sys.argv[1:8]; GL = int(GL); extra = sys.argv[8:]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MIMO)
argv = sys.argv; sys.argv = ['solve_circle.py', MIMO, SCORED, 'voted', AVA, 'none', '-', '1', '-'] + extra
ns = runpy.run_path(os.path.join(HERE, 'solve_circle.py'), run_name='not_main'); sys.argv = argv
BLOCKS, cut_points, L = ns['BLOCKS'], ns['cut_points'], ns['L']

best = {}
for line in open(CIRC):
    c = line.split('\t', 12); ln = int(c[3]) - int(c[2])
    if c[0] not in best or ln > best[c[0]][0]: best[c[0]] = (ln, int(c[1]), int(c[2]), int(c[3]), int(c[7]), int(c[8]), c[4])


def pos(r, x):
    ln, ql, qs, qe, ts, te, sd = best[r]
    return (ts + (x - qs) if sd == '+' else te - (x - qs)) % GL


def covers(r, c, margin):
    ln, ql, qs, qe, ts, te, sd = best[r]
    st = ts - qs if sd == '+' else ts - (ql - qe); en = te + (ql - qe) if sd == '+' else te + qs
    return any(st + margin <= c + k * GL <= en - margin for k in (-1, 0, 1, 2))


C, reads, _ = BLOCKS[0]
per = json.load(open(SUMMARY))['per_block'][0]['per_anchor']
cand = sorted(reads, key=lambda x: -L[x + '+'])[:len(per)]
rows = []; want = {}
for s, anchor in zip(per, cand):
    assert s['anchor_length'] == int(L[anchor + '+'])
    if not s.get('feasible') or anchor not in best: continue
    K = [k for p, k in cut_points(anchor, set(reads)) if p == s['cut_point']]
    assert K, 'the options given here are not the ones the summary was made with'
    K = K[0]; c = pos(anchor, s['cut_point'])
    T = {r for r in reads if r != anchor and r in best and covers(r, c, 1300)}
    row = dict(anchor_length=s['anchor_length'], cut_point=s['cut_point'], taken_out=len(K), truly_across=len(T), missed=len(T - K),
               reads_in_tour=s['reads_in_tour'], length=s['length'], turns_by_reference=(s.get('against_reference') or {}).get('turns_by_reference'), overlaps_of_missed_reads=[])
    for r in T - K: want[(anchor, r)] = row
    rows.append(row)
for line in open(AVA):
    c = line.split('\t', 12); q, t = c[0], c[5]
    for a, r, s_, e_ in ((q, t, int(c[2]), int(c[3])), (t, q, int(c[7]), int(c[8]))):
        if (a, r) in want:
            dv = [x for x in c[12].split('\t') if x.startswith('dv:f:')]
            want[(a, r)]['overlaps_of_missed_reads'].append(dict(on_anchor_from=s_, on_anchor_to=e_, strand=c[4], identity=round(1.0 - float(dv[0][5:]), 4) if dv else None))
multi = [r for r in rows if r['turns_by_reference'] not in (None, 1.0)]
info = dict(options=extra, anchors_with_a_tour=len(rows), anchors_with_missed_reads=sum(1 for r in rows if r['missed']),
            missed_reads_by_anchor=dict(sorted(collections.Counter(r['missed'] for r in rows).items())),
            tours_of_more_than_one_turn=len(multi), of_these_with_missed_reads=sum(1 for r in multi if r['missed']),
            anchors_with_missed_reads_and_one_turn=sum(1 for r in rows if r['missed'] and r['turns_by_reference'] == 1.0),
            per_anchor_with_missed_reads=[r for r in rows if r['missed']])
json.dump(info, open(OUT, 'w'), indent=1); print(json.dumps({k: v for k, v in info.items() if k != 'per_anchor_with_missed_reads'}))
