"""Step 18: what the "real" inverted structures look like - arm length and spacer, read by read.

    python -I s18_site_shapes.py

minimap2 joins the two arms of an inverted repeat across the spacer into one alignment, so s11 only knows the whole
extent.  Here each read is compared with itself directly: a 100 bp window at distance d left of the centre should reappear,
reverse-complemented, at distance d right of the centre (base-level alignment with edlib).  Along d this gives: no matches (spacer), matches (arm), no
matches (ordinary sequence outside the structure).  For comparison the same is done for 300 artefact fold-backs.
"""
import sys, json, collections, random
sys.path.insert(0, '.')
from common import *
T = json.load(open('out/s11_turn_support.json')); F, site = T['fold'], T['site']
gc = json.load(open('out/s4_gc.json')); seqs = load_reads()
import edlib
W, STEP, THR = 100, 50, 0.75
def refine_centre(s, c):
    """The centre from minimap2's chain ends can be off by tens of bp, which would look like a spacer.  Re-estimate it:
    windows on the left are searched in a wide region on the right; each good match gives one estimate; take the median."""
    est = []
    for d in range(0, min(c, len(s) - c, 8000) - W, 150):
        a = c - d - W; lo = max(0, c + d - 600); t = s[lo:min(len(s), c + d + W + 600)]
        r = edlib.align(rc(s[a:a + W]), t, mode='HW', task='locations')
        if 1 - r['editDistance'] / W >= 0.8 and len(r['locations']) == 1: est.append((a + lo + r['locations'][0][1] + 1) / 2.0)
    return int(round(sorted(est)[len(est) // 2])) if len(est) >= 3 else c
def shape(s, c, at_rich):
    """Slide a 100 bp window away from the centre on the left; its reverse complement is searched (base-level, edlib)
    in the mirror place on the right.  Identity >= 0.75 = this window is part of an arm (unrelated sequence gives ~0.6)."""
    c = refine_centre(s, c)
    maxd = min(c, len(s) - c); nb = (maxd - W) // STEP + 1
    if nb < 4: return None
    on = []
    for b in range(nb):
        d = b * STEP; q = rc(s[c - d - W:c - d]); tol = 30 + int(0.03 * d)
        t = s[max(0, c + d - tol):min(len(s), c + d + W + tol)]
        on.append(1 - edlib.align(q, t, mode='HW', task='distance')['editDistance'] / W >= THR)
    best = None; b = 0
    while b < nb:                                  # longest run of matching windows, one silent window allowed inside
        if on[b]:
            e = b
            while e + 1 < nb and (on[e + 1] or (e + 2 < nb and on[e + 2])): e += 1
            if best is None or e - b > best[1] - best[0]: best = (b, e)
            b = e + 1
        else: b += 1
    if best is None: return None
    st, en = best[0] * STEP, best[1] * STEP + W
    return dict(spacer=2 * st, arm=en - st, left_flank=c - en, right_flank=len(s) - c - en, reaches_end=(best[1] >= nb - 2))
groups = collections.defaultdict(list)
for r, root in site.items(): groups[root].append(r)
med = lambda xs: sorted(xs)[len(xs) // 2]
print('REAL structures, one line per site (medians over the reads of the site; lengths in bp)')
print('%5s %-9s %8s %8s %10s %12s %14s %s' % ('reads', 'GC group', 'arm', 'spacer', 'whole', 'read length', 'shorter flank', 'reads where the arm runs to the read end'))
rows = []
for root, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    sh = [(r, shape(seqs[r], F[r]['c'], gc[r] < 0.27)) for r in rs]; sh = [(r, x) for r, x in sh if x]
    if not sh: continue
    arm = med([x['arm'] for r, x in sh]); sp = med([x['spacer'] for r, x in sh])
    rows.append(dict(reads=len(rs), at_rich=gc[rs[0]] < 0.27, arm=arm, spacer=sp))
    print('%5d %-9s %8d %8d %10d %12s %14d %d' % (len(rs), 'AT-rich' if gc[rs[0]] < 0.27 else 'other', arm, sp, 2 * arm + sp,
          '%d-%d' % (min(len(seqs[r]) for r in rs), max(len(seqs[r]) for r in rs)),
          med([min(x['left_flank'], x['right_flank']) for r, x in sh]), sum(x['reaches_end'] for r, x in sh)))
random.seed(3)
art = [r for r, f in F.items() if f['class'] == 'artefact_cut' and f['kind'] == 'foldback' and len(seqs[r]) >= 3000]
sh = [x for x in (shape(seqs[r], F[r]['c'], gc[r] < 0.27) for r in random.sample(art, 300)) if x]
print('\nfor comparison, %d artefact fold-backs (reads >= 3 kb): spacer median %d bp (90%% below %d); arm runs to the read end in %d; '
      'arm as a share of half the read: median %.2f' % (len(sh), med([x['spacer'] for x in sh]), sorted(x['spacer'] for x in sh)[int(0.9 * len(sh))],
      sum(x['reaches_end'] for x in sh), med([x['arm'] / (x['arm'] + x['spacer'] / 2 + max(0, min(x['left_flank'], x['right_flank']))) for x in sh])))
json.dump(rows, open('out/s18_site_shapes.json', 'w'), indent=1)
