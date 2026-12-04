"""How the scores S split the arcs that the reference calls right and wrong (numbers only).

    python arc_check.py <scored.json> [<scored.json> ...]

Only arcs whose two reads both have a reference position are counted.  An arc is put into one of four classes
(consistent / other chromosome / direction flips / offset on the same chromosome) with the test that solve_blocks.py
uses for neighbours, and for each class and both variants of S the share of arcs with S > 0 is printed.
The objective never has to take an arc; S > 0 means that taking it pays by itself.
"""
import sys, json, collections

for path in sys.argv[1:]:
    sc = json.load(open(path)); L = sc['nodes']; T = sc['truth']; out = collections.defaultdict(lambda: [0, 0, 0])
    def travel(v):
        b = T.get(v[:-1])
        if b is None: return None
        d = b[3] * (1 if v[-1] == '+' else -1)
        return d, b[0], (b[1] if d == 1 else -b[2])
    unplaced = 0
    for u, v, o, su, sv, ok in sc['arcs']:
        a, b = travel(u), travel(v)
        if a is None or b is None: unplaced += 1; continue
        if a[1] != b[1]: kind = 'other chromosome'
        elif a[0] != b[0]: kind = 'direction flips'
        else:
            lay = L[u] - o
            kind = 'consistent' if abs((b[2] - a[2]) - lay) <= 1000 + 0.05 * lay else 'offset on the same chromosome'
        r = out[kind]; r[0] += 1; r[1] += su > 0; r[2] += sv > 0
    print(json.dumps(dict(arcs=len(sc['arcs']), arcs_with_a_read_without_position=unplaced,
                          classes={k: dict(arcs=n, share_positive_unvoted=round(x / n, 3), share_positive_voted=round(y / n, 3)) for k, (n, x, y) in sorted(out.items())})))
