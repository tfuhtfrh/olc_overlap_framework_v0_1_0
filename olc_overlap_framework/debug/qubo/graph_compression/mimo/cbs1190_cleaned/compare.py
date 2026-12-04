"""Put the summaries of several graphs side by side (markdown tables on stdout).

    python compare.py <results dir> <name>=<file prefix> [<name>=<file prefix> ...]

For each prefix it reads <results dir>/<prefix>.summary.json (written by solve_blocks.py).  Numbers only.
"""
import sys, json, os

D = sys.argv[1]; cols = [a.split('=', 1) for a in sys.argv[2:]]
S = {n: json.load(open(os.path.join(D, p + '.summary.json'))) for n, p in cols}
names = [n for n, _ in cols]


def table(title, rows):
    print('\n' + title + '\n')
    print('| | ' + ' | '.join(names) + ' |'); print('| --- |' + ' ---: |' * len(names))
    for label, f in rows:
        out = []
        for n in names:
            try: out.append(f(S[n]))
            except (KeyError, TypeError, IndexError, ZeroDivisionError): out.append('')
        print('| ' + label + ' | ' + ' | '.join(str(x) for x in out) + ' |')


num = lambda x: format(int(round(x)), ',')
mb = lambda x: '%.2f Mb' % (x / 1e6)
pct = lambda x: '%+.1f%%' % (100 * x)
big = lambda s: max(s['per_block'], key=lambda b: b['vertices'])


def status(r, name):
    m = r.get(name)
    if not m: return 'not run'
    if 'error' in m: return 'error'
    if m.get('value') is None: return 'no layout in %ds' % m['seconds']
    return ('proven' if m['optimal'] else 'not proven') + ', %.1f s' % m['seconds']


table('Graph and compression (model = vertices + arcs, after compression nodes + edges + pair terms)', [
    ('reads in blocks', lambda s: num(s['reads_in_blocks'])),
    ('blocks (both strands in one)', lambda s: '%d (%d)' % (s['blocks'], s['glued_blocks'])),
    ('reads in the largest block', lambda s: num(big(s)['reads'])),
    ('vertices + arcs', lambda s: '%s + %s' % (num(s['vertices']), num(s['arcs']))),
    ('model before', lambda s: num(s['model_before'])),
    ('after, hide as much as possible', lambda s: '%s (%s)' % (num(s['max_hide']['model']), pct(s['max_hide']['change']))),
    ('after, hide only blocks that pay', lambda s: '%s (%s)' % (num(s['pays']['model']), pct(s['pays']['change']))),
    ('  of which nodes / edges / pair terms', lambda s: '%s / %s / %s' % tuple(num(s['pays'][k]) for k in ('nodes', 'edges', 'pairs'))),
    ('seconds to compress (both ways)', lambda s: '%.0f + %.0f' % (s['max_hide']['seconds'], s['pays']['seconds'])),
    ('largest block: model before / after', lambda s: '%s / %s' % (num(big(s)['model_before']), num(big(s)['pays']['model']))),
])
table('Solving (HiGHS, one path per block; "direct" = the uncompressed model)', [
    ('time limit per model, s', lambda s: s['options']['tl']),
    ('blocks: both proven and equal / tried', lambda s: '%d / %d' % (s['solve']['both_proven_and_equal'], s['solve']['blocks_tried'])),
    ('blocks: both proven but different', lambda s: s['solve']['both_proven_but_different']),
    ('largest block, compressed', lambda s: status(big(s), 'compressed')),
    ('largest block, direct', lambda s: status(big(s), 'direct')),
    ('seconds, all blocks: compressed / direct', lambda s: '%.1f / %.1f' % (s['solve']['seconds_compressed'], s['solve']['seconds_direct'])),
    ('value, all blocks', lambda s: '%.1f' % s['solve']['value_total']),
])


def ref_rows(key):
    a = lambda s: s[key]
    return [
        ('layouts', lambda s: a(s)['layouts']),
        ('reads used', lambda s: num(a(s)['reads_used'])),
        ('  of them without a reference position', lambda s: a(s)['reads_without_position']),
        ('layout length', lambda s: mb(a(s)['layout_length'])),
        ('pairs consistent with the reference', lambda s: a(s)['joins'].get('consistent', 0)),
        ('pairs wrong', lambda s: a(s)['joins'].get('wrong', 0)),
        ('  other chromosome', lambda s: a(s)['wrong_kinds'].get('other chromosome', 0)),
        ('  direction flips', lambda s: a(s)['wrong_kinds'].get('direction flips', 0)),
        ('  offset on the same chromosome', lambda s: a(s)['wrong_kinds'].get('jump on the same chromosome', 0)),
        ('    same offset shown by >= 2 other reads', lambda s: a(s)['jumps_by_other_reads'].get('same offset shown by >= 2 other reads', 0)),
        ('    not shown by other reads', lambda s: a(s)['jumps_by_other_reads'].get('not shown by other reads', 0)),
        ('segments, cut at every wrong pair', lambda s: a(s)['segments_every_difference']['segments']),
        ('  half of the span in segments of at least', lambda s: num(a(s)['segments_every_difference']['span_n50'])),
        ('segments, shared offsets do not cut', lambda s: a(s)['segments_unshared_only']['segments']),
        ('  largest span', lambda s: num(a(s)['segments_unshared_only']['span_largest'])),
        ('  half of the span in segments of at least', lambda s: num(a(s)['segments_unshared_only']['span_n50'])),
        ('  segments spanning >= 100 kb', lambda s: a(s)['segments_unshared_only']['spans_100kb_plus']),
        ('reference covered by the reads used', lambda s: mb(a(s)['reference_covered'])),
        ('reference covered by all reads of the blocks', lambda s: mb(s['blocks_reference_covered'])),
        ('  share of that', lambda s: '%.1f%%' % (100 * a(s)['reference_covered'] / s['blocks_reference_covered'])),
    ]


table('Against the reference: the best path of each block', ref_rows('against_reference'))
table('Against the reference: with the repeated layouts (take the best path out, solve what is left)',
      [('extra layouts', lambda s: s['more_layouts']['layouts']),
       ('  both models proven and equal', lambda s: s['more_layouts']['both_proven_and_equal'])] + ref_rows('against_reference_with_more_layouts'))
