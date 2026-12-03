import json, sys, collections
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
grp = collections.OrderedDict()
for r in rows:
    k = (r['kind'], 'small components' if r['kind'] == 'component' else 'windows of %s reads' % r['name'].split('_')[0][1:], r['obj'])
    g = grp.setdefault(k, dict(rows=0, both_proven=0, equal=0, mismatch=0, reads=0, hidden=0, direct_by_cpsat=0, max_sec_pipeline=0, max_sec_direct=0))
    g['rows'] += 1; g['reads'] += r['reads']; g['hidden'] += r['hidden']
    g['max_sec_pipeline'] = max(g['max_sec_pipeline'], r['sec_pipeline']); g['max_sec_direct'] = max(g['max_sec_direct'], r['sec_direct'])
    g['direct_by_cpsat'] += r.get('direct_solver') == 'cpsat'
    if r['both_proven']:
        g['both_proven'] += 1
        ok = r['same'] and r['consistent'] and r['projected_same']
        g['equal'] += bool(ok); g['mismatch'] += not ok
for k, g in grp.items(): print(k[1], k[2], json.dumps(g))
tot = collections.Counter()
for g in grp.values():
    for a in ('rows', 'both_proven', 'equal', 'mismatch'): tot[a] += g[a]
print('TOTAL', dict(tot))
