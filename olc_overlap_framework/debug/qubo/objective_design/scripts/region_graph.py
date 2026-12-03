"""Parse the overlap graph of the CHM13 chr2 region (graphml.gz) into a compact json: nodes with lengths, arcs with attributes."""
import sys, gzip, json, collections
import xml.etree.ElementTree as ET
src, out = sys.argv[1], sys.argv[2]
keys = {}; nodes = {}; arcs = []
for ev, el in ET.iterparse(gzip.open(src), events=('end',)):
    tag = el.tag.split('}')[-1]
    if tag == 'key': keys[el.get('id')] = (el.get('attr.name'), el.get('attr.type'))
    elif tag == 'node':
        d = {keys[c.get('key')][0]: c.text for c in el}; nodes[el.get('id')] = int(d['length']); el.clear()
    elif tag == 'edge':
        d = {keys[c.get('key')][0]: c.text for c in el}
        arcs.append((el.get('source'), el.get('target'), int(d['overlap_span']), int(d['matching_bases']), int(d['alignment_block']), float(d['identity']), d.get('edge_kind'))); el.clear()
print('nodes', len(nodes), 'arcs', len(arcs), 'edge kinds', collections.Counter(a[6] for a in arcs))
pairs = collections.Counter((a[0], a[1]) for a in arcs); print('parallel arcs:', sum(1 for v in pairs.values() if v > 1))
flip = lambda x: x[:-1] + ('-' if x[-1] == '+' else '+')
S = set(pairs); print('arcs without mirror:', sum(1 for (u, v) in S if (flip(v), flip(u)) not in S))
import numpy as np
print('overlap_span q: ', np.quantile([a[2] for a in arcs], [0, .1, .5, .9, 1]), 'identity q:', np.quantile([a[5] for a in arcs], [0, .1, .5, .9, 1]))
deg = collections.Counter(a[0] for a in arcs); print('out-degree median/max', int(np.median(list(deg.values()))), max(deg.values()), 'vertices with out-arcs', len(deg))
json.dump(dict(nodes=nodes, arcs=arcs), open(out, 'w'))
