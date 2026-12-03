"""Two-strand compression of a GraphML graph with progress output and a saved result.
    python run_compress.py <pipeline dir> <graphml> <out prefix> key=value ...
keys: obj=A|B  fvs=greedy,min  strategies=in,out,min,cut  max_cut=150  labels=<json>  size_aware=0|1  save=0|1"""
import sys, time, json
sys.path.insert(0, sys.argv[1])
from pipeline import problem_from_graphml
from mimo_strand import compress_strand
o = dict(obj='A', fvs='greedy', strategies='min', max_cut='150', labels='', size_aware='0', save='1')
o.update(a.split('=', 1) for a in sys.argv[4:])
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero') if o['obj'] == 'A' else problem_from_graphml(sys.argv[2], lam=0.0, weight='weight_b')
labeling = None
if o['labels']:
    L = json.load(open(o['labels'])); labeling = (L['side'], set(L['both']))
t = time.time()
K = compress_strand(P, fvs=tuple(o['fvs'].split(',')), strategies=tuple(o['strategies'].split(',')), max_cut=int(o['max_cut']),
                    labeling=labeling, size_aware=o['size_aware'] == '1', log=lambda s: print(s, flush=True))
K.stats['seconds_compress'] = round(time.time() - t, 1); K.stats['options'] = o
print(json.dumps(K.stats), flush=True)
if o['save'] == '1': json.dump(K.to_json(), open(sys.argv[3] + '.compressed.json', 'w'))
json.dump(K.stats, open(sys.argv[3] + '.stats.json', 'w'), indent=1)
