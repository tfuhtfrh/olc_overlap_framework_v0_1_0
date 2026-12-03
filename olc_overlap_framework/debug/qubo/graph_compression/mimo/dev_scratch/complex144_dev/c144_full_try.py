import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
import networkx as nx
from pipeline import problem_from_graphml
from mimo_strand import compress_strand, strand_structure, two_face_reads
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph_full_oriented.graphml')
order = json.load(open(C144 + '/reference_path.json'))['nodes']; pos = {n[:-1]: i for i, n in enumerate(order)}
mate, sym = strand_structure(P)
print('sym vertices', len(sym), 'of', len(P.G))
t0 = time.time(); side, both, info = two_face_reads(P, mate, sym); print('orientation', info, round(time.time() - t0, 2), 's')
print('reads with both faces at ref positions', sorted(pos[r] for r in both))
t0 = time.time(); K = compress_strand(P); t1 = time.time()
print(json.dumps(K.stats)); print('compress seconds', round(t1 - t0, 2))
vis = sorted({pos[d['phys']] for v, d in K.nodes.items() if d['kind'] == 'orig'})
print('visible read positions', vis)
json.dump(K.to_json(), open(SP + '/c144_full_compressed.json', 'w'))
