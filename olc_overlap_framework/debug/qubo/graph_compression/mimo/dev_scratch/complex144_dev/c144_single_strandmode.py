import json, sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # the mimo folder
from pipeline import problem_from_graphml
from mimo_strand import compress_strand
from mimo_compress import compress
SP = __import__('os').environ.get('SCRATCH', '.')   # where outputs go
C144 = __import__('os').environ.get('C144', str(__import__('pathlib').Path(__file__).resolve().parents[7] / 'test_data/CHM13/CHM13_complex144'))
P = problem_from_graphml(C144 + '/graph.graphml')
t0 = time.time(); K = compress(P); print('old', {k: K.stats[k] for k in ('nodes', 'visible', 'hidden', 'edges', 'pair_corrections', 'forbidden_pairs')}, round(time.time() - t0, 1))
t0 = time.time(); K = compress_strand(P); print('new', {k: K.stats[k] for k in ('nodes', 'visible', 'hidden', 'edges', 'pair_corrections', 'forbidden_pairs', 'choice')}, round(time.time() - t0, 1))
