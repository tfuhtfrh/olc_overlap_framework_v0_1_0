"""Does the sampled check notice a broken compression?  (certificate skipped / pair terms zeroed)"""
import sys, json, random
sys.path.insert(0, sys.argv[1])
from pipeline import problem_from_graphml
from mimo_compress import Compressed
from mimo_strand import compress_strand
import check_walks as W
P = problem_from_graphml(sys.argv[2])
for name in ('no certificate', 'pair terms removed'):
    K = compress_strand(P, certify=name != 'no certificate')
    if name == 'pair terms removed': K.pairs = {}; K.pair_restore = {}
    rng = random.Random(1)
    print(name, 'compressed->original failures', W.from_compressed(P, K, 3000, rng)['failures'], 'original->compressed failures', W.from_original(P, K, 3000, rng)['failures'], flush=True)
