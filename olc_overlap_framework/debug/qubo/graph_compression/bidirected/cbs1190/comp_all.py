"""Full compress_bi (all strategies) on a CBS1190 graph; saves the compressed graph and prints stats and time."""
import sys, time, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import networkx as nx
import bidirected as B
from bidirected import BiProblem
G = nx.read_graphml(sys.argv[1]); attr = sys.argv[2]; lam = float(sys.argv[3]); out = sys.argv[4]
BP = BiProblem.from_digraph(G, {(u, v): float(d[attr]) for u, v, d in G.edges(data=True)}, {v[:-1]: lam for v in G})
t = time.time(); K = B.compress_bi(BP); K.stats['seconds_compress'] = round(time.time() - t, 1)
json.dump(K.to_json(), open(out, 'w')); print(json.dumps(K.stats))
