"""Only the "hide only blocks that pay" compression of the largest block of one scored graph (numbers only).

    python pays_only.py <mimo dir> <scored.json> <out .json>

Used where the other compression pass (hide as much as possible) did not finish.  Same fast options as solve_blocks.py
uses for blocks above 3,000 vertices.
"""
import sys, time, json
M, SCORED, OUT = sys.argv[1:4]
sys.argv = ['solve_blocks', M, SCORED, 'voted', OUT]
sys.path.insert(0, M + '/cbs1190_cleaned')
import solve_blocks as sb
C, nreads, glued = sb.BLOCKS[0]; Q, H = sb.problem(C)
t = time.time(); K = sb.compress_strand(Q, size_aware=True, fvs=('greedy',), strategies=('min',), max_cut=150)
r = dict(reads=nreads, vertices=len(C), arcs=H.number_of_edges(), glued=glued, model_before=len(C) + H.number_of_edges(),
         pays=dict(nodes=len(K.nodes), edges=len(K.edges), pairs=len(K.pairs), hidden=K.stats.get('hidden'), model=sb.model(K), seconds=round(time.time() - t, 1)))
r['pays']['change'] = round(r['pays']['model'] / r['model_before'] - 1, 4)
json.dump(r, open(OUT, 'w'), indent=1); print(json.dumps(r))
