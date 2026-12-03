import sys, runpy, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], 'eval']
g = runpy.run_path(sys.argv[0].replace('c144_formal_stats.py', 'c144_formal.py'))
G, aln, L, b_site, a_ = g['G'], g['aln'], g['L'], g['b_site'], g['a_']
for voted in (False, True):
    Wk = {k: a_ * a['M'] - sum(b_site(n, m, voted) for n, m in a['nm']) for k, a in aln.items()}
    W = {(u, v): Wk[d['paf_line']] for u, v, d in G.edges(data=True)}
    beta = float(np.median([W[(u, v)] / d['overlap_span'] for u, v, d in G.edges(data=True)]))
    S = np.array([W[(u, v)] - beta * d['overlap_span'] for u, v, d in G.edges(data=True)])
    print('voted' if voted else 'unvoted', 'S: min %.1f q10 %.1f median %.2f q90 %.1f max %.1f | beta*len: min %.1f median %.1f max %.1f | share S>0: %.2f' % (
        S.min(), np.quantile(S, .1), np.median(S), np.quantile(S, .9), S.max(), beta * min(L.values()), beta * np.median(list(L.values())), beta * max(L.values()), (S > 0).mean()))
