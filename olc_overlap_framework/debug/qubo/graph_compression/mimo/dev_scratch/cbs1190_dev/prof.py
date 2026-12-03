import sys, time, json, cProfile, pstats, signal
sys.path.insert(0, sys.argv[1])
from pipeline import problem_from_graphml
from mimo_strand import compress_strand
P = problem_from_graphml(sys.argv[2], lam=1.0, weight='zero')
def stop(*a): raise KeyboardInterrupt
signal.signal(signal.SIGALRM, stop); signal.alarm(int(sys.argv[3]))
pr = cProfile.Profile(); pr.enable()
try: compress_strand(P, fvs=('greedy',), strategies=('min',), max_cut=150, log=lambda s: print(s, flush=True))
except KeyboardInterrupt: pass
pr.disable(); pstats.Stats(pr).sort_stats('cumulative').print_stats(22)
