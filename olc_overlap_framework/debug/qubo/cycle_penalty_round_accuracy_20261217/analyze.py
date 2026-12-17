"""Tables from the JSON files of run_diag.py.    python analyze.py OUT_DIR"""
import json
import statistics as st
import sys
from pathlib import Path


def med(xs):
    return round(st.median(xs), 3) if xs else None


for f in sorted(Path(sys.argv[1]).glob("*-*-*.json")):
    d = json.loads(f.read_text())
    for info in d["instances"]:
        inst = [info["n"], info["generator_seed"]]
        q = [r for r in d["trials"] if r["instance"] == inst]
        g = [x for r in q for x in r["log"]]
        miss = [x for x in g if not x["lowest_is_ground"]]
        fail = [r for r in q if r["status"] != "optimum"]
        last = [r["log"][-1] for r in fail]
        cuts_at = {k: med([r["log"][k - 1]["cuts"] for r in q if len(r["log"]) >= k]) for k in (10, 20, 50, 100)}
        lens = [n for r in q for n in r["cut_lengths"]]
        print(json.dumps({
            "arm": d["arm"], "instance": inst, "A": info["A"], "optimum": f"{len(q) - len(fail)}/{len(q)}",
            "rounds_ground": f"{sum(x['lowest_is_ground'] for x in g)}/{len(g)}",
            "round1_ground": f"{sum(r['log'][0]['lowest_is_ground'] for r in q)}/{len(q)}",
            "reads_ground": sum(x["reads_ground"] for x in g), "reads_feasible": sum(x["reads_feasible"] for x in g),
            "reads_total": (1 if d["arm"].startswith("exact") else d["reads"]) * len(g),
            "rounds_lowest_feasible": sum(x["lowest_feasible"] for x in g),
            "median_gap_when_missed": med([x["lowest_minus_ground"] for x in miss]),
            "rounds_no_new_cut": sum(not x["registered"] for x in g),
            "rounds_lowest_has_known_cycle": sum(x["lowest_known_cycles"] > 0 for x in g),
            "last_round_with_new_cut": sorted(max([x["round"] for x in r["log"] if x["registered"]], default=0) for r in q),
            "median_cuts_at_round": cuts_at, "max_variables": max((x["variables"] or 0) for x in g),
            "base_variables": info["edges"], "longest_cut": max(lens, default=0),
            "fail_end_cuts_suffice": sum(x["ground_is_optimal_path"] for x in last),
            "fail_end_lowest_minus_ground": med([x["lowest_minus_ground"] for x in last]),
            "fail_end_ground_minus_path": med([x["ground_minus_path"] for x in last]),
            "ground_next_cycle_longest": max((n for x in g for n in x["ground_new_cycle_lengths"]), default=0),
        }))
