#!/bin/bash
# usage: run_graph.sh <work dir> <mimo dir> <objective_design/scripts dir> <python> <graph name> <reads .fa> <reads-to-reference PAF> <processes> [solve_blocks options ...]
# One graph from <work dir>/graphs/<name>.graphml: export, base-level alignment of every overlap, scores, compression, solving.
# The same steps and scripts as mimo/cbs1190_cleaned/run_variant.sh; the only difference is the aligner preset of the
# base-level alignment (map-hifi instead of map-ont: these are HiFi reads).
# ALIGN_SCRIPT=<path> in the environment replaces align_edges.py (here: scripts/align_edges_window.py, same arguments).
# Everything goes to <work dir>/out/<name>/.  export.log, scored.json and voted.json hold read names: not for the public repository.
W=$1; M=$2; OBJ=$3; PY=$4; X=$5; FA=$6; TP=$7; NP=$8; shift 8
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
AL=${ALIGN_SCRIPT:-$OBJ/align_edges.py}
cd "$W" && mkdir -p out/$X
$R $OBJ/export_graph.py graphml graphs/$X.graphml out/$X/graph.json - > out/$X/export.log 2>&1
$R $AL out/$X/graph.json $FA out/$X/aln.pkl $NP map-hifi > out/$X/align.log 2>&1
$R $M/cbs1190_cleaned/score.py $OBJ out/$X/graph.json out/$X/aln.pkl $TP out/$X/scored.json $NP > out/$X/score.log 2>&1
echo "$X scored $(date +%T)" >> out/progress.log
$R $M/cbs1190_cleaned/solve_blocks.py $M out/$X/scored.json voted out/$X/voted "$@" > out/$X/voted.log 2>&1
echo "$X solved $(date +%T)" >> out/progress.log
