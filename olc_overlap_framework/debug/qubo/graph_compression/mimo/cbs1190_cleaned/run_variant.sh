#!/bin/bash
# usage: run_variant.sh <work dir> <mimo dir> <objective_design/scripts dir> <python> <graph name> <reads .fa> <reads-to-reference PAF> <align processes> [solve_blocks options ...]
# One graph from <work dir>/graphs/<name>.graphml: export, base-level alignment of every overlap, scores, compression, solving.
# Everything goes to <work dir>/out/<name>/.  export.log, scored.json and voted.json hold read names: not for the public repository.
W=$1; M=$2; OBJ=$3; PY=$4; X=$5; FA=$6; TP=$7; NP=$8; shift 8
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
cd "$W" && mkdir -p out/$X
$R $OBJ/export_graph.py graphml graphs/$X.graphml out/$X/graph.json - > out/$X/export.log 2>&1
$R $OBJ/align_edges.py out/$X/graph.json $FA out/$X/aln.pkl $NP map-ont > out/$X/align.log 2>&1
$R $M/cbs1190_cleaned/score.py $OBJ out/$X/graph.json out/$X/aln.pkl $TP out/$X/scored.json $NP > out/$X/score.log 2>&1
echo "$X scored $(date +%T)" >> out/progress.log
$R $M/cbs1190_cleaned/solve_blocks.py $M out/$X/scored.json voted out/$X/voted "$@" > out/$X/voted.log 2>&1
echo "$X solved $(date +%T)" >> out/progress.log
