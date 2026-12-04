#!/bin/bash
# usage: run_more.sh <work dir> <scripts dir (this folder)> <read_cleaning_foldback dir> <objective_design/scripts dir> <mimo dir> <python>
#                    <new name> <name of a finished run_mito.sh run> <reference .fa> <doubled-mito reference .fa> <mito contig> <mito length>
#                    <build_mito_graph options, quoted> [solve_circle options ...]
# A second graph from the cleaned pieces of an earlier run (same pieces, same overlaps), built with other options,
# e.g. "min_len=20000 contained=0" = every piece >= 20 kb, contained ones included.  Then alignment, scores, layout.
set -e
W=$1; HERE=$2; CLEAN=$3; OBJ=$4; M=$5; PY=$6; X=$7; B=$8; REF=$9; REF2=${10}; MITO=${11}; GLEN=${12}; BOPT=${13}; shift 13
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
cd "$W"; mkdir -p out/$X
$R $HERE/build_mito_graph.py $CLEAN clean/$B.fa clean/$B.ava.paf graphs/$X $BOPT > graphs/$X.build.log 2>&1
$R $OBJ/export_graph.py graphml graphs/$X.graphml out/$X/graph.json - > out/$X/export.log 2>&1
$R $OBJ/align_edges.py out/$X/graph.json clean/$B.fa out/$X/aln.pkl 4 map-ont > out/$X/align.log 2>&1
cp out/$B/reads_ref.paf out/$B/reads_ref2.paf out/$X/
$R $M/cbs1190_cleaned/score.py $OBJ out/$X/graph.json out/$X/aln.pkl out/$X/reads_ref.paf out/$X/scored.json 4 > out/$X/score.log 2>&1
$R $HERE/solve_circle.py $M out/$X/scored.json voted clean/$B.ava.paf out/$X/reads_ref2.paf $MITO $GLEN out/$X/voted "$@" > out/$X/voted.log 2>&1
