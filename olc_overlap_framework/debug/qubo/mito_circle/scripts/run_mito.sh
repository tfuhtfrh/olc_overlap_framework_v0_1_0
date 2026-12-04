#!/bin/bash
# usage: run_mito.sh <work dir> <scripts dir (this folder)> <read_cleaning_foldback dir> <objective_design/scripts dir> <mimo dir> <python>
#                    <name> <depth_classes .reads.tsv> <reads .fa> <all-vs-all PAF> <reference .fa> <doubled-mito reference .fa> <mito contig> <mito length>
#                    <clean options, quoted> [solve_circle options ...]
# One selection of reads from the table of depth_classes.py: cleaning, overlaps among the cleaned pieces, graph, base-level
# alignment of every overlap, scores, circular layout.  Everything goes to <work dir>/{clean,graphs,out}/<name>*.
# Files with read names (not for the public repository): clean/<name>.fa, .pieces.tsv, .ava.paf; graphs/<name>.graphml;
# out/<name>/export.log, graph.json, aln.pkl, scored.json, *.paf, voted.json.
set -e
W=$1; HERE=$2; CLEAN=$3; OBJ=$4; M=$5; PY=$6; X=$7; TSV=$8; FA=$9; PAF=${10}; REF=${11}; REF2=${12}; MITO=${13}; GLEN=${14}; COPT=${15}; shift 15
R="env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 $PY -B -P -s"
cd "$W"; mkdir -p clean graphs out/$X
$R $HERE/clean_high_depth.py $CLEAN $TSV $FA $PAF clean/$X $COPT > clean/$X.log 2>&1
minimap2 -x ava-ont -t 4 clean/$X.fa clean/$X.fa -o clean/$X.ava.paf 2> clean/$X.ava.log
$R $HERE/build_mito_graph.py $CLEAN clean/$X.fa clean/$X.ava.paf graphs/$X > graphs/$X.build.log 2>&1
$R $OBJ/export_graph.py graphml graphs/$X.graphml out/$X/graph.json - > out/$X/export.log 2>&1
$R $OBJ/align_edges.py out/$X/graph.json clean/$X.fa out/$X/aln.pkl 4 map-ont > out/$X/align.log 2>&1
minimap2 -x map-ont -c --secondary=no -t 4 $REF clean/$X.fa > out/$X/reads_ref.paf 2> out/$X/reads_ref.log
minimap2 -x map-ont -c --secondary=no -t 4 $REF2 clean/$X.fa > out/$X/reads_ref2.paf 2> out/$X/reads_ref2.log
$R $M/cbs1190_cleaned/score.py $OBJ out/$X/graph.json out/$X/aln.pkl out/$X/reads_ref.paf out/$X/scored.json 4 > out/$X/score.log 2>&1
$R $HERE/solve_circle.py $M out/$X/scored.json voted clean/$X.ava.paf out/$X/reads_ref2.paf $MITO $GLEN out/$X/voted "$@" > out/$X/voted.log 2>&1
