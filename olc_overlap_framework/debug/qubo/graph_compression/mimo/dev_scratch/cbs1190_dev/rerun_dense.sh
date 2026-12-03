#!/bin/bash
# the one dense window (objective B) that neither solver proved in 600 s, rerun with a 3000 s limit
# usage: GRAPH=<yeast_cbs1190_main.graphml> [SCRATCH=<output dir>] [PYTHON=<python>] rerun_dense.sh
# (result: ../../cbs1190/results/pieces_windows100_dense_long.json)
SP=${SCRATCH:-.}
cd "$(dirname "$0")/../../cbs1190"
env -i PATH=/usr/bin:/bin PYTHONHASHSEED=0 ${PYTHON:-python} -B -P -s check_pieces.py .. "${GRAPH:?set GRAPH to the graphml file}" $SP/pieces_windows100_dense_long.json windows 100 6 3 3000 - 1 B > $SP/pieces_windows100_dense_long.log 2>&1
grep -c . $SP/pieces_windows100_dense_long.log
grep SUMMARY $SP/pieces_windows100_dense_long.log
exit 0
