#!/bin/bash
# regression after the certificate was rewritten with bit masks (results are in ../../results/test_strand.log)
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0
PY="${PYTHON:-python} -B"
$PY test_strand.py 1000 1 none brute selfcheck | tail -1
$PY test_strand.py 1000 2 none brute selfcheck | tail -1
$PY test_strand.py 500 3 none brute big selfcheck | tail -1
$PY test_strand.py 500 21 none milp selfcheck | tail -1
