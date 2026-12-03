#!/bin/bash
# regression of the size-aware selection (results are in ../../results/test_strand.log)
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0
PY="${PYTHON:-python} -B"
$PY test_strand.py 1000 31 none brute size_aware selfcheck | tail -1
$PY test_strand.py 500 32 none brute big size_aware | tail -1
$PY test_strand.py 500 33 none milp size_aware | tail -1
$PY test_random.py 500 1 | tail -1
