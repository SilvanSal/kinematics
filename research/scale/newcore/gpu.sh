#!/bin/bash
# takes the shared lock, waits up to 8 min, job at most 150 s
L=../../gpu.lock; ok=0; for i in $(seq 1 160); do mkdir $L 2>/dev/null && { ok=1; break; }; sleep 3; done; [ $ok = 1 ] || { echo "lock busy"; exit 9; }
trap "rmdir $L" EXIT
timeout 150 /c/Users/Admin/Documents/Programming/Movement_Analysis/.venv/Scripts/python "$@" 2>&1 | grep -v triton
