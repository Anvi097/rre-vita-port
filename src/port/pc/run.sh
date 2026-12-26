#!/bin/bash
# Rebuild the PC harness and run one boot attempt.
# Usage: src/port/pc/run.sh [rre_pc args...]   (default: --timeout 5 --trace-new)
# Full log: build/port-pc/last.log; prints the non-trace lines and the newest functions.
set -uo pipefail
cd "$(dirname "$0")/../../.."
[ -f build/port-pc/build.ninja ] || cmake -S src/port -B build/port-pc -G Ninja -DREC_OPT=-O1 > /dev/null
if ! out=$(ninja -C build/port-pc 2>&1); then
  echo "$out" | grep -E 'error|FAILED' | head -20
  exit 1
fi
ARGS=("$@")
[ ${#ARGS[@]} -eq 0 ] && ARGS=(--timeout 5 --trace-new)
build/port-pc/rre_pc "${ARGS[@]}" > build/port-pc/last.log 2>&1
code=$?
echo "exit=$code  functions seen: $(grep -c '\[new\]' build/port-pc/last.log)"
grep -v '\[new\]' build/port-pc/last.log | grep -v '^  [0-9A-F]\{8\} ' | head -40
echo "--- last 25 functions entered:"
grep -A260 '^===' build/port-pc/last.log | grep '^  [0-9A-F]\{8\} ' | tail -25
echo "--- newest functions (first-time entries):"
grep '\[new\]' build/port-pc/last.log | tail -15
