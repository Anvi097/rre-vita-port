#!/bin/bash
# Recompile the whole game to C and build it, for the Vita and for the host.
# The host build also runs the differential tests against the full library.
#
# Usage: tools/recomp/build_full.sh [vita|host|both]   (default both)
#        REC_OPT=-O1 tools/recomp/build_full.sh         (faster build, slower code)
set -euo pipefail
cd "$(dirname "$0")/../.."
WHICH="${1:-both}"
OPT="${REC_OPT:--O2}"
JOBS="${JOBS:-$(nproc)}"
: "${VITASDK:=$HOME/vitasdk}"

echo "== translate"
python3 tools/recomp/ppc2c.py --full build/recomp/full

build() { # name, extra cmake args...
  local dir="build/recomp/cmake-$1"; shift
  cmake -S tools/recomp -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=None -DREC_OPT="$OPT" "$@" > /dev/null
  local t0=$SECONDS
  ninja -C "$dir" -j "$JOBS" | tail -1
  echo "   built in $((SECONDS - t0)) s"
}

if [ "$WHICH" = vita ] || [ "$WHICH" = both ]; then
  echo "== Vita build ($OPT, $JOBS jobs)"
  build vita -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake"
  ls -la build/recomp/cmake-vita/librre_game.a
fi
if [ "$WHICH" = host ] || [ "$WHICH" = both ]; then
  echo "== host build ($OPT, $JOBS jobs)"
  build host
  echo "== differential tests against the full library"
  build/recomp/cmake-host/rec_test_libc extracted/GC/sys/main.dol | tail -1
  build/recomp/cmake-host/rec_test_ps extracted/GC/sys/main.dol | tail -1
fi
