#!/bin/bash
# ppc2c proof of concept: translate the game's C runtime functions, build them for
# the host and run the differential test, then cross-compile for the Vita.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=build/recomp
mkdir -p "$OUT"
RT=tools/recomp/runtime
CFLAGS=(-std=gnu11 -O2 -Wall -Wno-unused-label -Wno-unused-but-set-variable -Wno-unused-variable -I "$RT")

echo "== translate"
python3 tools/recomp/ppc2c.py -o "$OUT/libc_poc.c" \
  strlen strchr memchr memmove memset memcpy __div2u __mod2u

python3 tools/recomp/ppc2c.py -o "$OUT/ps_poc.c" \
  PSMTXIdentity PSMTXConcat PSMTXTrans PSMTXScale PSMTXMultVec PSVECSubtract PSVECNormalize PSVECDotProduct

echo "== host build + differential tests"
T=tools/recomp/test
gcc "${CFLAGS[@]}" -I "$T" "$OUT/libc_poc.c" "$RT/ppc_runtime.c" "$T/test_libc.c" -o "$OUT/test_libc" -lm
gcc "${CFLAGS[@]}" -I "$T" "$OUT/ps_poc.c" "$RT/ppc_runtime.c" "$T/test_ps.c" -o "$OUT/test_ps" -lm
"$OUT/test_libc" extracted/GC/sys/main.dol
"$OUT/test_ps" extracted/GC/sys/main.dol

echo "== Vita cross-compile (arm-vita-eabi-gcc)"
VGCC="${VITASDK:-$HOME/vitasdk}/bin/arm-vita-eabi-gcc"
"$VGCC" "${CFLAGS[@]}" -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -c "$OUT/libc_poc.c" -o "$OUT/libc_poc.vita.o"
"$VGCC" "${CFLAGS[@]}" -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -c "$OUT/ps_poc.c" -o "$OUT/ps_poc.vita.o"
"$VGCC" "${CFLAGS[@]}" -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -c "$RT/ppc_runtime.c" -o "$OUT/ppc_runtime.vita.o"
ls -la "$OUT"/*.vita.o

if [ "${1:-}" = "--game" ]; then
  echo "== game code sample (compile only)"
  python3 tools/recomp/ppc2c.py --no-closure -o "$OUT/game_sample.c" "${@:2}"
  "$VGCC" "${CFLAGS[@]}" -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -c "$OUT/game_sample.c" -o "$OUT/game_sample.vita.o"
  ls -la "$OUT/game_sample.vita.o"
fi
