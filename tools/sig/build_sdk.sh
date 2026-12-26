#!/bin/bash
# Compile the dolsdk2004 decomp sources to release objects for signature matching.
#
# The Windows CodeWarrior compiler runs directly through WSL interop, but it can't
# work from a \\wsl.localhost path (exit 53, "network path not found"). So the
# sources and compiler are staged into a Windows temp folder, compiled there, and
# the objects copied back into build/sdk/.
#
# Usage: tools/sig/build_sdk.sh [lib ...]      (default: the libs this game links)
# Output: build/sdk/<lib>/<file>.o, build/sdk/failures.txt
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SDK="$ROOT/tools/ext/dolsdk2004"
OUT="$ROOT/build/sdk"
VER="${MWCC_VERSION:-1.2.5n}"

if [ -z "${RRE_WINBUILD:-}" ]; then
  WINTEMP="$(cmd.exe /c 'echo %TEMP%' 2>/dev/null | tr -d '\r')"
  RRE_WINBUILD="$(wslpath "$WINTEMP")/rre-vita-sdkbuild"
fi
W="$RRE_WINBUILD"

LIBS=("$@")
if [ ${#LIBS[@]} -eq 0 ]; then
  LIBS=(os exi si vi pad dvd gx ai ar ax dsp card mtx gd db base axfx mix sp)
fi

echo "staging into $W"
rm -rf "$W"; mkdir -p "$W/obj"
cp -r "$SDK/src" "$SDK/include" "$W/"
cp -r "$ROOT/tools/bin/compilers/GC/$VER" "$W/mwcc"
chmod +x "$W/mwcc/"*.exe

# Mirrors dolsdk2004's release rule. SDK_REVISION=0 is the April 2004 release,
# the closest available to this game's April 2003 SDK (build 0x2301).
CFLAGS=(-c -O4,p -inline auto -nodefaults -proc gekko -fp hard -Cpp_exceptions off
        -enum int -pragma "cats off" -D__GEKKO__ -DSDK_REVISION=0 -DRELEASE
        -I- -Iinclude -Iinclude/libc -ir src)

rm -rf "$OUT"; mkdir -p "$OUT"
: > "$OUT/failures.txt"
ok=0; fail=0
cd "$W"
for lib in "${LIBS[@]}"; do
  [ -d "src/$lib" ] || { echo "skip $lib (no src)"; continue; }
  mkdir -p "obj/$lib" "$OUT/$lib"
  while IFS= read -r c; do
    base=$(basename "$c" .c)
    char=(-char unsigned)
    case "$c" in
      src/dvd/*|src/mtx/mtx.c|src/mtx/mtx44.c|src/card/CARDRename.c|src/card/CARDOpen.c) char=(-char signed);;
    esac
    opt=()
    [ "$c" = "src/exi/EXIBios.c" ] && opt=(-O3,p)
    if ./mwcc/mwcceppc.exe "${char[@]}" "${CFLAGS[@]}" "${opt[@]}" "$c" -o "obj/$lib/$base.o" \
         < /dev/null > "obj/$lib/$base.log" 2>&1 && [ -s "obj/$lib/$base.o" ]; then
      ok=$((ok+1)); cp "obj/$lib/$base.o" "$OUT/$lib/"
    else
      fail=$((fail+1)); echo "$c" >> "$OUT/failures.txt"; cp "obj/$lib/$base.log" "$OUT/$lib/"
    fi
  done < <(find "src/$lib" -name '*.c' | sort)
done
echo "compiled: $ok  failed: $fail  (failures: build/sdk/failures.txt)"
