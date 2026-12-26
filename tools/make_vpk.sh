#!/bin/bash
# Make rre-vita.vpk from your own disc image, in one go.
#   tools/make_vpk.sh path/to/game.iso
# Needs VitaSDK ($VITASDK), cmake, ninja and python3. Safe to run again: it only
# rebuilds what changed.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "make_vpk: $*" >&2; exit 1; }
[ $# -eq 1 ] || fail "usage: tools/make_vpk.sh path/to/game.iso"
[ -f "$OLDPWD/$1" ] && iso="$OLDPWD/$1" || iso="$1"
[ -f "$iso" ] || fail "no such file: $1"
: "${VITASDK:=/usr/local/vitasdk}"
export VITASDK PATH="$VITASDK/bin:$PATH"
[ -f "$VITASDK/share/vita.toolchain.cmake" ] || fail "VitaSDK not found in $VITASDK (https://vitasdk.org)"
for t in cmake ninja python3 arm-vita-eabi-gcc; do
  command -v $t > /dev/null || fail "$t is not installed"
done
for l in vitaGL vitashark SceShaccCgExt mathneon taihen_stub; do
  [ -f "$VITASDK/arm-vita-eabi/lib/lib$l.a" ] || fail "VitaSDK has no $l library (its installer, vdpm, has it)"
done

echo "1/4  Taking the game's program from the disc image"
python3 tools/disc_dol.py "$iso" extracted/GC/sys/main.dol

echo "2/4  Translating it to C (about a minute)"
python3 tools/recomp/ppc2c.py --full build/recomp/full

echo "3/4  Compiling for the Vita (several minutes the first time)"
icon=src/port/vita/sce_sys/icon0.png
mkdir -p "$(dirname $icon)"
[ -f $icon ] || python3 tools/make_icon.py $icon
cmake -S src/port -B build/port-vita -G Ninja -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake" > /dev/null
ninja -C build/port-vita

echo "4/4  Done"
cp build/port-vita/rre-vita.vpk rre-vita.vpk
echo
echo "Install rre-vita.vpk with VitaShell, and copy your ISO to ux0:data/rre/ on the Vita."
echo "The vpk contains the game's program: it is for you only, please don't share it."
