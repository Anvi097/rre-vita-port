# 03: SDK object splits

`config/GRJEAF/splits.txt` now has **94 SDK units** (`dolphin/<lib>/<file>.c`, `.text` only),
generated from the signature matches by `tools/sig/make_splits.py`. dtk now writes 480
objects instead of 368, and the SDK ones land in `build/GRJEAF/asm/dolphin/<lib>/`.

```
python3 tools/sig/make_splits.py            # dry run
python3 tools/sig/make_splits.py --apply    # replace all dolphin/* units in splits.txt
tools/bin/dtk dol split config/GRJEAF/config.yml build/GRJEAF
```

How it works: each named function that exists in exactly one reference object is assigned
to that object. The unit runs from that object's first function to the end of its last one,
and unnamed functions in between are included. The tool refuses to write overlapping units.
Running it again and then re-splitting leaves `splits.txt` unchanged, byte for byte.
dtk rewrites `splits.txt` and drops comments, so the tool finds its own units by the
`dolphin/` path prefix.

Units per library: OS 22, CARD 15, GX 14, DVD 8, AX 8, SI 5, MTX 4, AXFX 4, DSP 3, EXI 2,
AR 2, and one each for GD, base (PPCArch), DB, VI, PAD, AI and MIX.

## Coverage

The SDK/runtime range 0x8025D874–0x802A6038 is 0x487C4 bytes. The units cover 0x29CEC of
it (**58%**). The SDK units are contiguous from `PPCArch.c` (0x8025D874) to `GXPerf.c`,
which ends at 0x80288074.

Gaps:
- **0x80288074–0x802A6038 (~120 KB):** the rest of GX/VI/PAD that didn't match, then MetroTRK
  (0x8028A2E0…) and the CodeWarrior C runtime (MSL: `__va_arg`, `memmove`, printf, at
  0x80291…). dolsdk2004 doesn't include these. TRK will be stubbed in the port, and MSL
  maps to the Vita's own C library, so they need only coarse boundaries.
- A few small holes (0x3C–0x298 bytes) between SDK units, for example 0x8025E8A4–0x8025EB24
  after `OSAlarm.c`, where functions changed between the 2003 and 2004 SDKs.

**GD is linked apart from the rest of the SDK**, at 0x801FB7D0 (`GDBase.c`), in among game
and CRI code.

## Correction made while drawing these

Three single-function "matches" in game code turned out to be coincidences: tiny game
functions whose bytes equal SDK ones (`GXInitLightAttnK` at 0x800E351C,
`GXInitTexObjUserData` at 0x801BAD30, `C_VECSquareMag` at 0x801E1684). Their source files
sit in the SDK range, and one file can't be in two places, so they were reverted to `fn_`
names. `match_sdk.py` now drops any match more than 64 KB from the rest of its object's
matches.
