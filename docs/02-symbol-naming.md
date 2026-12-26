# 02: Symbol naming

Status of naming the 8,060 functions dtk found in `main.dol`.

| Pass | Named functions |
|---|---|
| dtk built-in analysis (runtime, OS, TRK, some SDK) | 299 |
| `tools/sig/strnames.py` (string references) | +26 |
| `tools/sig/match_sdk.py` (SDK signature matching) | +501 |
| **Total** | **826 / 8,060** |

In the SDK/runtime range (0x8025D874–0x802A6038): **772 of 1,249 named**.

## Pass 2: SDK signature matching (`tools/sig/match_sdk.py`)

Reference: [doldecomp/dolsdk2004](https://github.com/doldecomp/dolsdk2004) (April 2004
SDK, `SDK_REVISION=0`), compiled with CodeWarrior GC/1.2.5n. Both are downloaded locally
and git-ignored (`tools/ext/`, `tools/bin/compilers/`).

```
tools/sig/build_sdk.sh                    # compile 139 SDK sources -> build/sdk/
python3 tools/sig/match_sdk.py            # dry run -> build/match-sdk-report.md
python3 tools/sig/match_sdk.py --apply
tools/bin/dtk dol split config/GRJEAF/config.yml build/GRJEAF
```

How the match works: each reference function is compared word by word against every
same-sized function in `main.dol`, with relocated bits masked (REL24 branch targets,
ADDR16 halves, SDA21 offsets). A match has to be unique both ways. Names then spread
through `bl` relocations of the matched functions to the functions they call.

Results: 1,741 reference functions, 562 direct matches, 103 more named through calls.
**501 new names**. The 162 functions that already had names all agree, with no
conflicts, which is a good sign the matches are correct.

New names by library: GX 111, CARD 66, OS 44, AX 36, DVD 33, SI 25, AXFX 22, AI 18,
VI 15, MTX 12, DSP 12, AR 11, PAD 7, MIX 7, plus 75 named through calls.

Skipped: two different functions both match `HandleReverb` (a static function in two
AXFX reverb objects), so both stay unnamed for now.

Build notes:
- The Windows compiler runs through WSL interop, but it fails with exit 53 ("network path
  not found") when run from a `\\wsl.localhost` path. `build_sdk.sh` therefore stages
  everything into `%TEMP%\rre-vita-sdkbuild` (override with `RRE_WINBUILD`).
- The compiler reads stdin, so it's run with `< /dev/null` to keep the file loop intact.

What's left unnamed in the SDK range (477): functions whose code changed between
2003 and 2004, the parts of GX/VI the decomp hasn't finished, and the C runtime (MSL)
and MetroTRK code, which dolsdk2004 doesn't include.

## Pass 1: string references (`tools/sig/strnames.py`)

SDK and CRI code put their own function names in error strings. The tool follows each
function's address calculations (lis/addi/ori chains, the string-pool base pattern,
r13/r2 small-data) to the strings it references. It names the function when exactly one API
name points at it and no other function references that name.

```
python3 tools/sig/strnames.py           # dry run -> build/strnames-report.md
python3 tools/sig/strnames.py --apply   # rename fn_* in config/GRJEAF/symbols.txt
tools/bin/dtk dol split config/GRJEAF/config.yml build/GRJEAF
```

Named so far:

- **CRI ADX:** `ADXB_DecodeHeader`, `ADXB_DecodeHeaderAdx`, `ADXT_Pause`, `ADXT_GetErrCode`,
  `ADXT_SetSvrFreq`, `ADXT_Get/SetOutVol`, `ADXT_Get/SetOutPan`, `ADXT_GetNumChan`,
  `ADXT_GetSfreq`, `ADXT_GetNumSmpl`, `ADXT_GetStat`, `adxt_stat_decinfo`, `adxt_trap_entry`,
  `adxstmf_stat_exec`, `ADXF_Stop`
- **CRI other:** `LSC_Create`, `LSC_ExecServer`, `SFX_CnvFrmArgb8888`
- **SDK:** `OSCheckHeap`, `DVDReadAsync`, `DVDRead`, `DVDSeek`, `VIConfigure`, `DSPInit`

The CRI library sits at roughly **0x8020xxxx–0x8022xxxx**, ending just before the SDK
starts at 0x8025D874.

**Ambiguous (13):** these CRI functions inline other functions' parameter checks, so one
function references several API names (for example, `fn_8021B1E0` references both
`ADXT_Create` and `ADXT_ExecHndl`). They need a look at the disassembly; the full list
is in `build/strnames-report.md`.

**File boundaries found:** `dvdfs.c` (0x80269638–0x80269BF0), `dvd.c` (0x80269E58, 0x8026A950),
and `vi.c` (0x8026DAD4). These go into `splits.txt` when the SDK objects are drawn.

## Why this only gets us so far

Release builds of the SDK contain very few strings, so string references can't name most of
it. Naming GX, AX, PAD, CARD, MTX and the rest properly needs **signature matching**: compile
the SDK library code with the same CodeWarrior version, then compare each compiled function's
bytes (with relocations masked) against `main.dol`. Next steps:

1. Get the CodeWarrior compiler builds used by GameCube decomps and a public, decompiled copy
   of the Dolphin SDK source, then build signatures for SDK build `0x2301`.
2. Write a matcher that hashes each function's instructions with relocations masked, matches
   them against those signatures, then spreads names to callers and callees.
3. Do the CRI middleware by hand, starting from the names above and the call graph.
