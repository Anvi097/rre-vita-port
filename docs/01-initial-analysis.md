# 01 — Initial analysis of the GameCube build

Source: your own dump, `orig/GC/R-Racing Evolution (USA).rvz`. Re-run with `tools/extract.sh`
(full disc) or `tools/bin/dtk vfs cp '<disc>:sys/' extracted/GC/sys/` (system files only).

## Identity

| Field | Value |
|---|---|
| Game ID | `GRJEAF` (USA, maker code AF = Namco) |
| `main.dol` SHA-1 | `bb303e5ada43e02c94956072ebfc1b14e3840beb` |
| `main.dol` size | 3,783,264 bytes |
| Entry point | `0x80003154` (`__start`) |
| Compiler | Metrowerks CodeWarrior, C++ with exception tables (`extab` / `extabindex`) |
| Debug stub | MetroTRK is linked in (it can be stubbed out in the port) |

## DOL sections

| Section | Address | Size |
|---|---|---|
| .init | 0x80003100 | 0x25C0 |
| extab | 0x800056C0 | 0xF74 |
| extabindex | 0x80006640 | 0x6A4 |
| .text | 0x80006D00 | 0x29FDF0 (~2.6 MB of code) |
| .ctors / .dtors | 0x802A6B00 / 0x802A6C80 | 0x170 / 0x10 |
| .rodata | 0x802A6CA0 | 0x67023 |
| .data | 0x8030DCE0 | 0x88B38 |
| .bss | 0x80396840 | 0x2930B0 (~2.6 MB) |
| .sdata / .sbss | 0x80629900 / 0x8062B200 | 0x18F9 / 0xD25 |
| .sdata2 / .bss2 | 0x8062BF40 / 0x80632880 | 0x693A / 0x18 |

`_SDA_BASE_` = 0x80631900 and `_SDA2_BASE_` = 0x80633F40. These matter for resolving
`r13`/`r2`-relative accesses.

The game's own code starts at `main` (0x80006D00) and runs up to roughly 0x8025D874, where
the SDK's `PPC*` / `OS*` functions begin. That is about **2.3 MB of game code** plus about
0.3 MB of SDK and runtime code.

## Dolphin SDK libraries (all build `0x2301`, April 2003)

OS, EXI, SI, VI, PAD, DVD, GX, AI, AR, ARQ, AX, DSP, CARD.

Not found by version string: MTX, GD, AXFX, mix, sp, seq, syn, THP. MTX and GD don't carry
version strings, so they probably are linked in and still need finding by signature.

**For the port:** every one of these gets a Vita version in `src/port/`. GX and AX are the
big ones. CARD becomes save files on `ux0:`. AR/ARQ (the 16 MB audio RAM) becomes a plain
block of memory.

## Middleware: CRI (important)

The game uses CRI Middleware (June 2003 builds):

- **ADXF / AFS:** file archives. `MOVIE.AFS` is an AFS archive.
- **ADXT / ADXGC:** streaming ADX audio (music and voice).
- **Sofdec (SFD, MPV, MPS, DCT, SFH, SFX, SUD, CFT):** FMV playback. `ENDING.SFD` is a Sofdec movie.

We can't use CRI's own code on the Vita, so the port replaces these at the API level
(`ADXT_*`, `ADXF_*`, `mwPly*`) with open implementations:
- AFS is a simple, well-documented archive format.
- The ADX audio codec is documented and has open decoders.
- SFD files are MPEG-PS: MPEG-1 video plus ADX audio. A small MPEG-1 decoder such as `pl_mpeg`
  plus our ADX decoder covers them.

## Disc contents

| File | Size | Probably |
|---|---|---|
| `RGCUSA.DAT` | 175 MiB | Main game data archive (courses, cars, UI). Format still to be worked out. |
| `MOVIE.AFS` | 533 MiB | CRI AFS archive of movies |
| `ENDING.SFD` | 236 MiB | Ending movie (Sofdec) |
| `BGM_DSP.DAT` | 199 MiB | Music, probably GameCube DSP-ADPCM |
| `RADIODSP.DAT` | 45.8 MiB | Radio/voice chatter, DSP-ADPCM |
| `ENV_DSP.DAT` | 17.3 MiB | Environment sound effects, DSP-ADPCM |
| `opening.bnr` | 6.34 KiB | GameCube banner |

The code refers to per-course files such as `%s/okCourseModel.bin`, `%s/okMapClip.bin` and
`%s/Event.bin`, so `RGCUSA.DAT` probably contains a directory tree.

## RTTI / C++ structure

The game was built with RTTI on, so class names survive. The namespaces we've seen so far
hint at its structure:

- `Ng::` engine core (`CJob` looks like the task/job system)
- `System::` main loop, loading, game mode, save data
- `Car::` cars (`CMycar` is the player's car)
- `CamCtrl::` cameras
- `Sequence::` game flow, replays, save data
- `Select::` menus

The class names, plus the exception tables, give us named vtables and function boundaries.
That should speed up the analysis a lot.

## Next steps

1. Set up a decomp-toolkit project (`config/GRJEAF/config.yml`, `symbols.txt`, `splits.txt`)
   and run `dtk dol split` to get every function boundary.
2. Apply SDK signatures to name the SDK functions, including the MTX/GD/GX helpers that
   weren't detected here.
3. Work out the `RGCUSA.DAT` container format and write an extractor in `tools/`.
4. Start the `src/port/` layer, with OS/DVD/PAD first so the game's startup can run on the Vita.
