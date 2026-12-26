# 04: PowerPC → C recompiler, proof of concept

`tools/recomp/ppc2c.py` statically translates Gekko (PowerPC 750CL) functions from
`main.dol` into C. Each function becomes `void f_XXXXXXXX(Cpu *c)`, which works on a
register-state struct and on big-endian GameCube memory through
`tools/recomp/runtime/ppc_runtime.h`. Branches inside a function become `goto`, `bl`
becomes a direct C call, `blr` becomes `return`, and indirect calls go through
`ppc_call()`, a binary search over a generated address → function table.

Generated C is derived from the game's code, so it's written to `build/recomp/`
(git-ignored) and never committed. Only the tool, runtime and tests are in git.

```
python3 tools/recomp/ppc2c.py --stats                          # coverage over the whole game
python3 tools/recomp/ppc2c.py -o build/recomp/x.c strlen ...   # roots + everything they call
python3 tools/recomp/ppc2c.py --no-closure -o ... 0x80006D00   # just these functions
tools/recomp/run_poc.sh                                        # translate, test on host, cross-compile
tools/recomp/run_poc.sh --game 0x800... 0x800...               # also compile game functions for Vita
```

## Results

### Instruction coverage (whole `main.dol`)

| | First PoC | With paired singles |
|---|---|---|
| Functions | 8,060 | 8,060 |
| Instructions | 688,374 | 688,374 |
| Unsupported | 3,943 (0.57%) | **52 (0.01%)** |
| Functions with no unsupported instructions | 7,612 | **8,039** |
| ...of which game + CRI code | 6,383 / 6,788 | **6,788 / 6,788** |

Every game and CRI function now translates fully. The 52 that remain are OS-level
instructions inside SDK code the Vita layer replaces: `mfsr`/`mtsr` (16 each),
`rfi` (11), `twi` (4), `sc` (3) and `mcrxr` (2).

The tool found 4,714 code addresses stored in data: jump tables, vtables and callbacks.
Jump-table targets become labels, and `bctr` becomes a `switch` over them.

### Correctness: differential test on the game's own C runtime

`tools/recomp/test/test_libc.c` loads `main.dol` into emulated memory, runs translated
copies of the game's `strlen`, `strchr`, `memchr`, `memset` (+ `__fill_mem`),
`memmove`, `memcpy`, `__div2u` and `__mod2u` (13 functions, 459 instructions) on
random inputs, and compares the results with the host C library:

```
strlen         3000 checks  ok
strchr         3000 checks  ok
memchr         3000 checks  ok
memset         3000 checks  ok
div2u/mod2u   40000 checks  ok
memmove        5859 checks  ok
memcpy         2881 checks  ok
total: 60740 checks, 0 failures
```

These exercise every load/store width and update form, signed and unsigned compares,
conditional branches, CTR loops, rotate-and-mask, the carry chain
(`addc`/`adde`/`subfc`/`subfe`/`addze`), `cntlzw` and 64-bit register-pair
conventions.

### Paired singles

The Gekko's 2-wide float SIMD is modelled as `f[n].d` (ps0) and `ps1[n]`.
Arithmetic rounds each result to single precision; both halves are computed into
temporaries before being written, so `frD` can safely alias any input.
`psq_l`/`psq_st` (and the `u`/`x`/`ux` forms) go through `PSQ_L`/`PSQ_ST` in the
runtime, which apply the GQR rules: float/u8/u16/s8/s16 types, signed 6-bit scales,
clamping and truncation on store, and `W=1` (one value, `ps1 = 1.0` on load).
Addresses at 0xE0000000 go to a separate 16 KB locked-cache buffer (`dcbz_l`
targets it too).

`tools/recomp/test/test_ps.c` runs the game's own matched paired-single library
(`PSMTXIdentity`, `PSMTXConcat` including aliased output, `PSMTXTrans`, `PSMTXScale`,
`PSMTXMultVec`, `PSVECSubtract`, `PSVECDotProduct`, `PSVECNormalize`) against plain
float maths, and checks quantised loads/stores against worked examples:

```
PSMTXIdentity     100 checks  ok
PSMTXConcat      5000 checks  ok
PSMTXTrans/Scl   4000 checks  ok
PSMTXMultVec    15000 checks  ok
PSVEC sub/dot/norm  35000 checks  ok
psq quantise        8 checks  ok
total: 59108 checks, 0 failures
```

`ps_res`/`ps_rsqrte` (and `fres`/`frsqrte`) return exact results, where the hardware
returns estimates. Code that refines them with Newton steps, like `PSVECNormalize`,
lands on the same answer within float precision.

### Vita build

The translated runtime functions and `ppc_runtime.c` cross-compile cleanly with
`arm-vita-eabi-gcc -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard`.

As a game-code sample, the first 500 game functions after `main` (41,650 instructions,
12 with jump tables) translate into 3.1 MB of C. That compiles for the Vita into a
709 KB object, with only the 354 `psq_l`/`psq_st` sites left as `ppc_unimpl` calls.

## What the PoC doesn't do yet

- **Paired-single speed:** done for correctness, using scalar doubles. Mapping pairs
  to NEON `float32x2_t` and caching dequantisation scales is a later optimisation.
- **Build time:** solved by the full-game pipeline (`--full`, chunked files, parallel
  CMake/Ninja). See `docs/05-full-build.md`.
- **Performance:** every register lives in the `Cpu` struct, so values go through
  memory. Easy wins later: cache `c->r[n]` in locals within a function, skip CR
  updates nobody reads, and translate CR bits that are only used by the next branch
  straight into C conditions.
- **Mid-function entry points:** solved. The 7 direct calls that land mid-function each
  get their own C entry function (see `docs/05-full-build.md`).
- **Memory:** 32 MB flat buffer with addresses masked to 25 bits. ARAM (the 16 MB audio
  RAM, reached through DMA) and the locked cache (0xE0000000) are not modelled yet.
- **Hardware:** writes to GX FIFO / PI / VI / DSP registers (0xCC00xxxx) currently go to
  plain memory. The port replaces the SDK functions that touch them, so translated
  game code never reaches the hardware directly.
