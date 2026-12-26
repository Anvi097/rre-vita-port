# 05: Full-game build pipeline

The whole of `main.dol` is translated to C and built as one static library,
`librre_game.a`, for the Vita (and for the host, where the tests run).

```
tools/recomp/build_full.sh            # translate + Vita build + host build + tests
tools/recomp/build_full.sh vita       # Vita only
REC_OPT=-O1 tools/recomp/build_full.sh   # faster build, slower code
```

Steps:
1. `python3 tools/recomp/ppc2c.py --full build/recomp/full` translates every function
   into `rec_XXXXXXXX.c` files of about 3,000 instructions each (`--chunk`), plus
   `rec_funcs.h` (one prototype per function), `rec_table.c` (the address → function
   table `ppc_call` uses) and `sources.txt`.
2. `tools/recomp/CMakeLists.txt` builds those files plus the runtime into `rre_game`,
   using the VitaSDK toolchain file for the Vita, with Ninja running every core.
   Host builds also link `rec_test_libc` and `rec_test_ps` against the full library.

All generated code is in `build/` (git-ignored).

## Mid-function entry points

Only 7 direct calls in the whole game land partway into a function. 6 go into
CodeWarrior's `__save_fpr`/`__restore_fpr` (the `_savefpr_NN`/`_restfpr_NN` labels)
and 1 into a game function at 0x8018F6D0. `find_entries()` finds them, and each gets
its own C function translated from the entry address to the end of its owning
function, so those calls are now direct calls too.

## Results

| | |
|---|---|
| Functions translated | 8,060 + 7 entry points |
| Instructions | 688,462 |
| Unsupported | 52, all OS-level instructions in SDK code (`mfsr`/`mtsr`, `rfi`, `twi`, `sc`, `mcrxr`) |
| Generated C | 211 files, 47 MB, translated in ~5 s |
| **Vita build** (`-O2`, 12 jobs) | **`librre_game.a`, 17.6 MB, 465 s** (~90 CPU-minutes), no errors |
| Host build (`-O1`, 12 jobs) | 43 s |
| Tests against the full host library | `rec_test_libc` 57,917 checks, `rec_test_ps` 59,108 checks, **0 failures** |

The tests now go through the full dispatch table and the chunked files, so they
also confirm that the cross-file prototypes and `ppc_fn_table` are consistent.

Build time: `-O2` costs about 10× as much as `-O1` on this code (long functions full
of `goto`s and inlined memory helpers). During development, `REC_OPT=-O1` keeps a full
Vita rebuild to under a minute. Use `-O2` for release builds and performance tests.
Ninja only rebuilds files whose generated C changed.

## Next

The library has no host program yet: nothing calls `f_80006D00` (`main`). The next
step is a minimal Vita app that:
1. allocates the 32 MB GameCube memory and loads `main.dol` into it, from a copy the
   user dumped and installed;
2. sets up the boot environment the SDK expects (stack, `r2`/`r13`, arena bounds, the
   boot info block at 0x80000000);
3. replaces the SDK functions with Vita versions or logging stubs, starting with OS
   (heap/arena, threads, alarms), DVD (reading from the extracted disc files) and VI
   (frame timing). This needs a way to override a translated function, e.g. weak
   symbols or a patch table in `ppc2c`;
4. calls `main` and logs how far it gets.

## Constants and square roots

Two passes in `ppc2c.py` make the game's maths cheaper everywhere with the same results
(`REC_FOLD_CONST=0` turns both off):

- **Constants.** Float loads from `.sdata2` (read-only, relative to r2) become C literals:
  19,470 of them. With `RRE_HLE_CHECK=1` the PC build also checks that nothing writes there.
- **Square roots.** The compiler's `sqrtf` is an estimate and three Newton steps in double
  precision. For a single-precision input the result is exactly the rounded square root
  (compared for every mantissa and both exponent parities), so it becomes `sqrtf`: 420 of
  455 places. The others have an input not known to be single precision.

`hle_math.c` has native versions of small routines the race physics calls all the time
(`fn_8000C738`, `fn_80195CC4`, `fn_8000C348`, `fn_80202B60`), the angle of a vector
(`fn_801951B0`, `fn_80195540`), the test for a point on a face of the track (`fn_801145B8`),
the search for a car's place on the course (`fn_8010D44C`), a sound list (`fn_8020AE20`)
and the unpacker of streamed data (`fn_80022894`). Physics must keep every bit:
the attract demos replay recorded driving.

## Private registers

The EABI has a function save r14-r31 and f14-f31 on its stack before using them. The
translator used to do that literally: Cpu struct to the game's stack, byte-swapped, and
back, with the function's own values in the struct. Where a function certainly saves a
register before any other use, restores it on every way out and touches the saved copy
nowhere else, its own values now live in C locals that calls don't affect, the struct
keeps the caller's value, and the saves and restores are gone (`private_saves` in
`ppc2c.py`; about 14,000 registers, all but some 100 functions). The Vita's translated code became 12% smaller, and
some of the busiest physics functions 30-45%. `REC_PRIVATE=0` turns it off.

`tools/recomp/test/race_cmp.py` checks that a race still runs the same: it compares memory
dumps of the attract demo's race (recorded driving) from several runs of the old and the
new build. In 1,200 passes no difference
stayed and grew, as one in the physics would. At the last dump 84 words differed, all on
two pages near the game's stacks. At passes 600 and 800 some buffers elsewhere differed too (up to
2,400 words) and matched again by pass 1,000; runs of one build differ from each other by
at least as much there.

## Registers nobody reads (live.py)

Functions keep registers in C locals and store them in the `Cpu` struct at calls and
returns. Storing everything they had changed meant 42,000 stores at returns alone, nearly
all for values no caller looks at, and it kept the work behind those values alive.
`live.py` works out, over the whole program, which scratch registers each function reads
and which of those it leaves something reads; the rest aren't stored. The rules and what
they rest on are at the top of the file. With `--full` only; `REC_LIVE=0` gives the old
output.

- **Native code** may read, of the scratch registers, the arguments the original reads,
  argument registers it names itself (`c->r[3]`-`r[10]`, `c->f[1]`-`f[8]` in the body of
  the replacement), and after calling a translated function its result (r3, r4, f1). A
  replacement that needs more must be told to `live.py`.
- **Testing**: `REC_LIVE=poison` stores garbage for every value left out. The attract
  demo's race (`RRE_RACE_DUMP`, `race_cmp.py`) runs the same with it. Compare with several
  runs of each build: some effects fall one step earlier or later by timing alone, also
  with the same code at another optimisation level.

Also part of `REC_LIVE`: calls to the seven emptied debug prints (544 of them, 20
instructions each once inlined) are left out, and `fold_sqrt` follows every definition that
reaches a square root instead of only one in the same block.
