# 06: PC boot harness

`build/port-pc/rre_pc` boots the recompiled game on the PC: it loads `main.dol` and
the disc's system files into GameCube memory, calls the DOL entry point (`__start`),
and replaces hardware-facing SDK functions with host code (HLE).

```
src/port/pc/run.sh                       # rebuild + one boot attempt (5 s timeout, boot log)
build/port-pc/rre_pc --timeout 10 --trace-new --sys extracted/GC/sys
```

`--trace-new` prints each function the first time it runs, which works as a boot log.
On a timeout, crash, unimplemented instruction or untranslated call, the harness
prints the last 64 functions entered, with names. The full log is in
`build/port-pc/last.log`.

## Pieces

| File | What it does |
|---|---|
| `src/port/boot.c` | Loads `main.dol`; copies the disc header to 0x80000000; puts `fst.bin` and `bi2.bin` at the top of MEM1; fills in the boot info block (boot magic, 24 MB, arena, FST, bus/CPU clocks). Shared with the Vita host. |
| `src/port/hle.h` | `HLE(Name) { ... }` replaces the translated function `Name`. Translated functions are weak, so this overrides direct calls, calls inside the translated code, and `ppc_call`. Names come from the generated `rec_symbols.h`, so a typo fails to compile. |
| `src/port/hle_util.c` | Reading guest strings, and printf-style formatting of guest varargs (GPRs, then stack, plus FPRs for floats). |
| `src/port/hle_os.c` | `OSReport` and `OSPanic` go to the log; `PPCHalt` stops the run. |
| `src/port/hle_hw.c` | Hardware stubs (below). |
| `src/port/pc/main_pc.c` | PC host: arguments, timeout watchdog, crash and trace dumps, timebase from the host clock at 40.5 MHz. |
| `src/port/CMakeLists.txt` | Builds `rre_port` plus `rre_pc`; the PC build compiles the game with `REC_TRACE`. |

Runtime changes that came with this:
- **Memory map:** `PPC_PTR` now goes through a 256-entry page table keyed by the top
  address byte. MEM1 is mapped at 0x00/0x80/0xC0, hardware registers (0xCC) get their
  own 64 KB buffer, the locked cache is at 0xE0, and anything else lands in a sink.
  Before this, MMIO writes would have been masked onto low memory.
- **Overrides and tracing:** generated functions are `REC_WEAK` and start with
  `REC_ENTER(addr)`, which compiles to nothing unless `REC_TRACE` is defined.
- **Generated helpers:** `ppc2c --full` also writes `rec_symbols.h` (`REC_FN_<name>` /
  `REC_ADDR_<name>`) and `rec_names.c` (address → name, for traces).

## HLE so far

| Function(s) | Replacement | Why |
|---|---|---|
| `EXILock/Unlock/Select/Deselect/Sync/Imm/ImmEx/Dma/Probe/ProbeEx/Attach/Detach/GetState/GetID`, `__EXIProbe` | No device attached; transfers succeed at once; reads return zeros | `EXISync` polled the EXI hardware forever |
| `__OSInitMemoryProtection` | no-op | jumps through real mode with `rfi` |
| `PPCSync` | no-op | `sc` system call used only as a pipeline sync |
| `__OSInitAudioSystem`, `__OSStopAudioSystem` | no-op | drive the DSP directly; audio gets replaced later |
| `OSReport`, `OSPanic`, `PPCHalt` | host logging / stop | |

## How far it gets

After 4 iterations, the boot runs:

1. `__start` → `__init_registers`, `__init_data`, `OSInit`. The SDK prints its normal
   boot banner, with 24 MB memory and arena 0x806428A0–0x817FDF20, and version
   strings for EXI, SI, OS, DVD, PAD, VI and GX.
2. `DVDInit`, thread init (`__OSThreadInit`), SRAM init (zeroed), C++ static
   constructors (`__init_cpp`).
3. **`main` (0x80006D00)**, then the game's own start-up code: heap allocation,
   `VIInit`, `GXInit` (FIFO set up in guest memory), video configuration
   (`VIConfigure`), the first `GXCopyDisp`, `VISetNextFrameBuffer`, `VIFlush`.
4. `VIWaitForRetrace` → `OSSleepThread`. The scheduler finds no runnable thread, because
   the vertical-retrace interrupt that would wake this one never fires, so it idles
   until the 5 s timeout. That's 470 distinct functions and ~2,700 calls before the wait.

## Next: threads and interrupts

(Done: see [07-threads-interrupts.md](07-threads-interrupts.md).)

The game now needs the parts of the SDK that depend on interrupts and context
switches:
- **Threads:** `OSCreateThread`/`OSResumeThread`/`OSSleepThread`/`OSWakeupThread` and
  the scheduler switch contexts with `OSLoadContext` (`rfi`). The port needs each guest
  thread on a host thread or coroutine, with one running at a time (the GameCube is
  single-core), and a `Cpu` per thread.
- **Interrupts:** VI retrace at 60 Hz (runs `__VIRetraceHandler`, wakes
  `VIWaitForRetrace`), alarms (`OSSetAlarm`, driven by the decrementer), DVD/AI/ARAM
  completion callbacks. These need a host-side event loop that calls the guest handlers
  at safe points (between guest function calls).
- **DVD:** reads from the extracted disc files instead of the drive.
- **GX:** command FIFO → vitaGL, the big one.
