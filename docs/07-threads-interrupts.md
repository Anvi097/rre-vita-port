# 07: Threads, interrupts and devices

The PC harness now runs the game's frame loop. Guest threads switch, and VI retrace,
alarms and device interrupts are delivered. The disc, ARAM and GPU sync answer the SDK
the way the hardware would. Boot reaches the memory-card check, which runs every frame,
and stops there for now. The game is waiting for a controller, and with no renderer yet
there is nothing to see.

```
tools/extract.sh                                  # now also extracts the disc's files/ (~1.2 GB)
src/port/pc/run.sh --timeout 20 --trace-new       # [new] lines carry the frame they first ran in
build/port-pc/rre_pc --selftest                   # thread self-test at main, then the game
```

## Safe points

Translated code can't be interrupted at arbitrary instructions, so the runtime gets
**safe points**: every function entry (`REC_ENTER`) and every backward branch
(`REC_LOOP`, about 5,100 loops) counts down `ppc_poll_budget`. Every 2,000 safe
points, `ppc_poll()` runs. It checks the clock and delivers whatever is due, but only
if the guest has `MSR[EE]` set, as on the hardware. Loop safe points are what let busy-wait
loops like `while (RunQueueBits == 0);` in the SDK's idle loop see interrupts. The
default `ppc_poll` in the runtime is a no-op, so the differential tests are unaffected.
They still pass, with 57,917 and 59,108 checks.

## Threads (`src/port/hle_sched.c`)

The SDK's whole scheduler runs as translated code: run queues, priorities,
`SelectThread`, sleep and wakeup, mutexes and messages. Only the two context primitives
underneath it are replaced:

| SDK | Port |
|---|---|
| `OSSaveContext(ctx)` | binds `ctx` to the host fiber that is running; returns 0 |
| `OSLoadContext(ctx)` | resumes the fiber bound to `ctx`; if there is none, starts a new fiber at `ctx->srr0` with the context's registers (a thread's first run) |
| `OSInitContext(ctx, pc, sp)` | as the SDK does, and also retires a stale fiber still bound to `ctx` |

Each guest thread runs on its own host thread (a pthread "fiber") with its own `Cpu`.
A baton (one mutex, one condition variable per fiber) lets only one run at a time,
like the single-core Gekko. A fiber that switched away is blocked inside its
`OSLoadContext` call in `SelectThread`. When it is resumed it returns from there,
which has the same effect as the SDK's "OSSaveContext returned 1" path. pthreads also
exist on the Vita, so the same code serves both.

**Self-test** (`--selftest`, `src/port/selftest.c`): at `main`, the game's own SDK
functions create a priority-8 thread that runs `OSReport` and exits. They then create
one that sleeps on a queue and is woken. All seven checks pass: switch counts, thread
states, and the message printed from the guest thread. The game itself hasn't created
a thread yet by the point boot reaches.

## Interrupts and exceptions

Delivery runs the SDK's own handlers on the current fiber. `deliver()` saves the CPU
state, calls the handler with `(exception, OSGetCurrentContext())` on a fresh stack
area, and restores the state afterwards. The SDK handlers end with
`OSLoadContext(context)`, which the port turns into a `longjmp` back to the safe point.
They also call `__OSReschedule()`, so a woken higher-priority thread takes over exactly
as on hardware.

| Source | How |
|---|---|
| VI retrace | 59.94 Hz from the host clock; sets VI `DI0` and PI `0x100`, then `__OSDispatchInterrupt` → `__VIRetraceHandler` |
| Alarms | `PPCMtdec` (HLE) arms a host deadline; when due → `DecrementerExceptionCallback` |
| Devices | `rre_raise_pi(bits)` queues PI interrupt bits; each is dispatched on its own through `__OSDispatchInterrupt`, which respects the SDK's interrupt masks |

When there's no current thread (the SDK idle loop), `ppc_poll` sleeps until the next
event instead of spinning. Over a 20-second run the harness is idle about 98% of the time.

## Devices

| Device | Emulation |
|---|---|
| **DVD** (`dvd.c`) | At each safe point, a DI command the SDK started (`DICR.TSTART`) is carried out at once and the DI "transfer complete" interrupt is raised. Disc offsets map to `extracted/GC/sys/*` and `files/*` through the FST, so reads, disc ID, inquiry and seeks work for every code path, including reads the SDK delays with alarms. |
| **ARAM** (`hle_ar.c`) | 16 MB host buffer. `ARStartDMA` copies instantly and raises the ARAM interrupt, so ARQ callbacks run. `__ARChecksize` reports 16 MB, writing the size statics at their small-data offsets, which are read off this DOL's code. |
| **GX sync** (`hle_gx.c`) | No GPU yet: `GXSetDrawDone` and `GXSetDrawSync(token)` run the original, then raise PE finish / PE token straight away. |
| **AX** (`hle_hw.c`) | The DSP isn't emulated: `__AXOutInitDSP` and `__AXNextFrame` are skipped, and the rest of AX initialises. No AI DMA interrupts are raised yet, so AX frame callbacks don't run. |
| **EXI** | No devices: the memory card reports "no card". |
| Misc | `DCFlushRange` and `DCStoreRange` (end in `sc`), and `__AI_SRC_INIT` (polls the AI counter), are no-ops |

## Calling the original from an override

`ppc2c` now also emits `o_XXXXXXXX`, a strong alias of each translated body, and
`REC_ORIG_<name>` in `rec_symbols.h`. An override can then add behaviour around the
original:

```c
HLE(GXSetDrawDone) { HLE_ORIG(GXSetDrawDone)(c); rre_raise_pi(PI_PE_FINISH); }
```

## Where it stands

- Boot gets through OSInit, DVD/AX/AR/ARQ/SI/PAD/VI/GX init, 9 disc reads (1.2 MB),
  and about 1,200 distinct functions in the first 155 frames.
- Then it settles into a per-frame loop: `CARDProbeEx` on both slots (no card), the
  frame's GX work, then `VIWaitForRetrace`. That's the "no memory card" check, which
  waits for a controller button.

## Next

1. **Controller input (PAD/SI):** answer SI polling with a standard controller, fed
   from the keyboard on PC and from `sceCtrl` on the Vita. That gets past the
   memory-card screen.
2. **GX → renderer:** decode the command FIFO the game writes, and draw with OpenGL on
   PC and vitaGL on the Vita, so there is something to look at.
3. **Audio:** drive AX frames from the host audio clock and mix voices on the host.
4. **Memory card:** a file-backed card (CARD API HLE), so saves work.
