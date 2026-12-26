# 08: Controller input

Controller 1 now reaches the game. `PADRead` is answered from a host input layer
instead of the SI (serial interface) hardware. That gets the game past its per-frame
memory-card check, and it responds to button presses.

```
# scripted presses: BUTTONS@FRAME[+FRAMES]; frames count VI retraces since boot
src/port/pc/run.sh --timeout 25 --trace-new --press START@200 --press A@260
# interactive: key taps from the terminal (each holds the button 8 frames)
build/port-pc/rre_pc --timeout 0 --keys
```

## Pieces

| File | What it does |
|---|---|
| `src/port/input.h` | `RrePad`: GameCube buttons (`GC_*` bits), main stick and C-stick (±100), analog triggers (0–255). Each host implements `rre_input_read(chan, &pad)`. |
| `src/port/hle_pad.c` | `PADRead` fills the game's `PADStatus[4]`: controller 1 connected, the rest `PAD_ERR_NO_CONTROLLER`. A fully pulled trigger also sets the L/R click bit, and A/B set their analog bytes. `PADInit`/`PADReset` report success; `PADControlMotor` (rumble) does nothing. |
| `src/port/pc/input_pc.c` | `--press` scripts (names `A B X Y Z L R START UP DOWN LEFT RIGHT`, `SUP SDOWN SLEFT SRIGHT` for the stick, combined with `\|`) and `--keys` terminal taps: Enter=START, z=A, x=B, a=X, s=Y, q=L, w=R, e=Z, arrows=d-pad, i/j/k/l=stick. Button changes are logged as `input: frame N buttons XXXXX`. |
| `src/port/vita/input_vita.c` | `sceCtrl` mapping for the Vita build: Cross=A, Square=B, Circle=X, Triangle=Y, Select=Z, Start=START, L/R=triggers, d-pad, left stick=main stick, right stick=C-stick, with a deadzone. |

## Naming the PAD functions

The PAD library in this DOL differs from the dolsdk2004 source, so signature
matching only named its callbacks. The unnamed functions between them were
identified by their place in `Pad.c` and by what they call, and are now named in
`config/GRJEAF/symbols.txt`:

| Address | Name | Evidence |
|---|---|---|
| 0x8026EC74 | `PADOriginUpdateCallback` | between `PADOriginCallback` and `PADProbeCallback` |
| 0x8026F138 | `PADReceiveCheckCallback` | after `PADTypeAndStatusCallback`; `SITransfer`, `OSSetWirelessID` |
| 0x8026F26C | `PADReset` | `SIGetTypeAsync`, `SIDisablePolling`; called from the game's pad code |
| 0x8026F36C | `PADInit` | `OSRegisterVersion`, `OSRegisterResetFunction`, `PADSetSpec`, `SIRefreshSamplingRate` |
| 0x8026F584 | `PADRead` | `SIGetResponse` ×2, `SIGetStatus`, `SIIsChanBusy`; called every frame by the game's pad wrapper (`fn_801FB114`) |
| 0x8026F930 | `PADControlMotor` | `SISetCommand`, `SITransferCommands` |
| 0x8026FD1C | `SPEC2_MakeStatus` | after `SPEC1_MakeStatus` |

## Where it stands

With START at 200 and A at 260:

- The `CARDProbeEx` polling stops: the memory-card check is passed.
- New game code runs right after the A press (frames 268–292) and after START
  (frame 322). Another `RGCUSA.DAT` read follows (64 KB), and more new code at frames 871–909.
- After that the frame loop renders and waits each frame. Further presses run no new
  code. Without a picture it isn't clear whether this is a menu waiting for a
  particular input, or a screen waiting on something else. The game started an AX
  voice at frame 112, and AX frames don't advance yet.

PC debug builds now log every disc read (`dvd: read RGCUSA.DAT +offset, size -> addr`).

## Next

Done in [09-renderer.md](09-renderer.md): the screen can now be seen. Earlier note:
the bottleneck is now seeing the screen. A GX renderer (command FIFO → OpenGL on PC,
vitaGL on the Vita) would show where the game is, and make input testing meaningful.
Driving AX frames from a host audio clock is the other candidate blocker.
