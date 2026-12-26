# 12: The Vita app

The port now builds as an installable Vita app: `build/port-vita/rre-vita.vpk`
(title ID `RREV00001`). It runs the same code as the PC harness:
- the recompiled game (all 8,208 functions);
- the HLE layer, the thread scheduler and the DVD emulation;
- the GX decoder on a GPU thread with the OpenGL renderer, through vitaGL;
- the audio mixer, through `sceAudioOut`.

**Not yet run on hardware.** It builds and links cleanly. The first run on a real
Vita is the next step, and some fixes are expected (see below).

## Building

```
cmake -S src/port -B build/port-vita -G Ninja -DCMAKE_TOOLCHAIN_FILE=$VITASDK/share/vita.toolchain.cmake
ninja -C build/port-vita          # -> build/port-vita/rre-vita.vpk
```

Needs VitaSDK with vitaGL, vitashark, mathneon and SceShaccCgExt. The bubble icon
is plain generated lettering (`tools/make_icon.py`), with no game artwork.

## Installing and running

1. **Install the VPK** with VitaShell.
2. **Shader compiler.** Make sure `ur0:data/external/libshacccg.suprx` exists. vitaGL compiles shaders at run time with the system's shader compiler, which you extract from your own console's firmware with ShaRKF00D. The app tells you if it's missing.
3. **Game data.** Copy your disc's plain ISO to `ux0:data/rre/`, under any name, or the
   extracted disc's folders (they are used first if both are there):
   ```
   ux0:data/rre/sys/     main.dol, boot.bin, bi2.bin, fst.bin, apploader.img
   ux0:data/rre/files/   the disc's files
   ```
4. **Launch.** The log goes to `ux0:data/rre/log.txt`, and to the debug output, e.g. through a kernel logging plugin. The first time a shader is needed, the game stops for 0.3-2 s while it compiles. Its settings are added to `ux0:data/rre/shaders.bin`, and every later start compiles the remembered ones first, behind a progress bar (about 0.7 s each, 20-25 s for what one race uses). Delete the file to start over.

## Settings

`ux0:data/rre/vertex_jobs.txt` (optional, read at start-up): with a 0 in it, the third
core takes no part in preparing the picture's vertices (src/port/gx/gx_jobs.c).

`ux0:data/rre/sound_thread.txt` (optional, read at start-up): where the game's own
sound driver runs. 1 (the default): beside the mixer on the third core during races;
0: on the game's core, as before; 2: always beside the mixer.

`ux0:data/rre/race_draw_every.txt` (optional, read at start-up): a number from 1 to 4.
Races then draw only one pass of the game's main loop out of that many. The game moves a
race by exactly 1/60 s per pass, however long the pass takes, so on the Vita races run in
slow motion; a pass without drawing is shorter, so `2` makes the race itself faster and
the picture choppier. With `1` every pass is drawn. Without the file a pass leaves its
drawing out when the GPU is still expected to be busy with the last picture at the pass's
end (the game would drop that picture anyway), so races run faster with the same pictures
shown. It is also left out while the race is behind real time, which keeps races at full
speed with a few pictures less. The log's "status: race" lines show the passes per second. See `hle_race.c`; on the PC, `RRE_RACE_DRAW=N`.

`ux0:data/rre/resolution.txt` (optional, read at start-up): a number from 1 to 3, in
quarter steps (`1.25`, `1.5`, ...). The 3D picture is drawn at that many times the game's
resolution in each direction, then scaled to the screen. Races are drawn at 512x448 and
stretched to 725x544, which leaves edges jagged and fences, crowds and distant scenery
broken up; `1.25` draws them at 640x560, about the screen's own size, and `2` at 1024x896.
It costs the graphics chip the scale squared in pixels (about 1.6 times at `1.25`, four
at `2`), and more memory for the picture and its copies: at `2` the graphics chip, not
the game, limits races to about 5 pictures a second. Without the file, or with `1`, the
game's own resolution. The log's "gx-gl: drawing at" line shows the scale in use. On the
PC, `RRE_SCALE=N`.

`ux0:data/rre/movies.txt` (optional): `0` shows the movies as the game draws them. Without it
each movie picture is smoothed on the GPU: colour steps, the edges of the 8x8 compression
blocks, and uneven pixels at drawing scales other than 1 (gx_gl.c, `movie_texture`).

`ux0:data/rre/mipmaps.txt` (optional): `0` turns off the textures' mip levels. They are
on without the file: smaller copies of each smoothly filtered texture, made at upload, are
used far away, so distant fences, crowds and signs don't shimmer into noise (and the
graphics chip reads less memory). The game itself has them for almost none of its race
textures; on a television the blur hid the noise. The log's "gx-gl: drawing at" line says whether
they are on. On the PC they are off unless `RRE_MIPMAPS=1`.

`ux0:data/rre/filter.txt` (optional, read at start-up; Select + L in the game switches it
and saves it): `none` or `crt`. `crt` is a filter on the picture as it reaches the
screen, one cheap pass for the graphics chip: it darkens every other screen row like a
television's lines (the picture is a little darker). It helps most at `1` or `1.25`,
where the game's pixels are stretched to the screen. The log's "gx-gl: screen filter"
line shows the one in use. On the PC, `RRE_FILTER=crt`.

The game keeps the Vita awake: the screen doesn't dim or turn off, and the system doesn't sleep, while it runs.

## Controls

| Vita | GameCube |
|---|---|
| Cross / Circle / Square / Triangle | A / B / Z / Y |
| Select | X |
| Start | START |
| L / R | L / R triggers (fully pulled) |
| Left / right stick | Main stick / C-stick |
| D-pad | D-pad |
| Select held + L | Screen filter on or off: crt, none (not passed to the game) |

## How the host is put together

| File | |
|---|---|
| `vita/main_vita.c` | Sets the clocks (CPU 444, bus 222, GPU 222 MHz) and checks the data. Loads the DOL, starts the DVD, audio, scheduler and GPU thread, then calls the game's entry point on the main thread (8 MB stack). Provides the timebase (process clock × 40.5), logging and exit. |
| `vita/gl_vita.c` | Starts vitaGL on the GPU thread (960×544). Shows each display copy scaled to 4:3 (725×544, centred). The error message box is used before the game starts. |
| `vita/audio_vita.c` | A ring buffer (about 128 ms) feeds an output thread on a 32 kHz BGM port, so no resampling is needed. On underrun it plays silence; when the buffer is full, new frames are dropped. |
| `vita/input_vita.c` | Controls (from [08-controller-input.md](08-controller-input.md)). |

Memory:
- **Extended memory mode** (`ATTRIBUTE2=12`), with a 192 MB C heap for guest RAM (32 MB), ARAM (16 MB), decoded textures and buffers.
- **vitaGL** keeps main RAM for allocations above 16 MB and otherwise uses its own GPU pools.
- **Guest threads** each run on a host thread with a 4 MB stack. The GPU thread's stack is 1 MB.

## Expected first-run issues

- **Speed.** Everything is unmeasured on the Vita. The biggest costs to watch are the translated game code (a single ARM core at 444 MHz), vertex transform on the CPU, texture decoding, and the shader compiles the first time each one is used.
- **vitaGL differences.**
  - The GLSL translator may reject parts of the generated TEV shaders. The log prints the source of any shader that fails.
  - Depth readback for EFB depth copies is probably unsupported.
  - Logic ops are not available.
- **Threads.** About 10 guest threads plus the GPU and audio threads. Thread priorities and core affinity may need tuning.
