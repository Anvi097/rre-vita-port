# 09: GX renderer (software reference)

The game's graphics now reach the screen. GPU commands are captured at the
write-gather pipe and decoded. Vertices are transformed and lit on the CPU, and
triangles are rasterized in software through a TEV (texture environment)
implementation into an emulated EFB (embedded framebuffer). Copies to the display
are saved as PNG screenshots.

```
src/port/pc/run.sh --timeout 60 --shots 30 --press START@200 --press A@260 --press START@2200
# frames land in build/port-pc/frames/: f000030.png, f000060.png, ... and latest.png
```

What renders correctly so far: the whole boot sequence ("Licensed by Nintendo",
namco, the CRI Sofdec/ADX middleware logos, Dolby Pro Logic II, all with their fades),
then, after START skips the intro movie, the animated title-screen background.

## Pipeline

| Stage | File | Notes |
|---|---|---|
| Gather pipe → FIFO | `src/port/hle_gx.c` | Stores to 0xCC008000 are collected into 32-byte bursts and written to the CPU FIFO in RAM at the PI write pointer, with wrap-around, as hardware does (display lists depend on this). Bursts also go to the decoder while the FIFO is linked to the GPU (CP control bits 0 and 4). |
| Hardware-register stores | `tools/recomp/runtime/ppc_runtime.h` | `WR8/16/32` send 0xCCxxxxxx stores to `ppc_mmio_write` (weak default: plain store). |
| Command decoding | `src/port/gx/gx_fifo.c` | CP/XF/BP register loads, indexed XF loads, display-list calls, draws. The vertex loader follows the vertex descriptor and attribute format tables: direct, 8-bit and 16-bit indexed attributes, every component and colour format, normal/binormal/tangent. |
| Transform | `src/port/gx/gx_xform.c` | Position/normal matrices, perspective and orthographic projection, both lighting channels (8 lights, diffuse functions, spot/specular attenuation), texture-coordinate generation including dual (post-transform) matrices. |
| Textures | `src/port/gx/gx_texture.c` | I4, I8, IA4, IA8, RGB565, RGB5A3, RGBA8, C4, C8, C14X2 (with IA8/565/5A3 TLUTs) and CMPR. A cache is re-verified once per frame and invalidated by EFB copies. |
| Rasterizer | `src/port/gx/gx_raster.c` | Clipping (GX clip space: −w ≤ z ≤ 0), culling, perspective-correct interpolation, up to 16 TEV stages (all inputs, bias/scale/clamp, compare modes, konst selection, swap tables), alpha test, early/late depth, blending, logic ops, constant alpha, lines and points. |
| EFB copies | `src/port/gx/gx_raster.c` | Display copies update `gx_display` and call the host's `rre_gx_present()`. Texture copies encode into RAM in the requested format (including intensity, half-scale and depth copies) and clear the source rectangle if asked. |

Draw-done (BP 0x45) and draw-sync tokens (BP 0x47/0x48) now raise their interrupts
when the decoder reaches them, replacing the earlier "finish instantly" HLE. With
that, the game starts its other threads and gets further than before.

## Performance

Big triangles are split by rows across a worker pool (one thread per core;
`RRE_GX_THREADS=N` overrides). Each row is drawn by exactly one thread, so the
output is identical to single-threaded. Simple screens run at full speed. The title
screen layers about 12 full-screen passes (about 2.9 Mpx per frame) and runs at
about 7 fps on 12 cores: roughly 100 ns per pixel single-threaded.
This renderer is a reference for checking correctness. The Vita needs a GPU path
(TEV → generated shaders), and this code is what that path will be checked against.

Debug aids on PC: draws over 20 ms are logged with their geometry. Every 60th
displayed frame logs wall time, CPU time, guest idle time and pixel counts.
`RRE_PROF=1` samples the program counter to `build/port-pc/prof.txt` for `addr2line`.

## Not done yet

- Indirect texturing (bump/heat effects), fog, mipmaps / LOD, TMEM preloading,
  EFB 6-bit colour quantisation and dithering, and the Z-texture TEV stage.
- The software renderer is now the reference; the PC harness draws with OpenGL by
  default ([11-gpu-renderer.md](11-gpu-renderer.md)).
- ~~The intro movie stays black~~: fixed by running audio frames
  ([10-audio.md](10-audio.md)). Sofdec times its video against the ADX audio clock.
- A GPU backend for the Vita (and PC).
