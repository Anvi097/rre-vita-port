# 11: GPU renderer (OpenGL)

GX commands can now be drawn with OpenGL. It's the PC harness's default renderer.
It's written to GL 2.1 / GLSL 1.20 so the same code builds for the Vita through
vitaGL. The software renderer from [09-renderer.md](09-renderer.md) is kept as the
reference (`--renderer sw`).

With the GL renderer the game is playable to the **main menu**:
- the boot logos and the full intro movie;
- the title screen and the memory-card prompt;
- the main menu (Racing Life, Event Challenge, Arcade, …);
- the Racing Life submenu with its animated character backgrounds.

Audio runs in real time throughout: a 150 s run dropped no audio frames, against
about 5,000 with the software renderer.

```
sudo apt install libsdl2-dev libglew-dev        # PC build dependencies
build/port-pc/rre_pc --timeout 300 --keys        # opens a window; --hidden for automated runs
build/port-pc/rre_pc --renderer sw ...           # the software reference
```

On WSL2, WSLg gives an OpenGL window on the Windows desktop. Mesa defaults to its
CPU renderer (llvmpipe); `GALLIUM_DRIVER=d3d12` uses the real GPU.

## Structure

| Piece | Where |
|---|---|
| GPU thread | `hle_gx.c`. The gather pipe queues 32-byte bursts, and a host thread decodes them, as the real GPU runs alongside the CPU. A GL context belongs to one thread, and on the Vita this puts graphics on a second core. Interrupts it raises (draw done, tokens) wake an idle guest at once. `RRE_GX_SYNC=1` decodes inline on the guest thread instead, for debugging. |
| Decoding, vertex loading, transform and lighting | Shared and unchanged (`gx_fifo.c`, `gx_xform.c`). `gx_draw` / `gx_efb_copy` dispatch to the selected backend. |
| GL backend | `gx/gx_gl.c` |
| Window and context (PC) | `pc/gl_pc.c` (SDL2): `rre_gpu_thread_init` / `rre_gpu_thread_idle` hooks |

## How GX maps to GL

- **Positions.** Vertices arrive in GX clip space. They're remapped linearly so that a GL viewport covering the whole EFB reproduces the GX viewport, the scissor offset and the depth range (GX keeps z in [-w, 0]). The GPU then does clipping, perspective-correct interpolation and depth.
- **TEV.** Each distinct TEV setup becomes a generated fragment shader. The setup covers the stage count, each stage's color and alpha operations and inputs, the texture and color orders, the swap tables, and the alpha-test functions. The shader follows the hardware's integer arithmetic in floats:
  - 8-bit input wrap and the `c + c>>7` lerp weight;
  - the ±127/128 rounding, bias, scale, and the clamped or 11-bit signed range;
  - all compare modes.

  Register colors, konst colors, texture coordinate scales and the alpha references are uniforms, so the boot-to-menu run needed only 3 programs.
- **Alpha test** becomes `discard`. Depth test and update, culling, blending (including subtract and destination alpha), logic ops (PC), the color/alpha update masks and constant alpha map to GL state.
- **Textures** are still decoded by `gx_texture.c`'s cache. Each cache slot has a GL texture, re-uploaded only when its version changes.
- **EFB** is an offscreen framebuffer: 640×528, RGBA8 and depth24. On the Vita, depth has to be stored and loaded explicitly around each mid-frame copy (`rre_gl_efb_bound` in `vita/gl_vita.c`); vitaGL drops it by default, which broke the cars' shadows.
  - The cars' shadows are volumes drawn into EFB alpha only. Their triangles are cut on the CPU against the far and near planes and a band four screens wide, with each cut point computed from its edge's ends in a fixed order. On the Vita the GPU cut them itself, one triangle at a time, so neighbours sharing an edge stopped meeting exactly, and thin streaks of shadow ran across the road. `RRE_CLIP_VOLUMES=0` turns this off.
  - Display copies record the source rectangle. The host draws it to the window (`gx_gl_present`).
  - Each GPU copy entry keeps one texture size and its own framebuffer; a copy of another size to the same address gets another entry. Races copy the shadow mask to one address at two sizes in every picture, and on the Vita resizing the texture or re-attaching textures of other sizes to one framebuffer drew those copies wrong: the cars' shadows came out wrong or missing.
  - Picture dumps: with `ux0:data/rre/dump.txt` on the Vita (`RRE_DUMP=prefix` on the PC), one race picture in 400, up to 6, saves the EFB before each of its copies and each GPU copy after it, as raw RGBA (rows bottom-up) named `dump-PP-NN-what-WxH.raw`. For comparing what the Vita draws with the PC.
  - On the Vita the TEV shader adds 1/8 to the interpolated colour before taking its whole part: varyings are interpolated at half precision, so a colour of 4 at every corner arrived as 3.99... and became 3. The shadow volumes' alpha is such a colour; each face added 3, not 4.
  - On the Vita the TEV shader nudges its output by a quarter of a step (0.25/255): up for draws that add or write, down for draws that subtract. The Vita blends in the fragment program and truncates the result to the EFB's bytes, so an exact 8 - 4 could be stored as 3. The cars' shadows add and subtract 4 in EFB alpha per volume face, and those off-by-one steps drew streaks and lost shadows (picture dumps showed alpha 1, 2, 3, 6, 7 where the PC has 0, 4, 8, 12).
  - The picture is shown when the GPU thread has nothing queued, but only if nothing has been drawn into the EFB since the copy; otherwise at the next copy. On the Vita, drawing to the screen ends the EFB's GXM scene and its depth is lost: drawn after that, the cars' shadows vanished from some pictures (they blinked).
  - On PC the copy is also read back for `--shots` / `latest.png`.
  - Finished vertices are kept from picture to picture (the vertex cache in `gx_fifo.c`). Plain scenery in display lists, with no lighting or reflections, comes out the same every picture, because its positions are transformed on the GPU. Each run of draws is stored packed, under its list address and a hash of the state it depends on, and is rebuilt when a page it was read from is flushed or written by DMA, or after 64 uses. About 60% of a race's vertices are drawn from it. `RRE_VCACHE=0` turns it off; `RRE_VCACHE_CHECK=1` builds every use afresh and compares (over a million runs in a driven race, none different).
  - The cars' vertices come out different every picture (light, reflections) but from arrays that never change. Of a run of those the cache keeps what the kernel reads (`gx_vec_keep` in `gx_xform.c`), in order and byte-swapped, and `gx_vec_run_kept` does the same arithmetic on that instead of going through the vertices' indices. Both kinds of run are stored without the vertices that repeat (a strip's edge is the next strip's), about 15% of them. `RRE_VCACHE_CHECK=1` compares both, triangle by triangle, byte for byte. What is still loaded every picture is mostly shadow volumes.
  - Vertices that can't be kept (the cars': lit, with reflections) go from the game's arrays to the batch four at a time (`gx_vec_run` in `gx_xform.c`, on NEON through `gx_vec.h`) when they come in long strip runs, about three quarters of them. NEON's divides and square roots are refined estimates, so a lit colour can be one step off (about one byte in 5,000). `RRE_VEC=0` turns it off; `RRE_XF_CHECK=1` compares with the exact code.
  - Finished draw states are kept from picture to picture (`StateMemo` in `gx_gl.c`) under a signature of the BP registers and palettes they were made from: about 60 are made in a race picture instead of 390. A palette load that changes nothing is skipped.
  - The Vita's log times the graphics chip itself (`vita/chip_vita.c`): how busy it is, how long each part of a picture takes on it (the EFB's drawing is split at each texture copy: "main view part 1, 2..."), and how long the GPU thread waits in each kind of call. vitaGL is told to expect up to 8 scenes a picture on one surface (its default is 1), because those splits make three to eight.
  - The Vita's graphics chip was the limit in races (run92: always busy, 73 ms a picture, nearly all on pixels), and most of those pixels are one texture times one colour. So a TEV setup normally gets a short shader (`gen_fast` in `gx_gl.c`): colours from 0 to 1 at half precision, only the terms it needs, and texture coordinates scaled in the vertex shader. The exact, whole-number shader stays for draws that subtract, compares of packed colours, setups that wrap out-of-range values, and as the fallback when a short one doesn't compile. `RRE_TEV_CHECK=1` (PC) counts the pixels where the two differ: about 1-2% by more than one step of 255. `RRE_TEV_EXACT=1`, or `ux0:data/rre/exact_colours.txt` on the Vita, uses only the exact ones.
  - Most batches go to the chip without vitaGL (`vita/draw_vita.c`). vitaGL copies both shaders' whole uniform buffers for every draw (2 KB of matrices, of which 97% of a race's batches use two), makes the vertex layout again to look it up and searches the indices for the highest: about 10 ms of a race picture's 42 on the GPU thread for 250 draws. It still makes the shaders, textures and scenes. A program's first batch with each blending is drawn by vitaGL, and what it sets (programs, textures, streams, uniform bytes) is compared with what the port would set. Only if all of it matches are the next ones drawn directly, and one batch in 512 is compared again. A mismatch leaves that program to vitaGL and is logged; the log's "batches handed straight to the chip" line has the counts. `ux0:data/rre/vitagl_draws.txt` turns it off. In its first race (run96: over a million batches compared, none different) half of the batches still went through vitaGL, because every EFB copy made the port forget all textures' sampling modes; they are now kept until a texture is made again.
  - At most one picture waits for the chip (`rre_chip_wait_queue`), for a shorter delay between the controls and the screen.
  - The game thread's side of a race picture (about 15 KB of commands in 5,000 stores, 1,400 display-list calls). The bursts are gathered and handed to the GPU thread 4 KB at a time or at the next event check, and `GXCallDisplayList` writes its command directly (`hle_gx.c`). Native code (`hle_math.c`) builds the cars' shadow volumes (`fn_80190ED4`, `fn_80190904`), steps over model parts outside the view (`fn_801327A4`) and pads display lists (`fn_801FB7E8`). `RRE_HLE_CHECK=1` on the PC runs the originals too and compares: shadow volumes must match byte for byte.
  - Texture copies read the rectangle back and use the same encoder as the software renderer (`gx_encode_efb_copy`). Copy-clears become a scissored `glClear`.

## Checks

- **Same boot, both renderers.**
  - The static logo frames are identical to the software renderer's (mean difference under 0.1) or differ only by where they are in a fade.
  - Movie frames differ by playback timing between runs, not by rendering.
- **CPU time.** Over a 40 s run, 24 s with GL on the GPU, against 84 s with the software renderer.
- **Builds and tests.** The PC build is clean. The Vita build compiles the GL backend against vitaGL with no warnings. The differential tests pass.

## Not done yet

- **Vita executable.** The Vita build is still a library. The next step is a Vita executable:
  - the vitaGL setup and `rre_gpu_thread_init`;
  - the shader compiler (vitaGL's runtime GLSL compiler, or caching to disk);
  - `sceAudioOut` for audio.
- **Logic ops** are PC-only: GLES/vitaGL has none.
- **Small accuracy gaps.**
  - With early depth, pixels that fail the alpha test still write depth on hardware; GL's `discard` doesn't.
  - Constant alpha isn't applied when blending is on.
  - Pixel centres are offset by half a pixel from the software renderer.
- **EFB read speed.** CPU access to the EFB (peeks/pokes) and texture copies stall the GPU (`glReadPixels`). If races use copies every frame, they should stay on the GPU (render to texture).
