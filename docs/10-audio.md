# 10: Audio

The game's audio frames now run, on a host clock, with the DSP's mixing done on
the host. That was the missing piece for the intro movie: Sofdec times its video
against the ADX audio stream, so with audio running the movie plays in full,
followed by the title screen. After START, the game shows its memory-card warning
("Continue without saving"), and A moves on to the next screen.

```
build/port-pc/rre_pc --timeout 150 --wav build/port-pc/audio.wav --press START@200 --press A@260 \
    --press START@7000 --press A@7400
```

## How an AX frame runs

On hardware the audio interface (AI) DMAs one 5 ms frame (160 stereo samples at
32 kHz) to the DAC and raises an interrupt. AX's handler, `__AXOutAiCallback` →
`__AXOutNewFrame`, does four things:
1. Syncs the game's voice parameter blocks (PBs) to the DSP's copy (`__AXSyncPBs`).
2. Mails the DSP a command list.
3. Runs the game's frame callback (ADX/Sofdec's sound server lives here).
4. Prepares the next list (`__AXNextFrame`).

The DSP then walks the PBs, decodes and resamples each running voice from ARAM,
mixes, and writes back each voice's state, current address and ADPCM history. AX
copies those to the game's PBs at the next sync. Streaming code watches the
addresses to refill its buffers and to keep time.

## What the port does

| Piece | Where | |
|---|---|---|
| AI clock | `hle_audio.c` `rre_audio_poll`, called from the interrupt loop | While AI DMA is on (0xCC005036 bit 15), raises the DSP/AI interrupt every 5 ms of host time. The SDK's own `__AIDHandler` runs the AX frame. If the host falls behind, frames are dropped and counted rather than replayed in a burst. Idle sleeping wakes for it. |
| DSP registers | `hle_audio.c` `rre_dsp_reg_write`, via `hle_mmio.c` | DSP_CSR interrupt bits are write-1-to-clear, as on hardware. Every CPU→DSP mail is taken at once, so `__AXOutNewFrame`'s "wait until received" loops finish. |
| Frame trigger | HLE `__AXOutAiCallback` | The DSP is never busy, so every AI interrupt runs `__AXOutNewFrame` (no `DSPAssertTask` / resume-callback round trip). |
| DSP mixing | HLE `__AXNextFrame` | Runs the original (it only builds the next command list), then mixes the frame. The mixer covers DSP-ADPCM, PCM16 and PCM8 from ARAM; loops (with ADPCM loop context; streams keep their history); end-of-sample stop; sample-rate conversion (linear); the volume envelope; left/right mix with ramps; and per-millisecond PB updates. State is written back to the DSP PBs (`__AXGetPBs`). |
| Output | `rre_audio_output(stereo, frames)` | The host's hook, with a weak no-op default. The PC host's `--wav FILE` records everything to a 32 kHz stereo WAV. |

Hardware-register stores are now routed in one place (`src/port/hle_mmio.c`): the GX
gather pipe, the DSP registers, and plain memory for everything else.
`rre_mmio_store` writes a register directly (e.g. to set a write-1-to-clear status
bit from host code, as the ARAM DMA completion does).

## Checks

- A 150 s run mixes about 119 s of audio with up to 4 voices: the logo jingles, then
  the movie's ADX stream, then the title. No unknown sample formats.
- No clicks at frame boundaries: the mean sample-to-sample step at the 160-sample
  frame edges (1,220) matches the rest of the signal (1,223).
- While the software renderer is slow (title screen) the host can't keep up, so AI
  frames are dropped and audio stutters. This goes away with a GPU renderer.

## Not done yet

- Aux A/B sends (reverb/chorus via AXFX), the low-pass filter, surround/Dolby
  Pro Logic II channels, and polyphase (4-tap) resampling (linear is used for all).
- Streamed disc audio (AI streaming / DTK): not used so far.
- Live playback on PC (the WAV file is for checking), and the Vita output
  (`sceAudioOut` at 32 kHz → 48 kHz).
- Memory cards: the game asks for one; "Continue without saving" works for now.
