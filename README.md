# R: Racing Evolution for PS Vita

An unofficial PS Vita port of R: Racing Evolution, made from the North American GameCube
version (`GRJEAF`). It isn't an emulator: the game's code is translated to C ahead of time
and runs natively, with its graphics, sound, disc and controller parts written for the Vita.

Not affiliated with or endorsed by Bandai Namco. **You need your own copy of the game.**
There is no game code or data here, and no ready-made app to download: the app contains the
game's program, translated from the disc, so everyone makes it from their own.

It takes three steps: make the app on a PC once, install it, and copy your ISO to the Vita.

## What you need

- **Your own disc** of the North American version (`GRJEAF`), dumped to a plain `.iso`. Other
  regions don't work. If your image is compressed (`.rvz`, `.gcz`, `.ciso`), convert it with
  [Dolphin](https://dolphin-emu.org/): right-click the game, *Convert File*, format ISO.
- **A PS Vita or PlayStation TV** that runs homebrew (HENkaku / Ensō), with *Enable Unsafe
  Homebrew* ticked in Settings > HENkaku Settings, [VitaShell](https://github.com/TheOfficialFloW/VitaShell),
  and about 1.5 GB free on the memory card.
- **`libshacccg.suprx`**, the system's shader compiler, taken from your own console with
  ShaRKF00D. It belongs in `ur0:data/external/`.
- **A PC** with Linux, or Windows with [WSL](https://learn.microsoft.com/windows/wsl/install) (Ubuntu),
  for step 1.

## 1. Make the app

In a terminal, on Ubuntu or WSL:

```
sudo apt install git cmake ninja-build python3
```

Install [VitaSDK](https://vitasdk.org/) as its page describes, with all of its libraries.
Then get this repository, and give the script your ISO:

```
tools/make_vpk.sh /path/to/game.iso
```

(In WSL, `C:\Games\game.iso` is `/mnt/c/Games/game.iso`.) It checks the disc, translates the
game's program, compiles it and leaves `rre-vita.vpk` in this folder. The file contains the
game's program: it's for you, please don't share it.

## 2. Install it

Copy `rre-vita.vpk` to the Vita and open it in VitaShell.

## 3. Copy your ISO

Copy the ISO to `ux0:data/rre/` on the memory card. Any name ending in `.iso` will do.

Recommended: make a text file `ux0:data/rre/resolution.txt` that contains `1.25`, for a
sharper picture.

Start the game from its bubble. It stops for a moment the first time it needs each new
shader, and remembers them: later starts prepare them behind a progress bar, which takes up
to half a minute.

## Controls

| Vita | In the game | GameCube button |
|---|---|---|
| Left stick, D-pad | Steer, move in menus | Main stick, D-pad |
| R / L | Accelerate / brake | R / L |
| Cross | Confirm | A |
| Circle | Back | B |
| Square | Change the view | Z |
| Triangle | | Y |
| Select | | X |
| Right stick | | C-stick |
| Start | Start, pause | START |
| Select + L | Screen filter on or off | |

## Settings

Optional text files in `ux0:data/rre/`, read when the game starts:

| File | Contents |
|---|---|
| `resolution.txt` | Drawing scale from `1` to `3`. `1.25` is recommended; higher is much slower. Without the file: `1`. |
| `filter.txt` | `none` or `crt` (television lines). Select + L switches it in the game. |
| `movies.txt` | `0` shows the movies without smoothing. |
| `mipmaps.txt` | `0` turns off the smaller texture copies used in the distance. |

The rest are described in [docs/12-vita-app.md](docs/12-vita-app.md).

Saves are in `ux0:data/rre/save/`. Removing the app leaves them, and the game's data, on
the card; keep a copy of that folder if you value them.

## How it runs

Races run at full speed at about 25 to 35 pictures a second, measured on one Vita at `1.25`.
Not every track, car and story chapter has been played through yet.
Playing from an ISO has only been tested on a PC so far; the extracted folders (see the end of
this page) are what has been played on the Vita.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Game not found" | The ISO must be directly inside `ux0:data/rre/`. |
| "The disc image is compressed" | Convert it to a plain ISO with Dolphin. |
| "The disc image is cut short" | The copy didn't finish. Copy it again. |
| "Another game, or another region" | Only the North American version works. |
| "libshacccg.suprx not found" | Extract it with ShaRKF00D. |
| A crash or a wrong picture | `ux0:data/rre/log.txt` holds the last run. Copy it before starting the game again. |

## The source

| Path | |
|---|---|
| `src/port/` | The port: threads, disc, sound and graphics, and native versions of the game's busiest routines |
| `tools/recomp/` | The translator from PowerPC code to C, and its tests |
| `art/out/` | Optional: your own pictures for the bubble, LiveArea and loading screen (below) |
| `docs/` | How the game and each part of the port work |
| `orig/`, `extracted/`, `build/` | Your disc and everything made from it; never committed |

Without pictures of your own the app has a plain icon. To use yours, put all four of these in
`art/out/` before making the app: `icon0.png` (128x128), `bg.png` (840x500) and `startup.png`
(280x158) as 8-bit palette PNGs, and `boot.rgba` (960x544, raw RGBA, top row first).

An extracted disc works too, in place of the ISO: its `sys` and `files` folders in
`ux0:data/rre/`.
