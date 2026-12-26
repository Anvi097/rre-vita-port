#!/usr/bin/env python3
"""Take main.dol out of a plain GameCube disc image, checking it is the right game.

Usage: tools/disc_dol.py game.iso OUT
"""
import hashlib
import pathlib
import sys

SHA1 = "bb303e5ada43e02c94956072ebfc1b14e3840beb"  # USA, GRJEAF (config/GRJEAF/config.yml)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as f:
        head = f.read(0x440)
        if head[:4] in (b"RVZ\1", b"WIA\1", b"CISO", b"\x01\xc0\x0b\xb1") or head[0x200:0x204] == b"NKIT":
            sys.exit("The disc image is compressed. Convert it to a plain ISO first "
                     "(Dolphin: right-click the game, Convert File).")
        if len(head) < 0x440 or head[0x1C:0x20] != b"\xc2\x33\x9f\x3d":
            sys.exit("This isn't a GameCube disc image.")
        if head[:6] != b"GRJEAF":
            sys.exit("This is another game or another region. "
                     "The North American version of R: Racing Evolution is needed.")
        at = int.from_bytes(head[0x420:0x424], "big")
        f.seek(at)
        dol = f.read(0x100)

        def word(o):
            return int.from_bytes(dol[o:o + 4], "big")
        # it ends where the last of its 18 sections does
        size = max(word(4 * i) + word(0x90 + 4 * i) for i in range(18) if word(0x90 + 4 * i))
        f.seek(at)
        dol = f.read(size)
    if hashlib.sha1(dol).hexdigest() != SHA1:
        sys.exit("The game's program on this disc image is damaged, or is another version.")
    out = pathlib.Path(sys.argv[2])
    if not (out.exists() and out.read_bytes() == dol):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(dol)


main()
