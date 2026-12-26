"""Generate the Vita bubble icon (src/port/vita/sce_sys/icon0.png): 128x128, 8-bit
indexed, plain lettering ("RRE" / "vita"), no game artwork.

    python3 tools/make_icon.py src/port/vita/sce_sys/icon0.png
"""
import struct
import sys
import zlib

FONT = {  # 5x7
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
}

W = H = 128
# palette: 0..63 background gradient, 64 white, 65 accent
pal = []
for i in range(64):
    t = i / 63
    pal.append((int(20 + 30 * t), int(24 + 20 * t), int(60 + 90 * t)))
pal += [(255, 255, 255), (230, 60, 50)]
img = [[int(63 * (y / (H - 1))) for x in range(W)] for y in range(H)]


def text(s, x0, y0, scale, color):
    for k, ch in enumerate(s):
        for r, row in enumerate(FONT[ch]):
            for c, bit in enumerate(row):
                if bit == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            img[y0 + r * scale + dy][x0 + (k * 6 + c) * scale + dx] = color


text("RRE", (W - 17 * 6) // 2, 22, 6, 64)
for x in range(16, W - 16):
    for y in range(70, 74):
        img[y][x] = 65
text("VITA", (W - 23 * 4) // 2, 84, 4, 64)


def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


raw = b"".join(b"\x00" + bytes(row) for row in img)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 3, 0, 0, 0))
png += chunk(b"PLTE", b"".join(bytes(c) for c in pal)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
