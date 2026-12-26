#!/usr/bin/env python3
"""Name SDK functions in main.dol by matching them against compiled reference objects.

Each function in the reference .o files (built by tools/sig/build_sdk.sh) is compared
word by word against every same-sized unnamed function in main.dol, ignoring the bits
that relocations fill in (branch targets, address halves, small-data offsets).
A match must be unique both ways.

Then names spread through calls: when a matched function's reference has a
`bl Foo` relocation, the DOL function at that call's target is named Foo.

Usage (from repo root):
  python3 tools/sig/match_sdk.py            # dry run, writes build/match-sdk-report.md
  python3 tools/sig/match_sdk.py --apply    # rename fn_* in config/GRJEAF/symbols.txt
"""
import argparse
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strnames import Mem, SYM_RE, DOL, SYMBOLS, ROOT  # noqa: E402

REF_DIR = ROOT / "build/sdk"
REPORT = ROOT / "build/match-sdk-report.md"

# PPC ELF relocation types -> mask of instruction bits the linker fills in
R_MASK = {
    1: 0xFFFFFFFF,   # ADDR32
    4: 0x0000FFFF,   # ADDR16_LO
    5: 0x0000FFFF,   # ADDR16_HI
    6: 0x0000FFFF,   # ADDR16_HA
    10: 0x03FFFFFC,  # REL24
    11: 0x0000FFFC,  # REL14
    109: 0x001FFFFF, # EMB_SDA21 (rA + 16-bit offset)
}
R_REL24 = 10


def parse_elf(path):
    """Return list of (name, code_bytes, {offset: (rtype, target_name)}) for .text functions."""
    d = path.read_bytes()
    if d[:4] != b"\x7fELF":
        return []
    shoff, = struct.unpack_from(">I", d, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from(">HHH", d, 0x2E)
    secs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = \
            struct.unpack_from(">10I", d, shoff + i * shentsize)
        secs.append(dict(name=name, type=typ, off=off, size=size, link=link, info=info, entsize=entsize))
    shstr = secs[shstrndx]

    def secname(s):
        o = shstr["off"] + s["name"]
        return d[o:d.index(b"\0", o)].decode()

    for s in secs:
        s["sname"] = secname(s)
    symtab = next((s for s in secs if s["type"] == 2), None)
    if not symtab:
        return []
    strtab = secs[symtab["link"]]
    syms = []
    for i in range(symtab["size"] // 16):
        st_name, value, size, info, other, shndx = struct.unpack_from(">IIIBBH", d, symtab["off"] + i * 16)
        o = strtab["off"] + st_name
        nm = d[o:d.index(b"\0", o)].decode("latin-1")
        syms.append(dict(name=nm, value=value, size=size, type=info & 0xF, shndx=shndx))

    out = []
    for idx, s in enumerate(secs):
        if s["sname"] != ".text":
            continue
        code = d[s["off"]:s["off"] + s["size"]]
        relocs = {}
        for r in secs:
            if r["type"] == 4 and r["info"] == idx:   # SHT_RELA for this section
                for j in range(r["size"] // 12):
                    off, info, addend = struct.unpack_from(">IIi", d, r["off"] + j * 12)
                    sym = syms[info >> 8]
                    relocs[off & ~3] = (info & 0xFF, sym["name"])
        for sym in syms:
            if sym["shndx"] == idx and sym["type"] == 2 and sym["size"] and not sym["name"].startswith("@"):
                start, size = sym["value"], sym["size"]
                body = code[start:start + size]
                rel = {o - start: v for o, v in relocs.items() if start <= o < start + size}
                out.append((sym["name"], body, rel))
    return out


def masked(words, rel):
    return tuple(w & ~R_MASK.get(rel[i * 4][0], 0) & 0xFFFFFFFF if i * 4 in rel else w
                 for i, w in enumerate(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    # Reference functions, keyed by size
    refs = {}
    for o in sorted(REF_DIR.rglob("*.o")):
        lib = o.parent.name
        for name, body, rel in parse_elf(o):
            if len(body) % 4:
                continue
            words = struct.unpack(f">{len(body)//4}I", body)
            refs.setdefault(name, (lib, o.stem, words, rel))
    by_size = defaultdict(list)
    for name, (lib, obj, words, rel) in refs.items():
        by_size[len(words)].append(name)

    # Target functions
    mem = Mem(DOL)
    lines = SYMBOLS.read_text().splitlines()
    funcs = {}           # addr -> (name, size)
    existing = set()
    for line in lines:
        m = SYM_RE.match(line)
        if not m:
            continue
        existing.add(m.group(1))
        if "type:function" in m.group(4):
            sz = re.search(r"size:0x([0-9A-Fa-f]+)", m.group(4))
            if sz:
                funcs[int(m.group(3), 16)] = (m.group(1), int(sz.group(1), 16))

    def target_words(addr, size):
        raw = mem.read(addr, size)
        return struct.unpack(f">{size//4}I", raw) if raw and size % 4 == 0 else None

    # Pass 1: direct matches
    hits = defaultdict(list)       # ref name -> [addr]
    for addr, (tname, size) in funcs.items():
        cands = by_size.get(size // 4)
        if not cands:
            continue
        tw = target_words(addr, size)
        if tw is None:
            continue
        matched = []
        for rname in cands:
            lib, obj, rw, rel = refs[rname]
            if masked(rw, rel) == masked(tw, rel):
                matched.append(rname)
        if len(matched) == 1:
            hits[matched[0]].append(addr)

    names = {}        # addr -> (new name, how, lib/obj)
    for rname, addrs in hits.items():
        if len(addrs) == 1 and len(refs[rname][2]) >= 2:
            lib, obj = refs[rname][0], refs[rname][1]
            names[addrs[0]] = (rname, "match", f"{lib}/{obj}")

    # An object's code is contiguous. Drop matches that sit far from the rest of
    # their object: they're short game functions whose bytes happen to equal an
    # SDK function (e.g. a 2-instruction setter).
    by_obj = defaultdict(list)
    for addr, (rname, how, src) in names.items():
        by_obj[src].append(addr)
    outliers = []
    for src, addrs in by_obj.items():
        if len(addrs) < 2:
            continue
        mid = sorted(addrs)[len(addrs) // 2]
        for a in addrs:
            if abs(a - mid) > 0x10000:
                outliers.append((a, names.pop(a)[0], src))
    for a, n, src in outliers:
        print(f"dropped outlier 0x{a:08X} {n} ({src})")

    # Pass 2: spread names through bl relocations, repeated until nothing changes
    changed = True
    while changed:
        changed = False
        for addr, (rname, how, src) in list(names.items()):
            if rname not in refs:
                continue
            lib, obj, rw, rel = refs[rname]
            for off, (rtype, callee) in rel.items():
                if rtype != R_REL24 or callee.startswith("@") or not callee:
                    continue
                ins = mem.read(addr + off, 4)
                if not ins:
                    continue
                w = struct.unpack(">I", ins)[0]
                if w >> 26 != 18:
                    continue
                li = w & 0x03FFFFFC
                if li & 0x02000000:
                    li -= 0x04000000
                tgt = (addr + off + li) & 0xFFFFFFFF
                if tgt in funcs and tgt not in names:
                    names[tgt] = (callee, "call", f"from {rname}")
                    changed = True

    # Decide renames: only fn_* targets, unique new names
    renames, agree, differ, clash = {}, 0, [], []
    used = defaultdict(list)
    for addr, (new, how, src) in names.items():
        used[new].append(addr)
    for addr, (new, how, src) in sorted(names.items()):
        old = funcs[addr][0]
        if len(used[new]) > 1:
            clash.append((addr, new))
            continue
        if old == new:
            agree += 1
        elif not old.startswith("fn_"):
            differ.append((addr, old, new))
        elif new in existing:
            clash.append((addr, new))
        else:
            renames[old] = (new, how, src, addr)

    by_lib = defaultdict(int)
    for new, how, src, addr in renames.values():
        lib = src.split("/")[0] if how == "match" else "(via calls)"
        by_lib[lib] += 1

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rep = ["# SDK signature match report", "",
           f"Reference functions: {len(refs)}",
           f"Direct matches: {sum(1 for v in names.values() if v[1] == 'match')}",
           f"Named through calls: {sum(1 for v in names.values() if v[1] == 'call')}",
           f"Already named, agree: {agree}",
           f"Already named, differ: {len(differ)}",
           f"Clashes (skipped): {len(clash)}",
           f"New renames: {len(renames)}", "",
           "## Renames by library", ""]
    rep += [f"- {k}: {v}" for k, v in sorted(by_lib.items(), key=lambda kv: -kv[1])]
    rep += ["", "## Renames", ""]
    for old, (new, how, src, addr) in sorted(renames.items(), key=lambda kv: kv[1][3]):
        rep.append(f"- 0x{addr:08X} `{old}` -> `{new}` ({how}, {src})")
    rep += ["", "## Already named but differ", ""]
    rep += [f"- 0x{a:08X} `{o}` vs `{n}`" for a, o, n in differ]
    rep += ["", "## Clashes", ""]
    rep += [f"- 0x{a:08X} `{n}`" for a, n in clash]
    REPORT.write_text("\n".join(rep) + "\n")

    print(f"reference functions: {len(refs)}")
    print(f"direct matches: {sum(1 for v in names.values() if v[1] == 'match')}, "
          f"via calls: {sum(1 for v in names.values() if v[1] == 'call')}")
    print(f"new renames: {len(renames)}  agree: {agree}  differ: {len(differ)}  clashes: {len(clash)}")
    print("by library:", ", ".join(f"{k}={v}" for k, v in sorted(by_lib.items(), key=lambda kv: -kv[1])))
    print(f"report: {REPORT.relative_to(ROOT)}")

    if args.apply and renames:
        out = []
        for line in lines:
            m = SYM_RE.match(line)
            if m and m.group(1) in renames:
                line = renames[m.group(1)][0] + line[len(m.group(1)):]
            out.append(line)
        SYMBOLS.write_text("\n".join(out) + "\n")
        print(f"applied {len(renames)} renames")


if __name__ == "__main__":
    sys.exit(main())
