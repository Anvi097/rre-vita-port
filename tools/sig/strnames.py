#!/usr/bin/env python3
"""Name unnamed functions from the strings they reference.

SDK and CRI middleware code embeds its own function names in error/assert
strings ("ADXT_Create: parameter error", "...(ADXF_GetPtStat)", "DVDOpen(): ...").
This tool finds which function references each string and proposes that name.

It also records source file names ("OSThread.c") that functions reference,
which helps with drawing object boundaries in splits.txt later.

Usage (from repo root):
  python3 tools/sig/strnames.py            # dry run, writes build/strnames-report.md
  python3 tools/sig/strnames.py --apply    # also renames fn_* entries in symbols.txt
"""
import argparse
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOL = ROOT / "extracted/GC/sys/main.dol"
SYMBOLS = ROOT / "config/GRJEAF/symbols.txt"
REPORT = ROOT / "build/strnames-report.md"

SDA_BASE = 0x80631900   # r13
SDA2_BASE = 0x80633F40  # r2

SYM_RE = re.compile(r"^(\S+) = (\S+):0x([0-9A-Fa-f]+); // (.*)$")

# Identifier prefixes we trust as real SDK / CRI / runtime API names.
SDK_PREFIX = r"(?:__)?(?:OS|DVD|GX|VI|PAD|AI|ARQ|AR|AX|AXFX|DSP|CARD|SI|EXI|MTX|GD|DB|THP)"
CRI_PREFIX = r"(?:ADX[A-Z]*|adx[a-z]*|AFS|afs|SFD|sfd|mw[A-Z][a-z]*|MWS|SJ|sj[a-z]*|CVF|cvf|SVM|svm|LSC|lsc|ADXSTM|adxstm[a-z]*|MPV|MPS|SFH|SFX|SUD|CFT|DCT)"

PATTERNS = [
    # "E02080804 ADXT_Create: parameter error"
    ("cri-param", re.compile(r"(?:^|\s)(" + CRI_PREFIX + r"_?[A-Za-z0-9_]+)\s*:\s*parameter error")),
    # "...(ADXF_GetPtStat)" at the end of a CRI error
    ("cri-paren", re.compile(r"\((" + CRI_PREFIX + r"_[A-Za-z0-9_]+)\)\s*\.?$")),
    # "E03010901 ADXB_DecodeHeader: ..."
    ("cri-colon", re.compile(r"^E[0-9]+:?\s*(" + CRI_PREFIX + r"_[A-Za-z0-9_]+)\s*:")),
    # "DVDOpen(): ..." / "GXSetVtxDesc: ..." at the start of an SDK message
    ("sdk-prefix", re.compile(r"^(" + SDK_PREFIX + r"[A-Z][A-Za-z0-9_]*)\s*(?:\(\s*\))?\s*:")),
    ("sdk-call", re.compile(r"^(" + SDK_PREFIX + r"[A-Z][A-Za-z0-9_]*)\(\)")),
]
SRCFILE_RE = re.compile(r"^[A-Za-z0-9_./\\-]+\.(?:c|cpp|cp|h)$")


def load_dol(path):
    data = path.read_bytes()
    offs = struct.unpack(">18I", data[0x00:0x48])
    addrs = struct.unpack(">18I", data[0x48:0x90])
    sizes = struct.unpack(">18I", data[0x90:0xD8])
    segs = [(a, s, o) for o, a, s in zip(offs, addrs, sizes) if s]
    return data, segs


class Mem:
    def __init__(self, path):
        self.data, self.segs = load_dol(path)

    def read(self, addr, n):
        for a, s, o in self.segs:
            if a <= addr and addr + n <= a + s:
                return self.data[o + addr - a:o + addr - a + n]
        return None

    def cstr(self, addr, limit=512):
        out = bytearray()
        for i in range(limit):
            b = self.read(addr + i, 1)
            if b is None or b == b"\0":
                break
            out += b
        return out.decode("latin-1")


def parse_symbols(path):
    funcs, strings, names = [], {}, set()
    for line in path.read_text().splitlines():
        m = SYM_RE.match(line)
        if not m:
            continue
        name, section, addr, attrs = m.group(1), m.group(2), int(m.group(3), 16), m.group(4)
        names.add(name)
        size_m = re.search(r"size:0x([0-9A-Fa-f]+)", attrs)
        size = int(size_m.group(1), 16) if size_m else 0
        if "type:function" in attrs and size:
            funcs.append((addr, size, name))
        elif "data:string" in attrs:
            strings[addr] = name
    return funcs, strings, names


def in_rodata_like(addr):
    """.rodata, .data, .sdata, .sdata2 address ranges of GRJEAF main.dol."""
    return (0x802A6CA0 <= addr < 0x80396840) or (0x80629900 <= addr < 0x8062B200) \
        or (0x8062BF40 <= addr < 0x8063287A)


def sext16(v):
    return v - 0x10000 if v & 0x8000 else v


# D-form opcodes whose (rA, simm) address memory: lwz..stfdu
DFORM_MEM = set(range(32, 56))


DFORM_LOADS = {32, 33, 34, 35, 40, 41, 42, 43, 46}  # write rD


def refs_in_function(mem, addr, size):
    """Yield absolute addresses the function forms, with simple register value tracking.

    Tracks full 32-bit constants built by lis/addi/ori, follows `mr` copies and
    `addi rX, rBase, off` chains off a string-pool base (CodeWarrior's @stringBase0
    pattern), and resolves r13/r2 small-data accesses.
    """
    val = {13: SDA_BASE, 2: SDA2_BASE}
    for pc in range(addr, addr + size, 4):
        raw = mem.read(pc, 4)
        if raw is None:
            break
        ins = struct.unpack(">I", raw)[0]
        op = ins >> 26
        rd = (ins >> 21) & 31
        ra = (ins >> 16) & 31
        imm = ins & 0xFFFF
        if op == 15:                      # addis / lis
            if ra == 0:
                val[rd] = (imm << 16) & 0xFFFFFFFF
            elif ra in val:
                val[rd] = (val[ra] + (sext16(imm) << 16)) & 0xFFFFFFFF
            else:
                val.pop(rd, None)
        elif op == 14:                    # addi / li
            if ra == 0:
                val.pop(rd, None)         # li: small constant, not an address
            elif ra in val:
                v = (val[ra] + sext16(imm)) & 0xFFFFFFFF
                yield v
                if rd not in (2, 13):
                    val[rd] = v
            else:
                val.pop(rd, None)
        elif op == 24:                    # ori rA, rS, uimm (rS in rd slot)
            if rd in val:
                v = val[rd] | imm
                yield v
                val[ra] = v
            else:
                val.pop(ra, None)
        elif op in DFORM_MEM:
            if ra in val:
                yield (val[ra] + sext16(imm)) & 0xFFFFFFFF
            if op in DFORM_LOADS:
                val.pop(rd, None)
        elif op == 31:
            xo = (ins >> 1) & 0x3FF
            rb = (ins >> 11) & 31
            if xo == 444 and rd == rb:    # mr rA, rS
                if rd in val:
                    val[ra] = val[rd]
                else:
                    val.pop(ra, None)
            else:
                # X-form: most write rD (loads/arith) or rA (logical). Drop both.
                val.pop(rd, None)
                val.pop(ra, None)
        elif op == 18 and ins & 1:        # bl: volatile registers are clobbered
            for r in range(0, 13):
                if r not in (1, 2):
                    val.pop(r, None)
        elif op in (7, 8, 10, 11, 12, 13, 20, 21, 23, 28, 29, 30, 63, 59):
            # mulli, subfic, cmpli/cmpi (no write, harmless), addic, rlwinm..., FP ops
            if op in (7, 8, 12, 13):
                val.pop(rd, None)
            elif op in (20, 21, 23, 28, 29):
                val.pop(ra, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="rename fn_* symbols in symbols.txt")
    args = ap.parse_args()

    mem = Mem(DOL)
    funcs, strings, names = parse_symbols(SYMBOLS)

    # function -> list of (kind, ident, string)
    found = defaultdict(list)
    ident_users = defaultdict(set)     # ident -> functions referencing it
    srcfiles = defaultdict(set)        # function name -> source file strings

    for faddr, fsize, fname in funcs:
        seen = set()
        for ref in refs_in_function(mem, faddr, fsize):
            if ref is None or ref in seen:
                continue
            seen.add(ref)
            # Accept the exact start of a string symbol, or the start of a string
            # inside a larger pooled string object (previous byte is NUL).
            if ref not in strings:
                prev = mem.read(ref - 1, 1)
                if prev != b"\0" or not in_rodata_like(ref):
                    continue
            s = mem.cstr(ref)
            if len(s) < 4:
                continue
            if SRCFILE_RE.match(s):
                srcfiles[fname].add(s)
            for kind, rx in PATTERNS:
                m = rx.search(s)
                if m:
                    ident = m.group(1)
                    found[fname].append((kind, ident, s))
                    ident_users[ident].add(fname)
                    break

    func_by_name = {n: (a, sz) for a, sz, n in funcs}
    renames, ambiguous, already = {}, [], []
    for fname, hits in sorted(found.items(), key=lambda kv: func_by_name[kv[0]][0]):
        idents = sorted({h[1] for h in hits})
        if len(idents) != 1:
            ambiguous.append((fname, "references several names: " + ", ".join(idents)))
            continue
        ident = idents[0]
        if len(ident_users[ident]) != 1:
            ambiguous.append((fname, f"{ident} is referenced by {len(ident_users[ident])} functions"))
            continue
        if not fname.startswith("fn_"):
            already.append((fname, ident))
            continue
        if ident in names or ident in renames.values():
            ambiguous.append((fname, f"{ident} already exists as a symbol"))
            continue
        renames[fname] = ident

    # Report
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# String-reference naming report", "",
             f"Functions scanned: {len(funcs)}",
             f"Functions with a naming string: {len(found)}",
             f"Proposed renames: {len(renames)}",
             f"Ambiguous (skipped): {len(ambiguous)}",
             f"Already named, string agrees or differs: {len(already)}", "",
             "## Proposed renames", ""]
    for old, new in sorted(renames.items(), key=lambda kv: func_by_name[kv[0]][0]):
        lines.append(f"- `{old}` -> `{new}`")
    lines += ["", "## Ambiguous", ""]
    lines += [f"- `{f}`: {why}" for f, why in ambiguous]
    lines += ["", "## Already named", ""]
    lines += [f"- `{f}` (string says `{i}`)" for f, i in already]
    lines += ["", "## Source file references (for splits)", ""]
    for fname in sorted(srcfiles, key=lambda n: func_by_name[n][0]):
        a = func_by_name[fname][0]
        lines.append(f"- 0x{a:08X} `{fname}`: {', '.join(sorted(srcfiles[fname]))}")
    REPORT.write_text("\n".join(lines) + "\n")

    prefix_counts = defaultdict(int)
    for new in renames.values():
        prefix_counts[re.match(r"_*(?:[A-Z]+(?=[A-Z][a-z]|_|$)|[A-Z]+|[a-z]+)", new).group(0)] += 1
    print(f"scanned {len(funcs)} functions; {len(found)} reference a naming string")
    print(f"proposed renames: {len(renames)}  ambiguous: {len(ambiguous)}  already named: {len(already)}")
    print("by prefix:", ", ".join(f"{k}={v}" for k, v in sorted(prefix_counts.items(), key=lambda kv: -kv[1])))
    print(f"source-file refs in {len(srcfiles)} functions")
    print(f"report: {REPORT.relative_to(ROOT)}")

    if args.apply and renames:
        out = []
        for line in SYMBOLS.read_text().splitlines():
            m = SYM_RE.match(line)
            if m and m.group(1) in renames:
                line = renames[m.group(1)] + line[len(m.group(1)):]
            out.append(line)
        SYMBOLS.write_text("\n".join(out) + "\n")
        print(f"applied {len(renames)} renames to {SYMBOLS.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
