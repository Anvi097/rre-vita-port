#!/usr/bin/env python3
"""ppc2c: proof-of-concept static recompiler, Gekko (PowerPC 750CL) -> C.

Each PowerPC function in main.dol becomes a C function `void f_XXXXXXXX(Cpu *c)`
that works on the register state in `Cpu` and on big-endian GameCube memory
through tools/recomp/runtime/ppc_runtime.h. Branches inside a function become
gotos, calls become C calls, and returns become `return`.

Output is generated from the game's code, so it goes to build/ (git-ignored).

Usage (from repo root):
  python3 tools/recomp/ppc2c.py --stats
      Translate every function in memory; report instruction coverage.
  python3 tools/recomp/ppc2c.py -o build/recomp/out.c ROOT [ROOT ...]
      Translate ROOTs (names or 0xADDR) plus everything they call.
  ... --no-closure
      Translate only the ROOTs; calls to anything else go through ppc_call().
"""
import argparse
import functools
import multiprocessing
import re
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sig"))
from strnames import Mem, SYM_RE, DOL, SYMBOLS, ROOT  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live as live_mod  # noqa: E402

# Splices: native code (src/port, rec_splice_XXXXXXXX(Cpu *c)) called just before the
# instruction at that address, with the Cpu struct up to date. Used for hot loops
# inside large functions: the native code runs most iterations and leaves the
# registers as the loop would, then the translated loop finishes. To the register
# locals (localize) and the CR fusing a splice is a call: the locals are written to
# the Cpu struct before it and read back after. (The function used to keep all its
# registers in the struct instead: fn_801327A4, the race's busiest, ran that way.)
SPLICES = {
    0x8013285C,  # fn_801327A4: per-vertex reflection coordinates (hle_math.c)
    0x80132E44,  # fn_801327A4: stepping over the parts outside the view (hle_math.c)
    0x8019B85C,  # fn_8019B668: stepping over load states with nothing to do (hle_math.c)
    0x801EF2F4,  # fn_801EF108: the vertices of a particle group, flat on the screen (hle_math.c)
    0x801EFC2C,  # fn_801EFA1C: the same in the 3D view (hle_math.c)
}

# Registers in C locals also in functions that make calls (see localize);
# REC_CALL_LOCALS=0 turns it off. On the PC it makes no measurable difference. On
# the Vita it first made some hot functions twice as large: the float values kept
# in host registers were spilled around every out-of-line memory access
# (fn_8013C60C: 4009 to 7900 instructions). The slow-path trampolines
# (REC_SLOW_TRAMP in ppc_runtime.h) removed that, and with them it saves ~3% of
# the code of the race's hottest functions.
CALL_LOCALS = __import__("os").environ.get("REC_CALL_LOCALS", "1") == "1"

# Loads and stores based on r1 (stack), r2 or r13 (small data areas) always reach
# main RAM: they use the runtime's "S" forms, without the range test and slow path
# (see ppc_runtime.h). REC_RAM_BASES=0 turns this off.
RAM_BASES = __import__("os").environ.get("REC_RAM_BASES", "1") == "1"
# Other register-plus-offset accesses test the register for RAM, not the address
# (the "B" forms in ppc_runtime.h), so the C compiler can share one test among
# accesses through the same pointer. REC_BASE_TEST=0 turns this off.
BASE_TEST = __import__("os").environ.get("REC_BASE_TEST", "1") == "1"
# Calls to leaf functions (no calls, no link register, no jump tables) up to this
# many bytes are replaced by the function's code (Translator.inline_leaves); the
# port's own replacements (src/, port_overrides) are never copied. REC_INLINE_MAX=0:
# off.
INLINE_MAX = int(__import__("os").environ.get("REC_INLINE_MAX", "0x100"), 0)
CALL_ONLY = re.compile(r"f_([0-9A-F]{8})\(c\);")
_overrides = None


def port_overrides():
    """Functions the port defines itself (f_XXXXXXXX anywhere under src/)"""
    global _overrides
    if _overrides is None:
        _overrides = set()
        for p in (ROOT / "src").rglob("*.[ch]"):
            _overrides |= {int(x, 16) for x in re.findall(r"\bf_([0-9A-F]{8})\b", p.read_text(errors="replace"))}
    return _overrides


# With --full: scratch registers nothing reads after a call or a return aren't stored for
# it (live.py). REC_LIVE=0 turns it off; REC_LIVE=poison stores garbage in their place,
# to test that nothing does read them.
LIVE = __import__("os").environ.get("REC_LIVE", "1") != "0"
POISON = {"r": "0xDEADBEEFu", "f": "-1.2345e300", "ps1": "-1.2345e300"} \
    if __import__("os").environ.get("REC_LIVE") == "poison" else None

# The instructions of an emptied debug print: it makes a stack frame, stores its
# arguments there and returns. The game calls seven of these 544 times; inlining leaves
# out all of it.
EMPTIED = re.compile(r"ea = c->r\[1\] \+ 0x\w+; WR(?:32|64)S\(ea, c->[rf]\[\d+\](?:\.u)?\);(?: c->r\[1\] = ea;)?"
                     r"|if \(CRBIT\(c, 6\) == 0\) \{ goto L_\w+; \}|c->r\[1\] = c->r\[1\] \+ 0x\w+;")

RAM_BASE_REGS = (1, 2, 13)
RAM_ACCESS = re.compile(r"\b(RD8|RD16|RD32|RD64|WR8|WR16|WR32|WR64|LDF32|STF32)\(")

TEXT_LO, TEXT_HI = 0x80003100, 0x802A6B00
DATA_LO, DATA_HI = 0x802A6B00, 0x80633000
M32 = 0xFFFFFFFF


class Unimpl(Exception):
    def __init__(self, mnem):
        super().__init__(mnem)
        self.mnem = mnem


def sx16(v):
    return v - 0x10000 if v & 0x8000 else v


def hx(v):
    return f"0x{v & M32:X}u"


def mask32(mb, me):
    if mb <= me:
        m = (M32 >> mb) & (M32 << (31 - me))
    else:
        m = (M32 >> mb) | (M32 << (31 - me))
    return m & M32


def branch_target(pc, ins):
    """Return (target, link, kind) for b/bc, else None."""
    op = ins >> 26
    if op == 18:
        li = ins & 0x03FFFFFC
        if li & 0x02000000:
            li -= 0x04000000
        tgt = li if ins & 2 else pc + li
        return tgt & M32, ins & 1, "b"
    if op == 16:
        bd = sx16(ins & 0xFFFC)
        tgt = bd if ins & 2 else pc + bd
        return tgt & M32, ins & 1, "bc"
    return None


PS_XO5 = {10: "ps_sum0", 11: "ps_sum1", 12: "ps_muls0", 13: "ps_muls1", 14: "ps_madds0",
          15: "ps_madds1", 18: "ps_div", 20: "ps_sub", 21: "ps_add", 23: "ps_sel", 24: "ps_res",
          25: "ps_mul", 26: "ps_rsqrte", 28: "ps_msub", 29: "ps_madd", 30: "ps_nmsub", 31: "ps_nmadd"}
PS_XO10 = {0: "ps_cmpu0", 32: "ps_cmpo0", 40: "ps_neg", 64: "ps_cmpu1", 72: "ps_mr", 96: "ps_cmpo1",
           136: "ps_nabs", 264: "ps_abs", 528: "ps_merge00", 560: "ps_merge01", 592: "ps_merge10",
           624: "ps_merge11", 1014: "dcbz_l"}
PS_XO6 = {6: "psq_lx", 7: "psq_stx", 38: "psq_lux", 39: "psq_stux"}

D_LOADS = {32: ("RD32(ea)", 0), 33: ("RD32(ea)", 1), 34: ("RD8(ea)", 0), 35: ("RD8(ea)", 1),
           40: ("RD16(ea)", 0), 41: ("RD16(ea)", 1),
           42: ("(uint32_t)(int32_t)(int16_t)RD16(ea)", 0), 43: ("(uint32_t)(int32_t)(int16_t)RD16(ea)", 1)}
D_STORES = {36: ("WR32", 0), 37: ("WR32", 1), 38: ("WR8", 0), 39: ("WR8", 1), 44: ("WR16", 0), 45: ("WR16", 1)}
D_CASTS = {"WR32": "", "WR8": "(uint8_t)", "WR16": "(uint16_t)"}
X_MEM = {  # xo10: (kind, op, update)
    23: ("ld", "RD32(ea)", 0), 55: ("ld", "RD32(ea)", 1), 87: ("ld", "RD8(ea)", 0), 119: ("ld", "RD8(ea)", 1),
    279: ("ld", "RD16(ea)", 0), 311: ("ld", "RD16(ea)", 1),
    343: ("ld", "(uint32_t)(int32_t)(int16_t)RD16(ea)", 0), 375: ("ld", "(uint32_t)(int32_t)(int16_t)RD16(ea)", 1),
    534: ("ld", "__builtin_bswap32(RD32(ea))", 0), 790: ("ld", "__builtin_bswap16(RD16(ea))", 0),
    151: ("st", "WR32", 0), 183: ("st", "WR32", 1), 215: ("st", "WR8", 0), 247: ("st", "WR8", 1),
    407: ("st", "WR16", 0), 439: ("st", "WR16", 1),
    662: ("stbr", "WR32", 0), 918: ("stbr", "WR16", 0),
    535: ("lfs", None, 0), 567: ("lfs", None, 1), 599: ("lfd", None, 0), 631: ("lfd", None, 1),
    663: ("stfs", None, 0), 695: ("stfs", None, 1), 727: ("stfd", None, 0), 759: ("stfd", None, 1),
    983: ("stfiw", None, 0),
}
X_LOGIC = {28: "{s} & {b}", 60: "{s} & ~{b}", 444: "{s} | {b}", 124: "~({s} | {b})", 316: "{s} ^ {b}",
           284: "~({s} ^ {b})", 412: "{s} | ~{b}", 476: "~({s} & {b})"}
X_NOP = {86, 54, 278, 246, 470, 982, 598, 854}
ARITH = {8, 10, 11, 40, 75, 104, 136, 138, 200, 202, 232, 234, 235, 266, 459, 491}
CR_OPS = {257: "{a} & {b}", 449: "{a} | {b}", 193: "{a} ^ {b}", 225: "!({a} & {b})", 33: "!({a} | {b})",
          289: "!({a} ^ {b})", 129: "{a} & !{b}", 417: "{a} | !{b}"}
FP5 = {18: "{a} / {b}", 20: "{a} - {b}", 21: "{a} + {b}", 25: "{a} * {c}", 28: "{a} * {c} - {b}",
       29: "{a} * {c} + {b}", 30: "-({a} * {c} - {b})", 31: "-({a} * {c} + {b})"}


class Translator:
    def __init__(self):
        self.mem = Mem(DOL)
        self.funcs = {}  # addr -> (name, size)
        for line in SYMBOLS.read_text().splitlines():
            m = SYM_RE.match(line)
            if not m or m.group(2) not in (".init", ".text") or "type:function" not in m.group(4):
                continue
            sz = re.search(r"size:0x([0-9A-Fa-f]+)", m.group(4))
            if sz and int(sz.group(1), 16):
                self.funcs[int(m.group(3), 16)] = (m.group(1), int(sz.group(1), 16))
        # Code addresses stored in data: jump-table entries and function pointers.
        self.code_ptrs = set()
        for a, s, o in self.mem.segs:
            if DATA_LO <= a < DATA_HI:
                blob = self.mem.data[o:o + s]
                for i in range(0, len(blob) - 3, 4):
                    v = struct.unpack_from(">I", blob, i)[0]
                    if TEXT_LO <= v < TEXT_HI and not v & 3:
                        self.code_ptrs.add(v)
        self.translated = set()

    def words(self, addr, size):
        raw = self.mem.read(addr, size)
        return [(addr + i * 4, w) for i, w in enumerate(struct.unpack(f">{size // 4}I", raw))]

    # ---------- call graph ----------
    def callees(self, addr):
        name, size = self.funcs[addr]
        out = set()
        for pc, ins in self.words(addr, size):
            bt = branch_target(pc, ins)
            if bt and not (addr <= bt[0] < addr + size) and bt[0] in self.funcs:
                out.add(bt[0])
        return out

    def owner(self, a):
        """Start address of the function containing a, or None."""
        if not hasattr(self, "_starts"):
            self._starts = sorted(self.funcs)
        import bisect
        i = bisect.bisect_right(self._starts, a) - 1
        if i < 0:
            return None
        s = self._starts[i]
        return s if s <= a < s + self.funcs[s][1] else None

    def find_entries(self):
        """Direct call/branch targets that land in the middle of another function
        (e.g. CodeWarrior's _savefpr_NN). Each gets its own C entry function.
        Returns {entry address: owning function address}."""
        entries = {}
        for f, (_, sz) in self.funcs.items():
            for pc, ins in self.words(f, sz):
                bt = branch_target(pc, ins)
                if not bt or f <= bt[0] < f + sz or bt[0] in self.funcs:
                    continue
                o = self.owner(bt[0])
                if o is not None:
                    entries[bt[0]] = o
        return entries

    def closure(self, roots):
        seen, todo = set(), list(roots)
        while todo:
            a = todo.pop()
            if a in seen:
                continue
            seen.add(a)
            todo.extend(self.callees(a) - seen)
        return seen

    # ---------- per-function emission ----------
    def call_stmt(self, tgt):
        if tgt in self.translated:
            return f"f_{tgt:08X}(c);"
        return f"ppc_call(c, {hx(tgt)});"

    def branch_to(self, tgt, link, pc=None):
        if link:
            return self.call_stmt(tgt)
        if self.start <= tgt < self.end:
            # backward branches (loops) poll for interrupts, so busy-wait loops see them
            if pc is not None and tgt <= pc:
                return f"REC_LOOP_AT(c, {hx(self.start)}); goto L_{tgt:08X};"
            return f"goto L_{tgt:08X};"
        return self.call_stmt(tgt) + " return;"

    @staticmethod
    def bc_cond(bo, bi):
        pre, parts = "", []
        if not bo & 4:
            pre = "c->ctr--;"
            parts.append("c->ctr == 0" if bo & 2 else "c->ctr != 0")
        if not bo & 16:
            parts.append(f"CRBIT(c, {bi}) == {(bo >> 3) & 1}")
        return pre, " && ".join(parts) or "1"

    def guarded(self, pre, cond, stmt):
        out = [pre] if pre else []
        out.append(stmt if cond == "1" else f"if ({cond}) {{ {stmt} }}")
        return out

    def jump_switch(self):
        cases = " ".join(f"case {hx(t)}: goto L_{t:08X};" for t in sorted(self.jt_labels))
        return f"switch (c->ctr) {{ {cases} default: ppc_call(c, c->ctr); return; }}"

    def insn(self, pc, ins):
        op = ins >> 26
        rd, ra, rb, rc = (ins >> 21) & 31, (ins >> 16) & 31, (ins >> 11) & 31, (ins >> 6) & 31
        imm, simm, Rc = ins & 0xFFFF, sx16(ins & 0xFFFF), ins & 1
        R = lambda n: f"c->r[{n}]"  # noqa: E731
        F = lambda n: f"c->f[{n}]"  # noqa: E731
        out = []

        def cr0(dst):
            if Rc:
                out.append(f"CR0(c, {dst});")

        if ins == 0:
            return ["/* padding */"]
        if op == 7:
            out.append(f"{R(rd)} = (uint32_t)((int64_t)(int32_t){R(ra)} * {simm});")
        elif op == 8:
            out.append(f"t = (uint64_t)(uint32_t)~{R(ra)} + {hx(simm)} + 1; {R(rd)} = (uint32_t)t; c->xer_ca = (uint32_t)(t >> 32);")
        elif op == 10:
            out.append(f"cr_cmp_u(c, {rd >> 2}, {R(ra)}, {hx(imm)});")
        elif op == 11:
            out.append(f"cr_cmp_s(c, {rd >> 2}, (int32_t){R(ra)}, {simm});")
        elif op in (12, 13):
            out.append(f"t = (uint64_t){R(ra)} + {hx(simm)}; {R(rd)} = (uint32_t)t; c->xer_ca = (uint32_t)(t >> 32);")
            if op == 13:
                out.append(f"CR0(c, {R(rd)});")
        elif op == 14:
            out.append(f"{R(rd)} = {R(ra) + ' + ' if ra else ''}{hx(simm)};")
        elif op == 15:
            out.append(f"{R(rd)} = {R(ra) + ' + ' if ra else ''}{hx(imm << 16)};")
        elif op in (16, 18):
            tgt, link, kind = branch_target(pc, ins)
            if kind == "b":
                out.append(self.branch_to(tgt, link, pc))
            else:
                pre, cond = self.bc_cond(rd, ra)
                out += self.guarded(pre, cond, self.branch_to(tgt, link, pc))
        elif op == 17:
            raise Unimpl("sc")
        elif op == 19:
            xo = (ins >> 1) & 0x3FF
            if xo == 16:
                pre, cond = self.bc_cond(rd, ra)
                out += self.guarded(pre, cond, "ppc_call(c, c->lr);" if Rc else "return;")
            elif xo == 528:
                _, cond = self.bc_cond(rd | 4, ra)
                out += self.guarded("", cond, "ppc_call(c, c->ctr);" if Rc else self.jump_switch())
            elif xo == 0:
                out.append(f"c->cr[{rd >> 2}] = c->cr[{ra >> 2}];")
            elif xo == 150:
                out.append("/* isync */")
            elif xo in CR_OPS:
                expr = CR_OPS[xo].format(a=f"CRBIT(c, {ra})", b=f"CRBIT(c, {rb})")
                out.append(f"SETCRBIT(c, {rd}, {expr});")
            else:
                raise Unimpl(f"op19_{xo}")
        elif op in (20, 21, 23):
            m = mask32(rc, (ins >> 1) & 31)
            sh = f"{R(rb)} & 31" if op == 23 else str(rb)
            rot = f"ROTL32({R(rd)}, {sh})"
            if op == 20:
                out.append(f"{R(ra)} = ({rot} & {hx(m)}) | ({R(ra)} & {hx(~m)});")
            else:
                out.append(f"{R(ra)} = {rot} & {hx(m)};")
            cr0(R(ra))
        elif op in (24, 25, 26, 27, 28, 29):
            sym = {24: "|", 25: "|", 26: "^", 27: "^", 28: "&", 29: "&"}[op]
            val = imm << 16 if op in (25, 27, 29) else imm
            out.append(f"{R(ra)} = {R(rd)} {sym} {hx(val)};")
            if op in (28, 29):
                out.append(f"CR0(c, {R(ra)});")
        elif op == 31:
            out += self.op31(ins, rd, ra, rb, Rc, R, F)
        elif op in D_LOADS or op in D_STORES or 48 <= op <= 55:
            upd = (op in D_LOADS and D_LOADS[op][1]) or (op in D_STORES and D_STORES[op][1]) or (op & 1 and op >= 48)
            base = f"{R(ra)} + " if (ra or upd) else ""
            out.append(f"ea = {base}{hx(simm)};")
            if op in D_LOADS:
                out.append(f"{R(rd)} = {D_LOADS[op][0]};")
            elif op in D_STORES:
                fn = D_STORES[op][0]
                out.append(f"{fn}(ea, {D_CASTS[fn]}{R(rd)});")
            elif op in (48, 49):
                out.append(f"{F(rd)}.d = LDF32(ea); c->ps1[{rd}] = {F(rd)}.d;")
            elif op in (50, 51):
                out.append(f"{F(rd)}.u = RD64(ea);")
            elif op in (52, 53):
                out.append(f"STF32(ea, {F(rd)}.d);")
            else:
                out.append(f"WR64(ea, {F(rd)}.u);")
            if upd:
                out.append(f"{R(ra)} = ea;")
        elif op in (46, 47):
            out.append(f"ea = {R(ra) + ' + ' if ra else ''}{hx(simm)};")
            # unrolled, so every register is named by a constant (see localize)
            for n in range(rd, 32):
                off = f"ea + {hx(4 * (n - rd))}" if n > rd else "ea"
                out.append(f"c->r[{n}] = RD32({off});" if op == 46 else f"WR32({off}, c->r[{n}]);")
        elif op in (56, 57, 60, 61):
            w, i = (ins >> 15) & 1, (ins >> 12) & 7
            d12 = ins & 0xFFF
            d12 = d12 - 0x1000 if d12 & 0x800 else d12
            upd = op in (57, 61)
            out.append(f"ea = {R(ra) + ' + ' if (ra or upd) else ''}{hx(d12)};")
            out.append(psq(op < 60, rd, w, i))
            if upd:
                out.append(f"{R(ra)} = ea;")
        elif op == 4:
            out += self.op4(ins, rd, ra, rb, rc, R)
        elif op == 59:
            xo5 = (ins >> 1) & 0x1F
            a, b, cc = F(ra) + ".d", F(rb) + ".d", F(rc) + ".d"
            if xo5 in FP5:
                expr = FP5[xo5].format(a=a, b=b, c=cc)
            elif xo5 == 24:
                expr = f"1.0 / {b}"
            else:
                raise Unimpl(f"op59_{xo5}")
            out.append(f"{F(rd)}.d = (double)(float)({expr}); c->ps1[{rd}] = {F(rd)}.d;")
        elif op == 63:
            out += self.op63(ins, rd, ra, rb, rc, F)
        else:
            raise Unimpl(f"op{op}")
        if RAM_BASES and ra in RAM_BASE_REGS and (op in D_LOADS or op in D_STORES or 46 <= op <= 55):
            out = [RAM_ACCESS.sub(r"\1S(", s) for s in out]
        return out

    def op31(self, ins, rd, ra, rb, Rc, R, F):
        xo10, xo9 = (ins >> 1) & 0x3FF, (ins >> 1) & 0x1FF
        a, b, s = R(ra), R(rb), R(rd)
        out = []
        if xo9 in ARITH:
            d = R(rd)
            ca = "c->xer_ca"
            carry = {
                10: f"(uint64_t){a} + {b}", 8: f"(uint64_t)(uint32_t)~{a} + {b} + 1",
                138: f"(uint64_t){a} + {b} + {ca}", 136: f"(uint64_t)(uint32_t)~{a} + {b} + {ca}",
                202: f"(uint64_t){a} + {ca}", 200: f"(uint64_t)(uint32_t)~{a} + {ca}",
                234: f"(uint64_t){a} + {ca} + 0xFFFFFFFFu", 232: f"(uint64_t)(uint32_t)~{a} + {ca} + 0xFFFFFFFFu",
            }
            plain = {
                266: f"{a} + {b}", 40: f"{b} - {a}", 104: f"0u - {a}",
                235: f"(uint32_t)((int64_t)(int32_t){a} * (int32_t){b})",
                75: f"(uint32_t)(((int64_t)(int32_t){a} * (int32_t){b}) >> 32)",
                11: f"(uint32_t)(((uint64_t){a} * {b}) >> 32)",
                491: f"DIVW((int32_t){a}, (int32_t){b})", 459: f"DIVWU({a}, {b})",
            }
            if xo9 in carry:
                out.append(f"t = {carry[xo9]}; {d} = (uint32_t)t; {ca} = (uint32_t)(t >> 32);")
            else:
                out.append(f"{d} = {plain[xo9]};")
            if Rc:
                out.append(f"CR0(c, {d});")
            return out
        if xo10 in (0, 32):
            fn = "cr_cmp_s" if xo10 == 0 else "cr_cmp_u"
            cast = "(int32_t)" if xo10 == 0 else ""
            return [f"{fn}(c, {rd >> 2}, {cast}{a}, {cast}{b});"]
        if xo10 in X_LOGIC:
            out.append(f"{a} = {X_LOGIC[xo10].format(s=s, b=b)};")
        elif xo10 == 24:
            out.append(f"{a} = ({b} & 0x20) ? 0 : {s} << ({b} & 31);")
        elif xo10 == 536:
            out.append(f"{a} = ({b} & 0x20) ? 0 : {s} >> ({b} & 31);")
        elif xo10 == 792:
            out.append(f"{a} = SRAW(c, {s}, {b});")
        elif xo10 == 824:
            out.append(f"{a} = SRAW(c, {s}, {rb});")
        elif xo10 == 26:
            out.append(f"{a} = {s} ? (uint32_t)__builtin_clz({s}) : 32;")
        elif xo10 == 922:
            out.append(f"{a} = (uint32_t)(int32_t)(int16_t){s};")
        elif xo10 == 954:
            out.append(f"{a} = (uint32_t)(int32_t)(int8_t){s};")
        elif xo10 == 19:
            return [f"{R(rd)} = GETCR(c);"]
        elif xo10 == 144:
            return [f"SETCR(c, {s}, {hx((ins >> 12) & 0xFF)});"]
        elif xo10 == 83:
            return [f"{R(rd)} = c->msr;"]
        elif xo10 == 146:
            return [f"c->msr = {s};"]
        elif xo10 in (339, 467, 371):
            spr = ra | (rb << 5)
            if xo10 == 371:
                return [f"{R(rd)} = (uint32_t)((ppc_timebase() + ppc_tb_offset) >> {32 if spr == 269 else 0});"]
            lv = {8: "c->lr", 9: "c->ctr"}.get(spr)
            if spr == 1:
                if xo10 == 339:
                    return [f"{R(rd)} = (c->xer_so << 31) | (c->xer_ca << 29);"]
                return [f"c->xer_so = ({s} >> 31) & 1; c->xer_ca = ({s} >> 29) & 1;"]
            if lv is None:
                lv = f"c->gqr[{spr - 912}]" if 912 <= spr <= 919 else f"c->spr[{spr}]"
            return [f"{R(rd)} = {lv};" if xo10 == 339 else f"{lv} = {s};"]
        elif xo10 in X_MEM:
            kind, fn, upd = X_MEM[xo10]
            out.append(f"ea = {a + ' + ' if (ra or upd) else ''}{b};")
            if kind == "ld":
                out.append(f"{R(rd)} = {fn};")
            elif kind == "st":
                out.append(f"{fn}(ea, {D_CASTS[fn]}{s});")
            elif kind == "stbr":
                bs = "__builtin_bswap32" if fn == "WR32" else "__builtin_bswap16"
                out.append(f"{fn}(ea, {bs}({D_CASTS[fn]}{s}));")
            elif kind == "lfs":
                out.append(f"{F(rd)}.d = LDF32(ea); c->ps1[{rd}] = {F(rd)}.d;")
            elif kind == "lfd":
                out.append(f"{F(rd)}.u = RD64(ea);")
            elif kind == "stfs":
                out.append(f"STF32(ea, {F(rd)}.d);")
            elif kind == "stfd":
                out.append(f"WR64(ea, {F(rd)}.u);")
            elif kind == "stfiw":
                out.append(f"WR32(ea, (uint32_t){F(rd)}.u);")
            if upd:
                out.append(f"{a} = ea;")
            return out
        elif xo10 in (54, 86):  # dcbst, dcbf: the GPU may now see this line
            return [f"DCB_MARK({a + ' + ' if ra else ''}{b});"]
        elif xo10 in X_NOP:
            return ["/* cache/sync */"]
        elif xo10 == 1014:
            return [f"DCBZ({a + ' + ' if ra else ''}{b});"]
        else:
            raise Unimpl({4: "tw", 20: "lwarx", 150: "stwcx."}.get(xo10, f"op31_{xo10}"))
        if Rc:
            out.append(f"CR0(c, {a});")
        return out

    def op4(self, ins, rd, ra, rb, rc, R):
        """Paired-single arithmetic and indexed psq loads/stores (primary opcode 4)."""
        xo5, xo6, xo10 = (ins >> 1) & 0x1F, (ins >> 1) & 0x3F, (ins >> 1) & 0x3FF
        if xo6 in PS_XO6:
            w, i = (ins >> 10) & 1, (ins >> 7) & 7
            upd = xo6 in (38, 39)
            out = [f"ea = {R(ra) + ' + ' if (ra or upd) else ''}{R(rb)};",
                   psq(xo6 in (6, 38), rd, w, i)]
            if upd:
                out.append(f"{R(ra)} = ea;")
            return out

        p0 = lambda n: f"c->f[{n}].d"  # noqa: E731
        p1 = lambda n: f"c->ps1[{n}]"  # noqa: E731
        a0, a1, b0, b1, c0, c1 = p0(ra), p1(ra), p0(rb), p1(rb), p0(rc), p1(rc)

        def pair(e0, e1, rnd=True):
            w = (lambda e: f"PS_SGL({e})") if rnd else (lambda e: e)
            return [f"{{ double t0 = {w(e0)}, t1 = {w(e1)}; {p0(rd)} = t0; {p1(rd)} = t1; }}"]

        if xo10 in PS_XO10:
            crf = rd >> 2
            if xo10 in (0, 32):
                return [f"FCMP(c, {crf}, {a0}, {b0});"]
            if xo10 in (64, 96):
                return [f"FCMP(c, {crf}, {a1}, {b1});"]
            if xo10 == 40:
                return pair(f"-{b0}", f"-{b1}", False)
            if xo10 == 72:
                return pair(b0, b1, False)
            if xo10 == 136:
                return pair(f"-fabs({b0})", f"-fabs({b1})", False)
            if xo10 == 264:
                return pair(f"fabs({b0})", f"fabs({b1})", False)
            if xo10 == 528:
                return pair(a0, b0, False)
            if xo10 == 560:
                return pair(a0, b1, False)
            if xo10 == 592:
                return pair(a1, b0, False)
            if xo10 == 624:
                return pair(a1, b1, False)
            if xo10 == 1014:
                return [f"DCBZ({R(ra) + ' + ' if ra else ''}{R(rb)});"]
        if xo5 in PS_XO5:
            two = {
                18: (f"{a0} / {b0}", f"{a1} / {b1}"),
                20: (f"{a0} - {b0}", f"{a1} - {b1}"),
                21: (f"{a0} + {b0}", f"{a1} + {b1}"),
                25: (f"{a0} * {c0}", f"{a1} * {c1}"),
                28: (f"{a0} * {c0} - {b0}", f"{a1} * {c1} - {b1}"),
                29: (f"{a0} * {c0} + {b0}", f"{a1} * {c1} + {b1}"),
                30: (f"-({a0} * {c0} - {b0})", f"-({a1} * {c1} - {b1})"),
                31: (f"-({a0} * {c0} + {b0})", f"-({a1} * {c1} + {b1})"),
                24: (f"1.0 / {b0}", f"1.0 / {b1}"),
                26: (f"1.0 / sqrt({b0})", f"1.0 / sqrt({b1})"),
                10: (f"{a0} + {b1}", c1),
                11: (c0, f"{a0} + {b1}"),
                12: (f"{a0} * {c0}", f"{a1} * {c0}"),
                13: (f"{a0} * {c1}", f"{a1} * {c1}"),
                14: (f"{a0} * {c0} + {b0}", f"{a1} * {c0} + {b1}"),
                15: (f"{a0} * {c1} + {b0}", f"{a1} * {c1} + {b1}"),
            }
            if xo5 == 23:
                return pair(f"({a0} >= 0.0) ? {c0} : {b0}", f"({a1} >= 0.0) ? {c1} : {b1}", False)
            return pair(*two[xo5])
        raise Unimpl(f"ps_{xo10}")

    def op63(self, ins, rd, ra, rb, rc, F):
        xo5, xo10 = (ins >> 1) & 0x1F, (ins >> 1) & 0x3FF
        a, b, cc, d = F(ra) + ".d", F(rb) + ".d", F(rc) + ".d", F(rd)
        if xo5 in FP5:
            return [f"{d}.d = {FP5[xo5].format(a=a, b=b, c=cc)};"]
        if xo5 == 23:
            return [f"{d}.d = ({a} >= 0.0) ? {cc} : {b};"]
        if xo5 == 26:
            return [f"{d}.d = 1.0 / sqrt({b});"]
        if xo10 in (0, 32):
            return [f"FCMP(c, {rd >> 2}, {a}, {b});"]
        if xo10 == 12:
            return [f"{d}.d = (double)(float){b};"]
        if xo10 in (14, 15):
            return [f"{d}.u = 0xFFF8000000000000ull | (uint32_t)FCTIW({b}, {1 if xo10 == 15 else 0});"]
        bu = F(rb) + ".u"
        simple = {40: f"{bu} ^ FSIGN", 72: bu, 136: f"{bu} | FSIGN", 264: f"{bu} & ~FSIGN"}
        if xo10 in simple:
            return [f"{d}.u = {simple[xo10]};"]
        if xo10 == 583:
            return [f"{d}.u = c->fpscr;"]
        if xo10 == 711:
            return [f"c->fpscr = (uint32_t){bu};"]
        if xo10 in (38, 70):
            op = "|=" if xo10 == 38 else "&= ~"
            return [f"c->fpscr {op}(1u << {31 - rd});"]
        raise Unimpl(f"op63_{xo10}")

    def is_terminal(self, ins):
        op = ins >> 26
        if op == 18 and not ins & 1:
            return True
        if op == 19 and ((ins >> 1) & 0x3FF) in (16, 528) and not ins & 1 and (ins >> 21) & 0x14 == 0x14:
            return True
        return False

    def leaf_body(self, tgt):
        """tgt's translated instructions and branch targets, if a call to it can be
        replaced by them (see INLINE_MAX); else None"""
        cache = self.__dict__.setdefault("_leaf_cache", {})
        if tgt in cache:
            return cache[tgt]
        res = None
        if (tgt in self.funcs and tgt in self.translated and tgt not in port_overrides()
                and self.funcs[tgt][1] <= INLINE_MAX):
            size = self.funcs[tgt][1]
            end = tgt + size
            if not any(tgt < p < end for p in self.code_ptrs) and not any(tgt <= p < end for p in SPLICES):
                saved = self.start, self.end, getattr(self, "jt_labels", set())
                self.start, self.end, self.jt_labels = tgt, end, set()
                try:
                    insns = self.words(tgt, size)
                    body = [(pc, ins, " ".join(self.insn(pc, ins))) for pc, ins in insns]
                    labels = set()
                    for pc, ins in insns:
                        bt = branch_target(pc, ins)
                        if bt and tgt <= bt[0] < end and not bt[1]:
                            labels.add(bt[0])
                    ok = self.is_terminal(insns[-1][1]) and not any(
                        LOC_SYNC.search(t) and LOC_SYNC.search(t).group("call") or "c->lr" in t or "switch" in t
                        for _, _, t in body)
                    if ok and LIVE and all(EMPTIED.fullmatch(t) for _, _, t in body[:-1]):
                        body, labels = body[-1:], set()
                    if ok and PRIVATE:
                        # its private registers get numbers of their own (r131 for r31), as
                        # the caller has its own r31
                        body, priv = private_saves(body, self.is_terminal)
                        body = [(pc, ins, LOC_REG.sub(lambda m: f"c->{m.group(1)}[{int(m.group(2)) + 100}]"
                                                      if (m.group(1), int(m.group(2))) in priv else m.group(0), t))
                                for pc, ins, t in body]
                        self.__dict__.setdefault("_leaf_priv", {})[tgt] = frozenset((k, x + 100) for k, x in priv)
                    res = (body, labels) if ok else None
                except Unimpl:
                    res = None
                finally:
                    self.start, self.end, self.jt_labels = saved
        cache[tgt] = res
        return res

    def inline_leaves(self, body, labels):
        """Calls to small leaf functions replaced by the functions' instructions: the
        caller keeps its registers in locals across them instead of storing them for
        the call and loading them again after it. The copy's labels are renamed (a
        made-up address per copy, 0xE0000000 up) and its returns become jumps to the
        instruction after the call."""
        out, n = [], 0
        for pc, ins, text in body:
            m = CALL_ONLY.fullmatch(text) if ins is not None and ins >> 26 == 18 and ins & 3 == 1 else None
            leaf = self.leaf_body(int(m.group(1), 16)) if m else None
            if not leaf or pc + 4 >= self.end:
                out.append((pc, ins, text))
                continue
            tgt, after = int(m.group(1), 16), pc + 4
            self.leaf_privs |= self.__dict__.get("_leaf_priv", {}).get(tgt, frozenset())
            n += 1
            base = 0xE0000000 + n * 0x1000

            def ren(t, base=base, tgt=tgt):
                return re.sub(r"\bL_([0-9A-F]{8})\b", lambda mm: f"L_{base + int(mm.group(1), 16) - tgt:08X}", t)

            out.append((pc, ins, f"/* inlined f_{tgt:08X} */"))
            lbody, llabels = leaf
            for cpc, cins, ctext in lbody:
                out.append((base + cpc - tgt, cins, re.sub(r"\breturn;", f"goto L_{after:08X};", ren(ctext))))
            labels.add(after)
            labels |= {base + l - tgt for l in llabels}
        return out

    def function(self, addr, unimpl_counter=None):
        """Translate the function starting at addr"""
        return self.emit(self.prepare(addr, unimpl_counter))

    def prepare(self, addr, unimpl_counter=None):
        """The function starting at addr as C statements that work on the Cpu struct.
        addr may also be a mid-function entry point: then the code from addr to the
        owning function's end is used."""
        if addr in self.funcs:
            name, size = self.funcs[addr]
        else:
            own = self.owner(addr)
            oname, osize = self.funcs[own]
            name, size = f"{oname} + 0x{addr - own:X} (entry point)", own + osize - addr
        self.start, self.end = addr, addr + size
        insns = self.words(addr, size)
        labels = set()
        for pc, ins in insns:
            bt = branch_target(pc, ins)
            if bt and self.start <= bt[0] < self.end and not bt[1]:
                labels.add(bt[0])
        self.jt_labels = {p for p in self.code_ptrs if self.start <= p < self.end}
        labels |= self.jt_labels
        # restrict: the Cpu struct is only reached through c while the function runs.
        # Without it, every guest memory store (through a byte pointer) might change
        # the registers as far as the C compiler knows, so it reloads them all.
        # rec_mb: the MEM1 base in a local (see REC_MEMBASE in ppc_runtime.h)
        lines = [f"/* {name} */", f"REC_WEAK void f_{addr:08X}(Cpu *restrict c)", "{",
                 "    uint8_t *const rec_mb = ppc_mem;",
                 "    const uintptr_t rec_mbs = (uintptr_t)ppc_mem - 0x80000000u;",
                 "    uint32_t ea = 0;", "    uint64_t t = 0;", "    int rec_cc = 0;",
                 "    (void)rec_mb; (void)rec_mbs; (void)ea; (void)t; (void)rec_cc;",
                 f"    REC_ENTER(c, {hx(addr)});"]
        n_unimpl = 0
        last = 0
        body = []
        splices = []
        for pc, ins in insns:
            try:
                stmts = self.insn(pc, ins)
            except Unimpl as e:
                n_unimpl += 1
                if unimpl_counter is not None:
                    unimpl_counter[e.mnem] += 1
                stmts = [f"ppc_unimpl(c, {hx(pc)}, {hx(ins)}); /* {e.mnem} */"]
            if pc in SPLICES:
                stmts.insert(0, f"rec_splice_{pc:08X}(c);")
                splices.append(pc)
            body.append((pc, ins, " ".join(stmts)))
            if ins:
                last = ins
        if not self.is_terminal(last):
            body.append((None, None, f"{self.call_stmt(self.end)} /* falls through */"))
        self.leaf_privs = frozenset()
        if INLINE_MAX:
            body = self.inline_leaves(body, labels)
        if FOLD_CONST:
            body = fold_sqrt(fold_constants(body, self.mem), labels, self.is_terminal)
        if RAM_BASES:
            body = ram_copies(body, self.is_terminal)
        priv = frozenset()
        if PRIVATE and addr in self.funcs:
            body, priv = private_saves(body, self.is_terminal)
        priv |= self.leaf_privs
        self.priv, self.leaks = priv, eabi_leaks(body, priv)
        body = drop_dead_ps1(body)
        if CR_FUSE:
            body = fuse_cr(body, labels, self.is_terminal)
        if LIVE:  # ori r0,r0,0 does nothing
            body = [(pc, ins, "/* nop */" if text == "c->r[0] = c->r[0] | 0x0u;" else text) for pc, ins, text in body]
        return addr, lines, body, labels, priv, splices, n_unimpl, len(insns)

    def emit(self, prepared, need=None):
        """The C lines of a prepared function, its registers in locals. need: what each
        call, return and poll needs of the scratch registers (live.py)"""
        addr, lines, body, labels, priv, splices, n_unimpl, n_insns = prepared
        decls, body = localize(body, labels, self.is_terminal, priv, need)
        # weak no-op default, so builds without src/port (the differential tests) link
        lines = [f"REC_WEAK void rec_splice_{pc:08X}(Cpu *c) {{ (void)c; }}" for pc in splices] + lines
        lines += decls
        for pc, ins, text in body:
            if pc in labels:
                lines.append(f"L_{pc:08X}:;")
            lines.append(f"    /* {pc:08X}: {ins:08X} */ " + text if pc is not None else "    " + text)
        lines.append("}")
        return lines, n_unimpl, n_insns


# Float constants: the compiler put them in .sdata2, which is read-only, and loads them
# relative to r2. Such a load becomes the value itself (LDF32K / LDF64K, a C literal):
# no memory access, byte swap or conversion. Not in the few functions that use r2 for
# something else. REC_FOLD_CONST=0 turns it off, and the square roots with it.
FOLD_CONST = __import__("os").environ.get("REC_FOLD_CONST", "1") == "1"
SDA2_BASE = 0x80633F40  # r2, set by __init_registers
SDATA2 = (0x8062BF40, 0x80632880)
FCONST = re.compile(r"ea = c->r\[2\] \+ 0x([0-9A-F]+)u; c->f\[(\d+)\]\.(?:d = (LDF32)|u = (RD64))S?\(ea\);")


def fold_constants(body, mem):
    if any(re.search(r"c->r\[2\] = (?!=)", text) for _, _, text in body):
        return body

    def sub(m):
        a = (SDA2_BASE + int(m.group(1), 16)) & 0xFFFFFFFF
        n = 4 if m.group(3) else 8
        if not SDATA2[0] <= a <= SDATA2[1] - n:
            return m.group(0)
        v = struct.unpack(">f" if n == 4 else ">d", mem.read(a, n))[0]
        if v != v or v in (float("inf"), float("-inf")):
            return m.group(0)
        return f"c->f[{m.group(2)}].d = LDF{8 * n}K({v.hex()});"
    return [(pc, ins, FCONST.sub(sub, text)) for pc, ins, text in body]


# Square roots. The compiler's sqrtf(x) is an estimate of 1 / sqrt(x) (frsqrte), three
# Newton steps y = 0.5 * y * (3 - x * y * y) in double precision, then (float)(x * y).
# For a single-precision x > 0 that is exactly the correctly rounded square root
# (compared for every mantissa and both exponent parities), so the last instruction,
# the frsp, takes it from sqrtf (REC_SQRTS): the double division, square root and steps
# before it are dropped by the C compiler wherever nothing else reads them.
SQ_EST = re.compile(r"^c->f\[(\d+)\]\.d = 1\.0 / sqrt\(c->f\[(\d+)\]\.d\);$")
SQ_MUL = re.compile(r"^c->f\[(\d+)\]\.d = c->f\[(\d+)\]\.d \* c->f\[(\d+)\]\.d;$")
SQ_NMSUB = re.compile(r"^c->f\[(\d+)\]\.d = -\(c->f\[(\d+)\]\.d \* c->f\[(\d+)\]\.d - c->f\[(\d+)\]\.d\);$")
SQ_RSP = re.compile(r"^c->f\[(\d+)\]\.d = \(double\)\(float\)c->f\[(\d+)\]\.d;")
SQ_CONST = re.compile(r"c->f\[(\d+)\]\.d = LDF64K\(([^)]*)\);")
sqrt_sites = [0, 0]  # found, replaced


def fold_sqrt(body, labels, is_terminal):
    out = list(body)
    preds = None

    def single(i, reg):
        """Whether f[reg] holds a single-precision value before instruction i on every way
        to it: each definition that reaches it is one, or copies one."""
        nonlocal preds
        if preds is None:
            index = {pc: k for k, (pc, _, _) in enumerate(body)}
            preds = [[] for _ in body]
            for k, (_, ins, text) in enumerate(body):
                if k + 1 < len(body) and not (ins is None or is_terminal(ins)):
                    preds[k + 1].append(k)
                for g in LOC_GOTO.findall(text):
                    if int(g, 16) in index:
                        preds[index[int(g, 16)]].append(k)
        seen, todo = set(), [(k, reg) for k in preds[i]] if i else []
        if not todo:
            return False
        while todo:
            k, r = todo.pop()
            if (k, r) in seen:
                continue
            seen.add((k, r))
            text = body[k][2]
            m = LOC_SYNC.search(text)
            if m and m.group("call") and not m.group("ret") and r < 14:
                return False
            kind = write_kinds(text).get(("f", r))
            if kind is False:
                return False
            regs = [] if kind is True else [r]
            if isinstance(kind, set):
                if any(s[0] != "f" for s in kind):
                    return False
                regs = [s[1] for s in kind]
            if "if (" in text and r not in regs:
                regs.append(r)
            if regs and (k == 0 or not preds[k]):
                return False  # the value on entry
            todo += [(p, s) for p in preds[k] for s in regs]
        return True

    def last_def(i, reg):
        """The instruction before i that sets f[reg] on every way to i, or None."""
        for j in range(i, -1, -1):
            text = body[j][2]
            if j < i:
                if ("f", reg) in loc_writes(text):
                    return None if "if (" in text else j
                if re.search(r"\bf_[0-9A-F]{8}\(c\)|ppc_call\(|ppc_unimpl\(|rec_splice_|REC_LOOP", text):
                    return None
            if body[j][0] in labels:
                return None
        return None

    def constant(i, reg, want):
        j = last_def(i, reg)
        m = j is not None and SQ_CONST.search(body[j][2])
        return bool(m) and int(m.group(1)) == reg and float.fromhex(m.group(2)) == want

    for i, (_, _, text) in enumerate(body):
        m = SQ_EST.match(text)
        if not m:
            continue
        sqrt_sites[0] += 1
        x = int(m.group(2))
        d = last_def(i, x)
        if (d is None or write_kinds(body[d][2]).get(("f", x)) is not True) and not (LIVE and single(i, x)):
            continue
        val = {x: "x"}
        if int(m.group(1)) == x:
            continue
        val[int(m.group(1))] = ("y", 0)
        for j in range(i + 1, min(i + 40, len(body))):
            pc, ins, t = body[j]
            if pc in labels or BARRIER.search(t):
                break
            r = SQ_RSP.match(t)
            if r and val.get(int(r.group(2))) == "root" and val.get(x) == "x":
                out[j] = (pc, ins, SQ_RSP.sub(f"c->f[{r.group(1)}].d = (double)(float)REC_SQRTS(c->f[{x}].d);", t, count=1))
                sqrt_sites[1] += 1
                break
            new = None
            m = SQ_MUL.match(t)
            n = SQ_NMSUB.match(t)
            if m:
                a, b = int(m.group(2)), int(m.group(3))
                for p, q in ((a, b), (b, a)):
                    vp, vq = val.get(p), val.get(q)
                    if isinstance(vp, tuple) and vp[0] == "y":
                        if vq == vp:
                            new = ("yy", vp[1])
                        elif vq == "x" and vp[1] == 3:
                            new = "root"
                        elif vq is None and constant(j, q, 0.5):
                            new = ("half", vp[1])
                    elif isinstance(vp, tuple) and vp[0] == "half" and vq == ("step", vp[1]):
                        new = ("y", vp[1] + 1)
                    if new:
                        break
            elif n:
                a, b, k = (int(g) for g in n.groups()[1:])
                for p, q in ((a, b), (b, a)):
                    vq = val.get(q)
                    if val.get(p) == "x" and isinstance(vq, tuple) and vq[0] == "yy" and val.get(k) is None \
                            and constant(j, k, 3.0):
                        new = ("step", vq[1])
            for k, reg in loc_writes(t):
                if k == "f":
                    val.pop(reg, None)
            if new:
                val[int((m or n).group(1))] = new
    return out


# Scalar single-precision results (lfs, fadds, ...) also set the register's second
# paired-single slot: ps1[n] = ps0. Most of those copies are never read: the register
# is written again first. drop_dead_ps1 removes such stores, scanning each function
# backwards in program order. Conservative: any control transfer (branch, call,
# return, loop poll, unsupported instruction) counts as reading every ps1.
PS1_SCALAR = re.compile(r"c->ps1\[(\d+)\] = c->f\[\1\]\.d;")
PS1_PAIR_W = re.compile(r"c->ps1\[(\d+)\] = t1;")
PS1_ANY = re.compile(r"c->ps1\[(\d+)\]")
PSQ_L2_RE = re.compile(r"PSQ_L2\(c, ea, \d, \d, c->f\[(\d+)\]\.d, c->ps1\[(\d+)\]\)")  # writes both
BARRIER = re.compile(r"\bgoto\b|\breturn\b|\bswitch\b|\bppc_call\(|\bppc_unimpl\(|\bREC_LOOP|\bf_[0-9A-F]{8}\(c\)")


def drop_dead_ps1(body):
    out, dead = [], set()  # dead: registers whose ps1 is overwritten before any read
    for pc, ins, text in reversed(body):
        if BARRIER.search(text):
            dead = set()
            out.append((pc, ins, text))
            continue
        m = PS1_SCALAR.search(text)
        if m and int(m.group(1)) in dead:
            text = PS1_SCALAR.sub("", text).rstrip()
        rest = PSQ_L2_RE.sub("", PS1_PAIR_W.sub("", PS1_SCALAR.sub("", text)))
        writes = {int(x) for x in PS1_SCALAR.findall(text) + PS1_PAIR_W.findall(text)}
        writes |= {int(m.group(2)) for m in PSQ_L2_RE.finditer(text)}
        reads = {int(x) for x in PS1_ANY.findall(rest)}
        dead = (dead | writes) - reads
        out.append((pc, ins, text))
    out.reverse()
    return out


# Registers copied from r1, r2 or r13: big stack frames are set up through a copy of
# the stack pointer (mr r12,r1 / stmw r15,-0x44(r12)), and addresses of locals are
# formed with addi rN,r1,X. A forward pass over the function's branches finds, for
# each instruction, the registers that certainly hold such a value (set by a move or
# an add-immediate from one of them, not changed since, no call in between); loads
# and stores based on them use the "S" forms too.
COPY_OF = re.compile(r"^c->r\[(\d+)\] = (?:c->r\[(\d+)\] \| c->r\[\2\]|c->r\[(\d+)\] \+ 0x(?:[0-7]?[0-9A-F]{1,3}|FFFF[89A-F][0-9A-F]{3})u);$")
EA_BASE = re.compile(r"^ea = c->r\[(\d+)\] \+ 0x[0-9A-F]+u;")


def ram_copies(body, is_terminal):
    n = len(body)
    index = {pc: i for i, (pc, _, _) in enumerate(body) if pc is not None}
    preds = [[] for _ in range(n)]
    for i, (pc, ins, text) in enumerate(body):
        if i + 1 < n and ins is not None and not is_terminal(ins):
            preds[i + 1].append(i)
        for t in LOC_GOTO.findall(text):
            if int(t, 16) in index:
                preds[index[int(t, 16)]].append(i)
    full = frozenset(range(32))
    fixed = frozenset(RAM_BASE_REGS)

    def transfer(i, s):
        text = body[i][2]
        if any(m.group("call") for m in LOC_SYNC.finditer(text)) or "ppc_unimpl" in text:
            return fixed
        w = {x for k, x in loc_writes(text) if k == "r"}
        if not w:
            return s
        m = COPY_OF.match(text)
        if m and len(w) == 1 and int(m.group(2) or m.group(3)) in s:
            return s | {int(m.group(1))}
        return (s - w) | fixed

    ins_ = [full] * n  # optimistic start for the "must" analysis
    outs = [full] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            s = fixed if i == 0 else full
            for p in preds[i]:
                s = s & outs[p]
            if i == 0:
                s = fixed
            o = transfer(i, s)
            if s != ins_[i] or o != outs[i]:
                ins_[i], outs[i], changed = s, o, True
    out = []
    for i, (pc, ins, text) in enumerate(body):
        m = EA_BASE.match(text)
        if m and int(m.group(1)) in ins_[i] - fixed and pc is not None:
            text = RAM_ACCESS.sub(r"\1S(", text)
        elif m and BASE_TEST and int(m.group(1)) not in fixed and pc is not None:
            text = RAM_ACCESS.sub(rf"\1B(c->r[{m.group(1)}], ", text)
        out.append((pc, ins, text))
    return out


# Compare-and-branch. Most compares are read only by the conditional branch that
# follows them, so their CR field is dead after it. Then the compare's store is
# dropped and the branch tests the compared values itself: no CR byte is built,
# stored or read back. A backward liveness pass over the function's branches finds
# the dead fields. Following the EABI, a call may read cr1 (the vararg float flag)
# and a return or tail call cr2-cr4 (the caller's, which a function keeps);
# anything else that leaves the function (falling into the next one, a jump-table
# miss, an unsupported instruction, a splice) reads every field. A loop poll keeps
# the CR as it is (an interrupt or thread switch saves and restores it).
CR_FUSE = __import__("os").environ.get("REC_CR_FUSE", "1") == "1"
CR_WRITE = re.compile(r"(?:cr_cmp_[su]|FCMP)\(c, (\d), |CR0\(c, ")
CR_DEF = re.compile(r"(?P<fn>cr_cmp_[su]|FCMP)\(c, (?P<f>\d), |CR0\(c, ")
CR_MOVE = re.compile(r"c->cr\[(\d)\] = c->cr\[(\d)\];")
CR_SET = re.compile(r"SETCR\(c, [^;]*, 0x([0-9A-F]+)u\)")
CR_SETBIT = re.compile(r"SETCRBIT\(c, (\d+), ")
CR_BIT = re.compile(r"CRBIT\(c, (\d+)\)")
CR_ALL = frozenset(range(8))
CR_BRANCH = re.compile(r"^if \(CRBIT\(c, (\d+)\) == ([01])\) \{")


def call_args(text, start):
    """Split the argument list of the call whose '(' is at text[start]; returns
    (args, index after the closing parenthesis)."""
    depth, args, cur = 0, [], ""
    for k in range(start, len(text)):
        ch = text[k]
        if ch == "(":
            depth += 1
            if depth == 1:
                continue
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(cur.strip())
                return args, k + 1
        elif ch == "," and depth == 1:
            args.append(cur.strip())
            cur = ""
            continue
        cur += ch
    raise ValueError(text)


def cr_effects(text):
    """(fields read, fields written) by one translated instruction."""
    reads, writes = set(), set()
    for m in CR_BIT.finditer(text):
        reads.add(int(m.group(1)) >> 2)
    if "GETCR(c)" in text:
        reads |= CR_ALL
    for m in CR_MOVE.finditer(text):
        writes.add(int(m.group(1)))
        reads.add(int(m.group(2)))
    for m in CR_SET.finditer(text):
        writes |= {i for i in range(8) if int(m.group(1), 16) & (0x80 >> i)}
    for m in CR_SETBIT.finditer(text):
        reads.add(int(m.group(1)) >> 2)  # a partial write keeps the other bits
        writes.add(int(m.group(1)) >> 2)
    for m in CR_DEF.finditer(text):
        writes.add(int(m.group("f")) if m.group("f") else 0)
    # leaving the function, or calling out of it
    if "falls through" in text or "switch (" in text or "ppc_unimpl(" in text or "rec_splice_" in text:
        reads |= CR_ALL
    for m in LOC_SYNC.finditer(text):
        if m.group("call") and not m.group("ret"):
            reads.add(1)
        elif m.group("call") or m.group("lone"):
            reads |= {2, 3, 4}
    return frozenset(reads), frozenset(writes)


def cr_condition(fn, args, bit):
    """C condition for CR bit `bit` (0 LT, 1 GT, 2 EQ, 3 SO/unordered) of a compare."""
    if fn == "CR0":
        a, b = f"(int32_t)({args[1]})", "0"
    else:
        a, b = args[2], args[3]
    if bit == 3:
        return f"({a} != {a} || {b} != {b})" if fn == "FCMP" else "0"
    return f"({a} {('<', '>', '==')[bit]} {b})"


def fuse_cr(body, labels, is_terminal):
    n = len(body)
    index = {pc: i for i, (pc, _, _) in enumerate(body) if pc is not None}
    succs = [[] for _ in range(n)]
    for i, (pc, ins, text) in enumerate(body):
        if i + 1 < n and ins is not None and not is_terminal(ins):
            succs[i].append(i + 1)
        for t in LOC_GOTO.findall(text):
            if int(t, 16) in index:
                succs[i].append(index[int(t, 16)])
    eff = [cr_effects(text) for _, _, text in body]
    live_in = [frozenset()] * n
    changed = True
    while changed:
        changed = False
        for i in reversed(range(n)):
            lo = frozenset().union(*[live_in[s] for s in succs[i]]) if succs[i] else frozenset()
            li = eff[i][0] | (lo - eff[i][1])
            if li != live_in[i]:
                live_in[i], changed = li, True
    body = list(body)
    for i in range(n):
        pc, ins, text = body[i]
        defs = list(CR_DEF.finditer(text))
        if len(defs) != 1 or LOC_SYNC.search(text) or "goto" in text:
            continue
        m = defs[0]
        fn = m.group("fn") or "CR0"
        field = int(m.group("f")) if m.group("f") else 0
        args, end = call_args(text, text.index("(", m.start()))
        if not text[end:].startswith(";"):
            continue
        operands = {(k, int(x)) for k, x in LOC_REG.findall(" ".join(args[1:]))}
        # find the branch that reads this field, through instructions that leave it
        # alone; if they change a compared register, the compare keeps its result in
        # a C local (rec_cc) instead
        j, clobbered = i + 1, False
        while j < n and body[j][0] is not None and body[j][0] not in labels:
            r, w = eff[j]
            t = body[j][2]
            if CR_BRANCH.match(t) or field in r or field in w:
                break
            if LOC_SYNC.search(t) or "goto" in t or "switch" in t or "return" in t:
                j = n
                break
            clobbered |= bool(operands & loc_writes(t))
            j += 1
        if j >= n or body[j][0] is None or body[j][0] in labels:
            continue
        bm = CR_BRANCH.match(body[j][2])
        if not bm or int(bm.group(1)) >> 2 != field:
            continue
        rest = CR_BIT.sub("", body[j][2][bm.end():])
        if field in cr_effects(rest)[0]:
            continue
        after = frozenset().union(*[live_in[s] for s in succs[j]]) if succs[j] else frozenset()
        if field in after:
            continue
        cond = cr_condition(fn, args, int(bm.group(1)) & 3)
        if bm.group(2) == "0":
            cond = f"!{cond}"
        keep = (text[:m.start()] + text[end + 1:]).strip()
        if clobbered:
            keep = (keep + " " if keep else "") + f"rec_cc = {cond};"
            cond = "rec_cc"
        pj, ij, tj = body[j]
        body[j] = (pj, ij, f"if ({cond}) {{" + tj[bm.end():])
        body[i] = (pc, ins, keep or "/* compare: fused */")
    return body


def psq(load, n, w, i):
    if load:
        return f"PSQ_L2(c, ea, {w}, {i}, c->f[{n}].d, c->ps1[{n}]);"
    return f"PSQ_ST2(c, ea, {w}, {i}, c->f[{n}].d, c->ps1[{n}]);"


# Registers in locals. Each function copies the guest registers it uses (r, f, ps1)
# into C locals on entry, so the C compiler can keep them in host registers. The
# Cpu struct is brought up to date (flush) only where other code can see it: before
# calls, returns, unsupported instructions and a loop poll that fires.
# A flush writes only the registers that may have changed since the struct was last
# up to date, found by a forward dataflow pass over the function's branches.
# In functions that make calls, a register whose value is still needed after a call
# (a backward liveness pass) is either read back after the call or left in the
# struct for the whole function: a local that lives across calls has to sit in a
# callee-saved host register or be spilled to the stack around every call, which
# measured worse than the struct (on ARM, twice the instructions in call-heavy
# functions). Registers the PowerPC EABI says calls keep (r1, r2, r13-r31, ps0 of
# f14-f31) are typically live across many calls, so those stay in the struct; the
# others (arguments, results, scratch values) are read back where needed. Neither
# choice relies on the callee following the EABI. After a loop poll that fires,
# every local is read back.
# FPRs are double locals (a union local would be kept in memory); bit-level uses go
# through F2U / U2F. An FPR slot (ps0 or ps1) whose every write in the function is a
# single-precision result, and whose value on entry is never read, is a float local
# instead; reads widen it explicitly ((double)f), and GCC narrows the arithmetic back
# to single precision exactly where that gives the same result (+ - * /, not madd).
# That saves the two conversions around every paired-single operation.
LOC_REG = re.compile(r"c->(r|f|ps1)\[(\d+)\]")
LOC_WRITE = re.compile(r"c->(r|f|ps1)\[(\d+)\](?:\.[du])? = (?!=)")
F_WRITE = re.compile(r"c->(f|ps1)\[(\d+)\](\.[du])? = (?!=)([^;]*);")
PAIR_DEF = re.compile(r"\{ double t0 = (.*), t1 = (.*?); c->f\[")
F_BITS = re.compile(r"c->f\[(\d+)\]\.u(?: \^ FSIGN| \| FSIGN| & ~FSIGN)?")
F_REF = re.compile(r"c->(f|ps1)\[(\d+)\]")
F_OPERAND = re.compile(r"c->f\[\d+\]\.d|c->ps1\[\d+\]")
COPY_FORM = re.compile(r"X|-X|fabs\(X\)|-fabs\(X\)|\(X >= 0\.0\) \? X : X")
LOC_SYNC = re.compile(r"(?P<call>(?:f_[0-9A-F]{8}\(c\)|rec_splice_[0-9A-F]{8}\(c\)|ppc_call\(c, [^;]*\)|ppc_unimpl\(c, [^;]*\));)(?P<ret> return;)?"
                      r"|(?P<lone>\breturn;)|REC_LOOP_AT\(c, (?P<fn>[^)]*)\);")
LOC_GOTO = re.compile(r"\bgoto L_([0-9A-F]{8});")
F_SET_U = re.compile(r"c->f\[(\d+)\]\.u = ([^;]*);")
F_GET_U = re.compile(r"c->f\[(\d+)\]\.u")
F_D = re.compile(r"c->f\[(\d+)\]\.d")
LOC_NAME = {"r": "r", "f": "f", "ps1": "p"}
LOC_TYPE = {"r": "uint32_t", "f": "double", "ps1": "double"}
LOC_FIELD = {"r": "", "f": ".d", "ps1": ""}


@functools.lru_cache(maxsize=65536)
def loc_writes(text):
    w = {(m.group(1), int(m.group(2))) for m in LOC_WRITE.finditer(text)}
    for m in PSQ_L2_RE.finditer(text):
        w |= {("f", int(m.group(1))), ("ps1", int(m.group(2)))}
    return frozenset(w)


@functools.lru_cache(maxsize=65536)
def loc_reads(text):
    """Registers an instruction reads (every reference that is not an assignment target)."""
    refs = [(k, int(x)) for k, x in LOC_REG.findall(PSQ_L2_RE.sub("", text))]
    for m in LOC_WRITE.finditer(text):
        refs.remove((m.group(1), int(m.group(2))))
    return frozenset(refs)


@functools.lru_cache(maxsize=65536)
def loc_needs(text):
    """The registers whose earlier values an instruction reads: loc_reads without the
    scalar ps1 copy, which reads the instruction's own result"""
    return loc_reads(PS1_SCALAR.sub("", text))


def write_kinds(text):
    """For each FPR slot an instruction writes: True (a single-precision value), False
    (maybe not), or a set of slots it copies (single if they all are)."""
    out = {}
    for m in PSQ_L2_RE.finditer(text):
        out[("f", int(m.group(1)))] = out[("ps1", int(m.group(2)))] = True
    pair = PAIR_DEF.search(text)
    for m in F_WRITE.finditer(text):
        kn, field, rhs = (m.group(1), int(m.group(2))), m.group(3), m.group(4).strip()
        if pair and rhs in ("t0", "t1"):
            rhs = pair.group(1) if rhs == "t0" else pair.group(2)
        if field == ".u":
            b = F_BITS.fullmatch(rhs)
            out[kn] = {("f", int(b.group(1)))} if b else False
        elif rhs.startswith(("LDF32(", "LDF32S(", "LDF32K(", "(double)(float)", "PS_SGL(")):
            out[kn] = True
        elif COPY_FORM.fullmatch(F_OPERAND.sub("X", rhs)):
            # a copy, negation, absolute value or select of other slots (exact)
            out[kn] = {(k, int(x)) for k, x in F_REF.findall(rhs)}
        else:
            out[kn] = False
    return out


def fpr_webs(body, preds, store, fslots, reloads, priv=frozenset()):
    """Split each FPR slot (ps0 or ps1 of a register) into webs: sets of definitions
    joined by the uses they reach. Each web becomes its own local, typed float when
    all its definitions are single precision and it holds neither the value the
    register had on entry nor one read back after a call (reloads: instruction ->
    (slots read back, whether the call is conditional)).
    Returns (read_web, write_web, poll_web, call_web, webs, single)."""
    n = len(body)
    rd, wr, cp, kinds, poll = [], [], [], [], []
    for i, (_, _, text) in enumerate(body):
        m = PS1_SCALAR.search(text)
        rest = PS1_SCALAR.sub("", text) if m else text
        r = {kn for kn in loc_reads(rest) if kn in fslots}
        if LOC_SYNC.search(text):
            r |= {kn for kn in store[i] if kn in fslots}  # a flush reads the slots it stores
        rd.append(r)
        wr.append({kn for kn in loc_writes(text) if kn in fslots})
        cp.append(int(m.group(1)) if m else None)  # ps1[n] = this instruction's f[n]
        kinds.append(write_kinds(text))
        poll.append("REC_LOOP_AT" in text)
    entry = {s: frozenset({("E", s)}) for s in fslots}
    succ_in = [None] * n
    outs = [None] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            ins_ = [outs[p] for p in preds[i] if outs[p] is not None]
            if i == 0 or not ins_:
                ins_.append(entry)
            st = {s: frozenset().union(*[d[s] for d in ins_]) for s in fslots}
            o = dict(st)
            for s in wr[i]:
                o[s] = frozenset({(i, s)})
            if i in reloads:
                back, cond = reloads[i]
                for s in back:
                    if s in fslots:
                        o[s] = (o[s] if cond else frozenset()) | {("C", i, s)}
            if poll[i]:  # a poll that fires reads every register back
                for s in fslots:
                    if s not in priv:
                        o[s] = o[s] | {("P", i, s)}
            if st != succ_in[i] or o != outs[i]:
                succ_in[i], outs[i], changed = st, o, True

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for s in rd[i]:
            ds = list(succ_in[i][s])
            for d in ds[1:]:
                parent[find(d)] = find(ds[0])

    def read_web(i, s):
        return find(next(iter(sorted(succ_in[i][s], key=str))))

    def write_web(i, s):
        return find((i, s))

    def poll_web(i, s):
        return find(("P", i, s))

    def call_web(i, s):
        return find(("C", i, s))

    webs = {}
    for i in range(n):
        for s in fslots:
            for d in succ_in[i][s] | outs[i][s]:
                webs.setdefault(find(d), set()).add(d)
    single = set(webs)
    deps = {}
    for w, defs in webs.items():
        for d in defs:
            if d[0] in ("E", "C"):
                single.discard(w)
            elif d[0] == "P":
                continue
            else:
                i, s = d
                if s[0] == "ps1" and cp[i] == s[1]:
                    deps.setdefault(w, set()).add(write_web(i, ("f", s[1])))
                    continue
                k = kinds[i].get(s, False)
                if k is not True and k is not False and not all(x in fslots for x in k):
                    k = False  # a copy of a register kept in the struct: maybe double
                if k is False:
                    single.discard(w)
                elif k is not True:
                    deps.setdefault(w, set()).update(read_web(i, x) for x in k if x in fslots)
    changed = True
    while changed:
        changed = False
        for w, ds in deps.items():
            if w in single and not ds <= single:
                single.discard(w)
                changed = True
    return read_web, write_web, poll_web, call_web, webs, single


def kept_by_call(kn):
    """Registers the EABI says a call leaves unchanged (see the comment above LOC_REG)."""
    k, n = kn
    return (k == "r" and (n in (1, 2) or n >= 13)) or (k == "f" and n >= 14)



# Private registers. The EABI has a function save r14-r31 and f14-f31 to its stack frame
# before it uses them and restore them before it returns; translated literally, every
# function copies them from the Cpu struct to the game's stack, byte-swapped, and back,
# and keeps its own values in the struct, as they must survive its calls. But if a
# function certainly
#   - saves a register before any other use, to a slot nothing else in it touches,
#   - restores it from there on every way out, and doesn't use it after that,
# then nobody outside can tell where its own values were: they go into locals that calls
# and polls don't affect, the struct keeps the caller's value throughout, and the saves
# and restores disappear. The proof is a forward pass with, for each register, "may hold
# the caller's value" (E) and "may hold an own value" (O): saves need exactly E, other
# reads exactly O, ways out exactly E. Stack slots are named by their distance from the
# stack pointer on entry, followed through copies (mr r12,r1) and the back chain
# (lwz r10,0(r1)). Frames aligned to 16 bytes (r12 = r1, then stwux with -size - (r1 & 15))
# are known to within 15 bytes: enough to tell their locals from the slots, which are
# reached through r12. What fails the proof stays as it was: functions that switch contexts,
# mid-function entry points, functions with splices (native code reads their registers).
# This relies on callees following the EABI; eabi_leaks lists the functions
# that don't (start-up, context switches, the debugger's, the runtime library's helpers;
# looked through by hand, nothing checks it at translation time).
# Left behind: the game's stack no longer holds the saved registers (only a crash dump
# would read them). REC_PRIVATE=0 turns it off.
PRIVATE = __import__("os").environ.get("REC_PRIVATE", "1") == "1"
PV_PART = re.compile(r"WR32S?\(ea(?: \+ 0x([0-9A-F]+)u)?, c->r\[(\d+)\]\); ?")
PV_PARTB = re.compile(r"c->r\[(\d+)\] = RD32(?:B\(c->r\[\d+\], |S?\()ea(?: \+ 0x([0-9A-F]+)u)?\); ?")
PV_SAVE_F = re.compile(r"WR64S?\(ea, c->f\[(\d+)\]\.u\); ?")
PV_REST_F = re.compile(r"c->f\[(\d+)\]\.u = RD64(?:B\(c->r\[\d+\], |S?\()ea\); ?")
PV_SAVE_P = re.compile(r"PSQ_ST2\(c, ea, 0, 0, c->f\[(\d+)\]\.d, c->ps1\[\1\]\); ?")
PV_REST_P = re.compile(r"PSQ_L2\(c, ea, 0, 0, c->f\[(\d+)\]\.d, c->ps1\[\1\]\); ?")
PV_EA = re.compile(r"^ea = c->r\[(\d+)\] \+ 0x([0-9A-F]+)u;")
PV_ADDI = re.compile(r"^c->r\[(\d+)\] = c->r\[(\d+)\] \+ 0x([0-9A-F]+)u;")
PV_MR = re.compile(r"^c->r\[(\d+)\] = c->r\[(\d+)\] \| c->r\[\2\];")
PV_ALIGN = re.compile(r"^t = \(uint64_t\)\(uint32_t\)~c->r\[(\d+)\] \+ 0x(FFFF[0-9A-F]{4})u \+ 1; c->r\[\1\] = \(uint32_t\)t;")
PV_STWUX = re.compile(r"^ea = c->r\[1\] \+ c->r\[(\d+)\]; WR32S?\(ea, c->r\[1\]\); c->r\[1\] = ea;")
PV_STWU = re.compile(r"^ea = c->r\[1\] \+ .*; WR32S?\(ea, c->r\[1\]\); c->r\[1\] = ea;")
PV_CHAIN = re.compile(r"^ea = c->r\[1\] \+ 0x0u; c->r\[(\d+)\] = RD32S?\(ea\);")
PV_FRAME = 99  # in the register map: the function's own frame (an inlined leaf may have another)
private_stats = Counter()


def _plus(v, k):
    return v + k if type(v) is int else ("~", v[1] + k)

F_WRITE_ANY = re.compile(r"c->(r|f|ps1)\[(\d+)\](?:\.[du])? = (?!=)([^;]*);")


def _s32(x):
    v = int(x, 16) & M32
    return v - (1 << 32) if v >> 31 else v


def reads_first(text, kn):
    """Whether an instruction reads a register's old value (not only what it wrote itself:
    c->r[31] = ...; CR0(c, c->r[31]))"""
    if kn not in loc_reads(text):
        return False
    for m in F_WRITE_ANY.finditer(text):
        if (m.group(1), int(m.group(2))) == kn:
            return kn in {(k, int(x)) for k, x in LOC_REG.findall(text[:m.start()] + m.group(3))}
    return True


def _width(text):
    """Bytes one access at ea touches, at most"""
    m = [int(x) // 8 for x in re.findall(r"\b(?:RD|WR|LDF|STF)(8|16|32|64)[SB]?\(", text)]
    return 8 if "PSQ_" in text or not m else max(m)


def private_saves(body, is_terminal):
    """Returns (body without the saves and restores of private registers, the private
    slots as ("r", n), ("f", n), ("ps1", n))."""
    empty = frozenset()
    if any("rec_splice_" in t or "ppc_unimpl(" in t for _, _, t in body):
        return body, empty
    if not any(kn[1] >= 14 for _, _, t in body for kn in loc_writes(t)):
        return body, empty
    n = len(body)
    index = {pc: i for i, (pc, _, _) in enumerate(body) if pc is not None}
    preds = [[] for _ in range(n)]
    for i, (pc, ins, text) in enumerate(body):
        if i + 1 < n and ins is not None and not is_terminal(ins):
            preds[i + 1].append(i)
        for t in LOC_GOTO.findall(text):
            if int(t, 16) in index:
                preds[index[int(t, 16)]].append(i)

    # 1. registers holding (stack pointer on entry) + constant
    def step(i, m):
        text = body[i][2]
        w = {x for k, x in loc_writes(text) if k == "r"}
        call = any(x.group("call") for x in LOC_SYNC.finditer(text))
        if not w and not call:
            return m
        o = {r: v for r, v in m.items() if r not in w and not (call and r != 1 and r < 13)}
        if len(w) == 1:
            r = next(iter(w))
            a = PV_ADDI.match(text) or PV_MR.match(text)
            if PV_STWU.match(text):
                e, x = PV_EA.match(text), PV_STWUX.match(text)
                o[1] = None
                if e and m.get(1) is not None:
                    o[1] = _plus(m[1], _s32(e.group(2)))
                elif x and m.get(1) == 0:
                    for _, _, t in body[max(0, i - 24):i]:
                        al = PV_ALIGN.match(t)
                        if al and al.group(1) == x.group(1):
                            o[1] = ("~", _s32(al.group(2)))
                if m.get(1) == 0:
                    o[PV_FRAME] = o[1]
            elif PV_CHAIN.match(text) and m.get(1) is not None and m[1] == m.get(PV_FRAME):
                o[r] = 0
            elif a and int(a.group(1)) == r and m.get(int(a.group(2))) is not None:
                o[r] = _plus(m[int(a.group(2))], _s32(a.group(3)) if a.lastindex == 3 else 0)
        return o
    ins_, outs = [None] * n, [None] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            st = {1: 0} if i == 0 else None
            for p in preds[i]:
                if outs[p] is not None:
                    st = dict(outs[p]) if st is None else {r: v for r, v in st.items() if outs[p].get(r, "x") == v}
            if st is None:
                continue
            o = step(i, st)
            if st != ins_[i] or o != outs[i]:
                ins_[i], outs[i], changed = st, o, True

    # 2. saves and restores, by slot
    cand = {}   # i -> list of (kind, register unit, slot address, regex span)
    saves, rests = {}, {}
    for i, (pc, _, text) in enumerate(body):
        e = PV_EA.match(text)
        if not e or ins_[i] is None or type(ins_[i].get(int(e.group(1)))) is not int:
            continue
        base = ins_[i][int(e.group(1))] + _s32(e.group(2))
        found = []
        for rx, kind, bank in ((PV_PART, "save", "r"), (PV_PARTB, "rest", "r"), (PV_SAVE_F, "save", "f"),
                               (PV_REST_F, "rest", "f"), (PV_SAVE_P, "save", "ps1"), (PV_REST_P, "rest", "ps1")):
            for m in rx.finditer(text):
                if bank == "r":
                    reg, off = (m.group(2), m.group(1)) if kind == "save" else (m.group(1), m.group(2))
                    at = base + (int(off, 16) if off else 0)
                else:
                    reg, at = m.group(1), base
                if int(reg) >= 14 and at < 0:
                    found.append((kind, (bank, int(reg)), at, m.span()))
        cand[i] = found
    entry_run = []  # the instructions before the first branch, call or label
    for i in range(n):
        if i and preds[i] != [i - 1]:
            break
        entry_run.append(i)
        if LOC_SYNC.search(body[i][2]) or "goto" in body[i][2]:
            break
    slot, bad = {}, set()
    for i in entry_run:
        for kind, kn, at, _ in cand.get(i, ()):
            if kind == "save" and kn not in slot:
                slot[kn] = at
    size = {"r": 4, "f": 8, "ps1": 8}
    is_save, is_rest = [{} for _ in range(n)], [{} for _ in range(n)]
    for i, found in cand.items():
        for kind, kn, at, span in found:
            if slot.get(kn) == at:
                (is_save if kind == "save" else is_rest)[i][kn] = span
    # any other access to, or address of, a slot
    for i, (pc, _, text) in enumerate(body):
        if ins_[i] is None:
            continue
        e = PV_EA.match(text)
        lo = hi = None
        if e and ins_[i].get(int(e.group(1))) is not None:
            v = ins_[i][int(e.group(1))]
            fuzz = 0 if type(v) is int else 15
            lo = (v if type(v) is int else v[1]) + _s32(e.group(2))
            hi = lo + max([_width(text)] + [int(x, 16) + 4 for x in re.findall(r"ea \+ 0x([0-9A-F]+)u", text)])
            lo -= fuzz
        elif "c->r[1]" in text and not PV_STWU.match(text) and ins_[i].get(1) is None:
            bad |= set(slot)  # the stack pointer is unknown here
        for r, v in outs[i].items():
            if v is not None and r != 1 and ins_[i].get(r) != v:
                v, z = (v, 0) if type(v) is int else (v[1], 15)
                for kn, at in slot.items():
                    if at <= v and v - z < at + size[kn[0]]:
                        bad.add(kn)
        if lo is None:
            continue
        for kn, at in slot.items():
            if lo < at + size[kn[0]] and at < hi and kn not in is_save[i] and kn not in is_rest[i]:
                own = {at2 for k2, _, at2, _ in cand.get(i, ())}
                if not (at not in own and cand.get(i) and all(not (at2 < at + size[kn[0]] and at < at2 + size[k2[0]])
                                                              for _, k2, at2, _ in cand[i])):
                    bad.add(kn)

    # 3. where the caller's value (1) and an own value (2) may be
    units = [kn for kn in slot if kn not in bad]
    units += [("ps1", x) for k, x in units if k == "f" and ("ps1", x) not in slot]
    ok, why = {}, {kn: ("slot", None) for kn in bad}
    for kn in units:
        a = [0] * n
        o = [0] * n
        wr = [kn in loc_writes(t) for _, _, t in body]
        changed = True
        while changed:
            changed = False
            for i in range(n):
                v = 1 if i == 0 else 0
                for p in preds[i]:
                    v |= o[p]
                w = 1 if kn in is_rest[i] else 2 if wr[i] else v
                if v != a[i] or w != o[i]:
                    a[i], o[i], changed = v, w, True
        good = True
        for i, (pc, ins, text) in enumerate(body):
            if not a[i]:
                continue
            t = text
            if kn in is_save[i]:
                if a[i] != 1:
                    good = False
                    why[kn] = ("save", pc)
                x, y = is_save[i][kn]
                t = text[:x] + text[y:]
            # the paired save also names f (its ps0): not a read when that is private too
            if kn[0] == "f" and ("ps1", kn[1]) in is_save[i]:
                x, y = is_save[i][("ps1", kn[1])]
                t = t.replace(text[x:y], "")
            if a[i] != 2 and reads_first(t, kn):
                good = False
                why.setdefault(kn, ("read", pc))
            if kn in slot or kn[0] != "ps1":  # a ps1 the function never saves isn't kept by it anyway
                out_ = [m for m in LOC_SYNC.finditer(text) if m.group("lone") or m.group("ret")]
                if (out_ and "switch (" not in text or "falls through" in text) and a[i] != 1:
                    good = False
                    why.setdefault(kn, ("exit", pc))
        ok[kn] = good
    priv = {kn for kn in ok if ok[kn] and kn[0] == "r"}
    for k, x in ok:  # both halves of a float register, or neither
        if k == "f" and ok[("f", x)] and ok.get(("ps1", x), False):
            priv |= {("f", x), ("ps1", x)}
    private_stats["private"] += len(priv)
    private_saves.why = why  # for looking into it
    private_stats["kept"] += len(slot) - len(priv & set(slot))
    out = []
    for i, (pc, ins, text) in enumerate(body):
        spans = [sp for d in (is_save[i], is_rest[i]) for kn, sp in d.items() if kn in priv]
        for x, y in sorted(spans, reverse=True):
            text = text[:x] + text[y:]
        out.append((pc, ins, text.rstrip() or ";"))
    return out, frozenset(priv)


def eabi_leaks(body, priv):
    """Registers r14-r31 / f14-f31 a function changes or needs without being private"""
    w, r = set(), set()
    for _, _, t in body:
        w |= {kn for kn in loc_writes(t) if kn[1] >= 14 and kn not in priv}
        r |= {kn for kn in loc_reads(t) if kn[1] >= 14 and kn not in priv}
    return w, r


def localize(body, labels, is_terminal, priv=frozenset(), need=None):
    if not CALL_LOCALS and not priv and any(m.group("call") and not m.group("ret")
                               for _, _, text in body for m in LOC_SYNC.finditer(text)):
        return [], body
    n = len(body)
    index = {pc: i for i, (pc, _, _) in enumerate(body) if pc is not None}
    wrs = [loc_writes(text) for _, _, text in body]
    preds = [[] for _ in range(n)]
    succs = [[] for _ in range(n)]
    for i, (pc, ins, text) in enumerate(body):
        if i + 1 < n and ins is not None and not is_terminal(ins):
            preds[i + 1].append(i)
            succs[i].append(i + 1)
        for t in LOC_GOTO.findall(text):
            if int(t, 16) in index:
                preds[index[int(t, 16)]].append(i)
                succs[i].append(index[int(t, 16)])

    # Calls that return here: instruction -> whether the call is conditional
    calls = {}
    for i, (_, _, text) in enumerate(body):
        for m in LOC_SYNC.finditer(text):
            if m.group("call") and not m.group("ret"):
                assert i not in calls, text
                calls[i] = "if (" in text[:m.start()]

    empty = frozenset()
    inn, out = [empty] * n, [empty] * n  # registers that may be dirty
    changed = True
    while changed:
        changed = False
        for i in range(n):
            s = empty
            for p in preds[i]:
                s = s | out[p]
            # an unconditional call flushes everything: nothing is dirty after it
            o = wrs[i] - priv if (i in calls and not calls[i]) else s | (wrs[i] - priv)
            if s != inn[i] or o != out[i]:
                inn[i], out[i], changed = s, o, True

    # What a call, return or poll stores: the registers that may be dirty, except those
    # nothing will read (need)
    store = [s - live_mod.unneeded(need[i]) if need and need[i] is not None else s for i, s in enumerate(inn)]

    used = set()
    for _, _, text in body:
        used |= {(k, int(x)) for k, x in LOC_REG.findall(text)}
    order = sorted(used, key=lambda kn: ("r", "f", "ps1").index(kn[0]) * 64 + kn[1])
    slot = {kn: f"c->{kn[0]}[{kn[1]}]{LOC_FIELD[kn[0]]}" for kn in order}
    fslots = [kn for kn in order if kn[0] != "r"]

    # Liveness: a register is live where its local's value may still be read (by an
    # instruction, or by a flush, which reads the dirty registers).
    uses = []
    for i, (_, _, text) in enumerate(body):
        u = set(loc_needs(text) if need else loc_reads(text))
        if LOC_SYNC.search(text):
            u |= store[i]
        uses.append(frozenset(u))
    live_in, live_out = [empty] * n, [empty] * n
    back = {}  # call -> registers read back after it
    changed = True
    while changed:
        changed = False
        for i in reversed(range(n)):
            lo = empty
            for s_ in succs[i]:
                lo = lo | live_in[s_]
            kill = wrs[i]
            if i in calls:
                b = frozenset(kn for kn in lo if not kept_by_call(kn) and kn not in priv)
                back[i] = b
                if not calls[i]:
                    kill = kill | b
            li = uses[i] | (lo - kill)
            if lo != live_out[i] or li != live_in[i]:
                live_out[i], live_in[i], changed = lo, li, True
    # Registers whose value must survive a call stay in the Cpu struct
    cross = set()
    for i, cond in calls.items():
        cross |= (live_out[i] if cond else live_out[i] - back[i]) - priv
    if cross:
        order = [kn for kn in order if kn not in cross]
        if not order:
            return [], body
        fslots = [kn for kn in fslots if kn not in cross]
        local = frozenset(order)
        store = [s & local for s in store]
        inn = [s & local for s in inn]
        back = {i: b & local for i, b in back.items()}
    local = frozenset(order)
    reloads = {i: (back.get(i, empty), calls[i]) for i in calls}
    read_web, write_web, poll_web, call_web, webs, single = fpr_webs(body, preds, store, fslots, reloads, priv)

    # names: r3, f7, p7; a slot split into several webs gets f7_1, f7_2, ... numbered
    # by their definitions, not by the union-find root, which depends on set order
    # (string hashing differs between Python runs, so the output did too)
    name = {}
    for s in fslots:
        ws = sorted((w for w in webs if next(iter(webs[w]))[-1] == s), key=lambda w: min(map(str, webs[w])))
        for k, w in enumerate(ws):
            name[w] = f"{LOC_NAME[s[0]]}{s[1]}" + (f"_{k + 1}" if len(ws) > 1 else "")
    decls = [f"    uint32_t r{kn[1]} = {0 if kn in priv else slot[kn]};" for kn in order if kn[0] == "r"]
    for w in sorted(name, key=lambda w: name[w]):
        s = next(iter(webs[w]))[-1]
        init = slot[s] if any(d[0] == "E" for d in webs[w]) else "0"
        decls.append(f"    {'float' if w in single else 'double'} {name[w]} = {init};")

    def flush(i, dirty):
        bad = "".join(f"{slot[kn]} = {POISON[kn[0]]}; " for kn in order if kn in inn[i] - store[i]) if POISON else ""
        return bad + "".join(f"{slot[kn]} = {'r%d' % kn[1] if kn[0] == 'r' else name[read_web(i, kn)]}; "
                       for kn in order if kn in dirty)

    def reload(i):
        return " ".join(f"{'r%d' % kn[1] if kn[0] == 'r' else name[poll_web(i, kn)]} = {slot[kn]};" for kn in order
                        if kn not in priv)

    result = []
    for i, (pc, ins, text) in enumerate(body):
        dirty = store[i]

        def ref(m):
            kn = (m.group(1), int(m.group(2)))
            if kn not in local:  # F_D took its .d off; a .u (bit access) is still there
                return m.group(0) + (".d" if kn[0] == "f" and not m.string.startswith(".u", m.end()) else "")
            if kn[0] == "r":
                return f"r{kn[1]}"
            if re.match(r"\s*=(?!=)", m.string[m.end():]):
                return name[write_web(i, kn)]
            if kn[0] == "f" and m.string[:m.start()].endswith(f"c->ps1[{kn[1]}] = "):
                w = write_web(i, kn)  # the scalar ps1 copy reads this instruction's result
            else:
                w = read_web(i, kn)
            return f"((double){name[w]})" if w in single else name[w]

        def loc_f(m):
            return ("f", int(m.group(1))) in local

        def psq_dst(kn, orig):
            return name[write_web(i, kn)] if kn in local else orig

        # registers left in the struct keep their plain c->f[n].u / .d forms
        text = F_SET_U.sub(lambda m: f"c->f[{m.group(1)}].d = U2F({m.group(2)});" if loc_f(m) else m.group(0), text)
        text = F_GET_U.sub(lambda m: f"F2U(c->f[{m.group(1)}].d)" if loc_f(m) else m.group(0), text)
        text = re.sub(r"PSQ_L2\(c, ea, (\d), (\d), (c->f\[(\d+)\]\.d), (c->ps1\[(\d+)\])\)",
                      lambda m: f"PSQ_L2(c, ea, {m.group(1)}, {m.group(2)}, "
                                f"{psq_dst(('f', int(m.group(4))), 'c->f[@' + m.group(4) + '].d')}, "
                                f"{psq_dst(('ps1', int(m.group(6))), 'c->ps1[@' + m.group(6) + ']')})", text)
        text = F_D.sub(lambda m: f"c->f[{m.group(1)}]", text)
        text = LOC_REG.sub(ref, text).replace("[@", "[")
        synced = False

        def sync(m):
            nonlocal synced
            synced = True
            if m.group("fn") is not None:
                return (f"REC_LOOP_MARK({m.group('fn')}); if (REC_POLL_DUE()) {{ {flush(i, dirty)}ppc_poll(c); "
                        f"{reload(i)} }}")
            if m.group("lone"):
                return f"{flush(i, dirty)}return;"
            if m.group("ret"):
                return f"{flush(i, dirty)}{m.group('call')} return;"
            after = " ".join(f"{'r%d' % kn[1] if kn[0] == 'r' else name[call_web(i, kn)]} = {slot[kn]};"
                             for kn in order if kn in reloads[i][0])
            return f"{flush(i, dirty)}{m.group('call')}" + (f" {after}" if after else "")

        text = LOC_SYNC.sub(sync, text)
        # Instructions that sync (branches, calls) don't write registers, so the
        # flush before the sync never misses a write made by the same instruction.
        assert not (synced and wrs[i]), text
        result.append((pc, ins, text))
    return decls, result

def resolve(tr, token):
    if token.lower().startswith("0x"):
        return int(token, 16)
    for a, (n, _) in tr.funcs.items():
        if n == token:
            return a
    sys.exit(f"unknown function: {token}")


# Single-precision multiply-adds whose three inputs are float locals, as written
# by the A-form and paired-single templates once localize() has widened the reads:
# (float)(((double)a) * ((double)b) + ((double)c)) and the msub / nmadd / nmsub
# forms. They become REC_FMADDS & co. (ppc_runtime.h): the same expression by
# default, or float arithmetic with REC_FAST_MADD.
_MADD_V = r"\(\(double\)([fp]\d+_\d+)\)"
MADDS_RE = re.compile(r"\(float\)\((-\()?" + _MADD_V + r" \* " + _MADD_V + r" ([+-]) " + _MADD_V + r"(\))?\)")


def _madds(m):
    neg, a, b, op, c, close = m.groups()
    if bool(neg) != bool(close):
        return m.group(0)
    name = ("REC_FNM" if neg else "REC_FM") + ("ADDS" if op == "+" else "SUBS")
    return f"{name}({a}, {b}, {c})"


def write_if_changed(path, text):
    """Leave files whose content is the same untouched, so rebuilds stay incremental."""
    if path.suffix == ".c":
        text = MADDS_RE.sub(_madds, text)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def _prepare_part(addrs):
    counter = Counter()
    before = Counter(private_stats)
    res = []
    for a in addrs:
        p = _tr.prepare(a, counter)
        res.append((p, live_mod.Flow(p[2], _tr.is_terminal, loc_needs, loc_writes) if LIVE else None))
    return res, counter, private_stats - before


def _emit_part(part):
    out = []
    for i in part:
        p, flow = _prepared[i]
        need = _live.needed(p[0], flow, len(p[2])) if _live else None
        out.append((p[0], *_tr.emit(p, need)))
    return out


def translate_all(tr, addrs, counter):
    """Every function's C lines, worked out on all cores, in the order of addrs"""
    global _tr, _prepared, _live
    _tr, _prepared, _live = tr, [], None
    jobs = min(8, multiprocessing.cpu_count())
    fork = multiprocessing.get_context("fork")
    with fork.Pool(jobs) as pool:
        for res, cnt, st in pool.imap(_prepare_part, [addrs[i:i + 64] for i in range(0, len(addrs), 64)]):
            counter.update(cnt)
            private_stats.update(st)
            _prepared += res
    if LIVE:
        _live = live_mod.Live({p[0]: f for p, f in _prepared}, live_mod.native_functions(ROOT, tr.funcs),
                              live_mod.pointed_functions(tr),
                              {a for a, (name, _) in tr.funcs.items() if name in live_mod.SAVERS})
    with fork.Pool(jobs) as pool:  # forked now: it has _prepared and _live
        idx = range(len(_prepared))
        for res in pool.imap(_emit_part, [idx[i:i + 64] for i in range(0, len(idx), 64)]):
            yield from res


def write_full(tr, outdir, chunk_insns):
    """Translate every function (plus mid-function entry points) into many C files."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stale = set(outdir.glob("rec_*.c"))
    entries = tr.find_entries()
    addrs = sorted(set(tr.funcs) | set(entries))
    tr.translated = set(addrs)

    def label(a):
        return tr.funcs[a][0] if a in tr.funcs else f"entry in {tr.funcs[entries[a]][0]}"

    proto = ["/* Generated by tools/recomp/ppc2c.py --full. Do not edit or commit. */",
             "#ifndef REC_FUNCS_H", "#define REC_FUNCS_H", '#include "ppc_runtime.h"']
    proto += [f"void f_{a:08X}(Cpu *c); /* {label(a)} */" for a in addrs]
    # o_XXXXXXXX: strong alias of the translated body, so an HLE override can still call the original
    proto += [f"void o_{a:08X}(Cpu *c);" for a in addrs]
    proto += ["#endif", ""]
    write_if_changed(outdir / "rec_funcs.h", "\n".join(proto))

    # Names for the port: REC_FN_<name> -> f_XXXXXXXX and REC_ADDR_<name> -> address,
    # for every named function whose name is a valid, unique C identifier.
    seen, syms = set(), ["/* Generated by tools/recomp/ppc2c.py --full. Do not edit or commit. */",
                         "#ifndef REC_SYMBOLS_H", "#define REC_SYMBOLS_H"]
    dup = Counter(tr.funcs[a][0] for a in tr.funcs)
    for a in sorted(tr.funcs):
        n = tr.funcs[a][0]
        if n.startswith(("fn_", "lbl_")) or dup[n] > 1 or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n):
            continue
        syms += [f"#define REC_FN_{n} f_{a:08X}", f"#define REC_ORIG_{n} o_{a:08X}",
                 f"#define REC_ADDR_{n} {hx(a)}"]
    syms += ["#endif", ""]
    write_if_changed(outdir / "rec_symbols.h", "\n".join(syms))

    # Function names for debug output (host traces)
    names = ['/* Generated by tools/recomp/ppc2c.py --full. Do not edit or commit. */',
             '#include <stdint.h>', "const struct { uint32_t addr; const char *name; } rec_names[] = {"]
    names += [f'    {{ {hx(a)}, "{label(a)}" }},' for a in addrs]
    names += ["};", f"const unsigned rec_name_count = {len(addrs)};", ""]
    write_if_changed(outdir / "rec_names.c", "\n".join(names))

    counter, files, cur, cur_n, total = Counter(), [], [], 0, 0

    def flush():
        nonlocal cur, cur_n
        if not cur:
            return
        name = f"rec_{cur[0][0]:08X}.c"
        text = ['/* Generated by tools/recomp/ppc2c.py --full. Do not edit or commit. */',
                "#define REC_MEMBASE rec_mb", "#define REC_MEMBIAS rec_mbs", '#include "rec_funcs.h"', ""]
        for a, lines in cur:
            text += lines + [f'void o_{a:08X}(Cpu *c) __attribute__((alias("f_{a:08X}")));', ""]
        write_if_changed(outdir / name, "\n".join(text))
        stale.discard(outdir / name)
        files.append(name)
        cur, cur_n = [], 0

    for a, lines, _, n in translate_all(tr, addrs, counter):
        total += n
        cur.append((a, lines))
        cur_n += n
        if cur_n >= chunk_insns:
            flush()
    flush()

    table = ['/* Generated by tools/recomp/ppc2c.py --full. Do not edit or commit. */',
             '#include "rec_funcs.h"', "", "const PpcFnEntry ppc_fn_table[] = {"]
    table += [f"    {{ {hx(a)}, f_{a:08X} }}," for a in addrs]
    table += ["};", f"const unsigned ppc_fn_count = {len(addrs)};", ""]
    write_if_changed(outdir / "rec_table.c", "\n".join(table))
    files += ["rec_table.c", "rec_names.c"]
    write_if_changed(outdir / "sources.txt", "\n".join(files) + "\n")
    for old in stale - {outdir / f for f in files}:
        old.unlink()
    print(f"wrote {len(files)} files to {outdir}: {len(tr.funcs)} functions + {len(entries)} entry points, "
          f"{total} instructions, {sum(counter.values())} unsupported")
    if counter:
        print("  unsupported:", ", ".join(f"{k}={v}" for k, v in counter.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*")
    ap.add_argument("-o", "--out")
    ap.add_argument("--no-closure", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--full", metavar="OUTDIR", help="translate the whole game into OUTDIR")
    ap.add_argument("--chunk", type=int, default=3000, help="instructions per file with --full")
    args = ap.parse_args()

    tr = Translator()
    if args.full:
        write_full(tr, args.full, args.chunk)
        return
    if args.stats:
        tr.translated = set(tr.funcs)
        counter, total, bad_funcs, fn_insns = Counter(), 0, 0, 0
        game_total = game_bad = 0
        for addr in sorted(tr.funcs):
            _, n_un, n = tr.function(addr, counter)
            total += n
            bad_funcs += n_un > 0
            if addr < 0x8025D874:
                game_total += 1
                game_bad += n_un > 0
        n_un_total = sum(counter.values())
        print(f"functions: {len(tr.funcs)}   instructions: {total}")
        print(f"unsupported instructions: {n_un_total} ({100 * n_un_total / total:.2f}%)")
        print(f"functions fully supported: {len(tr.funcs) - bad_funcs} / {len(tr.funcs)}")
        print(f"  game+CRI code (< 0x8025D874): {game_total - game_bad} / {game_total}")
        print("unsupported by mnemonic:")
        for m, n in counter.most_common(25):
            print(f"  {m:<12} {n}")
        print(f"code pointers found in data (jump tables, vtables, callbacks): {len(tr.code_ptrs)}")
        return

    if not args.roots or not args.out:
        ap.error("give -o OUT and at least one ROOT, or --stats")
    roots = [resolve(tr, r) for r in args.roots]
    tr.translated = set(roots) if args.no_closure else tr.closure(roots)
    counter = Counter()
    body, n_insns = [], 0
    for addr in sorted(tr.translated):
        lines, _, n = tr.function(addr, counter)
        body += lines + [""]
        n_insns += n
    hdr = ["/* Generated by tools/recomp/ppc2c.py from main.dol. Do not edit or commit. */",
           "#define REC_WEAK", "#define REC_MEMBASE rec_mb", "#define REC_MEMBIAS rec_mbs", '#include "ppc_runtime.h"', ""]
    hdr += [f"void f_{a:08X}(Cpu *c); /* {tr.funcs[a][0]} */" for a in sorted(tr.translated)] + [""]
    table = ["const PpcFnEntry ppc_fn_table[] = {"]
    table += [f"    {{ {hx(a)}, f_{a:08X} }}," for a in sorted(tr.translated)]
    table += ["};", f"const unsigned ppc_fn_count = {len(tr.translated)};", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(hdr + body + table))
    print(f"wrote {out}: {len(tr.translated)} functions, {n_insns} instructions, "
          f"{sum(counter.values())} unsupported {dict(counter) if counter else ''}")


if __name__ == "__main__":
    sys.exit(main())
