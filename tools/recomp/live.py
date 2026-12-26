"""Which scratch registers matter at each call and return, over the whole program.

Every translated function works on C locals, and calls and returns are where those meet
the Cpu struct: whatever a function may have changed is stored there. Most of it is never
read. A caller doesn't look at the r0, r5 or f4 a function leaves behind, nor a callee at
those its caller had. The stores cost time, and they keep alive the work behind them: the
double-precision steps of a square root that sqrtf has already given, the second half of
every paired single.

So the usual interprocedural liveness, for the registers a call may change (r0, r3-r12,
f0-f13 and their ps1 halves), on the same instructions localize() works on:
  U(f)  registers f may read before it writes them
  T(f)  registers that may come through f as they were
  R(f)  registers something may read after f returns
U and T come from the callees up, R from the callers down, all three the largest sets that
any path allows. A store at a call to g is needed for U(g) and for what is live after the
call and in T(g); a store at a return, for R(f).

For what a function leaves behind (R), the caller's own instructions count exactly, but of
the arguments of its later calls only the result registers (r3, r4, f1): a compiler
doesn't pass on anything else a call left. U would say it does, as it holds all that any
path may read: every argument register for a call through a pointer or a function with
variable arguments. Nothing in the game contradicts this: outside the calls' arguments
17 places read another register that a call left, all after a helper that keeps it or by
mistake, and those count. What is stored at a call goes by the whole U, so an argument
set before a helper call (_savefpr) and used after it is safe.

Where native code comes in (functions that src/ defines, calls or names: native_functions):
it reads the arguments the original reads, any argument register (r3-r10, f1-f8) its body
names and, after a call, result registers (r3, r4, f1), nothing else. A native replacement
may also run the original, or be compared with it (RRE_HLE_CHECK), so originals store
everything at their returns, as before. So do functions nothing calls (most are inlined
wherever the game uses them): only tests call those. Splices get everything in the struct; of these
registers they read argument registers only (r3, r4, f1, f2 and f6 so far: keep it so).
Unsupported instructions (the sc in DCFlushRange, the exception handlers' mtsr and rfi) do
nothing here, so they read nothing.

SAVERS store every register for whoever is interrupted or switched away from, to load it
back later. That isn't a use: what counts is whether anything reads it after that.

A call through a pointer may reach any function whose address is in the data or is put
together in the code (pointed_functions): it needs the argument registers (of those
functions only the debugger's start-up, a saver, reads others), and they need at their
returns what is live after any such call. Registers that a call keeps (r1, r2,
r13-r31, f14-f31) are not touched by this.

Interrupts and thread switches save and restore the whole struct: for a register nobody
reads again it doesn't matter which old value they carry.
"""
import re

IDX = {}
for _n in [0] + list(range(3, 13)):
    IDX[("r", _n)] = len(IDX)
for _n in range(14):
    IDX[("f", _n)] = len(IDX)
for _n in range(14):
    IDX[("ps1", _n)] = len(IDX)
ALL = (1 << len(IDX)) - 1


def mask(kns):
    m = 0
    for kn in kns:
        if kn in IDX:
            m |= 1 << IDX[kn]
    return m


RESULTS = mask([("r", 3), ("r", 4), ("f", 1), ("ps1", 1)])
ARGS = mask([("r", n) for n in range(3, 11)] + [("f", n) for n in range(1, 9)])

SAVERS = ("OSExceptionVector", "OSDefaultExceptionHandler", "DecrementerExceptionHandler",
          "ExternalInterruptHandler", "SystemCallVector", "TRKInterruptHandler", "TRKSwapAndGo",
          "InitMetroTRK", "__OSSaveFPUContext", "PPCHalt", "Reset")

SYNC = re.compile(r"\bf_([0-9A-F]{8})\(c\);( return;)?|\bppc_call\(c, ([^;]*)\);( return;)?"
                  r"|\brec_splice_[0-9A-F]{8}\(c\);( return;)?|\b(return);|\b(REC_LOOP_AT)\(")
GOTO = re.compile(r"\bgoto L_([0-9A-F]{8});")


NATIVE_DEF = re.compile(r"^(?:HLE\((\w+)\)|void (?:REC_FN_(\w+)|f_([0-9A-F]{8}))\(Cpu \*c\))\s*\{(.*?)^\}", re.S | re.M)


def native_functions(root, funcs):
    """The functions the port's own code mentions (outside comments): address -> the
    argument registers that a native replacement names"""
    names = {}
    for a, (n, _) in funcs.items():
        names.setdefault(n, []).append(a)
    out = {}
    for p in sorted((root / "src").rglob("*.[ch]")):
        t = p.read_text(errors="replace")
        t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
        t = re.sub(r"//[^\n]*", " ", t)
        found = {int(x, 16) for x in re.findall(r"(?<![0-9A-Fa-f])(80[0-9A-Fa-f]{6})(?![0-9A-Fa-f])", t)} & set(funcs)
        for n in re.findall(r"\b(?:HLE|HLE_ORIG)\((\w+)\)|\bREC_(?:FN|ORIG|ADDR)_(\w+)", t):
            found.update(names.get(n[0] or n[1], []))
        for a in found:
            out.setdefault(a, 0)
        for m in NATIVE_DEF.finditer(t):
            regs = mask((k, int(n)) for k, n in re.findall(r"c->(r|f)\[(\d+)\]", m.group(4))) & ARGS
            for a in [int(m.group(3), 16)] if m.group(3) else names.get(m.group(1) or m.group(2), []):
                out[a] = out.get(a, 0) | regs
    return out


def pointed_functions(tr):
    """Functions that a pointer may hold: the address is in the data, or some function has
    a lis and an addi or ori with its two halves (in any order, for any registers)"""
    out = tr.code_ptrs & set(tr.funcs)
    by_hi = {}
    for a in tr.funcs:
        by_hi.setdefault((a + 0x8000) >> 16, []).append(a)
        by_hi.setdefault(a >> 16, []).append(a)
    for f, (_, size) in tr.funcs.items():
        hi, lo = set(), set()
        for _, ins in tr.words(f, size):
            op = ins >> 26
            if op == 15:
                hi.add(ins & 0xFFFF)
            elif op in (14, 24):
                lo.add(ins & 0xFFFF)
        for h in hi & set(by_hi):
            out.update(a for a in by_hi[h] if a & 0xFFFF in lo)
    return out


def syncs_of(text):
    """[(kind, target, returns)]: call (target an address, None through a pointer, "all"
    a splice), jump (a jump table: only its cases count), ret, poll"""
    res = []
    for m in SYNC.finditer(text):
        if m.group(1):
            res.append(("call", int(m.group(1), 16), bool(m.group(2))))
        elif m.group(3) is not None:
            # a jump table's default: every address in the table has its case
            table = "switch (c->ctr) { case " in text
            res.append(("jump" if table else "call", None, bool(m.group(4))))
        elif m.group(6):
            res.append(("ret", None, True))
        elif m.group(7):
            res.append(("poll", None, False))
        else:
            res.append(("call", "all", bool(m.group(5))))
    return res


class Flow:
    """A function's instructions as blocks: (gen, kill, syncs, falls, successors), where
    falls says that a block with syncs can also go on without them"""

    def __init__(self, body, is_terminal, loc_reads, loc_writes):
        n = len(body)
        index = {pc: i for i, (pc, _, _) in enumerate(body) if pc is not None}
        succs = [[] for _ in range(n)]
        lead = {0}
        syn = [None] * n
        self.gen, self.kill = [0] * n, [0] * n
        self.ends = [False] * n  # goes off the end of the function: a return
        for i, (pc, ins, text) in enumerate(body):
            self.gen[i], self.kill[i] = mask(loc_reads(text)), mask(loc_writes(text))
            syn[i] = syncs_of(text)
            last = ins is None or is_terminal(ins)
            if not last and i + 1 < n:
                succs[i].append(i + 1)
            targets = [index[int(t, 16)] for t in GOTO.findall(text) if int(t, 16) in index]
            succs[i] += targets
            lead.update(targets)
            if syn[i]:
                lead.add(i)
            if syn[i] or targets or last:
                lead.add(i + 1)
            if i == n - 1 and not targets and not any(s[2] for s in syn[i]):
                self.ends[i] = True
        starts = sorted(x for x in lead if x < n)
        block = {s: b for b, s in enumerate(starts)}
        self.blocks = []
        for b, s in enumerate(starts):
            e = starts[b + 1] if b + 1 < len(starts) else n
            g = k = 0
            for i in reversed(range(s, e)):
                g = self.gen[i] | (g & ~self.kill[i])
                k |= self.kill[i]
            text = body[s][2]
            falls = "if (" in text or "goto " in text or any(x[0] == "poll" for x in syn[s])
            self.blocks.append((g, k, syn[s], falls, [block[x] for x in succs[e - 1]], self.ends[e - 1]))
        self.starts = starts
        self.calls = {x[1] for _, _, y, _, _, _ in self.blocks for x in y if x[0] == "call"}

    def solve(self, at_ret, call, gens):
        """Backwards over the blocks. at_ret: the set at a return; call(target, after): the
        set before a call. gens: whether reads count. Returns the sets at the block
        starts and ends."""
        B = self.blocks
        inn, out = [0] * len(B), [0] * len(B)
        changed = True
        while changed:
            changed = False
            for b in range(len(B) - 1, -1, -1):
                g, k, syn, falls, succ, ends = B[b]
                o = at_ret if ends else 0
                for s in succ:
                    o |= inn[s]
                v = o
                if syn:
                    v = o if falls else 0
                    for kind, tgt, rets in syn:
                        if kind == "call":
                            v |= call(tgt, at_ret if rets else o)
                        elif kind == "ret":
                            v |= at_ret
                        elif kind == "poll":
                            v |= o
                v &= ~k
                if gens:
                    v |= g
                out[b] = o
                if v != inn[b]:
                    inn[b], changed = v, True
        return inn, out


class Live:
    def __init__(self, flows, native, pointed, savers):
        """flows: address -> Flow; native: functions native code defines, calls or names;
        pointed: functions a pointer may hold; savers: the addresses of SAVERS"""
        self.U, self.T, self.R = {}, {}, {}
        U, T, R = self.U, self.T, self.R
        for a in flows:
            U[a], T[a] = (native[a], ALL) if a in native else (0, 0)
        callers = {}
        for a, f in flows.items():
            for g in f.calls:
                callers.setdefault(g, set()).add(a)
        todo, queued = sorted(flows, reverse=True), set(flows)
        while todo:
            a = todo.pop()
            queued.discard(a)
            u = U[a] | flows[a].solve(0, self.before, True)[0][0]
            if a in savers:
                u &= ARGS
            t = T[a] | flows[a].solve(ALL, lambda g, o: o & self.through(g), False)[0][0]
            if (u, t) != (U[a], T[a]):
                U[a], T[a] = u, t
                for x in callers.get(a, set()) - queued:
                    queued.add(x)
                    todo.append(x)
        # R, from the callers down
        self.rind = RESULTS
        held = pointed | set(native)
        self.whole = set(native) | {a for a in flows if a not in pointed and a not in callers}
        for a in flows:
            R[a] = RESULTS if a in held else 0
        todo, queued = sorted(flows), set(flows)

        def grow(x, more):
            if more & ~R[x]:
                R[x] |= more
                if x not in queued:
                    queued.add(x)
                    todo.append(x)

        while todo:
            a = todo.pop()
            queued.discard(a)
            f = flows[a]
            _, out = f.solve(R[a], self.before_left, True)
            for b, (_, _, syn, _, _, _) in enumerate(f.blocks):
                for kind, tgt, rets in syn:
                    if kind != "call" or tgt == "all":
                        continue
                    after = R[a] if rets else out[b]
                    if tgt is not None:
                        if tgt in R:
                            grow(tgt, after)
                    elif after & ~self.rind:
                        self.rind |= after
                        for x in held:
                            if x in R:
                                grow(x, self.rind)

    def use(self, g):
        return ARGS if g in (None, "all") else self.U.get(g, ALL)

    def through(self, g):
        return ALL if g is None else self.T.get(g, ALL)

    def before(self, g, after):
        return self.use(g) | (after & self.through(g))

    def before_left(self, g, after):
        """The same for what an earlier call leaves"""
        return (self.use(g) & RESULTS) | (after & self.through(g))

    def needed(self, a, flow, n):
        """For the instructions of function a that are calls, returns or polls: the
        registers whose values must be in the struct there"""
        at_ret = ALL if a in self.whole else self.R[a]
        _, out = flow.solve(at_ret, self.before, True)
        need = [None] * n
        for b, (_, _, syn, _, _, _) in enumerate(flow.blocks):
            if not syn:
                continue
            v = 0
            for kind, tgt, rets in syn:
                if tgt == "all":
                    v = ALL
                elif kind == "call":
                    v |= self.before(tgt, at_ret if rets else out[b])
                elif kind == "jump":
                    v |= self.before(None, at_ret)
                elif kind == "ret":
                    v |= at_ret
                else:
                    v |= out[b]
            need[flow.starts[b]] = v
        return need


def unneeded(v):
    """The registers of this module not in the set v"""
    return frozenset(kn for kn, i in IDX.items() if not v >> i & 1)
