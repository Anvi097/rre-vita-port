#!/usr/bin/env python3
"""Do two builds run a race the same? Compares memory dumps of the attract demo's race
(RRE_RACE_DUMP=PREFIX with RRE_RACE_DRAW=1, src/port/hle_race.c).

    race_cmp.py REF1 REF2 REF3 -- NEW1 NEW2      dump prefixes, several runs of each build

Much of the memory depends on timing (sound, loading, buffers in turn), and two runs of
one build differ in thousands of words. A real difference shows as words that changed
since the dump before, are the same in every reference run and the same in every new run,
but not the same in both. Expect some on the threads' stacks (805Axxxx, 80641xxx-
80642xxx) when the translator changed what is kept there; a difference in the physics
would stay and grow from dump to dump.
"""
import sys
from array import array
from pathlib import Path


def load(prefix, n):
    a = array("I")
    a.frombytes(Path(f"{prefix}.{n}").read_bytes())
    return a


def main(args):
    k = args.index("--")
    refs, news = args[:k], args[k + 1:]
    before = load(refs[0], 200)
    for n in range(400, 1201, 200):
        r, w = [load(p, n) for p in refs], [load(p, n) for p in news]
        x = r[0]
        same = [i for i in range(len(x)) if x[i] != before[i] and all(y[i] == x[i] for y in r)]
        off = [i for i in same if w[0][i] != x[i] and all(y[i] == w[0][i] for y in w)]
        pages = {}
        for i in off:
            page = (0x80000000 + 4 * i) >> 12
            pages[page] = pages.get(page, 0) + 1
        print(f"pass {n}: {len(same)} words the same in every reference run, {len(off)} of them always different in the new build:",
              " ".join(f"{p:05X}xxx ({c})" for p, c in sorted(pages.items(), key=lambda t: -t[1])[:10]))
        before = x


if __name__ == "__main__":
    main(sys.argv[1:])
