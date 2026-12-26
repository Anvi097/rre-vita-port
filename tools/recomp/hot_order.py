#!/usr/bin/env python3
"""Order the functions races run, for the Vita's code layout.

The translated game is about 16 MB of ARM code; the Cortex-A9 has 32 KB of
instruction cache and its main TLB covers 512 KB in 4 KB pages. A race's code is
a small part of the program but spread all over it. This puts it together, with
functions that run one after the other close to each other.

  RRE_CALL_LOG=calls.txt build/port-pc/rre_pc ...   (a race; see main_pc.c)
  python3 tools/recomp/hot_order.py calls.txt ... > config/GRJEAF/race_order.txt

Pettis and Hansen's method: every function starts as a chain of its own; from the
most frequent pair down, the chains of the two are joined, by the ends that bring
the pair closest. Chains are then written from the most to the least entered.
"""
import sys
from collections import defaultdict

RARE = 50  # functions entered less than once in this many passes are left out

count, pair, passes = defaultdict(int), defaultdict(int), 0
for name in sys.argv[1:]:
    for line in open(name):
        if line.startswith("#"):
            passes += int(line.split()[2])
            continue
        a, b, n = line.split()
        count[b] += int(n)
        if a != b:
            pair[min(a, b), max(a, b)] += int(n)
if not passes:
    sys.exit("no race in the logs")
hot = {f for f, n in count.items() if n * RARE >= passes}
chain = {f: [f] for f in hot}
for (a, b), n in sorted(pair.items(), key=lambda e: (-e[1], e[0])):
    if a not in hot or b not in hot or chain[a] is chain[b]:
        continue
    x, y = chain[a], chain[b]
    ia, ib = x.index(a), y.index(b)
    # distance between a and b for x+y, reversed(x)+y, x+reversed(y), y+x
    ways = [(len(x) - ia + ib, x + y), (ia + 1 + ib, x[::-1] + y),
            (len(x) - ia + len(y) - 1 - ib, x + y[::-1]), (len(y) - ib + ia, y + x)]
    best = min(ways, key=lambda w: w[0])[1]
    for f in best:
        chain[f] = best
chains = {id(c): c for c in chain.values()}.values()
print("# Functions a race runs, in the order they are linked (tools/recomp/hot_order.py)")
for c in sorted(chains, key=lambda c: (-sum(count[f] for f in c) / len(c), c[0])):
    print("\n".join(c))
