# SPDX-License-Identifier: GPL-3.0+
# Sample-weighted instruction mix of JIT code captured by sampler.exe.
#   set SAMPLER_DUMPJIT=<dir> when running sampler.exe, then:  python jit_mix.py <dir> [thread-id]
# Needs capstone (pip install capstone). Each <dir>/t<tid>.counts.txt lists "<addr> <samples>", and
# <dir>/t<tid>_<page>.bin holds the 64KB code pages that had the most samples.
import collections, glob, re, sys

from capstone import Cs, CS_ARCH_X86, CS_MODE_64

d = sys.argv[1]
only = sys.argv[2] if len(sys.argv) > 2 else None
md = Cs(CS_ARCH_X86, CS_MODE_64)
for cf in sorted(glob.glob(d + "/t*.counts.txt")):
    tid = re.search(r"t(\d+)\.counts", cf).group(1)
    if only and tid != only:
        continue
    counts = {int(a, 16): int(n) for a, n in (l.split() for l in open(cf))}
    insn = {}
    for bf in glob.glob(f"{d}/t{tid}_*.bin"):
        base = int(re.search(r"_([0-9a-f]+)\.bin", bf).group(1), 16)
        for i in md.disasm(open(bf, "rb").read(), base):
            insn[i.address] = i
    mn = collections.Counter()
    for a, n in counts.items():
        if a in insn:
            mn[insn[a].mnemonic] += n
    hit = sum(mn.values())
    if hit < 2000:
        continue
    print(f"thread {tid}: {hit} JIT samples")
    for m, n in mn.most_common(30):
        print(f"  {100 * n / hit:5.1f}%  {m}")
