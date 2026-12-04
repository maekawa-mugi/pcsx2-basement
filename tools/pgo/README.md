# Clang PGO build (measured on the AVX-512 test box)

The EE thread of MGS2/MGS3 spends more than half of its time in host C++ (SPU2 mixer, VIF/GIF, MTVU ring, SoundTouch, event tests).
Profile-guided optimisation of that code gave, on a Tiger Lake i5-1135G7 with the Vulkan HW renderer (median of 5, cycles per frame):

| game | CPU thread | GS thread | MTVU |
|---|---:|---:|---:|
| MGS2 (trained) | 18.86M -> 17.71M (-6%) | 16.03M -> 13.90M (-13%) | 9.54M -> 9.13M |
| MGS3 (trained) | 15.38M -> 14.38M (-6.5%) | 14.48M -> 13.67M (-5.6%) | 12.97M -> 13.28M |
| Katamari (not trained) | 13.26M -> 13.46M (+1.5%, JIT bound) | 6.56M -> 5.95M (-9%) | 15.00M -> 14.43M (-3.8%) |

Profiles are specific to the compiler version and the sources, so they are not committed; regenerate them with `build-pgo.sh`.

1. `sh tools/pgo/build-pgo.sh <source> <deps prefix> <work dir>` builds the instrumented binary, runs the states listed in `PGO_STATES`
   (`name=state.p2s|image.iso` entries) for 90 s each, merges the raw profiles and builds the optimised binary.
2. Compare with a plain Release build of the same sources before shipping; check a game that was not in the training set.

Needs proper testing on more workloads: a profile trained on two games can make unrelated paths slower.
