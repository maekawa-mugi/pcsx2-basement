#!/bin/sh
# usage: build-pgo.sh <source dir> <deps prefix> <work dir>   (PGO_STATES="name=/path/state.p2s|/path/game.iso ..." and PGO_DATAPATH=<settings dir>)
set -e
SRC=$1; DEPS=$2; WORK=$3
: "${PGO_STATES:?set PGO_STATES}"; : "${PGO_DATAPATH:?set PGO_DATAPATH}"
mkdir -p "$WORK/raw"; rm -f "$WORK"/raw/*.profraw
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_PREFIX_PATH=$DEPS -DENABLE_TESTS=OFF -DENABLE_GSRUNNER=OFF \
 -DCMAKE_EXE_LINKER_FLAGS_INIT=-fuse-ld=lld -DCMAKE_MODULE_LINKER_FLAGS_INIT=-fuse-ld=lld -DCMAKE_SHARED_LINKER_FLAGS_INIT=-fuse-ld=lld"
cmake -S "$SRC" -B "$WORK/gen" $COMMON -DUSE_PGO_INSTR_GENERATE=ON
ninja -C "$WORK/gen" pcsx2-qt
for entry in $PGO_STATES; do
	state=${entry#*=}; state=${state%%|*}; iso=${entry#*|}
	LLVM_PROFILE_FILE="$WORK/raw/%p.profraw" "$WORK/gen/bin/pcsx2-qt" -batch -datapath "$PGO_DATAPATH" -statefile "$state" -- "$iso" &
	pid=$!; sleep 90; kill -INT $pid; sleep 10; kill -9 $pid 2>/dev/null || true
done
llvm-profdata merge -o "$WORK/pgo.profdata" "$WORK"/raw/*.profraw
cmake -S "$SRC" -B "$WORK/use" $COMMON -DUSE_PGO_PROFDATA="$WORK/pgo.profdata"
ninja -C "$WORK/use" pcsx2-qt
echo "optimised binary: $WORK/use/bin/pcsx2-qt"
