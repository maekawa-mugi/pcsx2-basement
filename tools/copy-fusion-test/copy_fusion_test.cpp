// SPDX-License-Identifier: GPL-3.0+
// Differential test for the AVX copy-fusion peephole in common/emitter/simd.cpp (EmitSimdOp).
// Emits random "movaps d, s; op ..." sequences through the real emitter, runs them, and prints a hash of
// every register after each program. Run once normally and once with PCSX2_NO_COPY_FUSION=1: the hashes
// must be identical, and the fused run must have emitted fewer bytes.
// Needs proper testing on other hosts. This was written by an AI agent and may not have been reviewed.

#include "common/Pcsx2Types.h"
#include "common/emitter/x86emitter.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <windows.h>

using namespace x86Emitter;

static const int kRegs[] = {0, 1, 2, 3, 4, 5, 8, 9, 10, 11}; // avoid callee-saved xmm6/xmm7

struct Rng
{
	std::mt19937_64 g;
	explicit Rng(u64 s) : g(s) {}
	u32 pick(u32 n) { return static_cast<u32>(g() % n); }
};

static xRegisterSSE R(Rng& r) { return xRegisterSSE(kRegs[r.pick(10)]); }
static int g_last_copy_dst = -1;

static void emitRandomOp(Rng& r)
{
	// most of the time, operate on the register the previous copy just wrote (the pattern being fused)
	xRegisterSSE d = (g_last_copy_dst >= 0 && r.pick(100) < 80) ? xRegisterSSE(g_last_copy_dst) : R(r);
	xRegisterSSE a = R(r);
	const xRegisterSSE b = R(r);
	if (r.pick(100) < 12)
		a = d; // source equal to destination: fusion must not apply
	switch (r.pick(38))
	{
		case 0: xADD.PS(d, a); break;
		case 1: xSUB.PS(d, a); break;
		case 2: xMUL.PS(d, a); break;
		case 3: xMAX.PS(d, a); break;
		case 4: xMIN.PS(d, a); break;
		case 5: xAND.PS(d, a); break;
		case 6: xANDN.PS(d, a); break;
		case 7: xOR.PS(d, a); break;
		case 8: xXOR.PS(d, a); break;
		case 9: xPXOR(d, a); break;
		case 10: xPAND(d, a); break;
		case 11: xPANDN(d, a); break;
		case 12: xPOR(d, a); break;
		case 13: xADD.SS(d, a); break;
		case 14: xMUL.SS(d, a); break;
		case 15: xSUB.SS(d, a); break;
		case 16: xSHUF.PS(d, a, static_cast<u8>(r.pick(256))); break;
		case 17: xPSHUF.D(d, a, static_cast<u8>(r.pick(256))); break;
		case 18: xPSRA.D(d, a, static_cast<u8>(r.pick(32))); break;
		case 19: xPSLL.D(d, a, static_cast<u8>(r.pick(32))); break;
		case 20: xPSRL.D(d, a, static_cast<u8>(r.pick(32))); break;
		case 21: xPADD.D(d, a); break;
		case 22: xPSUB.D(d, a); break;
		case 23: xPMIN.SD(d, a); break;
		case 24: xPMAX.SD(d, a); break;
		case 25: xUNPCK.LPS(d, a); break;
		case 26: xUNPCK.HPS(d, a); break;
		case 27: xMOVSS(d, d, a); break;
		case 28: xMOVHL.PS(d, a); break;
		case 29: xMOVLH.PS(d, a); break;
		case 30: xBLEND.PS(d, a, static_cast<u8>(r.pick(16))); break;
		case 31: xPBLEND.W(d, a, static_cast<u8>(r.pick(256))); break;
		case 32: xINSERTPS(d, a, static_cast<u8>(r.pick(256))); break;
		case 33: xDIV.PS(d, a); break;
		case 34: xBLEND.VPS(d, d, a, b); break; // mask may equal d: fusion must back off
		case 35: xBLEND.VPS(d, a, b, d); break;
		case 36: xBLEND.VPS(d, d, a, d); break;
		case 37: xPBLEND.VB(d, d, a, b); break;
	}
	(void)b;
}

static void emitRandomCopy(Rng& r)
{
	const xRegisterSSE d = R(r), s = R(r);
	g_last_copy_dst = d.GetId();
	switch (r.pick(4))
	{
		case 0: xMOVAPS(d, s); break;
		case 1: xMOVDQA(d, s); break;
		case 2: xMOVAPD(d, s); break;
		case 3: xMOVDQU(d, s); break;
	}
}

static u64 fnv(const void* p, size_t n, u64 h)
{
	const u8* b = static_cast<const u8*>(p);
	for (size_t i = 0; i < n; i++)
		h = (h ^ b[i]) * 0x100000001b3ull;
	return h;
}

int main(int argc, char** argv)
{
	x86Emitter::use_avx = true;
	const u32 programs = argc > 1 ? static_cast<u32>(atoi(argv[1])) : 20000;
	u8* code = static_cast<u8*>(VirtualAlloc(nullptr, 1 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
	u64 total_hash = 0xcbf29ce484222325ull;
	u64 total_bytes = 0;
	for (u32 p = 0; p < programs; p++)
	{
		Rng r(0x9e3779b97f4a7c15ull ^ p);
		xSetPtr(code);
		// load the 16 register inputs from [rcx]
		for (int i = 0; i < 10; i++)
			xMOVAPS(xRegisterSSE(kRegs[i]), ptr128[rcx + 16 * i]);
		const u32 nops = 8 + r.pick(40);
		for (u32 k = 0; k < nops; k++)
		{
			// bias toward the pattern the fusion targets, but keep plenty of unrelated mixes
			if (r.pick(100) < 70)
				emitRandomCopy(r);
			emitRandomOp(r);
			if (r.pick(100) < 10)
				emitRandomOp(r);
			if (r.pick(100) < 5)
			{
				// a label bound right after a copy must stop fusion
				xMOVAPS(R(r), R(r));
				xForwardJump8 skip(Jcc_Unconditional);
				skip.SetTarget();
				emitRandomOp(r);
			}
		}
		for (int i = 0; i < 10; i++)
			xMOVAPS(ptr128[rcx + 16 * i], xRegisterSSE(kRegs[i]));
		xRET();
		total_bytes += static_cast<u64>(xGetPtr() - code);

		alignas(16) u32 io[10 * 4];
		std::mt19937 rr(p * 2654435761u + 12345);
		for (auto& v : io)
		{
			// mix of ordinary floats and arbitrary bit patterns (NaN/inf/denormals included)
			v = (rr() & 3) ? std::bit_cast<u32>(static_cast<float>(static_cast<int>(rr() % 2001) - 1000) * 0.37f) : rr();
		}
		reinterpret_cast<void (*)(void*)>(code)(io);
		total_hash = fnv(io, sizeof(io), total_hash);
	}
	std::printf("programs=%u code_bytes=%llu hash=%016llx\n", programs, static_cast<unsigned long long>(total_bytes),
		static_cast<unsigned long long>(total_hash));
	return 0;
}
