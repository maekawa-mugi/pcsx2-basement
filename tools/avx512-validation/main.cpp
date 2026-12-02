// SPDX-License-Identifier: GPL-3.0+
#include "common/emitter/x86emitter.h"
#include "common/FPControl.h"
#include "common/Console.h"
#include "pcsx2/x86/SoftFloatEmitter.h"
#include "pcsx2/x86/InterpreterAVX512.h"
#include "pcsx2/x86/microVU_SoftFloatTables.h"
#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <vector>
#include <sys/mman.h>
#include "oracle.h"

using namespace x86Emitter;
void pxOnAssertFail(const char* file, int line, const char*, const char* message)
{
	std::fprintf(stderr, "%s:%d: %s\n", file, line, message);
	std::abort();
}
namespace Log
{
	void Writev(LOGLEVEL, ConsoleColors, const char* format, va_list args) { std::vfprintf(stderr, format, args); }
} // namespace Log
ConsoleLogWriter<LOGLEVEL_INFO> Console;
struct
{
	struct
	{
		FPControlRegister FPUFPCR{0x7f80}, VU0FPCR{0xffc0}, VU1FPCR{0xffc0};
	} Cpu;
} EmuConfig;
struct
{
	alignas(16) u32 absclip[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
} mVUglob;
namespace ProcessorFeatures
{
	enum class VectorISA { None, SSE4, AVX, AVX2 };
}
struct
{
	bool hasFastPext = true;
	ProcessorFeatures::VectorISA vectorISA = ProcessorFeatures::VectorISA::AVX2;
} g_cpu;
#define CHECK_FPU_SOFT true
#define CHECK_VU_SOFT(index) true

extern "C" size_t ZSTD_decompress(void*, size_t, const void*, size_t);
namespace MicroVUSoftFloatTables
{
	const std::uint64_t* sqrt_correction_lookup;
	const std::uint8_t* first_one_correction_lookup;
	const std::uint64_t* reciprocal_correction_lookup;
	void InitializeCorrectionTables()
	{
		static SqrtCorrectionTable sqrt;
		static FirstOneCorrectionTable first;
		static ReciprocalCorrectionTable reciprocal;
		static bool initialized = false;
		if (!initialized)
		{
			if (ZSTD_decompress(sqrt.data(), sizeof(sqrt), compressed_sqrt_correction_table, compressed_sqrt_correction_table_size) != sizeof(sqrt) ||
				ZSTD_decompress(first.data(), sizeof(first), compressed_first_one_correction_table, compressed_first_one_correction_table_size) != sizeof(first) ||
				ZSTD_decompress(reciprocal.data(), sizeof(reciprocal), compressed_reciprocal_correction_table, compressed_reciprocal_correction_table_size) != sizeof(reciprocal))
				std::abort();
			initialized = true;
		}
		sqrt_correction_lookup = sqrt.data();
		first_one_correction_lookup = first.data();
		reciprocal_correction_lookup = reciprocal.data();
	}
} // namespace MicroVUSoftFloatTables
#include "generators.h"
#include "pcsx2/x86/MMIAVX512.inl"
#include "pcsx2/x86/VUMinMaxAVX512.h"

template <typename F>
static std::array<double, 2> benchmarkPair(F fn)
{
	// Warm up and alternate order so short kernels do not measure clock ramping.
	for (int i = 0; i < 1000000; i++)
	{
		fn(0);
		fn(1);
	}
	std::array<std::array<double, 9>, 2> samples;
	for (int round = 0; round < 9; round++)
		for (int order = 0; order < 2; order++)
		{
			const int backend = (round + order) & 1;
			auto start = std::chrono::steady_clock::now();
			for (int i = 0; i < 2000000; i++)
				fn(backend);
			samples[backend][round] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / 2000000;
		}
	for (auto& sample : samples)
		std::sort(sample.begin(), sample.end());
	return {samples[0][4], samples[1][4]};
}

// 3 normally (SSE4 / AVX2 / AVX-512); 2 with AVX512_VALIDATION_AVX2_ONLY=1 so the AVX2 round can run on a non-AVX-512 host.
static int g_backends = 3;

namespace MMIGenerator
{
	static int EEREC_D, EEREC_S, EEREC_T, EEREC_LO, EEREC_HI, temporary, Rs_value, Rt_value, Rd_value;
#define _Rd_ Rd_value
#define _Rs_ Rs_value
#define _Rt_ Rt_value
	struct XmmRegStub { int inuse; };
	static XmmRegStub xmmregs[32];
	static bool CanUse3Arg(u32 d, u32 s, u32 t) { return d == s || d != t || x86Emitter::use_avx; }
	static int _allocTempXMMreg(int) { return temporary--; }
	static void _freeXMMreg(int) {}
	static void _clearNeededXMMregs() {}
	static constexpr int XMMT_INT = 0;
	template <typename Op>
	static void ThreeArg(const Op& op, u32 d, u32 s, u32 t)
	{
		if (CanUse3Arg(d, s, t))
			op(xRegisterSSE(d), xRegisterSSE(s), xRegisterSSE(t));
		else
		{
			int t0reg = _allocTempXMMreg(XMMT_INT);
			xMOVDQA(xRegisterSSE(t0reg), xRegisterSSE(t));
			xMOVDQA(xRegisterSSE(d), xRegisterSSE(s));
			op(xRegisterSSE(d), xRegisterSSE(t0reg));
			_freeXMMreg(t0reg);
		}
	}
#include "mmi-generators.h"
#undef _Rd_
#undef _Rs_
#undef _Rt_
} // namespace MMIGenerator

static int testProductionMMIJit()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	const std::array generators = {MMIGenerator::recPEXT5, MMIGenerator::recPPAC5,
		MMIGenerator::recPADDSW, MMIGenerator::recPSUBSW, MMIGenerator::recPABSW, MMIGenerator::recPABSH,
		MMIGenerator::recPPACW, MMIGenerator::recPPACH, MMIGenerator::recPPACB,
		MMIGenerator::recPADDUW, MMIGenerator::recPSUBUW, MMIGenerator::recPSLLVW, MMIGenerator::recPSRLVW, MMIGenerator::recPSRAVW,
		MMIGenerator::recPEXEH, MMIGenerator::recPREVH, MMIGenerator::recPEXCH, MMIGenerator::recPCPYH};
	const char* names[] = {"PEXT5", "PPAC5", "PADDSW", "PSUBSW", "PABSW", "PABSH", "PPACW", "PPACH", "PPACB",
		"PADDUW", "PSUBUW", "PSLLVW", "PSRLVW", "PSRAVW", "PEXEH", "PREVH", "PEXCH", "PCPYH"};
	std::mt19937 rng(0x5900512);
	const u32 edges[] = {0, 1, 0xffffffffu, 0x7fffffffu, 0x80000000u, 0x80008000u, 0x7fff7fffu};
	for (size_t op = 0; op < generators.size(); op++)
	for (int rsZero = (op == 6 ? 1 : 0); rsZero < (op >= 6 && op <= 8 ? 2 : 1); rsZero++) // PPACW general form swaps registers instead of writing Rd
		for (auto ids : {std::array{0, 1, 2}, std::array{0, 1, 0}, std::array{0, 1, 1}, std::array{0, 0, 2}, std::array{0, 0, 0}})
		{
			MMIGenerator::Rs_value = rsZero ? 0 : 1;
			MMIGenerator::Rt_value = 1;
			std::array<Kernel, 3> kernels; // 0: SSE4 (no VEX), 1: AVX2, 2: AVX-512
			for (int backend = 0; backend < g_backends; backend++)
			{
				const auto features = avx512;
				const bool saved_avx = use_avx;
				if (backend < 2)
					avx512 = {};
				use_avx = backend != 0;
				xAlignPtr(64);
				kernels[backend] = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
				xMOVDQU(xRegisterSSE(ids[0]), ptr[rdi]);
				if (ids[1] != ids[0])
					xMOVDQU(xRegisterSSE(ids[1]), ptr[rsi]);
				MMIGenerator::EEREC_S = ids[0];
				MMIGenerator::EEREC_T = ids[1];
				MMIGenerator::EEREC_D = ids[2];
				MMIGenerator::temporary = 15;
				generators[op]();
				xMOVDQU(ptr[rdx], xRegisterSSE(ids[2]));
				xRET();
				avx512 = features;
				use_avx = saved_avx;
			}
			for (u32 i = 0; i < 100000; i++)
			{
				alignas(16) u32 a[4], b[4], expected[4], actual[4];
				for (int lane = 0; lane < 4; lane++)
				{
					a[lane] = i < std::size(edges) * std::size(edges) ? edges[i % std::size(edges)] : rng();
					b[lane] = i < std::size(edges) * std::size(edges) ? edges[i / std::size(edges)] : rng();
					if (ids[0] == ids[1])
						b[lane] = a[lane];
					const u32 value = b[lane];
					if (op == 0)
						expected[lane] = ((value & 31) << 3) | ((value & 0x3e0) << 6) | ((value & 0x7c00) << 9) | ((value & 0x8000) << 16);
					else if (op == 1)
						expected[lane] = ((value >> 3) & 31) | ((value >> 6) & 0x3e0) | ((value >> 9) & 0x7c00) | ((value >> 16) & 0x8000);
					else if (op == 2 || op == 3)
					{
						const s64 x = static_cast<s32>(a[lane]), y = static_cast<s32>(b[lane]);
						expected[lane] = static_cast<u32>(std::clamp<s64>(op == 2 ? x + y : x - y, -2147483648LL, 2147483647LL));
					}
					else if (op == 4)
					{
						const s64 x = static_cast<s32>(value);
						expected[lane] = static_cast<u32>(std::min<s64>(x < 0 ? -x : x, 2147483647LL));
					}
					else if (op == 5)
					{
						expected[lane] = 0;
						for (int half = 0; half < 2; half++)
						{
							const s32 x = static_cast<s16>(value >> (half * 16));
							expected[lane] |= static_cast<u32>(std::min(x < 0 ? -x : x, 32767)) << (half * 16);
						}
					}
				}
				if (op >= 14)
				{
					// Fixed halfword permutation (PSHUFLW/PSHUFHW with the same imm8) of Rt.
					const u8 imm = op == 14 ? 0xc6 : op == 15 ? 0x1b : op == 16 ? 0xd8 : 0x00;
					u16 src[8], dest[8];
					std::memcpy(src, b, 16);
					for (int q = 0; q < 2; q++)
						for (int h = 0; h < 4; h++)
							dest[q * 4 + h] = src[q * 4 + ((imm >> (h * 2)) & 3)];
					std::memcpy(expected, dest, 16);
				}
				else if (op >= 9)
				{
					for (int lane = 0; lane < 4; lane++)
						expected[lane] = 0;
					if (op == 9 || op == 10)
						for (int lane = 0; lane < 4; lane++)
						{
							const u64 x = a[lane], y = b[lane];
							expected[lane] = op == 9 ? static_cast<u32>(std::min<u64>(x + y, 0xffffffffull)) : static_cast<u32>(x > y ? x - y : 0);
						}
					else
						for (int q = 0; q < 2; q++)
						{
							const u32 count = a[q * 2] & 31, v = b[q * 2];
							const u32 r = op == 11 ? v << count : op == 12 ? v >> count : static_cast<u32>(static_cast<s32>(v) >> count);
							const s64 ext = static_cast<s32>(r);
							std::memcpy(expected + q * 2, &ext, 8);
						}
				}
				else if (op >= 6)
				{
					// PPACW/H/B: even elements of Rt fill the low 64 bits, even elements of Rs the high 64.
					// S = a (zero if $0), T = b.
					u32 s[4], t[4];
					for (int lane = 0; lane < 4; lane++)
					{
						s[lane] = rsZero ? 0 : a[lane];
						t[lane] = b[lane];
					}
					std::memset(expected, 0, 16);
					const int elemBytes = op == 6 ? 4 : (op == 7 ? 2 : 1);
					const int count = 8 / elemBytes; // elements per half
					for (int half = 0; half < 2; half++)
					{
						const u8* src = reinterpret_cast<const u8*>(half ? s : t);
						u8* dest = reinterpret_cast<u8*>(expected) + half * 8;
						for (int e = 0; e < count; e++)
							std::memcpy(dest + e * elemBytes, src + e * 2 * elemBytes, elemBytes);
					}
				}
				for (int backend = 0; backend < g_backends; backend++)
				{
					kernels[backend](a, b, actual);
					if (std::memcmp(actual, expected, 16))
					{
						std::printf("FAIL production MMI op=%zu ids=%d/%d/%d iteration=%u\n", op, ids[0], ids[1], ids[2], i);
						return 1;
					}
				}
			}
			if (g_backends == 3 && ids == std::array{0, 1, 2})
			{
				alignas(16) u32 a[4] = {0x7fffffffu, 0x80000000u, 0x80008000u, 0xffffffffu};
				alignas(16) u32 b[4] = {1, 0xffffffffu, 0x7fff7fffu, 1}, output[4];
				const auto times = benchmarkPair([&](int backend) { kernels[backend + 1](a, b, output); });
				std::printf("BENCH JIT %s AVX2 %.3f AVX512 %.3f ns/call (paired median 9) speedup %.3f\n", names[op], times[0], times[1], times[0] / times[1]);
			}
		}
	std::puts("PASS production MMI: PEXT5/PPAC5/PADDSW/PSUBSW/PABSW/PABSH/PPACW/PPACH/PPACB/PEXEH/PREVH/PEXCH/PCPYH, 100000 inputs, all aliases, AVX2/AVX512 vs scalar oracle");
	return 0;
}

// PMULTH / PMADDH / PMSUBH: S, T halfwords -> 32-bit products; LO = {p0,p1,p4,p5}, HI = {p2,p3,p6,p7},
// Rd = {p0,p2,p4,p6} (after accumulation for MADD/MSUB). Tested on SSE4 / AVX2 / AVX-512, with and without Rd.
static int testHalfwordMultiply()
{
	using Kernel = void (*)(const u32*, const u32*, const u32*, const u32*, u32*);
	const std::array generators = {MMIGenerator::recPMULTH, MMIGenerator::recPMADDH, MMIGenerator::recPMSUBH, MMIGenerator::recPHMSBH};
	const char* names[] = {"PMULTH", "PMADDH", "PMSUBH", "PHMSBH"};
	std::mt19937 rng(0x48414c46);
	for (size_t op = 0; op < generators.size(); op++)
		for (int withRd = 0; withRd < 2; withRd++)
			for (int sameST = 0; sameST < 2; sameST++)
			{
				std::array<Kernel, 3> kernels;
				for (int backend = 0; backend < g_backends; backend++)
				{
					const auto features = avx512;
					const bool saved_avx = use_avx;
					if (backend < 2)
						avx512 = {};
					use_avx = backend != 0;
					xAlignPtr(64);
					kernels[backend] = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
					xMOVDQU(xRegisterSSE(1), ptr[rdi]);
					if (sameST)
						xMOVDQA(xRegisterSSE(2), xRegisterSSE(1));
					else
						xMOVDQU(xRegisterSSE(2), ptr[rsi]);
					xMOVDQU(xRegisterSSE(3), ptr[rdx]);
					xMOVDQU(xRegisterSSE(4), ptr[rcx]);
					MMIGenerator::EEREC_S = 1;
					MMIGenerator::EEREC_T = sameST ? 1 : 2;
					MMIGenerator::EEREC_LO = 3;
					MMIGenerator::EEREC_HI = 4;
					MMIGenerator::EEREC_D = 5;
					MMIGenerator::Rd_value = withRd;
					MMIGenerator::temporary = 15;
					generators[op]();
					xMOVDQU(ptr[r8], xRegisterSSE(5));
					xMOVDQU(ptr[r8 + 16], xRegisterSSE(3));
					xMOVDQU(ptr[r8 + 32], xRegisterSSE(4));
					xRET();
					avx512 = features;
					use_avx = saved_avx;
				}
				for (u32 i = 0; i < 100000; i++)
				{
					alignas(16) u32 s[4], t[4], lo[4], hi[4], actual[12], expected[12] = {};
					for (int k = 0; k < 4; k++)
					{
						s[k] = i < 16 ? (i & 1 ? 0x80008000u : 0x7fff7fffu) : rng();
						t[k] = i < 16 ? (i & 2 ? 0x80008000u : 0x7fff7fffu) : rng();
						lo[k] = rng();
						hi[k] = rng();
					}
					if (sameST)
						std::memcpy(t, s, 16);
					s32 p[8];
					for (int h = 0; h < 8; h++)
						p[h] = static_cast<s32>(static_cast<s16>(reinterpret_cast<const u16*>(s)[h])) * static_cast<s32>(static_cast<s16>(reinterpret_cast<const u16*>(t)[h]));
					const int loIdx[4] = {0, 1, 4, 5}, hiIdx[4] = {2, 3, 6, 7};
					u32 rlo[4], rhi[4];
					for (int k = 0; k < 4; k++)
					{
						const u32 a = static_cast<u32>(p[loIdx[k]]), b = static_cast<u32>(p[hiIdx[k]]);
						rlo[k] = op == 0 ? a : op == 1 ? lo[k] + a : lo[k] - a;
						rhi[k] = op == 0 ? b : op == 1 ? hi[k] + b : hi[k] - b;
					}
					std::memcpy(expected + 4, rlo, 16);
					std::memcpy(expected + 8, rhi, 16);
					if (withRd)
					{
						expected[0] = rlo[0];
						expected[1] = rhi[0];
						expected[2] = rlo[2];
						expected[3] = rhi[2];
					}
						if (op == 3)
						{
							// PHMSBH: per dword i, diff_i = p[2i+1] - p[2i]; the undocumented upper word is ~p[2i+1].
							// LO = {d0,n0,d2,n2}, HI = {d1,n1,d3,n3}, Rd = {d0,d1,d2,d3}.
							u32 d[4], n[4];
							for (int k = 0; k < 4; k++)
							{
								d[k] = static_cast<u32>(p[2 * k + 1]) - static_cast<u32>(p[2 * k]);
								n[k] = ~static_cast<u32>(p[2 * k + 1]);
							}
							const u32 elo[4] = {d[0], n[0], d[2], n[2]}, ehi[4] = {d[1], n[1], d[3], n[3]};
							std::memcpy(expected + 4, elo, 16);
							std::memcpy(expected + 8, ehi, 16);
							if (withRd)
								std::memcpy(expected, d, 16);
						}
					for (int backend = 0; backend < g_backends; backend++)
					{
						std::memset(actual, 0, sizeof(actual));
						kernels[backend](s, t, lo, hi, actual);
						if (std::memcmp(actual + 4, expected + 4, 32) || (withRd && std::memcmp(actual, expected, 16)))
						{
							std::printf("FAIL %s withRd=%d sameST=%d backend=%d iteration=%u\n", names[op], withRd, sameST, backend, i);
							return 1;
						}
					}
				}
				if (g_backends == 3 && withRd && !sameST)
				{
					alignas(16) u32 s[4] = {0x7fff8001u, 0x12345678u, 0x80008000u, 0xffff0001u}, t[4] = {0x00027fffu, 0x9abcdef0u, 0x7fff7fffu, 0x00010001u}, lo[4] = {1, 2, 3, 4}, hi[4] = {5, 6, 7, 8}, out[12];
					const auto sse_avx2 = benchmarkPair([&](int backend) { kernels[backend](s, t, lo, hi, out); });
					const auto avx2_512 = benchmarkPair([&](int backend) { kernels[backend + 1](s, t, lo, hi, out); });
					std::printf("BENCH10 %s withRd SSE4 %.3f AVX2 %.3f AVX512 %.3f ns/call (SSE4/AVX2 %.3f, AVX2/AVX512 %.3f)\n", names[op], sse_avx2[0], sse_avx2[1], avx2_512[1], sse_avx2[0] / sse_avx2[1], avx2_512[0] / avx2_512[1]);
				}
			}
	std::puts("PASS PMULTH/PMADDH/PMSUBH/PHMSBH: SSE4 / AVX2 / AVX-512 vs scalar reference, with and without Rd, 100000 inputs");
	return 0;
}

static int testVUMinMax()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	std::mt19937 rng(0x6d1a);
	const u32 edges[] = {0, 0x80000000u, 1, 0x80000001u, 0x7f7fffffu, 0x7f800000u, 0x7fffffffu, 0xff7fffffu,
		0xff800000u, 0xffffffffu, 0x3f800000u, 0xbf800000u};
	for (int min = 0; min < 2; min++)
	{
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		xMOVDQU(xmm0, ptr[rdi]);
		xMOVDQU(xmm1, ptr[rsi]);
		emitVUMinMaxAVX512(xmm0, xmm1, xmm2, xmm3, min);
		xMOVDQU(ptr[rdx], xmm0);
		xRET();
		for (u32 i = 0; i < 200000; i++)
		{
			alignas(16) u32 a[4], b[4], expected[4], actual[4];
			for (int k = 0; k < 4; k++)
			{
				a[k] = i < 144 ? edges[i % 12] : (i & 1 ? rng() : edges[rng() % 12]);
				b[k] = i < 144 ? edges[i / 12] : (i & 2 ? rng() : edges[rng() % 12]);
				// Reference: PS2 compares as sign-magnitude integers (bit pattern, no NaN handling).
				const auto key = [](u32 x) { return static_cast<s32>(x & 0x80000000u ? x ^ 0x7fffffffu : x); };
				const bool pickTo = min ? key(b[k]) > key(a[k]) : key(a[k]) > key(b[k]);
				expected[k] = pickTo ? a[k] : b[k];
			}
			kernel(a, b, actual);
			if (std::memcmp(actual, expected, 16))
			{
				std::printf("FAIL VU %s iteration=%u\n", min ? "MINI" : "MAX", i);
				return 1;
			}
		}
	}
	std::puts("PASS VU MAX/MINI AVX512 order-key blend vs scalar reference, 200000 inputs each");
	return 0;
}

static int testQFSRV()
{
	using Kernel = void (*)(const u8*, const u8*, u8*, u32);
	alignas(16) static const u8 iota[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
	xAlignPtr(64);
	const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]); // Rs
	xMOVDQU(xmm1, ptr[rsi]); // Rt
	emitQFSRVAVX512(xmm2, xmm0, xmm1, ecx, iota);
	xMOVDQU(ptr[rdx], xmm2);
	xRET();
	std::mt19937 rng(0x9f51);
	for (u32 i = 0; i < 100000; i++)
	{
		alignas(16) u8 s[16], t[16], actual[16], expected[16], both[32];
		for (int k = 0; k < 16; k++)
		{
			s[k] = rng();
			t[k] = rng();
		}
		std::memcpy(both, t, 16);
		std::memcpy(both + 16, s, 16);
		const u32 sa = i & 15;
		std::memcpy(expected, both + sa, 16);
		kernel(s, t, actual, sa);
		if (std::memcmp(actual, expected, 16))
		{
			std::printf("FAIL QFSRV sa=%u\n", sa);
			return 1;
		}
	}
	std::puts("PASS QFSRV VPERMI2B vs memory-concatenation reference, 100000 inputs");
	return 0;
}

// Instruction sequences added in the AVX2 round: PLZCW via LZCNT, PMFHL.LH via VPSHUFB + unpack.
// Same emission as iR5900 recEmitCodeContentCheck (AVX2 branch + scalar tail), with the
// discard dispatcher replaced by a local stub returning 1.
alignas(32) static u32 s_codeCheckHost[256];
alignas(32) static u32 s_codeCheckExpected[256];
static int testCodeContentCheck()
{
	using Kernel = int (*)();
	const bool saved_avx = use_avx;
	use_avx = true;
	std::mt19937 rng(0x5c0de);
	for (u32 count : {1u, 2u, 7u, 8u, 9u, 12u, 15u, 16u, 17u, 24u, 31u, 32u, 33u, 64u, 100u, 129u, 256u})
	{
		for (u32 i = 0; i < count; i++)
			s_codeCheckHost[i] = rng();
		xAlignPtr(64);
		const u8* const discard = xGetPtr();
		xMOV(eax, 1);
		xRET();
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		const u8* const host = reinterpret_cast<const u8*>(s_codeCheckHost);
		u32 vector_words = 0;
		if (count >= 8)
		{
			vector_words = count & ~7u;
			std::memcpy(s_codeCheckExpected, s_codeCheckHost, vector_words * sizeof(u32));
			for (u32 c = 0; c < vector_words / 8; c++)
			{
				const xRegisterSSE& acc = (c == 0) ? ymm0 : ymm1;
				xMOVUPS(acc, ptr[host + c * 32]);
				xPXOR(acc, acc, ptr[&s_codeCheckExpected[c * 8]]);
				if (c != 0)
					xPOR(ymm0, ymm0, ymm1);
			}
			xPTEST(ymm0, ymm0);
			xVZEROUPPER();
			xJNE(discard);
		}
		for (u32 i = vector_words; i < count; i++)
		{
			xCMP(ptr32[host + i * 4], s_codeCheckHost[i]);
			xJNE(discard);
		}
		xXOR(eax, eax);
		xRET();

		if (kernel() != 0)
		{
			std::printf("FAIL code content check count=%u: unchanged words reported as modified\n", count);
			use_avx = saved_avx;
			return 1;
		}
		for (u32 i = 0; i < count; i++)
		{
			for (u32 bit : {0u, 13u, 31u})
			{
				s_codeCheckHost[i] ^= 1u << bit;
				const int r = kernel();
				s_codeCheckHost[i] ^= 1u << bit;
				if (r != 1)
				{
					std::printf("FAIL code content check count=%u word=%u bit=%u not detected\n", count, i, bit);
					use_avx = saved_avx;
					return 1;
				}
			}
		}
		// Words past the block must not be read as part of it.
		s_codeCheckHost[count < 256 ? count : 255] ^= count < 256 ? 0xffffffffu : 0;
		if (count < 256 && kernel() != 0)
		{
			std::printf("FAIL code content check count=%u: word past the block affected the result\n", count);
			use_avx = saved_avx;
			return 1;
		}
	}
	use_avx = saved_avx;
	std::puts("PASS EE code content check (AVX2 32B chunks + scalar tail), 17 sizes, every word x3 bits");
	return 0;
}

static int testPhase15()
{
	{
		using Kernel = void (*)(const u32*, u32*);
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		// Same sequence as recPLZCW's LZCNT path: ecx = x >> 31 (arith); eax = lzcnt(x ^ ecx) - 1.
		xMOV(eax, ptr32[rdi]);
		xMOV(ecx, eax);
		xSAR(ecx, 31);
		xXOR(eax, ecx);
		xLZCNT(eax, eax);
		xDEC(eax);
		xMOV(ptr32[rsi], eax);
		xRET();
		std::mt19937 rng(0x1c47);
		for (u32 i = 0; i < 200000; i++)
		{
			u32 value = i < 32 ? (1u << i) : i < 64 ? ~(1u << (i - 32)) : i == 64 ? 0 : i == 65 ? 0xffffffffu : rng() >> (rng() % 32);
			if (i >= 66 && (rng() & 1))
				value = ~value;
			// Reference: the BSR form of recPLZCW.
			const u32 n = static_cast<s32>(value) < 0 ? ~value : value;
			u32 expected = 31;
			if (n)
				expected = 31 - (31 - std::countl_zero(n)) - 1;
			u32 actual = 0;
			kernel(&value, &actual);
			if (actual != expected)
			{
				std::printf("FAIL PLZCW LZCNT value=%08x got=%u want=%u\n", value, actual, expected);
				return 1;
			}
		}
		std::puts("PASS PLZCW LZCNT sequence vs BSR semantics");
	}
	{
		using Kernel = void (*)(const u32*, const u32*, u32*);
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		xMOVDQU(xmm0, ptr[rdi]); // LO
		xMOVDQU(xmm1, ptr[rsi]); // HI
		const bool saved_avx = use_avx;
		use_avx = true;
		// Same sequence as recPMFHL case LH on AVX: tmp = pack(LO), D = pack(HI), D = punpckldq(tmp, D).
		xPSHUF.B(xmm3, xmm0, ptr128[MMIGenerator::s_packEvenHalfMask]);
		xPSHUF.B(xmm2, xmm1, ptr128[MMIGenerator::s_packEvenHalfMask]);
		xPUNPCK.LDQ(xmm2, xmm3, xmm2);
		use_avx = saved_avx;
		xMOVDQU(ptr[rdx], xmm2);
		xRET();
		std::mt19937 rng(0x77aa);
		for (u32 i = 0; i < 100000; i++)
		{
			alignas(16) u32 lo[4], hi[4], actual[4], expected[4] = {};
			for (int k = 0; k < 4; k++)
			{
				lo[k] = rng();
				hi[k] = rng();
			}
			const u16* l16 = reinterpret_cast<const u16*>(lo);
			const u16* h16 = reinterpret_cast<const u16*>(hi);
			const u16 v[8] = {l16[0], l16[2], h16[0], h16[2], l16[4], l16[6], h16[4], h16[6]};
			std::memcpy(expected, v, 16);
			kernel(lo, hi, actual);
			if (std::memcmp(actual, expected, 16))
			{
				std::puts("FAIL PMFHL.LH AVX2");
				return 1;
			}
		}
		std::puts("PASS PMFHL.LH VPSHUFB+unpack (AVX) vs interpreter semantics");
	}
	return 0;
}

static int testPMFHLWords()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	std::mt19937 rng(0x2fb1);
	for (int kind : {0, 1, 3})
	{
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		xMOVDQU(xmm0, ptr[rdi]); // LO
		xMOVDQU(xmm1, ptr[rsi]); // HI
		emitPMFHLAVX512(xmm2, xmm0, xmm1, kind == 3 ? xmm3 : xmm2, kind);
		xMOVDQU(ptr[rdx], xmm2);
		xRET();
		for (u32 i = 0; i < 50000; i++)
		{
			alignas(16) u32 lo[4], hi[4], actual[4], expected[4] = {};
			for (int k = 0; k < 4; k++)
			{
				lo[k] = rng();
				hi[k] = rng();
			}
			const u16* l16 = reinterpret_cast<const u16*>(lo);
			const u16* h16 = reinterpret_cast<const u16*>(hi);
			u16* e16 = reinterpret_cast<u16*>(expected);
			if (kind == 0)
				expected[0] = lo[0], expected[1] = hi[0], expected[2] = lo[2], expected[3] = hi[2];
			else if (kind == 1)
				expected[0] = lo[1], expected[1] = hi[1], expected[2] = lo[3], expected[3] = hi[3];
			else
			{
				const u16 v[8] = {l16[0], l16[2], h16[0], h16[2], l16[4], l16[6], h16[4], h16[6]};
				std::memcpy(e16, v, 16);
			}
			kernel(lo, hi, actual);
			if (std::memcmp(actual, expected, 16))
			{
				std::printf("FAIL PMFHL kind=%d iteration=%u\n", kind, i);
				return 1;
			}
		}
	}
	std::puts("PASS PMFHL LW/UW/LH AVX512 vs interpreter semantics");
	return 0;
}

static int testBroadcastD()
{
	using Kernel = void (*)(u32, u32*);
	xAlignPtr(64);
	const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xVPBROADCASTD(xmm1, edi);
	xMOVDQU(ptr[rsi], xmm1);
	xRET();
	std::mt19937 rng(0x7c1);
	for (int i = 0; i < 1000; i++)
	{
		const u32 v = rng();
		alignas(16) u32 out[4] = {};
		kernel(v, out);
		if (out[0] != v || out[1] != v || out[2] != v || out[3] != v)
		{
			std::puts("FAIL VPBROADCASTD");
			return 1;
		}
	}
	std::puts("PASS VPBROADCASTD r32 (CTC2 I / STATUS broadcast)");
	return 0;
}

// BMI2 SHLX/SHRX/SARX (EE variable shifts), BLTZ sign PTEST, and the iFPUd underflow VPMULTISHIFTQB repack.
static int testPhase10()
{
	std::mt19937_64 rng(0x5a17);
	// Variable shifts: register and memory sources, 32 and 64-bit, counts above the operand width (masked).
	using ShiftKernel = u64 (*)(u64, u64, const u64*);
	for (int kind = 0; kind < 3; kind++)
		for (int wide = 0; wide < 2; wide++)
			for (int mem = 0; mem < 2; mem++)
			{
				const xImplBMI_RVM& op = kind == 0 ? xSHLX : kind == 1 ? xSHRX : xSARX;
				xAlignPtr(64);
				const auto kernel = reinterpret_cast<ShiftKernel>(xGetAlignedCallTarget());
				if (wide)
				{
					if (mem)
						op(rax, rsi, ptr64[rdx]);
					else
						op(rax, rsi, rdi);
				}
				else
				{
					if (mem)
						op(eax, esi, ptr32[rdx]);
					else
						op(eax, esi, edi);
					xMOVSX(rax, eax);
				}
				xRET();
				for (int i = 0; i < 100000; i++)
				{
					const u64 t = rng(), c = i < 130 ? i : rng();
					const u64 got = kernel(t, c, &t);
					u64 want;
					if (wide)
					{
						const u32 n = c & 63;
						want = kind == 0 ? t << n : kind == 1 ? t >> n : static_cast<u64>(static_cast<s64>(t) >> n);
					}
					else
					{
						const u32 n = c & 31, v = static_cast<u32>(t);
						const u32 r = kind == 0 ? v << n : kind == 1 ? v >> n : static_cast<u32>(static_cast<s32>(v) >> n);
						want = static_cast<u64>(static_cast<s64>(static_cast<s32>(r)));
					}
					if (got != want)
					{
						std::printf("FAIL BMI2 shift kind=%d wide=%d mem=%d i=%d\n", kind, wide, mem, i);
						return 1;
					}
				}
			}
	// BLTZ sign test: ZF is set when bit 63 of the low qword is clear.
	{
		using Kernel = u32 (*)(const u64*);
		alignas(16) static const u32 mask[4] = {0, 0x80000000u, 0, 0};
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		xMOVDQU(xmm1, ptr[rdi]);
		xPTEST(xmm1, ptr128[mask]);
		xSETZ(al);
		xMOVZX(eax, al);
		xRET();
		for (int i = 0; i < 100000; i++)
		{
			alignas(16) u64 v[2] = {i < 4 ? (i & 1 ? 0x8000000000000000ull : 0x7fffffffffffffffull) : static_cast<u64>(rng()), rng()};
			if (kernel(v) != ((v[0] >> 63) == 0))
			{
				std::puts("FAIL BLTZ PTEST");
				return 1;
			}
		}
	}
	// iFPUd underflow repack: (x<<12>>41) | (x>>63<<31) per qword vs multishift + mask.
	if (avx512.HasCore())
	{
		using Kernel = void (*)(const u64*, u64*);
		alignas(16) static const u8 ctrl[16] = {29, 37, 45, 56, 0, 0, 0, 0, 29, 37, 45, 56, 0, 0, 0, 0};
		alignas(16) static const u8 mask[16] = {0xff, 0xff, 0x7f, 0x80, 0, 0, 0, 0, 0xff, 0xff, 0x7f, 0x80, 0, 0, 0, 0};
		xAlignPtr(64);
		const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
		xMOVDQU(xmm1, ptr[rdi]);
		xMOVAPS(xmm2, ptr128[ctrl]);
		xVPMULTISHIFTQB(xmm1, xmm2, xmm1);
		xPAND(xmm1, ptr128[mask]);
		xMOVDQU(ptr[rsi], xmm1);
		xRET();
		for (int i = 0; i < 200000; i++)
		{
			alignas(16) u64 in[2] = {rng(), rng()}, out[2];
			kernel(in, out);
			for (int k = 0; k < 2; k++)
			{
				const u64 want = ((in[k] << 12) >> 41) | (((in[k] >> 63) << 31));
				if (out[k] != want)
				{
					std::puts("FAIL iFPUd repack");
					return 1;
				}
			}
		}
	}
	// Paired micro-benchmarks (call overhead included; both sides pay it equally).
	{
		using K = u64 (*)(u64, u64, const u64*);
		xAlignPtr(64);
		const auto oldShift = reinterpret_cast<K>(xGetAlignedCallTarget());
		xMOV(rcx, rsi);
		xMOV(rax, rdi);
		xSHL(rax, cl);
		xRET();
		xAlignPtr(64);
		const auto newShift = reinterpret_cast<K>(xGetAlignedCallTarget());
		xSHLX(rax, rsi, rdi);
		xRET();
		const std::array<K, 2> k = {oldShift, newShift};
		volatile u64 sink = 0;
		const auto t = benchmarkPair([&](int b) { sink = k[b](0x123456789abcdefull, 13, nullptr); });
		std::printf("BENCH10 DSLLV mov rcx+shl vs shlx: %.3f vs %.3f ns/call (speedup %.3f)\n", t[0], t[1], t[0] / t[1]);

		using P = u32 (*)(const u64*);
		alignas(16) static const u32 mask[4] = {0, 0x80000000u, 0, 0};
		xAlignPtr(64);
		const auto oldSign = reinterpret_cast<P>(xGetAlignedCallTarget());
		xMOVDQU(xmm1, ptr[rdi]);
		xMOVMSKPS(eax, xmm1);
		xTEST(al, 2);
		xSETZ(al);
		xMOVZX(eax, al);
		xRET();
		xAlignPtr(64);
		const auto newSign = reinterpret_cast<P>(xGetAlignedCallTarget());
		xMOVDQU(xmm1, ptr[rdi]);
		xPTEST(xmm1, ptr128[mask]);
		xSETZ(al);
		xMOVZX(eax, al);
		xRET();
		const std::array<P, 2> kp = {oldSign, newSign};
		alignas(16) u64 v[2] = {0x8000000000000001ull, 0};
		const auto tp = benchmarkPair([&](int b) { sink = kp[b](v); });
		std::printf("BENCH10 BLTZ sign MOVMSKPS+TEST vs PTEST: %.3f vs %.3f ns/call (speedup %.3f)\n", tp[0], tp[1], tp[0] / tp[1]);
	}
	std::puts("PASS SHLX/SHRX/SARX, BLTZ sign PTEST, iFPUd underflow multishift repack");
	return 0;
}

// PEXTLW/B/H, PCGTH/W, PCPYUD with $0 operands (zero-extension, sign mask, byte shift) on SSE4 / AVX2 / AVX-512.
static int testPhase11()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	const std::array generators = {MMIGenerator::recPEXTLW, MMIGenerator::recPEXTLB, MMIGenerator::recPEXTLH,
		MMIGenerator::recPCGTH, MMIGenerator::recPCGTW, MMIGenerator::recPCPYUD};
	const char* names[] = {"PEXTLW", "PEXTLB", "PEXTLH", "PCGTH", "PCGTW", "PCPYUD"};
	std::mt19937 rng(0x11110011);
	for (size_t op = 0; op < generators.size(); op++)
		for (int zero = 0; zero < 2; zero++) // Rs==0 (PCPYUD: Rt==0)
			for (auto ids : {std::array{0, 1, 2}, std::array{0, 1, 0}, std::array{0, 1, 1}, std::array{0, 0, 2}, std::array{0, 0, 0}})
			{
				MMIGenerator::Rs_value = (op != 5 && zero) ? 0 : 1;
				MMIGenerator::Rt_value = (op == 5 && zero) ? 0 : 1;
				std::array<Kernel, 3> kernels;
				for (int backend = 0; backend < g_backends; backend++)
				{
					const auto features = avx512;
					const bool saved_avx = use_avx;
					if (backend < 2)
						avx512 = {};
					use_avx = backend != 0;
					xAlignPtr(64);
					kernels[backend] = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
					xMOVDQU(xRegisterSSE(ids[0]), ptr[rdi]);
					if (ids[1] != ids[0])
						xMOVDQU(xRegisterSSE(ids[1]), ptr[rsi]);
					MMIGenerator::EEREC_S = ids[0];
					MMIGenerator::EEREC_T = ids[1];
					MMIGenerator::EEREC_D = ids[2];
					MMIGenerator::temporary = 15;
					generators[op]();
					xMOVDQU(ptr[rdx], xRegisterSSE(ids[2]));
					xRET();
					avx512 = features;
					use_avx = saved_avx;
				}
				for (u32 i = 0; i < 100000; i++)
				{
					alignas(16) u32 a[4], b[4], actual[4];
					for (int lane = 0; lane < 4; lane++)
					{
						a[lane] = i < 16 ? ((i >> lane) & 1 ? 0x80008080u : 0x7fff7f7fu) : rng();
						b[lane] = i < 16 ? ((i >> (3 - lane)) & 1 ? 0xffff8000u : 0x00017f01u) : rng();
						if (ids[0] == ids[1])
							b[lane] = a[lane];
					}
					u8 s[16], t[16], e[16] = {};
					std::memcpy(s, a, 16);
					std::memcpy(t, b, 16);
					// A zero source register is not read by the recompiler; the oracle uses architectural $0.
					if (op != 5 && zero)
						std::memset(s, 0, 16);
					if (op == 5 && zero)
						std::memset(t, 0, 16);
					if (op <= 2)
					{
						const int w = op == 0 ? 4 : (op == 1 ? 1 : 2);
						for (int k = 0; k < 8 / w; k++)
						{
							std::memcpy(e + (2 * k) * w, t + k * w, w);
							std::memcpy(e + (2 * k + 1) * w, s + k * w, w);
						}
					}
					else if (op <= 4)
					{
						const int w = op == 3 ? 2 : 4;
						for (int k = 0; k < 16 / w; k++)
						{
							s64 x = 0, y = 0;
							if (w == 2) { s16 xs, ys; std::memcpy(&xs, s + k * 2, 2); std::memcpy(&ys, t + k * 2, 2); x = xs; y = ys; }
							else { s32 xs, ys; std::memcpy(&xs, s + k * 4, 4); std::memcpy(&ys, t + k * 4, 4); x = xs; y = ys; }
							std::memset(e + k * w, x > y ? 0xff : 0, w);
						}
					}
					else
					{
						std::memcpy(e, s + 8, 8);
						std::memcpy(e + 8, t + 8, 8);
					}
					for (int backend = 0; backend < g_backends; backend++)
					{
						kernels[backend](a, b, actual);
						if (std::memcmp(actual, e, 16))
						{
							std::printf("FAIL phase11 %s zero=%d ids=%d/%d/%d backend=%d iteration=%u\n", names[op], zero, ids[0], ids[1], ids[2], backend, i);
							return 1;
						}
					}
				}
			}
	std::puts("PASS phase11: PEXTLW/B/H, PCGTH/W, PCPYUD with $0 operands, 100000 inputs, all aliases, SSE4/AVX2/AVX512 vs scalar oracle");
	return 0;
}

static int testClipDenormal()
{
	using Kernel = void (*)(const u32*, u32*, u32*);
	alignas(16) static const u32 exponent[4] = {0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000};
	// Legacy: zero the lanes whose exponent is 0. New: VPTESTMD + zeroing VPTERNLOGD.
	xAlignPtr(64);
	const auto legacy = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]);
	xPAND(xmm1, xmm0, ptr128[exponent]);
	xPXOR(xmm2, xmm2);
	xPCMP.EQD(xmm1, xmm2);
	xPANDN(xmm1, xmm0);
	xMOVDQU(ptr[rsi], xmm1);
	xRET();
	xAlignPtr(64);
	const auto fresh = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]);
	xVPTESTMD(k1, xmm0, ptr128[exponent]);
	xVPTERNLOGD(xmm1, xmm0, xmm0, 0xcc, k1, true);
	xMOVDQU(ptr[rsi], xmm1);
	xRET();
	std::mt19937 rng(0xc11b);
	for (int i = 0; i < 200000; i++)
	{
		alignas(16) u32 in[4], a[4], b[4];
		for (u32& v : in)
		{
			v = rng();
			if (rng() & 1)
				v &= 0x807fffffu; // denormal / zero
			if (!(rng() & 7))
				v |= 0x7f800000u;
		}
		legacy(in, a, nullptr);
		fresh(in, b, nullptr);
		if (std::memcmp(a, b, 16))
		{
			std::puts("FAIL CLIP denormal zeroing");
			return 1;
		}
	}
	std::puts("PASS CLIP denormal zeroing: memory VPTESTMD + zeroing VPTERNLOGD vs PAND/PCMPEQD/PANDN, 200000 vectors");
	return 0;
}

static int testVPCMPDMemory()
{
	// VPCMPD k, xmm, m128, imm8 (rip-relative absolute and [rdi+disp8]) against the register form.
	using Kernel = void (*)(const u32*, u32*);
	alignas(16) static u32 constant[4];
	std::mt19937 rng(0xc0de);
	for (int variant = 0; variant < 3; variant++)
		for (u8 imm = 0; imm < 8; imm++)
			for (bool masked : {false, true})
			{
				const auto emit = [&](bool memory) {
					xAlignPtr(64);
					const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
					xMOVDQU(xmm0, ptr[rdi]);
					xMOVDQU(xmm1, ptr[rdi + 16]);
					xMOV(eax, 0x0b);
					xKMOVW(k3, eax);
					const xRegisterK mask = masked ? k3 : k0;
					if (!memory)
						xVPCMPD(k1, xmm0, xmm1, imm, mask);
					else if (variant == 0)
						xVPCMPD(k1, xmm0, ptr128[rdi + 16], imm, mask);
					else if (variant == 1)
						xVPCMPD(k1, xmm0, ptr128[constant], imm, mask);
					else
						xVPCMPD(k1, xmm0, ptr128[rdi + 64 + 16], imm, mask); // disp8 limit and beyond
					xKMOVW(eax, k1);
					xMOV(ptr32[rsi], eax);
					xRET();
					return kernel;
				};
				const Kernel legacy = emit(false);
				const Kernel fresh = emit(true);
				for (int i = 0; i < 20000; i++)
				{
					alignas(16) u32 in[40] = {};
					for (int k = 0; k < 8; k++)
						in[k] = (rng() & 3) ? static_cast<u32>(rng()) : 0x80000000u + (rng() & 3);
					if (rng() & 1)
						for (int k = 0; k < 4; k++)
							if (rng() & 1)
								in[4 + k] = in[k];
					std::memcpy(in + 20, in + 4, 16); // [rdi + 80]
					std::memcpy(constant, in + 4, 16);
					u32 a = 0xdead, b = 0xbeef;
					legacy(in, &a);
					fresh(in, &b);
					if (a != b)
					{
						std::printf("FAIL VPCMPD memory variant=%d imm=%u masked=%d\n", variant, imm, masked);
						return 1;
					}
				}
			}
	std::puts("PASS VPCMPD k,xmm,m128: 3 addressing forms x 8 predicates x writemask, vs register form");
	return 0;
}

static int testCSCThresholdSign()
{
	std::mt19937 rng(0xc5c512);
	alignas(64) std::array<u32, 256> pixels{};
	alignas(64) std::array<u32, 256> expected{};

	auto run = [&](u32 th0, u32 th1, bool sgn) {
		for (u32& p : pixels)
			p = rng();
		expected = pixels;
		for (u32& p : expected)
		{
			const u32 r = p & 0xff;
			const u32 g = (p >> 8) & 0xff;
			const u32 b = (p >> 16) & 0xff;
			const u32 maximum = std::max({r, g, b});
			if (maximum < th0)
				p = 0;
			else if (maximum < th1)
				p = (p & 0x00ffffffu) | 0x40000000u;
			if (sgn)
				p ^= 0x00808080u;
		}
		InterpreterAVX512::CSCThresholdSign(pixels.data(), th0, th1, sgn);
		return std::memcmp(pixels.data(), expected.data(), sizeof(pixels)) == 0;
	};

	constexpr std::array<u32, 8> edges = {0, 1, 2, 254, 255, 256, 257, 511};
	for (const u32 th0 : edges)
		for (const u32 th1 : edges)
			for (const bool sgn : {false, true})
				if (!run(th0, th1, sgn))
			{
				std::printf("FAIL CSCThresholdSign edge th0=%u th1=%u sgn=%d\n", th0, th1, sgn);
				return 1;
			}
	for (u32 i = 0; i < 20000; i++)
	{
		const u32 th0 = rng() & 0x1ff;
		const u32 th1 = rng() & 0x1ff;
		const bool sgn = (rng() & 1) != 0;
		if (!run(th0, th1, sgn))
		{
			std::printf("FAIL CSCThresholdSign random th0=%u th1=%u sgn=%d iteration=%u\n", th0, th1, sgn, i);
			return 1;
		}
	}
	std::puts("PASS CSCThresholdSign: edge modes and 20000 random macroblocks vs scalar oracle");
	return 0;
}

static int testPADSBHAndPHMADHReductions()
{
	using PADSBHKernel = void (*)(const u16*, const u16*, u16*);
	alignas(16) static const s16 sign[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
	struct AliasLayout { int d, s, t; };
	constexpr AliasLayout layouts[] = {
		{0, 1, 2}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {0, 0, 0},
	};
	std::array<PADSBHKernel, std::size(layouts)> padsbh{};
	const bool old_use_avx = x86Emitter::use_avx;
	x86Emitter::use_avx = true;
	for (size_t n = 0; n < std::size(layouts); n++)
	{
		const auto [d, s, t] = layouts[n];
		xAlignPtr(64);
		padsbh[n] = reinterpret_cast<PADSBHKernel>(xGetAlignedCallTarget());
		if (s == t)
		{
			xMOVDQU(xRegisterSSE(s), ptr[rdi]);
		}
		else
		{
			xMOVDQU(xRegisterSSE(s), ptr[rdi]);
			xMOVDQU(xRegisterSSE(t), ptr[rsi]);
		}
		if (d == s)
		{
			xPSIGN.W(xmm15, xRegisterSSE(t), ptr128[sign]);
			xPADD.W(xRegisterSSE(d), xRegisterSSE(s), xmm15);
		}
		else
		{
			xPSIGN.W(xRegisterSSE(d), xRegisterSSE(t), ptr128[sign]);
			xPADD.W(xRegisterSSE(d), xRegisterSSE(s), xRegisterSSE(d));
		}
		xMOVDQU(ptr[rdx], xRegisterSSE(d));
		xRET();
	}
	x86Emitter::use_avx = old_use_avx;

	using PHMADHKernel = void (*)(const s16*, const s16*, s32*);
	alignas(16) static const u32 odd_mask[4] = {0xffff0000u, 0xffff0000u, 0xffff0000u, 0xffff0000u};
	xAlignPtr(64);
	const auto phmadh_legacy = reinterpret_cast<PHMADHKernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]);
	xMOVDQU(xmm1, ptr[rsi]);
	xPXOR(xmm2, xmm2);
	xPBLEND.W(xmm2, xmm0, 0xaa);
	xPMADD.WD(xmm2, xmm1);
	xMOVDQU(ptr[rdx], xmm2);
	xRET();
	xAlignPtr(64);
	const auto phmadh_fresh = reinterpret_cast<PHMADHKernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]);
	xMOVDQU(xmm1, ptr[rsi]);
	xPAND(xmm2, xmm0, ptr128[odd_mask]);
	xPMADD.WD(xmm2, xmm1);
	xMOVDQU(ptr[rdx], xmm2);
	xRET();

	std::mt19937 rng(0x5bad5b);
	for (u32 i = 0; i < 200000; i++)
	{
		alignas(16) u16 a[8], b[8], actual[8], expected[8];
		for (int lane = 0; lane < 8; lane++)
		{
			a[lane] = static_cast<u16>(rng());
			b[lane] = static_cast<u16>(rng());
		}
		for (size_t n = 0; n < std::size(layouts); n++)
		{
			const u16* rhs = layouts[n].s == layouts[n].t ? a : b;
			for (int lane = 0; lane < 8; lane++)
				expected[lane] = lane < 4 ? static_cast<u16>(a[lane] - rhs[lane]) : static_cast<u16>(a[lane] + rhs[lane]);
			padsbh[n](a, rhs, actual);
			if (std::memcmp(actual, expected, sizeof(actual)))
			{
				std::printf("FAIL PADSBH reduction alias=%zu iteration=%u\n", n, i);
				return 1;
			}
		}

		alignas(16) s32 legacy[4], fresh[4];
		phmadh_legacy(reinterpret_cast<const s16*>(a), reinterpret_cast<const s16*>(b), legacy);
		phmadh_fresh(reinterpret_cast<const s16*>(a), reinterpret_cast<const s16*>(b), fresh);
		if (std::memcmp(legacy, fresh, sizeof(legacy)))
		{
			std::printf("FAIL PHMADH odd-half reduction iteration=%u\n", i);
			return 1;
		}
	}
	std::puts("PASS PADSBH 3->2 and PHMADH odd-half 3->2 reductions: 200000 vectors; PADSBH all alias classes");
	return 0;
}

static int testPMFHLSLW()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	xAlignPtr(64);
	const auto kernel = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdi]); // LO
	xMOVDQU(xmm1, ptr[rsi]); // HI
	emitPMFHLSLWAVX512(xmm1, xmm0, xmm1, xmm1); // production: Rd serves as the temp (Rd == HI worst case)
	xMOVDQU(ptr[rdx], xmm1);
	xRET();
	std::mt19937_64 rng(0x514a5);
	const u32 edges[] = {0, 1, 0x7fffffffu, 0x80000000u, 0xffffffffu, 0x80000001u};
	for (u32 i = 0; i < 200000; i++)
	{
		alignas(16) u32 lo[4], hi[4], actual[4];
		for (int k = 0; k < 4; k++)
		{
			lo[k] = i < 36 * 36 ? edges[(i + k) % 6] : static_cast<u32>(rng());
			hi[k] = i < 36 * 36 ? edges[(i / 6 + k) % 6] : static_cast<u32>(rng());
			if (i >= 36 * 36 && (i & 1) && k != 1 && k != 3)
				hi[k] = (rng() & 1) ? 0 : 0xffffffffu; // bias towards in-range values
		}
		u64 expected[2];
		for (int half = 0; half < 2; half++)
		{
			const s64 t = static_cast<s64>((static_cast<u64>(hi[half * 2]) << 32) | lo[half * 2]);
			if (t >= 0x7fffffffLL)
				expected[half] = 0x7fffffffULL;
			else if (t <= -0x80000000LL)
				expected[half] = 0xffffffff80000000ULL;
			else
				expected[half] = static_cast<u64>(static_cast<s64>(static_cast<s32>(lo[half * 2])));
		}
		kernel(lo, hi, actual);
		if (std::memcmp(actual, expected, 16))
		{
			std::printf("FAIL PMFHL.SLW iteration=%u\n", i);
			return 1;
		}
	}
	std::puts("PASS PMFHL.SLW AVX512 vs interpreter semantics, 200000 inputs");
	return 0;
}

// PPACW/H/B with Rs != 0: VINSERTI128 + one narrowing move, every alias layout.
static int testPPACGeneral()
{
	using Kernel = void (*)(const u8*, const u8*, u8*);
	std::mt19937 rng(0x99ac);
	for (int width = 0; width < 3; width++)
		for (auto ids : {std::array{0, 1, 2}, std::array{0, 1, 0}, std::array{0, 1, 1}, std::array{0, 0, 2}, std::array{0, 0, 0}})
		{
			const xRegisterSSE s(ids[0]), t(ids[1]), d(ids[2]);
			auto fn = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
			xMOVDQU(s, ptr[rdi]);
			if (ids[1] != ids[0])
				xMOVDQU(t, ptr[rsi]);
			emitPPACGeneralAVX512(d, s, t, width);
			xMOVDQU(ptr[rdx], d);
			xRET();
			const int w = 4 >> width; // 4, 2, 1 bytes kept per 2*w element
			for (u32 i = 0; i < 100000; i++)
			{
				alignas(16) u8 a[16], b[16], out[16] = {}, expected[16];
				for (int k = 0; k < 16; k++)
				{
					a[k] = rng();
					b[k] = ids[0] == ids[1] ? a[k] : static_cast<u8>(rng());
				}
				// Result: even elements (w bytes each, stride 2w) of Rt then of Rs.
				for (int k = 0; k < 8 / w; k++)
				{
					std::memcpy(expected + k * w, b + k * 2 * w, w);
					std::memcpy(expected + 8 + k * w, a + k * 2 * w, w);
				}
				fn(a, b, out);
				if (std::memcmp(out, expected, 16))
				{
					std::printf("FAIL PPAC general width=%d ids=%d/%d/%d\n", width, ids[0], ids[1], ids[2]);
					return 1;
				}
			}
		}
	std::puts("PASS PPACW/H/B general form: VINSERTI128 + narrow, 100000 inputs, all aliases");
	return 0;
}

static int testMMIJit()
{
	using Kernel = void (*)(const u32*, const u32*, u32*);
	std::mt19937 rng(0x5125900);
	// Distinct registers, Rd=Rs, Rd=Rt, Rs=Rt, and all equal.
	for (auto ids : {std::array{0, 1, 2}, std::array{0, 1, 0}, std::array{0, 1, 1},
			 std::array{0, 0, 2}, std::array{0, 0, 0}})
	{
		for (bool plzcw : {false, true})
		{
			const xRegisterSSE src(ids[0]), operand(ids[1]), dst(ids[2]);
			auto fn = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
			xMOVDQU(src, ptr[rdi]);
			if (ids[1] != ids[0])
				xMOVDQU(operand, ptr[rsi]);
			if (ids[2] != ids[0] && ids[2] != ids[1])
				xMOVDQU(dst, ptr[rdx]);
			if (plzcw)
				emitPLZCWAVX512(dst, src, xmm14, xmm15);
			else
				emitPNORAVX512(dst, src, operand);
			xMOVDQU(ptr[rdx], dst);
			xRET();
			for (u32 i = 0; i < 100000; i++)
			{
				alignas(16) u32 a[4], b[4], out[4], expected[4];
				for (int lane = 0; lane < 4; lane++)
				{
					a[lane] = rng();
					b[lane] = rng();
					out[lane] = rng();
				}
				if (i < 32)
					a[0] = 1u << i;
				if (i < 2)
					a[1] = i ? 0xffffffffu : 0;
				const u32* old = ids[2] == ids[0] ? a : ids[2] == ids[1] ? b :
				                                                           out;
				std::memcpy(expected, old, 16);
				for (int lane = 0; lane < (plzcw ? 2 : 4); lane++)
					expected[lane] = plzcw ? std::countl_zero(a[lane] ^ (static_cast<s32>(a[lane]) >> 31)) - 1 :
					                         ~(a[lane] | (ids[0] == ids[1] ? a[lane] : b[lane]));
				fn(a, b, out);
				if (std::memcmp(out, expected, 16))
				{
					std::printf("FAIL JIT MMI plzcw=%d ids=%d/%d/%d\n", plzcw, ids[0], ids[1], ids[2]);
					return 1;
				}
			}
		}
	}
	auto select = reinterpret_cast<Kernel>(xGetAlignedCallTarget());
	xMOVDQU(xmm0, ptr[rdx]);
	xMOVDQU(xmm1, ptr[rdi]);
	xMOVDQU(xmm2, ptr[rsi]);
	emitMMIBitSelect(xmm0, xmm1, xmm2);
	xMOVDQU(ptr[rdx], xmm0);
	xRET();
	for (u32 i = 0; i < 100000; i++)
	{
		alignas(16) u32 mask[4], replacement[4], out[4], expected[4];
		for (int lane = 0; lane < 4; lane++)
		{
			mask[lane] = i < 2 ? (i ? 0xffffffffu : 0) : rng();
			replacement[lane] = rng();
			out[lane] = rng();
			expected[lane] = (out[lane] & mask[lane]) | (replacement[lane] & ~mask[lane]);
		}
		select(mask, replacement, out);
		if (std::memcmp(out, expected, 16))
		{
			std::puts("FAIL JIT MMI bit select");
			return 1;
		}
	}
	std::puts("PASS JIT PLZCW/PNOR/bit select: 100000 vectors, register aliases, upper-half preservation");
	return 0;
}

using Scalar = u64 (*)(u32, u32, u32, u32, u32);
using Packed = u32 (*)(const u32*, const u32*, const u32*, void*, u32, u32);
static void saveABI()
{
	for (int id : {3, 5, 12, 13, 14, 15})
		xPUSH(xRegister64(id));
	xSUB(rsp, 8);
}
static void restoreABI()
{
	xADD(rsp, 8);
	for (int id : {15, 14, 13, 12, 5, 3})
		xPOP(xRegister64(id));
	xRET();
}
static Scalar scalarWrapper(const void* entry, u32* productStatus = nullptr)
{
	auto fn = reinterpret_cast<Scalar>(xGetAlignedCallTarget());
	saveABI();
	xMOV(r9d, r8d);
	xMOV(r8d, ecx);
	xMOV(ecx, edx);
	xMOV(edx, esi);
	xMOV(eax, edi);
	xCALL(entry);
	if (productStatus)
	{
		xMOV64(r11, reinterpret_cast<uptr>(productStatus));
		xMOV(ptr32[r11], ecx);
	}
	xSHL(rdx, 32);
	xOR(rax, rdx);
	restoreABI();
	return fn;
}
static Packed packedWrapper(const void* entry, bool booth)
{
	auto fn = reinterpret_cast<Packed>(xGetAlignedCallTarget());
	saveABI();
	xMOV(r10d, r8d);
	xMOV(r8d, r9d);
	xMOV(r9, rcx);
	xMOV(rcx, rdx);
	xMOV(rdx, rsi);
	xMOV(rax, rdi);
	xMOV64(r11, reinterpret_cast<uptr>(s_vu_soft_lane_mask));
	xMOVZX(r11d, ptr8[xAddressVoid(r11, r10, 1)]);
	if (booth)
	{
		xMOV(rcx, r9);
		xMOV(r10d, r11d);
	}
	xCALL(entry);
	restoreABI();
	return fn;
}
struct Backend
{
	microVU vu;
	std::array<Scalar, 12> scalar;
	Scalar integrated;
	Packed booth;
	std::array<Packed, 2> madd;
	size_t bytes;
};
static u32 integratedStatus[2];
static Backend generate(bool avx512Enabled)
{
	avx512 = {};
	if (avx512Enabled)
		avx512 = {true, true, true, true, true, true, true, true, true, true, true, false};
	use_avx = true;
	Backend backend;
	auto& vu = backend.vu;
	vu.softBoothCache = std::make_unique<microVUSoftBoothCacheEntry[]>(mVUsoftBoothCacheSize);
	vu.softDivCache = std::make_unique<microVUSoftLowerCacheEntry[]>(mVUsoftLowerCacheSize);
	vu.softSqrtCache = std::make_unique<microVUSoftUnaryCacheEntry[]>(mVUsoftLowerCacheSize);
	vu.softRsqrtCache = std::make_unique<microVUSoftLowerCacheSet[]>(mVUsoftLowerCacheSize);
	u8* start = xGetPtr();
	mVUGenerateSoftMulExactKernel(vu);
	mVUGenerateSoftAddExactLaneKernel(vu);
	mVUGenerateSoftMaddIntegratedLaneKernel(vu);
	mVUGenerateSoftMulExactVectorKernel(vu);
	mVUGenerateSoftMulBoothPackedKernel(vu);
	mVUGenerateSoftMaddPackedKernels(vu);
	mVUGenerateSoftMaddExactVectorKernels(vu);
	mVUGenerateLowerSrtReciprocalSoftExactKernel(vu);
	const auto tail = mVUGenerateLowerDivSoftExactKernel(vu);
	mVUGenerateLowerSqrtSoftExactKernel(vu);
	mVUGenerateLowerRsqrtSoftExactKernel(vu);
	mVUGenerateLowerDivSoftCapTail(tail);
	GenerateSoftFloatKernels();
	std::array<const void*, 12> entries = {vu.softAddExactLane, vu.softMulExact, vu.softDivExact, vu.softSqrtExact,
		vu.softRsqrtExact, s_fpuSoftAddSubExact[0], s_fpuSoftAddSubExact[1], s_fpuSoftMulExact,
		s_fpuSoftDivExact, s_fpuSoftDivCapExact, s_fpuSoftSqrtExact, s_fpuSoftRsqrtExact};
	for (size_t i = 0; i < entries.size(); i++)
		backend.scalar[i] = scalarWrapper(entries[i]);
	backend.integrated = scalarWrapper(vu.softMaddIntegratedLane, &integratedStatus[avx512Enabled]);
	backend.booth = packedWrapper(vu.softMulBoothPacked, true);
	for (int i = 0; i < 2; i++)
		backend.madd[i] = packedWrapper(vu.softMaddPacked[i], false);
	backend.bytes = xGetPtr() - start;
	return backend;
}
static const char* names[] = {"VU ADD", "VU MUL", "VU DIV", "VU SQRT", "VU RSQRT", "EE ADD", "EE SUB", "EE MUL", "EE DIV", "EE DIV cap", "EE SQRT", "EE RSQRT"};
static u64 arithmeticOracle(size_t op, u32 a, u32 b)
{
	const PS2Float result = [&]() {
		switch (op)
		{
			case 1:
			case 7:
				return PS2Float(a).Mul(PS2Float(b));
			case 5:
				return PS2Float(a).Add(PS2Float(b));
			case 6:
				return PS2Float(a).Sub(PS2Float(b));
			case 8:
			case 9:
				return PS2Float(a).Div(PS2Float(b));
			case 10:
				return PS2Float(a).Sqrt();
			default:
				std::abort();
		}
	}();
	// Convert the interpreter's flags to the internal generated-kernel ABI.
	const u64 flags = (result.HasOverflow() ? (op == 1 ? 2 : 1) : 0) | (result.HasUnderflow() ? (op == 1 ? 1 : 2) : 0) |
	                  (result.HasDivideByZero() ? 4 : 0) | (result.HasInvalid() ? 8 : 0);
	return result.raw | (flags << 32);
}
extern int TestInterpreterLeaves();
extern int TestAVX2Leaves();
extern int TestPhase2Allocator(const void* exact_helper);
extern int TestUpperSoftInline();
extern int TestFlagClassification();
int main()
{
	__builtin_cpu_init();
	if (std::getenv("AVX512_VALIDATION_AVX2_ONLY"))
	{
		void* avx2_code = mmap(nullptr, 4 * 1024 * 1024, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
		if (avx2_code == MAP_FAILED)
			return 1;
		xSetPtr(static_cast<u8*>(avx2_code));
		g_backends = 2;
		if (testProductionMMIJit() || testHalfwordMultiply() || testPhase11() || testPhase15() || testCodeContentCheck() || TestAVX2Leaves())
			return 1;
		std::puts("PASS AVX2-only subset");
		return 0;
	}
	if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512vl") ||
		!__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("avx512bw") ||
		!__builtin_cpu_supports("avx512cd") || !__builtin_cpu_supports("avx512vbmi") ||
		!__builtin_cpu_supports("avx512vbmi2") || !__builtin_cpu_supports("avx512vnni") ||
		!__builtin_cpu_supports("avx512bitalg") || !__builtin_cpu_supports("avx512vpopcntdq") ||
		!__builtin_cpu_supports("vpclmulqdq"))
	{
		std::puts("SKIP: AVX-512 host required");
		return 77;
	}
	void* code = mmap(nullptr, 4 * 1024 * 1024, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
	if (code == MAP_FAILED)
		return 1;
	xSetPtr(static_cast<u8*>(code));
	MicroVUSoftFloatTables::InitializeCorrectionTables();
	auto baseline = generate(false);
	auto extended = generate(true);
	FPControlRegister::SetCurrent(EmuConfig.Cpu.VU0FPCR);
	std::mt19937 rng(0x512);
	const u32 edge[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x00800001, 0x3f800000,
		0x3fffffff, 0x40000000, 0x7f7fffff, 0x7f800000, 0x7fffffff, 0xff800000, 0xffffffff};
	for (size_t op = 0; op < baseline.scalar.size(); op++)
	{
		for (unsigned i = 0; i < 30000; i++)
		{
			u32 a = i < std::size(edge) * std::size(edge) ? edge[i % std::size(edge)] : rng();
			u32 b = i < std::size(edge) * std::size(edge) ? edge[i / std::size(edge)] : rng();
			for (int repeat = 0; repeat < 2; repeat++)
			{
				u64 expected = baseline.scalar[op](a, b, 0, 0, 0);
				u64 actual = extended.scalar[op](a, b, 0, 0, 0);
				if (op == 1 || (op >= 5 && op <= 10))
				{
					const u64 oracle = arithmeticOracle(op, a, b);
					if (actual != oracle || expected != oracle)
					{
						std::printf("FAIL PS2Float oracle %s %08x %08x: oracle=%016llx AVX2=%016llx AVX512=%016llx\n",
							names[op], a, b, (unsigned long long)oracle, (unsigned long long)expected, (unsigned long long)actual);
						return 1;
					}
				}
				if (expected != actual)
				{
					std::printf("FAIL %s %08x %08x: %016llx != %016llx\n", names[op], a, b, (unsigned long long)expected, (unsigned long long)actual);
					return 1;
				}
			}
		}
		std::printf("PASS %s: 30000 inputs, miss/hit%s\n", names[op], op == 1 || (op >= 5 && op <= 10) ? ", independent PS2Float oracle (bits and flags)" : ", AVX2 differential");
		std::fflush(stdout);
	}
	for (unsigned i = 0; i < 100000; i++)
	{
		alignas(16) u32 a[4], b[4], c[4], x[4], y[4];
		for (int lane = 0; lane < 4; lane++)
		{
			a[lane] = i < 1000 ? edge[(i + lane) % std::size(edge)] : rng();
			b[lane] = rng();
			if ((i & 3) == 1)
				b[lane] &= ~0xffffu; // operand without low-half bits: no Booth correction
			c[lane] = rng();
		}
		const u32 mask = i & 15;
		for (int repeat = 0; repeat < 2; repeat++)
		{
			baseline.booth(a, b, c, x, mask, 0);
			extended.booth(a, b, c, y, mask, 0);
			if (std::memcmp(x, y, sizeof(x)))
			{
				std::printf("FAIL Booth %u\n", i);
				return 1;
			}
			for (int sub = 0; sub < 2; sub++)
			{
				alignas(16) VuSoftFmacJitResult rx{}, ry{};
				u32 sx = baseline.madd[sub](a, b, c, &rx, mask, 0);
				u32 sy = extended.madd[sub](a, b, c, &ry, mask, 0);
				if (sx != sy || (sx && std::memcmp(&rx, &ry, sizeof(rx))))
				{
					std::printf("FAIL MADD %u mask=%u sub=%d success=%u/%u\n", i, mask, sub, sx, sy);
					return 1;
				}
			}
		}
	}
	std::puts("PASS Booth/MADD/MSUB: 100000 vectors, all masks, miss/hit and fallback");
	{
		microVU direct_vu{};
		mVUGenerateSoftMulBoothDirectKernel(direct_vu);
		const Packed direct_booth = packedWrapper(direct_vu.softMulBoothPacked, true);
		// Exhaust every Booth recoding pattern for each source class, including
		// the first-one table and mantissas close to the bit-15 borrow boundary.
		alignas(16) const u32 a[4] = {0x3f800000, 0x3f800001, 0x3f807fff, 0x3fffffff};
		alignas(16) const u32 c[4] = {};
		for (u32 low = 0; low <= 0xffff; low++)
		{
			alignas(16) const u32 b[4] = {0x3fff0000 | low, 0x3f800000 | low, 0x3fc00000 | low, 0x3fff0000 | low};
			alignas(16) u32 expected[4], actual[4];
			for (const u32 mask : {15u, low & 15})
			{
				baseline.booth(a, b, c, expected, mask, 0);
				direct_booth(a, b, c, actual, mask, 0);
				if (std::memcmp(expected, actual, sizeof(expected)))
				{
					std::printf("FAIL direct Booth low=%04x mask=%x\n", low, mask);
					return 1;
				}
			}
		}
		std::puts("PASS direct Booth: 65536 low halves, four mantissa classes, full and partial masks");
		// Random source and operand mantissas in every lane (one lane in eight takes the
		// first-one table path), random lane masks.
		std::mt19937 booth_rng(0x42003118);
		constexpr u32 booth_random_vectors = 4000000;
		for (u32 i = 0; i < booth_random_vectors; i++)
		{
			alignas(16) u32 ra[4], rb[4], expected[4], actual[4];
			for (int lane = 0; lane < 4; lane++)
			{
				ra[lane] = booth_rng();
				rb[lane] = booth_rng();
				if ((booth_rng() & 7) == 0)
					ra[lane] &= ~0x7fffffu;
			}
			const u32 mask = booth_rng() & 15;
			baseline.booth(ra, rb, c, expected, mask, 0);
			direct_booth(ra, rb, c, actual, mask, 0);
			if (std::memcmp(expected, actual, sizeof(expected)))
			{
				std::printf("FAIL direct Booth random %u a=%08x b=%08x mask=%x\n", i, ra[0], rb[0], mask);
				return 1;
			}
		}
		std::printf("PASS direct Booth: %u random source/operand vectors, random masks\n", booth_random_vectors);
	}
	// EE FPU MUL inline fast path (fpuEmitSoftMulFast) with the kernel as its slow path, against
	// PS2Float (bits and O/U flags) and the kernel alone. Exponents are biased toward the fast-path
	// boundaries (product exponent 0..255 and beyond) and mantissas toward powers of two and the
	// Booth-visibility threshold.
	{
		using EeMul = u64 (*)(u32, u32);
		const auto eeMulInline = reinterpret_cast<EeMul>(xGetAlignedCallTarget());
		saveABI();
		xMOV(eax, edi);
		xMOV(edx, esi);
		fpuEmitSoftMulFast([] { xCALL(s_fpuSoftMulExact); });
		xSHL(rdx, 32);
		xOR(rax, rdx);
		restoreABI();
		std::mt19937 erng(0x45454d55);
		u64 checked = 0;
		for (unsigned i = 0; i < 3000000; i++)
		{
			u32 ea = erng() & 0xff, eb;
			switch (erng() & 3)
			{
				case 0: eb = erng() & 0xff; break;
				case 1: eb = (127 + 253 - ea + (erng() % 5) - 2) & 0xff; break; // product exponent near 253/254
				case 2: eb = (127 + 1 - ea + (erng() % 5) - 2) & 0xff; break; // product exponent near 0/1
				default: eb = 120 + (erng() % 16); break;
			}
			u32 ma = erng() & 0x7fffff, mb = erng() & 0x7fffff;
			if ((erng() & 7) == 0)
				mb = 0;
			else if ((erng() & 3) == 0)
				mb &= 0x7f0000 | (erng() & 1); // short Ft constants; the odd bit keeps a Booth term
			if ((erng() & 7) == 0)
				ma = 0;
			else if ((erng() & 3) == 0)
				ma &= ~0u << (erng() % 23); // short Fs: small low product bits
			const u32 a = ((erng() & 1) << 31) | (ea << 23) | ma;
			const u32 b = ((erng() & 1) << 31) | (eb << 23) | mb;
			const u64 got = eeMulInline(a, b);
			const u64 oracle = arithmeticOracle(7, a, b);
			const u64 kernel = extended.scalar[7](a, b, 0, 0, 0);
			checked++;
			if (got != oracle || got != kernel)
			{
				std::printf("FAIL EE MUL inline %08x * %08x: inline=%016llx oracle=%016llx kernel=%016llx\n", a, b,
					(unsigned long long)got, (unsigned long long)oracle, (unsigned long long)kernel);
				return 1;
			}
		}
		std::printf("PASS EE MUL inline fast path: %llu inputs vs PS2Float and the kernel (bits and flags)\n",
			(unsigned long long)checked);
	}

	// Branchless FCR31.C update (ADD-FPU-02): the emitted sequence against a scalar model, every
	// condition, with random other FCR31 bits.
	{
		static u32 s_fcr31;
		using CmpFn = u32 (*)(u32, u32, u32);
		const JccComparisonType conds[] = {Jcc_Equal, Jcc_Less, Jcc_LessOrEqual};
		CmpFn fns[3];
		for (int ci = 0; ci < 3; ci++)
		{
			fns[ci] = reinterpret_cast<CmpFn>(xGetAlignedCallTarget());
			saveABI();
			xMOV(eax, edi);
			xMOV(ecx, esi);
			xMOV(ptr32[&s_fcr31], edx);
			xCMP(eax, ecx);
			xImpl_Set{conds[ci]}(cl);
			xMOVZX(ecx, cl);
			xSHL(ecx, 23);
			xMOV(eax, ptr32[&s_fcr31]);
			xAND(eax, ~0x00800000u);
			xOR(eax, ecx);
			xMOV(ptr32[&s_fcr31], eax);
			restoreABI();
			xMOV(eax, ptr32[&s_fcr31]);
			xRET();
		}
		std::mt19937 crng(0xfc31);
		u64 cmp_checked = 0;
		for (unsigned i = 0; i < 2000000; i++)
		{
			u32 a = crng(), b = (crng() & 3) == 0 ? a : crng();
			const u32 fcr = crng();
			const s32 sa = static_cast<s32>(a), sb = static_cast<s32>(b);
			const bool truth[3] = {a == b, sa < sb, sa <= sb};
			for (int ci = 0; ci < 3; ci++)
			{
				const u32 want = (fcr & ~0x00800000u) | (truth[ci] ? 0x00800000u : 0);
				const u32 got = fns[ci](a, b, fcr);
				cmp_checked++;
				if (got != want)
				{
					std::printf("FAIL FCR31 compare cond=%d a=%08x b=%08x fcr=%08x got=%08x want=%08x\n", ci, a, b, fcr, got, want);
					return 1;
				}
			}
		}
		std::printf("PASS branchless FCR31.C update: %llu cases (EQ/LT/LE), other FCR31 bits preserved\n",
			(unsigned long long)cmp_checked);
	}

	// The VU SRT reciprocal kernel (DIV with Fs = VF0.w, ERCPR, ERSQRT's second step) for every
	// divisor mantissa at several exponents, against PS2Float 1.0 / b.
	{
		const Scalar rcp[2] = {scalarWrapper(baseline.vu.softSrtReciprocalExact), scalarWrapper(extended.vu.softSrtReciprocalExact)};
		for (u32 b : {0u, 0x007fffffu, 0x80000000u, 0x807fffffu})
		{
			const u64 expected = (0x20ull << 32) | (b | 0x7fffffffu);
			for (const Scalar& fn : rcp)
			{
				if (fn(b, 0, 0, 0, 0) != expected)
				{
					std::printf("FAIL VU SRT reciprocal signed zero divisor %08x\n", b);
					return 1;
				}
			}
		}
		u64 checked = 0;
		for (u32 e : {127u, 1u, 2u, 126u, 200u, 252u, 253u, 254u, 255u})
		{
			for (u32 m = 0; m < 0x800000; m++)
			{
				if (e != 127 && (m & 0x3ff) != 0x2a5 && m > 4)
					continue;
				const u32 b = ((m & 1) << 31) | (e << 23) | m;
				const u32 expected = static_cast<u32>(arithmeticOracle(8, 0x3f800000, b));
				for (const Scalar& fn : rcp)
					for (int pass = 0; pass < 2; pass++)
					{
						const u64 got = fn(b, 0, 0, 0, 0);
						checked++;
						if (static_cast<u32>(got) != expected || (got >> 32) != 0)
						{
							std::printf("FAIL VU SRT reciprocal %08x pass %d: got=%016llx expected=%08x\n", b, pass,
								(unsigned long long)got, expected);
							return 1;
						}
					}
			}
		}
		std::printf("PASS VU SRT reciprocal kernel: %llu calls (AVX2, AVX-512) vs PS2Float 1/b, all mantissas\n",
			(unsigned long long)checked);
		// Per-call cost with random divisors and with a smaller working set of 1024 values.
		std::mt19937 brng(0x72637031);
		std::vector<u32> miss(1 << 21), hit(1 << 21);
		for (u32& v : miss)
			v = (127u << 23) | (brng() & 0x7fffff);
		for (size_t i = 0; i < hit.size(); i++)
			hit[i] = (127u << 23) | ((static_cast<u32>(i & 1023) * 2654435761u) & 0x7fffff);
		for (const auto* stream : {&miss, &hit})
		{
			u64 sink = 0;
			for (u32 v : *stream)
				sink += rcp[1](v, 0, 0, 0, 0);
			const auto start = std::chrono::steady_clock::now();
			for (int r = 0; r < 4; r++)
				for (u32 v : *stream)
					sink += rcp[1](v ^ static_cast<u32>(r == 99), 0, 0, 0, 0);
			const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() /
				(4.0 * stream->size());
			std::printf("BENCH VU SRT reciprocal %s stream: %.2f ns/call (sink %llx)\n", stream == &miss ? "random" : "1024-value",
				ns, (unsigned long long)(sink & 0xf));
		}
	}

	// Closed forms the EE SQRT/DIV kernels use (the same ones as the VU kernels), exhaustively against
	// PS2Float: SQRT of every mantissa for both exponent parities is floor(sqrt) plus the sqrt
	// correction bit when the radicand lies above the midpoint q(q+1); 1.0 / b for every divisor
	// mantissa is the truncated 2^47 / mb plus the reciprocal correction bit.
	{
		const auto bit = [](const std::uint64_t* table, u32 i) { return static_cast<u32>((table[i >> 6] >> (i & 63)) & 1); };
		u64 checked = 0;
		for (u32 e : {127u, 128u, 1u, 2u, 253u, 254u})
		{
			for (u32 m = 0; m < 0x800000; m++)
			{
				if (e != 127 && e != 128 && (m & 0xfff) != 0x5a5)
					continue; // the other exponents only sample: the mantissa math is exponent-free
				const u32 x = (e << 23) | m;
				const u64 radicand = static_cast<u64>(m | 0x800000) << ((e & 1) ? 23 : 24);
				u64 s = static_cast<u64>(std::sqrt(static_cast<double>(radicand)));
				while (s * s > radicand)
					s--;
				while ((s + 1) * (s + 1) <= radicand)
					s++;
				u32 model = (((e + 127) >> 1) << 23) | (static_cast<u32>(s) & 0x7fffff);
				if (m != 0 && radicand > s * (s + 1))
					model += bit(MicroVUSoftFloatTables::sqrt_correction_lookup, (x ^ 0x800000) & 0xffffff);
				const u32 oracle = static_cast<u32>(arithmeticOracle(10, x, 0));
				// The production kernels (both scratch variants), sign bit set every other input.
				const u32 sx = x | ((m & 1) << 31);
				const u64 kernel_oracle = arithmeticOracle(10, sx, 0);
				const u64 kb = baseline.scalar[10](sx, 0, 0, 0, 0), ke = extended.scalar[10](sx, 0, 0, 0, 0);
				checked++;
				if (kb != kernel_oracle || ke != kernel_oracle)
				{
					std::printf("FAIL EE SQRT kernel %08x: AVX2=%016llx AVX512=%016llx oracle=%016llx\n", sx,
						(unsigned long long)kb, (unsigned long long)ke, (unsigned long long)kernel_oracle);
					return 1;
				}
				if (model != oracle)
				{
					std::printf("FAIL EE SQRT closed form %08x: model=%08x oracle=%08x\n", x, model, oracle);
					return 1;
				}
			}
		}
		for (u32 e : {127u, 1u, 126u, 200u, 252u, 253u})
		{
			for (u32 m = 0; m < 0x800000; m++)
			{
				if (e != 127 && (m & 0xfff) != 0x3c3)
					continue;
				const u32 b = (e << 23) | m;
				u32 q = static_cast<u32>((u64{1} << 47) / (m | 0x800000)) + bit(MicroVUSoftFloatTables::reciprocal_correction_lookup, m);
				s32 exp = 253 - static_cast<s32>(e);
				if (q >= (1u << 24))
				{
					q >>= 1;
					exp++;
				}
				const u64 model = exp < 1 ? (u64{2} << 32) : ((static_cast<u32>(exp) << 23) | (q & 0x7fffff));
				const u64 oracle = arithmeticOracle(8, 0x3f800000, b);
				// The production DIV and DIV cap kernels with +/-1.0 dividends and both divisor signs.
				const u32 fs = 0x3f800000 | ((m & 1) << 31), ft = b | ((m & 2) << 30);
				const u64 kernel_oracle = arithmeticOracle(8, fs, ft);
				for (size_t op : {size_t{8}, size_t{9}})
				{
					const u64 kb = baseline.scalar[op](fs, ft, 0, 0, 0), ke = extended.scalar[op](fs, ft, 0, 0, 0);
					if (kb != kernel_oracle || ke != kernel_oracle)
					{
						std::printf("FAIL %s kernel %08x / %08x: AVX2=%016llx AVX512=%016llx oracle=%016llx\n", names[op], fs, ft,
							(unsigned long long)kb, (unsigned long long)ke, (unsigned long long)kernel_oracle);
						return 1;
					}
				}
				checked++;
				if (model != oracle)
				{
					std::printf("FAIL EE 1/x closed form %08x: model=%016llx oracle=%016llx\n", b,
						(unsigned long long)model, (unsigned long long)oracle);
					return 1;
				}
			}
		}
		std::printf("PASS EE SQRT and 1/x closed forms and kernels (AVX2, AVX-512; DIV and DIV cap): %llu inputs vs PS2Float (all mantissas)\n", (unsigned long long)checked);
	}

	// microVU flag instance reordering at block links: every one of the 256 index maps, against
	// dst[i] = src[b[i]], with the GPR path (<= 2 distinct sources) and the SHUFPS fallback.
	{
		alignas(16) static u32 flags[4];
		using Fn = void (*)();
		std::mt19937 frng(0x666c6167);
		for (int map = 0; map < 256; map++)
		{
			const int b[4] = {map & 3, (map >> 2) & 3, (map >> 4) & 3, (map >> 6) & 3};
			const auto fn = reinterpret_cast<Fn>(xGetAlignedCallTarget());
			saveABI();
			mVUpermuteFlagInstances(flags, b, xmm5);
			restoreABI();
			for (int trial = 0; trial < 4; trial++)
			{
				u32 before[4];
				for (u32& v : flags)
					v = frng();
				std::memcpy(before, flags, sizeof(before));
				fn();
				for (int i = 0; i < 4; i++)
				{
					if (flags[i] != before[b[i]])
					{
						std::printf("FAIL mVU flag instance permutation %02x lane %d\n", map, i);
						return 1;
					}
				}
			}
		}
		std::puts("PASS mVU flag instance permutation: all 256 maps");
	}

	// EE FPU ADD/SUB and MADD/MSUB add-stage inline fast path (fpuEmitSoftAddFast, VADDSS {rz-sae})
	// with the kernel as its slow path, against the kernel alone and, for ADD/SUB and flag-free MADD,
	// PS2Float Add/Sub. Exponent gaps around the 24/25 cutoff, exponents 0/1/253/254/255, short
	// mantissas and near-cancellation are biased in. MXCSR keeps FTZ/DAZ on as in the EE recompiler.
	if (x86Emitter::avx512.HasCore())
	{
		using EeAdd = u64 (*)(u32, u32, u32, u32);
		const auto emitWrapper = [](int variant, bool inline_path) {
			// variant: 0 ADD, 1 SUB, 2 MADD, 3 MSUB. args: a, b, product flags, ACC overflow.
			const auto fn = reinterpret_cast<EeAdd>(xGetAlignedCallTarget());
			saveABI();
			xMOV(r8d, edx);
			xMOV(r9d, ecx);
			xMOV(ecx, r8d);
			xMOV(eax, edi);
			xMOV(edx, esi);
			if (!inline_path)
				xCALL(variant < 2 ? s_fpuSoftAddSubExact[variant] : s_fpuSoftMaddExact[variant - 2]);
			else if (variant == 0)
				fpuEmitSoftAddFast<false, false>([] { xCALL(s_fpuSoftAddSubExact[0]); });
			else if (variant == 1)
				fpuEmitSoftAddFast<true, false>([] { xCALL(s_fpuSoftAddSubExact[1]); });
			else if (variant == 2)
				fpuEmitSoftAddFast<false, true>([] { xCALL(s_fpuSoftMaddExact[0]); });
			else
				fpuEmitSoftAddFast<true, true>([] { xCALL(s_fpuSoftMaddExact[1]); });
			xSHL(rdx, 32);
			xOR(rax, rdx);
			restoreABI();
			return fn;
		};
		EeAdd inline_fn[4], kernel_fn[4];
		for (int v = 0; v < 4; v++)
		{
			inline_fn[v] = emitWrapper(v, true);
			kernel_fn[v] = emitWrapper(v, false);
		}
		const u32 saved_mxcsr = _mm_getcsr();
		_mm_setcsr((saved_mxcsr & ~0x6000u) | 0x8040u); // FTZ, DAZ, round to nearest
		std::mt19937 arng(0x41444446);
		u64 checked = 0, fast_eligible = 0;
		for (unsigned i = 0; i < 4000000; i++)
		{
			const int v = i & 3;
			u32 ea = arng() & 0xff;
			if ((arng() & 3) == 0)
			{
				static constexpr u32 edges[] = {0, 1, 2, 252, 253, 254, 255};
				ea = edges[arng() % std::size(edges)];
			}
			u32 eb;
			switch (arng() & 3)
			{
				case 0: eb = arng() & 0xff; break;
				case 1: eb = (ea + (arng() % 53) - 26) & 0xff; break; // gaps -26..26
				default: eb = (ea + (arng() % 5) - 2) & 0xff; break; // cancellation range
			}
			u32 ma = arng() & 0x7fffff, mb = arng() & 0x7fffff;
			if ((arng() & 7) == 0)
				ma &= ~0u << (arng() % 23);
			if ((arng() & 7) == 0)
				mb &= ~0u << (arng() % 23);
			if ((arng() & 7) == 0)
				mb = (ma + (arng() % 7) - 3) & 0x7fffff; // near-equal magnitudes
			const u32 a = ((arng() & 1) << 31) | (ea << 23) | ma;
			const u32 b = ((arng() & 1) << 31) | (eb << 23) | mb;
			// MADD product flags: 0, overflow, underflow; ACC overflow 0/1.
			const u32 pflags = v < 2 ? 0 : ((arng() & 3) == 0 ? 1 + (arng() & 1) : 0);
			const u32 accflag = v < 2 ? 0 : ((arng() & 7) == 0);
			const u64 got = inline_fn[v](a, b, pflags, accflag);
			const u64 kernel = kernel_fn[v](a, b, pflags, accflag);
			const bool oracle_applies = v < 2 || (!(pflags & 1) && !accflag);
			const u64 oracle = oracle_applies ? arithmeticOracle(5 + (v & 1), a, b) : kernel;
			checked++;
			fast_eligible += ea - 1 < 253 && eb - 1 < 253;
			if (got != kernel || got != oracle)
			{
				_mm_setcsr(saved_mxcsr);
				std::printf("FAIL EE %s inline %08x, %08x pflags=%u acc=%u: inline=%016llx kernel=%016llx oracle=%016llx\n",
					v == 0 ? "ADD" : v == 1 ? "SUB" : v == 2 ? "MADD" : "MSUB", a, b, pflags, accflag,
					(unsigned long long)got, (unsigned long long)kernel, (unsigned long long)oracle);
				return 1;
			}
		}
		_mm_setcsr(saved_mxcsr);
		std::printf("PASS EE ADD/SUB/MADD/MSUB inline fast path: %llu inputs (%llu with both exponents 1..253) vs the "
		            "kernel and PS2Float (bits and flags)\n",
			(unsigned long long)checked, (unsigned long long)fast_eligible);
	}

	// Oracle check of the scalar MADD/MSUB helper (softMaddPacked): whenever it reports success, every
	// active lane must equal PS2Float ACC.MulAdd/MulSub(Fs, Ft) and the oracle must have no O/U flag.
	// E=255 Fs/Ft/ACC lanes are forced often, since the helper rescales those (see the kernel).
	{
		std::mt19937 orng(0x6d616464);
		static constexpr u32 exponents[] = {1, 2, 24, 60, 100, 126, 127, 128, 129, 150, 200, 253, 254, 255};
		const auto randomValue = [&](bool force_big) {
			const u32 exponent = force_big ? 255 : exponents[orng() % std::size(exponents)];
			const u32 mantissa = (orng() & 3) == 0 ? 0x7fffff : orng() & 0x7fffff;
			return ((orng() & 1) << 31) | (exponent << 23) | mantissa;
		};
		u64 successes = 0, big_successes = 0, lanes_checked = 0;
		for (unsigned i = 0; i < 400000; i++)
		{
			alignas(16) u32 a[4], b[4], c[4];
			for (int lane = 0; lane < 4; lane++)
			{
				a[lane] = randomValue((orng() & 3) == 0);
				b[lane] = randomValue((orng() & 15) == 0);
				c[lane] = randomValue((orng() & 3) == 0);
			}
			const u32 mask = (i & 7) == 7 ? (orng() & 15) | 1 : 8u >> (i & 3);
			for (const Backend* backend : {&baseline, &extended})
			{
				for (int sub = 0; sub < 2; sub++)
				{
					alignas(16) VuSoftFmacJitResult r{};
					if (!backend->madd[sub](a, b, c, &r, mask, 0))
						continue;
					successes++;
					bool any_big = false;
					for (int lane = 0; lane < 4; lane++)
					{
						if (!(mask & (8u >> lane)))
							continue;
						const PS2Float acc(c[lane]);
						const PS2Float expected = sub ? PS2Float(acc).MulSub(PS2Float(a[lane]), PS2Float(b[lane])) :
						                                PS2Float(acc).MulAdd(PS2Float(a[lane]), PS2Float(b[lane]));
						any_big |= ((a[lane] >> 23) & 0xff) == 0xff || ((b[lane] >> 23) & 0xff) == 0xff || ((c[lane] >> 23) & 0xff) == 0xff;
						lanes_checked++;
						if (r.value[lane] != expected.raw || expected.HasOverflow() || expected.HasUnderflow())
						{
							std::printf("FAIL packed MADD oracle %s sub=%d mask=%x lane=%d s=%08x t=%08x acc=%08x got=%08x expected=%08x O=%d U=%d\n",
								backend == &baseline ? "AVX2" : "AVX512", sub, mask, lane, a[lane], b[lane], c[lane], r.value[lane],
								expected.raw, expected.HasOverflow(), expected.HasUnderflow());
							return 1;
						}
					}
					big_successes += any_big;
				}
			}
		}
		std::printf("PASS packed MADD/MSUB helper vs PS2Float: %llu successful calls (%llu with an E=255 input), %llu lanes\n",
			(unsigned long long)successes, (unsigned long long)big_successes, (unsigned long long)lanes_checked);
	}
	// Force the rare regular Booth correction, which random raw floats seldom reach.
	std::vector<std::array<u32, 2>> correctionInputs;
	while (correctionInputs.size() < 4096)
	{
		const u32 a = 0x3f800000 | (rng() & 0x7fffff);
		const u32 b = 0x3f800000 | (rng() & 0x7fffff);
		if ((a & 0x7fffff) && (b & 0x7fffff) &&
			(((u64(a & 0x7fffff) | 0x800000) * (u64(b & 0x7fffff) | 0x800000)) & 0x7fffff) < 0x8000)
			correctionInputs.push_back({a, b});
	}
	for (unsigned i = 0; i < 100000; i++)
	{
		const auto inputs = correctionInputs[i % correctionInputs.size()];
		const u32 a = i < 50000 ? inputs[0] ^ ((i & 1) << 31) : rng();
		const u32 b = i < 50000 ? inputs[1] ^ ((i & 2) << 30) : rng();
		const u32 c = i < std::size(edge) ? edge[i] : rng();
		for (size_t op : {1u, 7u})
		{
			const u64 expected = arithmeticOracle(op, a, b);
			if (baseline.scalar[op](a, b, 0, 0, 0) != expected || extended.scalar[op](a, b, 0, 0, 0) != expected)
			{
				std::printf("FAIL directed MUL %s %08x %08x\n", names[op], a, b);
				return 1;
			}
		}
		for (u32 sub : {0u, 1u})
			for (u32 overflow : {0u, 1u})
			{
				const u64 expected = baseline.integrated(a, b, c, overflow, sub);
				const u64 actual = extended.integrated(a, b, c, overflow, sub);
				if (expected != actual || integratedStatus[0] != integratedStatus[1])
				{
					std::printf("FAIL scalar MADD/MSUB %08x %08x %08x sub=%u overflow=%u\n", a, b, c, sub, overflow);
					return 1;
				}
			}
	}
	std::puts("PASS directed scalar Booth: 100000 MUL inputs vs PS2Float; 400000 integrated MADD/MSUB cases, result/lane/product flags vs AVX2");
	for (int workload = 0; workload < 2; workload++)
		for (int op = 0; op < 3; op++)
		{
			const std::array kernels = {op == 2 ? baseline.integrated : baseline.scalar[op == 0 ? 1 : 7],
				op == 2 ? extended.integrated : extended.scalar[op == 0 ? 1 : 7]};
			std::array<size_t, 2> cursor{};
			volatile u64 checksum = 0;
			const auto times = benchmarkPair([&](int backend) {
				const auto inputs = correctionInputs[cursor[backend]++ & 4095];
				checksum = kernels[backend](workload ? inputs[0] : 0x3fc12345, workload ? inputs[1] : 0x3fa54321, 0x3f812345, 0, 0);
			});
			std::printf("BENCH scalar %s %s AVX2 %.3f AVX512 %.3f ns/call speedup %.3f (paired median 9)\n",
				op == 0 ? "VU MUL" : op == 1 ? "EE MUL" : "VU MADD", workload ? "correction" : "ordinary",
				times[0], times[1], times[0] / times[1]);
		}
	if (testMMIJit() || testPPACGeneral() || testProductionMMIJit() || testHalfwordMultiply() || testPMFHLSLW() || testBroadcastD() || testPhase10() || testPhase11() || testClipDenormal() || testVPCMPDMemory() || testCSCThresholdSign() || testPADSBHAndPHMADHReductions() || testPMFHLWords() || testPhase15() || testCodeContentCheck() || testQFSRV() || testVUMinMax() || TestInterpreterLeaves() || TestAVX2Leaves() || TestPhase2Allocator(s_fpuSoftMulExact) || TestUpperSoftInline() || TestFlagClassification())
		return 1;
	std::printf("generated bytes AVX2=%zu AVX512=%zu\n", baseline.bytes, extended.bytes);
	for (size_t op : {2u, 3u, 4u, 10u})
	{
		volatile u64 checksum = 0;
		const std::array kernels = {baseline.scalar[op], extended.scalar[op]};
		const auto times = benchmarkPair([&](int backend) { checksum = kernels[backend](0x40800000, 0x40000000, 0, 0, 0); });
		std::printf("BENCH %s AVX2 %.3f AVX512 %.3f ns/call (paired median 9) speedup %.3f\n", names[op], times[0], times[1], times[0] / times[1]);
	}
	munmap(code, 4 * 1024 * 1024);
}
