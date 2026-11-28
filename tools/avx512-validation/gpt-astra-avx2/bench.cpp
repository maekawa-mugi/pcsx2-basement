// AVX2 micro-benchmarks for GPT-proposed candidates (12900KS, no AVX-512).
// Build: clang++ -O2 -mavx2 -mbmi2 -std=c++20 -I<xbyak dir> bench.cpp
#include <xbyak/xbyak.h>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using s8 = int8_t; using s16 = int16_t; using s32 = int32_t;

static std::mt19937 rng(12345);

template <class F>
static double TimeNs(F&& f, int iters, int reps = 11)
{
	std::vector<double> v;
	for (int r = 0; r < reps; r++)
	{
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < iters; i++)
			f();
		auto t1 = std::chrono::steady_clock::now();
		v.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / iters);
	}
	std::sort(v.begin(), v.end());
	return v[v.size() / 2];
}

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

// ---------------------------------------------------------------------------------------------
// 1. VIF dynarec V4-16 / V4-8 (unmasked, mode 0, cl==wl). Mirrors VifUnpackSSE_Dynarec:
//    straight-line, one PMOVSX + MOVAPS per vector, displacement window shifted every 0xf0.
// ---------------------------------------------------------------------------------------------
using VifFn = void (*)(u8* dst, const u8* src);

struct VifGen : Xbyak::CodeGenerator
{
	// srcStride: 8 (V4-16) or 4 (V4-8). wide: use YMM for pairs.
	VifGen(int nvec, int srcStride, bool usn, bool wide, bool vex)
		: Xbyak::CodeGenerator(1 << 16)
	{
		using namespace Xbyak;
		const Reg64 dst = rdi, src = rsi;
		int dd = 0, sd = 0;
		auto shift = [&](int& d, const Reg64& r) {
			int add = 0;
			while (d >= 0x80) { add += 0xf0; d -= 0xf0; }
			if (add) add_(r, add);
		};
		Label mis, done;
		bool peel = wide && vex == false; // reuse flag combo: wide && !vex => peel variant
		if (peel) { test(dil, 16); jnz(mis, T_NEAR); }
		auto body = [&](int startv) {
		int v = startv;
		while (v < nvec)
		{
			shift(dd, dst);
			shift(sd, src);
			if (wide && v + 1 < nvec)
			{
				if (srcStride == 8) { if (usn) vpmovzxwd(ymm0, ptr[src + sd]); else vpmovsxwd(ymm0, ptr[src + sd]); }
				else { if (usn) vpmovzxbd(ymm0, ptr[src + sd]); else vpmovsxbd(ymm0, ptr[src + sd]); }
				vmovdqu(ptr[dst + dd], ymm0);
				dd += 32; sd += 2 * srcStride; v += 2;
			}
			else
			{
				if (vex || wide)
				{
					if (srcStride == 8) { if (usn) vpmovzxwd(xmm0, ptr[src + sd]); else vpmovsxwd(xmm0, ptr[src + sd]); }
					else { if (usn) vpmovzxbd(xmm0, ptr[src + sd]); else vpmovsxbd(xmm0, ptr[src + sd]); }
					vmovaps(ptr[dst + dd], xmm0);
				}
				else
				{
					if (srcStride == 8) { if (usn) pmovzxwd(xmm0, ptr[src + sd]); else pmovsxwd(xmm0, ptr[src + sd]); }
					else { if (usn) pmovzxbd(xmm0, ptr[src + sd]); else pmovsxbd(xmm0, ptr[src + sd]); }
					movaps(ptr[dst + dd], xmm0);
				}
				dd += 16; sd += srcStride; v += 1;
			}
			if (peel && v == 1 && startv == 0 && false) {}
		}
		};
		if (!peel) { body(0); if (wide) vzeroupper(); ret(); return; }
		body(0); vzeroupper(); ret();
		L(mis);
		dd = 0; sd = 0;
		// one 16B vector to reach 32B alignment, then pairs
		vpmov1(srcStride, usn, src, dst);
		dd = 16; sd = srcStride;
		body(1); vzeroupper(); ret();
	}
	void add_(const Xbyak::Reg64& r, int imm) { add(r, imm); }
	void vpmov1(int srcStride, bool usn, const Xbyak::Reg64& src, const Xbyak::Reg64& dst)
	{
		if (srcStride == 8) { if (usn) vpmovzxwd(xmm0, ptr[src]); else vpmovsxwd(xmm0, ptr[src]); }
		else { if (usn) vpmovzxbd(xmm0, ptr[src]); else vpmovsxbd(xmm0, ptr[src]); }
		vmovaps(ptr[dst], xmm0);
	}
};

static void RefV4(u8* dst, const u8* src, int nvec, int stride, bool usn)
{
	s32* d = (s32*)dst;
	for (int i = 0; i < nvec * 4; i++)
	{
		if (stride == 8) d[i] = usn ? (s32)((const u16*)src)[i] : (s32)((const s16*)src)[i];
		else d[i] = usn ? (s32)src[i] : (s32)((const s8*)src)[i];
	}
}

static void BenchVif()
{
	printf("\n== VIF dynarec V4-16 / V4-8 unmasked (ns per unpack call; dst offset from 64B) ==\n");
	alignas(64) static u8 vumem[0x4000 + 256];
	alignas(64) static u8 srcbuf[4096 + 64];
	for (auto& b : srcbuf) b = rng();
	printf("%-6s %-5s %5s | %-8s %-8s %-8s %-8s | %-6s %-6s\n", "fmt", "nvec", "off", "SSE", "VEX128", "AVX2", "AVX2peel", "avx2", "peel");
	for (int stride : {8, 4})
	{
		for (int nvec : {4, 8, 16, 32, 64, 128})
		{
			VifGen gs(nvec, stride, false, false, false), gv(nvec, stride, false, false, true), gw(nvec, stride, false, true, true), gp(nvec, stride, false, true, false);
			auto fs = gs.getCode<VifFn>(); auto fv = gv.getCode<VifFn>(); auto fw = gw.getCode<VifFn>(); auto fp = gp.getCode<VifFn>();
			// correctness (signed + unsigned, all offsets)
			for (bool usn : {false, true})
			{
				VifGen ga(nvec, stride, usn, false, false), gb(nvec, stride, usn, true, true), gc(nvec, stride, usn, true, false);
				for (int off : {0, 16, 32, 48})
				{
					alignas(64) static u8 a[4096 + 128], b[4096 + 128], r[4096 + 128];
					memset(a, 0xcc, sizeof(a)); memset(b, 0xcc, sizeof(b)); memset(r, 0xcc, sizeof(r));
					ga.getCode<VifFn>()(a + off, srcbuf + 3);
					gb.getCode<VifFn>()(b + off, srcbuf + 3);
					RefV4(r + off, srcbuf + 3, nvec, stride, usn);
					CHECK(!memcmp(a, r, sizeof(a)));
					CHECK(!memcmp(b, r, sizeof(b)));
					memset(b, 0xcc, sizeof(b));
					gc.getCode<VifFn>()(b + off, srcbuf + 3);
					CHECK(!memcmp(b, r, sizeof(b)));
				}
			}
			const int iters = 2000000 / nvec * 4;
			for (int off : {0, 16, 32, 48})
			{
				u8* d = vumem + off;
				volatile VifFn pfs = fs, pfv = fv, pfw = fw, pfp = fp;
				double ts = TimeNs([&] { pfs(d, srcbuf); }, iters);
				double tv = TimeNs([&] { pfv(d, srcbuf); }, iters);
				double tw = TimeNs([&] { pfw(d, srcbuf); }, iters);
				double tp = TimeNs([&] { pfp(d, srcbuf); }, iters);
				printf("%-6s %-5d %5d | %8.2f %8.2f %8.2f %8.2f | %5.2fx %5.2fx\n", stride == 8 ? "V4-16" : "V4-8", nvec, off, ts, tv, tw, tp, std::min(ts, tv) / tw, std::min(ts, tv) / tp);
			}
		}
	}
}

// ---------------------------------------------------------------------------------------------
// 2. EE recompiler manual-protection SMC check: CMP [ram+i*4], imm32 ; JNE discard  (per insn)
//    vs AVX2: VMOVDQU/VPXOR const/VPOR accumulate per 8 insns + VPTEST/JNZ once.
// ---------------------------------------------------------------------------------------------
using SmcFn = int (*)(const u32* ram);

struct SmcGen : Xbyak::CodeGenerator
{
	SmcGen(const u32* expect, int n, int mode /*0 scalar,1 avx2 accumulate, 2 avx2 per-chunk exit*/)
		: Xbyak::CodeGenerator(1 << 16)
	{
		using namespace Xbyak;
		Label fail, consts;
		const Reg64 ram = rdi;
		int i = 0;
		if (mode != 0)
		{
			int chunks = n / 8;
			for (int c = 0; c < chunks; c++)
			{
				if (mode == 1)
				{
					Ymm acc = c == 0 ? ymm0 : ymm1;
					vmovdqu(acc, ptr[ram + c * 32]);
					vpxor(acc, acc, ptr[rip + consts + c * 32]);
					if (c) vpor(ymm0, ymm0, ymm1);
				}
				else
				{
					vmovdqu(ymm0, ptr[ram + c * 32]);
					vpxor(ymm0, ymm0, ptr[rip + consts + c * 32]);
					vptest(ymm0, ymm0);
					jnz(fail, T_NEAR);
				}
			}
			if (mode == 1 && chunks)
			{
				vptest(ymm0, ymm0);
				jnz(fail, T_NEAR);
			}
			i = chunks * 8;
			if (chunks)
				vzeroupper();
		}
		for (; i < n; i++)
		{
			cmp(dword[ram + i * 4], expect[i]);
			jne(fail, T_NEAR);
		}
		xor_(eax, eax);
		ret();
		L(fail);
		vzeroupper();
		mov(eax, 1);
		ret();
		align(32);
		L(consts);
		for (int k = 0; k < (n / 8) * 8; k++)
			dd(expect[k]);
	}
};

static void BenchSmc()
{
	printf("\n== EE manual-protect SMC check (ns per block entry, all match) ==\n");
	printf("%-5s | %-8s %-8s %-8s | %-6s %-6s\n", "insns", "scalar", "avx2acc", "avx2chk", "acc", "chk");
	alignas(64) static u32 ram[1024];
	for (auto& w : ram) w = rng();
	for (int n : {4, 8, 12, 16, 24, 32, 64, 128})
	{
		SmcGen g0(ram, n, 0), g1(ram, n, 1), g2(ram, n, 2);
		SmcFn f[3] = {g0.getCode<SmcFn>(), g1.getCode<SmcFn>(), g2.getCode<SmcFn>()};
		for (int m = 0; m < 3; m++)
		{
			CHECK(f[m](ram) == 0);
			for (int p = 0; p < n; p++)
				for (u32 bit : {1u, 0x80000000u})
				{
					ram[p] ^= bit;
					CHECK(f[m](ram) == 1);
					ram[p] ^= bit;
				}
		}
		double t[3];
		volatile int sink = 0;
		for (int m = 0; m < 3; m++)
		{
			volatile SmcFn pf = f[m];
			t[m] = TimeNs([&] { sink += pf(ram); }, 4000000);
		}
		printf("%-5d | %8.2f %8.2f %8.2f | %5.2fx %5.2fx\n", n, t[0], t[1], t[2], t[0] / t[1], t[0] / t[2]);
	}
}

// ---------------------------------------------------------------------------------------------
// 3. GSClut::GetAlphaMinMax32, 256-entry palette.
// ---------------------------------------------------------------------------------------------
__attribute__((noinline)) static void AlphaCur(const u32* buf, int& amin, int& amax)
{
	const __m128i* p = (const __m128i*)buf;
	__m128i mn = _mm_set1_epi32(-1), mx = _mm_setzero_si128();
	for (int i = 0; i < 16; i++)
	{
		__m128i v0 = _mm_packs_epi32(_mm_srli_epi32(_mm_load_si128(p + i * 4 + 0), 24), _mm_srli_epi32(_mm_load_si128(p + i * 4 + 1), 24));
		__m128i v1 = _mm_packs_epi32(_mm_srli_epi32(_mm_load_si128(p + i * 4 + 2), 24), _mm_srli_epi32(_mm_load_si128(p + i * 4 + 3), 24));
		__m128i v2 = _mm_packus_epi16(v0, v1);
		mn = _mm_min_epu8(mn, v2);
		mx = _mm_max_epu8(mx, v2);
	}
	// GSVector4i::minv_u8 / maxv_u8 equivalent reduction
	mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 8)); mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 4));
	mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 2)); mn = _mm_min_epu8(mn, _mm_srli_si128(mn, 1));
	mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 8)); mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 4));
	mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 2)); mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 1));
	amin = _mm_cvtsi128_si32(mn) & 0xff;
	amax = _mm_cvtsi128_si32(mx) & 0xff;
}

__attribute__((noinline)) static void AlphaSse41(const u32* buf, int& amin, int& amax)
{
	const __m128i* p = (const __m128i*)buf;
	__m128i mn0 = _mm_set1_epi32(-1), mx0 = _mm_setzero_si128(), mn1 = mn0, mx1 = mx0;
	for (int i = 0; i < 64; i += 2)
	{
		__m128i a = _mm_load_si128(p + i), b = _mm_load_si128(p + i + 1);
		mn0 = _mm_min_epu32(mn0, a); mx0 = _mm_max_epu32(mx0, a);
		mn1 = _mm_min_epu32(mn1, b); mx1 = _mm_max_epu32(mx1, b);
	}
	__m128i mn = _mm_min_epu32(mn0, mn1), mx = _mm_max_epu32(mx0, mx1);
	mn = _mm_min_epu32(mn, _mm_shuffle_epi32(mn, 0x4e)); mn = _mm_min_epu32(mn, _mm_shuffle_epi32(mn, 0xb1));
	mx = _mm_max_epu32(mx, _mm_shuffle_epi32(mx, 0x4e)); mx = _mm_max_epu32(mx, _mm_shuffle_epi32(mx, 0xb1));
	amin = (u32)_mm_cvtsi128_si32(mn) >> 24;
	amax = (u32)_mm_cvtsi128_si32(mx) >> 24;
}

__attribute__((noinline)) static void AlphaAvx2(const u32* buf, int& amin, int& amax)
{
	const __m256i* p = (const __m256i*)buf;
	__m256i mn0 = _mm256_set1_epi32(-1), mx0 = _mm256_setzero_si256(), mn1 = mn0, mx1 = mx0;
	for (int i = 0; i < 32; i += 2)
	{
		__m256i a = _mm256_load_si256(p + i), b = _mm256_load_si256(p + i + 1);
		mn0 = _mm256_min_epu32(mn0, a); mx0 = _mm256_max_epu32(mx0, a);
		mn1 = _mm256_min_epu32(mn1, b); mx1 = _mm256_max_epu32(mx1, b);
	}
	__m256i mn2 = _mm256_min_epu32(mn0, mn1), mx2 = _mm256_max_epu32(mx0, mx1);
	__m128i mn = _mm_min_epu32(_mm256_castsi256_si128(mn2), _mm256_extracti128_si256(mn2, 1));
	__m128i mx = _mm_max_epu32(_mm256_castsi256_si128(mx2), _mm256_extracti128_si256(mx2, 1));
	mn = _mm_min_epu32(mn, _mm_shuffle_epi32(mn, 0x4e)); mn = _mm_min_epu32(mn, _mm_shuffle_epi32(mn, 0xb1));
	mx = _mm_max_epu32(mx, _mm_shuffle_epi32(mx, 0x4e)); mx = _mm_max_epu32(mx, _mm_shuffle_epi32(mx, 0xb1));
	amin = (u32)_mm_cvtsi128_si32(mn) >> 24;
	amax = (u32)_mm_cvtsi128_si32(mx) >> 24;
}

static void BenchAlpha()
{
	printf("\n== GSClut::GetAlphaMinMax32 (256 entries, ns per call) ==\n");
	alignas(64) static u32 pal[256];
	using Fn = void (*)(const u32*, int&, int&);
	Fn fns[3] = {AlphaCur, AlphaSse41, AlphaAvx2};
	for (int t = 0; t < 200000; t++)
	{
		int mode = t % 4;
		for (auto& c : pal)
		{
			u32 a = mode == 0 ? (rng() & 0xff) : mode == 1 ? 0x80 : mode == 2 ? (rng() & 1 ? 0xff : 0) : (0x7f + (rng() & 1));
			c = (a << 24) | (rng() & 0xffffff);
		}
		int r0, r1, s0, s1;
		fns[0](pal, r0, r1);
		for (int f = 1; f < 3; f++) { fns[f](pal, s0, s1); CHECK(s0 == r0 && s1 == r1); }
	}
	volatile int sink = 0;
	double t[3];
	for (int f = 0; f < 3; f++)
	{
		volatile Fn pf = fns[f];
		t[f] = TimeNs([&] { int a, b; pf(pal, a, b); sink += a + b; }, 4000000);
	}
	printf("current(pack u8) %.2f  sse4.1 u32 %.2f (%.2fx)  avx2 u32 %.2f (%.2fx)\n", t[0], t[1], t[0] / t[1], t[2], t[0] / t[2]);
}

// ---------------------------------------------------------------------------------------------
// 4. SPU2 ADPCM block decode, filter id 0 fast path.
// ---------------------------------------------------------------------------------------------
static const s32 tbl_XA_Factor[16][2] = {{0, 0}, {60, 0}, {115, -52}, {98, -55}, {122, -60}};

__attribute__((noinline)) static void XaCur(s16* buffer, const s16* block, s32& prev1, s32& prev2)
{
	const s32 header = *block;
	const s32 shift = (header & 0xF) + 16;
	const int id = header >> 4 & 0xF;
	const s32 pred1 = tbl_XA_Factor[id][0];
	const s32 pred2 = tbl_XA_Factor[id][1];
	const s8* blockbytes = (s8*)&block[1];
	const s8* blockend = &blockbytes[13];
	for (; blockbytes <= blockend; ++blockbytes)
	{
		s32 data = ((*blockbytes) << 28) & 0xF0000000;
		s32 pcm = (data >> shift) + (((pred1 * prev1) + (pred2 * prev2) + 32) >> 6);
		pcm = std::clamp<s32>(pcm, -0x8000, 0x7fff);
		*(buffer++) = pcm;
		data = ((*blockbytes) << 24) & 0xF0000000;
		s32 pcm2 = (data >> shift) + (((pred1 * pcm) + (pred2 * prev1) + 32) >> 6);
		pcm2 = std::clamp<s32>(pcm2, -0x8000, 0x7fff);
		*(buffer++) = pcm2;
		prev2 = pcm;
		prev1 = pcm2;
	}
}

__attribute__((noinline)) static void XaFast(s16* buffer, const s16* block, s32& prev1, s32& prev2)
{
	const s32 header = *block;
	if ((header & 0xF0) != 0)
		return XaCur(buffer, block, prev1, prev2);
	// 16B block: header word + 14 data bytes. Sample 2k = low nibble of byte k, 2k+1 = high nibble.
	const __m128i raw = _mm_loadu_si128((const __m128i*)block);
	const __m256i both = _mm256_broadcastsi128_si256(raw);
	// each word j gets byte (2 + j/2) in its high byte position; low byte zero (0x80 index)
	const __m256i idx0 = _mm256_setr_epi8(
		-1, 2, -1, 2, -1, 3, -1, 3, -1, 4, -1, 4, -1, 5, -1, 5,
		-1, 6, -1, 6, -1, 7, -1, 7, -1, 8, -1, 8, -1, 9, -1, 9);
	const __m256i idx1 = _mm256_setr_epi8(
		-1, 10, -1, 10, -1, 11, -1, 11, -1, 12, -1, 12, -1, 13, -1, 13,
		-1, 14, -1, 14, -1, 15, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1);
	// even word: low nibble -> <<4 ; odd word: high nibble already on top. mullo by {16,1} then mask F000.
	const __m256i mul = _mm256_setr_epi16(16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1);
	const __m256i msk = _mm256_set1_epi16((s16)0xF000);
	const __m128i cnt = _mm_cvtsi32_si128(header & 0xF);
	__m256i a = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(both, idx0), mul), msk);
	__m256i b = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(both, idx1), mul), msk);
	a = _mm256_sra_epi16(a, cnt);
	b = _mm256_sra_epi16(b, cnt);
	_mm256_storeu_si256((__m256i*)buffer, a);
	_mm_storeu_si128((__m128i*)(buffer + 16), _mm256_castsi256_si128(b));
	_mm_storel_epi64((__m128i*)(buffer + 24), _mm256_extracti128_si256(b, 1));
	prev2 = buffer[26];
	prev1 = buffer[27];
}

static void BenchAdpcm()
{
	printf("\n== SPU2 ADPCM XA_decode_block (ns per 28-sample block) ==\n");
	alignas(16) s16 blk[8];
	s16 o0[32], o1[32];
	// exhaustive-ish: every shift, id 0..4, random data; id0 checks fast path
	for (int t = 0; t < 400000; t++)
	{
		for (auto& w : blk) w = (s16)rng();
		blk[0] = (s16)((blk[0] & 0xFF00) | ((t % 5) << 4) | ((t / 5) & 0xF));
		s32 p1 = (s16)rng(), p2 = (s16)rng(), q1 = p1, q2 = p2;
		memset(o0, 0x55, sizeof(o0)); memset(o1, 0x55, sizeof(o1));
		XaCur(o0, blk, p1, p2);
		XaFast(o1, blk, q1, q2);
		CHECK(!memcmp(o0, o1, sizeof(o0)) && p1 == q1 && p2 == q2);
	}
	// all nibble x shift for id 0
	for (int s = 0; s < 16; s++)
		for (int nb = 0; nb < 256; nb++)
		{
			blk[0] = (s16)s;
			for (int k = 1; k < 8; k++) blk[k] = (s16)(nb | (nb << 8));
			s32 p1 = 0, p2 = 0, q1 = 0, q2 = 0;
			XaCur(o0, blk, p1, p2); XaFast(o1, blk, q1, q2);
			CHECK(!memcmp(o0, o1, 56) && p1 == q1 && p2 == q2);
		}
	for (int id : {0, 1})
	{
		for (auto& w : blk) w = (s16)rng();
		blk[0] = (s16)((id << 4) | 7);
		s32 p1 = 0, p2 = 0;
		volatile auto pc = XaCur; volatile auto pf = XaFast;
		double tc = TimeNs([&] { pc(o0, blk, p1, p2); }, 4000000);
		double tf = TimeNs([&] { pf(o1, blk, p1, p2); }, 4000000);
		printf("id %d: current %.2f  fast %.2f  (%.2fx)\n", id, tc, tf, tc / tf);
	}
}

int main(int argc, char** argv)
{
	const char* which = argc > 1 ? argv[1] : "all";
	auto want = [&](const char* s) { return !strcmp(which, "all") || !strcmp(which, s); };
	if (want("vif")) BenchVif();
	if (want("smc")) BenchSmc();
	if (want("alpha")) BenchAlpha();
	if (want("adpcm")) BenchAdpcm();
	printf("\nALL CHECKS PASSED\n");
}
