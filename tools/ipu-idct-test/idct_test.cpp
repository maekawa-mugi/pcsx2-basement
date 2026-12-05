// SPDX-License-Identifier: GPL-3.0+
// Equivalence test: IPUIdctAVX2::IDCT_Block against the scalar IDCT_Block of IPU_MultiISA.cpp.
// Build: clang++ -O2 -mavx2 -I<repo>/pcsx2/IPU idct_test.cpp -o idct_test.exe
// The scalar reference below is a verbatim copy of IDCT_Block (keep in sync if that function changes).

#include "IPUIdctAVX2.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

#define W1 2841
#define W2 2676
#define W3 2408
#define W5 1609
#define W6 1108
#define W7 565

using s16 = int16_t;
using s32 = int32_t;
using u32 = uint32_t;

static inline void BUTTERFLY(int& t0, int& t1, int w0, int w1, int d0, int d1)
{
	int tmp = w0 * (d0 + d1);
	t0 = tmp + (w1 - w0) * d1;
	t1 = tmp - (w1 + w0) * d0;
}

static void IDCT_Block_Scalar(s16* block)
{
	for (int i = 0; i < 8; i++)
	{
		s16* const rblock = block + 8 * i;
		if (!(rblock[1] | ((s32*)rblock)[1] | ((s32*)rblock)[2] |
				((s32*)rblock)[3]))
		{
			u32 tmp = (uint16_t)(rblock[0] << 3);
			tmp |= tmp << 16;
			((s32*)rblock)[0] = tmp;
			((s32*)rblock)[1] = tmp;
			((s32*)rblock)[2] = tmp;
			((s32*)rblock)[3] = tmp;
			continue;
		}

		int a0, a1, a2, a3;
		{
			const int d0 = (rblock[0] << 11) + 128;
			const int d1 = rblock[1];
			const int d2 = rblock[2] << 11;
			const int d3 = rblock[3];
			int t0 = d0 + d2;
			int t1 = d0 - d2;
			int t2, t3;
			BUTTERFLY(t2, t3, W6, W2, d3, d1);
			a0 = t0 + t2;
			a1 = t1 + t3;
			a2 = t1 - t3;
			a3 = t0 - t2;
		}

		int b0, b1, b2, b3;
		{
			const int d0 = rblock[4];
			const int d1 = rblock[5];
			const int d2 = rblock[6];
			const int d3 = rblock[7];
			int t0, t1, t2, t3;
			BUTTERFLY(t0, t1, W7, W1, d3, d0);
			BUTTERFLY(t2, t3, W3, W5, d1, d2);
			b0 = t0 + t2;
			b3 = t1 + t3;
			t0 -= t2;
			t1 -= t3;
			b1 = ((t0 + t1) * 181) >> 8;
			b2 = ((t0 - t1) * 181) >> 8;
		}

		rblock[0] = (a0 + b0) >> 8;
		rblock[1] = (a1 + b1) >> 8;
		rblock[2] = (a2 + b2) >> 8;
		rblock[3] = (a3 + b3) >> 8;
		rblock[4] = (a3 - b3) >> 8;
		rblock[5] = (a2 - b2) >> 8;
		rblock[6] = (a1 - b1) >> 8;
		rblock[7] = (a0 - b0) >> 8;
	}

	for (int i = 0; i < 8; i++)
	{
		s16* const cblock = block + i;

		int a0, a1, a2, a3;
		{
			const int d0 = (cblock[8 * 0] << 11) + 65536;
			const int d1 = cblock[8 * 1];
			const int d2 = cblock[8 * 2] << 11;
			const int d3 = cblock[8 * 3];
			const int t0 = d0 + d2;
			const int t1 = d0 - d2;
			int t2;
			int t3;
			BUTTERFLY(t2, t3, W6, W2, d3, d1);
			a0 = t0 + t2;
			a1 = t1 + t3;
			a2 = t1 - t3;
			a3 = t0 - t2;
		}

		int b0, b1, b2, b3;
		{
			const int d0 = cblock[8 * 4];
			const int d1 = cblock[8 * 5];
			const int d2 = cblock[8 * 6];
			const int d3 = cblock[8 * 7];
			int t0, t1, t2, t3;
			BUTTERFLY(t0, t1, W7, W1, d3, d0);
			BUTTERFLY(t2, t3, W3, W5, d1, d2);
			b0 = t0 + t2;
			b3 = t1 + t3;
			t0 = (t0 - t2) >> 8;
			t1 = (t1 - t3) >> 8;
			b1 = (t0 + t1) * 181;
			b2 = (t0 - t1) * 181;
		}

		cblock[8 * 0] = (a0 + b0) >> 17;
		cblock[8 * 1] = (a1 + b1) >> 17;
		cblock[8 * 2] = (a2 + b2) >> 17;
		cblock[8 * 3] = (a3 + b3) >> 17;
		cblock[8 * 4] = (a3 - b3) >> 17;
		cblock[8 * 5] = (a2 - b2) >> 17;
		cblock[8 * 6] = (a1 - b1) >> 17;
		cblock[8 * 7] = (a0 - b0) >> 17;
	}
}

static std::mt19937_64 rng(117);

enum Kind { FullRange, Legal, Sparse, DcRows, Extremes, SmallRange };

static void Fill(s16* b, Kind kind)
{
	switch (kind)
	{
		case FullRange:
			for (int i = 0; i < 64; i++)
				b[i] = static_cast<s16>(rng());
			break;
		case Legal:
			for (int i = 0; i < 64; i++)
				b[i] = static_cast<s16>(static_cast<int>(rng() % 4096) - 2048);
			break;
		case SmallRange:
			for (int i = 0; i < 64; i++)
				b[i] = static_cast<s16>(static_cast<int>(rng() % 64) - 32);
			break;
		case Sparse:
			for (int i = 0; i < 64; i++)
				b[i] = (rng() % 6 == 0) ? static_cast<s16>(static_cast<int>(rng() % 4096) - 2048) : 0;
			break;
		case DcRows:
			// Some rows with only a DC term (exercises the scalar shortcut), others dense.
			for (int r = 0; r < 8; r++)
			{
				const bool dc_only = rng() & 1;
				for (int c = 0; c < 8; c++)
					b[r * 8 + c] = (dc_only && c) ? 0 : static_cast<s16>(rng());
			}
			break;
		case Extremes:
			for (int i = 0; i < 64; i++)
			{
				const u32 pick = rng() % 4;
				b[i] = pick == 0 ? INT16_MIN : pick == 1 ? INT16_MAX : pick == 2 ? 0 : static_cast<s16>(rng() % 3 - 1);
			}
			break;
	}
}

int main()
{
	const char* names[] = {"full-range s16", "legal +-2048", "sparse", "dc-only rows", "extremes", "small +-32"};
	const long per_kind = 4000000;
	long failures = 0;

	for (int k = 0; k < 6; k++)
	{
		long bad = 0;
		for (long n = 0; n < per_kind; n++)
		{
			alignas(32) s16 a[64], b[64];
			Fill(a, static_cast<Kind>(k));
			std::memcpy(b, a, sizeof(a));
			IDCT_Block_Scalar(a);
			IPUIdctAVX2::IDCT_Block(b);
			if (std::memcmp(a, b, sizeof(a)) != 0)
			{
				if (bad++ < 3)
				{
					std::printf("MISMATCH (%s) block %ld\n", names[k], n);
					for (int i = 0; i < 64; i++)
						if (a[i] != b[i])
						{
							std::printf("  [%d] scalar=%d avx2=%d\n", i, a[i], b[i]);
							break;
						}
				}
			}
		}
		std::printf("%-16s %ld blocks, %ld mismatches\n", names[k], per_kind, bad);
		failures += bad;
	}

	// Rough speed, legal-range blocks, same buffer reused (not a game measurement).
	{
		const int count = 1 << 16;
		static s16 src[count][64];
		static s16 work[count][64];
		for (int i = 0; i < count; i++)
			Fill(src[i], Legal);
		for (int pass = 0; pass < 2; pass++)
		{
			const auto t0 = std::chrono::steady_clock::now();
			for (int rep = 0; rep < 20; rep++)
			{
				for (int i = 0; i < count; i++)
				{
					// Fresh copy each time so both versions see the same legal-range input.
					std::memcpy(work[i], src[i], sizeof(work[i]));
					if (pass == 0)
						IDCT_Block_Scalar(work[i]);
					else
						IPUIdctAVX2::IDCT_Block(work[i]);
				}
			}
			const auto t1 = std::chrono::steady_clock::now();
			const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (20.0 * count);
			std::printf("%s: %.1f ns/block (includes a 128-byte copy; timing only)\n", pass == 0 ? "scalar" : "avx2  ", ns);
		}
	}

	std::printf(failures == 0 ? "ALL MATCH\n" : "FAILURES: %ld\n", failures);
	return failures == 0 ? 0 : 1;
}
