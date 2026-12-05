// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

// AVX2 version of the IPU's 8x8 IDCT (the mpeg2dec-derived integer IDCT in IPU_MultiISA.cpp).
//
// It follows the scalar data flow exactly, in 32-bit lanes with the same truncation to s16 between
// the row and column passes, so the output is identical for every input (including the corrupted-stream
// extremes). The rows with only a DC term need no shortcut: with d1..d7 = 0 the general row formula
// gives (x << 11 + 128) >> 8 == x << 3, which is what the scalar shortcut stores.
//
// Row pass: lane = block row, so the block is transposed first. Column pass: lane = block column.
// Needs proper testing against the scalar code on FMV content; tools/ipu-idct-test checks equivalence.

#include <immintrin.h>
#include <cstdint>

namespace IPUIdctAVX2
{
	// 8x8 transpose of 16-bit elements held in eight XMM registers.
	static inline void Transpose8x8(__m128i* r)
	{
		const __m128i a0 = _mm_unpacklo_epi16(r[0], r[1]);
		const __m128i a1 = _mm_unpackhi_epi16(r[0], r[1]);
		const __m128i a2 = _mm_unpacklo_epi16(r[2], r[3]);
		const __m128i a3 = _mm_unpackhi_epi16(r[2], r[3]);
		const __m128i a4 = _mm_unpacklo_epi16(r[4], r[5]);
		const __m128i a5 = _mm_unpackhi_epi16(r[4], r[5]);
		const __m128i a6 = _mm_unpacklo_epi16(r[6], r[7]);
		const __m128i a7 = _mm_unpackhi_epi16(r[6], r[7]);

		const __m128i b0 = _mm_unpacklo_epi32(a0, a2);
		const __m128i b1 = _mm_unpackhi_epi32(a0, a2);
		const __m128i b2 = _mm_unpacklo_epi32(a1, a3);
		const __m128i b3 = _mm_unpackhi_epi32(a1, a3);
		const __m128i b4 = _mm_unpacklo_epi32(a4, a6);
		const __m128i b5 = _mm_unpackhi_epi32(a4, a6);
		const __m128i b6 = _mm_unpacklo_epi32(a5, a7);
		const __m128i b7 = _mm_unpackhi_epi32(a5, a7);

		r[0] = _mm_unpacklo_epi64(b0, b4);
		r[1] = _mm_unpackhi_epi64(b0, b4);
		r[2] = _mm_unpacklo_epi64(b1, b5);
		r[3] = _mm_unpackhi_epi64(b1, b5);
		r[4] = _mm_unpacklo_epi64(b2, b6);
		r[5] = _mm_unpackhi_epi64(b2, b6);
		r[6] = _mm_unpacklo_epi64(b3, b7);
		r[7] = _mm_unpackhi_epi64(b3, b7);
	}

	static inline __m256i Mul(__m256i v, int w)
	{
		return _mm256_mullo_epi32(v, _mm256_set1_epi32(w));
	}

	// BUTTERFLY(t0, t1, w0, w1, d0, d1) of the scalar code.
	static inline void Butterfly(__m256i& t0, __m256i& t1, int w0, int w1, __m256i d0, __m256i d1)
	{
		const __m256i tmp = Mul(_mm256_add_epi32(d0, d1), w0);
		t0 = _mm256_add_epi32(tmp, Mul(d1, w1 - w0));
		t1 = _mm256_sub_epi32(tmp, Mul(d0, w1 + w0));
	}

	// Keeps the low 16 bits of each 32-bit lane, like storing an int into an s16.
	static inline __m128i TruncateToS16(__m256i v)
	{
		const __m256i masked = _mm256_and_si256(v, _mm256_set1_epi32(0xFFFF));
		const __m256i packed = _mm256_packus_epi32(masked, masked);
		return _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08)); // qwords {0, 2}
	}

	static constexpr int W1 = 2841;
	static constexpr int W2 = 2676;
	static constexpr int W3 = 2408;
	static constexpr int W5 = 1609;
	static constexpr int W6 = 1108;
	static constexpr int W7 = 565;

	// One 1-D pass over eight independent vectors (d[0..7], one lane per row/column).
	// Rounding is the constant added to d[0] << 11, shift_out is the final arithmetic shift.
	// Row pass: the 181 scaling is applied before the >> 8; column pass: after it.
	template <bool ColumnPass>
	static inline void Pass(const __m256i* d, __m256i* out)
	{
		const __m256i round = _mm256_set1_epi32(ColumnPass ? 65536 : 128);

		__m256i a0, a1, a2, a3;
		{
			const __m256i d0 = _mm256_add_epi32(_mm256_slli_epi32(d[0], 11), round);
			const __m256i d1 = d[1];
			const __m256i d2 = _mm256_slli_epi32(d[2], 11);
			const __m256i d3 = d[3];
			const __m256i t0 = _mm256_add_epi32(d0, d2);
			const __m256i t1 = _mm256_sub_epi32(d0, d2);
			__m256i t2, t3;
			Butterfly(t2, t3, W6, W2, d3, d1);
			a0 = _mm256_add_epi32(t0, t2);
			a1 = _mm256_add_epi32(t1, t3);
			a2 = _mm256_sub_epi32(t1, t3);
			a3 = _mm256_sub_epi32(t0, t2);
		}

		__m256i b0, b1, b2, b3;
		{
			__m256i t0, t1, t2, t3;
			Butterfly(t0, t1, W7, W1, d[7], d[4]);
			Butterfly(t2, t3, W3, W5, d[5], d[6]);
			b0 = _mm256_add_epi32(t0, t2);
			b3 = _mm256_add_epi32(t1, t3);
			t0 = _mm256_sub_epi32(t0, t2);
			t1 = _mm256_sub_epi32(t1, t3);
			if constexpr (ColumnPass)
			{
				t0 = _mm256_srai_epi32(t0, 8);
				t1 = _mm256_srai_epi32(t1, 8);
				b1 = Mul(_mm256_add_epi32(t0, t1), 181);
				b2 = Mul(_mm256_sub_epi32(t0, t1), 181);
			}
			else
			{
				b1 = _mm256_srai_epi32(Mul(_mm256_add_epi32(t0, t1), 181), 8);
				b2 = _mm256_srai_epi32(Mul(_mm256_sub_epi32(t0, t1), 181), 8);
			}
		}

		constexpr int shift = ColumnPass ? 17 : 8;
		out[0] = _mm256_srai_epi32(_mm256_add_epi32(a0, b0), shift);
		out[1] = _mm256_srai_epi32(_mm256_add_epi32(a1, b1), shift);
		out[2] = _mm256_srai_epi32(_mm256_add_epi32(a2, b2), shift);
		out[3] = _mm256_srai_epi32(_mm256_add_epi32(a3, b3), shift);
		out[4] = _mm256_srai_epi32(_mm256_sub_epi32(a3, b3), shift);
		out[5] = _mm256_srai_epi32(_mm256_sub_epi32(a2, b2), shift);
		out[6] = _mm256_srai_epi32(_mm256_sub_epi32(a1, b1), shift);
		out[7] = _mm256_srai_epi32(_mm256_sub_epi32(a0, b0), shift);
	}

	static inline void IDCT_Block(int16_t* block)
	{
		__m128i rows[8];
		for (int i = 0; i < 8; i++)
			rows[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 8 * i));

		// Row pass: lane = row, vector j = element j of every row = column j of the block.
		Transpose8x8(rows);
		__m256i d[8], o[8];
		for (int j = 0; j < 8; j++)
			d[j] = _mm256_cvtepi16_epi32(rows[j]);
		Pass<false>(d, o);

		// o[k] lane i = element (row i, col k), truncated to s16 as the scalar code stores it. Transposing
		// back gives rows again; the column pass takes lane = column.
		for (int k = 0; k < 8; k++)
			rows[k] = TruncateToS16(o[k]);
		Transpose8x8(rows);
		for (int r = 0; r < 8; r++)
			d[r] = _mm256_cvtepi16_epi32(rows[r]);
		Pass<true>(d, o);

		for (int r = 0; r < 8; r++)
			_mm_storeu_si128(reinterpret_cast<__m128i*>(block + 8 * r), TruncateToS16(o[r]));
	}
} // namespace IPUIdctAVX2
