// SPDX-License-Identifier: GPL-3.0+
#include "InterpreterAVX512.h"
#include "IPUDitherTables.h"
#include <immintrin.h>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define AVX2_TARGET __attribute__((target("avx2")))
#define AVX_VNNI_TARGET __attribute__((target("avx2,avxvnni")))
#else
#define AVX2_TARGET
#define AVX_VNNI_TARGET
#endif

// AVX2 versions of the IPU leaves. Needs proper testing against the scalar code in games (FMV, VQ).
namespace InterpreterAVX2
{
	// "R, G and B all below th" as a per-dword all-ones mask; see InterpreterAVX512::CSCBelow.
	template <int Mode>
	AVX2_TARGET static inline __m256i CSCBelow(__m256i px, __m256i sat_th, __m256i rgb_mask)
	{
		if constexpr (Mode == 0)
			return _mm256_setzero_si256();
		else if constexpr (Mode == 2)
			return _mm256_set1_epi32(-1);
		else
			return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_subs_epu8(px, sat_th), rgb_mask), _mm256_setzero_si256());
	}

	template <int Mode0, int Mode1>
	AVX2_TARGET static void CSCThresholdSignLoop(u8* pixels, u32 th0, u32 th1, bool sgn)
	{
		const __m256i sat0 = _mm256_set1_epi8(static_cast<char>(th0 - 1));
		const __m256i sat1 = _mm256_set1_epi8(static_cast<char>(th1 - 1));
		const __m256i rgb_mask = _mm256_set1_epi32(0x00ffffff);
		const __m256i alpha40 = _mm256_set1_epi32(0x40000000);
		const __m256i sign = _mm256_set1_epi32(sgn ? 0x808080 : 0);
		for (u32 i = 0; i < 256 * 4; i += 32)
		{
			__m256i px = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pixels + i));
			const __m256i below0 = CSCBelow<Mode0>(px, sat0, rgb_mask);
			const __m256i below1 = _mm256_andnot_si256(below0, CSCBelow<Mode1>(px, sat1, rgb_mask));
			px = _mm256_blendv_epi8(px, _mm256_or_si256(_mm256_and_si256(px, rgb_mask), alpha40), below1);
			px = _mm256_andnot_si256(below0, px);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(pixels + i), _mm256_xor_si256(px, sign));
		}
	}

	AVX2_TARGET void CSCThresholdSign(void* rgba, u32 th0, u32 th1, bool sgn)
	{
		auto* pixels = static_cast<u8*>(rgba);
		const int m0 = th0 == 0 ? 0 : (th0 >= 256 ? 2 : 1);
		const int m1 = th1 == 0 ? 0 : (th1 >= 256 ? 2 : 1);
		switch (m0 * 3 + m1)
		{
#define CSC_CASE(a, b) case (a) * 3 + (b): CSCThresholdSignLoop<a, b>(pixels, th0, th1, sgn); break;
			CSC_CASE(0, 0) CSC_CASE(0, 1) CSC_CASE(0, 2)
			CSC_CASE(1, 0) CSC_CASE(1, 1) CSC_CASE(1, 2)
			CSC_CASE(2, 0) CSC_CASE(2, 1) CSC_CASE(2, 2)
#undef CSC_CASE
		}
	}

	// 16 bytes -> 16 words per VPMOVZXBW ymm. bytes must be a multiple of 16.
	AVX2_TARGET void IPUExpandU8ToU16(const u8* src, u16* dst, u32 bytes)
	{
		for (u32 i = 0; i < bytes; i += 16)
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
	}

	// One pixel per YMM against the 16 CLUT entries; key = distance << 4 | index (max 2883 << 4 fits in u16),
	// so the unsigned minimum is the lowest index among the closest entries.
	AVX2_TARGET void VQ(const void* rgb16, const void* clut, u8* indx4)
	{
		const auto* src = static_cast<const u16*>(rgb16);
		const __m256i c = _mm256_loadu_si256(static_cast<const __m256i*>(clut));
		const __m256i five = _mm256_set1_epi16(31);
		const __m256i cr = _mm256_and_si256(c, five);
		const __m256i cg = _mm256_and_si256(_mm256_srli_epi16(c, 5), five);
		const __m256i cb = _mm256_and_si256(_mm256_srli_epi16(c, 10), five);
		const __m256i index = _mm256_set_epi16(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
		const auto closest = [&](u16 pixel) AVX2_TARGET {
			const __m256i p = _mm256_set1_epi16(static_cast<short>(pixel));
			const __m256i dr = _mm256_sub_epi16(_mm256_and_si256(p, five), cr);
			const __m256i dg = _mm256_sub_epi16(_mm256_and_si256(_mm256_srli_epi16(p, 5), five), cg);
			const __m256i db = _mm256_sub_epi16(_mm256_and_si256(_mm256_srli_epi16(p, 10), five), cb);
			const __m256i dist = _mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(dr, dr), _mm256_mullo_epi16(dg, dg)),
				_mm256_mullo_epi16(db, db));
			const __m256i keys = _mm256_or_si256(_mm256_slli_epi16(dist, 4), index);
			const __m128i m = _mm_min_epu16(_mm256_castsi256_si128(keys), _mm256_extracti128_si256(keys, 1));
			return static_cast<u32>(_mm_cvtsi128_si32(_mm_minpos_epu16(m))) & 15;
		};
		for (u32 n = 0; n < 128; n++)
			indx4[n] = static_cast<u8>(closest(src[n * 2 + 1]) << 4 | closest(src[n * 2]));
	}

	// IPU RGB32 -> RGB16 with optional dither, 16 pixels per row as two YMM. Fields are taken the
	// AVX-512 way (>>3, mask, PMADDUBSW {1,32}, PMADDWD {1,1024}) but without VPMULTISHIFTQB; alpha == 0x40
	// is a dword compare. Needs proper testing against the scalar reference on real FMV/dither content.
	AVX2_TARGET void IPUDither(const void* rgb32, void* rgb16, bool dte)
	{
		const __m256i mask = _mm256_set1_epi32(0x001f1f1f);
		const __m256i weight1 = _mm256_set1_epi16(0x2001);
		const __m256i weight2 = _mm256_set1_epi32(0x04000001);
		const __m256i alpha_value = _mm256_set1_epi32(0x40);
		const __m256i alpha_bit = _mm256_set1_epi32(0x8000);
		const auto* src = static_cast<const u8*>(rgb32);
		auto* dst = static_cast<u8*>(rgb16);
		const auto convert = [&](__m256i px) AVX2_TARGET {
			const __m256i fields = _mm256_and_si256(_mm256_srli_epi32(px, 3), mask);
			const __m256i rgb = _mm256_madd_epi16(_mm256_maddubs_epi16(fields, weight1), weight2);
			const __m256i alpha = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32(px, 24), alpha_value), alpha_bit);
			return _mm256_or_si256(rgb, alpha);
		};
		for (u32 row = 0; row < 16; row++)
		{
			__m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + row * 64));
			__m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + row * 64 + 32));
			if (dte)
			{
				const __m256i add = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(s_ipu_dither_add[row & 3])));
				const __m256i sub = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(s_ipu_dither_sub[row & 3])));
				p0 = _mm256_subs_epu8(_mm256_adds_epu8(p0, add), sub);
				p1 = _mm256_subs_epu8(_mm256_adds_epu8(p1, add), sub);
			}
			// Values are <= 0xffff, so the unsigned-saturating pack is exact; it interleaves the 128-bit lanes.
			const __m256i packed = _mm256_packus_epi32(convert(p0), convert(p1));
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + row * 32), _mm256_permute4x64_epi64(packed, 0xd8));
		}
	}

	// Same arithmetic as yuv2rgb_sse2 with the two luma rows of a chroma row in one YMM (one row per 128-bit
	// lane; both rows share Cb/Cr, which are broadcast to both lanes). Needs proper testing in FMV games.
	AVX2_TARGET void YUVToRGB(const u8* y, const u8* cb, const u8* cr, void* rgba)
	{
		const __m256i c_bias = _mm256_set1_epi8(static_cast<char>(128));
		const __m256i y_bias = _mm256_set1_epi8(16);
		const __m256i y_mask = _mm256_set1_epi16(static_cast<short>(0xFF00));
		const __m256i round_1bit = _mm256_set1_epi16(1);
		const __m256i zero = _mm256_setzero_si256();
		const __m256i y_coefficient = _mm256_set1_epi16(0x95 << 2);
		const __m256i gcr_coefficient = _mm256_set1_epi16(static_cast<short>(static_cast<u16>(-0x68) << 2));
		const __m256i gcb_coefficient = _mm256_set1_epi16(static_cast<short>(static_cast<u16>(-0x32) << 2));
		const __m256i rcr_coefficient = _mm256_set1_epi16(0xcc << 2);
		const __m256i bcb_coefficient = _mm256_set1_epi16(0x102 << 2);
		auto* output = static_cast<u8*>(rgba);
		for (u32 n = 0; n < 8; n++)
		{
			// (Cb - 128) << 8 and (Cr - 128) << 8 for chroma 0..7, in both lanes.
			__m256i cbv = _mm256_xor_si256(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb + n * 8))), c_bias);
			__m256i crv = _mm256_xor_si256(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cr + n * 8))), c_bias);
			cbv = _mm256_unpacklo_epi8(zero, cbv);
			crv = _mm256_unpacklo_epi8(zero, crv);
			const __m256i rc = _mm256_mulhi_epi16(crv, rcr_coefficient);
			const __m256i gc = _mm256_adds_epi16(_mm256_mulhi_epi16(crv, gcr_coefficient), _mm256_mulhi_epi16(cbv, gcb_coefficient));
			const __m256i bc = _mm256_mulhi_epi16(cbv, bcb_coefficient);

			// Rows 2n (lane 0) and 2n + 1 (lane 1) are contiguous in Y.
			__m256i yv = _mm256_subs_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + n * 32)), y_bias);
			const __m256i y_even = _mm256_mulhi_epu16(_mm256_slli_epi16(yv, 8), y_coefficient);
			const __m256i y_odd = _mm256_mulhi_epu16(_mm256_and_si256(yv, y_mask), y_coefficient);

			const auto channel = [&](__m256i c) AVX2_TARGET {
				const __m256i even = _mm256_srai_epi16(_mm256_add_epi16(_mm256_adds_epi16(c, y_even), round_1bit), 1);
				const __m256i odd = _mm256_srai_epi16(_mm256_add_epi16(_mm256_adds_epi16(c, y_odd), round_1bit), 1);
				const __m256i packed = _mm256_packus_epi16(even, odd);
				return _mm256_unpacklo_epi8(packed, _mm256_shuffle_epi32(packed, _MM_SHUFFLE(3, 2, 3, 2)));
			};
			const __m256i r = channel(rc);
			const __m256i g = channel(gc);
			const __m256i b = channel(bc);

			const __m256i rg_l = _mm256_unpacklo_epi8(r, g);
			const __m256i ba_l = _mm256_unpacklo_epi8(b, c_bias);
			const __m256i rg_h = _mm256_unpackhi_epi8(r, g);
			const __m256i ba_h = _mm256_unpackhi_epi8(b, c_bias);
			const __m256i out[4] = {
				_mm256_unpacklo_epi16(rg_l, ba_l), _mm256_unpackhi_epi16(rg_l, ba_l),
				_mm256_unpacklo_epi16(rg_h, ba_h), _mm256_unpackhi_epi16(rg_h, ba_h)};
			u8* row0 = output + n * 128;
			u8* row1 = row0 + 64;
			for (int k = 0; k < 4; k++)
			{
				_mm_storeu_si128(reinterpret_cast<__m128i*>(row0 + k * 16), _mm256_castsi256_si128(out[k]));
				_mm_storeu_si128(reinterpret_cast<__m128i*>(row1 + k * 16), _mm256_extracti128_si256(out[k], 1));
			}
		}
	}

	AVX2_TARGET void UnpackV4(void* dst, const void* source, u32 count, u32 format, bool is_unsigned)
	{
		auto* output = static_cast<u8*>(dst);
		const auto* input = static_cast<const u8*>(source);
		while (count >= 2)
		{
			__m256i value;
			if (format == 0xc)
			{
				value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
				input += 32;
			}
			else if (format == 0xd)
			{
				const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
				value = is_unsigned ? _mm256_cvtepu16_epi32(packed) : _mm256_cvtepi16_epi32(packed);
				input += 16;
			}
			else
			{
				const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
				value = is_unsigned ? _mm256_cvtepu8_epi32(packed) : _mm256_cvtepi8_epi32(packed);
				input += 8;
			}
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(output), value);
			output += 32;
			count -= 2;
		}
		if (count)
		{
			__m128i value;
			if (format == 0xc)
			{
				value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
			}
			else if (format == 0xd)
			{
				value = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
				value = is_unsigned ? _mm_cvtepu16_epi32(value) : _mm_cvtepi16_epi32(value);
			}
			else
			{
				value = _mm_loadu_si32(input);
				value = is_unsigned ? _mm_cvtepu8_epi32(value) : _mm_cvtepi8_epi32(value);
			}
			_mm_storeu_si128(reinterpret_cast<__m128i*>(output), value);
		}
	}
	// VIF unpack formats S-32/16/8 (0..2), V2-32/16/8 (4..6) and V3-32/16/8 (8..10) for contiguous
	// uploads (no mask, no mode, cl == wl), without per-vector calls into the SSE
	// unpackers. Mirrors VifUnpackSSE_Base::xUPK_* with IsAligned == true and UnpkLoopIteration = min(cl, 3):
	//  - S and V2 take every vector straight from the stream. The generic code reaches the same result only
	//    for wl <= 4 (S) / wl <= 2 (V2) and a cycle starting at cl == 0; the caller guarantees that.
	//  - V3 keeps W (the next element, over-read exactly like the generic code) only on some iterations:
	//    V3-32/V3-8 when iteration == 1, V3-16 when iteration is odd; otherwise W = 0. `cl` is the cycle
	//    position of the first vector and `wl` the cycle length (>= 1).
	// Needs proper testing on VIF-heavy titles.
	template <u32 Format, bool Unsigned>
	AVX2_TARGET static void UnpackSVLoop(u8* output, const u8* input, u32 count, u32 cl, u32 wl)
	{
		if constexpr (Format == 1 || Format == 2 || Format == 5 || Format == 6)
		{
			// Expand four S or V2 vectors from a single bounded load. The final
			// dword permutations replicate X or XY into each 128-bit VU vector.
			constexpr bool pair = Format >= 4;
			constexpr bool half = (Format & 3) == 1;
			constexpr u32 stride = (pair ? 2 : 1) * (half ? 2 : 1);
			const uptr src = reinterpret_cast<uptr>(input);
			const uptr dst = reinterpret_cast<uptr>(output);
			if (src - dst >= count * 16 && dst - src >= count * stride)
			{
				const __m256i lo = pair ? _mm256_setr_epi32(0, 1, 0, 1, 2, 3, 2, 3) : _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
				const __m256i hi = pair ? _mm256_setr_epi32(4, 5, 4, 5, 6, 7, 6, 7) : _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
				while (count >= 4)
				{
					__m128i packed = _mm_setzero_si128();
					std::memcpy(&packed, input, 4 * stride);
					__m256i values;
					if constexpr (half)
						values = Unsigned ? _mm256_cvtepu16_epi32(packed) : _mm256_cvtepi16_epi32(packed);
					else
						values = Unsigned ? _mm256_cvtepu8_epi32(packed) : _mm256_cvtepi8_epi32(packed);
					_mm256_storeu_si256(reinterpret_cast<__m256i*>(output), _mm256_permutevar8x32_epi32(values, lo));
					_mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 32), _mm256_permutevar8x32_epi32(values, hi));
					input += 4 * stride;
					output += 64;
					count -= 4;
				}
			}
		}
		const __m128i zero = _mm_setzero_si128();
		for (u32 i = 0; i < count; i++)
		{
			const u32 iteration = cl < 3 ? cl : 3;
			__m128i value;
			if constexpr (Format == 0)
			{
				value = _mm_castps_si128(_mm_broadcast_ss(reinterpret_cast<const float*>(input)));
				input += 4;
			}
			else if constexpr (Format == 1)
			{
				u16 raw;
				std::memcpy(&raw, input, sizeof(raw));
				value = _mm_set1_epi32(Unsigned ? static_cast<s32>(raw) : static_cast<s16>(raw));
				input += 2;
			}
			else if constexpr (Format == 2)
			{
				s32 element = Unsigned ? *input : static_cast<s8>(*input);
				value = _mm_set1_epi32(element);
				input += 1;
			}
			else if constexpr (Format == 4)
			{
				const __m128i pair = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
				value = _mm_blend_epi32(_mm_shuffle_epi32(pair, 0x44), zero, 8);
				input += 8;
			}
			else if constexpr (Format == 5)
			{
				const __m128i pair = _mm_loadu_si32(input);
				value = _mm_shuffle_epi32(Unsigned ? _mm_cvtepu16_epi32(pair) : _mm_cvtepi16_epi32(pair), 0x44);
				input += 4;
			}
			else if constexpr (Format == 6)
			{
				u16 raw;
				std::memcpy(&raw, input, sizeof(raw));
				const __m128i pair = _mm_cvtsi32_si128(raw);
				value = _mm_shuffle_epi32(Unsigned ? _mm_cvtepu8_epi32(pair) : _mm_cvtepi8_epi32(pair), 0x44);
				input += 2;
			}
			else if constexpr (Format == 8)
			{
				value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
				if (iteration != 1)
					value = _mm_blend_epi32(value, zero, 8);
				input += 12;
			}
			else if constexpr (Format == 9)
			{
				const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
				value = Unsigned ? _mm_cvtepu16_epi32(packed) : _mm_cvtepi16_epi32(packed);
				if (!(iteration & 1))
					value = _mm_blend_epi32(value, zero, 8);
				input += 6;
			}
			else
			{
				const __m128i packed = _mm_loadu_si32(input);
				value = Unsigned ? _mm_cvtepu8_epi32(packed) : _mm_cvtepi8_epi32(packed);
				if (iteration != 1)
					value = _mm_blend_epi32(value, zero, 8);
				input += 3;
			}
			_mm_storeu_si128(reinterpret_cast<__m128i*>(output), value);
			output += 16;
			if (++cl >= wl)
				cl = 0;
		}
	}

	// format is the low four bits of the UNPACK command (0..2, 4..6, 8..10).
	AVX2_TARGET void UnpackSV(void* dst, const void* source, u32 count, u32 format, bool is_unsigned, u32 cl, u32 wl)
	{
		auto* output = static_cast<u8*>(dst);
		const auto* input = static_cast<const u8*>(source);
#define SV_CASE(f) case f: if (is_unsigned) UnpackSVLoop<f, true>(output, input, count, cl, wl); else UnpackSVLoop<f, false>(output, input, count, cl, wl); break;
		switch (format)
		{
			SV_CASE(0) SV_CASE(1) SV_CASE(2)
			SV_CASE(4) SV_CASE(5) SV_CASE(6)
			SV_CASE(8) SV_CASE(9) SV_CASE(10)
		}
#undef SV_CASE
	}
} // namespace InterpreterAVX2

namespace InterpreterAVXVNNI
{
	// Pack 5-bit RGB as scaled bytes [4R, 4G, 4B, 0]. Absolute differences fit in a signed byte.
	AVX_VNNI_TARGET static __m256i PackColors(__m128i values)
	{
		const __m256i colors = _mm256_cvtepu16_epi32(values);
		const __m256i red = _mm256_slli_epi32(_mm256_and_si256(colors, _mm256_set1_epi32(31)), 2);
		const __m256i green = _mm256_slli_epi32(_mm256_and_si256(colors, _mm256_set1_epi32(31 << 5)), 5);
		const __m256i blue = _mm256_slli_epi32(_mm256_and_si256(colors, _mm256_set1_epi32(31 << 10)), 8);
		return _mm256_or_si256(_mm256_or_si256(red, green), blue);
	}

	AVX_VNNI_TARGET static u32 FindClosest(u32 pixel, __m256i colors0, __m256i colors1, __m256i indices0, __m256i indices1)
	{
		const __m256i p = _mm256_set1_epi32(((pixel & 31) << 2) | ((pixel & (31 << 5)) << 5) | ((pixel & (31 << 10)) << 8));
		const __m256i d0 = _mm256_abs_epi8(_mm256_sub_epi8(p, colors0));
		const __m256i d1 = _mm256_abs_epi8(_mm256_sub_epi8(p, colors1));
		// Each dot product adds 16 times the RGB distance to the index, preserving the first entry on ties.
		const __m256i keys = _mm256_packus_epi32(
			_mm256_dpbusd_avx_epi32(indices0, d0, d0), _mm256_dpbusd_avx_epi32(indices1, d1, d1));
		const __m128i min_keys = _mm_min_epu16(_mm256_castsi256_si128(keys), _mm256_extracti128_si256(keys, 1));
		return static_cast<u32>(_mm_cvtsi128_si32(_mm_minpos_epu16(min_keys))) & 15;
	}

	// Needs proper testing against games that use IPU VQ.
	AVX_VNNI_TARGET void VQ(const void* rgb16, const void* clut, u8* indx4)
	{
		const auto* pixels = static_cast<const u16*>(rgb16);
		const auto* palette = static_cast<const __m128i*>(clut);
		const __m256i colors0 = PackColors(_mm_loadu_si128(palette));
		const __m256i colors1 = PackColors(_mm_loadu_si128(palette + 1));
		const __m256i indices0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
		const __m256i indices1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
		for (u32 i = 0; i < 128; ++i)
		{
			const u32 lo = FindClosest(pixels[i * 2], colors0, colors1, indices0, indices1);
			const u32 hi = FindClosest(pixels[i * 2 + 1], colors0, colors1, indices0, indices1);
			indx4[i] = static_cast<u8>((hi << 4) | lo);
		}
	}
} // namespace InterpreterAVXVNNI
