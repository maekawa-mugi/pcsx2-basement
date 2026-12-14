// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/emitter/x86emitter.h"
#include <array>

namespace EEVectorEmitter
{
	using namespace x86Emitter;

	// PPACH and PPACB select the even elements of T below those of S.
	// With only one distinct nonzero source, PSHUFB can form both halves.
	struct alignas(16) PackMask
	{
		std::array<u8, 16> bytes{};
		constexpr PackMask(bool halfwords, bool low, bool high)
		{
			for (unsigned i = 0; i < 16; i++)
			{
				const unsigned j = i & 7;
				const unsigned index = 2 * j - (halfwords ? (j & 1) : 0);
				bytes[i] = (i < 8 ? low : high) ? static_cast<u8>(index) : 0x80;
			}
		}
	};

	inline constexpr PackMask packMasks[2][4] = {
		{{false, false, false}, {false, true, false}, {false, false, true}, {false, true, true}},
		{{true, false, false}, {true, true, false}, {true, false, true}, {true, true, true}}};

	inline void PackSingle(const xRegisterSSE& dst, const xRegisterSSE& src, const xIndirect128& mask)
	{
		if (use_avx)
			xPSHUF.B(dst, src, mask);
		else
		{
			xMOVDQA(dst, src);
			xPSHUF.B(dst, mask);
		}
	}

	// PPACW selects T0,T2,S0,S2 without converting the integer bits.
	inline void PackWords(const xRegisterSSE& dst, const xRegisterSSE& s, const xRegisterSSE& t)
	{
		if (!use_avx && dst.GetId() == s.GetId() && dst.GetId() != t.GetId())
		{
			// Destructive SSE would overwrite S before reading it.
			xSHUF.PS(dst, t, 0x88);
			xPSHUF.D(dst, dst, 0x4e);
		}
		else
			xSHUF.PS(dst, t, s, 0x88);
	}

	inline void LoadI(const xRegisterSSE& dst, const xIndirect32& src, bool scalar)
	{
		if (!scalar && use_avx)
			xVBROADCASTSS(dst, src);
		else
		{
			xMOVSSZX(dst, src);
			if (!scalar)
				xSHUF.PS(dst, dst, 0);
		}
	}

	inline void LoadI(const xRegisterSSE& dst, const xRegister32& src, bool scalar)
	{
		if (!scalar && avx512.HasCore())
			xVPBROADCASTD(dst, src);
		else
		{
			xMOVDZX(dst, src);
			if (!scalar)
				xSHUF.PS(dst, dst, 0);
		}
	}
} // namespace EEVectorEmitter
