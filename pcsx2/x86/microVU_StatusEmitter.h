// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/emitter/x86emitter.h"

namespace VUStatusEmitter
{
	using namespace x86Emitter;

	inline constexpr u32 nibbleMask = 0x8888;

	// Ft contains the broadcast W component. As in _vuCLIP, raising |W|
	// to the largest denormal rejects all denormal inputs in both directions.
	inline void Clip(const xRegister32& result, const xRegisterSSE& fs, const xRegisterSSE& ft,
		const xRegisterSSE& neg, const xIndirect128& abs_mask, const xIndirect128& mantissa,
		const xIndirect128& sign)
	{
		xPAND(ft, abs_mask);
		xPMAX.SD(ft, mantissa);
		xPXOR(neg, fs, sign);
		xPCMP.GTD(fs, ft);
		xPCMP.GTD(neg, ft);
		xPBLEND.W(fs, neg, 0xaa);
		xPACK.SSWB(fs, fs);
		xPMOVMSKB(result, fs);
		xAND(result, 0x3f);
	}

	// Bit 3 of each nibble becomes the OR of its four original bits. The
	// largest per-nibble sum is 14, so there is no carry between lanes.
	inline void Reduce(const xRegister32& dst, const xRegister32& src)
	{
		xMOV(dst, src);
		xAND(dst, 0x7777);
		xADD(dst, 0x7777);
		xOR(dst, src);
	}

	inline void Normalize(const xRegister32& dst, const xRegister32& src,
		bool fastPext, const xIndirect32& mask)
	{
		Reduce(dst, src);
		if (fastPext)
			xPEXT(dst, dst, mask);
		else
		{
			xAND(dst, nibbleMask);
			xMUL(dst, dst, 0x249);
			xSHR(dst, 12);
			xAND(dst, 0xf);
		}
		xROR(xRegister8(dst), 2);
		// Shift first so the mask fits a sign-extended imm8.
		xSHR(src, 14);
		xAND(src, -4);
		xOR(dst, src);
	}

	inline void Expand(const xRegister32& reg, const xRegister32& tmp)
	{
		// Rotate sticky Z/S to bits 0..1, then scatter them to 3..4,
		// current Z/S to 11..12 and the remaining eight status bits to 16..25.
		xROL(xRegister8(reg), 2);
		xMOV(tmp, 0x03cf1818);
		xPDEP(reg, reg, tmp);
	}
}
