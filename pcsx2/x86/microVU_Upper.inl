// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/MultiISA.h"

// Private ABI shared only by generated upper-FMAC kernels and their emitters.
struct VuSoftFmacJitResult
{
	u32 value[4];
	u32 mac_flags;
	u32 status_flags; // Four-bit status nibble.
	u32 mul_stage_status_flags; // Four-bit product-status nibble.
	u32 sticky_status_flags; // OR of the two four-bit status nibbles.
	u32 acc_overflow_mask;
};
static_assert(sizeof(VuSoftFmacJitResult) == 9 * sizeof(u32));

//------------------------------------------------------------------
// mVUupdateFlags() - Updates status/mac flags
//------------------------------------------------------------------

#define AND_XYZW ((_XYZW_SS && modXYZW) ? (1) : (mFLAG.doFlag ? (_X_Y_Z_W) : (s_vu_soft_lane_mask[_X_Y_Z_W])))
#define ADD_XYZW ((_XYZW_SS && modXYZW) ? (_X ? 3 : (_Y ? 2 : (_Z ? 1 : 0))) : 0)
#define SHIFT_XYZW(gprReg) \
	do { \
		if (_XYZW_SS && modXYZW && !_W) \
		{ \
			xSHL(gprReg, ADD_XYZW); \
		} \
	} while (0)


alignas(16) const u32 sse4_compvals[2][4] = {
	{0x7f7fffff, 0x7f7fffff, 0x7f7fffff, 0x7f7fffff}, //1111
	{0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff}, //1111
};

// The constants the SoftFloat fast paths use most, in one 256-byte block. microVU micro mode keeps
// RDATAPTR (rbp) at its middle (s_vu_soft_hot_base) and emits these operands as [rbp+disp8], 3 bytes
// shorter than [rbx+disp32]: the VU1 thread is bound by legacy decode, so code bytes are its speed.
// Everything must stay within -128..+127 of the middle. Needs proper testing.
// The 128 bytes after that window hold constants used (almost) only by EVEX instructions, whose
// disp8 is scaled by 16 and still reaches them from rbp: 3 bytes shorter than their old disp32.
// Slot choice came from perf-weighted operand counts of the hot VU1 blocks in Katamari and MGS3.
struct alignas(64) VuSoftHotConstants
{
	u32 abs[4];
	u32 hidden_bit[4];
	u32 zero[4];
	u32 sign[4];
	u32 exp_mask[4];
	u32 max_safe[4];
	u32 exp_field[4]; // VEX VPAND (MGS3: ~4900 hot sites)
	u32 max_finite[4];
	u32 mantissa[4];
	u32 float_one[4];
	u32 one[4];
	u32 exp_24[4];
	u32 low_16[4];
	u32 borrow_limit[4];
	u32 exp_33[4];
	u32 status_current_bits; // PDEP masks of mVUemitSoftSFlagWriteback
	u32 status_sticky_bits;
	u32 unused[2];
	// EVEX-reachable extension (rbp+128 .. rbp+255).
	u32 safe_range_biased_max[4];
	u32 exp_field_253[4];
	u32 exp_255[4];
	u32 exp_sum_380[4]; // Ea + Eb > 380: the product exponent before normalisation is at least 254.
	u32 all_ones[4];
	u32 finite_range_biased_max[4];
	u32 exp_sum_382[4]; // Ea + Eb - 127 == 255: a PS2 product overflows only on a mantissa carry
	u32 exp_sum_128[4]; // Ea + Eb < 128: the PS2 product may underflow
};
static_assert(sizeof(VuSoftHotConstants) == 384);
alignas(64) static constexpr VuSoftHotConstants s_vu_soft_hot = {
	{0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff},
	{0x800000, 0x800000, 0x800000, 0x800000},
	{0, 0, 0, 0},
	{0x80000000, 0x80000000, 0x80000000, 0x80000000},
	{0xff, 0xff, 0xff, 0xff},
	{0x7f7ffffe, 0x7f7ffffe, 0x7f7ffffe, 0x7f7ffffe},
	{0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000},
	{0x7f7fffff, 0x7f7fffff, 0x7f7fffff, 0x7f7fffff},
	{0x7fffff, 0x7fffff, 0x7fffff, 0x7fffff},
	{0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000},
	{1, 1, 1, 1},
	{24, 24, 24, 24},
	{0xffff, 0xffff, 0xffff, 0xffff},
	{0x7fff, 0x7fff, 0x7fff, 0x7fff},
	{33, 33, 33, 33},
	0x00031800, // current 0,1,2,3 -> 11,12,16,17
	0x00c00018, // sticky 0,1,2,3 -> 3,4,22,23
	{},
	{0xfefffffe, 0xfefffffe, 0xfefffffe, 0xfefffffe},
	{0x7e800000, 0x7e800000, 0x7e800000, 0x7e800000},
	{255, 255, 255, 255},
	{380, 380, 380, 380},
	{0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff},
	{0xfeffffff, 0xfeffffff, 0xfeffffff, 0xfeffffff},
	{382, 382, 382, 382},
	{128, 128, 128, 128},
};
static const void* const s_vu_soft_hot_base = reinterpret_cast<const u8*>(&s_vu_soft_hot) + 128;

alignas(4) static constexpr u32 s_vu_soft_truncate_mxcsr = 0x7f80;
alignas(4) static constexpr u32 s_vu_soft_truncate_daz_ftz_mxcsr = 0xffc0;
static constexpr const u32 (&s_vu_soft_zero)[4] = s_vu_soft_hot.zero;
static constexpr const u32 (&s_vu_soft_one)[4] = s_vu_soft_hot.one;
static constexpr const u32 (&s_vu_soft_exp_24)[4] = s_vu_soft_hot.exp_24;
static constexpr const u32 (&s_vu_soft_exp_33)[4] = s_vu_soft_hot.exp_33;
static constexpr const u32 (&s_vu_soft_exp_255)[4] = s_vu_soft_hot.exp_255;
static constexpr const u32 (&s_vu_soft_all_ones)[4] = s_vu_soft_hot.all_ones;
static constexpr const u32 (&s_vu_soft_sign)[4] = s_vu_soft_hot.sign;
static constexpr const u32 (&s_vu_soft_abs)[4] = s_vu_soft_hot.abs;
static constexpr const u32 (&s_vu_soft_max_finite)[4] = s_vu_soft_hot.max_finite;
static constexpr const u32 (&s_vu_soft_max_safe)[4] = s_vu_soft_hot.max_safe;
static constexpr const u32 (&s_vu_soft_exp_sum_380)[4] = s_vu_soft_hot.exp_sum_380;
static constexpr const u32 (&s_vu_soft_exp_sum_382)[4] = s_vu_soft_hot.exp_sum_382;
static constexpr const u32 (&s_vu_soft_exp_sum_128)[4] = s_vu_soft_hot.exp_sum_128;
// For an absolute float encoding x, adding exp_field (0x7f800000) folds
// (x - hidden_bit) ^ sign into one wrapping dword operation. A signed compare
// against the biased maximum then rejects either end of the normal range.
static constexpr const u32 (&s_vu_soft_safe_range_biased_max)[4] = s_vu_soft_hot.safe_range_biased_max;
static constexpr const u32 (&s_vu_soft_finite_range_biased_max)[4] = s_vu_soft_hot.finite_range_biased_max;
static constexpr const u32 (&s_vu_soft_exp_field)[4] = s_vu_soft_hot.exp_field;
static constexpr const u32 (&s_vu_soft_exp_field_253)[4] = s_vu_soft_hot.exp_field_253;
static constexpr const u32 (&s_vu_soft_exp_mask)[4] = s_vu_soft_hot.exp_mask;
static constexpr const u32 (&s_vu_soft_mantissa)[4] = s_vu_soft_hot.mantissa;
// PS2 Booth recoding reads only bits -1..15 of the second (Ft) mantissa: with those zero every
// partial product is zero and the full product has bit 15 clear, so MUL needs no correction
// (the broadcast paths already test this; avx512-validation EE closed forms show the same rule).
static constexpr const u32 (&s_vu_soft_low_16)[4] = s_vu_soft_hot.low_16;
static constexpr const u32 (&s_vu_soft_hidden_bit)[4] = s_vu_soft_hot.hidden_bit;
static constexpr const u32 (&s_vu_soft_float_one)[4] = s_vu_soft_hot.float_one;
static constexpr const u32 (&s_vu_soft_borrow_limit)[4] = s_vu_soft_hot.borrow_limit;
alignas(16) static constexpr u8 s_vu_soft_lane_mask[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
alignas(16) static constexpr u8 s_vu_soft_booth_decode_bytes[16] = {0, 1, 1, 2, 0x12, 0x11, 0x11, 0};
alignas(16) static constexpr u32 s_vu_soft_magnitude[4] = {7, 7, 7, 7};
alignas(16) static constexpr u32 s_vu_soft_booth_magnitude[4] = {3, 3, 3, 3};
alignas(16) static constexpr u32 s_vu_soft_bit_15[4] = {0x8000, 0x8000, 0x8000, 0x8000};
alignas(16) static constexpr u32 s_vu_soft_bit_11[4] = {0x800, 0x800, 0x800, 0x800};
alignas(16) static constexpr u32 s_vu_soft_bit_10[4] = {0x400, 0x400, 0x400, 0x400};
alignas(16) static constexpr u32 s_vu_soft_low_11_mask[4] = {~0x7ffu, ~0x7ffu, ~0x7ffu, ~0x7ffu};
alignas(16) static constexpr u32 s_vu_soft_low_12_mask[4] = {~0xfffu, ~0xfffu, ~0xfffu, ~0xfffu};
alignas(16) static constexpr u32 s_vu_soft_low_15_mask[4] = {~0x7fffu, ~0x7fffu, ~0x7fffu, ~0x7fffu};
alignas(16) static constexpr auto s_vu_soft_x86_lane_masks = [] {
	std::array<std::array<u32, 4>, 16> masks = {};
	for (u32 mask = 0; mask < masks.size(); mask++)
	{
		for (u32 lane = 0; lane < 4; lane++)
			masks[mask][lane] = (mask & (1u << lane)) ? 0xffffffffu : 0;
	}
	return masks;
}();
// Note: If modXYZW is true, then it adjusts XYZW for Single Scalar operations
static void mVUupdateFlags(mV, const xmm& reg, const xmm& regT1in = xEmptyReg, const xmm& regT2in = xEmptyReg, bool modXYZW = 1)
{
	const x32& mReg = gprT1;
	const x32& sReg = getFlagReg(sFLAG.write);
	bool regT1b = regT1in.IsEmpty(), regT2b = false;

	//SysPrintf("Status = %d; Mac = %d\n", sFLAG.doFlag, mFLAG.doFlag);
	if (!sFLAG.doFlag && !mFLAG.doFlag)
		return;
#ifndef mVUprofileProg
	mVU.profiler.Count(sFLAG.doFlag ? (mFLAG.doFlag ? "~flags_sm" : "~flags_s") : "~flags_m");
#endif

	// AVX-512: classify zero/sign lanes into k1/k2 instead of CMPEQPS into a vector
	// temporary, which saves an allocation (and possible VF eviction) per flag update.
	// The legacy overflow check still needs the vector temporary. Needs proper testing.
	// SoftFloat keeps k1-k5 as its own scratch, so it stays on the legacy sequence.
	// PCSX2_AVX512_NO_KFLAGS=1 keeps the legacy sequence for A/B testing.
	static const bool kFlagsDisabled = [] {
		const char* env = std::getenv("PCSX2_AVX512_NO_KFLAGS");
		return env && env[0] == '1';
	}();
	const bool useK = x86Emitter::avx512.HasCore() && !kFlagsDisabled && !CHECK_VU_SOFT(mVU.index) &&
		!(sFLAG.doFlag && CHECK_VUOVERFLOWHACK);
	if (useK)
		regT1b = false;
	static const bool ymmFlagsDisabled = [] {
		const char* env = std::getenv("PCSX2_VU_NO_YMMFLAGS");
		return env && env[0] == '1';
	}();
	const xmm regT1 = useK ? xEmptyReg : (regT1b ? mVU.regAlloc->allocReg() : regT1in);

	xmm regT2 = reg;
	if ((mFLAG.doFlag && !(_XYZW_SS && modXYZW)))
	{
		regT2 = regT2in;
		if (regT2.IsEmpty())
		{
			regT2 = mVU.regAlloc->allocReg();
			regT2b = true;
		}
		xPSHUF.D(regT2, reg, 0x1B); // Flip wzyx to xyzw
	}
	else
		regT2 = reg;

	if (sFLAG.doFlag)
	{
		mVUallocSFLAGa(sReg, sFLAG.lastWrite); // Get Prev Status Flag
		if (sFLAG.doNonSticky)
			xAND(sReg, 0xfffc00ff); // Clear O,U,S,Z flags
	}

	//-------------------------Check for Signed flags------------------------------

	if (useK)
	{
		// CMPEQPS against zero honours MXCSR.DAZ, so denormals count as zero when it is set.
		const FPControlRegister fpcr = isCOP2 ? EmuConfig.Cpu.FPUFPCR :
			(mVU.index ? EmuConfig.Cpu.VU1FPCR : EmuConfig.Cpu.VU0FPCR);
		const u8 zeroClass = 0x06 | (fpcr.GetDenormalsAreZero() ? 0x20 : 0x00); // +0, -0 (, denormal)
		xVFPCLASSPS(k1, regT2, zeroClass);
		// Sign bits via MOVMSKPS (1 instruction vs VPMOVD2M+KMOVW); needs a legacy-encodable register.
		if (regT2.IsEVEXHigh())
		{
			xVPMOVD2M(k2, regT2);
			xKMOVW(mReg, k2);
		}
		else
			xMOVMSKPS(mReg, regT2);
		xKMOVW(gprT2, k1);
		xSHL(mReg, 4);
		xOR(mReg, gprT2);
		// MOVMSKPS / VFPCLASSPS only produce 4 lanes, so the mask is a no-op for full XYZW.
		if (AND_XYZW != 0xf)
			xAND(mReg, AND_XYZW | (AND_XYZW << 4)); // Sign bits in 4-7, zero bits in 0-3
	}
	else if (x86Emitter::use_avx && !CHECK_VU_SOFT(mVU.index) && !ymmFlagsDisabled)
	{
		// AVX2 hosts without the AVX-512 mask path: zero flags in the low YMM half, the values in the high half, and one
		// VMOVMSKPS gives (sign << 4) | zero directly instead of two MOVMSKPS + SHL + OR. Leaves the upper half of regT1 dirty.
		// PCSX2_VU_NO_YMMFLAGS=1 keeps the old sequence. Needs proper testing.
		xXOR.PS(regT1, regT1);
		xCMPEQ.PS(regT1, regT2);
		xVexINSERTI128Y(regT1, regT1, regT2, 1);
		xVexMOVMSKPSY(mReg, regT1);
		if (AND_XYZW != 0xf)
			xAND(mReg, AND_XYZW | (AND_XYZW << 4));
	}
	else
	{
		xMOVMSKPS(mReg,  regT2); // Move the Sign Bits of the t2reg
		xXOR.PS  (regT1, regT1); // Clear regT1
		xCMPEQ.PS(regT1, regT2); // Set all F's if each vector is zero
		xMOVMSKPS(gprT2, regT1); // Used for Zero Flag Calculation

		if (AND_XYZW != 0xf) // full XYZW: MOVMSKPS already yields exactly 4 bits
			xAND(mReg, AND_XYZW); // Grab "Is Signed" bits from the previous calculation
		xSHL(mReg, 4);

		//-------------------------Check for Zero flags------------------------------

		if (AND_XYZW != 0xf)
			xAND(gprT2, AND_XYZW); // Grab "Is Zero" bits from the previous calculation
		xOR(mReg, gprT2);
	}

	//-------------------------Overflow Flags-----------------------------------
	// Legacy fallback for paths which do not have software result classification.
	if (sFLAG.doFlag && CHECK_VUOVERFLOWHACK && !CHECK_VU_SOFT(mVU.index))
	{
		//Calculate overflow
		xAND.PS(regT1, regT2, ptr128[&sse4_compvals[1][0]]); // Remove sign flags (we don't care)
		xCMPNLT.PS(regT1, ptr128[&sse4_compvals[0][0]]); // Compare if T1 == FLT_MAX
		xMOVMSKPS(gprT2, regT1); // Grab sign bits  for equal results
		if (AND_XYZW != 0xf)
			xAND(gprT2, AND_XYZW); // Grab "Is FLT_MAX" bits from the previous calculation
		else
			xTEST(gprT2, gprT2); // AND set the flags for the jump below; keep that without the mask
		xForwardJump32 oJMP(Jcc_Zero);

		xOR(sReg, 0x820000);
		if (mFLAG.doFlag)
		{
			xSHL(gprT2, 12); // Add the results to the MAC Flag
			xOR(mReg, gprT2);
		}

		oJMP.SetTarget();
	}

	//-------------------------Write back flags------------------------------
	if (mFLAG.doFlag)
	{
		SHIFT_XYZW(mReg); // If it was Single Scalar, move the flags in to the correct position
		mVUallocMFLAGb(mVU, mReg, mFLAG.write); // Set Mac Flag
	}
	if (sFLAG.doFlag)
	{
		// Only the legacy overflow check above adds bits past 7 (MAC overflow bits 12-15); the
		// sign/zero bits stay in 0-7 even after SHIFT_XYZW (lane x moves up by at most 3).
		if (mFLAG.doFlag && CHECK_VUOVERFLOWHACK && !CHECK_VU_SOFT(mVU.index))
			xAND(mReg, 0xFF); // Ignore overflow bits, they're handled separately
		xOR(sReg, mReg);
		if (sFLAG.doNonSticky)
		{
			xSHL(mReg, 8);
			xOR(sReg, mReg);
		}
	}
	if (regT1b)
		mVU.regAlloc->clearNeeded(regT1);
	if (regT2b)
		mVU.regAlloc->clearNeeded(regT2);
}

// The native (non-SoftFloat) micro-mode code uses none of the SoftFloat constants, so its RDATAPTR
// points into the microVU object instead (&clipFlag): the flag instances, the hot scalar fields and
// the clamp limits are then [rbp+disp8] instead of [rbx+disp32]. Needs proper testing.
static const void* mVUDataPtrBase(const microVU& mVU)
{
	static_assert(offsetof(microVU, statFlag) - offsetof(microVU, clipFlag) >= -128);
	static_assert(offsetof(microVU, cycles) + sizeof(s32) - offsetof(microVU, clipFlag) <= 128);
	return CHECK_VU_SOFT(mVU.index) ? s_vu_soft_hot_base : static_cast<const void*>(&mVU.clipFlag);
}
static const u32* mVUclampMinLane0(const microVU& mVU) { return mVU.clampLimits + 0; }
static const u32* mVUclampMaxLane0(const microVU& mVU) { return mVU.clampLimits + 4; }
static const u32* mVUclampMinFinite(const microVU& mVU) { return mVU.clampLimits + 8; }
static const u32* mVUclampMaxFinite(const microVU& mVU) { return mVU.clampLimits + 12; }

//------------------------------------------------------------------
// Helper Macros and Functions
//------------------------------------------------------------------

static void (*const SSE_PS[])(microVU&, const xmm&, const xmm&, const xmm&, const xmm&) = {
	SSE_ADDPS, // 0
	SSE_SUBPS, // 1
	SSE_MULPS, // 2
	SSE_MAXPS, // 3
	SSE_MINPS, // 4
	SSE_ADD2PS // 5
};

static void (*const SSE_SS[])(microVU&, const xmm&, const xmm&, const xmm&, const xmm&) = {
	SSE_ADDSS, // 0
	SSE_SUBSS, // 1
	SSE_MULSS, // 2
	SSE_MAXSS, // 3
	SSE_MINSS, // 4
	SSE_ADD2SS // 5
};

enum clampModes
{
	cFt = 0x01, // Clamp Ft / I-reg / Q-reg
	cFs = 0x02, // Clamp Fs
	cACC = 0x04, // Clamp ACC
};

// Prints Opcode to MicroProgram Logs
static void mVU_printOP(microVU& mVU, int opCase, microOpcode opEnum, bool isACC)
{
	mVUlog(microOpcodeName[opEnum]);
	opCase1 { if (isACC) { mVUlogACC(); } else { mVUlogFd(); } mVUlogFt(); }
	opCase2 { if (isACC) { mVUlogACC(); } else { mVUlogFd(); } mVUlogBC(); }
	opCase3 { if (isACC) { mVUlogACC(); } else { mVUlogFd(); } mVUlogI();  }
	opCase4 { if (isACC) { mVUlogACC(); } else { mVUlogFd(); } mVUlogQ();  }
}

// Sets Up Pass1 Info for Normal, BC, I, and Q Cases
static void setupPass1(microVU& mVU, int opCase, bool isACC, bool noFlagUpdate)
{
	opCase1 { mVUanalyzeFMAC1(mVU, ((isACC) ? 0 : _Fd_), _Fs_, _Ft_); }
	opCase2 { mVUanalyzeFMAC3(mVU, ((isACC) ? 0 : _Fd_), _Fs_, _Ft_); }
	opCase3 { mVUanalyzeFMAC1(mVU, ((isACC) ? 0 : _Fd_), _Fs_, 0); }
	opCase4 { mVUanalyzeFMAC1(mVU, ((isACC) ? 0 : _Fd_), _Fs_, 0); }

	if (noFlagUpdate) //Max/Min Ops
		sFLAG.doFlag = false;
}

// Safer to force 0 as the result for X minus X than to do actual subtraction
static bool doSafeSub(microVU& mVU, int opCase, int opType, bool isACC)
{
	opCase1
	{
		if ((opType == 1) && (_Ft_ == _Fs_) && (opCase == 1)) // Don't do this with BC's!
		{
			const xmm& Fs = mVU.regAlloc->allocReg(-1, isACC ? 32 : _Fd_, _X_Y_Z_W);
			xPXOR(Fs, Fs); // Set to Positive 0
			mVUupdateFlags(mVU, Fs);
			mVU.regAlloc->clearNeeded(Fs);
			return true;
		}
	}
	return false;
}

// Sets Up Ft Reg for Normal, BC, I, and Q Cases
static void setupFtReg(microVU& mVU, xmm& Ft, xmm& tempFt, int opCase, int clampType)
{
	opCase1
	{
		// Based on mVUclamp2 -> mVUclamp1 below.
		const bool willClamp = (clampE || ((clampType & cFt) && !clampE && (CHECK_VU_OVERFLOW(mVU.index) || CHECK_VU_SIGN_OVERFLOW(mVU.index))));

		if (_XYZW_SS2)      { Ft = mVU.regAlloc->allocReg(_Ft_, 0, _X_Y_Z_W); tempFt = Ft; }
		else if (willClamp) { Ft = mVU.regAlloc->allocReg(_Ft_, 0, 0xf);      tempFt = Ft; }
		else                { Ft = mVU.regAlloc->allocReg(_Ft_);              tempFt = xEmptyReg;  }
	}
	opCase2
	{
		tempFt = mVU.regAlloc->allocReg(_Ft_);
		Ft     = mVU.regAlloc->allocReg();
		mVUunpack_xyzw(Ft, tempFt, _bc_);
		mVU.regAlloc->clearNeeded(tempFt);
		tempFt = Ft;
	}
	opCase3
	{
		Ft = mVU.regAlloc->allocReg(33, 0, _X_Y_Z_W);
		tempFt = Ft;
	}
	opCase4
	{
		if (!clampE && _XYZW_SS && !mVUinfo.readQ)
		{
			Ft = xmmPQ;
			tempFt = xEmptyReg;
		}
		else
		{
			Ft = mVU.regAlloc->allocReg();
			tempFt = Ft;
			getQreg(Ft, mVUinfo.readQ);
		}
	}
}

static void mVUemitExtractLane(const x32& dst, const xmm& src, int lane)
{
	if (lane == 0)
		xMOVD(dst, src);
	else
		xPEXTR.D(dst, src, lane);
}

#include "microVU_UpperSoft.inl"

// Normal FMAC Opcodes
static void mVU_FMACa(microVU& mVU, int recPass, int opCase, int opType, bool isACC, microOpcode opEnum, int clampType)
{
	pass1
	{
		setupPass1(mVU, opCase, isACC, ((opType == 3) || (opType == 4)));
	}
	pass2
	{
		const VuUpperFmacSoftKind soft_kind = (opType == 0 || opType == 5) ? VuUpperFmacSoftKind::Add :
			(opType == 1) ? VuUpperFmacSoftKind::Sub : VuUpperFmacSoftKind::Mul;
		const VuUpperFmacSoftDestination soft_destination = isACC ?
			VuUpperFmacSoftDestination::Acc : VuUpperFmacSoftDestination::Fd;
		const VuUpperFmacSoftDescriptor soft_op = mVUmakeUpperSoftDescriptor(mVU, opCase, soft_kind, soft_destination);
		const bool soft_candidate = opType == 0 || opType == 1 || opType == 2 || opType == 5;
		if (soft_candidate && CHECK_VU_SOFT(mVU.index))
		{
			if (isACC && opType == 2 && mVUtryStartUpperSoftRegisterDotFusion(mVU, soft_op))
			{
				mVU.profiler.EmitOp(opEnum);
				return;
			}
			mVUemitUpperSoftExact(mVU, soft_op);
			mVU.profiler.EmitOp(opEnum);
			return;
		}

		if (doSafeSub(mVU, opCase, opType, isACC))
			return;

		xmm Fs, Ft, ACC, tempFt;
		setupFtReg(mVU, Ft, tempFt, opCase, clampType);

		if (isACC)
		{
			Fs = mVU.regAlloc->allocReg(_Fs_, 0, _X_Y_Z_W);
			ACC = mVU.regAlloc->allocReg((_X_Y_Z_W == 0xf) ? -1 : 32, 32, 0xf, 0);
			if (_XYZW_SS2)
				xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));
		}
		else
		{
			Fs = mVU.regAlloc->allocReg(_Fs_, _Fd_, _X_Y_Z_W);
		}

		if (clampType & cFt) mVUclamp2(mVU, Ft, xEmptyReg, _X_Y_Z_W);
		if (clampType & cFs) mVUclamp2(mVU, Fs, xEmptyReg, _X_Y_Z_W);

		// MAX/MINI where one operand is VF00 (every component, or any broadcast of it, has its sign bit
		// clear): PS2 sign-magnitude order then equals a signed compare of the raw bits, so one PMAXSD/PMINSD
		// replaces the sign-corrected compare + blend kernel (ANN-01, needs proper testing).
		const bool minmax_known_nonneg_operand = !_XYZW_SS && (opType == 3 || opType == 4) &&
			((opCase == 1 && (_Fs_ == 0 || _Ft_ == 0)) || (opCase == 2 && _Ft_ == 0));
		if (minmax_known_nonneg_operand)
		{
			if (opType == 3) xPMAX.SD(Fs, Ft);
			else             xPMIN.SD(Fs, Ft);
		}
		else if (_XYZW_SS) SSE_SS[opType](mVU, Fs, Ft, xEmptyReg, xEmptyReg);
		else               SSE_PS[opType](mVU, Fs, Ft, xEmptyReg, xEmptyReg);

		if (isACC)
		{
			if (_XYZW_SS)
				xMOVSS(ACC, Fs);
			else
				mVUmergeRegs(ACC, Fs, _X_Y_Z_W);
			mVUupdateFlags(mVU, ACC, Fs, tempFt);
			if (_XYZW_SS2)
				xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));
			mVU.regAlloc->clearNeeded(ACC);
		}
		else if (opType < 3 || opType == 5) // Not Min/Max or is ADDi(5) (TODO: Reorganise this so its < 4 including ADDi)
			mVUupdateFlags(mVU, Fs, tempFt);

		mVU.regAlloc->clearNeeded(Fs); // Always Clear Written Reg First
		mVU.regAlloc->clearNeeded(Ft);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3 { mVU_printOP(mVU, opCase, opEnum, isACC); }
	pass4
	{
		if ((opType != 3) && (opType != 4))
			mVUregs.needExactMatch |= 8;
	}
}

// MADDA/MSUBA Opcodes
static void mVU_FMACb(microVU& mVU, int recPass, int opCase, int opType, microOpcode opEnum, int clampType)
{
	pass1
	{
		setupPass1(mVU, opCase, true, false);
	}
	pass2
	{
		const VuUpperFmacSoftKind soft_kind = opType == 0 ? VuUpperFmacSoftKind::Madd : VuUpperFmacSoftKind::Msub;
		const VuUpperFmacSoftDescriptor soft_op = mVUmakeUpperSoftDescriptor(
			mVU, opCase, soft_kind, VuUpperFmacSoftDestination::Acc);
		if (CHECK_VU_SOFT(mVU.index))
		{
			if (mVUisUpperSoftRegisterDotFusionContinuation(mVU, soft_op))
			{
				mVU.profiler.EmitOp(opEnum);
				return;
			}
			mVUemitUpperSoftExact(mVU, soft_op);
			mVU.profiler.EmitOp(opEnum);
			return;
		}
		xmm Fs, Ft, ACC, tempFt;
		setupFtReg(mVU, Ft, tempFt, opCase, clampType);

		Fs = mVU.regAlloc->allocReg(_Fs_, 0, _X_Y_Z_W);
		ACC = mVU.regAlloc->allocReg(32, 32, 0xf, false);

		if (_XYZW_SS2)
			xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));

		if (clampType & cFt) mVUclamp2(mVU, Ft, xEmptyReg, _X_Y_Z_W);
		if (clampType & cFs) mVUclamp2(mVU, Fs, xEmptyReg, _X_Y_Z_W);

		if (_XYZW_SS) SSE_SS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg);
		else          SSE_PS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg);

		if (_XYZW_SS || _X_Y_Z_W == 0xf)
		{
			if (_XYZW_SS) SSE_SS[opType](mVU, ACC, Fs, tempFt, xEmptyReg);
			else          SSE_PS[opType](mVU, ACC, Fs, tempFt, xEmptyReg);
			mVUupdateFlags(mVU, ACC, Fs, tempFt);
			if (_XYZW_SS && _X_Y_Z_W != 8)
				xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));
		}
		else
		{
			const xmm& tempACC = mVU.regAlloc->allocReg();
			xMOVAPS(tempACC, ACC);
			SSE_PS[opType](mVU, tempACC, Fs, tempFt, xEmptyReg);
			mVUmergeRegs(ACC, tempACC, _X_Y_Z_W);
			mVUupdateFlags(mVU, ACC, Fs, tempFt);
			mVU.regAlloc->clearNeeded(tempACC);
		}

		mVU.regAlloc->clearNeeded(ACC);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.regAlloc->clearNeeded(Ft);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3 { mVU_printOP(mVU, opCase, opEnum, true); }
	pass4 { mVUregs.needExactMatch |= 8; }
}

// MADD Opcodes
static void mVU_FMACc(microVU& mVU, int recPass, int opCase, microOpcode opEnum, int clampType)
{
	pass1
	{
		setupPass1(mVU, opCase, false, false);
	}
	pass2
	{
		const VuUpperFmacSoftDescriptor soft_op = mVUmakeUpperSoftDescriptor(
			mVU, opCase, VuUpperFmacSoftKind::Madd, VuUpperFmacSoftDestination::Fd);
		if (CHECK_VU_SOFT(mVU.index))
		{
			if (mVUisUpperSoftRegisterDotFusionContinuation(mVU, soft_op))
			{
				mVU.profiler.EmitOp(opEnum);
				return;
			}
			mVUemitUpperSoftExact(mVU, soft_op);
			mVU.profiler.EmitOp(opEnum);
			return;
		}

		xmm Fs, Ft, ACC, tempFt;
		setupFtReg(mVU, Ft, tempFt, opCase, clampType);

		ACC = mVU.regAlloc->allocReg(32);
		Fs = mVU.regAlloc->allocReg(_Fs_, _Fd_, _X_Y_Z_W);

		if (_XYZW_SS2)
			xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));

		if (clampType & cFt)  mVUclamp2(mVU, Ft,  xEmptyReg, _X_Y_Z_W);
		if (clampType & cFs)  mVUclamp2(mVU, Fs,  xEmptyReg, _X_Y_Z_W);
		if (clampType & cACC) mVUclamp2(mVU, ACC, xEmptyReg, _X_Y_Z_W);


		if (_XYZW_SS) { SSE_SS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg); SSE_SS[0](mVU, Fs, ACC, tempFt, xEmptyReg); }
		else          { SSE_PS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg); SSE_PS[0](mVU, Fs, ACC, tempFt, xEmptyReg); }

		if (_XYZW_SS2)
			xPSHUF.D(ACC, ACC, shuffleSS(_X_Y_Z_W));

		mVUupdateFlags(mVU, Fs, tempFt);

		mVU.regAlloc->clearNeeded(Fs); // Always Clear Written Reg First
		mVU.regAlloc->clearNeeded(Ft);
		mVU.regAlloc->clearNeeded(ACC);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3 { mVU_printOP(mVU, opCase, opEnum, false); }
	pass4 { mVUregs.needExactMatch |= 8; }
}

// MSUB Opcodes
static void mVU_FMACd(microVU& mVU, int recPass, int opCase, microOpcode opEnum, int clampType)
{
	pass1
	{
		setupPass1(mVU, opCase, false, false);
	}
	pass2
	{
		const VuUpperFmacSoftDescriptor soft_op = mVUmakeUpperSoftDescriptor(
			mVU, opCase, VuUpperFmacSoftKind::Msub, VuUpperFmacSoftDestination::Fd);
		if (CHECK_VU_SOFT(mVU.index))
		{
			mVUemitUpperSoftExact(mVU, soft_op);
			mVU.profiler.EmitOp(opEnum);
			return;
		}

		xmm Fs, Ft, Fd, tempFt;
		setupFtReg(mVU, Ft, tempFt, opCase, clampType);

		Fs = mVU.regAlloc->allocReg(_Fs_,  0, _X_Y_Z_W);
		Fd = mVU.regAlloc->allocReg(32, _Fd_, _X_Y_Z_W);

		if (clampType & cFt)  mVUclamp2(mVU, Ft, xEmptyReg, _X_Y_Z_W);
		if (clampType & cFs)  mVUclamp2(mVU, Fs, xEmptyReg, _X_Y_Z_W);
		if (clampType & cACC) mVUclamp2(mVU, Fd, xEmptyReg, _X_Y_Z_W);

		if (_XYZW_SS) { SSE_SS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg); SSE_SS[1](mVU, Fd, Fs, tempFt, xEmptyReg); }
		else          { SSE_PS[2](mVU, Fs, Ft, xEmptyReg, xEmptyReg); SSE_PS[1](mVU, Fd, Fs, tempFt, xEmptyReg); }

		mVUupdateFlags(mVU, Fd, Fs, tempFt);

		mVU.regAlloc->clearNeeded(Fd); // Always Clear Written Reg First
		mVU.regAlloc->clearNeeded(Ft);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3 { mVU_printOP(mVU, opCase, opEnum, false); }
	pass4 { mVUregs.needExactMatch |= 8; }
}

// ABS Opcode
mVUop(mVU_ABS)
{
	pass1 { mVUanalyzeFMAC2(mVU, _Fs_, _Ft_); }
	pass2
	{
		if (!_Ft_)
			return;
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, _Ft_, _X_Y_Z_W, !((_Fs_ == _Ft_) && (_X_Y_Z_W == 0xf)));
		xAND.PS(Fs, ptr128[mVUglob.absclip]);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.profiler.EmitOp(opABS);
	}
	pass3
	{
		mVUlog("ABS");
		mVUlogFtFs();
	}
}

// OPMULA Opcode
mVUop(mVU_OPMULA)
{
	pass1
	{
		mVUanalyzeFMAC1(mVU, 0, _Fs_, _Ft_);
		if (CHECK_VU_SOFT(mVU.index))
		{
			// OPMULA's destination is ACC, but its status side effects are still
			// observable by same-cycle FSAND and by a following OPMSUB. Keep that
			// value live when the exact soft-float path is selected.
			sFLAG.doNonSticky = true;
			sFLAG.doValue = true;
		}
	}
	pass2
	{
		if (CHECK_VU_SOFT(mVU.index))
		{
			mVU.regAlloc->flushSoftFloatClobberedGPRs();
			const xmm& source = mVU.regAlloc->allocReg(_Fs_, 0, 0xf);
			const xmm& operand = mVU.regAlloc->allocReg(_Ft_, 0, 0xf);
			xPSHUF.D(source, source, 0xC9); // WXZY
			xPSHUF.D(operand, operand, 0xD2); // WYXZ
			const xmm& destination = mVU.regAlloc->allocReg(32, 32, _X_Y_Z_W);
			const VuUpperFmacSoftDescriptor soft_op = {
				VuUpperFmacSoftKind::Mul, VuUpperFmacSoftOperandSource::Ft, VuUpperFmacSoftDestination::Acc};
			mVUemitUpperInlineMulExactResult(mVU, soft_op,
				source, operand, destination);
			mVU.profiler.EmitOp(opOPMULA);
			return;
		}
		const xmm& Ft = mVU.regAlloc->allocReg(_Ft_, 0, _X_Y_Z_W);
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, 32, _X_Y_Z_W);

		xPSHUF.D(Fs, Fs, 0xC9); // WXZY
		xPSHUF.D(Ft, Ft, 0xD2); // WYXZ
		SSE_MULPS(mVU, Fs, Ft);
		mVU.regAlloc->clearNeeded(Ft);
		mVUupdateFlags(mVU, Fs);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.profiler.EmitOp(opOPMULA);
	}
	pass3
	{
		mVUlog("OPMULA");
		mVUlogACC();
		mVUlogFt();
	}
	pass4 { mVUregs.needExactMatch |= 8; }
}

// OPMSUB Opcode
mVUop(mVU_OPMSUB)
{
	pass1
	{
		mVUanalyzeFMAC1(mVU, _Fd_, _Fs_, _Ft_);
	}
	pass2
	{
		if (CHECK_VU_SOFT(mVU.index))
		{
			mVU.regAlloc->flushSoftFloatClobberedGPRs();
			const xmm& source = mVU.regAlloc->allocReg(_Fs_, 0, 0xf);
			const xmm& operand = mVU.regAlloc->allocReg(_Ft_, 0, 0xf);
			xPSHUF.D(source, source, 0xC9); // WXZY
			xPSHUF.D(operand, operand, 0xD2); // WYXZ
			const xmm& accumulator = mVU.regAlloc->allocReg(32);
			const int destination_load = _X_Y_Z_W == 0xf ? -1 : _Fd_;
			const xmm& destination = mVU.regAlloc->allocReg(destination_load, _Fd_, _X_Y_Z_W);
			const VuUpperFmacSoftDescriptor soft_op = {
				VuUpperFmacSoftKind::Msub, VuUpperFmacSoftOperandSource::Ft, VuUpperFmacSoftDestination::Fd};
			mVUemitUpperInlineMaddExactResult(mVU, soft_op,
				source, operand, accumulator, destination);
			mVU.profiler.EmitOp(opOPMSUB);
			return;
		}

		const xmm& Ft = mVU.regAlloc->allocReg(_Ft_, 0, 0xf);
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, 0, 0xf);
		const xmm& ACC = mVU.regAlloc->allocReg(32, _Fd_, _X_Y_Z_W);

		xPSHUF.D(Fs, Fs, 0xC9); // WXZY
		xPSHUF.D(Ft, Ft, 0xD2); // WYXZ
		SSE_MULPS(mVU, Fs,  Ft);
		SSE_SUBPS(mVU, ACC, Fs);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.regAlloc->clearNeeded(Ft);
		mVUupdateFlags(mVU, ACC);
		mVU.regAlloc->clearNeeded(ACC);
		mVU.profiler.EmitOp(opOPMSUB);
	}
	pass3
	{
		mVUlog("OPMSUB");
		mVUlogFd();
		mVUlogFt();
	}
	pass4 { mVUregs.needExactMatch |= 8; }
}

// FTOI0/FTIO4/FTIO12/FTIO15 Opcodes
static void mVU_FTOIx(mP, const float* addr, microOpcode opEnum)
{
	pass1 { mVUanalyzeFMAC2(mVU, _Fs_, _Ft_); }
	pass2
	{
		if (!_Ft_)
			return;
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, _Ft_, _X_Y_Z_W, !((_Fs_ == _Ft_) && (_X_Y_Z_W == 0xf)));
		const xmm& t1 = mVU.regAlloc->allocReg();

		// cvttps2dq returns 0x8000000 for any unrepresentable values.
		// We want it to return 0x8000000 for negative and 0x7fffffff for positive.
		// So for unrepresentable positive values, xor with 0xffffffff to turn 0x80000000 into 0x7fffffff.
		if (addr)
			xMUL.PS(Fs, ptr128[addr]);
		xPCMP.GTD(t1, Fs, ptr128[mVUglob.I32MAXF]);
		xCVTTPS2DQ(Fs, Fs);
		xPXOR(Fs, t1);

		mVU.regAlloc->clearNeeded(Fs);
		mVU.regAlloc->clearNeeded(t1);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3
	{
		mVUlog(microOpcodeName[opEnum]);
		mVUlogFtFs();
	}
}

// ITOF0/ITOF4/ITOF12/ITOF15 Opcodes
static void mVU_ITOFx(mP, const float* addr, microOpcode opEnum)
{
	pass1 { mVUanalyzeFMAC2(mVU, _Fs_, _Ft_); }
	pass2
	{
		if (!_Ft_)
			return;
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, _Ft_, _X_Y_Z_W, !((_Fs_ == _Ft_) && (_X_Y_Z_W == 0xf)));

		xCVTDQ2PS(Fs, Fs);
		if (addr)
			xMUL.PS(Fs, ptr128[addr]);
		//mVUclamp2(Fs, xmmT1, 15); // Clamp (not sure if this is needed)

		mVU.regAlloc->clearNeeded(Fs);
		mVU.profiler.EmitOp(opEnum);
	}
	pass3
	{
		mVUlog(microOpcodeName[opEnum]);
		mVUlogFtFs();
	}
}

// Clip Opcode
mVUop(mVU_CLIP)
{
	pass1 { mVUanalyzeFMAC4(mVU, _Fs_, _Ft_); }
	pass2
	{
		const xmm& Fs = mVU.regAlloc->allocReg(_Fs_, 0, 0xf);
		const xmm& Ft = mVU.regAlloc->allocReg(_Ft_, 0, 0x1);
		// AVX-512: zero denormal lanes with VPTESTMD (memory operand) + a zeroing mask (2 instructions, no second
		// temporary). SoftFloat keeps k1-k5 as scratch, so it stays on the legacy sequence.
		// Needs proper testing.
		const bool useK = x86Emitter::avx512.HasCore() && !CHECK_VU_SOFT(mVU.index);
		const xmm& t1 = mVU.regAlloc->allocReg();
		const xmm& t2 = useK ? xEmptyReg : mVU.regAlloc->allocReg();

		mVUunpack_xyzw(Ft, Ft, 0);
		mVUallocCFLAGa(mVU, gprT1, cFLAG.lastWrite);
		xSHL(gprT1, 6);

		if (useK)
		{
			xVPTESTMD(k1, Fs, ptr128[mVUglob.exponent]); // exponent != 0
			xVPTERNLOGD(t1, Fs, Fs, 0xcc, k1, true); // Fs where normal, else 0
		}
		else
		{
		xPAND    (t1, Fs, ptr128[mVUglob.exponent]);
		xPXOR    (t2, t2);
		xPCMP.EQD(t1, t2); // Denormal check
		xPANDN   (t1, Fs); // If denormal, set to zero, which can't be greater than any nonnegative denormal in Ft
		}
		xPAND    (Ft, ptr128[mVUglob.absclip]);

		xPXOR    (Fs, t1, ptr128[mVUglob.signbit]); // Negate
		xPCMP.GTD(t1, Ft); // +w, +z, +y, +x
		xPCMP.GTD(Fs, Ft); // -w, -z, -y, -x

		xPBLEND.W (Fs, t1, 0x55); // Squish together
		xPACK.SSWB(Fs, Fs);       // Convert u16 to u8
		xPMOVMSKB (gprT2, Fs);    // Get bitmask
		xAND      (gprT2, 0x3f);  // Mask unused stuff
		xAND      (gprT1, 0xffffff);
		xOR       (gprT1, gprT2);

		mVUallocCFLAGb(mVU, gprT1, cFLAG.write);
		mVU.regAlloc->clearNeeded(Fs);
		mVU.regAlloc->clearNeeded(Ft);
		mVU.regAlloc->clearNeeded(t1);
		if (!useK)
			mVU.regAlloc->clearNeeded(t2);
		mVU.profiler.EmitOp(opCLIP);
	}
	pass3
	{
		mVUlog("CLIP");
		mVUlogCLIP();
	}
}

//------------------------------------------------------------------
// Micro VU Micromode Upper instructions
//------------------------------------------------------------------

mVUop(mVU_ADD)    { mVU_FMACa(mVU, recPass, 1, 0, false, opADD,    0);  }
mVUop(mVU_ADDi)   { mVU_FMACa(mVU, recPass, 3, 5, false, opADDi,   0);  }
mVUop(mVU_ADDq)   { mVU_FMACa(mVU, recPass, 4, 0, false, opADDq,   0);  }
mVUop(mVU_ADDx)   { mVU_FMACa(mVU, recPass, 2, 0, false, opADDx,   0);  }
mVUop(mVU_ADDy)   { mVU_FMACa(mVU, recPass, 2, 0, false, opADDy,   0);  }
mVUop(mVU_ADDz)   { mVU_FMACa(mVU, recPass, 2, 0, false, opADDz,   0);  }
mVUop(mVU_ADDw)   { mVU_FMACa(mVU, recPass, 2, 0, false, opADDw,   0);  }
mVUop(mVU_ADDA)   { mVU_FMACa(mVU, recPass, 1, 0, true,  opADDA,   0);  }
mVUop(mVU_ADDAi)  { mVU_FMACa(mVU, recPass, 3, 0, true,  opADDAi,  0);  }
mVUop(mVU_ADDAq)  { mVU_FMACa(mVU, recPass, 4, 0, true,  opADDAq,  0);  }
mVUop(mVU_ADDAx)  { mVU_FMACa(mVU, recPass, 2, 0, true,  opADDAx,  0);  }
mVUop(mVU_ADDAy)  { mVU_FMACa(mVU, recPass, 2, 0, true,  opADDAy,  0);  }
mVUop(mVU_ADDAz)  { mVU_FMACa(mVU, recPass, 2, 0, true,  opADDAz,  0);  }
mVUop(mVU_ADDAw)  { mVU_FMACa(mVU, recPass, 2, 0, true,  opADDAw,  0);  }
mVUop(mVU_SUB)    { mVU_FMACa(mVU, recPass, 1, 1, false, opSUB,  (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBi)   { mVU_FMACa(mVU, recPass, 3, 1, false, opSUBi, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBq)   { mVU_FMACa(mVU, recPass, 4, 1, false, opSUBq, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBx)   { mVU_FMACa(mVU, recPass, 2, 1, false, opSUBx, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBy)   { mVU_FMACa(mVU, recPass, 2, 1, false, opSUBy, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBz)   { mVU_FMACa(mVU, recPass, 2, 1, false, opSUBz, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBw)   { mVU_FMACa(mVU, recPass, 2, 1, false, opSUBw, (_XYZW_PS)?(cFs|cFt):0);   } // Clamp (Kingdom Hearts I (VU0))
mVUop(mVU_SUBA)   { mVU_FMACa(mVU, recPass, 1, 1, true,  opSUBA,   0);  }
mVUop(mVU_SUBAi)  { mVU_FMACa(mVU, recPass, 3, 1, true,  opSUBAi,  0);  }
mVUop(mVU_SUBAq)  { mVU_FMACa(mVU, recPass, 4, 1, true,  opSUBAq,  0);  }
mVUop(mVU_SUBAx)  { mVU_FMACa(mVU, recPass, 2, 1, true,  opSUBAx,  0);  }
mVUop(mVU_SUBAy)  { mVU_FMACa(mVU, recPass, 2, 1, true,  opSUBAy,  0);  }
mVUop(mVU_SUBAz)  { mVU_FMACa(mVU, recPass, 2, 1, true,  opSUBAz,  0);  }
mVUop(mVU_SUBAw)  { mVU_FMACa(mVU, recPass, 2, 1, true,  opSUBAw,  0);  }
mVUop(mVU_MUL)    { mVU_FMACa(mVU, recPass, 1, 2, false, opMUL,  (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULi)   { mVU_FMACa(mVU, recPass, 3, 2, false, opMULi, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULq)   { mVU_FMACa(mVU, recPass, 4, 2, false, opMULq, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULx)   { mVU_FMACa(mVU, recPass, 2, 2, false, opMULx, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (vu0))
mVUop(mVU_MULy)   { mVU_FMACa(mVU, recPass, 2, 2, false, opMULy, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULz)   { mVU_FMACa(mVU, recPass, 2, 2, false, opMULz, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULw)   { mVU_FMACa(mVU, recPass, 2, 2, false, opMULw, (_XYZW_PS)?(cFs|cFt):cFs); } // Clamp (TOTA, DoM, Ice Age (VU0))
mVUop(mVU_MULA)   { mVU_FMACa(mVU, recPass, 1, 2, true,  opMULA,   0);  }
mVUop(mVU_MULAi)  { mVU_FMACa(mVU, recPass, 3, 2, true,  opMULAi,  0);  }
mVUop(mVU_MULAq)  { mVU_FMACa(mVU, recPass, 4, 2, true,  opMULAq,  0);  }
mVUop(mVU_MULAx)  { mVU_FMACa(mVU, recPass, 2, 2, true,  opMULAx,  cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MULAy)  { mVU_FMACa(mVU, recPass, 2, 2, true,  opMULAy,  cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MULAz)  { mVU_FMACa(mVU, recPass, 2, 2, true,  opMULAz,  cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MULAw)  { mVU_FMACa(mVU, recPass, 2, 2, true,  opMULAw, (_XYZW_PS) ? (cFs | cFt) : cFs); } // Clamp (TOTA, DoM, ...)- Ft for Superman - Shadow Of Apokolips
mVUop(mVU_MADD)   { mVU_FMACc(mVU, recPass, 1,           opMADD,   0); }
mVUop(mVU_MADDi)  { mVU_FMACc(mVU, recPass, 3,           opMADDi,  0); }
mVUop(mVU_MADDq)  { mVU_FMACc(mVU, recPass, 4,           opMADDq,  0); }
mVUop(mVU_MADDx)  { mVU_FMACc(mVU, recPass, 2,           opMADDx,  cFs); } // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDy)  { mVU_FMACc(mVU, recPass, 2,           opMADDy,  cFs); } // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDz)  { mVU_FMACc(mVU, recPass, 2,           opMADDz,  cFs); } // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDw)  { mVU_FMACc(mVU, recPass, 2,           opMADDw, (isCOP2)?(cACC|cFt|cFs):cFs);} // Clamp (ICO (COP2), TOTA, DoM)
mVUop(mVU_MADDA)  { mVU_FMACb(mVU, recPass, 1, 0,        opMADDA,  0);  }
mVUop(mVU_MADDAi) { mVU_FMACb(mVU, recPass, 3, 0,        opMADDAi, 0);  }
mVUop(mVU_MADDAq) { mVU_FMACb(mVU, recPass, 4, 0,        opMADDAq, 0);  }
mVUop(mVU_MADDAx) { mVU_FMACb(mVU, recPass, 2, 0,        opMADDAx, cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDAy) { mVU_FMACb(mVU, recPass, 2, 0,        opMADDAy, cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDAz) { mVU_FMACb(mVU, recPass, 2, 0,        opMADDAz, cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MADDAw) { mVU_FMACb(mVU, recPass, 2, 0,        opMADDAw, cFs);} // Clamp (TOTA, DoM, ...)
mVUop(mVU_MSUB)   { mVU_FMACd(mVU, recPass, 1,           opMSUB,  (isCOP2) ? cFs : 0); } // Clamp ( Superman - Shadow Of Apokolips)
mVUop(mVU_MSUBi)  { mVU_FMACd(mVU, recPass, 3,           opMSUBi,  0);  }
mVUop(mVU_MSUBq)  { mVU_FMACd(mVU, recPass, 4,           opMSUBq,  0);  }
mVUop(mVU_MSUBx)  { mVU_FMACd(mVU, recPass, 2,           opMSUBx,  0);  }
mVUop(mVU_MSUBy)  { mVU_FMACd(mVU, recPass, 2,           opMSUBy,  0);  }
mVUop(mVU_MSUBz)  { mVU_FMACd(mVU, recPass, 2,           opMSUBz,  0);  }
mVUop(mVU_MSUBw)  { mVU_FMACd(mVU, recPass, 2,           opMSUBw,  0);  }
mVUop(mVU_MSUBA)  { mVU_FMACb(mVU, recPass, 1, 1,        opMSUBA,  0);  }
mVUop(mVU_MSUBAi) { mVU_FMACb(mVU, recPass, 3, 1,        opMSUBAi, 0);  }
mVUop(mVU_MSUBAq) { mVU_FMACb(mVU, recPass, 4, 1,        opMSUBAq, 0);  }
mVUop(mVU_MSUBAx) { mVU_FMACb(mVU, recPass, 2, 1,        opMSUBAx, 0);  }
mVUop(mVU_MSUBAy) { mVU_FMACb(mVU, recPass, 2, 1,        opMSUBAy, 0);  }
mVUop(mVU_MSUBAz) { mVU_FMACb(mVU, recPass, 2, 1,        opMSUBAz, 0);  }
mVUop(mVU_MSUBAw) { mVU_FMACb(mVU, recPass, 2, 1,        opMSUBAw, 0);  }
mVUop(mVU_MAX)    { mVU_FMACa(mVU, recPass, 1, 3, false, opMAX,    0);  }
mVUop(mVU_MAXi)   { mVU_FMACa(mVU, recPass, 3, 3, false, opMAXi,   0);  }
mVUop(mVU_MAXx)   { mVU_FMACa(mVU, recPass, 2, 3, false, opMAXx,   0);  }
mVUop(mVU_MAXy)   { mVU_FMACa(mVU, recPass, 2, 3, false, opMAXy,   0);  }
mVUop(mVU_MAXz)   { mVU_FMACa(mVU, recPass, 2, 3, false, opMAXz,   0);  }
mVUop(mVU_MAXw)   { mVU_FMACa(mVU, recPass, 2, 3, false, opMAXw,   0);  }
mVUop(mVU_MINI)   { mVU_FMACa(mVU, recPass, 1, 4, false, opMINI,   0);  }
mVUop(mVU_MINIi)  { mVU_FMACa(mVU, recPass, 3, 4, false, opMINIi,  0);  }
mVUop(mVU_MINIx)  { mVU_FMACa(mVU, recPass, 2, 4, false, opMINIx,  0);  }
mVUop(mVU_MINIy)  { mVU_FMACa(mVU, recPass, 2, 4, false, opMINIy,  0);  }
mVUop(mVU_MINIz)  { mVU_FMACa(mVU, recPass, 2, 4, false, opMINIz,  0);  }
mVUop(mVU_MINIw)  { mVU_FMACa(mVU, recPass, 2, 4, false, opMINIw,  0);  }
mVUop(mVU_FTOI0)  { mVU_FTOIx(mX, NULL,                  opFTOI0);      }
mVUop(mVU_FTOI4)  { mVU_FTOIx(mX, mVUglob.FTOI_4,        opFTOI4);      }
mVUop(mVU_FTOI12) { mVU_FTOIx(mX, mVUglob.FTOI_12,       opFTOI12);     }
mVUop(mVU_FTOI15) { mVU_FTOIx(mX, mVUglob.FTOI_15,       opFTOI15);     }
mVUop(mVU_ITOF0)  { mVU_ITOFx(mX, NULL,                  opITOF0);      }
mVUop(mVU_ITOF4)  { mVU_ITOFx(mX, mVUglob.ITOF_4,        opITOF4);      }
mVUop(mVU_ITOF12) { mVU_ITOFx(mX, mVUglob.ITOF_12,       opITOF12);     }
mVUop(mVU_ITOF15) { mVU_ITOFx(mX, mVUglob.ITOF_15,       opITOF15);     }
mVUop(mVU_NOP)    { pass2 { mVU.profiler.EmitOp(opNOP); } pass3 { mVUlog("NOP"); } }
