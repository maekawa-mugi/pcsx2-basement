// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

static void mVUemitUpperSoftStackAlloc(int size)
{
	xSUB(rsp, size);
}

static void mVUemitUpperSoftStackFree(int size)
{
	xADD(rsp, size);
}

// Code emitted inside this scope runs only when jumped into (32-bit jumps only) and continues right
// after the scope. While mVUcompile emits micro-mode code (mVU.coldPtr set) it goes to the program
// cache's cold region, so the hot path falls through without a taken jump and the slow paths no longer
// dilute the instruction stream: the VU1 thread is bound by legacy decode, i.e. by the bytes it fetches.
// Otherwise (macro mode, nested scopes) the code stays inline behind a jump. Needs proper testing.
// Cold-region ranges registered after their enclosing section so that perf attributes them to their own
// name (later registrations win where ranges overlap).
struct mVUColdNestedRange
{
	u8* begin;
	size_t size;
	const char* name;
};
static thread_local std::vector<mVUColdNestedRange> s_mVUColdNested;

static void mVURegisterColdPerf(const microVU& mVU, const void* begin, size_t size, const char* name)
{
	if (!size)
		return;
	char symbol[64];
	std::snprintf(symbol, sizeof(symbol), "cold_%s", name);
	(mVU.index ? Perf::vu1 : Perf::vu0).Register(begin, size, symbol);
}

static bool mVUInColdRegion(const microVU& mVU, const u8* ptr)
{
	return mVU.coldStart && ptr >= mVU.coldStart && ptr < mVU.coldEnd;
}

class mVUColdSection
{
public:
	// `name` labels the section for perf (VU1_cold_<name>), so profiles rank the slow paths.
	explicit mVUColdSection(microVU& mVU, const char* name = "misc")
		: m_mVU(mVU)
		, m_hot(xGetPtr())
		, m_name(name)
	{
		if (mVU.coldPtr)
		{
			m_begin = mVU.coldPtr;
			xSetPtr(mVU.coldPtr);
			mVU.coldPtr = nullptr; // nested sections stay inline in the cold region
		}
		else
		{
			m_skip.emplace();
			m_begin = xGetPtr();
		}
	}
	mVUColdSection(const mVUColdSection&) = delete;
	mVUColdSection& operator=(const mVUColdSection&) = delete;
	~mVUColdSection()
	{
		if (m_skip.has_value())
		{
			// Nested inside a cold section: registered after the enclosing one, so it wins in perf.
			if (mVUInColdRegion(m_mVU, m_begin))
				s_mVUColdNested.push_back({m_begin, static_cast<size_t>(xGetPtr() - m_begin), m_name});
			m_skip->SetTarget();
			return;
		}
		xJMP(m_hot);
		mVURegisterColdPerf(m_mVU, m_begin, static_cast<size_t>(xGetPtr() - m_begin), m_name);
		for (const mVUColdNestedRange& nested : s_mVUColdNested)
			mVURegisterColdPerf(m_mVU, nested.begin, nested.size, nested.name);
		s_mVUColdNested.clear();
		m_mVU.coldPtr = xGetPtr();
		xSetPtr(m_hot);
	}

private:
	microVU& m_mVU;
	u8* m_hot;
	u8* m_begin = nullptr;
	const char* m_name;
	std::optional<xForwardJump32> m_skip;
};

// Names an already-cold stretch of code for perf without emitting anything (no-op outside the cold region).
class mVUColdPerfRange
{
public:
	mVUColdPerfRange(microVU& mVU, const char* name)
		: m_mVU(mVU)
		, m_begin(xGetPtr())
		, m_name(name)
	{
	}
	~mVUColdPerfRange()
	{
		if (mVUInColdRegion(m_mVU, m_begin) && xGetPtr() > m_begin)
			s_mVUColdNested.push_back({m_begin, static_cast<size_t>(xGetPtr() - m_begin), m_name});
	}

private:
	microVU& m_mVU;
	u8* m_begin;
	const char* m_name;
};

static constexpr int VU_SOFT_ADD_REPAIR_SOURCE = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
static constexpr int VU_SOFT_ADD_REPAIR_OPERAND = VU_SOFT_ADD_REPAIR_SOURCE + 16;
static constexpr int VU_SOFT_ADD_REPAIR_BAD_MASK = VU_SOFT_ADD_REPAIR_OPERAND + 16;
static constexpr int VU_SOFT_ADD_REPAIR_ACTIVE_MASK = VU_SOFT_ADD_REPAIR_BAD_MASK + 4;
static constexpr int VU_SOFT_ADD_REPAIR_CONTEXT_SIZE =
	(VU_SOFT_ADD_REPAIR_ACTIVE_MASK + 4 + 15) & ~15;
static constexpr sptr VU_SOFT_RESULT_VALUE_OFFSET = offsetof(VuSoftFmacJitResult, value);



// Opt-in AVX-512 planning profile. Only placed where EFLAGS are dead.
static void mVUemitSoftProfileCount(AVX512Profile::SoftCounter counter)
{
	if (AVX512Profile::Enabled())
		xADD(ptr64[AVX512Profile::SoftCounterPtr(counter)], 1);
}

// Profile only: classify each active lane of a MUL that failed the fast input check by the
// exponent of the input that is not E=255 (see AVX512Profile::VuMulBigPartnerZero..None).
// Reads the spilled inputs at [rsp+source_offset] / [rsp+operand_offset]; clobbers
// eax, ecx, edx, r11 and EFLAGS.
static constexpr std::array<u8, 256> s_vu_soft_big_partner_class = [] {
	std::array<u8, 256> table = {};
	for (int e = 0; e < 256; e++)
		table[e] = static_cast<u8>(e == 0 ? 0 : e < 126 ? 1 : e == 126 ? 2 : e == 127 ? 3 : 4);
	return table;
}();

static void mVUemitSoftMulBigInputHistogram(microVU& mVU, int source_offset, int operand_offset)
{
	for (int lane = 0; lane < 4; lane++)
	{
		if (!(s_vu_soft_lane_mask[_X_Y_Z_W] & (1u << lane)))
			continue;
		xMOV(eax, ptr32[rsp + source_offset + lane * 4]);
		xSHR(eax, 23);
		xAND(eax, 0xff);
		xMOV(edx, ptr32[rsp + operand_offset + lane * 4]);
		xSHR(edx, 23);
		xAND(edx, 0xff);
		xMOV64(r11, reinterpret_cast<uptr>(s_vu_soft_big_partner_class.data()));
		xMOV(ecx, AVX512Profile::VuMulBigNone - AVX512Profile::VuMulBigPartnerZero);
		xCMP(eax, 255);
		xForwardJNE8 source_not_big;
		xMOV(ecx, AVX512Profile::VuMulBigBoth - AVX512Profile::VuMulBigPartnerZero);
		xCMP(edx, 255);
		xForwardJE8 both_big;
		xMOVZX(ecx, ptr8[xAddressVoid(r11, rdx, 1)]);
		xForwardJump8 classified_by_operand;
		source_not_big.SetTarget();
		xCMP(edx, 255);
		xForwardJNE8 neither_big;
		xMOVZX(ecx, ptr8[xAddressVoid(r11, rax, 1)]);
		both_big.SetTarget();
		classified_by_operand.SetTarget();
		neither_big.SetTarget();
		xMOV64(r11, reinterpret_cast<uptr>(AVX512Profile::SoftCounterPtr(AVX512Profile::VuMulBigPartnerZero)));
		xADD(ptr64[xAddressVoid(r11, rcx, 8)], 1);
	}
}

// Profile only: classify each active lane of a MADD/MSUB whose register-path product failed
// (see AVX512Profile::VuMaddProductBigAccFar..Other). Clobbers eax, ecx, edx, r10, r11, EFLAGS.
static void mVUemitSoftMaddProductFailureHistogram(microVU& mVU, const xmm& source, const xmm& operand,
	const xmm& accumulator, const xmm& failed, const xmm& product,
	AVX512Profile::SoftCounter bucket_base = AVX512Profile::VuMaddProductBigAccFar)
{
	using namespace AVX512Profile;
	// Bucket offsets are relative to VuMaddProductBigAccFar; MUL passes its own block of the same layout.
	const int shift = static_cast<int>(bucket_base) - static_cast<int>(VuMaddProductBigAccFar);
	for (int lane = 0; lane < 4; lane++)
	{
		xPEXTR.D(eax, failed, lane);
		xTEST(eax, eax);
		xForwardJZ32 lane_ok;
		// Host product class, counted separately for the "other" bucket below.
		xPEXTR.D(eax, product, lane);
		xAND(eax, 0x7fffffff);
		xMOV64(r11, reinterpret_cast<uptr>(SoftCounterPtr(static_cast<SoftCounter>(VuMaddProductHostTiny + shift))));
		xCMP(eax, 0x800000);
		xForwardJAE8 not_tiny;
		xADD(ptr64[r11], 1);
		not_tiny.SetTarget();
		xCMP(eax, 0x7f7ffffe);
		xForwardJBE8 not_huge;
		xADD(ptr64[r11 + 8], 1);
		not_huge.SetTarget();
		xPEXTR.D(eax, source, lane);
		xSHR(eax, 23);
		xAND(eax, 0xff);
		xPEXTR.D(edx, operand, lane);
		xSHR(edx, 23);
		xAND(edx, 0xff);
		xPEXTR.D(r10d, accumulator, lane);
		xSHR(r10d, 23);
		xAND(r10d, 0xff);
		xMOV(ecx, VuMaddProductZeroInput - VuMaddProductBigAccFar);
		xTEST(eax, eax);
		xForwardJZ8 source_zero;
		xTEST(edx, edx);
		xForwardJZ8 operand_zero;
		xCMP(eax, 255);
		xForwardJE8 source_big;
		xCMP(edx, 255);
		xForwardJE8 operand_big;
		// Neither input is E=255: classify by the unnormalized product exponent.
		xLEA(eax, ptr[rax + rdx - 127]);
		xMOV(ecx, VuMaddProductUnderflow - VuMaddProductBigAccFar);
		xCMP(eax, 1);
		xForwardJL8 normal_done_low;
		xMOV(ecx, VuMaddProductOverflow - VuMaddProductBigAccFar);
		xCMP(eax, 255);
		xForwardJGE8 normal_done_high;
		xMOV(ecx, VuMaddProductSum254 - VuMaddProductBigAccFar);
		xCMP(eax, 254);
		xForwardJE8 normal_done_254;
		xMOV(ecx, VuMaddProductOther - VuMaddProductBigAccFar);
		xForwardJump8 normal_done;
		source_big.SetTarget();
		operand_big.SetTarget();
		xLEA(eax, ptr[rax + rdx - 127]);
		xSUB(eax, r10d);
		xMOV(ecx, VuMaddProductBigAccNear - VuMaddProductBigAccFar);
		xCMP(eax, 24);
		xForwardJLE8 big_done;
		xMOV(ecx, 0);
		big_done.SetTarget();
		normal_done.SetTarget();
		normal_done_254.SetTarget();
		normal_done_low.SetTarget();
		normal_done_high.SetTarget();
		source_zero.SetTarget();
		operand_zero.SetTarget();
		xMOV64(r11, reinterpret_cast<uptr>(SoftCounterPtr(bucket_base)));
		xADD(ptr64[xAddressVoid(r11, rcx, 8)], 1);
		lane_ok.SetTarget();
	}
}

// Binds fallback edges. While profiling, each edge first counts its reason and
// then rejoins; otherwise the edges bind to the same place as before.
class mVUSoftFailureJoin
{
public:
	template <typename Edge>
	void Bind(Edge& edge, AVX512Profile::SoftCounter counter)
	{
		edge.SetTarget();
		if (AVX512Profile::Enabled())
		{
			mVUemitSoftProfileCount(counter);
			m_joins.emplace_back();
		}
	}
	template <typename Edge>
	void Bind(std::optional<Edge>& edge, AVX512Profile::SoftCounter counter)
	{
		if (edge.has_value())
			Bind(*edge, counter);
	}
	~mVUSoftFailureJoin()
	{
		for (xForwardJump32& join : m_joins)
			join.SetTarget();
	}

private:
	std::deque<xForwardJump32> m_joins;
};

static VuUpperFmacSoftOperandSource mVUselectUpperSoftOperandSource(microVU& mVU, int opCase)
{
	if (opCase == 3)
		return VuUpperFmacSoftOperandSource::I;
	if (opCase == 4)
		return VuUpperFmacSoftOperandSource::Q;
	if (opCase != 2)
		return VuUpperFmacSoftOperandSource::Ft;

	switch (_bc_)
	{
		case 0:
			return VuUpperFmacSoftOperandSource::X;
		case 1:
			return VuUpperFmacSoftOperandSource::Y;
		case 2:
			return VuUpperFmacSoftOperandSource::Z;
		default:
			return VuUpperFmacSoftOperandSource::W;
	}
}

static VuUpperFmacSoftDescriptor mVUmakeUpperSoftDescriptor(microVU& mVU, int opCase,
	VuUpperFmacSoftKind kind, VuUpperFmacSoftDestination destination)
{
	return {kind, mVUselectUpperSoftOperandSource(mVU, opCase), destination};
}

static bool mVUupperSoftNeedsTruncateMxcsr(microVU& mVU)
{
	const FPControlRegister& fpcr = mVU.index == 0 ? EmuConfig.Cpu.VU0FPCR : EmuConfig.Cpu.VU1FPCR;
	// Soft-float dispatchers already run the complete VU block in the PS2's
	// truncate/DAZ/FTZ mode, independent of compatibility rounding overrides.
	return !CHECK_VU_SOFT(mVU.index) && fpcr.GetRoundMode() != FPRoundMode::ChopZero;
}

static bool mVUupperSoftNeedsStatusValue(microVU& mVU)
{
	return sFLAG.doFlag && sFLAG.doValue;
}

template <typename MacFlags>
static void mVUemitUpperStatusFromMacFlags(const MacFlags& mac_flags, const xIndirect32& status_flags)
{
	xMOV(eax, mac_flags);
	if (g_cpu.hasFastPext)
	{
		VUStatusEmitter::Reduce(ecx, eax);
		xPEXT(ecx, ecx, ptr32[&VUStatusEmitter::nibbleMask]);
		xMOV(status_flags, ecx);
		return;
	}

	xMOV(ecx, eax);
	xAND(eax, 0x7777);
	xADD(eax, 0x7777);
	xOR(eax, ecx);
	xAND(eax, 0x8888);
	xMUL(ecx, eax, 0x249);
	xSHR(ecx, 12);
	xAND(ecx, 0xf);

	xMOV(status_flags, ecx);
}

// Index (x86 sign lanes << 4) | x86 zero lanes -> PS2 MAC nibbles (zero low, sign << 4, x = bit 3) and the
// Z | S << 1 status nibble, so a fast path builds both with one index and two byte loads.
struct VuSoftMacStatusTable
{
	u8 mac[256];
	u8 status[256];
	constexpr VuSoftMacStatusTable()
		: mac()
		, status()
	{
		for (u32 i = 0; i < 256; i++)
		{
			const u32 zero = i & 0xf, sign = i >> 4;
			mac[i] = static_cast<u8>(s_vu_soft_lane_mask[zero] | (s_vu_soft_lane_mask[sign] << 4));
			status[i] = static_cast<u8>((zero ? 1 : 0) | (sign ? 2 : 0));
		}
	}
};
alignas(64) static constexpr VuSoftMacStatusTable s_vu_soft_mac_status{};

// [table + offset + index * scale] without a 64-bit immediate: relative to RTEXTPTR when the table is
// within +-2 GB of it (static data is), otherwise through r11. Saves the 10-byte MOVABS per lookup.
static xAddressVoid mVUemitTableAddress(const void* table, const xAddressReg& index, int scale, sptr offset = 0)
{
	const u8* const text = xGetTextPtr();
	const sptr relative = reinterpret_cast<sptr>(table) + offset - reinterpret_cast<sptr>(text);
	if (text && relative == static_cast<s32>(relative))
		return xAddressVoid(RTEXTPTR, index, scale, relative);
	xMOV64(r11, reinterpret_cast<uptr>(table));
	return xAddressVoid(r11, index, scale, offset);
}

static void mVUemitSoftSFlagWriteback(microVU& mVU, const x32& current, const x32& sticky);

// Fast paths whose lanes are all ordinary results: eax/edx = x86 lane masks of sign / zero lanes
// (zero_mask_in_edx false: no zero lanes; all_zero: every lane is zero). One table index gives the MAC
// nibbles and Z/S of the active lanes, published straight from registers. This replaces writing them to
// the result struct and then (ACC destinations) masking the MAC and rebuilding the status from it, which
// gave the same bits. For MADD/MSUB the sticky status also takes the multiply stage's Z/S from
// mul_stage. Clobbers eax, ecx, edx, r11 (only for a far table) and EFLAGS. Needs proper testing.
// overflow_lanes: a byte holding (in VU lane order, like accflag) lanes whose results overflowed (an
// overflowed ACC kept, or a product beyond E=255 giving +-max). The written ones add MAC O and status O;
// eax/edx must already show their sign and no zero.
static void mVUemitSoftFastFlagWriteback(microVU& mVU, VuUpperFmacSoftDescriptor op, bool zero_mask_in_edx,
	bool all_zero, const x32& mul_stage = xEmptyReg, const xIndirect8* overflow_lanes = nullptr)
{
	const bool write_mac = mFLAG.doFlag;
	const bool write_status = mVUupperSoftNeedsStatusValue(mVU);
	if (!write_mac && !write_status)
		return;
	const u32 lanes = s_vu_soft_lane_mask[_X_Y_Z_W];
	xSHL(eax, 4);
	if (all_zero)
		xOR(eax, 0xf);
	else if (zero_mask_in_edx)
		xOR(eax, edx);
	// eax/edx come from MOVMSKPS, so the index is already within 0..255 when every lane is active.
	if (lanes != 0xf)
		xAND(eax, lanes | (lanes << 4));
	if (write_status)
	{
		xMOVZX(edx, ptr8[mVUemitTableAddress(&s_vu_soft_mac_status, rax, 1, offsetof(VuSoftMacStatusTable, status))]);
		if (overflow_lanes)
		{
			xTEST(*overflow_lanes, _X_Y_Z_W);
			xSETNZ(cl);
			xMOVZX(ecx, cl);
			xSHL(ecx, 3); // O
			xOR(edx, ecx);
		}
	}
	if (write_mac)
	{
		xMOVZX(eax, ptr8[mVUemitTableAddress(&s_vu_soft_mac_status, rax, 1)]);
		if (overflow_lanes)
		{
			xMOVZX(ecx, *overflow_lanes);
			xAND(ecx, _X_Y_Z_W);
			xSHL(ecx, 12);
			xOR(eax, ecx);
		}
		mVUallocMFLAGb(mVU, eax, mFLAG.write);
	}
	if (write_status)
	{
		xMOV(ecx, edx);
		if (op.IsMultiplyAdd())
		{
			pxAssert(!mul_stage.IsEmpty());
			xOR(ecx, mul_stage);
		}
		mVUemitSoftSFlagWriteback(mVU, edx, ecx);
	}
}

static void mVUemitSoftMFlagWriteback(microVU& mVU, int result_offset)
{
	const auto resultPtr = [result_offset](int offset) {
		return ptr32[rsp + result_offset + offset];
	};

	if (mFLAG.doFlag)
	{
		xMOV(gprT1, resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)));
		mVUallocMFLAGb(mVU, gprT1, mFLAG.write);
	}
}

static void mVUemitSoftMaskInactiveAccFlags(microVU& mVU, int result_offset, bool multiply_add)
{
	const auto resultPtr = [result_offset](int offset) {
		return ptr32[rsp + result_offset + offset];
	};
	const u32 lane_mask = static_cast<u32>(_X_Y_Z_W);
	const u32 mac_mask = lane_mask | (lane_mask << 4) | (lane_mask << 8) | (lane_mask << 12);

	if (lane_mask != 0xf || mFLAG.doFlag)
		xAND(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), mac_mask);
	if (!mVUupperSoftNeedsStatusValue(mVU))
		return;
	mVUemitUpperStatusFromMacFlags(
		resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)),
		resultPtr(offsetof(VuSoftFmacJitResult, status_flags)));
	if (!multiply_add)
		return;
	xOR(gprT2, resultPtr(offsetof(VuSoftFmacJitResult, mul_stage_status_flags)));
	xMOV(resultPtr(offsetof(VuSoftFmacJitResult, sticky_status_flags)), gprT2);
}

// FMAC semantics are shared; micro mode publishes a delayed flag instance.
static void mVUemitSoftSFlagWriteback(microVU& mVU, const x32& current, const x32& sticky)
{
	const x32& status = mVU.cop2 ? gprF0 : getFlagReg(sFLAG.write);
	if (!mVU.cop2)
		xMOV(status, getFlagReg(sFLAG.lastWrite));
	xAND(status, ~0x3ff00u);
	if (g_cpu.hasFastPext)
	{
		// Scatter the Z/S/U/O nibbles straight to their flag-register bits: current 0,1,2,3 -> 11,12,16,17
		// and sticky 0,1,2,3 -> 3,4,22,23 (same as the shift/mask sequence below, 6 instead of 14
		// instructions; this runs after every soft FMAC whose status is live). Needs proper testing.
		xPDEP(eax, current, ptr32[&s_vu_soft_hot.status_current_bits]);
		xOR(status, eax);
		xPDEP(eax, sticky, ptr32[&s_vu_soft_hot.status_sticky_bits]);
		xOR(status, eax);
		return;
	}
	xMOV(eax, current);
	xSHL(eax, 11);
	xAND(eax, 0x1800);
	xOR(status, eax);
	xSHL(current, 14);
	xAND(current, 0x30000);
	xOR(status, current);
	xMOV(eax, sticky);
	xSHL(eax, 3);
	xAND(eax, 0x18);
	xOR(status, eax);
	xSHL(sticky, 20);
	xAND(sticky, 0xc00000);
	xOR(status, sticky);
}

static void mVUemitSoftFlagWriteback(microVU& mVU, int result_offset, VuUpperFmacSoftDescriptor op)
{
	if (op.WritesAcc() && (mFLAG.doFlag || mVUupperSoftNeedsStatusValue(mVU)))
		mVUemitSoftMaskInactiveAccFlags(mVU, result_offset, op.IsMultiplyAdd());
	mVUemitSoftMFlagWriteback(mVU, result_offset);
	if (mVUupperSoftNeedsStatusValue(mVU))
	{
		const auto resultPtr = [result_offset](int offset) {
			return ptr32[rsp + result_offset + offset];
		};
		xMOV(edx, resultPtr(offsetof(VuSoftFmacJitResult, status_flags)));
		if (op.IsMultiplyAdd())
			xMOV(ecx, resultPtr(offsetof(VuSoftFmacJitResult, sticky_status_flags)));
		else
			xMOV(ecx, edx);
		mVUemitSoftSFlagWriteback(mVU, edx, ecx);
	}
}

// accflag only ever holds the four lane bits (0xf), so the inline paths test and clear it with
// byte-sized operations (3 bytes shorter than the imm32 forms).
static void mVUemitUpperInlineSoftAccOverflowWriteback(microVU& mVU, int result_offset)
{
	const auto resultPtr = [result_offset](int offset) {
		return ptr32[rsp + result_offset + offset];
	};

	xMOVZX(gprT1, ptr8[&mVU.regs().accflag]); // byte loads after the byte RMWs forward
	xAND(gprT1, ~static_cast<u32>(_X_Y_Z_W));
	xMOV(gprT2, resultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)));
	xAND(gprT2, static_cast<u32>(_X_Y_Z_W));
	xOR(gprT1, gprT2);
	xMOV(ptr32[&mVU.regs().accflag], gprT1);
}


static void mVUemitUpperInlineExtractOperand(const x32& dst, const xmm& operand, VuUpperFmacSoftDescriptor op, int lane)
{
	const int variant = op.OperandVariant();
	const int operand_lane = variant >= 3 ? variant - 3 : (variant == 0 ? lane : 0);
	mVUemitExtractLane(dst, operand, operand_lane);
}

static void mVUemitUpperInlinePrepareOperand(const xmm& prepared, const xmm& operand, int variant)
{
	// Broadcast straight from the source (non-destructive PSHUFD under AVX) instead of MOVAPS + PSHUFD.
	if (variant != 0)
		xPSHUF.D(prepared, operand, variant >= 3 ? (variant - 3) * 0x55 : 0);
	else
		xMOVAPS(prepared, operand);
}

// dst = src with the lanes outside the write mask set to 1.0, as one non-destructive BLENDPS instead of
// MOVAPS + BLENDPS (a plain copy when every lane is written).
static void mVUemitUpperInlineCopyInactiveOne(microVU& mVU, const xmm& dst, const xmm& src)
{
	if (_X_Y_Z_W != 0xf)
		xBLEND.PS(dst, src, ptr128[s_vu_soft_float_one], (~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf);
	else
		xMOVAPS(dst, src);
}

// mVUemitUpperInlinePrepareOperand followed by the inactive-lane 1.0 blend, without the copy in between.
static void mVUemitUpperInlinePrepareOperandOne(microVU& mVU, const xmm& prepared, const xmm& operand, int variant)
{
	if (variant == 0)
	{
		mVUemitUpperInlineCopyInactiveOne(mVU, prepared, operand);
		return;
	}
	mVUemitUpperInlinePrepareOperand(prepared, operand, variant);
	if (_X_Y_Z_W != 0xf)
		xBLEND.PS(prepared, ptr128[s_vu_soft_float_one], (~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf);
}

static void mVUemitUpperInlineCommitResult(microVU& mVU, const xmm& destination, const xmm& result)
{
	if (_XYZW_SS)
	{
		const int active_lane = _X ? 0 : (_Y ? 1 : (_Z ? 2 : 3));
		mVUemitExtractLane(eax, result, active_lane);
		xPINSR.D(destination, eax, 0);
	}
	else if (_X_Y_Z_W == 0xf)
	{
		xMOVAPS(destination, result);
	}
	else
	{
		xBLEND.PS(destination, result, s_vu_soft_lane_mask[_X_Y_Z_W]);
	}
}

static void mVUemitUpperInlineAddSubExactLane(microVU& mVU, int result_offset, int scratch_base,
	VuUpperFmacSoftDescriptor op, const xmm& source, const xmm& operand, const xmm& destination, int lane)
{
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;
	const int add_self = scratch_base;
	const int add_other = add_self + 4;
	const int add_exponent = add_other + 4;
	const int add_sign = add_exponent + 4;
	const int add_shift = add_sign + 4;
	const int lane_flags = add_shift + 4;
	const int lane_shift = 3 - lane;
	const auto resultPtr = [result_offset](int offset) {
		return ptr32[rsp + result_offset + offset];
	};
	mVUemitExtractLane(eax, source, lane);
	xMOV(ptr32[rsp + add_self], eax);
	mVUemitUpperInlineExtractOperand(edx, operand, op, lane);
	if (op.IsKind(VuUpperFmacSoftKind::Sub))
		xXOR(edx, 0x80000000);
	xMOV(ptr32[rsp + add_other], edx);
	xMOV(ptr32[rsp + lane_flags], 0);

	xMOV(ecx, eax);
	xSHR(ecx, 23);
	xAND(ecx, 0xff);
	xMOV(edx, ptr32[rsp + add_other]);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xTEST(ecx, ecx);
	xForwardJZ32 add_self_denormal;
	xTEST(edx, edx);
	xForwardJZ32 add_other_denormal;

	xSUB(ecx, edx);
	xCMP(ecx, 25);
	xForwardJGE32 add_result_self_large_diff;
	xCMP(ecx, -25);
	xForwardJLE32 add_result_other_large_diff;
	xCMP(ecx, 0);
	xForwardJG32 add_truncate_other;
	xForwardJZ32 add_operands_ready;

	xNEG(ecx);
	xDEC(ecx);
	xMOV(edx, 0xffffffff);
	xSHL(edx, cl);
	xINC(ecx);
	xAND(ptr32[rsp + add_self], edx);
	xMOV(eax, ptr32[rsp + add_self]);
	xMOV(edx, ptr32[rsp + add_other]);
	xMOV(ptr32[rsp + add_self], edx);
	xMOV(ptr32[rsp + add_other], eax);
	xForwardJump32 add_operands_ready_from_other;

	add_truncate_other.SetTarget();
	xDEC(ecx);
	xMOV(edx, 0xffffffff);
	xSHL(edx, cl);
	xINC(ecx);
	xAND(ptr32[rsp + add_other], edx);

	add_operands_ready.SetTarget();
	add_operands_ready_from_other.SetTarget();
	xMOV(ptr32[rsp + add_shift], ecx);
	xMOV(eax, ptr32[rsp + add_self]);
	xMOV(edx, eax);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xMOV(ptr32[rsp + add_exponent], edx);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xSHL(eax, 6);
	xMOV(ptr32[rsp + add_self], eax);

	xMOV(eax, ptr32[rsp + add_other]);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xSHL(eax, 6);
	xMOV(ecx, ptr32[rsp + add_shift]);
	xSAR(eax, cl);
	xADD(eax, ptr32[rsp + add_self]);
	xMOV(edx, eax);
	xAND(edx, 0x80000000);
	xMOV(ptr32[rsp + add_sign], edx);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xForwardJZ32 add_result_zero;

	xBSR(ecx, eax);
	xMOV(edx, ptr32[rsp + add_exponent]);
	xADD(edx, ecx);
	xSUB(edx, 29);
	xMOV(ptr32[rsp + add_exponent], edx);
	xCMP(ecx, 23);
	xForwardJLE32 add_normalize_left;
	xSUB(ecx, 23);
	xSHR(eax, cl);
	xForwardJump32 add_normalized;

	add_normalize_left.SetTarget();
	xNEG(ecx);
	xADD(ecx, 23);
	xSHL(eax, cl);

	add_normalized.SetTarget();
	xAND(eax, 0x7fffff);
	xMOV(edx, ptr32[rsp + add_exponent]);
	xCMP(edx, 255);
	xForwardJG32 add_overflow_result;
	xCMP(edx, 1);
	xForwardJL32 add_underflow_result;
	xSHL(edx, 23);
	xOR(eax, edx);
	xOR(eax, ptr32[rsp + add_sign]);
	xForwardJump32 add_result_ready;

	add_overflow_result.SetTarget();
	xMOV(eax, ptr32[rsp + add_sign]);
	xOR(eax, 0x7fffffff);
	xMOV(ptr32[rsp + lane_flags], lane_overflow);
	xForwardJump32 add_result_ready_from_overflow;

	add_underflow_result.SetTarget();
	xOR(eax, ptr32[rsp + add_sign]);
	xMOV(ptr32[rsp + lane_flags], lane_underflow);
	xForwardJump32 add_result_ready_from_underflow;

	add_result_zero.SetTarget();
	xXOR(eax, eax);
	xForwardJump32 add_result_ready_from_zero;

	add_self_denormal.SetTarget();
	xTEST(edx, edx);
	xForwardJZ32 add_both_denormal;
	xMOV(eax, ptr32[rsp + add_other]);
	xForwardJump32 add_result_ready_from_self_denormal;

	add_both_denormal.SetTarget();
	xMOV(eax, ptr32[rsp + add_self]);
	xAND(eax, 0x80000000);
	xMOV(edx, ptr32[rsp + add_other]);
	xAND(eax, edx);
	xForwardJump32 add_result_ready_from_both_denormal;

	add_other_denormal.SetTarget();
	add_result_self_large_diff.SetTarget();
	xMOV(eax, ptr32[rsp + add_self]);
	xForwardJump32 add_result_ready_from_self;

	add_result_other_large_diff.SetTarget();
	xMOV(eax, ptr32[rsp + add_other]);

	add_result_ready.SetTarget();
	add_result_ready_from_overflow.SetTarget();
	add_result_ready_from_underflow.SetTarget();
	add_result_ready_from_zero.SetTarget();
	add_result_ready_from_self_denormal.SetTarget();
	add_result_ready_from_both_denormal.SetTarget();
	add_result_ready_from_self.SetTarget();
	xPINSR.D(destination, eax, _XYZW_SS ? 0 : lane);

	xTEST(eax, 0x80000000);
	xForwardJZ8 result_positive;
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0010u << lane_shift);
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x2);
	result_positive.SetTarget();
	xTEST(ptr32[rsp + lane_flags], lane_underflow);
	xForwardJZ8 result_not_underflow;
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0101u << lane_shift);
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x5);
	xForwardJump32 result_flags_ready;
	result_not_underflow.SetTarget();
	xMOV(edx, eax);
	xAND(edx, 0x7fffffff);
	xForwardJNZ8 result_not_zero;
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0001u << lane_shift);
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x1);
	xForwardJump32 result_flags_ready_from_zero;
	result_not_zero.SetTarget();
	xTEST(ptr32[rsp + lane_flags], lane_overflow);
	xForwardJZ8 result_flags_ready_nonexception;
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x1000u << lane_shift);
	xOR(resultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x8);
	result_flags_ready.SetTarget();
	result_flags_ready_from_zero.SetTarget();
	result_flags_ready_nonexception.SetTarget();

	if (op.WritesAcc())
	{
		const u32 lane_bit = 1u << lane_shift;
		xTEST(ptr32[rsp + lane_flags], lane_overflow);
		xForwardJZ8 result_acc_not_overflow;
		xOR(resultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)), lane_bit);
		result_acc_not_overflow.SetTarget();
	}
}

// Pretruncate the smaller add/sub operand in place, before the host add.
// On entry diff holds the per-lane integer exponent difference a - b; on
// exit a and b are masked and diff, t0, t1 are clobbered.
//
// Rewrite of the add/sub mask from LRPS2 (libretro/ps2): 09b95ddf9 and
// 91406b3be (mVUmaskAddSubFusedAVX512). The keep mask ~0 << (|d|-1) is built
// directly with VPSLLVD; counts of 32 and above, including the -1 of equal
// exponents, shift to zero. Folding |d| > 24 into the shifted value makes the
// mask zero there, so the operand flushes to +0 as the old
// SRLV/SLLV-by-32 did. The larger operand is passed through by OR-ing the
// side select into the mask instead of swapping the operands with BLENDV,
// which leaves no BLENDV or PMAXSD in the stage. Needs proper testing on the
// AVX2-only fallback.
static void mVUemitUpperSoftAddSubPretruncate(const xmm& a, const xmm& b, const xmm& diff,
	const xmm& t0, const xmm& t1)
{
	xPABS.D(t0, diff);
	xPSUB.D(t0, ptr128[s_vu_soft_one]);          // s = |d| - 1
	xMOVAPS(t1, ptr128[s_vu_soft_exp_24]);
	xPCMP.GTD(t1, t0);                           // s <= 23, i.e. |d| <= 24
	xVPSLLVD(t1, t1, t0);                        // M = keep & ~big
	xPCMP.GTD(t0, diff, ptr128[s_vu_soft_all_ones]); // d >= 0: a is not the smaller side
	if (x86Emitter::avx512.HasCore())
	{
		xVPTERNLOGD(a, t1, t0, 0xE0);            // a &= M | ge0
		xPCMP.GTD(diff, ptr128[s_vu_soft_zero]); // d > 0: b is the smaller side
		xVPTERNLOGD(b, t1, diff, 0xD0);          // b &= M | ~pos
	}
	else
	{
		xPOR(t0, t1);
		xPAND(a, t0);
		xPCMP.GTD(diff, ptr128[s_vu_soft_zero]);
		xPANDN(t1, t1, diff);                    // pos & ~M
		xPANDN(b, t1, b);
	}
}

static void mVUemitUpperInlineAddSubExactResult(microVU& mVU, VuUpperFmacSoftDescriptor op)
{
	{
		// The inline path only clobbers allocator-visible EDX. Keep the other
		// caller-saved VI mappings live across the common packed path.
		mVU.regAlloc->writeBackReg(edx, true);
		mVU.regAlloc->clearGPR(edx);
	}
	constexpr sptr result_offset = 0;
	const auto resultPtr = [](int offset) {
		return ptr32[rsp + result_offset + offset];
	};
	const int variant = op.OperandVariant();
	const xmm& source = mVU.regAlloc->allocReg(_Fs_);
	xmm operand;
	if (variant == 1)
	{
		operand = mVU.regAlloc->allocReg(33);
	}
	else if (variant == 2)
	{
		operand = mVU.regAlloc->allocReg();
		getQreg(operand, mVUinfo.readQ);
	}
	else
	{
		operand = mVU.regAlloc->allocReg(_Ft_);
	}
	const int destination_reg = op.WritesAcc() ? 32 : _Fd_;
	const int destination_load = _X_Y_Z_W == 0xf ? -1 : destination_reg;
	const xmm& destination = mVU.regAlloc->allocReg(destination_load, destination_reg, _X_Y_Z_W);
	const bool can_use_vector_native =
		g_cpu.vectorISA >= ProcessorFeatures::VectorISA::AVX2 && _X_Y_Z_W != 0;
	const bool use_packed_native = can_use_vector_native && !_XYZW_SS;
	const bool switch_mxcsr = mVUupperSoftNeedsTruncateMxcsr(mVU);
	const FPControlRegister& vu_fpcr =
		mVU.index == 0 ? EmuConfig.Cpu.VU0FPCR : EmuConfig.Cpu.VU1FPCR;
	const bool native_ps2_zero =
		vu_fpcr.GetFlushToZero() && vu_fpcr.GetDenormalsAreZero();
	const bool use_stackless_scalar_flags = can_use_vector_native && !switch_mxcsr &&
	                                        _XYZW_SS && (mFLAG.doFlag || sFLAG.doFlag);
	const bool use_stackless_add = can_use_vector_native && !switch_mxcsr &&
	                               ((!mFLAG.doFlag && !sFLAG.doFlag) || use_stackless_scalar_flags);
	const bool use_avx512_masks = use_packed_native && x86Emitter::avx512.HasCore();
	const bool use_vector_temporaries = use_packed_native || use_stackless_add;
	const int scratch_base = use_packed_native ? VU_SOFT_ADD_REPAIR_CONTEXT_SIZE :
	                                             ((sizeof(VuSoftFmacJitResult) + 15) & ~15);
	const int packed_destination = scratch_base;
	const int packed_shift = packed_destination + 16;
	const int scratch_end = packed_shift + (use_avx512_masks ? 0 : 16);
	const int stack_size = (scratch_end + 15) & ~15;
	xmm native_source, native_operand, work, shift_mask, native_guard;
	if (use_vector_temporaries)
	{
		native_source = mVU.regAlloc->allocReg();
		native_operand = mVU.regAlloc->allocReg();
		work = mVU.regAlloc->allocReg();
		shift_mask = mVU.regAlloc->allocReg();
		native_guard = _X_Y_Z_W == 0xf ? destination : mVU.regAlloc->allocReg();
	}
	std::optional<xForwardJump32> stackless_add_finished;
	std::optional<xForwardJump32> stackless_add_zero_input_failed;
	std::optional<xForwardJump32> stackless_add_input_failed;
	std::optional<xForwardJump32> stackless_add_result_failed;
	if (use_stackless_add)
	{
		// Build each value straight from its input (non-destructive VEX forms): the first operation reads
		// the input register, later ones the native copy, and only an untouched value needs a MOVAPS.
		const auto from = [](bool& started, const xmm& input, const xmm& native) -> const xmm& {
			const bool first = !started;
			started = true;
			return first ? input : native;
		};
		bool source_started = false, operand_started = false;
		const int scalar_lane = _X ? 0 : (_Y ? 1 : (_Z ? 2 : 3));
		const bool blend_inactive = _X_Y_Z_W != 0xf && !_XYZW_SS;
		const u8 inactive_mask = (~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf;
		if (_XYZW_SS)
			xPSHUF.D(native_source, from(source_started, source, native_source), scalar_lane * 0x55);
		if (blend_inactive)
			xBLEND.PS(native_source, from(source_started, source, native_source), ptr128[s_vu_soft_float_one], inactive_mask);
		if (!source_started)
			xMOVAPS(native_source, source);
		if (variant != 0)
			xPSHUF.D(native_operand, from(operand_started, operand, native_operand), variant >= 3 ? (variant - 3) * 0x55 : 0);
		else if (_XYZW_SS)
			xPSHUF.D(native_operand, from(operand_started, operand, native_operand), scalar_lane * 0x55);
		if (op.IsKind(VuUpperFmacSoftKind::Sub))
			xPXOR(native_operand, from(operand_started, operand, native_operand), ptr128[s_vu_soft_sign]);
		if (blend_inactive)
			xBLEND.PS(native_operand, from(operand_started, operand, native_operand), ptr128[s_vu_soft_float_one], inactive_mask);
		if (!operand_started)
			xMOVAPS(native_operand, operand);

		// DAZ already canonicalizes PS2-zero inputs for host arithmetic. Raw
		// exponent extraction remains necessary for the PS2 alignment rule.
		xPAND(work, native_source, ptr128[s_vu_soft_exp_field]);
		xPAND(shift_mask, native_operand, ptr128[s_vu_soft_exp_field]);
		if (native_ps2_zero)
		{
			if (use_stackless_scalar_flags)
			{
				// Flag-producing scalar operations need to distinguish exact
				// cancellation from a flushed underflow. Keep PS2-zero operands
				// on the complete integer path where their sign rules are explicit.
				xPMIN.UD(native_guard, work, shift_mask);
				xPTEST(native_guard, native_guard);
				stackless_add_zero_input_failed.emplace(Jcc_Zero);
			}
			// Restrict the common path to operands whose sum cannot reach exponent
			// 255. This also excludes extended inputs and makes the post-add upper
			// boundary check unnecessary.
			xPMAX.UD(native_guard, work, shift_mask);
			xPCMP.GTD(native_guard, ptr128[s_vu_soft_exp_field_253]);
			xPTEST(native_guard, native_guard);
			stackless_add_input_failed.emplace(Jcc_NotZero);
		}
		else
		{
			xPCMP.EQD(native_guard, work, ptr128[s_vu_soft_exp_field]);
			xMOVMSKPS(eax, native_guard);
			const bool stackless_ternlog = x86Emitter::avx512.HasCore();
			xPCMP.EQD(native_guard, work, ptr128[s_vu_soft_zero]);
			if (stackless_ternlog)
				xVPTERNLOGD(native_source, native_guard, ptr128[s_vu_soft_abs], 0x70); // source & ~(zero & abs); needs proper testing
			else
			{
				xPAND(native_guard, ptr128[s_vu_soft_abs]);
				xPXOR(native_guard, ptr128[s_vu_soft_all_ones]);
				xPAND(native_source, native_guard);
			}

			xPCMP.EQD(native_guard, shift_mask, ptr128[s_vu_soft_exp_field]);
			xMOVMSKPS(edx, native_guard);
			xOR(eax, edx);
			xPCMP.EQD(native_guard, shift_mask, ptr128[s_vu_soft_zero]);
			if (stackless_ternlog)
				xVPTERNLOGD(native_operand, native_guard, ptr128[s_vu_soft_abs], 0x70);
			else
			{
				xPAND(native_guard, ptr128[s_vu_soft_abs]);
				xPXOR(native_guard, ptr128[s_vu_soft_all_ones]);
				xPAND(native_operand, native_guard);
			}
			xTEST(eax, eax);
			stackless_add_input_failed.emplace(Jcc_NotZero);
		}

		// Pretruncate the smaller operand exactly as the packed flag-producing path.
		xPSUB.D(work, shift_mask);
		xPSRA.D(work, 23);
		mVUemitUpperSoftAddSubPretruncate(native_source, native_operand, work, shift_mask, native_guard);
		if (use_stackless_scalar_flags)
		{
			xPXOR(shift_mask, native_operand, ptr128[s_vu_soft_sign]);
			xPCMP.EQD(shift_mask, native_source);
		}

		if (!native_ps2_zero)
		{
			// A host zero is valid only for exact cancellation or two PS2-zero terms.
			xPXOR(work, native_operand, ptr128[s_vu_soft_sign]);
			xPCMP.EQD(work, native_source);
			xPAND(native_guard, native_source, ptr128[s_vu_soft_abs]);
			xPCMP.EQD(native_guard, ptr128[s_vu_soft_zero]);
			xPAND(shift_mask, native_operand, ptr128[s_vu_soft_abs]);
			xPCMP.EQD(shift_mask, ptr128[s_vu_soft_zero]);
			xPAND(native_guard, shift_mask);
			xPOR(work, native_guard);
		}
		xADD.PS(native_source, native_operand);

		if (!native_ps2_zero)
		{
			xPAND(native_operand, native_source, ptr128[s_vu_soft_abs]);
			xPCMP.GTD(shift_mask, native_operand, ptr128[s_vu_soft_max_safe]);
			xMOVAPS(native_guard, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_guard, native_operand);
			xPANDN(work, native_guard);
			xPOR(shift_mask, work);
			xPTEST(shift_mask, shift_mask);
			stackless_add_result_failed.emplace(Jcc_NotZero);
		}

		if (_XYZW_SS)
			xMOVSS(destination, native_source); // lane 0 only, upper lanes of destination kept
		else if (_X_Y_Z_W == 0xf)
			xMOVAPS(destination, native_source);
		else
			xBLEND.PS(destination, native_source, s_vu_soft_lane_mask[_X_Y_Z_W]);
		if (op.WritesAcc())
			xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
		if (use_stackless_scalar_flags)
		{
			constexpr sptr scalar_result_offset = 0;
			constexpr int scalar_stack_size = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
			const auto scalarResultPtr = [](int offset) {
				return ptr32[rsp + scalar_result_offset + offset];
			};
			const int lane_shift = 3 - scalar_lane;
			mVUemitUpperSoftStackAlloc(scalar_stack_size);
			xMOV(scalarResultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0);
			xMOV(scalarResultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0);
			xMOV(scalarResultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)), 0);
			xMOVD(eax, native_source);
			xTEST(eax, 0x80000000);
			xForwardJZ8 scalar_result_positive;
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0010u << lane_shift);
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x2);
			scalar_result_positive.SetTarget();
			xMOV(edx, eax);
			xAND(edx, 0x7fffffff);
			xForwardJNZ8 scalar_result_flags_ready;
			xMOVMSKPS(edx, shift_mask);
			xTEST(edx, 1);
			xForwardJZ8 scalar_result_underflow;
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0001u << lane_shift);
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x1);
			xForwardJump8 scalar_result_flags_ready_from_zero;
			scalar_result_underflow.SetTarget();
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0101u << lane_shift);
			xOR(scalarResultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0x5);
			scalar_result_flags_ready.SetTarget();
			scalar_result_flags_ready_from_zero.SetTarget();
			if (op.WritesAcc())
				mVUemitUpperInlineSoftAccOverflowWriteback(mVU, scalar_result_offset);
			mVUemitSoftFlagWriteback(mVU, scalar_result_offset, op);
			mVUemitUpperSoftStackFree(scalar_stack_size);
		}
		mVUemitSoftProfileCount(AVX512Profile::VuAddSubStacklessDone);
		stackless_add_finished.emplace();
		if (stackless_add_zero_input_failed.has_value())
			stackless_add_zero_input_failed->SetTarget();
		if (stackless_add_input_failed.has_value())
			stackless_add_input_failed->SetTarget();
		if (stackless_add_result_failed.has_value())
			stackless_add_result_failed->SetTarget();
	}

	mVUemitSoftProfileCount(use_stackless_add ? AVX512Profile::VuAddSubStacklessFallback :
	                                            AVX512Profile::VuAddSubFlagPath);
	if (!use_stackless_add && switch_mxcsr)
		mVUemitSoftProfileCount(AVX512Profile::VuAddSubMxcsrPath);
	mVUemitUpperSoftStackAlloc(stack_size);
	const auto emit_clear_result_flags = [&]() {
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0);
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, status_flags)), 0);
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)), 0);
	};
	// The packed path only needs the result struct on its (cold) repair edge.
	if (!use_packed_native)
		emit_clear_result_flags();

	const auto emit_exact = [&]() {
		if (_X)
			mVUemitUpperInlineAddSubExactLane(mVU, result_offset, scratch_base, op, source, operand, destination, 0);
		if (_Y)
			mVUemitUpperInlineAddSubExactLane(mVU, result_offset, scratch_base, op, source, operand, destination, 1);
		if (_Z)
			mVUemitUpperInlineAddSubExactLane(mVU, result_offset, scratch_base, op, source, operand, destination, 2);
		if (_W)
			mVUemitUpperInlineAddSubExactLane(mVU, result_offset, scratch_base, op, source, operand, destination, 3);
	};

	if (use_packed_native)
	{
		if (_X_Y_Z_W != 0xf)
			xMOVAPS(ptr128[rsp + packed_destination], destination);
		xMOVAPS(native_source, source);
		xMOVAPS(native_operand, operand);
		if (variant != 0)
			xPSHUF.D(native_operand, native_operand, variant >= 3 ? (variant - 3) * 0x55 : 0);
		if (op.IsKind(VuUpperFmacSoftKind::Sub))
			xPXOR(native_operand, ptr128[s_vu_soft_sign]);
		if (_X_Y_Z_W != 0xf)
		{
			const u8 inactive_mask = (~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf;
			xBLEND.PS(native_source, ptr128[s_vu_soft_float_one], inactive_mask);
			xBLEND.PS(native_operand, ptr128[s_vu_soft_float_one], inactive_mask);
		}

		std::optional<xForwardJump32> use_repair_from_result;

		xPSRL.D(work, native_source, 23);
		xPAND(work, ptr128[s_vu_soft_exp_mask]);
		xPCMP.EQD(native_guard, work, ptr128[s_vu_soft_exp_255]);
		xMOVMSKPS(eax, native_guard);
		xPCMP.EQD(native_guard, work, ptr128[s_vu_soft_zero]);
		if (use_avx512_masks)
			xVPTERNLOGD(native_source, native_guard, ptr128[s_vu_soft_abs], 0x70); // native_source & ~(zero & abs)
		else
		{
			xPAND(native_guard, ptr128[s_vu_soft_abs]);
			xPXOR(native_guard, ptr128[s_vu_soft_all_ones]);
			xPAND(native_source, native_guard);
		}

		xPSRL.D(shift_mask, native_operand, 23);
		xPAND(shift_mask, ptr128[s_vu_soft_exp_mask]);
		xPCMP.EQD(native_guard, shift_mask, ptr128[s_vu_soft_exp_255]);
		xMOVMSKPS(edx, native_guard);
		xOR(eax, edx);
		xPCMP.EQD(native_guard, shift_mask, ptr128[s_vu_soft_zero]);
		if (use_avx512_masks)
			xVPTERNLOGD(native_operand, native_guard, ptr128[s_vu_soft_abs], 0x70); // native_operand & ~(zero & abs)
		else
		{
			xPAND(native_guard, ptr128[s_vu_soft_abs]);
			xPXOR(native_guard, ptr128[s_vu_soft_all_ones]);
			xPAND(native_operand, native_guard);
		}

		xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xForwardJNZ32 use_repair_from_input;

		xPSUB.D(work, shift_mask);
		mVUemitUpperSoftAddSubPretruncate(native_source, native_operand, work, shift_mask, native_guard);

		// FTZ can turn a true PS2 underflow into host zero. Only exact
		// cancellation and two PS2-zero operands may accept a zero result.
		xPXOR(native_guard, native_operand, ptr128[s_vu_soft_sign]);
		if (use_avx512_masks)
			xVPCMPD(k1, native_guard, native_source, 0);
		else
			xPCMP.EQD(native_guard, native_source);
		if (use_avx512_masks)
		{
			// Both terms zero <=> ((a | b) & abs) == 0.
			xPOR(work, native_source, native_operand);
			xVPTESTNMD(k2, work, ptr128[s_vu_soft_abs]);
			xKORW(k1, k1, k2);
		}
		else
		{
			xPAND(work, native_source, ptr128[s_vu_soft_abs]);
			xPAND(shift_mask, native_operand, ptr128[s_vu_soft_abs]);
			xPCMP.EQD(work, ptr128[s_vu_soft_zero]);
			xPCMP.EQD(shift_mask, ptr128[s_vu_soft_zero]);
			xPAND(work, shift_mask);
			xPOR(native_guard, work);
			xMOVAPS(ptr128[rsp + packed_shift], native_guard);
		}

		if (switch_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_mxcsr]);
		xADD.PS(native_source, native_operand);
		if (switch_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);

		xPAND(native_operand, native_source, ptr128[s_vu_soft_abs]);
		if (use_avx512_masks)
		{
			xVPCMPD(k2, native_operand, ptr128[s_vu_soft_max_safe], 6);
			xVPCMPD(k3, native_operand, ptr128[s_vu_soft_hidden_bit], 1);
			xKANDNW(k3, k1, k3);
			xKORTESTW(k2, k3); // the union is formed on the (cold) repair edge
			use_repair_from_result.emplace(Jcc_NotZero);
		}
		else
		{
			xPCMP.GTD(shift_mask, native_operand, ptr128[s_vu_soft_max_safe]);
			xMOVAPS(native_guard, ptr128[rsp + packed_shift]);
			xMOVAPS(work, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(work, native_operand);
			xPANDN(native_guard, work);
			xPOR(shift_mask, native_guard);
			xMOVMSKPS(eax, shift_mask);
			xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			use_repair_from_result.emplace(Jcc_NotZero);
		}

		if (_X_Y_Z_W == 0xf)
		{
			xMOVAPS(destination, native_source);
		}
		else
		{
			xMOVAPS(destination, ptr128[rsp + packed_destination]);
			xBLEND.PS(destination, native_source, s_vu_soft_lane_mask[_X_Y_Z_W]);
		}
		// MAC/status of the active lanes straight from registers (see mVUemitSoftFastFlagWriteback);
		// ACC destinations clear their overflow bits like the repair path's zero overflow mask did.
		if (mFLAG.doFlag || mVUupperSoftNeedsStatusValue(mVU))
		{
			xMOVMSKPS(eax, native_source);
			if (use_avx512_masks)
			{
				xVPTESTNMD(k2, native_source, ptr128[s_vu_soft_abs]);
				xKMOVW(edx, k2);
			}
			else
			{
				xPAND(work, native_source, ptr128[s_vu_soft_abs]);
				xPCMP.EQD(work, ptr128[s_vu_soft_zero]);
				xMOVMSKPS(edx, work);
			}
			mVUemitSoftFastFlagWriteback(mVU, op, true, false);
		}
		if (op.WritesAcc())
			xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
		mVUemitUpperSoftStackFree(stack_size);
		// Repair edges (cold): the shared lane kernel, then the generic flag writeback.
		mVUColdSection repair_cold(mVU, "add_repair");
		std::optional<xForwardJump32> result_repair_mask_ready;
		if (use_repair_from_result.has_value())
		{
			use_repair_from_result->SetTarget();
			if (use_avx512_masks)
			{
				xKORW(k2, k2, k3);
				xKMOVW(eax, k2);
				result_repair_mask_ready.emplace();
			}
		}
		use_repair_from_input.SetTarget();
		if (result_repair_mask_ready.has_value())
			result_repair_mask_ready->SetTarget();
		// Both guarded edges leave an x86-lane bad mask in EAX. Convert it to
		// the architectural XYZW bit order consumed by the shared repair helper.
		xMOV64(rdx, reinterpret_cast<uptr>(s_vu_soft_lane_mask));
		xMOVZX(eax, ptr8[xAddressVoid(rdx, rax, 1)]);
		xAND(eax, static_cast<u32>(_X_Y_Z_W));
		emit_clear_result_flags();
		xMOV(resultPtr(VU_SOFT_ADD_REPAIR_BAD_MASK), eax);
		xMOV(resultPtr(VU_SOFT_ADD_REPAIR_ACTIVE_MASK), static_cast<u32>(_X_Y_Z_W));
		xMOVAPS(ptr128[rsp + VU_SOFT_ADD_REPAIR_SOURCE], source);
		xMOVAPS(work, operand);
		if (variant != 0)
			xPSHUF.D(work, work, variant >= 3 ? (variant - 3) * 0x55 : 0);
		if (op.IsKind(VuUpperFmacSoftKind::Sub))
			xPXOR(work, ptr128[s_vu_soft_sign]);
		xMOVAPS(ptr128[rsp + VU_SOFT_ADD_REPAIR_OPERAND], work);
		xLEA(rdx, ptr[rsp + result_offset]);
		mVUemitSoftProfileCount(AVX512Profile::VuAddSubRepair);
		xCALL(mVU.softAddLaneRepair);
		xMOVAPS(native_source, ptr128[rsp + VU_SOFT_RESULT_VALUE_OFFSET]);
		if (_X_Y_Z_W == 0xf)
			xMOVAPS(destination, native_source);
		else
		{
			xMOVAPS(destination, ptr128[rsp + packed_destination]);
			xBLEND.PS(destination, native_source, s_vu_soft_lane_mask[_X_Y_Z_W]);
		}
		if (op.WritesAcc())
			mVUemitUpperInlineSoftAccOverflowWriteback(mVU, result_offset);
		mVUemitSoftFlagWriteback(mVU, result_offset, op);
		mVUemitUpperSoftStackFree(stack_size);
	}
	else
	{
		emit_exact();
		if (op.WritesAcc())
			mVUemitUpperInlineSoftAccOverflowWriteback(mVU, result_offset);
		mVUemitSoftFlagWriteback(mVU, result_offset, op);
		mVUemitUpperSoftStackFree(stack_size);
	}
	if (stackless_add_finished.has_value())
		stackless_add_finished->SetTarget();
	mVU.regAlloc->clearNeeded(destination);
	if (use_vector_temporaries)
	{
		if (native_guard.Id != destination.Id)
			mVU.regAlloc->clearNeeded(native_guard);
		mVU.regAlloc->clearNeeded(shift_mask);
		mVU.regAlloc->clearNeeded(work);
		mVU.regAlloc->clearNeeded(native_operand);
		mVU.regAlloc->clearNeeded(native_source);
	}
	mVU.regAlloc->clearNeeded(operand);
	mVU.regAlloc->clearNeeded(source);
}

static void mVUGenerateSoftMulExactKernel(microVU& mVU)
{
	const bool use_avx512_scalar_booth = x86Emitter::avx512.HasCore();
	constexpr sptr fs_raw = 0;
	constexpr int operand_raw = fs_raw + 4;
	constexpr int product_raw = operand_raw + 4;
	constexpr int product_flags = product_raw + 4;
	constexpr int product_exponent = product_flags + 4;
	constexpr int mantissa_a = product_exponent + 4;
	constexpr int full_lo = mantissa_a + 4;
	constexpr int full_hi = full_lo + 4;
	constexpr int booth_negate = full_hi + 4;
	constexpr int booth_data = booth_negate + 8 * 4;
	constexpr int add3_values = booth_data + 8 * 4;
	constexpr int legacy_stack_size = (add3_values + 12 * 4 + 15) & ~15;
	const int stack_size = use_avx512_scalar_booth ? ((full_hi + 4 + 15) & ~15) : legacy_stack_size;
	constexpr int product_underflow = 1;
	constexpr int product_overflow = 2;
	mVU.softMulExact = xGetAlignedCallTarget();
	xSUB(rsp, stack_size);
	xMOV(ptr32[rsp + fs_raw], eax);
	xMOV(ptr32[rsp + operand_raw], edx);
	xXOR(eax, edx);
	xAND(eax, 0x80000000);
	xMOV(ptr32[rsp + product_raw], eax);
	xMOV(ptr32[rsp + product_flags], 0);

	xMOV(eax, ptr32[rsp + fs_raw]);
	xSHR(eax, 23);
	xAND(eax, 0xff);
	xForwardJZ32 product_zero_from_fs;
	xMOV(edx, ptr32[rsp + operand_raw]);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xForwardJZ32 product_zero_from_operand;
	xADD(eax, edx);
	xSUB(eax, 127);
	xMOV(ptr32[rsp + product_exponent], eax);
	xCMP(eax, 0);
	xForwardJL32 product_underflow_result;
	xCMP(eax, 255);
	xForwardJG32 product_overflow_result;
	xMOV(edx, ptr32[rsp + operand_raw]);
	xTEST(edx, 0x7fffff);
	xForwardJNZ8 product_requires_booth;
	xCMP(eax, 1);
	xForwardJL32 product_underflow_power_operand;
	xMOV(edx, ptr32[rsp + fs_raw]);
	xAND(edx, 0x7fffff);
	xSHL(eax, 23);
	xOR(eax, edx);
	xOR(eax, ptr32[rsp + product_raw]);
	xMOV(ptr32[rsp + product_raw], eax);
	xForwardJump32 product_ready_from_power_operand;

	product_requires_booth.SetTarget();
	xMOV(eax, ptr32[rsp + fs_raw]);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xMOV(ptr32[rsp + mantissa_a], eax);
	xMOV(ecx, ptr32[rsp + operand_raw]);
	xAND(ecx, 0x7fffff);
	xOR(ecx, 0x800000);
	xMOV(r9d, ecx);
	xUMUL(ecx);
	xMOV(ptr32[rsp + full_lo], eax);
	xMOV(ptr32[rsp + full_hi], edx);
	xAND(eax, 0x7fffff);
	xCMP(eax, 0x8000);
	xForwardJAE32 product_correction_not_visible;
	xMOV(ecx, ptr32[rsp + mantissa_a]);
	xTEST(ecx, 0x7fffff);
	xForwardJNZ32 product_requires_regular_booth_correction;
	xMOV(ecx, r9d);
	xAND(ecx, 0xffff);
	xMOV64(r11, reinterpret_cast<uptr>(MicroVUSoftFloatTables::first_one_correction_lookup));
	xMOVZX(ecx, ptr8[xAddressVoid(r11, rcx, 1)]);
	xSHL(ecx, 15);
	xSUB(ptr32[rsp + full_lo], ecx);
	xSBB(ptr32[rsp + full_hi], 0);
	xForwardJump32 product_first_one_correction_ready;
	product_requires_regular_booth_correction.SetTarget();
	if (use_avx512_scalar_booth)
	{
		X86SoftFloatEmitter::EmitScalarBoothCorrectionEVEX(mantissa_a, full_lo, full_hi);
	}
	else
	{
		xMOV64(r11, reinterpret_cast<uptr>(X86SoftFloatEmitter::ScalarBoothDecode));
		for (int bit = 0; bit < 8; bit++)
		{
			const u32 shift = bit * 2;
			xMOV(edx, ptr32[rsp + mantissa_a]);
			if (shift != 0)
				xSHL(edx, shift);
			xMOV(eax, r9d);
			if (bit == 0)
				xSHL(eax, 1);
			else
				xSHR(eax, shift - 1);
			xAND(eax, 7);
			xMOV(ecx, ptr32[xAddressVoid(r11, rax, 4)]);
			xMOV(r10d, ecx);
			xAND(r10d, 3);
			xMUL(edx, r10d);
			xSHR(ecx, 8);
			if (shift != 0)
				xSHL(ecx, shift);
			xMOV(ptr32[rsp + booth_negate + bit * 4], ecx);
			xNEG(ecx);
			xXOR(edx, ecx);
			xMOV(ptr32[rsp + booth_data + bit * 4], edx);
		}

		constexpr int t0_lo = add3_values + 0 * 4;
		constexpr int t0_hi = add3_values + 1 * 4;
		constexpr int t1_lo = add3_values + 2 * 4;
		constexpr int t1_hi = add3_values + 3 * 4;
		constexpr int t2_lo = add3_values + 4 * 4;
		constexpr int t2_hi = add3_values + 5 * 4;
		constexpr int t3_lo = add3_values + 6 * 4;
		constexpr int t3_hi = add3_values + 7 * 4;
		constexpr int t4_lo = add3_values + 8 * 4;
		constexpr int t4_hi = add3_values + 9 * 4;
		constexpr int t5_lo = add3_values + 10 * 4;
		constexpr int t5_hi = add3_values + 11 * 4;

		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 1 * 4, booth_data + 2 * 4, booth_data + 3 * 4, t0_lo, t0_hi);
		xAND(ptr32[rsp + booth_data + 4 * 4], ~0x7ffu);
		xMOV(eax, ptr32[rsp + booth_data + 5 * 4]);
		xMOV(ptr32[rsp + mantissa_a], eax);
		xAND(ptr32[rsp + booth_data + 5 * 4], ~0xfffu);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 4 * 4, booth_data + 5 * 4, booth_data + 6 * 4, t1_lo, t1_hi);
		xMOV(eax, ptr32[rsp + mantissa_a]);
		xAND(eax, 0x800);
		xOR(eax, ptr32[rsp + booth_negate + 6 * 4]);
		xOR(ptr32[rsp + t1_hi], eax);
		xMOV(eax, ptr32[rsp + mantissa_a]);
		xAND(eax, 0x400);
		xADD(eax, ptr32[rsp + booth_negate + 5 * 4]);
		xOR(ptr32[rsp + booth_data + 7 * 4], eax);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 0 * 4, t0_lo, t0_hi, t2_lo, t2_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 7 * 4, t1_lo, t1_hi, t3_lo, t3_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(t2_hi, t3_lo, t3_hi, t4_lo, t4_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(t2_lo, t4_lo, t4_hi, t5_lo, t5_hi);
		xMOV(eax, ptr32[rsp + booth_negate + 7 * 4]);
		xADD(ptr32[rsp + t5_hi], eax);
		xAND(ptr32[rsp + t5_lo], ~0x7fffu);
		xAND(ptr32[rsp + t5_hi], ~0x7fffu);
		xMOV(eax, ptr32[rsp + t5_lo]);
		xADD(eax, ptr32[rsp + t5_hi]);
		xXOR(eax, ptr32[rsp + full_lo]);
		xAND(eax, 0x8000);
		xSUB(ptr32[rsp + full_lo], eax);
		xSBB(ptr32[rsp + full_hi], 0);
	}
	product_correction_not_visible.SetTarget();
	product_first_one_correction_ready.SetTarget();

	xMOV(eax, ptr32[rsp + full_lo]);
	xMOV(edx, ptr32[rsp + full_hi]);
	xSHRD(eax, edx, 23);
	xCMP(eax, 0xffffff);
	xForwardJLE8 product_mantissa_normalized;
	xSHR(eax, 1);
	xINC(ptr32[rsp + product_exponent]);
	product_mantissa_normalized.SetTarget();
	xMOV(edx, ptr32[rsp + product_exponent]);
	xCMP(edx, 255);
	xForwardJG32 product_overflow_after_normalize;
	xCMP(edx, 1);
	xForwardJL32 product_underflow_after_normalize;
	xSHL(edx, 23);
	xAND(eax, 0x7fffff);
	xOR(eax, edx);
	xOR(eax, ptr32[rsp + product_raw]);
	xMOV(ptr32[rsp + product_raw], eax);
	xForwardJump32 product_ready;

	product_zero_from_fs.SetTarget();
	product_zero_from_operand.SetTarget();
	xForwardJump32 product_ready_from_zero;
	product_underflow_power_operand.SetTarget();
	product_underflow_result.SetTarget();
	product_underflow_after_normalize.SetTarget();
	xMOV(ptr32[rsp + product_flags], product_underflow);
	xForwardJump32 product_ready_from_underflow;
	product_overflow_result.SetTarget();
	product_overflow_after_normalize.SetTarget();
	xMOV(eax, ptr32[rsp + product_raw]);
	xOR(eax, 0x7fffffff);
	xMOV(ptr32[rsp + product_raw], eax);
	xMOV(ptr32[rsp + product_flags], product_overflow);
	product_ready.SetTarget();
	product_ready_from_power_operand.SetTarget();
	product_ready_from_zero.SetTarget();
	product_ready_from_underflow.SetTarget();
	xMOV(eax, ptr32[rsp + product_raw]);
	xMOV(edx, ptr32[rsp + product_flags]);
	xADD(rsp, stack_size);
	xRET();
}

static void mVUGenerateSoftMaddIntegratedLaneKernel(microVU& mVU)
{
	const bool use_avx512_scalar_booth = x86Emitter::avx512.HasCore();
	// Internal ABI: eax = source, edx = operand, ecx = accumulator,
	// r8d = incoming ACC overflow, r9d = subtract. Returns eax = final raw,
	// edx = result-stage flags (overflow bit 0, underflow bit 1), and ecx =
	// product-stage status nibble. The multiply is fully truncated before the
	// add begins; this is deliberately not a fused host operation.
	constexpr sptr source_raw = 0;
	constexpr int operand_raw = source_raw + 4;
	constexpr int accumulator_raw = operand_raw + 4;
	constexpr int incoming_acc_overflow = accumulator_raw + 4;
	constexpr int subtract_flag = incoming_acc_overflow + 4;
	constexpr int product_sign = subtract_flag + 4;
	constexpr int product_exponent = product_sign + 4;
	constexpr int product_significand = product_exponent + 4;
	constexpr int product_status = product_significand + 4;
	constexpr int mantissa_a = product_status + 4;
	constexpr int full_lo = mantissa_a + 4;
	constexpr int full_hi = full_lo + 4;
	constexpr int booth_negate = full_hi + 4;
	constexpr int booth_data = booth_negate + 8 * 4;
	constexpr int add3_values = booth_data + 8 * 4;
	constexpr int legacy_stack_size = (add3_values + 12 * 4 + 15) & ~15;
	const int stack_size = use_avx512_scalar_booth ? ((full_hi + 4 + 15) & ~15) : legacy_stack_size;
	constexpr int product_status_zero = 1;
	constexpr int product_status_sign = 2;
	constexpr int product_status_underflow = 4;
	constexpr int product_status_overflow = 8;
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;

	mVU.softMaddIntegratedLane = xGetAlignedCallTarget();
	xSUB(rsp, stack_size);
	xMOV(ptr32[rsp + source_raw], eax);
	xMOV(ptr32[rsp + operand_raw], edx);
	xMOV(ptr32[rsp + accumulator_raw], ecx);
	xMOV(ptr32[rsp + incoming_acc_overflow], r8d);
	xMOV(ptr32[rsp + subtract_flag], r9d);
	xXOR(eax, edx);
	xAND(eax, 0x80000000);
	xMOV(ptr32[rsp + product_sign], eax);
	xSHR(eax, 30); // bit 31 -> bit 1, already 0 or product_status_sign
	xMOV(ptr32[rsp + product_status], eax);
	xMOV(ptr32[rsp + product_exponent], 0);
	xMOV(ptr32[rsp + product_significand], 0);

	xMOV(eax, ptr32[rsp + source_raw]);
	xSHR(eax, 23);
	xAND(eax, 0xff);
	xForwardJZ32 product_zero_from_source;
	xMOV(edx, ptr32[rsp + operand_raw]);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xForwardJZ32 product_zero_from_operand;
	xADD(eax, edx);
	xSUB(eax, 127);
	xMOV(ptr32[rsp + product_exponent], eax);
	xCMP(eax, 0);
	xForwardJL32 product_underflow_from_exponent;
	xCMP(eax, 255);
	xForwardJG32 product_overflow_from_exponent;
	xMOV(edx, ptr32[rsp + operand_raw]);
	xTEST(edx, 0x7fffff);
	xForwardJNZ8 product_requires_booth;
	xCMP(eax, 1);
	xForwardJL32 product_underflow_power_operand;
	xMOV(eax, ptr32[rsp + source_raw]);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xMOV(ptr32[rsp + product_significand], eax);
	xForwardJump32 product_normal_from_power_operand;

	product_requires_booth.SetTarget();
	xMOV(eax, ptr32[rsp + source_raw]);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xMOV(ptr32[rsp + mantissa_a], eax);
	xMOV(ecx, ptr32[rsp + operand_raw]);
	xAND(ecx, 0x7fffff);
	xOR(ecx, 0x800000);
	xMOV(r9d, ecx);
	xUMUL(ecx);
	xMOV(ptr32[rsp + full_lo], eax);
	xMOV(ptr32[rsp + full_hi], edx);
	xAND(eax, 0x7fffff);
	xCMP(eax, 0x8000);
	xForwardJAE32 product_correction_not_visible;
	xMOV(ecx, ptr32[rsp + mantissa_a]);
	xTEST(ecx, 0x7fffff);
	xForwardJNZ32 product_requires_regular_booth_correction;
	xMOV(ecx, r9d);
	xAND(ecx, 0xffff);
	xMOV64(r11, reinterpret_cast<uptr>(MicroVUSoftFloatTables::first_one_correction_lookup));
	xMOVZX(ecx, ptr8[xAddressVoid(r11, rcx, 1)]);
	xSHL(ecx, 15);
	xSUB(ptr32[rsp + full_lo], ecx);
	xSBB(ptr32[rsp + full_hi], 0);
	xForwardJump32 product_first_one_correction_ready;
	product_requires_regular_booth_correction.SetTarget();
	if (use_avx512_scalar_booth)
	{
		X86SoftFloatEmitter::EmitScalarBoothCorrectionEVEX(mantissa_a, full_lo, full_hi);
	}
	else
	{
		xMOV64(r11, reinterpret_cast<uptr>(X86SoftFloatEmitter::ScalarBoothDecode));
		for (int bit = 0; bit < 8; bit++)
		{
			const u32 shift = bit * 2;
			xMOV(edx, ptr32[rsp + mantissa_a]);
			if (shift != 0)
				xSHL(edx, shift);
			xMOV(eax, r9d);
			if (bit == 0)
				xSHL(eax, 1);
			else
				xSHR(eax, shift - 1);
			xAND(eax, 7);
			xMOV(ecx, ptr32[xAddressVoid(r11, rax, 4)]);
			xMOV(r10d, ecx);
			xAND(r10d, 3);
			xMUL(edx, r10d);
			xSHR(ecx, 8);
			if (shift != 0)
				xSHL(ecx, shift);
			xMOV(ptr32[rsp + booth_negate + bit * 4], ecx);
			xNEG(ecx);
			xXOR(edx, ecx);
			xMOV(ptr32[rsp + booth_data + bit * 4], edx);
		}

		constexpr int t0_lo = add3_values + 0 * 4;
		constexpr int t0_hi = add3_values + 1 * 4;
		constexpr int t1_lo = add3_values + 2 * 4;
		constexpr int t1_hi = add3_values + 3 * 4;
		constexpr int t2_lo = add3_values + 4 * 4;
		constexpr int t2_hi = add3_values + 5 * 4;
		constexpr int t3_lo = add3_values + 6 * 4;
		constexpr int t3_hi = add3_values + 7 * 4;
		constexpr int t4_lo = add3_values + 8 * 4;
		constexpr int t4_hi = add3_values + 9 * 4;
		constexpr int t5_lo = add3_values + 10 * 4;
		constexpr int t5_hi = add3_values + 11 * 4;

		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 1 * 4, booth_data + 2 * 4,
			booth_data + 3 * 4, t0_lo, t0_hi);
		xAND(ptr32[rsp + booth_data + 4 * 4], ~0x7ffu);
		xMOV(eax, ptr32[rsp + booth_data + 5 * 4]);
		xMOV(ptr32[rsp + mantissa_a], eax);
		xAND(ptr32[rsp + booth_data + 5 * 4], ~0xfffu);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 4 * 4, booth_data + 5 * 4,
			booth_data + 6 * 4, t1_lo, t1_hi);
		xMOV(eax, ptr32[rsp + mantissa_a]);
		xAND(eax, 0x800);
		xOR(eax, ptr32[rsp + booth_negate + 6 * 4]);
		xOR(ptr32[rsp + t1_hi], eax);
		xMOV(eax, ptr32[rsp + mantissa_a]);
		xAND(eax, 0x400);
		xADD(eax, ptr32[rsp + booth_negate + 5 * 4]);
		xOR(ptr32[rsp + booth_data + 7 * 4], eax);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 0 * 4, t0_lo, t0_hi, t2_lo, t2_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(booth_data + 7 * 4, t1_lo, t1_hi, t3_lo, t3_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(t2_hi, t3_lo, t3_hi, t4_lo, t4_hi);
		X86SoftFloatEmitter::EmitCarrySaveAdd(t2_lo, t4_lo, t4_hi, t5_lo, t5_hi);
		xMOV(eax, ptr32[rsp + booth_negate + 7 * 4]);
		xADD(ptr32[rsp + t5_hi], eax);
		xAND(ptr32[rsp + t5_lo], ~0x7fffu);
		xAND(ptr32[rsp + t5_hi], ~0x7fffu);
		xMOV(eax, ptr32[rsp + t5_lo]);
		xADD(eax, ptr32[rsp + t5_hi]);
		xXOR(eax, ptr32[rsp + full_lo]);
		xAND(eax, 0x8000);
		xSUB(ptr32[rsp + full_lo], eax);
		xSBB(ptr32[rsp + full_hi], 0);
	}
	product_correction_not_visible.SetTarget();
	product_first_one_correction_ready.SetTarget();

	xMOV(eax, ptr32[rsp + full_lo]);
	xMOV(edx, ptr32[rsp + full_hi]);
	xSHRD(eax, edx, 23);
	xCMP(eax, 0xffffff);
	xForwardJLE8 product_significand_normalized;
	xSHR(eax, 1);
	xINC(ptr32[rsp + product_exponent]);
	product_significand_normalized.SetTarget();
	xMOV(edx, ptr32[rsp + product_exponent]);
	xCMP(edx, 255);
	xForwardJG32 product_overflow_after_normalize;
	xCMP(edx, 1);
	xForwardJL32 product_underflow_after_normalize;
	xMOV(ptr32[rsp + product_significand], eax);
	xForwardJump32 product_normal;

	product_zero_from_source.SetTarget();
	product_zero_from_operand.SetTarget();
	xOR(ptr32[rsp + product_status], product_status_zero);
	xForwardJump32 product_zero;
	product_underflow_power_operand.SetTarget();
	product_underflow_from_exponent.SetTarget();
	product_underflow_after_normalize.SetTarget();
	xOR(ptr32[rsp + product_status], product_status_zero | product_status_underflow);
	xMOV(ptr32[rsp + product_exponent], 0);
	xMOV(ptr32[rsp + product_significand], 0);
	xForwardJump32 product_underflow;
	product_overflow_from_exponent.SetTarget();
	product_overflow_after_normalize.SetTarget();
	xOR(ptr32[rsp + product_status], product_status_overflow);
	xForwardJump32 product_overflow;

	product_normal.SetTarget();
	product_normal_from_power_operand.SetTarget();
	product_zero.SetTarget();
	product_underflow.SetTarget();
	product_overflow.SetTarget();

	// Apply MSUB's sign inversion only after product-stage status is fixed.
	xMOV(r10d, ptr32[rsp + subtract_flag]);
	xSHL(r10d, 31);
	xXOR(r10d, ptr32[rsp + product_sign]);
	xMOV(ptr32[rsp + product_sign], r10d);
	xTEST(ptr32[rsp + incoming_acc_overflow], 0xffffffff);
	xForwardJZ32 accumulator_not_overflow;
	xTEST(ptr32[rsp + product_status], product_status_overflow);
	xForwardJNZ32 mac_exception_limit;
	xMOV(eax, ptr32[rsp + accumulator_raw]);
	xMOV(edx, lane_overflow);
	xForwardJump32 add_result_ready_from_acc_overflow;

	accumulator_not_overflow.SetTarget();
	xTEST(ptr32[rsp + product_status], product_status_overflow);
	xForwardJZ32 regular_add;
	mac_exception_limit.SetTarget();
	xMOV(eax, 0x7fffffff);
	xTEST(r10d, 0x80000000);
	xForwardJZ8 mac_exception_value_ready;
	xMOV(eax, 0xffffffff);
	mac_exception_value_ready.SetTarget();
	xMOV(edx, lane_overflow);
	xForwardJump32 add_result_ready_from_mac_exception;

	regular_add.SetTarget();
	xMOV(eax, ptr32[rsp + accumulator_raw]);
	xMOV(ecx, eax);
	xSHR(ecx, 23);
	xAND(ecx, 0xff);
	xMOV(edx, ptr32[rsp + product_exponent]);
	xTEST(ecx, ecx);
	xForwardJZ32 add_acc_denormal;
	xTEST(edx, edx);
	xForwardJZ32 add_product_denormal;
	xSUB(ecx, edx);
	xCMP(ecx, 25);
	xForwardJGE32 add_result_acc_large_diff;
	xCMP(ecx, -25);
	xForwardJLE32 add_result_product_large_diff;
	xCMP(ecx, 0);
	xForwardJL32 add_product_is_larger;

	// ACC is the larger (or equal-exponent) term.
	xMOV(r9d, ptr32[rsp + accumulator_raw]);
	xSHR(r9d, 23);
	xAND(r9d, 0xff);
	xMOV(eax, ptr32[rsp + accumulator_raw]);
	xMOV(edx, eax);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xMOV(r10d, ptr32[rsp + product_significand]);
	xMOV(r11d, ptr32[rsp + product_sign]);
	xForwardJump32 add_magnitudes_selected;

	add_product_is_larger.SetTarget();
	xNEG(ecx);
	xMOV(r9d, ptr32[rsp + product_exponent]);
	xMOV(eax, ptr32[rsp + product_significand]);
	xMOV(edx, ptr32[rsp + product_sign]);
	xMOV(r10d, ptr32[rsp + accumulator_raw]);
	xMOV(r11d, r10d);
	xAND(r10d, 0x7fffff);
	xOR(r10d, 0x800000);
	add_magnitudes_selected.SetTarget();

	// Clear the smaller term's low (gap - 1) bits before alignment, exactly
	// matching PS2Float::Add/Sub. A one-bit exponent gap clears no bits.
	xTEST(ecx, ecx);
	xForwardJZ8 add_smaller_truncated;
	xMOV(r8d, 0xffffffff);
	xDEC(ecx);
	xSHL(r8d, cl);
	xINC(ecx);
	xAND(r10d, r8d);
	add_smaller_truncated.SetTarget();
	xSAR(r11d, 31);
	xXOR(r10d, r11d);
	xSUB(r10d, r11d);
	xSHL(r10d, 6);
	xSAR(r10d, cl);
	xSAR(edx, 31);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xSHL(eax, 6);
	xADD(eax, r10d);
	xMOV(r8d, r9d);
	xMOV(edx, eax);
	xAND(edx, 0x80000000);
	xMOV(r9d, edx);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xForwardJZ32 add_result_zero;

	xBSR(ecx, eax);
	xADD(r8d, ecx);
	xSUB(r8d, 29);
	xCMP(ecx, 23);
	xForwardJLE32 add_normalize_left;
	xSUB(ecx, 23);
	xSHR(eax, cl);
	xForwardJump32 add_normalized;
	add_normalize_left.SetTarget();
	xNEG(ecx);
	xADD(ecx, 23);
	xSHL(eax, cl);
	add_normalized.SetTarget();
	xAND(eax, 0x7fffff);
	xCMP(r8d, 255);
	xForwardJG32 add_overflow_result;
	xCMP(r8d, 1);
	xForwardJL32 add_underflow_result;
	xSHL(r8d, 23);
	xOR(eax, r8d);
	xOR(eax, r9d);
	xXOR(edx, edx);
	xForwardJump32 add_result_ready;

	add_overflow_result.SetTarget();
	xMOV(eax, r9d);
	xOR(eax, 0x7fffffff);
	xMOV(edx, lane_overflow);
	xForwardJump32 add_result_ready_from_overflow;
	add_underflow_result.SetTarget();
	xOR(eax, r9d);
	xMOV(edx, lane_underflow);
	xForwardJump32 add_result_ready_from_underflow;
	add_result_zero.SetTarget();
	xXOR(eax, eax);
	xXOR(edx, edx);
	xForwardJump32 add_result_ready_from_zero;

	add_acc_denormal.SetTarget();
	xTEST(edx, edx);
	xForwardJZ32 add_both_denormal;
	xForwardJump32 pack_product_result;
	add_both_denormal.SetTarget();
	xMOV(eax, ptr32[rsp + accumulator_raw]);
	xAND(eax, 0x80000000);
	xAND(eax, ptr32[rsp + product_sign]);
	xXOR(edx, edx);
	xForwardJump32 add_result_ready_from_both_denormal;
	add_product_denormal.SetTarget();
	add_result_acc_large_diff.SetTarget();
	xMOV(eax, ptr32[rsp + accumulator_raw]);
	xXOR(edx, edx);
	xForwardJump32 add_result_ready_from_acc;
	add_result_product_large_diff.SetTarget();
	pack_product_result.SetTarget();
	xMOV(eax, ptr32[rsp + product_significand]);
	xAND(eax, 0x7fffff);
	xMOV(edx, ptr32[rsp + product_exponent]);
	xSHL(edx, 23);
	xOR(eax, edx);
	xOR(eax, ptr32[rsp + product_sign]);
	xXOR(edx, edx);

	add_result_ready.SetTarget();
	add_result_ready_from_overflow.SetTarget();
	add_result_ready_from_underflow.SetTarget();
	add_result_ready_from_zero.SetTarget();
	add_result_ready_from_both_denormal.SetTarget();
	add_result_ready_from_acc.SetTarget();
	add_result_ready_from_acc_overflow.SetTarget();
	add_result_ready_from_mac_exception.SetTarget();
	xMOV(ecx, ptr32[rsp + product_status]);
	xADD(rsp, stack_size);
	xRET();
}

static void mVUGenerateSoftAddExactLaneKernel(microVU& mVU)
{
	// Internal ABI: eax = left raw value, edx = effective right raw value;
	// returns eax = exact result and edx bit 0/1 = overflow/underflow.
	constexpr sptr add_self = 0;
	constexpr int add_other = add_self + 4;
	constexpr int add_exponent = add_other + 4;
	constexpr int add_sign = add_exponent + 4;
	constexpr int add_shift = add_sign + 4;
	constexpr int lane_flags = add_shift + 4;
	constexpr int stack_size = 32;
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;
	mVU.softAddExactLane = xGetAlignedCallTarget();
	xSUB(rsp, stack_size);
	xMOV(ptr32[rsp + add_self], eax);
	xMOV(ptr32[rsp + add_other], edx);
	xMOV(ptr32[rsp + lane_flags], 0);

	xMOV(ecx, eax);
	xSHR(ecx, 23);
	xAND(ecx, 0xff);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xTEST(ecx, ecx);
	xForwardJZ32 add_self_denormal;
	xTEST(edx, edx);
	xForwardJZ32 add_other_denormal;

	xSUB(ecx, edx);
	xCMP(ecx, 25);
	xForwardJGE32 add_result_self_large_diff;
	xCMP(ecx, -25);
	xForwardJLE32 add_result_other_large_diff;
	xCMP(ecx, 0);
	xForwardJG32 add_truncate_other;
	xForwardJZ32 add_operands_ready;

	xNEG(ecx);
	xDEC(ecx);
	xMOV(edx, 0xffffffff);
	xSHL(edx, cl);
	xINC(ecx);
	xAND(ptr32[rsp + add_self], edx);
	xMOV(eax, ptr32[rsp + add_self]);
	xMOV(edx, ptr32[rsp + add_other]);
	xMOV(ptr32[rsp + add_self], edx);
	xMOV(ptr32[rsp + add_other], eax);
	xForwardJump32 add_operands_ready_from_other;

	add_truncate_other.SetTarget();
	xDEC(ecx);
	xMOV(edx, 0xffffffff);
	xSHL(edx, cl);
	xINC(ecx);
	xAND(ptr32[rsp + add_other], edx);

	add_operands_ready.SetTarget();
	add_operands_ready_from_other.SetTarget();
	xMOV(ptr32[rsp + add_shift], ecx);
	xMOV(eax, ptr32[rsp + add_self]);
	xMOV(edx, eax);
	xSHR(edx, 23);
	xAND(edx, 0xff);
	xMOV(ptr32[rsp + add_exponent], edx);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xSHL(eax, 6);
	xMOV(ptr32[rsp + add_self], eax);

	xMOV(eax, ptr32[rsp + add_other]);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xAND(eax, 0x7fffff);
	xOR(eax, 0x800000);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xSHL(eax, 6);
	xMOV(ecx, ptr32[rsp + add_shift]);
	xSAR(eax, cl);
	xADD(eax, ptr32[rsp + add_self]);
	xMOV(edx, eax);
	xAND(edx, 0x80000000);
	xMOV(ptr32[rsp + add_sign], edx);
	xMOV(edx, eax);
	xSAR(edx, 31);
	xXOR(eax, edx);
	xSUB(eax, edx);
	xForwardJZ32 add_result_zero;

	xBSR(ecx, eax);
	xMOV(edx, ptr32[rsp + add_exponent]);
	xADD(edx, ecx);
	xSUB(edx, 29);
	xMOV(ptr32[rsp + add_exponent], edx);
	xCMP(ecx, 23);
	xForwardJLE32 add_normalize_left;
	xSUB(ecx, 23);
	xSHR(eax, cl);
	xForwardJump32 add_normalized;

	add_normalize_left.SetTarget();
	xNEG(ecx);
	xADD(ecx, 23);
	xSHL(eax, cl);

	add_normalized.SetTarget();
	xAND(eax, 0x7fffff);
	xMOV(edx, ptr32[rsp + add_exponent]);
	xCMP(edx, 255);
	xForwardJG32 add_overflow_result;
	xCMP(edx, 1);
	xForwardJL32 add_underflow_result;
	xSHL(edx, 23);
	xOR(eax, edx);
	xOR(eax, ptr32[rsp + add_sign]);
	xForwardJump32 add_result_ready;

	add_overflow_result.SetTarget();
	xMOV(eax, ptr32[rsp + add_sign]);
	xOR(eax, 0x7fffffff);
	xMOV(ptr32[rsp + lane_flags], lane_overflow);
	xForwardJump32 add_result_ready_from_overflow;

	add_underflow_result.SetTarget();
	xOR(eax, ptr32[rsp + add_sign]);
	xMOV(ptr32[rsp + lane_flags], lane_underflow);
	xForwardJump32 add_result_ready_from_underflow;

	add_result_zero.SetTarget();
	xXOR(eax, eax);
	xForwardJump32 add_result_ready_from_zero;

	add_self_denormal.SetTarget();
	xTEST(edx, edx);
	xForwardJZ32 add_both_denormal;
	xMOV(eax, ptr32[rsp + add_other]);
	xForwardJump32 add_result_ready_from_self_denormal;

	add_both_denormal.SetTarget();
	xMOV(eax, ptr32[rsp + add_self]);
	xAND(eax, 0x80000000);
	xMOV(edx, ptr32[rsp + add_other]);
	xAND(eax, edx);
	xForwardJump32 add_result_ready_from_both_denormal;

	add_other_denormal.SetTarget();
	add_result_self_large_diff.SetTarget();
	xMOV(eax, ptr32[rsp + add_self]);
	xForwardJump32 add_result_ready_from_self;

	add_result_other_large_diff.SetTarget();
	xMOV(eax, ptr32[rsp + add_other]);

	add_result_ready.SetTarget();
	add_result_ready_from_overflow.SetTarget();
	add_result_ready_from_underflow.SetTarget();
	add_result_ready_from_zero.SetTarget();
	add_result_ready_from_self_denormal.SetTarget();
	add_result_ready_from_both_denormal.SetTarget();
	add_result_ready_from_self.SetTarget();
	xMOV(edx, ptr32[rsp + lane_flags]);
	xADD(rsp, stack_size);
	xRET();
}

static void mVUGenerateSoftAddLaneRepairKernel(microVU& mVU)
{
	// Internal ABI: rdx points at the operation-local repair context. Preserve
	// every allocator-visible register except RDX, the only GPR the ADD emitter
	// declares clobbered. Source and operand are already lane-prepared and SUB's
	// right sign has already been inverted.
	constexpr sptr saved_xmm = 0;
	constexpr int cancellation_mask = saved_xmm + 5 * 16;
	constexpr int lane_flags = cancellation_mask + 16;
	// The six saved GPRs leave RSP 8-byte misaligned after the helper call's
	// return address.  Reserve an extra eight bytes so the MOVAPS XMM save area
	// and the cancellation temporary remain 16-byte aligned.
	constexpr int stack_size = 120;
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;
	mVU.softAddLaneRepair = xGetAlignedCallTarget();
	xPUSH(rax);
	xPUSH(rcx);
	xPUSH(r8);
	xPUSH(r9);
	xPUSH(r10);
	xPUSH(r11);
	xSUB(rsp, stack_size);
	for (int reg = 0; reg < 5; reg++)
		xMOVAPS(ptr128[rsp + saved_xmm + reg * 16], xRegisterSSE(reg));
	xMOV(r11, rdx);
	xMOV(r10d, ptr32[r11 + VU_SOFT_ADD_REPAIR_BAD_MASK]);
	xMOV(r9d, ptr32[r11 + VU_SOFT_ADD_REPAIR_ACTIVE_MASK]);

	xMOVAPS(xmm0, ptr128[r11 + VU_SOFT_ADD_REPAIR_SOURCE]);
	xMOVAPS(xmm1, ptr128[r11 + VU_SOFT_ADD_REPAIR_OPERAND]);
	// Turn the architectural bad mask into an x86 lane mask and replace those
	// inputs with benign normals while the remaining lanes run in parallel.
	xMOV(eax, r10d);
	xMOV64(rdx, reinterpret_cast<uptr>(s_vu_soft_lane_mask));
	xMOVZX(eax, ptr8[xAddressVoid(rdx, rax, 1)]);
	xSHL(eax, 4);
	xMOV64(rdx, reinterpret_cast<uptr>(s_vu_soft_x86_lane_masks.data()));
	xMOVAPS(xmm4, ptr128[xAddressVoid(rdx, rax, 1)]);
	if (x86Emitter::use_avx)
	{
		xPBLEND.VB(xmm0, xmm0, ptr128[s_vu_soft_float_one], xmm4);
		xPBLEND.VB(xmm1, xmm1, ptr128[s_vu_soft_float_one], xmm4);
	}
	else
	{
		// SSE4 PBLENDVB has an implicit xmm0 mask. Preserve the first input in
		// xmm2 while xmm0 supplies the bad-lane mask to both blends.
		xMOVAPS(xmm2, xmm0);
		xMOVAPS(xmm0, xmm4);
		xPBLEND.VB(xmm2, xmm2, ptr128[s_vu_soft_float_one], xmm0);
		xPBLEND.VB(xmm1, xmm1, ptr128[s_vu_soft_float_one], xmm0);
		xMOVAPS(xmm0, xmm2);
	}

	xPSRL.D(xmm2, xmm0, 23);
	xPAND(xmm2, ptr128[s_vu_soft_exp_mask]);
	xPCMP.EQD(xmm4, xmm2, ptr128[s_vu_soft_zero]);
	xPAND(xmm4, ptr128[s_vu_soft_abs]);
	xPXOR(xmm4, ptr128[s_vu_soft_all_ones]);
	xPAND(xmm0, xmm4);
	xPSRL.D(xmm3, xmm1, 23);
	xPAND(xmm3, ptr128[s_vu_soft_exp_mask]);
	xPCMP.EQD(xmm4, xmm3, ptr128[s_vu_soft_zero]);
	xPAND(xmm4, ptr128[s_vu_soft_abs]);
	xPXOR(xmm4, ptr128[s_vu_soft_all_ones]);
	xPAND(xmm1, xmm4);

	xPSUB.D(xmm2, xmm3);
	xPABS.D(xmm3, xmm2);
	xPCMP.GTD(xmm4, xmm3, ptr128[s_vu_soft_exp_24]);
	if (x86Emitter::use_avx)
	{
		xPBLEND.VB(xmm3, xmm3, ptr128[s_vu_soft_exp_33], xmm4);
	}
	else
	{
		// cancellation_mask is still free here and is aligned for MOVAPS.
		xMOVAPS(ptr128[rsp + cancellation_mask], xmm0);
		xMOVAPS(xmm0, xmm4);
		xPBLEND.VB(xmm3, xmm3, ptr128[s_vu_soft_exp_33], xmm0);
		xMOVAPS(xmm0, ptr128[rsp + cancellation_mask]);
	}
	xPSUB.D(xmm3, ptr128[s_vu_soft_one]);
	xPMAX.SD(xmm3, ptr128[s_vu_soft_zero]);
	xPCMP.GTD(xmm4, xmm2, ptr128[s_vu_soft_zero]);
	if (x86Emitter::use_avx)
	{
		xPBLEND.VB(xmm2, xmm1, xmm0, xmm4);
		xPBLEND.VB(xmm1, xmm0, xmm1, xmm4);
	}
	else
	{
		// Save the first term while xmm0 is the implicit mask, then form the
		// larger and smaller terms without destroying either source.
		xMOVAPS(ptr128[rsp + cancellation_mask], xmm0);
		xMOVAPS(xmm0, xmm4);
		xMOVAPS(xmm2, xmm1);
		xPBLEND.VB(xmm2, xmm2, ptr128[rsp + cancellation_mask], xmm0);
		xMOVAPS(xmm4, ptr128[rsp + cancellation_mask]);
		xPBLEND.VB(xmm4, xmm4, xmm1, xmm0);
		xMOVAPS(xmm1, xmm4);
	}
	xVPSRLVD(xmm1, xmm1, xmm3);
	xVPSLLVD(xmm1, xmm1, xmm3);
	xMOVAPS(xmm0, xmm2);

	// A native zero is valid only for exact cancellation or two PS2-zero terms.
	xPXOR(xmm4, xmm1, ptr128[s_vu_soft_sign]);
	xPCMP.EQD(xmm4, xmm0);
	xPAND(xmm2, xmm0, ptr128[s_vu_soft_abs]);
	xPCMP.EQD(xmm2, ptr128[s_vu_soft_zero]);
	xPAND(xmm3, xmm1, ptr128[s_vu_soft_abs]);
	xPCMP.EQD(xmm3, ptr128[s_vu_soft_zero]);
	xPAND(xmm2, xmm3);
	xPOR(xmm4, xmm2);
	xMOVAPS(ptr128[rsp + cancellation_mask], xmm4);

	// The helper is entered only from a cold packed repair edge. Always use the
	// exact truncate mode here; zero lanes were canonicalized explicitly and a
	// true underflow is detected below before any native result is accepted.
	xLDMXCSR(ptr32[&s_vu_soft_truncate_mxcsr]);
	xADD.PS(xmm0, xmm1);
	xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);

	xPAND(xmm1, xmm0, ptr128[s_vu_soft_abs]);
	xPCMP.GTD(xmm3, xmm1, ptr128[s_vu_soft_max_safe]);
	xMOVAPS(xmm4, ptr128[rsp + cancellation_mask]);
	xMOVAPS(xmm2, ptr128[s_vu_soft_hidden_bit]);
	xPCMP.GTD(xmm2, xmm1);
	xPANDN(xmm4, xmm2);
	xPOR(xmm3, xmm4);
	xMOVMSKPS(eax, xmm3);
	xMOV64(rdx, reinterpret_cast<uptr>(s_vu_soft_lane_mask));
	xMOVZX(eax, ptr8[xAddressVoid(rdx, rax, 1)]);
	xAND(eax, r9d);
	xOR(r10d, eax);
	xMOVAPS(ptr128[r11 + VU_SOFT_RESULT_VALUE_OFFSET], xmm0);

	for (const size_t offset : {
			 offsetof(VuSoftFmacJitResult, mac_flags),
			 offsetof(VuSoftFmacJitResult, status_flags),
			 offsetof(VuSoftFmacJitResult, acc_overflow_mask)})
	{
		xMOV(ptr32[r11 + offset], 0);
	}
	for (int lane = 0; lane < 4; lane++)
	{
		const u32 lane_bit = 8u >> lane;
		const u32 lane_shift = 3 - lane;
		xTEST(r9d, lane_bit);
		xForwardJZ32 lane_finished;
		xXOR(r8d, r8d);
		xTEST(r10d, lane_bit);
		xForwardJZ32 lane_native;
		xMOV(eax, ptr32[r11 + VU_SOFT_ADD_REPAIR_SOURCE + lane * 4]);
		xMOV(edx, ptr32[r11 + VU_SOFT_ADD_REPAIR_OPERAND + lane * 4]);
		xCALL(mVU.softAddExactLane);
		xMOV(r8d, edx);
		xMOV(ptr32[r11 + VU_SOFT_RESULT_VALUE_OFFSET + lane * 4], eax);
		xForwardJump32 lane_result_ready;
		lane_native.SetTarget();
		xMOV(eax, ptr32[r11 + VU_SOFT_RESULT_VALUE_OFFSET + lane * 4]);
		lane_result_ready.SetTarget();
		xMOV(ptr32[rsp + lane_flags], r8d);

		xTEST(eax, 0x80000000);
		xForwardJZ8 result_positive;
		xOR(ptr32[r11 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0010u << lane_shift);
		result_positive.SetTarget();
		xTEST(ptr32[rsp + lane_flags], lane_underflow);
		xForwardJZ8 result_not_underflow;
		xOR(ptr32[r11 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0101u << lane_shift);
		xForwardJump32 result_flags_ready;
		result_not_underflow.SetTarget();
		xMOV(edx, eax);
		xAND(edx, 0x7fffffff);
		xForwardJNZ8 result_not_zero;
		xOR(ptr32[r11 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0001u << lane_shift);
		xForwardJump32 result_flags_ready_from_zero;
		result_not_zero.SetTarget();
		xTEST(ptr32[rsp + lane_flags], lane_overflow);
		xForwardJZ8 result_flags_ready_nonexception;
		xOR(ptr32[r11 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x1000u << lane_shift);
		xOR(ptr32[r11 + offsetof(VuSoftFmacJitResult, acc_overflow_mask)], lane_bit);
		result_flags_ready.SetTarget();
		result_flags_ready_from_zero.SetTarget();
		result_flags_ready_nonexception.SetTarget();
		lane_finished.SetTarget();
	}
	mVUemitUpperStatusFromMacFlags(
		ptr32[r11 + offsetof(VuSoftFmacJitResult, mac_flags)],
		ptr32[r11 + offsetof(VuSoftFmacJitResult, status_flags)]);

	for (int reg = 0; reg < 5; reg++)
		xMOVAPS(xRegisterSSE(reg), ptr128[rsp + saved_xmm + reg * 16]);
	xADD(rsp, stack_size);
	xPOP(r11);
	xPOP(r10);
	xPOP(r9);
	xPOP(r8);
	xPOP(rcx);
	xPOP(rax);
	xRET();
}

static void mVUGenerateSoftMulExactVectorKernel(microVU& mVU)
{
	// Internal ABI: rax = source, rdx = operand, rcx = result, r8d = VU lane mask.
	constexpr sptr source_ptr = 0;
	constexpr int operand_ptr = source_ptr + 8;
	constexpr int result_ptr = operand_ptr + 8;
	constexpr int lane_mask = result_ptr + 8;
	constexpr int stack_size = 40;
	constexpr int product_underflow = 1;
	constexpr int product_overflow = 2;
	mVU.softMulExactVector = xGetAlignedCallTarget();
	xSUB(rsp, stack_size);
	xMOV(ptr64[rsp + source_ptr], rax);
	xMOV(ptr64[rsp + operand_ptr], rdx);
	xMOV(ptr64[rsp + result_ptr], rcx);
	xMOV(ptr32[rsp + lane_mask], r8d);
	xMOV(r10, rcx);
	for (const size_t offset : {
			 offsetof(VuSoftFmacJitResult, mac_flags),
			 offsetof(VuSoftFmacJitResult, status_flags),
			 offsetof(VuSoftFmacJitResult, acc_overflow_mask)})
	{
		xMOV(ptr32[r10 + offset], 0);
	}
	// Masked COP2 ACC writeback folds this into sticky status even for MUL.
	xMOV(ptr32[r10 + offsetof(VuSoftFmacJitResult, mul_stage_status_flags)], 0);

	for (int lane = 0; lane < 4; lane++)
	{
		const u32 lane_bit = 8u >> lane;
		const u32 shift = 3 - lane;
		xTEST(ptr32[rsp + lane_mask], lane_bit);
		xForwardJZ32 lane_finished;
		xMOV(rax, ptr64[rsp + source_ptr]);
		xMOV(eax, ptr32[rax + lane * 4]);
		xMOV(rdx, ptr64[rsp + operand_ptr]);
		xMOV(edx, ptr32[rdx + lane * 4]);
		xCALL(mVU.softMulExact);
		xMOV(r10, ptr64[rsp + result_ptr]);
		xMOV(ptr32[r10 + VU_SOFT_RESULT_VALUE_OFFSET + lane * 4], eax);
		xTEST(eax, 0x80000000);
		xForwardJZ8 result_positive;
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0010u << shift);
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, status_flags)], 0x2);
		result_positive.SetTarget();
		xTEST(edx, product_underflow);
		xForwardJZ8 result_not_underflow;
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0101u << shift);
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, status_flags)], 0x5);
		xForwardJump32 result_flags_ready;
		result_not_underflow.SetTarget();
		xMOV(ecx, eax);
		xAND(ecx, 0x7fffffff);
		xForwardJNZ8 result_not_zero;
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0001u << shift);
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, status_flags)], 0x1);
		xForwardJump32 result_flags_ready_from_zero;
		result_not_zero.SetTarget();
		xTEST(edx, product_overflow);
		xForwardJZ8 result_flags_ready_nonexception;
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x1000u << shift);
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, status_flags)], 0x8);
		xOR(ptr32[r10 + offsetof(VuSoftFmacJitResult, acc_overflow_mask)], lane_bit);
		result_flags_ready.SetTarget();
		result_flags_ready_from_zero.SetTarget();
		result_flags_ready_nonexception.SetTarget();
		lane_finished.SetTarget();
	}
	xADD(rsp, stack_size);
	xRET();
}

static void mVUGenerateSoftMulBoothDirectKernel(microVU& mVU)
{
	// Each ZMM has four Booth digits, with one 128-bit chunk per digit and one dword per VU lane.
	alignas(64) static constexpr auto shifts = [] {
		std::array<std::array<u32, 16>, 2> values{};
		for (u32 group = 0; group < 2; group++)
			for (u32 lane = 0; lane < 16; lane++)
				values[group][lane] = group * 8 + (lane / 4) * 2;
		return values;
	}();
	alignas(64) static constexpr auto magnitude_shifts = [] {
		std::array<u32, 16> values{};
		for (u32 i = 0; i < values.size(); i++)
		{
			const u32 magnitude = s_vu_soft_booth_decode_bytes[i & 7] & 3;
			values[i] = magnitude == 0 ? 32 : magnitude - 1;
		}
		return values;
	}();
	alignas(64) static constexpr auto negate_masks = [] {
		std::array<u32, 16> values{};
		for (u32 i = 0; i < values.size(); i++)
			values[i] = (s_vu_soft_booth_decode_bytes[i & 7] & 16) ? 0xffffffffu : 0;
		return values;
	}();
	alignas(16) static constexpr u32 negate_bit_6[4] = {0x1000, 0x1000, 0x1000, 0x1000};
	alignas(16) static constexpr u32 negate_bit_7[4] = {0x4000, 0x4000, 0x4000, 0x4000};
	alignas(16) static constexpr u32 borrow_mask[4] = {0x7f8000, 0x7f8000, 0x7f8000, 0x7f8000};

	// Internal ABI: rax/rdx = aligned inputs, rcx = aligned output, r10d = x86 lane mask.
	// Use only the caller-clobbered vector bank and preserve the full k1 value.
	mVU.softMulBoothPacked = xGetAlignedCallTarget();
	xVMOVDQA32(xmm24, ptr128[rax]);
	xVMOVDQA32(xmm25, ptr128[rdx]);
	xVMOVDQA32(xmm26, ptr128[s_vu_soft_hidden_bit]);
	xVPTERNLOGD(xmm24, xmm26, ptr128[s_vu_soft_mantissa], 0xec); // (a & mask) | hidden bit
	xVPTERNLOGD(xmm25, xmm26, ptr128[s_vu_soft_mantissa], 0xec);
	xVPSLLDImm(xmm25, xmm25, 1);
	xVSHUFI32X4Z(xmm24, xmm24, xmm24, 0);
	xVSHUFI32X4Z(xmm25, xmm25, xmm25, 0);
	for (int group = 0; group < 2; group++)
	{
		xVMOVDQA32Z(xmm26, ptr[shifts[group].data()]);
		xVPSRLVDZ(xmm27, xmm25, xmm26);
		xVMOVDQA32Z(xmm28, ptr[magnitude_shifts.data()]);
		xVPERMDZ(xmm28, xmm27, xmm28);
		xVPADDDZ(xmm28, xmm28, xmm26);
		xVPSLLVDZ(xmm28, xmm24, xmm28); // A dword shift by at least 32 produces zero.
		xVMOVDQA32Z(xmm30, ptr[negate_masks.data()]);
		xVPERMDZ(xmm30, xmm27, xmm30);
		xVPSLLVDZ(xmm30, xmm30, xmm26);
		xVPXORDZ(xmm28, xmm28, xmm30);
		for (int digit = 0; digit < 4; digit++)
			xVEXTRACTI32X4Z(xRegisterSSE(16 + group * 4 + digit), xmm28, digit);
	}
	// Only the last three digits contribute individual negate bits to the reduction.
	xVEXTRACTI32X4Z(xmm27, xmm30, 1);
	xVEXTRACTI32X4Z(xmm28, xmm30, 2);
	xVEXTRACTI32X4Z(xmm29, xmm30, 3);
	xVPTERNLOGD(xmm27, xmm27, ptr128[s_vu_soft_bit_10], 0x88);
	xVPTERNLOGD(xmm28, xmm28, ptr128[negate_bit_6], 0x88);
	xVPTERNLOGD(xmm29, xmm29, ptr128[negate_bit_7], 0x88);

	const auto add3 = [](const xRegisterSSE& sum, const xRegisterSSE& b, const xRegisterSSE& c,
						  const xRegisterSSE& carry) {
		xVMOVDQA32(carry, sum);
		xVPTERNLOGD(sum, b, c, 0x96);
		xVPTERNLOGD(carry, b, c, 0xe8);
		xVPSLLDImm(carry, carry, 1);
	};
	// Preserve the original CSA topology, including the pre-mask bits of digit 5.
	add3(xmm17, xmm18, xmm19, xmm30);
	xVMOVDQA32(xmm31, xmm21);
	xVPTERNLOGD(xmm20, xmm20, ptr128[s_vu_soft_low_11_mask], 0x88);
	xVPTERNLOGD(xmm21, xmm21, ptr128[s_vu_soft_low_12_mask], 0x88);
	add3(xmm20, xmm21, xmm22, xmm26);
	xVPTERNLOGD(xmm21, xmm31, ptr128[s_vu_soft_bit_11], 0x88);
	xVPTERNLOGD(xmm26, xmm21, xmm28, 0xfe);
	xVPTERNLOGD(xmm31, xmm31, ptr128[s_vu_soft_bit_10], 0x88);
	xVPADDD(xmm31, xmm31, xmm27);
	xVPTERNLOGD(xmm23, xmm31, xmm31, 0xfe);
	add3(xmm16, xmm17, xmm30, xmm18);
	add3(xmm23, xmm20, xmm26, xmm19);
	add3(xmm18, xmm23, xmm19, xmm20);
	add3(xmm16, xmm18, xmm20, xmm17);
	xVPADDD(xmm17, xmm17, xmm29);

	// Only bit 15 of the final CSA pair is consumed. The reference clears lower bits
	// before adding the pair, so bit 15 is their XOR without any carry from below.
	xVPSRLDImm(xmm25, xmm25, 1);
	xVPMOVZXDQY(xmm24, xmm24);
	xVPMOVZXDQY(xmm25, xmm25);
	xVPMULUDQY(xmm24, xmm24, xmm25);
	xVPMOVQD(xmm25, xmm24, true);
	xVPSRLQImmY(xmm24, xmm24, 24);
	xVPMOVQD(xmm24, xmm24, true);
	// Fold (product bit 47 & bit 23) into the borrow test for bits 15..22.
	xVPTERNLOGD(xmm24, xmm25, ptr128[s_vu_soft_hidden_bit], 0x80);
	xVPSRLDImm(xmm24, xmm24, 8);
	xVPTERNLOGD(xmm24, xmm25, xmm25, 0xfe);
	xKMOVQ(r11, k1);
	xKMOVW(k1, r10d);
	xVPTESTNMD(k1, xmm24, ptr128[borrow_mask], k1);
	xVPTERNLOGD(xmm16, xmm17, xmm25, 0x96, k1, true);
	xVPTERNLOGD(xmm16, xmm16, ptr128[s_vu_soft_bit_15], 0x88);
	xVPSRLDImm(xmm16, xmm16, 15);

	// The first mantissa equal to one uses the reference table for its distinct boundary.
	xVMOVDQA32(xmm24, ptr128[rax]);
	xKMOVW(k1, r10d);
	xVPTESTNMD(k1, xmm24, ptr128[s_vu_soft_mantissa], k1);
	xKMOVW(r10d, k1);
	xKMOVQ(k1, r11);
	xVMOVDQA32(ptr128[rcx], xmm16);
	xTEST(r10d, r10d);
	xForwardJNZ8 first_one;
	xRET();
	first_one.SetTarget();
	xPUSH(r8);
	xMOV64(r8, reinterpret_cast<uptr>(MicroVUSoftFloatTables::first_one_correction_lookup));
	for (int lane = 0; lane < 4; lane++)
	{
		xTEST(r10d, 1u << lane);
		xForwardJZ8 next_lane;
		xMOVZX(r11d, ptr16[rdx + lane * 4]);
		xMOVZX(r11d, ptr8[xAddressVoid(r8, r11, 1)]);
		xMOV(ptr32[rcx + lane * 4], r11d);
		next_lane.SetTarget();
	}
	xPOP(r8);
	xRET();
}

static void mVUGenerateSoftMulBoothPackedKernel(microVU& mVU)
{
	// Both entry points preserve the opmasks and return zero for inactive lanes.
	const bool use_avx512_booth = x86Emitter::avx512.HasCore();
	// The register-only kernel replaces the correction cache, which mostly missed in MGS3 (84% of the
	// kernel's samples were the miss path). PCSX2_VU_SOFT_DIRECT_BOOTH=0 restores the cached kernel.
	const char* direct_booth = std::getenv("PCSX2_VU_SOFT_DIRECT_BOOTH");
	if (x86Emitter::avx512.HasZmm() && !(direct_booth && direct_booth[0] == '0'))
	{
		mVUGenerateSoftMulBoothDirectKernel(mVU);
		return;
	}
	constexpr sptr saved_xmm = 0;
	const int full_lo = use_avx512_booth ? 0 : saved_xmm + 5 * 16;
	const int full_hi = full_lo + 16;
	const int mantissa_a = full_hi + 16;
	const int mantissa_b = mantissa_a + 16;
	const int booth_negate = mantissa_b + 16;
	const int booth_data = booth_negate + 8 * 16;
	const int add3_values = booth_data + 8 * 16;
	const int stack_size = add3_values + (use_avx512_booth ? 0 : 12 * 16);
	const void* const uncached_kernel = xGetAlignedCallTarget();
	xSUB(rsp, stack_size);
	for (int reg = 0; reg < 5; reg++)
	{
		if (use_avx512_booth)
			xVMOVDQA32(xRegisterSSE(27 + reg), xRegisterSSE(reg));
		else
			xMOVAPS(ptr128[rsp + saved_xmm + reg * 16], xRegisterSSE(reg));
	}

	xMOVAPS(xmm0, ptr128[rax]);
	xMOVAPS(xmm1, ptr128[rdx]);
	xPSHUF.D(xmm2, xmm0, 0xf5);
	xPSHUF.D(xmm3, xmm1, 0xf5);
	xPAND(xmm0, ptr128[s_vu_soft_mantissa]);
	xPOR(xmm0, ptr128[s_vu_soft_hidden_bit]);
	xPAND(xmm1, ptr128[s_vu_soft_mantissa]);
	xPOR(xmm1, ptr128[s_vu_soft_hidden_bit]);
	xMOVAPS(ptr128[rsp + mantissa_a], xmm0);
	xMOVAPS(ptr128[rsp + mantissa_b], xmm1);
	xPAND(xmm2, ptr128[s_vu_soft_mantissa]);
	xPOR(xmm2, ptr128[s_vu_soft_hidden_bit]);
	xPAND(xmm3, ptr128[s_vu_soft_mantissa]);
	xPOR(xmm3, ptr128[s_vu_soft_hidden_bit]);
	xPMUL.UDQ(xmm0, xmm0, xmm1);
	xPMUL.UDQ(xmm2, xmm2, xmm3);
	xMOVAPS(xmm4, xmm0);
	xMOVAPS(xmm3, xmm2);
	xPSHUF.D(xmm4, xmm4, 0xfd);
	xPSHUF.D(xmm3, xmm3, 0xfd);
	xPUNPCK.LDQ(xmm4, xmm3);
	xMOVAPS(ptr128[rsp + full_hi], xmm4);
	xPSHUF.D(xmm0, xmm0, 0xa8);
	xPSHUF.D(xmm2, xmm2, 0xa8);
	xPUNPCK.LDQ(xmm0, xmm2);
	xMOVAPS(ptr128[rsp + full_lo], xmm0);

	for (int bit = 0; bit < 8; bit++)
	{
		const int shift = bit * 2;
		xMOVAPS(xmm0, ptr128[rsp + mantissa_a]);
		if (shift != 0)
			xPSLL.D(xmm0, shift);

		xMOVAPS(xmm1, ptr128[rsp + mantissa_b]);
		if (bit == 0)
			xPSLL.D(xmm1, 1);
		else
			xPSRL.D(xmm1, shift - 1);
		xPAND(xmm1, ptr128[s_vu_soft_magnitude]);

		xMOVAPS(xmm2, ptr128[s_vu_soft_booth_decode_bytes]);
		xPSHUF.B(xmm2, xmm1);
		xMOVAPS(xmm3, xmm2);
		xPAND(xmm3, ptr128[s_vu_soft_booth_magnitude]);
		xPMUL.LD(xmm0, xmm3);
		xPSRL.D(xmm2, 4);
		if (shift != 0)
			xPSLL.D(xmm2, shift);
		xMOVAPS(ptr128[rsp + booth_negate + bit * 16], xmm2);
		xPXOR(xmm4, xmm4);
		xPSUB.D(xmm4, xmm2);
		xPXOR(xmm0, xmm4);
		xMOVAPS(ptr128[rsp + booth_data + bit * 16], xmm0);
	}

	const auto emitAdd3 = [&](int a, int b, int c, int lo, int hi) {
		xMOVAPS(xmm0, ptr128[rsp + a]);
		xPXOR(xmm0, ptr128[rsp + b]);
		xMOVAPS(xmm1, xmm0);
		xPAND(xmm1, ptr128[rsp + c]);
		xPXOR(xmm0, ptr128[rsp + c]);
		xMOVAPS(ptr128[rsp + lo], xmm0);
		xMOVAPS(xmm2, ptr128[rsp + a]);
		xPAND(xmm2, ptr128[rsp + b]);
		xPOR(xmm2, xmm1);
		xPSLL.D(xmm2, 1);
		xMOVAPS(ptr128[rsp + hi], xmm2);
	};
	const auto emitAdd3EVEXMemory = [&](int a, int b, int c, const xRegisterSSE& sum,
		const xRegisterSSE& carry) {
		xVMOVDQA32(sum, ptr128[rsp + a]);
		xVMOVDQA32(carry, sum);
		xVMOVDQA32(xmm24, ptr128[rsp + b]);
		xVMOVDQA32(xmm25, ptr128[rsp + c]);
		xVPTERNLOGD(sum, xmm24, xmm25, 0x96);
		xVPTERNLOGD(carry, xmm24, xmm25, 0xe8);
		xVPSLLDImm(carry, carry, 1);
	};
	const auto emitAdd3EVEXMemoryRegs = [&](int a, const xRegisterSSE& b, const xRegisterSSE& c,
		const xRegisterSSE& sum, const xRegisterSSE& carry) {
		xVMOVDQA32(sum, ptr128[rsp + a]);
		xVMOVDQA32(carry, sum);
		xVPTERNLOGD(sum, b, c, 0x96);
		xVPTERNLOGD(carry, b, c, 0xe8);
		xVPSLLDImm(carry, carry, 1);
	};
	const auto emitAdd3EVEXRegs = [&](const xRegisterSSE& a, const xRegisterSSE& b,
		const xRegisterSSE& c, const xRegisterSSE& sum, const xRegisterSSE& carry) {
		xVMOVDQA32(sum, a);
		xVMOVDQA32(carry, a);
		xVPTERNLOGD(sum, b, c, 0x96);
		xVPTERNLOGD(carry, b, c, 0xe8);
		xVPSLLDImm(carry, carry, 1);
	};
	const int t0_lo = add3_values + 0 * 16;
	const int t0_hi = add3_values + 1 * 16;
	const int t1_lo = add3_values + 2 * 16;
	const int t1_hi = add3_values + 3 * 16;
	const int t2_lo = add3_values + 4 * 16;
	const int t2_hi = add3_values + 5 * 16;
	const int t3_lo = add3_values + 6 * 16;
	const int t3_hi = add3_values + 7 * 16;
	const int t4_lo = add3_values + 8 * 16;
	const int t4_hi = add3_values + 9 * 16;
	const int t5_lo = add3_values + 10 * 16;
	const int t5_hi = add3_values + 11 * 16;

	if (use_avx512_booth)
	{
		// Keep the AVX-512 path isolated until it has proper hardware performance testing.
		emitAdd3EVEXMemory(booth_data + 1 * 16, booth_data + 2 * 16, booth_data + 3 * 16, xmm16, xmm17);
	}
	else
	{
		emitAdd3(booth_data + 1 * 16, booth_data + 2 * 16, booth_data + 3 * 16, t0_lo, t0_hi);
	}
	xMOVAPS(xmm0, ptr128[rsp + booth_data + 4 * 16]);
	xPAND(xmm0, ptr128[s_vu_soft_low_11_mask]);
	xMOVAPS(ptr128[rsp + booth_data + 4 * 16], xmm0);
	xMOVAPS(xmm0, ptr128[rsp + booth_data + 5 * 16]);
	xMOVAPS(ptr128[rsp + mantissa_a], xmm0);
	xPAND(xmm0, ptr128[s_vu_soft_low_12_mask]);
	xMOVAPS(ptr128[rsp + booth_data + 5 * 16], xmm0);
	if (use_avx512_booth)
	{
		emitAdd3EVEXMemory(booth_data + 4 * 16, booth_data + 5 * 16, booth_data + 6 * 16, xmm18, xmm19);
	}
	else
	{
		emitAdd3(booth_data + 4 * 16, booth_data + 5 * 16, booth_data + 6 * 16, t1_lo, t1_hi);
	}
	xMOVAPS(xmm0, ptr128[rsp + mantissa_a]);
	xPAND(xmm0, ptr128[s_vu_soft_bit_11]);
	xPOR(xmm0, ptr128[rsp + booth_negate + 6 * 16]);
	if (use_avx512_booth)
	{
		xVPTERNLOGD(xmm19, xmm0, xmm0, 0xfe);
	}
	else
	{
		xMOVAPS(xmm1, ptr128[rsp + t1_hi]);
		xPOR(xmm1, xmm0);
		xMOVAPS(ptr128[rsp + t1_hi], xmm1);
	}
	xMOVAPS(xmm0, ptr128[rsp + mantissa_a]);
	xPAND(xmm0, ptr128[s_vu_soft_bit_10]);
	xPADD.D(xmm0, ptr128[rsp + booth_negate + 5 * 16]);
	xMOVAPS(xmm1, ptr128[rsp + booth_data + 7 * 16]);
	xPOR(xmm1, xmm0);
	xMOVAPS(ptr128[rsp + booth_data + 7 * 16], xmm1);
	if (use_avx512_booth)
	{
		emitAdd3EVEXMemoryRegs(booth_data + 0 * 16, xmm16, xmm17, xmm20, xmm21);
		emitAdd3EVEXMemoryRegs(booth_data + 7 * 16, xmm18, xmm19, xmm22, xmm23);
		// The first two tree pairs are dead here; reuse them so XMM27-XMM31
		// can preserve the caller's low scratch bank without stack traffic.
		emitAdd3EVEXRegs(xmm21, xmm22, xmm23, xmm16, xmm17);
		emitAdd3EVEXRegs(xmm20, xmm16, xmm17, xmm18, xmm19);
		xVMOVDQA32(xmm0, xmm19);
	}
	else
	{
		emitAdd3(booth_data + 0 * 16, t0_lo, t0_hi, t2_lo, t2_hi);
		emitAdd3(booth_data + 7 * 16, t1_lo, t1_hi, t3_lo, t3_hi);
		emitAdd3(t2_hi, t3_lo, t3_hi, t4_lo, t4_hi);
		emitAdd3(t2_lo, t4_lo, t4_hi, t5_lo, t5_hi);
		xMOVAPS(xmm0, ptr128[rsp + t5_hi]);
	}
	xPADD.D(xmm0, ptr128[rsp + booth_negate + 7 * 16]);
	xPAND(xmm0, ptr128[s_vu_soft_low_15_mask]);
	if (use_avx512_booth)
		xVMOVDQA32(xmm1, xmm18);
	else
		xMOVAPS(xmm1, ptr128[rsp + t5_lo]);
	xPAND(xmm1, ptr128[s_vu_soft_low_15_mask]);
	xPADD.D(xmm0, xmm1);
	xPXOR(xmm0, ptr128[rsp + full_lo]);
	xPAND(xmm0, ptr128[s_vu_soft_bit_15]);
	xPSRL.D(xmm0, 15);
	xMOVAPS(xmm1, ptr128[rsp + full_lo]);
	xPAND(xmm1, ptr128[s_vu_soft_mantissa]);
	xMOVAPS(xmm2, ptr128[s_vu_soft_bit_15]);
	xPCMP.GTD(xmm2, xmm1);
	xPAND(xmm0, xmm2);
	// A normalized mantissa product truncates at bit 24. In that domain, bit 23
	// must also be clear before subtracting Booth's bit-15 correction changes
	// the encoded float result.
	xMOVAPS(xmm1, ptr128[rsp + full_lo]);
	xPAND(xmm1, ptr128[s_vu_soft_hidden_bit]);
	xPCMP.EQD(xmm1, ptr128[s_vu_soft_hidden_bit]);
	xMOVAPS(xmm2, ptr128[rsp + full_hi]);
	xPAND(xmm2, ptr128[s_vu_soft_bit_15]);
	xPCMP.EQD(xmm2, ptr128[s_vu_soft_bit_15]);
	xPAND(xmm1, xmm2);
	xPXOR(xmm1, ptr128[s_vu_soft_all_ones]);
	xPAND(xmm0, xmm1);
	// The packed Booth tree has a distinct boundary when the first mantissa is
	// exactly one. Use the exhaustive low-half table for those lanes.
	xMOVAPS(xmm4, ptr128[rax]);
	xPAND(xmm4, ptr128[s_vu_soft_mantissa]);
	xPCMP.EQD(xmm4, ptr128[s_vu_soft_zero]);
	xMOVMSKPS(r10d, xmm4);
	xTEST(r10d, r10d);
	xForwardJZ32 packed_first_one_ready;
	xPXOR(xmm3, xmm3);
	xMOV64(r11, reinterpret_cast<uptr>(MicroVUSoftFloatTables::first_one_correction_lookup));
	for (int lane = 0; lane < 4; lane++)
	{
		xMOV(r10d, ptr32[rdx + lane * 4]);
		xAND(r10d, 0xffff);
		xMOVZX(r10d, ptr8[xAddressVoid(r11, r10, 1)]);
		xPINSR.D(xmm3, r10d, lane);
	}
	if (x86Emitter::use_avx)
	{
		xPBLEND.VB(xmm0, xmm0, xmm3, xmm4);
	}
	else
	{
		// SSE4 PBLENDVB takes its mask implicitly from xmm0. Preserve the old
		// correction vector while moving the first-one lane mask into place.
		xMOVAPS(xmm1, xmm0);
		xMOVAPS(xmm0, xmm4);
		xPBLEND.VB(xmm1, xmm1, xmm3, xmm0);
		xMOVAPS(xmm0, xmm1);
	}
	packed_first_one_ready.SetTarget();
	// The cache key is mantissa-only, so its value must be too. Callers exclude
	// PS2-zero lanes and reject extended inputs before accepting the product.
	xMOVAPS(ptr128[rcx], xmm0);

	for (int reg = 0; reg < 5; reg++)
	{
		if (use_avx512_booth)
			xVMOVDQA32(xRegisterSSE(reg), xRegisterSSE(27 + reg));
		else
			xMOVAPS(xRegisterSSE(reg), ptr128[rsp + saved_xmm + reg * 16]);
	}
	xADD(rsp, stack_size);
	xRET();

	mVU.softMulBoothPacked = xGetAlignedCallTarget();
	std::array<std::optional<xForwardJump32>, 8> cache_misses;
	constexpr sptr cache_saved_r8 = 0;
	const int cache_saved_r9 = cache_saved_r8 + 8;
	const int cache_lane_mask = cache_saved_r9 + 8;
	const int cache_stack_size = 32;
	xSUB(rsp, cache_stack_size);
	xMOV(ptr64[rsp + cache_saved_r8], r8);
	xMOV(ptr64[rsp + cache_saved_r9], r9);
	xMOV(ptr32[rsp + cache_lane_mask], r10d);
	xMOV(ptr64[rcx], 0);
	xMOV(ptr64[rcx + 8], 0);
	xMOV64(r11, reinterpret_cast<uptr>(mVU.softBoothCache.get()));
	for (int lane = 0; lane < 4; lane++)
	{
		xTEST(ptr32[rsp + cache_lane_mask], 1u << lane);
		xForwardJZ32 cache_lane_ready;
		xMOV(r8d, ptr32[rax + lane * 4]);
		xAND(r8d, 0x7fffff);
		xMOV(r10d, ptr32[rdx + lane * 4]);
		xAND(r10d, 0x7fffff);
		// The key's high dword is operand_mantissa >> 9. Compute it in
		// parallel with the low-dword key construction to shorten the
		// dependency chain into the random cache access.
		xMOV(r9d, r10d);
		xSHR(r9d, 9);
		xSHL(r10, 23);
		xOR(r8, r10);
		xXOR(r9d, r8d);
		xAND(r9d, mVUsoftBoothCacheSize - 1);
		xSHL(r9, 4);
		xCMP(r8, ptr64[xAddressVoid(r11, r9, 1)]);
		cache_misses[lane * 2].emplace(Jcc_NotEqual);
		xMOV(r10d, ptr32[xAddressVoid(r11, r9, 1,
					   offsetof(microVUSoftBoothCacheEntry, correction_with_valid_bit))]);
		xTEST(r10d, 0x80000000);
		cache_misses[lane * 2 + 1].emplace(Jcc_Zero);
		xAND(r10d, 1);
		xMOV(ptr32[rcx + lane * 4], r10d);
		cache_lane_ready.SetTarget();
	}
	xMOV(r8, ptr64[rsp + cache_saved_r8]);
	xMOV(r9, ptr64[rsp + cache_saved_r9]);
	xADD(rsp, cache_stack_size);
	xRET();

	for (std::optional<xForwardJump32>& miss : cache_misses)
		miss->SetTarget();
	xCALL(uncached_kernel);
	xMOV64(r11, reinterpret_cast<uptr>(mVU.softBoothCache.get()));
	for (int lane = 0; lane < 4; lane++)
	{
		xTEST(ptr32[rsp + cache_lane_mask], 1u << lane);
		xForwardJZ32 cache_fill_lane_inactive;
		xMOV(r8d, ptr32[rax + lane * 4]);
		xAND(r8d, 0x7fffff);
		xMOV(r10d, ptr32[rdx + lane * 4]);
		xAND(r10d, 0x7fffff);
		xMOV(r9d, r10d);
		xSHR(r9d, 9);
		xSHL(r10, 23);
		xOR(r8, r10);
		xXOR(r9d, r8d);
		xAND(r9d, mVUsoftBoothCacheSize - 1);
		xSHL(r9, 4);
		xMOV(ptr64[xAddressVoid(r11, r9, 1)], r8);
		xMOV(r10d, ptr32[rcx + lane * 4]);
		xOR(r10d, 0x80000000);
		xMOV(ptr32[xAddressVoid(r11, r9, 1,
				 offsetof(microVUSoftBoothCacheEntry, correction_with_valid_bit))],
			r10d);
		xForwardJump32 cache_fill_lane_ready;
		cache_fill_lane_inactive.SetTarget();
		xMOV(ptr32[rcx + lane * 4], 0);
		cache_fill_lane_ready.SetTarget();
	}
	xMOV(r8, ptr64[rsp + cache_saved_r8]);
	xMOV(r9, ptr64[rsp + cache_saved_r9]);
	xADD(rsp, cache_stack_size);
	xRET();
}

static void mVUGenerateSoftMaddPackedKernels(microVU& mVU)
{
	constexpr sptr saved_xmm = 0;
	constexpr int source_values = saved_xmm + 5 * 16;
	constexpr int operand_values = source_values + 16;
	constexpr int accumulator_values = operand_values + 16;
	constexpr int product_values = accumulator_values + 16;
	constexpr int booth_correction = product_values + 16;
	constexpr int booth_lane_mask = booth_correction + 16;
	constexpr int native_lane_mask = booth_lane_mask + 4;
	constexpr int scratch_end = native_lane_mask + 4;
	constexpr int stack_size = ((scratch_end + 15) & ~15) + 8;
	const bool use_avx512_masks = x86Emitter::avx512.HasCore();
	const bool use_avx512_fpclass = use_avx512_masks && x86Emitter::avx512.dq;
	for (int subtract = 0; subtract < 2; subtract++)
	{
		mVU.softMaddPacked[subtract] = xGetAlignedCallTarget();
		xSUB(rsp, stack_size);
		for (int reg = 0; reg < 5; reg++)
			xMOVAPS(ptr128[rsp + saved_xmm + reg * 16], xRegisterSSE(reg));

		// r10d carries the VU write mask and r11d carries the corresponding native lane
		// mask. Keep the native mask in a register on the common path; spill it only for
		// the uncommon Booth-correction helper call, which may clobber r11.
		xTEST(r8d, r10d);
		xForwardJNZ32 fail_acc_overflow;
		if (use_avx512_masks)
			xKMOVW(k3, r11d);

		xMOVAPS(xmm0, ptr128[rax]);
		xMOVAPS(xmm1, ptr128[rdx]);
		xMOVAPS(xmm2, ptr128[rcx]);
		// Rescaling E=255 Fs/Ft/ACC here (as the inline MUL does) was tried and was bit exact, but the
		// helper then ran its full packed checks and Booth call for those single-lane MADDs and was
		// about 1% slower overall than failing early into the per-lane kernel (Katamari, Tiger Lake).
		xMOVAPS(ptr128[rsp + source_values], xmm0);
		xMOVAPS(ptr128[rsp + operand_values], xmm1);
		xMOVAPS(ptr128[rsp + accumulator_values], xmm2);

		// This shared entry handles only the normal packed domain. The operation-local
		// lowering remains the exact fallback for denormals and extended exponents.
		if (use_avx512_fpclass)
		{
			// Exponent 0 or 255 is exactly zero/subnormal/Inf/NaN. 0xbf selects
			// those FPCLASS categories while excluding finite normal values.
			xVFPCLASSPS(k1, xmm0, 0xbf, k3);
			xVFPCLASSPS(k2, xmm1, 0xbf, k3);
			xKORW(k1, k1, k2);
			xVFPCLASSPS(k2, xmm2, 0xbf, k3);
			xKORTESTW(k1, k2);
		}
		else
		{
			xMOVAPS(xmm3, xmm0);
			xPSRL.D(xmm3, 23);
			xPAND(xmm3, ptr128[s_vu_soft_exp_mask]);
			xMOVAPS(xmm4, xmm3);
			xPCMP.EQD(xmm3, ptr128[s_vu_soft_zero]);
			xPCMP.EQD(xmm4, ptr128[s_vu_soft_exp_255]);
			xPOR(xmm3, xmm4);

			xMOVAPS(xmm4, xmm1);
			xPSRL.D(xmm4, 23);
			xPAND(xmm4, ptr128[s_vu_soft_exp_mask]);
			xMOVAPS(xmm0, xmm4);
			xPCMP.EQD(xmm4, ptr128[s_vu_soft_zero]);
			xPCMP.EQD(xmm0, ptr128[s_vu_soft_exp_255]);
			xPOR(xmm3, xmm4);
			xPOR(xmm3, xmm0);

			xMOVAPS(xmm4, xmm2);
			xPSRL.D(xmm4, 23);
			xPAND(xmm4, ptr128[s_vu_soft_exp_mask]);
			xMOVAPS(xmm0, xmm4);
			xPCMP.EQD(xmm4, ptr128[s_vu_soft_zero]);
			xPCMP.EQD(xmm0, ptr128[s_vu_soft_exp_255]);
			xPOR(xmm3, xmm4);
			xPOR(xmm3, xmm0);
			xMOVMSKPS(eax, xmm3);
			xAND(eax, r11d);
		}
		xForwardJNZ32 fail_input_domain;

		// Identify products where the PS2 Booth tree can borrow into retained bit 15.
		xMOVAPS(xmm0, ptr128[rsp + source_values]);
		xMOVAPS(xmm1, ptr128[rsp + operand_values]);
		xMOVAPS(xmm4, xmm1);
		xPAND(xmm4, ptr128[s_vu_soft_low_16]); // no low-half bits: the Booth tree adds nothing
		xMOVAPS(xmm0, ptr128[rsp + source_values]);
		xPMUL.LD(xmm0, xmm0, ptr128[rsp + operand_values]);
		xPAND(xmm0, ptr128[s_vu_soft_mantissa]);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm4, ptr128[s_vu_soft_zero], 0, k3);
			xVPCMPD(k2, xmm0, ptr128[s_vu_soft_borrow_limit], 6, k3);
			xKORW(k1, k1, k2);
			xKMOVW(eax, k1);
		}
		else
		{
			xPCMP.EQD(xmm4, ptr128[s_vu_soft_zero]);
			xPCMP.GTD(xmm0, ptr128[s_vu_soft_borrow_limit]);
			xPOR(xmm0, xmm4);
			xMOVMSKPS(eax, xmm0);
		}
		if (!use_avx512_masks)
			xAND(eax, r11d);
		xXOR(eax, r11d);
		xMOV(ptr32[rsp + booth_lane_mask], eax);

		xMOVAPS(xmm0, ptr128[rsp + source_values]);
		xMUL.PS(xmm0, ptr128[rsp + operand_values]);
		xMOVAPS(ptr128[rsp + product_values], xmm0);
		xMOVAPS(xmm4, xmm0);
		xPAND(xmm4, ptr128[s_vu_soft_abs]);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm4, ptr128[s_vu_soft_hidden_bit], 1, k3);
			xVPCMPD(k2, xmm4, ptr128[s_vu_soft_max_safe], 6, k3);
			xKORTESTW(k1, k2);
		}
		else
		{
			xMOVAPS(xmm3, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(xmm3, xmm4);
			xPCMP.GTD(xmm4, ptr128[s_vu_soft_max_safe]);
			xPOR(xmm3, xmm4);
			xMOVMSKPS(eax, xmm3);
			xAND(eax, r11d);
		}
		xForwardJNZ32 fail_product_domain;

		xCMP(ptr32[rsp + booth_lane_mask], 0);
		xForwardJZ32 product_ready;
		xLEA(rax, ptr[rsp + source_values]);
		xLEA(rdx, ptr[rsp + operand_values]);
		xLEA(rcx, ptr[rsp + booth_correction]);
		xMOV(r10d, ptr32[rsp + booth_lane_mask]);
		xMOV(ptr32[rsp + native_lane_mask], r11d);
		xCALL(mVU.softMulBoothPacked);
		xMOVAPS(xmm0, ptr128[rsp + product_values]);
		xMOV(eax, ptr32[rsp + booth_lane_mask]);
		xSHL(eax, 4);
		xMOV64(r11, reinterpret_cast<uptr>(s_vu_soft_x86_lane_masks.data()));
		xMOVAPS(xmm2, ptr128[xAddressVoid(r11, rax, 1)]);
		xMOV(r11d, ptr32[rsp + native_lane_mask]);
		if (use_avx512_masks)
			xKMOVW(k3, r11d);
		xPAND(xmm2, ptr128[rsp + booth_correction]);
		xPSUB.D(xmm0, xmm2);
		xMOVAPS(ptr128[rsp + product_values], xmm0);
		xMOVAPS(xmm4, xmm0);
		xPAND(xmm4, ptr128[s_vu_soft_abs]);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm4, ptr128[s_vu_soft_hidden_bit], 1, k3);
			xVPCMPD(k2, xmm4, ptr128[s_vu_soft_max_safe], 6, k3);
			xKORTESTW(k1, k2);
		}
		else
		{
			xMOVAPS(xmm3, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(xmm3, xmm4);
			xPCMP.GTD(xmm4, ptr128[s_vu_soft_max_safe]);
			xPOR(xmm3, xmm4);
			xMOVMSKPS(eax, xmm3);
			xAND(eax, r11d);
		}
		xForwardJNZ32 fail_corrected_product_domain;
		product_ready.SetTarget();

		xMOVMSKPS(eax, xmm0);
		xAND(eax, r11d);
		xXOR(edx, edx);
		xTEST(eax, eax);
		xSETNZ(dl);
		xSHL(edx, 1);
		xMOV(ptr32[r9 + offsetof(VuSoftFmacJitResult, mul_stage_status_flags)], edx);
		if (subtract)
			xPXOR(xmm0, ptr128[s_vu_soft_sign]);

		xMOVAPS(xmm1, ptr128[rsp + accumulator_values]);
		xMOVAPS(xmm2, xmm1);
		xPSRL.D(xmm2, 23);
		xPAND(xmm2, ptr128[s_vu_soft_exp_mask]);
		xMOVAPS(xmm4, xmm0);
		xPSRL.D(xmm4, 23);
		xPAND(xmm4, ptr128[s_vu_soft_exp_mask]);
		xPSUB.D(xmm2, xmm4);

		xMOVAPS(xmm3, xmm2);
		xPABS.D(xmm3, xmm3);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm3, ptr128[s_vu_soft_exp_24], 6, k3);
			xKTESTW(k1, k1);
		}
		else
		{
			xMOVAPS(xmm4, xmm3);
			xPCMP.GTD(xmm4, ptr128[s_vu_soft_exp_24]);
			xMOVMSKPS(eax, xmm4);
			xAND(eax, r11d);
		}
		xForwardJNZ32 fail_exponent_difference;

		xPSUB.D(xmm3, ptr128[s_vu_soft_one]);
		xPMAX.SD(xmm3, ptr128[s_vu_soft_zero]);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm2, ptr128[s_vu_soft_zero], 6);
			xVPBLENDMD(xmm2, xmm1, xmm0, k1);
			xVPBLENDMD(xmm0, xmm0, xmm1, k1);
		}
		else
		{
			xMOVAPS(xmm4, xmm2);
			xPCMP.GTD(xmm4, ptr128[s_vu_soft_zero]);
			xMOVAPS(xmm2, xmm1);
			xPBLEND.VB(xmm2, xmm1, xmm0, xmm4);
			xPBLEND.VB(xmm0, xmm0, xmm1, xmm4);
		}
		xVPSRLVD(xmm2, xmm2, xmm3);
		xVPSLLVD(xmm3, xmm2, xmm3);
		xADD.PS(xmm0, xmm3);

		xMOVAPS(xmm4, xmm0);
		xPAND(xmm4, ptr128[s_vu_soft_abs]);
		if (use_avx512_masks)
		{
			xVPCMPD(k1, xmm4, ptr128[s_vu_soft_hidden_bit], 1, k3);
			xVPCMPD(k2, xmm4, ptr128[s_vu_soft_max_safe], 6, k3);
			xKORTESTW(k1, k2);
		}
		else
		{
			xMOVAPS(xmm3, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(xmm3, xmm4);
			xPCMP.GTD(xmm4, ptr128[s_vu_soft_max_safe]);
			xPOR(xmm3, xmm4);
			xMOVMSKPS(eax, xmm3);
			xAND(eax, r11d);
		}
		xForwardJNZ32 fail_result_domain;

		xMOVAPS(ptr128[r9 + VU_SOFT_RESULT_VALUE_OFFSET], xmm0);
		xMOV(eax, 1);
		xForwardJump32 kernel_finished;

		std::optional<xForwardJump32> input_histogram_join;
		if (AVX512Profile::Enabled())
		{
			// Profile only: which active input is E=0 or E=255 (native lane mask in r11d).
			fail_input_domain.SetTarget();
			mVUemitSoftProfileCount(AVX512Profile::VuMaddPackedFailInput);
			for (int lane = 0; lane < 4; lane++)
			{
				xTEST(r11d, 1u << lane);
				xForwardJZ32 lane_inactive;
				for (int input = 0; input < 3; input++)
				{
					const int offset = (input == 0 ? source_values : input == 1 ? operand_values : accumulator_values) + lane * 4;
					const auto zero_counter = static_cast<AVX512Profile::SoftCounter>(AVX512Profile::VuMaddPackedInSourceZero + input * 2);
					xMOV(eax, ptr32[rsp + offset]);
					xSHR(eax, 23);
					xAND(eax, 0xff);
					xForwardJNZ8 not_zero;
					mVUemitSoftProfileCount(zero_counter);
					not_zero.SetTarget();
					xCMP(eax, 0xff);
					xForwardJNE8 not_big;
					mVUemitSoftProfileCount(static_cast<AVX512Profile::SoftCounter>(zero_counter + 1));
					not_big.SetTarget();
				}
				lane_inactive.SetTarget();
			}
			input_histogram_join.emplace();
		}
		{
			mVUSoftFailureJoin failures;
			failures.Bind(fail_acc_overflow, AVX512Profile::VuMaddPackedFailAccOverflow);
			if (!AVX512Profile::Enabled())
				failures.Bind(fail_input_domain, AVX512Profile::VuMaddPackedFailInput);
			failures.Bind(fail_product_domain, AVX512Profile::VuMaddPackedFailProduct);
			failures.Bind(fail_corrected_product_domain, AVX512Profile::VuMaddPackedFailCorrected);
			failures.Bind(fail_exponent_difference, AVX512Profile::VuMaddPackedFailExponentDifference);
			failures.Bind(fail_result_domain, AVX512Profile::VuMaddPackedFailResult);
		}
		if (input_histogram_join.has_value())
			input_histogram_join->SetTarget();
		xXOR(eax, eax);
		kernel_finished.SetTarget();
		for (int reg = 0; reg < 5; reg++)
			xMOVAPS(xRegisterSSE(reg), ptr128[rsp + saved_xmm + reg * 16]);
		xADD(rsp, stack_size);
		xRET();
	}
}


static void mVUGenerateSoftMaddExactVectorKernels(microVU& mVU)
{
	// Internal ABI: rax = source, rdx = operand, rcx = accumulator,
	// r8d = incoming ACC overflow, r9 = result, r10d = VU lane mask.
	constexpr sptr source_ptr = 0;
	constexpr int operand_ptr = source_ptr + 8;
	constexpr int accumulator_ptr = operand_ptr + 8;
	constexpr int result_ptr = accumulator_ptr + 8;
	constexpr int incoming_acc_overflow = result_ptr + 8;
	constexpr int lane_mask = incoming_acc_overflow + 4;
	constexpr int scalar_mask = lane_mask + 4;
	constexpr int lane_flags = scalar_mask + 12;
	constexpr int stack_size = 72;
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;

	for (int subtract = 0; subtract < 2; subtract++)
	{
		for (int writes_acc = 0; writes_acc < 2; writes_acc++)
		{
			mVU.softMaddExactVector[subtract][writes_acc] = xGetAlignedCallTarget();
			xSUB(rsp, stack_size);
			xMOV(ptr64[rsp + source_ptr], rax);
			xMOV(ptr64[rsp + operand_ptr], rdx);
			xMOV(ptr64[rsp + accumulator_ptr], rcx);
			xMOV(ptr64[rsp + result_ptr], r9);
			xMOV(ptr32[rsp + incoming_acc_overflow], r8d);
			xMOV(ptr32[rsp + lane_mask], r10d);
			if (writes_acc)
			{
				xMOV(eax, r10d);
				xDEC(eax);
				xTEST(eax, r10d);
				xSETZ(al);
				xMOVZX(eax, al);
				xMOV(ptr32[rsp + scalar_mask], eax);
			}

			for (const size_t offset : {
					 offsetof(VuSoftFmacJitResult, mac_flags),
					 offsetof(VuSoftFmacJitResult, mul_stage_status_flags)})
			{
				xMOV(ptr32[r9 + offset], 0);
			}
			if (writes_acc)
				xMOV(ptr32[r9 + offsetof(VuSoftFmacJitResult, acc_overflow_mask)], 0);
			for (int lane = 0; lane < 4; lane++)
			{
				const u32 lane_bit = 8u >> lane;
				const u32 shift = 3 - lane;
				xTEST(ptr32[rsp + lane_mask], lane_bit);
				xForwardJZ32 inactive_lane;
				xMOV(rax, ptr64[rsp + source_ptr]);
				xMOV(eax, ptr32[rax + lane * 4]);
				xMOV(rdx, ptr64[rsp + operand_ptr]);
				xMOV(edx, ptr32[rdx + lane * 4]);
				xMOV(rcx, ptr64[rsp + accumulator_ptr]);
				xMOV(ecx, ptr32[rcx + lane * 4]);
				xMOV(r8d, ptr32[rsp + incoming_acc_overflow]);
				xAND(r8d, lane_bit);
				xMOV(r9d, subtract);
				xCALL(mVU.softMaddIntegratedLane);
				xMOV(ptr32[rsp + lane_flags], edx);
				xMOV(r9, ptr64[rsp + result_ptr]);
				xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mul_stage_status_flags)], ecx);
				xMOV(ptr32[r9 + VU_SOFT_RESULT_VALUE_OFFSET + lane * 4], eax);

				xTEST(eax, 0x80000000);
				xForwardJZ8 result_positive;
				xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0010u << shift);
				result_positive.SetTarget();
				xTEST(ptr32[rsp + lane_flags], lane_underflow);
				xForwardJZ8 result_not_underflow;
				xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0101u << shift);
				xForwardJump8 result_flags_ready;
				result_not_underflow.SetTarget();
				xMOV(ecx, eax);
				xAND(ecx, 0x7fffffff);
				xForwardJNZ8 result_not_zero;
				xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0001u << shift);
				xForwardJump8 result_flags_ready_from_zero;
				result_not_zero.SetTarget();
				xTEST(ptr32[rsp + lane_flags], lane_overflow);
				xForwardJZ8 result_flags_ready_nonexception;
				xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x1000u << shift);
				if (writes_acc)
					xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, acc_overflow_mask)], lane_bit);
				result_flags_ready.SetTarget();
				result_flags_ready_from_zero.SetTarget();
				result_flags_ready_nonexception.SetTarget();
				xForwardJump32 lane_finished;

				inactive_lane.SetTarget();
				if (writes_acc)
				{
					xTEST(ptr32[rsp + scalar_mask], 1);
					xForwardJNZ32 inactive_flags_not_required;
					xMOV(rax, ptr64[rsp + accumulator_ptr]);
					xMOV(eax, ptr32[rax + lane * 4]);
					xTEST(eax, 0x80000000);
					xForwardJZ8 inactive_positive;
					xMOV(r9, ptr64[rsp + result_ptr]);
					xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0010u << shift);
					inactive_positive.SetTarget();
					xAND(eax, 0x7fffffff);
					xForwardJNZ8 inactive_nonzero;
					xMOV(r9, ptr64[rsp + result_ptr]);
					xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x0001u << shift);
					xForwardJump8 inactive_flags_ready;
					inactive_nonzero.SetTarget();
					xTEST(ptr32[rsp + incoming_acc_overflow], lane_bit);
					xForwardJZ8 inactive_flags_ready_nonoverflow;
					xMOV(r9, ptr64[rsp + result_ptr]);
					xOR(ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)], 0x1000u << shift);
					inactive_flags_ready.SetTarget();
					inactive_flags_ready_nonoverflow.SetTarget();
					inactive_flags_not_required.SetTarget();
				}
				lane_finished.SetTarget();
			}

			xMOV(r9, ptr64[rsp + result_ptr]);
			mVUemitUpperStatusFromMacFlags(
				ptr32[r9 + offsetof(VuSoftFmacJitResult, mac_flags)],
				ptr32[r9 + offsetof(VuSoftFmacJitResult, status_flags)]);
			xOR(ecx, ptr32[r9 + offsetof(VuSoftFmacJitResult, mul_stage_status_flags)]);
			xMOV(ptr32[r9 + offsetof(VuSoftFmacJitResult, sticky_status_flags)], ecx);
			xADD(rsp, stack_size);
			xRET();
		}
	}
}

static void mVUemitUpperInlineMulExactResult(microVU& mVU, VuUpperFmacSoftDescriptor op,
	const xmm& source, const xmm& operand, const xmm& destination,
	bool allow_fast_normal = true)
{
	constexpr sptr result_offset = 0;
	const int variant = op.OperandVariant();
	const bool use_packed_native = _X_Y_Z_W != 0;
	const bool switch_mxcsr = mVUupperSoftNeedsTruncateMxcsr(mVU);
	const FPControlRegister& vu_fpcr =
		mVU.index == 0 ? EmuConfig.Cpu.VU0FPCR : EmuConfig.Cpu.VU1FPCR;
	const bool flush_to_zero = vu_fpcr.GetFlushToZero();
	const bool native_ps2_zero = flush_to_zero && vu_fpcr.GetDenormalsAreZero();
	const bool switch_native_mxcsr = switch_mxcsr && native_ps2_zero;
	const bool needs_status_flags = mVUupperSoftNeedsStatusValue(mVU);
	const bool needs_mac_flags = mFLAG.doFlag || (op.WritesAcc() && needs_status_flags);
	const bool native_path_available = allow_fast_normal && use_packed_native &&
	                                   (!switch_mxcsr || switch_native_mxcsr);
	const bool emit_stackless_prefix =
		native_path_available && !needs_mac_flags && !needs_status_flags;
	std::optional<xForwardJump32> fast_normal_finished;
	std::optional<xForwardJump32> fast_overflow_finished; // MUL lanes whose PS2 product overflows
	std::optional<xForwardJump32> stackless_mul_finished;
	std::optional<mVUColdSection> cold_tail; // opened after the first fast path's success
	xmm native_product, native_operand, native_work, native_invalid, native_power;
	if (use_packed_native)
	{
		native_product = mVU.regAlloc->allocReg();
		native_operand = mVU.regAlloc->allocReg();
		native_work = mVU.regAlloc->allocReg();
		native_invalid = mVU.regAlloc->allocReg();
		native_power = mVU.regAlloc->allocReg();
	}
	const auto resultPtr = [](int offset) {
		return ptr32[rsp + result_offset + offset];
	};
	if (emit_stackless_prefix)
	{
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_daz_ftz_mxcsr]);
		xMOVAPS(native_product, source);
		mVUemitUpperInlinePrepareOperand(native_operand, operand, variant);
		const bool retain_broadcast_product_abs = native_ps2_zero && variant >= 3;

		// Retain a mask for signed-zero correction and exclude only Booth products
		// whose discarded low region can borrow into retained bit 15. Under
		// DAZ+FTZ, a zero host product is already the exact flag-dead PS2 value,
		// including product underflow, so derive the mask after multiplication.
		if (native_ps2_zero)
		{
			xMUL.PS(native_product, native_operand);
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			if (retain_broadcast_product_abs)
				xPCMP.EQD(native_invalid, native_power, ptr128[s_vu_soft_zero]);
			else
				xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
		}
		else
		{
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xPAND(native_invalid, native_operand, ptr128[s_vu_soft_abs]);
			xPMIN.UD(native_power, native_work, native_invalid);
			xPAND(native_power, ptr128[s_vu_soft_exp_field]);
			xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
		}
		std::optional<xForwardJump32> stackless_mul_low_half_needs_no_correction;
		if (variant >= 3)
		{
			xMOVD(eax, native_operand);
			xTEST(eax, 0xffff);
			stackless_mul_low_half_needs_no_correction.emplace(Jcc_Zero);
		}
		else
		{
			xPAND(native_work, native_operand, ptr128[s_vu_soft_low_16]); // per lane, as for broadcasts
			xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_zero]);
		}
		xPMUL.LD(native_work, source, native_operand);
		xPAND(native_work, ptr128[s_vu_soft_mantissa]);
		xPCMP.GTD(native_work, ptr128[s_vu_soft_borrow_limit]);
		if (variant < 3)
			xPOR(native_work, native_invalid);
		xPOR(native_work, retain_broadcast_product_abs ? native_invalid : native_power);
		xMOVMSKPS(eax, native_work);
		xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xCMP(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xForwardJNE32 stackless_mul_needs_correction;
		if (stackless_mul_low_half_needs_no_correction.has_value())
			stackless_mul_low_half_needs_no_correction->SetTarget();
		if (!native_ps2_zero)
			xMUL.PS(native_product, native_operand);
		std::optional<mVUColdSection> stackless_mul_correction(std::in_place, mVU, "mul_stackless_booth");
		stackless_mul_needs_correction.SetTarget();
		xMOV(ecx, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xXOR(ecx, eax); // Active Booth-correction lanes.
		xPAND(native_work, source, ptr128[s_vu_soft_mantissa]);
		xPCMP.EQD(native_work, ptr128[s_vu_soft_zero]);
		xMOVMSKPS(edx, native_work);
		xAND(edx, ecx);
		xCMP(edx, ecx);
		xForwardJNE32 stackless_mul_booth_kernel;
		xPXOR(native_invalid, native_invalid);
		if (variant != 0)
		{
			xMOVD(edx, native_operand);
			xAND(edx, 0xffff);
			xMOVZX(edx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rdx, 1)]);
			xMOVDZX(native_invalid, edx);
			xSHUF.PS(native_invalid, native_invalid, 0);
			xSHL(ecx, 4);
			xPAND(native_invalid, ptr128[mVUemitTableAddress(s_vu_soft_x86_lane_masks.data(), rcx, 1)]);
		}
		else
		{
			for (int lane = 0; lane < 4; lane++)
			{
				if (!(s_vu_soft_lane_mask[_X_Y_Z_W] & (1u << lane)))
					continue;
				xTEST(ecx, 1u << lane);
				xForwardJZ8 stackless_mul_table_lane_ready;
				xPEXTR.D(edx, native_operand, lane);
				xAND(edx, 0xffff);
				xMOVZX(edx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rdx, 1)]);
				xPINSR.D(native_invalid, edx, lane);
				stackless_mul_table_lane_ready.SetTarget();
			}
		}
		xForwardJump32 stackless_mul_correction_ready;
		// Lanes whose Fs mantissa is not zero need the Booth kernel. This used to fail the whole
		// stackless attempt and redo the MUL on the stack-based fast path before calling it (MGS3: ~45M
		// MULs per 40 s); the kernel only needs 48 aligned bytes of stack. It preserves XMM0-15 and r8/r9.
		// Needs proper testing in games (harness: inline_tests).
		stackless_mul_booth_kernel.SetTarget();
		xSUB(rsp, 48);
		xMOVAPS(ptr128[rsp], source);
		xMOVAPS(ptr128[rsp + 16], native_operand);
		xMOV(r10d, ecx);
		xMOV(rax, rsp);
		xLEA(rdx, ptr[rsp + 16]);
		xLEA(rcx, ptr[rsp + 32]);
		mVUemitSoftProfileCount(AVX512Profile::VuMulBoothCall);
		xCALL(mVU.softMulBoothPacked);
		xMOVAPS(native_invalid, ptr128[rsp + 32]);
		xADD(rsp, 48);
		stackless_mul_correction_ready.SetTarget();
		if (!native_ps2_zero)
			xMUL.PS(native_product, native_operand);
		// A host product saturated to FLT_MAX by RZ overflow must not reach the
		// result range check after the Booth correction moved it below the
		// limit: PS2 still has finite E=255 results there.
		xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		xPCMP.GTD(native_work, ptr128[s_vu_soft_max_safe]);
		xMOVMSKPS(edx, native_work);
		xAND(edx, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xForwardJNZ32 stackless_mul_saturated_before_correction;
		xPSUB.D(native_product, native_invalid);
		if (retain_broadcast_product_abs)
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
		stackless_mul_correction.reset(); // back to the hot path right after its uncorrected MUL
		if (!native_ps2_zero)
		{
			xMOVAPS(native_work, source);
			xPXOR(native_work, native_operand);
			xPAND(native_work, ptr128[s_vu_soft_sign]);
			xPBLEND.VB(native_product, native_product, native_work, native_power);
		}

		if (!retain_broadcast_product_abs)
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		if (native_ps2_zero)
		{
			xPCMP.GTD(retain_broadcast_product_abs ? native_power : native_work,
				ptr128[s_vu_soft_max_safe]);
		}
		else
		{
			xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_invalid, native_work);
			xPCMP.GTD(native_work, ptr128[s_vu_soft_max_safe]);
			xPOR(native_invalid, native_work);
			xPANDN(native_power, native_invalid);
		}
		const xmm& result_invalid =
			(native_ps2_zero && !retain_broadcast_product_abs) ? native_work : native_power;
		xMOVMSKPS(eax, result_invalid);
		xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
		xForwardJNZ32 stackless_mul_result_failed;

		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);
		if (op.WritesAcc())
			xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
		mVUemitSoftProfileCount(AVX512Profile::VuMulStacklessDone);
		// Everything after the stackless success (the stack fast path, the outlined kernel call)
		// is the slow path from here on.
		cold_tail.emplace(mVU, "mul_after_stackless");

		stackless_mul_saturated_before_correction.SetTarget();
		stackless_mul_result_failed.SetTarget();
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
	}
	if (native_path_available)
	{
		constexpr int fast_source = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
		constexpr int fast_operand = fast_source + 16;
		constexpr int fast_booth_correction = fast_operand + 16;
		constexpr int fast_product_zero = fast_booth_correction + 16;
		constexpr int fast_rebias = fast_product_zero + 16;
		constexpr int fast_booth_lane_mask = fast_rebias + 16;
		constexpr int fast_stack_size = (fast_booth_lane_mask + 4 + 15) & ~15;
		mVUemitUpperSoftStackAlloc(fast_stack_size);
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_daz_ftz_mxcsr]);

		xMOVAPS(native_product, source);
		mVUemitUpperInlinePrepareOperand(native_operand, operand, variant);
		const bool operand_is_vf0_one = variant == 6 && _Ft_ == 0;
		const bool operand_is_vf0_zero = variant >= 3 && variant <= 5 && _Ft_ == 0;
		const bool source_is_vf0_one = _Fs_ == 0 && _X_Y_Z_W == 0x1;
		std::optional<xForwardJump32> fast_input_failed;
		std::optional<xForwardJump32> fast_corrected_product_failed;
		std::optional<xForwardJump32> fast_table_product_failed;
		// Booth correction of the general path (cold): expects eax = active lanes needing it, the
		// inputs at fast_source/fast_operand and the product-zero mask at fast_product_zero; leaves the
		// corrected product in native_product.
		const auto emit_fast_booth_body = [&]() {
			xMOV(ptr32[rsp + fast_booth_lane_mask], eax);
			xMOVAPS(native_work, ptr128[rsp + fast_source]);
			xPAND(native_work, ptr128[s_vu_soft_mantissa]);
			xPCMP.EQD(native_work, ptr128[s_vu_soft_zero]);
			xMOVMSKPS(edx, native_work);
			xAND(edx, eax);
			xCMP(edx, eax);
			xForwardJNE32 fast_product_requires_regular_booth;
			xPXOR(native_work, native_work);
			for (int lane = 0; lane < 4; lane++)
			{
				if (!(s_vu_soft_lane_mask[_X_Y_Z_W] & (1u << lane)))
					continue;
				xTEST(eax, 1u << lane);
				xForwardJZ8 fast_table_lane_ready;
				xMOV(ecx, ptr32[rsp + fast_operand + lane * 4]);
				xAND(ecx, 0xffff);
				xMOVZX(ecx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rcx, 1)]);
				xPINSR.D(native_work, ecx, lane);
				fast_table_lane_ready.SetTarget();
			}
			xMOVAPS(native_product, ptr128[rsp + fast_source]);
			xMUL.PS(native_product, ptr128[rsp + fast_operand]);
			xMOVAPS(native_power, native_product);
			xPAND(native_power, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_invalid, native_power);
			xPCMP.GTD(native_power, ptr128[s_vu_soft_max_safe]);
			if (x86Emitter::avx512.HasCore())
			{
				// ~zero & (invalid | power) in one ternlog with a memory operand. Needs proper testing.
				xVPTERNLOGD(native_power, native_invalid, ptr128[rsp + fast_product_zero], 0x54);
			}
			else
			{
				xPOR(native_invalid, native_power);
				xMOVAPS(native_power, ptr128[rsp + fast_product_zero]);
				xPANDN(native_power, native_invalid);
			}
			xMOVMSKPS(ecx, native_power);
			xAND(ecx, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xTEST(ecx, ecx);
			fast_table_product_failed.emplace(Jcc_NotZero);
			xPSUB.D(native_product, native_work);
			xForwardJump32 fast_table_product_ready;

			fast_product_requires_regular_booth.SetTarget();
			xLEA(rax, ptr[rsp + fast_source]);
			xLEA(rdx, ptr[rsp + fast_operand]);
			xLEA(rcx, ptr[rsp + fast_booth_correction]);
			xMOV(r10d, ptr32[rsp + fast_booth_lane_mask]);
			mVUemitSoftProfileCount(AVX512Profile::VuMulBoothCall);
			xCALL(mVU.softMulBoothPacked);
			xMOVAPS(native_product, ptr128[rsp + fast_source]);
			xMOVAPS(native_operand, ptr128[rsp + fast_operand]);
			xMUL.PS(native_product, native_operand);
			xMOVAPS(native_power, native_product);
			xPAND(native_power, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_invalid, native_power);
			xPCMP.GTD(native_power, ptr128[s_vu_soft_max_safe]);
			if (x86Emitter::avx512.HasCore())
			{
				xVPTERNLOGD(native_power, native_invalid, ptr128[rsp + fast_product_zero], 0x54);
				xMOVMSKPS(eax, native_power);
			}
			else
			{
				xPOR(native_invalid, native_power);
				xMOVAPS(native_work, ptr128[rsp + fast_product_zero]);
				xPANDN(native_work, native_invalid);
				xMOVMSKPS(eax, native_work);
			}
			xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			fast_corrected_product_failed.emplace(Jcc_NotZero);
			xMOV(eax, ptr32[rsp + fast_booth_lane_mask]);
			xSHL(eax, 4);
			xMOVAPS(native_work, ptr128[mVUemitTableAddress(s_vu_soft_x86_lane_masks.data(), rax, 1)]);
			xPAND(native_work, ptr128[rsp + fast_booth_correction]);
			xPSUB.D(native_product, native_work);
			fast_table_product_ready.SetTarget();
		};
		// AVX-512: lane masks in k registers for the general path (see the MADD register path).
		// k1 = product is a PS2 zero, k2 = Fs gets scaled, k3 = Ft is E=255, k7 = active lanes,
		// k4/k6 scratch. Needs proper testing.
		static const bool s_mul_no_kmask = [] {
			const char* env = std::getenv("PCSX2_VU_SOFT_NO_KMASK");
			return env && env[0] == '1';
		}();
		const bool use_k_mul = x86Emitter::avx512.HasCore() && !AVX512Profile::Enabled() && !s_mul_no_kmask &&
		                       !operand_is_vf0_zero && !operand_is_vf0_one && !source_is_vf0_one;
		if (operand_is_vf0_zero)
		{
			// VF00.xyz are architectural +0. PS2 multiplication preserves only the
			// source sign in this case, including for denormal and extended inputs.
			xPAND(native_product, ptr128[s_vu_soft_sign]);
		}
		else if (use_k_mul)
		{
			xMOV(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xKMOVW(k7, eax);
			xPAND(native_invalid, native_product, ptr128[s_vu_soft_abs]);
			xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
			xPMIN.UD(native_power, native_invalid, native_work);
			xVPCMPD(k1, native_power, ptr128[s_vu_soft_hidden_bit], 1); // product zero: min < hidden
			xVPCMPD(k2, native_invalid, ptr128[s_vu_soft_max_finite], 6); // Fs E=255
			xVPCMPD(k3, native_work, ptr128[s_vu_soft_max_finite], 6); // Ft E=255
			// E=255 inputs and exponent sums of 381+ are scaled exactly as in the vector form below.
			xPSRL.D(native_power, native_product, 23);
			xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
			xPSRL.D(native_work, native_operand, 23);
			xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
			xPADD.D(native_power, native_work);
			xVPCMPD(k4, native_power, ptr128[s_vu_soft_exp_sum_380], 6);
			xKANDNW(k4, k3, k4); // sum >= 381 and Ft not E=255: scale Fs
			xKORW(k2, k2, k4);
			xKORW(k4, k2, k3);
			xKANDNW(k4, k1, k4);
			xKTESTW(k4, k7);
			xForwardJNZ32 extended_inputs;
			xPXOR(native_work, native_work);
			xMOVAPS(ptr128[rsp + fast_rebias], native_work);
			{
				mVUColdSection extended_inputs_cold(mVU, "mul_e255");
				extended_inputs.SetTarget();
				xVPTERNLOGD(native_invalid, native_invalid, native_invalid, 0xff, k2, true);
				xVPTERNLOGD(native_work, native_work, native_work, 0xff, k3, true);
				xPAND(native_invalid, ptr128[s_vu_soft_hidden_bit]);
				xPAND(native_work, ptr128[s_vu_soft_hidden_bit]);
				xPSUB.D(native_product, native_invalid);
				xMOVAPS(ptr128[rsp + fast_source], native_product);
				xPSUB.D(native_operand, native_work);
				xMOVAPS(ptr128[rsp + fast_operand], native_operand);
				xPADD.D(native_invalid, native_work);
				xVPTERNLOGD(native_work, native_work, native_work, 0xff, k1, true);
				xPANDN(native_work, native_invalid);
				xMOVAPS(ptr128[rsp + fast_rebias], native_work);
			}
			xVPTESTMD(k4, native_operand, ptr128[s_vu_soft_low_16]);
			xPMUL.LD(native_work, native_product, native_operand);
			xPAND(native_work, ptr128[s_vu_soft_mantissa]);
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_borrow_limit], 2, k4); // LE: Booth may borrow
			xKANDNW(k6, k1, k6);
			// Sign of PS2 zero products (Fs ^ Ft), taken before the inputs are consumed.
			xPXOR(native_power, native_product, native_operand);
			xPAND(native_power, ptr128[s_vu_soft_sign]);
			xKTESTW(k6, k7);
			xForwardJNZ32 fast_product_needs_booth_correction;
			xMUL.PS(native_product, native_operand);
			{
				mVUColdSection fast_booth_cold(mVU, "mul_fast_booth");
				fast_product_needs_booth_correction.SetTarget();
				xMOVAPS(ptr128[rsp + fast_source], native_product);
				xMOVAPS(ptr128[rsp + fast_operand], native_operand);
				xKANDW(k6, k6, k7);
				xKMOVW(eax, k6);
				xVPTERNLOGD(native_work, native_work, native_work, 0xff, k1, true);
				xMOVAPS(ptr128[rsp + fast_product_zero], native_work);
				emit_fast_booth_body();
				// The kernel call may clobber k registers.
				xMOVAPS(native_work, ptr128[rsp + fast_product_zero]);
				xVPMOVD2M(k1, native_work);
				xMOV(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				xKMOVW(k7, eax);
				xMOVAPS(native_power, ptr128[rsp + fast_source]);
				xPXOR(native_power, ptr128[rsp + fast_operand]);
				xPAND(native_power, ptr128[s_vu_soft_sign]);
			}
			// PS2 zero products keep only the sign.
			xVPBLENDMD(native_product, native_product, native_power, k1);
		}
		else if (!operand_is_vf0_one)
		{
			xMOVAPS(ptr128[rsp + fast_source], native_product);
			xMOVAPS(ptr128[rsp + fast_operand], native_operand);
			xMOVAPS(native_invalid, native_product);
			xPAND(native_invalid, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_work, native_operand);
			xPAND(native_work, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_power, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_power, native_invalid);
			xMOVAPS(native_product, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_product, native_work);
			xPOR(native_power, native_product);
			xMOVAPS(ptr128[rsp + fast_product_zero], native_power);
			xPCMP.GTD(native_invalid, ptr128[s_vu_soft_max_finite]);
			xPCMP.GTD(native_work, ptr128[s_vu_soft_max_finite]);
			// E=255 inputs are ordinary finite values on the PS2 but Inf/NaN to the host. Times a zero
			// or denormal they give a signed zero like any other input (product_zero handles it).
			// Otherwise scale each E=255 input by 2^-1 through its exponent field, multiply, check the
			// scaled product's range as usual and add the exponent steps back afterwards. Truncation and
			// the Booth correction depend only on the mantissas, so the bits match PS2Float::DoMul; a
			// product beyond E=255 saturates on the host and still fails the range check.
			// Needs proper testing in games (harness: inline_tests).
			// The same applies when the exponent sum reaches 254 (Ea + Eb >= 381): the PS2 result can
			// be E=255 (8% of Katamari's MULs failed the table path for exactly this), so scale the
			// source there too, unless Ft is the E=255 input that gets scaled instead.
			xMOVAPS(native_product, ptr128[rsp + fast_source]);
			xPSRL.D(native_product, 23);
			xPAND(native_product, ptr128[s_vu_soft_exp_mask]);
			xMOVAPS(native_power, ptr128[rsp + fast_operand]);
			xPSRL.D(native_power, 23);
			xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
			xPADD.D(native_product, native_power);
			xPCMP.GTD(native_product, ptr128[s_vu_soft_exp_sum_380]);
			xMOVAPS(native_power, native_work);
			xPANDN(native_power, native_product);
			xPOR(native_invalid, native_power);
			xMOVAPS(native_power, ptr128[rsp + fast_product_zero]);
			xMOVAPS(native_product, native_invalid);
			xPOR(native_product, native_work);
			xPANDN(native_power, native_product);
			xMOVMSKPS(eax, native_power);
			xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xForwardJNZ32 extended_inputs;
			xPXOR(native_work, native_work);
			xMOVAPS(ptr128[rsp + fast_rebias], native_work);
			std::optional<mVUColdSection> extended_inputs_cold(std::in_place, mVU, "mul_e255");
			extended_inputs.SetTarget();
			xPAND(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPAND(native_work, ptr128[s_vu_soft_hidden_bit]);
			xMOVAPS(native_product, ptr128[rsp + fast_source]);
			xPSUB.D(native_product, native_invalid);
			xMOVAPS(ptr128[rsp + fast_source], native_product);
			xMOVAPS(native_product, ptr128[rsp + fast_operand]);
			xPSUB.D(native_product, native_work);
			xMOVAPS(ptr128[rsp + fast_operand], native_product);
			xPADD.D(native_invalid, native_work);
			xMOVAPS(native_work, ptr128[rsp + fast_product_zero]);
			xPANDN(native_work, native_invalid);
			xMOVAPS(ptr128[rsp + fast_rebias], native_work);
			extended_inputs_cold.reset();
			if (source_is_vf0_one)
			{
				xMOVAPS(native_product, ptr128[rsp + fast_source]);
				xMUL.PS(native_product, ptr128[rsp + fast_operand]);
				mVUemitExtractLane(eax, native_operand, 3);
				xAND(eax, 0xffff);
				xMOVZX(ecx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rax, 1)]);
				xPXOR(native_work, native_work);
				xPINSR.D(native_work, ecx, 3);
				xPSUB.D(native_product, native_work);
			}
			else
			{
				xMOVAPS(native_product, ptr128[rsp + fast_source]);
				xMOVAPS(native_operand, ptr128[rsp + fast_operand]);

				xMOVAPS(native_power, native_operand);
				xPAND(native_power, ptr128[s_vu_soft_low_16]); // no low-half bits: no Booth correction
				xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
				xMOVAPS(native_product, ptr128[rsp + fast_source]);
				xPMUL.LD(native_product, native_product, ptr128[rsp + fast_operand]);
				xPAND(native_product, ptr128[s_vu_soft_mantissa]);
				xPCMP.GTD(native_product, ptr128[s_vu_soft_borrow_limit]);
				xPOR(native_product, native_power);
				xPOR(native_product, ptr128[rsp + fast_product_zero]);
				xMOVMSKPS(eax, native_product);
				xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				xXOR(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				xForwardJNZ32 fast_product_needs_booth_correction;
				xMOVAPS(native_product, ptr128[rsp + fast_source]);
				xMUL.PS(native_product, ptr128[rsp + fast_operand]);
				std::optional<mVUColdSection> fast_booth_cold(std::in_place, mVU, "mul_fast_booth");
				fast_product_needs_booth_correction.SetTarget();
				emit_fast_booth_body();
				fast_booth_cold.reset(); // back right after the uncorrected MUL above
			}
			xMOVAPS(native_power, ptr128[rsp + fast_source]);
			xPXOR(native_power, ptr128[rsp + fast_operand]);
			xPAND(native_power, ptr128[s_vu_soft_sign]);
			xMOVAPS(native_invalid, ptr128[rsp + fast_product_zero]);
			if (x86Emitter::use_avx)
			{
				xPBLEND.VB(native_product, native_product, native_power, native_invalid);
			}
			else
			{
				// Avoid SSE4's implicit xmm0 mask without disturbing the
				// allocator-owned registers. native_power and native_work are
				// scratch after the signed-zero selection.
				xPAND(native_power, native_invalid);
				xMOVAPS(native_work, native_invalid);
				xPANDN(native_work, native_product);
				xMOVAPS(native_product, native_power);
				xPOR(native_product, native_work);
			}
		}
		else
		{
			// Times VF0.w = 1.0 the product is the source, except that PS2 zeros (E=0, including
			// denormals) give a signed zero. Mark them like the general path's product_zero so they no
			// longer fail the range check below (as the MADD times-VF0.w path does).
			xPAND(native_work, source, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_invalid, native_work);
			xPAND(native_power, source, ptr128[s_vu_soft_sign]);
			if (x86Emitter::use_avx)
			{
				xPBLEND.VB(native_product, source, native_power, native_invalid);
			}
			else
			{
				xMOVAPS(native_product, native_invalid);
				xPANDN(native_product, source);
				xPAND(native_power, native_invalid);
				xPOR(native_product, native_power);
			}
		}
		std::optional<xForwardJump32> fast_result_failed;
		if (!operand_is_vf0_zero)
		{
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
			if (use_k_mul)
			{
				xVPCMPD(k6, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
				xKANDNW(k6, k1, k6);
				xKTESTW(k6, k7);
				xForwardJNZ32 result_check_failed;
				mVUColdSection overflow_cold(mVU, "mul_product_overflow");
				result_check_failed.SetTarget();
				// A lane whose PS2 product certainly overflows (Ea + Eb - 127 > 255, no E=0 input) is +-max (sign
				// of the product) with O set, and an ACC destination becomes overflowed (PS2Float::DoMul). Katamari
				// sent ~17M such MULs per 40 s to the exact kernel. Any other failing lane still goes there.
				// Needs proper testing in games (harness: inline_tests).
				xKANDW(k6, k6, k7);
				mVUemitUpperInlinePrepareOperand(native_invalid, operand, variant);
				xPSRL.D(native_power, source, 23);
				xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
				xPSRL.D(native_work, native_invalid, 23);
				xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
				xVPTESTMD(k4, native_power, native_power, k7);
				xVPTESTMD(k4, native_work, native_work, k4);
				xPADD.D(native_power, native_work);
				xVPCMPD(k4, native_power, ptr128[s_vu_soft_exp_sum_382], 6, k4);
				xKANDNW(k5, k4, k6);
				xKORTESTW(k5, k5);
				fast_result_failed.emplace(Jcc_NotZero);
				xPXOR(native_invalid, source, native_invalid);
				xPOR(native_invalid, ptr128[s_vu_soft_abs]);
				if (!operand_is_vf0_one)
					xPADD.D(native_product, ptr128[rsp + fast_rebias]);
				xVPBLENDMD(native_product, native_product, native_invalid, k4);
				if (switch_native_mxcsr)
					xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
				mVUemitUpperInlineCommitResult(mVU, destination, native_product);
				xKMOVW(eax, k4);
				xMOVZX(eax, ptr8[mVUemitTableAddress(s_vu_soft_lane_mask, rax, 1)]);
				xMOV(ptr32[rsp + fast_rebias], eax); // overflowed lanes, VU order (the rebias is spent)
				if (op.WritesAcc())
				{
					xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
					xOR(ptr8[&mVU.regs().accflag], al);
				}
				if (mFLAG.doFlag || needs_status_flags)
				{
					xMOVMSKPS(eax, native_product);
					xKMOVW(edx, k1);
					const xIndirect8 overflow_lanes = ptr8[rsp + fast_rebias];
					mVUemitSoftFastFlagWriteback(mVU, op, true, false, xEmptyReg, &overflow_lanes);
				}
				mVUemitUpperSoftStackFree(fast_stack_size);
				mVUemitSoftProfileCount(AVX512Profile::VuMulFastDone);
				fast_overflow_finished.emplace();
			}
			else
			{
				xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
				xPANDN(native_power, native_invalid, native_work);
				xMOVMSKPS(eax, native_power);
				xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				fast_result_failed.emplace(Jcc_NotZero);
			}
			// Undo the E=255 input scaling (zero for other lanes and for zero products).
			if (!operand_is_vf0_one)
				xPADD.D(native_product, ptr128[rsp + fast_rebias]);
		}

		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);

		if (op.WritesAcc())
			xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
		if (mFLAG.doFlag || needs_status_flags)
		{
			// One table index from the sign and zero lane masks gives both the MAC nibbles and Z/S.
			// (The old times-VF0.xyz path ORed the zero lanes in x86 order into the PS2-ordered MAC.)
			xMOVMSKPS(eax, native_product);
			if (use_k_mul)
				xKMOVW(edx, k1);
			else if (!operand_is_vf0_zero)
				xMOVMSKPS(edx, native_invalid);
			mVUemitSoftFastFlagWriteback(mVU, op, !operand_is_vf0_zero, operand_is_vf0_zero);
		}
		mVUemitUpperSoftStackFree(fast_stack_size);
		mVUemitSoftProfileCount(AVX512Profile::VuMulFastDone);
		// The failure joins and the outlined kernel call below are the slow path.
		if (cold_tail.has_value())
			fast_normal_finished.emplace();
		else
			cold_tail.emplace(mVU, "mul_after_fast");

		std::optional<xForwardJump32> input_histogram_join;
		if (fast_input_failed.has_value() && AVX512Profile::Enabled())
		{
			fast_input_failed->SetTarget();
			mVUemitSoftProfileCount(AVX512Profile::VuMulFailInput);
			mVUemitSoftMulBigInputHistogram(mVU, fast_source, fast_operand);
			input_histogram_join.emplace();
			fast_input_failed.reset();
		}
		std::optional<xForwardJump32> table_histogram_join;
		if (fast_table_product_failed.has_value() && AVX512Profile::Enabled())
		{
			// Profile only: failing lanes of the table-corrected product (mask in native_power).
			fast_table_product_failed->SetTarget();
			mVUemitSoftProfileCount(AVX512Profile::VuMulFailTable);
			mVUemitSoftMaddProductFailureHistogram(mVU, source, native_operand, source, native_power, native_product,
				AVX512Profile::VuMulTableBigAccFar);
			table_histogram_join.emplace();
			fast_table_product_failed.reset();
		}
		{
			mVUSoftFailureJoin failures;
			failures.Bind(fast_input_failed, AVX512Profile::VuMulFailInput);
			failures.Bind(fast_result_failed, AVX512Profile::VuMulFailResult);
			failures.Bind(fast_corrected_product_failed, AVX512Profile::VuMulFailCorrected);
			failures.Bind(fast_table_product_failed, AVX512Profile::VuMulFailTable);
		}
		if (table_histogram_join.has_value())
			table_histogram_join->SetTarget();
		if (input_histogram_join.has_value())
			input_histogram_join->SetTarget();
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperSoftStackFree(fast_stack_size);
	}
	// Keep uncommon mixed and exceptional domains in a shared out-of-line path.
	{
		constexpr int outlined_source = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
		constexpr int outlined_operand = outlined_source + 16;
		constexpr int outlined_stack_size = outlined_operand + 16;
		mVUemitUpperSoftStackAlloc(outlined_stack_size);
		xMOVAPS(ptr128[rsp + outlined_source], source);
		mVUemitUpperInlinePrepareOperand(native_operand, operand, variant);
		xMOVAPS(ptr128[rsp + outlined_operand], native_operand);
		xLEA(rax, ptr[rsp + outlined_source]);
		xLEA(rdx, ptr[rsp + outlined_operand]);
		xLEA(rcx, ptr[rsp + result_offset]);
		xMOV(r8d, _X_Y_Z_W);
		mVUemitSoftProfileCount(AVX512Profile::VuMulExactVectorCall);
		xCALL(mVU.softMulExactVector);
		xMOVAPS(native_product, resultPtr(offsetof(VuSoftFmacJitResult, value)));
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);
		if (op.WritesAcc())
			mVUemitUpperInlineSoftAccOverflowWriteback(mVU, result_offset);
		mVUemitSoftFlagWriteback(mVU, result_offset, op);
		mVUemitUpperSoftStackFree(outlined_stack_size);
		if (fast_normal_finished.has_value())
			fast_normal_finished->SetTarget();
		if (fast_overflow_finished.has_value())
			fast_overflow_finished->SetTarget();
		cold_tail.reset(); // back on the hot path right after the first fast path's success
		if (stackless_mul_finished.has_value())
			stackless_mul_finished->SetTarget();
		mVU.regAlloc->clearNeeded(destination);
		mVU.regAlloc->clearNeeded(native_power);
		mVU.regAlloc->clearNeeded(native_invalid);
		mVU.regAlloc->clearNeeded(native_work);
		mVU.regAlloc->clearNeeded(native_operand);
		mVU.regAlloc->clearNeeded(native_product);
		mVU.regAlloc->clearNeeded(operand);
		mVU.regAlloc->clearNeeded(source);
		return;
	}
}

static void mVUemitUpperInlineMaddExactResult(microVU& mVU, VuUpperFmacSoftDescriptor op,
	const xmm& source, const xmm& operand,
	const xmm& accumulator, const xmm& destination, bool allow_fast_normal = true,
	bool accumulator_nonextended = false, bool source_nonextended = false,
	bool operand_nonextended = false, bool operand_known_normal = false)
{
	constexpr sptr result_offset = 0;
	constexpr int scratch_base = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
	constexpr int incoming_acc_overflow = scratch_base;
	constexpr int lane_flags = incoming_acc_overflow + 4;
	constexpr int source_values = (lane_flags + 16 + 15) & ~15;
	constexpr int operand_values = source_values + 4 * 4;
	constexpr int accumulator_values = operand_values + 4 * 4;
	constexpr int scratch_end = accumulator_values + 4 * 4;
	constexpr int stack_size = (scratch_end + 15) & ~15;
	constexpr int lane_overflow = 1;
	constexpr int lane_underflow = 2;
	const int variant = op.OperandVariant();
	const bool use_packed_native = _X_Y_Z_W != 0;
	const bool use_vector_native_prepare = g_cpu.vectorISA >= ProcessorFeatures::VectorISA::AVX2;
	const bool needs_status_flags = mVUupperSoftNeedsStatusValue(mVU);
	const bool needs_mac_flags = mFLAG.doFlag || (op.WritesAcc() && needs_status_flags);
	const bool needs_result_flags = needs_mac_flags || needs_status_flags;
	const bool use_identity_stackless_madd = variant == 6 && _Ft_ == 0;
	const bool switch_mxcsr = mVUupperSoftNeedsTruncateMxcsr(mVU);
	const FPControlRegister& vu_fpcr =
		mVU.index == 0 ? EmuConfig.Cpu.VU0FPCR : EmuConfig.Cpu.VU1FPCR;
	const bool flush_to_zero = vu_fpcr.GetFlushToZero();
	const bool native_ps2_zero = flush_to_zero && vu_fpcr.GetDenormalsAreZero();
	const bool switch_native_mxcsr = switch_mxcsr && native_ps2_zero;
	// Single-lane forms with an Fd destination take the register path too (MUL's fast path already
	// does): Fs, Ft and ACC are loaded with all lanes, the inactive ones are blended to 1.0, and the
	// commit moves the active lane into lane 0 of the SS destination. They used to call the lane
	// kernel every time (15% of Katamari's MADDs, 14% of VU1 time). Single-lane MADDA/MSUBA stay on
	// the exact path: there the ACC operand is the destination register itself, already shuffled
	// to the SS layout (the active component in lane 0). Needs proper testing.
	const bool native_path_available = allow_fast_normal && use_vector_native_prepare &&
	                                   (!switch_mxcsr || switch_native_mxcsr) && _X_Y_Z_W != 0 &&
	                                   !(_XYZW_SS && op.WritesAcc());

	// k-mask hosts can also publish MAC/status from the stackless success path: the result commits with no
	// zero/overflow/underflow lane other than exact zeros, so the flags are the result signs plus the zero
	// lanes (the register tier does the same from its own masks). Katamari's MADDs nearly all need flags and
	// used to skip the stackless tier. PCSX2_VU_NO_SLFLAGS=1 turns it off. Needs proper testing in games.
	static const bool s_no_stackless_flags = [] {
		const char* env = std::getenv("PCSX2_VU_NO_SLFLAGS");
		return env && env[0] == '1';
	}();
	// AVX2 hosts get the same stackless features as the k-mask hosts (flags, Booth kernel call,
	// post-add range check, far-term discard), with MOVMSKPS lane masks kept in GPRs instead of
	// k registers. PCSX2_VU_NO_AVX2SL=1 restores the older AVX2 stackless tier. Needs proper testing.
	static const bool s_no_avx2_stackless = [] {
		const char* env = std::getenv("PCSX2_VU_NO_AVX2SL");
		return env && env[0] == '1';
	}();
	const bool avx2_stackless_port = !x86Emitter::avx512.HasCore() && !s_no_avx2_stackless;
	const bool stackless_with_flags = needs_result_flags &&
	                                  (x86Emitter::avx512.HasCore() || avx2_stackless_port) &&
	                                  !use_identity_stackless_madd && !s_no_stackless_flags;
	static const bool s_no_stackless_gap = [] {
		const char* env = std::getenv("PCSX2_VU_NO_SLGAP");
		return env && env[0] == '1';
	}();
	const bool stackless_discard_far_term = !s_no_stackless_gap;
	const bool emit_stackless_prefix = native_path_available && !_XYZW_SS &&
	                                   (!needs_result_flags || stackless_with_flags);
	// Keep allocator-owned temporaries reserved for the shared fallback so a common-path
	// success cannot skip spill/writeback code already reflected in regalloc state. AVX-512
	// instead moves transient predicates into k registers and constants into XMM16+.
	const bool use_avx512_stackless_masks =
		emit_stackless_prefix && x86Emitter::avx512.HasCore();
	const bool emit_identity_compact = native_path_available && _X_Y_Z_W == 0xf &&
	                                   !emit_stackless_prefix && use_identity_stackless_madd;

	const bool emit_register_fallback = native_path_available && !emit_identity_compact;
	std::optional<xForwardJump32> native_active_flags_ready;
	std::optional<xForwardJump32> outlined_result_ready;
	std::optional<xForwardJump32> compact_common_finished;
	std::optional<xForwardJump32> register_common_finished;
	std::optional<xForwardJump32> stackless_common_finished;
	std::optional<xForwardJump32> zero_product_common_finished;
	std::optional<mVUColdSection> cold_tail; // opened after the first fast path's success
	std::optional<xForwardJump32> retry_finished; // E=255 retry of the register path (cold)
	xmm native_product, native_operand, native_work, native_invalid, native_power;
	if (use_packed_native)
	{
		native_product = mVU.regAlloc->allocReg();
		native_operand = mVU.regAlloc->allocReg();
		native_work = mVU.regAlloc->allocReg();
		native_invalid = mVU.regAlloc->allocReg();
		native_power = mVU.regAlloc->allocReg();
	}
	const auto resultPtr = [](int offset) {
		return ptr32[rsp + result_offset + offset];
	};

	// Keep arithmetic values in allocator-owned registers. The AVX-512 path uses
	// XMM16+ only for helper-local constants and k registers for transient masks;
	// extended exponents, visible Booth corrections, overflow state, and exceptional
	// results fall through to the complete mixed-lane implementation below.
	if (emit_stackless_prefix)
	{
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_daz_ftz_mxcsr]);
		xTEST(ptr8[&mVU.regs().accflag], _X_Y_Z_W);
		xForwardJNZ32 stackless_acc_overflow_failed;
		if (use_avx512_stackless_masks)
		{
			xMOV(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xKMOVW(k4, eax);
			xVMOVDQA32(xmm16, ptr128[s_vu_soft_zero]);
			xVMOVDQA32(xmm17, ptr128[s_vu_soft_exp_field]);
			xVMOVDQA32(xmm18, ptr128[s_vu_soft_borrow_limit]);
		}

		if (use_identity_stackless_madd)
			mVUemitUpperInlineCopyInactiveOne(mVU, native_product, source);
		else
		{
			xMOVAPS(native_product, source);
			mVUemitUpperInlinePrepareOperand(native_operand, operand, variant);
		}
		std::optional<xForwardJump32> stackless_input_failed;
		const bool prepare_product_before_booth = native_ps2_zero && !use_identity_stackless_madd;
		if (prepare_product_before_booth)
		{
			// DAZ canonicalizes PS2-zero inputs and FTZ canonicalizes product
			// underflow. Extended inputs produce an exponent-255 host product,
			// which the later add-domain boundary rejects.
			xMUL.PS(native_product, native_operand);
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			if (use_avx512_stackless_masks)
				xVPCMPD(k1, native_power, xmm16, 0);
			else
				xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
		}
		else
		{
			// A small normal operand can hide an extended source in FP modes which
			// do not canonicalize both PS2-zero domains before multiplication.
			xPAND(native_work, native_product, ptr128[s_vu_soft_exp_field]);
			if (use_avx512_stackless_masks)
			{
				if (use_identity_stackless_madd)
				{
					xVPCMPD(k2, native_work, xmm17, 0);
					xKTESTW(k2, k2);
					stackless_input_failed.emplace(Jcc_NotZero);
					xVPCMPD(k1, native_work, xmm16, 0);
				}
				else
				{
					if (!operand_known_normal)
						xPAND(native_invalid, native_operand, ptr128[s_vu_soft_exp_field]);
					if (!source_nonextended || !operand_nonextended)
					{
						if (!source_nonextended && !operand_nonextended)
						{
							xVPCMPD(k2, native_work, xmm17, 0);
							xVPCMPD(k3, native_invalid, xmm17, 0);
							xKORTESTW(k2, k3);
						}
						else if (operand_known_normal)
						{
							xVPCMPD(k2, native_work, xmm17, 0);
							xKTESTW(k2, k2);
						}
						else
						{
							const xmm& extended_input = source_nonextended ? native_invalid : native_work;
							xVPCMPD(k2, extended_input, xmm17, 0);
							xKTESTW(k2, k2);
						}
						stackless_input_failed.emplace(Jcc_NotZero);
					}
					xVPCMPD(k1, native_work, xmm16, 0);
					if (!operand_known_normal)
					{
						xVPCMPD(k2, native_invalid, xmm16, 0);
						xKORW(k1, k1, k2);
					}
				}
			}
			else
			{
				if (use_identity_stackless_madd)
				{
					xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_exp_field]);
					xPTEST(native_invalid, native_invalid);
					stackless_input_failed.emplace(Jcc_NotZero);
					xMOVAPS(native_power, native_work);
				}
				else
				{
					if (!operand_known_normal)
						xPAND(native_invalid, native_operand, ptr128[s_vu_soft_exp_field]);
					if (!source_nonextended || !operand_nonextended)
					{
						if (!source_nonextended && !operand_nonextended)
							xPMAX.UD(native_power, native_work, native_invalid);
						else if (operand_known_normal)
							xMOVAPS(native_power, native_work);
						else
							xMOVAPS(native_power, source_nonextended ? native_invalid : native_work);
						xPCMP.EQD(native_power, ptr128[s_vu_soft_exp_field]);
						xPTEST(native_power, native_power);
						stackless_input_failed.emplace(Jcc_NotZero);
					}
					if (operand_known_normal)
						xMOVAPS(native_power, native_work);
					else
						xPMIN.UD(native_power, native_work, native_invalid);
				}
				xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
			}
		}
		std::optional<xForwardJump32> stackless_product_failed;
		std::optional<xForwardJump32> stackless_booth_product_failed;
		std::optional<xForwardJump32> stackless_acc_input_failed;
		std::optional<xForwardJump32> stackless_difference_failed;
		std::optional<xForwardJump32> stackless_result_failed;
		std::optional<xForwardJump32> stackless_zero_result_failed;
		std::optional<xForwardJump32> stackless_product_underflow_failed;
		std::optional<xForwardJump32> stackless_product_range_failed;
		// SF-09: with k-masks, the product underflow guard and the ACC input guard are adjacent and
		// share one fallback target, so combine them into one predicate and one branch. Only safe
		// operations (a sign flip, a copy, an AND) sit between them. Needs proper testing.
		// SF-09 (cont.): the same for the flush-to-zero exponent guard and the exponent-gap guard.
		// k-mask hosts check the finished sum instead of rejecting every term above exponent 253: a term at
		// E=254 is an ordinary host float, and a sum or product that leaves the host range saturates to
		// FLT_MAX (round toward zero), which is rejected after the add. Katamari's large constants (E=254) used to
		// fail ~180M MADD attempts. PCSX2_VU_NO_SLRANGE=1 restores the pre-check. Needs proper testing.
		static const bool s_no_stackless_post_range = [] {
			const char* env = std::getenv("PCSX2_VU_NO_SLRANGE");
			return env && env[0] == '1';
		}();
		const bool post_range_check = (use_avx512_stackless_masks || avx2_stackless_port) && flush_to_zero &&
		                              !s_no_stackless_post_range;
		const u32 active_lanes = s_vu_soft_lane_mask[_X_Y_Z_W];
		const bool defer_exponent_guard = use_avx512_stackless_masks && flush_to_zero && !post_range_check;
		const bool defer_product_guard = use_avx512_stackless_masks && !flush_to_zero &&
			!use_identity_stackless_madd && !accumulator_nonextended;
		if (!use_identity_stackless_madd)
		{
			// Reject only products for which the PS2 Booth correction can reach a
			// retained bit. The complete generated path owns those uncommon lanes.
			std::optional<xForwardJump32> stackless_low_half_needs_no_booth;
			std::optional<xForwardJump32> stackless_booth_corrected;
			if (variant >= 3)
			{
				// Booth's discarded tree is zero for every lane when the shared
				// second mantissa has no low-half bits.
				xMOVD(eax, native_operand);
				xTEST(eax, 0xffff);
				stackless_low_half_needs_no_booth.emplace(Jcc_Zero);
			}
			else
			{
				xPAND(native_work, native_operand, ptr128[s_vu_soft_low_16]); // per lane, as for broadcasts
				if (use_avx512_stackless_masks)
					xVPCMPD(k2, native_work, xmm16, 0);
				else
					xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_zero]);
			}
			xPMUL.LD(native_work, source, native_operand);
			xPAND(native_work, ptr128[s_vu_soft_mantissa]);
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k3, native_work, xmm18, 6);
				if (variant < 3)
					xKORW(k3, k3, k2);
				xKORW(k3, k3, k1);
				// KTESTW sets CF when ~k3 & k4 is zero, so this needs no AND-NOT mask (needs proper testing).
				xKTESTW(k3, k4);
				// Lanes that need the Booth correction call the kernel here instead of failing the whole
				// stackless attempt, which then redid the MADD on the register path (as for MUL). The kernel
				// preserves XMM0-15, r8/r9 and k1-k7 apart from k1, which it restores; the constants in
				// XMM16-18 are reloaded. Needs proper testing in games (harness: inline_tests).
				xForwardJump32 stackless_booth_needed(Jcc_NotCarry);
				mVUColdSection booth_cold(mVU, "madd_stackless_booth");
				stackless_booth_needed.SetTarget();
				xKANDNW(k5, k3, k4);
				xKMOVW(r10d, k5);
				xSUB(rsp, 48);
				xMOVAPS(ptr128[rsp], source);
				xMOVAPS(ptr128[rsp + 16], native_operand);
				xMOV(rax, rsp);
				xLEA(rdx, ptr[rsp + 16]);
				xLEA(rcx, ptr[rsp + 32]);
				mVUemitSoftProfileCount(AVX512Profile::VuMulBoothCall);
				xCALL(mVU.softMulBoothPacked);
				xMOVAPS(native_work, ptr128[rsp + 32]);
				xADD(rsp, 48);
				xVMOVDQA32(xmm16, ptr128[s_vu_soft_zero]);
				xVMOVDQA32(xmm17, ptr128[s_vu_soft_exp_field]);
				xVMOVDQA32(xmm18, ptr128[s_vu_soft_borrow_limit]);
				if (!prepare_product_before_booth)
					xMUL.PS(native_product, native_operand);
				// A host product saturated to FLT_MAX must fail before the correction moves it below the limit.
				xPAND(native_invalid, native_product, ptr128[s_vu_soft_abs]);
				xVPCMPD(k5, native_invalid, ptr128[s_vu_soft_max_safe], 6, k4);
				xKORTESTW(k5, k5);
				stackless_booth_product_failed.emplace(Jcc_NotZero);
				xPSUB.D(native_product, native_work);
				stackless_booth_corrected.emplace();
			}
			else
			{
				xPCMP.GTD(native_work, ptr128[s_vu_soft_borrow_limit]);
				if (variant < 3)
					xPOR(native_work, native_invalid);
				xPOR(native_work, native_power);
				xMOVMSKPS(eax, native_work);
				xXOR(eax, 0xf);
				xAND(eax, active_lanes);
				if (avx2_stackless_port)
				{
					// As on k-mask hosts: Booth lanes call the packed kernel (cold) instead of failing the
					// attempt. The non-AVX-512 kernel saves and restores the XMM0-4 it uses and r8/r9;
					// it clobbers rax, rcx, rdx, r10 and r11. Needs proper testing in games.
					xForwardJump32 stackless_booth_needed(Jcc_NotZero);
					mVUColdSection booth_cold(mVU, "madd_stackless_booth");
					stackless_booth_needed.SetTarget();
					xMOV(r10d, eax);
					xSUB(rsp, 48);
					xMOVAPS(ptr128[rsp], source);
					xMOVAPS(ptr128[rsp + 16], native_operand);
					xMOV(rax, rsp);
					xLEA(rdx, ptr[rsp + 16]);
					xLEA(rcx, ptr[rsp + 32]);
					mVUemitSoftProfileCount(AVX512Profile::VuMulBoothCall);
					xCALL(mVU.softMulBoothPacked);
					xMOVAPS(native_work, ptr128[rsp + 32]);
					xADD(rsp, 48);
					if (!prepare_product_before_booth)
						xMUL.PS(native_product, native_operand);
					// A host product saturated to FLT_MAX must fail before the correction moves it below the limit.
					xPAND(native_invalid, native_product, ptr128[s_vu_soft_abs]);
					xPCMP.GTD(native_invalid, ptr128[s_vu_soft_max_safe]);
					xMOVMSKPS(eax, native_invalid);
					xTEST(eax, active_lanes);
					stackless_booth_product_failed.emplace(Jcc_NotZero);
					xPSUB.D(native_product, native_work);
					stackless_booth_corrected.emplace();
				}
				else
				{
					stackless_booth_product_failed.emplace(Jcc_NotZero);
				}
			}
			if (stackless_low_half_needs_no_booth.has_value())
				stackless_low_half_needs_no_booth->SetTarget();
			if (!prepare_product_before_booth)
				xMUL.PS(native_product, native_operand);
			if (stackless_booth_corrected.has_value())
				stackless_booth_corrected->SetTarget();
			if (!flush_to_zero)
			{
				xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
				if (use_avx512_stackless_masks)
				{
					xVPCMPD(k2, native_work, ptr128[s_vu_soft_hidden_bit], 1);
					if (defer_product_guard)
						xKANDNW(k3, k1, k2); // product underflow lanes; branched on together with the ACC input guard
					else
						xKTESTW(k1, k2); // CF = (~k1 & k2) == 0
				}
				else
				{
					xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
					xPCMP.GTD(native_invalid, native_work);
					xPANDN(native_invalid, native_power, native_invalid);
					xPTEST(native_invalid, native_invalid);
				}
				if (!defer_product_guard)
					stackless_product_failed.emplace(use_avx512_stackless_masks ? Jcc_NotCarry : Jcc_NotZero);
			}
		}
		if (post_range_check)
		{
			// A product at FLT_MAX or beyond saturated (round toward zero) and cannot be told from E=254 in
			// the sum; the exact path owns PS2's +-max and the overflow flags.
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_work, ptr128[s_vu_soft_max_finite], 5);
				xKTESTW(k2, k4);
			}
			else
			{
				xPCMP.GTD(native_work, ptr128[s_vu_soft_max_safe]); // >= FLT_MAX
				xMOVMSKPS(eax, native_work);
				xTEST(eax, active_lanes);
			}
			stackless_product_range_failed.emplace(Jcc_NotZero);
		}
		if (stackless_with_flags)
		{
			// A product that is zero although neither input is a PS2 zero underflowed (host FTZ hides it):
			// MAC/status need U for it, so it goes to the register tier.
			if (use_avx512_stackless_masks)
			{
				xPAND(native_work, source, ptr128[s_vu_soft_exp_field]);
				xVPCMPD(k5, native_work, xmm16, 0);
				xPAND(native_invalid, native_operand, ptr128[s_vu_soft_exp_field]);
				xVPCMPD(k2, native_invalid, xmm16, 0);
				xKORW(k5, k5, k2);
				xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
				xVPCMPD(k2, native_work, xmm16, 0);
				xKANDNW(k2, k5, k2);
				xKTESTW(k2, k4);
			}
			else
			{
				xPAND(native_work, source, ptr128[s_vu_soft_exp_field]);
				xPCMP.EQD(native_work, ptr128[s_vu_soft_zero]);
				xPAND(native_invalid, native_operand, ptr128[s_vu_soft_exp_field]);
				xPCMP.EQD(native_invalid, ptr128[s_vu_soft_zero]);
				xPOR(native_work, native_invalid);
				xPAND(native_invalid, native_product, ptr128[s_vu_soft_abs]);
				xPCMP.EQD(native_invalid, ptr128[s_vu_soft_zero]);
				xPANDN(native_work, native_work, native_invalid);
				xMOVMSKPS(eax, native_work);
				xTEST(eax, active_lanes);
				// ecx keeps the k1 lanes (native_power, overwritten by the exponent gap below) until the
				// zero-result check; it is ANDed with the ACC-zero lanes there.
				xMOVMSKPS(ecx, native_power);
			}
			stackless_product_underflow_failed.emplace(Jcc_NotZero);
		}
		if (stackless_with_flags && needs_status_flags)
		{
			// Multiply-stage Z/S for the sticky status, kept in r9d (see the register tier).
			xMOVMSKPS(eax, native_product);
			xAND(eax, active_lanes);
			xXOR(r9d, r9d);
			xTEST(eax, eax);
			xSETNZ(r9b);
			xSHL(r9d, 1);
			if (use_avx512_stackless_masks)
				xKTESTW(k1, k4); // product-zero lanes among the active ones (k1 also covers inactive lanes)
			else
				xTEST(ecx, active_lanes);
			xSETNZ(al);
			xMOVZX(eax, al);
			xOR(r9d, eax);
		}
		if (op.IsKind(VuUpperFmacSoftKind::Msub))
			xPXOR(native_product, ptr128[s_vu_soft_sign]);

		if (use_identity_stackless_madd)
			mVUemitUpperInlineCopyInactiveOne(mVU, native_operand, accumulator);
		else
			xMOVAPS(native_operand, accumulator);
		xPAND(native_work, native_operand, ptr128[s_vu_soft_exp_field]);
		if (stackless_with_flags)
		{
			if (use_avx512_stackless_masks)
				xVPCMPD(k6, native_work, xmm16, 0); // ACC is a PS2 zero (E=0)
			else
			{
				xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_zero]);
				xMOVMSKPS(eax, native_invalid);
				xAND(ecx, eax); // k1 & k6: both terms zero
			}
		}
		if (!accumulator_nonextended)
		{
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_work, xmm17, 0);
				if (defer_product_guard)
					xKORTESTW(k3, k2); // ZF = no product-underflow lane and no extended ACC lane
				else
					xKTESTW(k2, k2);
			}
			else
			{
				xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_exp_field]);
				xPTEST(native_invalid, native_invalid);
			}
			stackless_acc_input_failed.emplace(Jcc_NotZero);
		}
		xPAND(native_invalid, native_product, ptr128[s_vu_soft_exp_field]);
		// Product-zero lanes preserve ACC and therefore need no exponent-gap
		// fallback. Giving them ACC's exponent makes their alignment shift zero.
		if (use_avx512_stackless_masks)
			xVPBLENDMD(native_invalid, native_invalid, native_work, k1);
		else
			xPBLEND.VB(native_invalid, native_invalid, native_work, native_power);
		if (flush_to_zero && !post_range_check)
		{
			// With both terms at exponent 253 or below, their sum cannot reach
			// exponent 255. Prove that before the add so its result needs no
			// dependent upper-boundary classification.
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_work, ptr128[s_vu_soft_exp_field_253], 6);
				xVPCMPD(k3, native_invalid, ptr128[s_vu_soft_exp_field_253], 6);
				if (defer_exponent_guard)
					xKORW(k5, k2, k3); // branched on together with the exponent-gap guard below
				else
					xKORTESTW(k2, k3);
			}
			else
			{
				xPMAX.UD(native_power, native_work, native_invalid);
				xPCMP.GTD(native_power, ptr128[s_vu_soft_exp_field_253]);
				xPTEST(native_power, native_power);
			}
			if (!defer_exponent_guard)
				stackless_result_failed.emplace(Jcc_NotZero);
		}
		// The complete path owns nonzero-product exponent gaps above 24 and
		// their exact mixed-lane rounding behavior.
		xPSUB.D(native_work, native_invalid);
		xPSRA.D(native_work, 23);
		xPABS.D(native_power, native_work);
		const bool avx2_discard_far_term = avx2_stackless_port && stackless_discard_far_term;
		if (avx2_discard_far_term)
		{
			// Gaps above 24 get an all-ones shift count below (VPSRLVD then yields zero), which discards
			// the smaller term like the k-mask path's count of 32.
			xPCMP.GTD(native_invalid, native_power, ptr128[s_vu_soft_exp_24]);
		}
		else if (use_avx512_stackless_masks && stackless_discard_far_term)
		{
			// Gaps above 24 discard the smaller term (shift count 32), exactly as the register tier does.
			// Before this the whole attempt failed and the register tier redid it: ~half of Katamari's
			// MADD attempts. PCSX2_VU_NO_SLGAP=1 restores the failure. Needs proper testing.
			if (defer_exponent_guard)
			{
				xKORTESTW(k5, k5); // ZF = no exponent-above-253 lane
				stackless_difference_failed.emplace(Jcc_NotZero);
			}
			xVPCMPD(k2, native_power, ptr128[s_vu_soft_exp_24], 6);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_exp_33]);
			xVPBLENDMD(native_power, native_power, native_invalid, k2);
		}
		else
		{
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_power, ptr128[s_vu_soft_exp_24], 6);
				if (defer_exponent_guard)
					xKORTESTW(k5, k2); // ZF = no exponent-above-253 lane and no gap-above-24 lane
				else
					xKTESTW(k2, k2);
			}
			else
			{
				xPCMP.GTD(native_invalid, native_power, ptr128[s_vu_soft_exp_24]);
				xPTEST(native_invalid, native_invalid);
			}
			stackless_difference_failed.emplace(Jcc_NotZero);
		}
		xPSUB.D(native_power, ptr128[s_vu_soft_one]);
		xPMAX.SD(native_power, ptr128[s_vu_soft_zero]);
		if (avx2_discard_far_term)
			xPOR(native_power, native_invalid);
		if (use_avx512_stackless_masks)
		{
			xVPCMPD(k2, native_work, xmm16, 6);
			xVPBLENDMD(native_work, native_operand, native_product, k2);
			xVPBLENDMD(native_product, native_product, native_operand, k2);
		}
		else
		{
			xPCMP.GTD(native_invalid, native_work, ptr128[s_vu_soft_zero]);
			xPBLEND.VB(native_work, native_operand, native_product, native_invalid);
			xPBLEND.VB(native_product, native_product, native_operand, native_invalid);
		}
		xVPSRLVD(native_work, native_work, native_power);
		xVPSLLVD(native_work, native_work, native_power);
		xADD.PS(native_product, native_work);
		if (use_identity_stackless_madd)
		{
			xPAND(native_work, source, ptr128[s_vu_soft_abs]);
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_work, ptr128[s_vu_soft_hidden_bit], 1);
				xVPBLENDMD(native_product, native_product, accumulator, k2);
			}
			else
			{
				xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
				xPCMP.GTD(native_invalid, native_work);
				xPBLEND.VB(native_product, native_product, accumulator, native_invalid);
			}
		}

		if (!flush_to_zero)
		{
			// A computed denormal is not representable as a PS2 normal result.
			// Exact zero and normal finite results can commit directly.
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			if (use_avx512_stackless_masks)
				xVPCMPD(k2, native_work, xmm16, 0);
			else
				xPCMP.EQD(native_invalid, native_work, ptr128[s_vu_soft_zero]);
			xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k3, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
				xKTESTW(k2, k3); // CF = (~k2 & k3) == 0
			}
			else
			{
				xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
				xPANDN(native_power, native_invalid, native_work);
				xPTEST(native_power, native_power);
			}
			stackless_result_failed.emplace(use_avx512_stackless_masks ? Jcc_NotCarry : Jcc_NotZero);
		}
		if (post_range_check)
		{
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			if (use_avx512_stackless_masks)
			{
				xVPCMPD(k2, native_work, ptr128[s_vu_soft_max_finite], 5); // >= FLT_MAX: round-toward-zero saturates an overflow to FLT_MAX, so it cannot be told from a result that really is E=254, mantissa all ones
				xKTESTW(k2, k4);
			}
			else
			{
				xPCMP.GTD(native_work, ptr128[s_vu_soft_max_safe]); // >= FLT_MAX, as above
				xMOVMSKPS(eax, native_work);
				xTEST(eax, active_lanes);
			}
			stackless_result_failed.emplace(Jcc_NotZero);
		}
		if (stackless_with_flags)
		{
			// A zero result is only trusted when both terms were zero. Anything else (a flushed denormal,
			// an underflow, an exact cancellation) needs MAC U/Z and the exact sign rules, so it goes to the
			// register tier like it did before flags were supported here.
			if (use_avx512_stackless_masks)
			{
				xVPTESTNMD(k2, native_product, ptr128[s_vu_soft_abs]);
				xKANDW(k3, k1, k6);
				xKANDNW(k2, k3, k2);
				xKTESTW(k2, k4); // ZF = no unexplained zero lane among the active ones
			}
			else
			{
				// edx = zero result lanes, kept for the flag writeback (the commit below leaves GPRs alone).
				xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
				xPCMP.EQD(native_work, ptr128[s_vu_soft_zero]);
				xMOVMSKPS(edx, native_work);
				xNOT(ecx);
				xAND(ecx, edx);
				xTEST(ecx, active_lanes);
			}
			stackless_zero_result_failed.emplace(Jcc_NotZero);
		}
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);
		if (stackless_with_flags)
		{
			// Result signs and exact-zero lanes -> MAC/status through the shared table writeback.
			if (use_avx512_stackless_masks)
			{
				xVPTESTNMD(k2, native_product, ptr128[s_vu_soft_abs]);
				xKMOVW(edx, k2);
			}
			xMOVMSKPS(eax, native_product);
			mVUemitSoftFastFlagWriteback(mVU, op, true, false, r9d, nullptr);
		}
		// The entry guard proved the active ACC overflow bits clear, and the
		// accepted result cannot set them. Inactive masked bits remain untouched.
		mVUemitSoftProfileCount(AVX512Profile::VuMaddStacklessDone);
		// Everything after the stackless success (the compact/register paths, the kernels) is the
		// slow path from here on.
		cold_tail.emplace(mVU, "madd_after_stackless");

		if (AVX512Profile::Enabled())
		{
			// Per-reason counting: each failure target counts itself, then jumps to the shared tail.
			std::vector<xForwardJump8> to_tail;
			const auto count_reason = [&](AVX512Profile::SoftCounter counter) {
				mVUemitSoftProfileCount(counter);
				to_tail.emplace_back();
			};
			stackless_acc_overflow_failed.SetTarget();
			count_reason(AVX512Profile::VuMaddSlFailAccOverflow);
			if (stackless_input_failed.has_value())
			{
				stackless_input_failed->SetTarget();
				count_reason(AVX512Profile::VuMaddSlFailInput);
			}
			if (stackless_product_failed.has_value())
			{
				stackless_product_failed->SetTarget();
				count_reason(AVX512Profile::VuMaddSlFailProduct);
			}
			if (stackless_booth_product_failed.has_value())
			{
				stackless_booth_product_failed->SetTarget();
				count_reason(AVX512Profile::VuMaddSlFailBoothProduct);
			}
			if (stackless_acc_input_failed.has_value())
			{
				stackless_acc_input_failed->SetTarget();
				count_reason(AVX512Profile::VuMaddSlFailAccInput);
			}
			if (stackless_difference_failed.has_value())
			{
				stackless_difference_failed->SetTarget();
				count_reason(AVX512Profile::VuMaddSlFailDifference);
			}
			if (stackless_result_failed.has_value())
			{
				stackless_result_failed->SetTarget();
				mVUemitSoftProfileCount(AVX512Profile::VuMaddSlFailResult);
			}
			if (stackless_zero_result_failed.has_value())
			{
				stackless_zero_result_failed->SetTarget();
				mVUemitSoftProfileCount(AVX512Profile::VuMaddSlFailResult);
			}
			if (stackless_product_underflow_failed.has_value())
			{
				stackless_product_underflow_failed->SetTarget();
				mVUemitSoftProfileCount(AVX512Profile::VuMaddSlFailProduct);
			}
			if (stackless_product_range_failed.has_value())
			{
				stackless_product_range_failed->SetTarget();
				mVUemitSoftProfileCount(AVX512Profile::VuMaddSlFailProduct);
			}
			for (xForwardJump8& jump : to_tail)
				jump.SetTarget();
		}
		else
		{
		stackless_acc_overflow_failed.SetTarget();
		if (stackless_input_failed.has_value())
			stackless_input_failed->SetTarget();
		if (stackless_product_failed.has_value())
			stackless_product_failed->SetTarget();
		if (stackless_booth_product_failed.has_value())
			stackless_booth_product_failed->SetTarget();
		if (stackless_acc_input_failed.has_value())
			stackless_acc_input_failed->SetTarget();
		if (stackless_difference_failed.has_value())
			stackless_difference_failed->SetTarget();
		if (stackless_result_failed.has_value())
			stackless_result_failed->SetTarget();
		if (stackless_zero_result_failed.has_value())
			stackless_zero_result_failed->SetTarget();
		if (stackless_product_underflow_failed.has_value())
			stackless_product_underflow_failed->SetTarget();
		if (stackless_product_range_failed.has_value())
			stackless_product_range_failed->SetTarget();
		}
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
	}
	// These tiers allocate different temporary registers. Emitting both for one
	// instruction would let a stackless success skip compact-tier spill code which
	// the compile-time allocator has already incorporated into its state.
	if (emit_identity_compact)
	{
		// Times VF0.w = 1.0 with all lanes: the product is Fs. A PS2 zero Fs (E=0) fails the domain
		// check below, so no product is zero on the success path (the old all-zero "product zero"
		// vector only fed a no-op blend and a constant-zero Z bit). AVX-512 keeps the domain mask in
		// k1 and blends with k2. Needs proper testing.
		static const bool s_compact_no_kmask = [] {
			const char* env = std::getenv("PCSX2_VU_SOFT_NO_KMASK");
			return env && env[0] == '1';
		}();
		const bool use_k = x86Emitter::avx512.HasCore() && !s_compact_no_kmask;
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_daz_ftz_mxcsr]);
		const xmm compact_domain = use_k ? xEmptyReg : mVU.regAlloc->allocReg();

		xTEST(ptr8[&mVU.regs().accflag], 0xf);
		xForwardJNZ32 compact_acc_overflow_failed;
		xMOVAPS(native_product, source);
		xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
		if (use_k)
			xVPCMPD(k1, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
		else
		{
			xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
			xMOVAPS(compact_domain, native_work);
		}

		if (needs_status_flags)
		{
			// Multiply-stage S; its Z is always clear here (see above).
			xMOVMSKPS(eax, native_product);
			xXOR(r9d, r9d);
			xTEST(eax, eax);
			xSETNZ(r9b);
			xSHL(r9d, 1);
		}
		if (op.IsKind(VuUpperFmacSoftKind::Msub))
			xPXOR(native_product, ptr128[s_vu_soft_sign]);

		xMOVAPS(native_operand, accumulator);
		xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
		xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_finite_range_biased_max], 6);
			xKORW(k1, k1, k2);
		}
		else
		{
			xPCMP.GTD(native_work, ptr128[s_vu_soft_finite_range_biased_max]);
			xPOR(compact_domain, native_work);
		}
		// Apply the PS2's exponent-distance truncation to the smaller term.
		xPSRL.D(native_work, native_operand, 23);
		xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
		xPSRL.D(native_power, native_product, 23);
		xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
		xPSUB.D(native_work, native_power);
		xPABS.D(native_invalid, native_work);
		xPSUB.D(native_invalid, ptr128[s_vu_soft_one]);
		xPMAX.SD(native_invalid, ptr128[s_vu_soft_zero]);
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_zero], 6);
			xVPBLENDMD(native_work, native_operand, native_product, k2);
			xVPBLENDMD(native_product, native_product, native_operand, k2);
		}
		else
		{
			xPCMP.GTD(native_power, native_work, ptr128[s_vu_soft_zero]);
			xPBLEND.VB(native_work, native_operand, native_product, native_power);
			xPBLEND.VB(native_product, native_product, native_operand, native_power);
		}
		xVPSRLVD(native_work, native_work, native_invalid);
		xVPSLLVD(native_work, native_work, native_invalid);
		xADD.PS(native_product, native_work);

		xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
			xKORTESTW(k1, k2);
		}
		else
		{
			xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
			xPOR(native_work, compact_domain);
			xPTEST(native_work, native_work);
		}
		xForwardJNZ32 compact_domain_failed;

		xMOVAPS(destination, native_product);
		if (needs_mac_flags || needs_status_flags)
			xMOVMSKPS(ecx, native_product);
		if (needs_status_flags)
		{
			xXOR(edx, edx);
			xTEST(ecx, ecx);
			xSETNZ(dl);
			xSHL(edx, 1);
			xOR(r9d, edx);
		}
		if (needs_mac_flags)
		{
			// No zero results here either (they fail the range check), so the MAC is the signs.
			xMOVZX(ecx, ptr8[mVUemitTableAddress(s_vu_soft_lane_mask, rcx, 1)]);
			xSHL(ecx, 4);
			if (mFLAG.doFlag)
				mVUallocMFLAGb(mVU, ecx, mFLAG.write);
		}
		if (needs_status_flags)
			mVUemitSoftSFlagWriteback(mVU, edx, r9d);
		if (op.WritesAcc())
			xMOV(ptr32[&mVU.regs().accflag], 0);
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitSoftProfileCount(AVX512Profile::VuMaddCompactDone);
		if (cold_tail.has_value())
			compact_common_finished.emplace();
		else
			cold_tail.emplace(mVU, "madd_after_compact");

		compact_acc_overflow_failed.SetTarget();
		compact_domain_failed.SetTarget();
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		if (!use_k)
			mVU.regAlloc->clearNeeded(compact_domain);
	}
	else if (emit_register_fallback)
	{
		constexpr int register_input_zero = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
		constexpr int register_product_zero = register_input_zero;
		constexpr int register_acc_zero = register_product_zero + 16;
		constexpr int register_both_zero = register_acc_zero + 16;
		constexpr int register_cancellation = register_both_zero + 16;
		constexpr int register_source = register_cancellation + 16;
		constexpr int register_operand = register_source + 16;
		constexpr int register_booth_correction = register_operand + 16;
		constexpr int register_acc_overflow_result = register_booth_correction + 16; // overflowed ACC lanes
		constexpr int register_special_lanes = register_acc_overflow_result + 16; // retry: x86 mask, VU mask
		constexpr int register_booth_lane_mask = register_special_lanes + 16;
		constexpr int register_stack_size = (register_booth_lane_mask + 4 + 15) & ~15;
		mVUemitUpperSoftStackAlloc(register_stack_size);
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[&s_vu_soft_truncate_daz_ftz_mxcsr]);

		// AVX-512: the lane masks live in k registers instead of stack vectors, which removes the mask
		// spills/reloads, MOVMSKPS+TEST pairs and the two-uop VPBLENDVBs (all legacy-decode bytes on
		// the VU1 thread). k1 = product is a PS2 zero, k3 = ACC is a PS2 zero, k4 = both zero (later
		// also exact cancellation), k5 = cancellation, k7 = written lanes whose ACC is overflowed,
		// k2/k6 scratch. SoftFloat code owns k1-k7 within one instruction; the only call (Booth kernel,
		// cold path) restores k1 afterwards.
		// PCSX2_VU_SOFT_NO_KMASK=1 keeps the vector form. Needs proper testing.
		static const bool s_no_kmask = [] {
			const char* env = std::getenv("PCSX2_VU_SOFT_NO_KMASK");
			return env && env[0] == '1';
		}();
		const bool use_k = x86Emitter::avx512.HasCore() && !s_no_kmask;

		if (AVX512Profile::Enabled())
		{
			xMOVZX(eax, ptr8[&mVU.regs().accflag]);
			xAND(eax, _X_Y_Z_W);
			xForwardJZ8 acc_ovf_none;
			xCMP(eax, _X_Y_Z_W);
			xForwardJNE8 acc_ovf_mixed;
			mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfAllLanes);
			xForwardJump8 acc_ovf_counted;
			acc_ovf_mixed.SetTarget();
			mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfMixed);
			acc_ovf_counted.SetTarget();
			if (needs_result_flags)
				mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfFlags);
			acc_ovf_none.SetTarget();
		}
		// Only the written lanes matter: an overflowed ACC lane the instruction does not write is neither
		// read nor changed. Testing all four sent every MADD to the exact kernel while any other lane of
		// ACC stayed overflowed.
		// A written lane whose ACC overflowed takes PS2Float's rule instead (DetermineMacException): unless
		// its product overflows (which fails the product range check below), the result is the ACC value,
		// MAC O is set with S from that value, and the lane stays overflowed. Katamari had ~21M such MADDs
		// per 40 s, all with other lanes ordinary, all needing flags; the exact kernel took them. The k-mask
		// path keeps those lanes in k7 and patches them at the end. Needs proper testing in games
		// (harness: inline_tests fast vs exact, random accflag).
		std::optional<xForwardJump32> register_acc_overflow_failed;
		std::optional<xForwardJump32> register_acc_overflow_product_edge;
		if (use_k)
		{
			xKXORW(k7, k7, k7);
			xTEST(ptr8[&mVU.regs().accflag], _X_Y_Z_W);
			xForwardJNZ32 acc_overflow_lanes;
			mVUColdSection acc_overflow_cold(mVU, "madd_acc_overflow_lanes");
			acc_overflow_lanes.SetTarget();
			xMOVZX(eax, ptr8[&mVU.regs().accflag]);
			xAND(eax, _X_Y_Z_W);
			xMOVZX(eax, ptr8[mVUemitTableAddress(s_vu_soft_lane_mask, rax, 1)]);
			xKMOVW(k7, eax);
			// An overflowed lane whose ACC is a PS2 zero reports Z instead of O (PS2Float checks zero
			// first). Games keep +-max there; leave the rest to the exact kernel.
			xVPTESTNMD(k6, accumulator, ptr128[s_vu_soft_exp_field], k7);
			xKORTESTW(k6, k6);
			register_acc_overflow_failed.emplace(Jcc_NotZero);
			// Their result is the ACC, or +-max (sign of the product, flipped for MSUB) where the product
			// overflows too. PS2Float::DoMul overflows when Ea + Eb - 127 > 255 (E=0 inputs never do);
			// at exactly 255 it depends on the Booth mantissa product, so that case goes exact. The
			// product itself is not needed for these lanes, so the range and Booth checks skip them.
			mVUemitUpperInlinePrepareOperand(native_work, operand, variant);
			xPSRL.D(native_power, source, 23);
			xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
			xPSRL.D(native_invalid, native_work, 23);
			xPAND(native_invalid, ptr128[s_vu_soft_exp_mask]);
			xVPTESTMD(k6, native_power, native_power, k7);
			xVPTESTMD(k6, native_invalid, native_invalid, k6); // both exponents nonzero
			xPADD.D(native_power, native_invalid);
			// A product that may underflow sets the multiply stage's sticky U; leave that to exact too.
			xVPCMPD(k5, native_power, ptr128[s_vu_soft_exp_sum_382], 0, k6);
			xVPCMPD(k4, native_power, ptr128[s_vu_soft_exp_sum_128], 1, k6);
			xKORTESTW(k5, k4);
			register_acc_overflow_product_edge.emplace(Jcc_NotZero);
			xVPCMPD(k6, native_power, ptr128[s_vu_soft_exp_sum_382], 6, k6); // product overflows
			xPXOR(native_invalid, source, native_work);
			if (op.IsKind(VuUpperFmacSoftKind::Msub))
				xPXOR(native_invalid, ptr128[s_vu_soft_sign]);
			xPOR(native_invalid, ptr128[s_vu_soft_abs]);
			xVPBLENDMD(native_power, accumulator, native_invalid, k6);
			xMOVAPS(ptr128[rsp + register_acc_overflow_result], native_power);
		}
		else
		{
			xTEST(ptr8[&mVU.regs().accflag], _X_Y_Z_W);
			register_acc_overflow_failed.emplace(Jcc_NotZero);
		}
		std::optional<xForwardJump32> register_input_failed;
		std::optional<xForwardJump32> register_corrected_product_failed;
		std::optional<xForwardJump32> ss_direct;
		const bool operand_is_vf0_one = variant == 6 && _Ft_ == 0;
		// Single-lane MADDs with an E=255 Fs, Ft or ACC go straight to the retry: 99% of Katamari's do.
		// MGS3's (~56M per 40 s) never do, and the register path costs them 2.3% fewer MTVU instructions
		// per frame than the retry; the check costs Katamari ~0.5%.
		const bool ss_check_inputs = use_k && _XYZW_SS && !operand_is_vf0_one;
		if (use_k && _XYZW_SS && operand_is_vf0_one)
			ss_direct.emplace();
		mVUemitUpperInlineCopyInactiveOne(mVU, native_product, source);
		mVUemitUpperInlinePrepareOperandOne(mVU, native_operand, operand, variant);
		if (_X_Y_Z_W != 0xf && !use_k)
		{
			xMOVAPS(ptr128[rsp + register_source], native_product);
			xMOVAPS(ptr128[rsp + register_operand], native_operand);
		}
		if (!operand_is_vf0_one)
		{
			// Classify both inputs by absolute bit range. Values below the hidden bit are
			// PS2 zeros; values above the largest finite encoding require exact fallback.
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
			if (ss_check_inputs)
			{
				// Inactive input lanes hold 1.0; the ACC is masked to the written lane.
				xMOV(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				xKMOVW(k5, eax);
				xPAND(native_invalid, accumulator, ptr128[s_vu_soft_abs]);
				xVPCMPD(k6, native_invalid, ptr128[s_vu_soft_max_finite], 6, k5);
				xVPCMPD(k5, native_power, ptr128[s_vu_soft_max_finite], 6);
				xKORW(k6, k6, k5);
				xVPCMPD(k5, native_work, ptr128[s_vu_soft_max_finite], 6);
				xKORTESTW(k6, k5);
				ss_direct.emplace(Jcc_NotZero);
			}
			xPMIN.UD(native_power, native_work);
			std::optional<xForwardJump32> booth_needed;
			if (use_k)
			{
				xVPCMPD(k1, native_power, ptr128[s_vu_soft_hidden_bit], 1); // product zero: min < hidden
				// The host product differs only when the PS2 Booth tree borrows into retained
				// bit 15: Ft has low-half bits, the low mantissa bits of the product are at most
				// the borrow limit, and the product is not a PS2 zero.
				xVPTESTMD(k2, native_operand, ptr128[s_vu_soft_low_16]);
				xPMUL.LD(native_work, native_product, native_operand);
				xPAND(native_work, ptr128[s_vu_soft_mantissa]);
				xVPCMPD(k6, native_work, ptr128[s_vu_soft_borrow_limit], 2, k2); // LE
				xKANDNW(k6, k1, k6);
				xKANDNW(k6, k7, k6); // overflowed ACC lanes do not use the product
				xKORTESTW(k6, k6);
				booth_needed.emplace(Jcc_NotZero);
				xMUL.PS(native_product, native_operand);
			}
			else
			{
				xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
				xPCMP.GTD(native_invalid, native_power);
				xMOVAPS(ptr128[rsp + register_input_zero], native_invalid);
				// The host product differs only when the PS2 Booth tree borrows into retained
				// bit 15. Prove that no active normal lane can observe that correction.
				xPAND(native_power, native_operand, ptr128[s_vu_soft_low_16]); // no low-half bits: no Booth correction
				xPCMP.EQD(native_power, ptr128[s_vu_soft_zero]);
				if (_X_Y_Z_W == 0xf)
					xPMUL.LD(native_product, source, native_operand);
				else
				{
					xMOVAPS(native_product, ptr128[rsp + register_source]);
					xPMUL.LD(native_product, native_product, ptr128[rsp + register_operand]);
				}
				xPAND(native_product, ptr128[s_vu_soft_mantissa]);
				xPCMP.GTD(native_product, ptr128[s_vu_soft_borrow_limit]);
				xPOR(native_product, native_power);
				xPOR(native_product, native_invalid);
				xMOVMSKPS(eax, native_product);
				xXOR(eax, 0xf);
				booth_needed.emplace(Jcc_NotZero);
				if (_X_Y_Z_W == 0xf)
					xMUL.PS(native_product, source, native_operand);
				else
				{
					xMOVAPS(native_product, ptr128[rsp + register_source]);
					xMUL.PS(native_product, ptr128[rsp + register_operand]);
				}
			}
			std::optional<mVUColdSection> register_booth_cold(std::in_place, mVU, "madd_reg_booth");
			booth_needed->SetTarget();
			if (use_k && AVX512Profile::Enabled())
			{
				xKORTESTW(k7, k7);
				xForwardJZ8 no_ovf;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfBooth);
				no_ovf.SetTarget();
			}
			if (use_k)
			{
				// native_product/native_operand still hold the (lane-blended) inputs here.
				xKMOVW(eax, k6);
				xMOVAPS(ptr128[rsp + register_source], native_product);
				xMOVAPS(ptr128[rsp + register_operand], native_operand);
				xVPTERNLOGD(native_work, native_work, native_work, 0xff, k1, true);
				xMOVAPS(ptr128[rsp + register_input_zero], native_work);
			}
			else if (_X_Y_Z_W == 0xf)
			{
				xMOVAPS(ptr128[rsp + register_source], source);
				xMOVAPS(ptr128[rsp + register_operand], native_operand);
			}
			xMOV(ptr32[rsp + register_booth_lane_mask], eax);
			std::optional<xForwardJump32> register_regular_booth;
			std::optional<xForwardJump32> register_booth_correction_ready;
			if (_X_Y_Z_W == 0xf && !needs_result_flags)
			{
				xMOVAPS(native_work, ptr128[rsp + register_source]);
				xPAND(native_work, ptr128[s_vu_soft_mantissa]);
				xPCMP.EQD(native_work, ptr128[s_vu_soft_zero]);
				xMOVMSKPS(edx, native_work);
				xAND(edx, eax);
				xCMP(edx, eax);
				register_regular_booth.emplace(Jcc_NotEqual);
				xPXOR(native_work, native_work);
				for (int lane = 0; lane < 4; lane++)
				{
					xTEST(eax, 1u << lane);
					xForwardJZ8 register_table_lane_ready;
					xMOV(ecx, ptr32[rsp + register_operand + lane * 4]);
					xAND(ecx, 0xffff);
					xMOVZX(ecx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rcx, 1)]);
					xPINSR.D(native_work, ecx, lane);
					register_table_lane_ready.SetTarget();
				}
				xMOVAPS(ptr128[rsp + register_booth_correction], native_work);
				register_booth_correction_ready.emplace();
				register_regular_booth->SetTarget();
			}
			xLEA(rax, ptr[rsp + register_source]);
			xLEA(rdx, ptr[rsp + register_operand]);
			xLEA(rcx, ptr[rsp + register_booth_correction]);
			xMOV(r10d, ptr32[rsp + register_booth_lane_mask]);
			mVUemitSoftProfileCount(AVX512Profile::VuMulBoothCall);
			xCALL(mVU.softMulBoothPacked);
			if (register_booth_correction_ready.has_value())
				register_booth_correction_ready->SetTarget();
			xMOVAPS(native_product, ptr128[rsp + register_source]);
			xMOVAPS(native_operand, ptr128[rsp + register_operand]);
			xMUL.PS(native_product, native_operand);
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_invalid, native_power);
			xPCMP.GTD(native_power, ptr128[s_vu_soft_max_safe]);
			xPOR(native_invalid, native_power);
			xMOVAPS(native_work, ptr128[rsp + register_input_zero]);
			xPANDN(native_work, native_invalid);
			xMOVMSKPS(eax, native_work);
			if (use_k)
			{
				// Overflowed ACC lanes skip the product (the kernel call leaves k7 alone).
				xKMOVW(ecx, k7);
				xNOT(ecx);
				xAND(eax, ecx);
				if (AVX512Profile::Enabled())
				{
					xTEST(eax, eax);
					xForwardJZ8 no_fail;
					mVUemitSoftProfileCount(AVX512Profile::VuMaddRetryFromCorrected);
					no_fail.SetTarget();
				}
			}
			xTEST(eax, eax);
			register_corrected_product_failed.emplace(Jcc_NotZero);
			xMOV(eax, ptr32[rsp + register_booth_lane_mask]);
			xSHL(eax, 4);
			xMOVAPS(native_work, ptr128[mVUemitTableAddress(s_vu_soft_x86_lane_masks.data(), rax, 1)]);
			xPAND(native_work, ptr128[rsp + register_booth_correction]);
			xPSUB.D(native_product, native_work);
			if (use_k)
			{
				// The kernel call may clobber k registers.
				xMOVAPS(native_work, ptr128[rsp + register_input_zero]);
				xVPMOVD2M(k1, native_work);
			}
			register_booth_cold.reset(); // back right after the uncorrected MUL above
		}
		else
		{
			// Times VF0.w = 1.0 the product is the source. Mark PS2 zeros (E=0) in it as zero
			// products like the general path does, and keep the 1.0 blended into inactive lanes:
			// treating either as out of range sent most MADDw/MSUBw to the exact kernel.
			// Needs proper testing in games (harness: inline_tests fast vs exact, Ft=VF0).
			if (_X_Y_Z_W == 0xf)
				xMOVAPS(native_product, source);
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			if (use_k)
			{
				xVPCMPD(k1, native_work, ptr128[s_vu_soft_hidden_bit], 1);
			}
			else
			{
				xMOVAPS(native_invalid, ptr128[s_vu_soft_hidden_bit]);
				xPCMP.GTD(native_invalid, native_work);
				xMOVAPS(ptr128[rsp + register_input_zero], native_invalid);
			}
		}
		xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
			xKANDNW(k2, k1, k2);
			xKANDNW(k2, k7, k2);
			if (AVX512Profile::Enabled())
			{
				xKORTESTW(k7, k7);
				xForwardJZ8 no_ovf;
				xKTESTW(k2, k7);
				xForwardJZ8 not_ovf_lane;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfProductOvfLane);
				not_ovf_lane.SetTarget();
				xKANDNW(k6, k7, k2);
				xKORTESTW(k6, k6);
				xForwardJZ8 not_other_lane;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddAccOvfProductOtherLane);
				not_other_lane.SetTarget();
				no_ovf.SetTarget();
				xKORTESTW(k2, k2);
				xForwardJZ8 no_fail;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddRetryFromProduct);
				no_fail.SetTarget();
			}
			xKORTESTW(k2, k2);
		}
		else
		{
			xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
			xMOVAPS(native_invalid, ptr128[rsp + register_input_zero]);
			xPANDN(native_power, native_invalid, native_work);
			xMOVMSKPS(eax, native_power);
			xTEST(eax, eax);
		}
		xForwardJNZ32 register_product_failed;
		if (needs_status_flags)
		{
			// Multiply-stage Z/S for the sticky status, kept in r9d (no calls before the flag
			// writeback below) instead of the result struct. Overflowed ACC lanes may multiply E=255
			// inputs (a host NaN keeps its own sign), so their S is the sign product of the inputs.
			if (use_k)
			{
				xPXOR(native_work, source, native_operand);
				xVPBLENDMD(native_work, native_product, native_work, k7);
				xMOVMSKPS(eax, native_work);
			}
			else
				xMOVMSKPS(eax, native_product);
			xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xXOR(r9d, r9d);
			xTEST(eax, eax);
			xSETNZ(r9b);
			xSHL(r9d, 1);
			if (use_k)
			{
				xKORTESTW(k1, k1);
			}
			else
			{
				xMOVMSKPS(eax, native_invalid);
				xTEST(eax, eax);
			}
			xSETNZ(al);
			xMOVZX(eax, al);
			xOR(r9d, eax);
		}
		if (op.IsKind(VuUpperFmacSoftKind::Msub))
			xPXOR(native_product, ptr128[s_vu_soft_sign]);

		xMOVAPS(native_operand, accumulator);
		if (_X_Y_Z_W != 0xf)
			xBLEND.PS(native_operand, ptr128[s_vu_soft_float_one],
				(~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf);
		xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
		if (use_k)
		{
			// ACC E=255 fails, except in the overflowed lanes (k7), whose sum is replaced below.
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_max_finite], 6);
			xKANDNW(k6, k7, k6);
			if (AVX512Profile::Enabled())
			{
				xKORTESTW(k6, k6);
				xForwardJZ8 no_fail;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddRetryFromAccInput);
				no_fail.SetTarget();
			}
			xKORTESTW(k6, k6);
		}
		else
		{
			xPCMP.GTD(native_invalid, native_work, ptr128[s_vu_soft_max_finite]);
			xMOVMSKPS(eax, native_invalid);
			xTEST(eax, eax);
		}
		xForwardJNZ32 register_acc_input_failed;
		if (use_k)
		{
			xVPCMPD(k3, native_work, ptr128[s_vu_soft_hidden_bit], 1); // ACC zero
			xKANDW(k4, k3, k1);
		}
		else
		{
			xMOVAPS(native_power, ptr128[s_vu_soft_hidden_bit]);
			xPCMP.GTD(native_power, native_work);
			xMOVAPS(ptr128[rsp + register_acc_zero], native_power);
			xPAND(native_power, ptr128[rsp + register_product_zero]);
			xMOVAPS(ptr128[rsp + register_both_zero], native_power);
		}

		// Pretruncate the smaller normal operand exactly as PS2Float::Add/Sub does.
		xPSRL.D(native_work, native_operand, 23);
		xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
		xPSRL.D(native_power, native_product, 23);
		xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
		xPSUB.D(native_work, native_power);
		xPABS.D(native_invalid, native_work);
		xPCMP.GTD(native_power, native_invalid, ptr128[s_vu_soft_exp_24]);
		// A variable shift count of 32 discards the smaller term, matching
		// PS2Float::Add/Sub when the exponent gap exceeds 24. Use the same
		// count-forcing form as the stackless add path so no lane-mask spill is
		// needed here.
		xPBLEND.VB(native_invalid, native_invalid, ptr128[s_vu_soft_exp_33], native_power);
		xPSUB.D(native_invalid, ptr128[s_vu_soft_one]);
		xPMAX.SD(native_invalid, ptr128[s_vu_soft_zero]);

		// Addition is commutative after MSUB has negated the product. Select
		// the smaller term once, apply the PS2 alignment mask once, and add it
		// to the unmodified larger term.
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_zero], 6);
			xVPBLENDMD(native_work, native_operand, native_product, k2);
			xVPBLENDMD(native_product, native_product, native_operand, k2);
		}
		else
		{
			xPCMP.GTD(native_power, native_work, ptr128[s_vu_soft_zero]);
			xPBLEND.VB(native_work, native_operand, native_product, native_power);
			xPBLEND.VB(native_product, native_product, native_operand, native_power);
		}
		xVPSRLVD(native_work, native_work, native_invalid);
		xVPSLLVD(native_invalid, native_work, native_invalid);
		xPXOR(native_power, native_invalid, ptr128[s_vu_soft_sign]);
		if (use_k)
		{
			xVPCMPD(k5, native_power, native_product, 0); // exact cancellation
		}
		else
		{
			xPCMP.EQD(native_power, native_power, native_product);
			xMOVAPS(ptr128[rsp + register_cancellation], native_power);
		}
		xADD.PS(native_product, native_invalid);

		// A zero ACC naturally leaves the corrected product unchanged after alignment;
		// a zero product selects the unchanged ACC explicitly.
		if (use_k)
		{
			xVPBLENDMD(native_product, native_product, native_operand, k1);
		}
		else
		{
			xMOVAPS(native_power, ptr128[rsp + register_product_zero]);
			xPBLEND.VB(native_product, native_product, native_operand, native_power);
		}

		// When both terms are PS2 zeros, Add/Sub chooses a signed zero from both
		// effective signs. Handle those lanes explicitly instead of rejecting the
		// complete vector. The ACC-zero mask remains available to status timing.
		if (use_k)
		{
			xKORTESTW(k4, k4);
		}
		else
		{
			xMOVAPS(native_power, ptr128[rsp + register_both_zero]);
			xMOVMSKPS(eax, native_power);
			xTEST(eax, eax);
		}
		xForwardJNZ32 register_both_zero_adjustment;
		std::optional<mVUColdSection> register_both_zero_cold(std::in_place, mVU, "madd_both_zero");
		register_both_zero_adjustment.SetTarget();
		xMOVAPS(native_invalid, source);
		xMOVAPS(native_work, operand);
		if (variant != 0)
			xPSHUF.D(native_work, native_work, variant >= 3 ? (variant - 3) * 0x55 : 0);
		xPXOR(native_invalid, native_work);
		if (op.IsKind(VuUpperFmacSoftKind::Msub))
			xPXOR(native_invalid, ptr128[s_vu_soft_sign]);
		xPAND(native_invalid, native_operand);
		xPAND(native_invalid, ptr128[s_vu_soft_sign]);
		if (use_k)
			xVPBLENDMD(native_product, native_product, native_invalid, k4);
		else
			xPBLEND.VB(native_product, native_product, native_invalid, native_power);
		register_both_zero_cold.reset();
		if (use_k)
		{
			// Exact cancellation outside both-zero lanes gives +0; those lanes are zero results too.
			xKANDNW(k5, k4, k5);
			xVPTERNLOGD(native_product, native_product, native_product, 0x00, k5);
			xKORW(k4, k4, k5);
		}
		else
		{
			xMOVAPS(native_power, ptr128[rsp + register_both_zero]);
			xMOVAPS(native_invalid, ptr128[rsp + register_cancellation]);
			xPANDN(native_power, native_invalid);
			xMOVAPS(native_invalid, ptr128[s_vu_soft_zero]);
			xPBLEND.VB(native_product, native_product, native_invalid, native_power);
			xPOR(native_power, ptr128[rsp + register_both_zero]);
			xMOVAPS(ptr128[rsp + register_both_zero], native_power);
		}
		xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
		xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
		// Round-toward-zero saturates a host overflow at max finite. Exclude that
		// boundary so PS2 extended-exponent results use the exact fallback.
		if (use_k)
		{
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
			xKANDNW(k2, k4, k2);
			xKANDNW(k2, k7, k2);
			xKORTESTW(k2, k2);
		}
		else
		{
			xPCMP.GTD(native_work, ptr128[s_vu_soft_safe_range_biased_max]);
			xMOVAPS(native_invalid, ptr128[rsp + register_both_zero]);
			xPANDN(native_power, native_invalid, native_work);
			xMOVMSKPS(eax, native_power);
			xTEST(eax, eax);
		}
		xForwardJNZ32 register_result_failed;
		// Overflowed ACC lanes (k7) take the result computed on entry; they stay overflowed, so accflag is
		// left alone (the other written lanes were clear on entry and still are).
		if (use_k)
		{
			xMOVAPS(native_work, ptr128[rsp + register_acc_overflow_result]);
			xVPBLENDMD(native_product, native_product, native_work, k7);
		}
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);
		if (op.WritesAcc() && !use_k)
			xAND(ptr8[&mVU.regs().accflag], static_cast<u8>(~_X_Y_Z_W));
		if (mFLAG.doFlag || needs_status_flags)
		{
			// MAC and Z/S of the active lanes from one table index. The zero lanes (native_invalid
			// or k4) are both terms zero or exact cancellation; any other zero or denormal result
			// failed the range check above. ACC destinations used to take the zero lanes of the
			// merged ACC and then mask the inactive lanes out again, which is the same.
			// Overflowed ACC lanes are not zero lanes; they add MAC O and status O from accflag.
			xMOVMSKPS(eax, native_product);
			if (use_k)
			{
				xKANDNW(k4, k7, k4);
				xKMOVW(edx, k4);
			}
			else
				xMOVMSKPS(edx, native_invalid);
			const xIndirect8 accflag_byte = ptr8[&mVU.regs().accflag];
			mVUemitSoftFastFlagWriteback(mVU, op, true, false, r9d, use_k ? &accflag_byte : nullptr);
		}
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperSoftStackFree(register_stack_size);
		mVUemitSoftProfileCount(AVX512Profile::VuMaddRegisterDone);
		if (cold_tail.has_value())
			register_common_finished.emplace();
		else
			cold_tail.emplace(mVU, "madd_after_register");

		// E=255 retry (cold, AVX-512 form only): a product that failed only because Fs, Ft or ACC has
		// E=255 (ordinary finite values on the PS2, Inf/NaN to the host) is recomputed one binade
		// lower: an E=255 input is scaled by 2^-1 through its exponent field before the multiply (as
		// the MUL fast path does), otherwise the product is scaled after it, and the ACC of those
		// lanes is scaled too. Booth correction and the truncating PS2 add depend only on mantissas
		// and exponent differences, so the scaled sum is the PS2 sum times 2^-1 exactly whenever no
		// value leaves the normal range; anything that would (an ACC or product with E=1, a scaled
		// result with E=0, a product beyond E=255) still takes the exact path. Mostly single-lane
		// MADDs. k1 = product zero, k7 = scaled lanes, k2 = Fs scaled, k3 = Ft scaled, k5 = product
		// scaled after the multiply. Needs proper testing in games (harness: inline_tests fast vs exact).
		std::deque<std::pair<xForwardJump32, AVX512Profile::SoftCounter>> retry_failed;
		const auto retry_fail = [&retry_failed](JccComparisonType cc, AVX512Profile::SoftCounter reason) {
			retry_failed.emplace_back(std::piecewise_construct, std::forward_as_tuple(cc), std::forward_as_tuple(reason));
		};
		if (use_k)
		{
			const mVUColdPerfRange retry_perf(mVU, "madd_e255_retry");
			register_product_failed.SetTarget();
			register_acc_input_failed.SetTarget();
			if (ss_direct.has_value())
				ss_direct->SetTarget();
			if (register_corrected_product_failed.has_value())
			{
				register_corrected_product_failed->SetTarget();
				register_corrected_product_failed.reset();
			}
			// Overflowed ACC lanes (accflag) follow the register path's rule here too: their result (the
			// ACC or +-max) was computed on entry, so the product, ACC and result checks skip them. The k
			// registers are all taken, so the mask is reloaded from accflag where it is needed.
			const auto load_acc_overflow_lanes = [](const xRegisterK& k) {
				xMOV(eax, ptr32[rsp + register_special_lanes]);
				xKMOVW(k, eax);
			};
			mVUemitUpperInlineCopyInactiveOne(mVU, native_product, source);
			mVUemitUpperInlinePrepareOperandOne(mVU, native_operand, operand, variant);
			// Special lanes, whose result does not need the product: overflowed ACC lanes (result computed
			// on entry) and lanes whose PS2 product certainly overflows (Ea + Eb - 127 > 255, no E=0 input):
			// PS2Float gives +-max there (sign of the product, flipped for MSUB) with O set, whatever the ACC,
			// and an ACC destination becomes overflowed. Katamari multiplied such pairs ~16M times per 40 s,
			// every one through the exact kernel before. Inactive lanes hold 1.0 and never qualify.
			// Needs proper testing in games (harness: inline_tests fast vs exact).
			xMOVZX(eax, ptr8[&mVU.regs().accflag]);
			xAND(eax, _X_Y_Z_W);
			xMOVZX(eax, ptr8[mVUemitTableAddress(s_vu_soft_lane_mask, rax, 1)]);
			xKMOVW(k6, eax);
			xPSRL.D(native_power, native_product, 23);
			xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
			xPSRL.D(native_work, native_operand, 23);
			xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
			xVPTESTMD(k5, native_power, native_power);
			xVPTESTMD(k5, native_work, native_work, k5);
			xPADD.D(native_power, native_work);
			xVPCMPD(k5, native_power, ptr128[s_vu_soft_exp_sum_382], 6, k5); // product overflows
			xKORTESTW(k5, k5);
			xForwardJZ32 retry_no_product_overflow;
			xPXOR(native_invalid, native_product, native_operand);
			if (op.IsKind(VuUpperFmacSoftKind::Msub))
				xPXOR(native_invalid, ptr128[s_vu_soft_sign]);
			xPOR(native_invalid, ptr128[s_vu_soft_abs]);
			xMOVAPS(native_work, ptr128[rsp + register_acc_overflow_result]);
			xVPBLENDMD(native_work, native_work, native_invalid, k5);
			xMOVAPS(ptr128[rsp + register_acc_overflow_result], native_work);
			xKORW(k6, k6, k5);
			retry_no_product_overflow.SetTarget();
			xKMOVW(eax, k6);
			xMOV(ptr32[rsp + register_special_lanes], eax);
			xMOVZX(eax, ptr8[mVUemitTableAddress(s_vu_soft_lane_mask, rax, 1)]);
			xMOV(ptr32[rsp + register_special_lanes + 4], eax);
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
			xVPCMPD(k2, native_power, ptr128[s_vu_soft_max_finite], 6); // Fs E=255
			xVPCMPD(k3, native_work, ptr128[s_vu_soft_max_finite], 6); // Ft E=255
			xPMIN.UD(native_invalid, native_power, native_work);
			xVPCMPD(k1, native_invalid, ptr128[s_vu_soft_hidden_bit], 1); // product zero
			xKANDNW(k2, k1, k2);
			xKANDNW(k3, k1, k3);
			xKORW(k7, k2, k3);
			// ACC E=255 with ordinary inputs: scale the product after the multiply instead.
			xMOVAPS(native_invalid, accumulator);
			xPAND(native_invalid, ptr128[s_vu_soft_abs]);
			xVPCMPD(k5, native_invalid, ptr128[s_vu_soft_max_finite], 6); // ACC E=255
			xKANDNW(k5, k1, k5);
			xKANDNW(k5, k7, k5);
			load_acc_overflow_lanes(k6);
			xKANDNW(k5, k6, k5); // an overflowed ACC is not added, so its lane needs no scaling
			xKORW(k7, k7, k5); // scaled lanes (none: an ordinary attempt, as for direct single-lane entries)
			if (AVX512Profile::Enabled() && _XYZW_SS)
			{
				xKORTESTW(k7, k7);
				xForwardJNZ8 scaled;
				mVUemitSoftProfileCount(AVX512Profile::VuMaddRetrySSPlain);
				scaled.SetTarget();
			}
			xVPSUBD(native_product, native_product, ptr128[s_vu_soft_hidden_bit], k2);
			xVPSUBD(native_operand, native_operand, ptr128[s_vu_soft_hidden_bit], k3);
			// Both implementations of the packed Booth helper preserve the opmasks.
			xVPTESTMD(k4, native_operand, ptr128[s_vu_soft_low_16]);
			xPMUL.LD(native_work, native_product, native_operand);
			xPAND(native_work, ptr128[s_vu_soft_mantissa]);
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_borrow_limit], 2, k4);
			xKANDNW(k6, k1, k6);
			load_acc_overflow_lanes(k3); // k2/k3 are free once the inputs are scaled
			xKANDNW(k6, k3, k6);
			xKORTESTW(k6, k6);
			xForwardJNZ32 retry_booth;
			xMUL.PS(native_product, native_operand);
			std::optional<mVUColdSection> retry_booth_section(std::in_place, mVU, "madd_retry_booth"); // nested: stays inline
			retry_booth.SetTarget();
			xKMOVW(eax, k6);
			// Every Booth lane with a zero Fs mantissa (E=255 Fs here is mostly +-2^128): the
			// correction is the first-one table entry of Ft's low half, no kernel call.
			xVPTESTMD(k4, native_product, ptr128[s_vu_soft_mantissa]);
			xKTESTW(k4, k6);
			xForwardJNZ32 retry_booth_regular;
			xPXOR(native_work, native_work);
			for (int lane = 0; lane < 4; lane++)
			{
				if (!(s_vu_soft_lane_mask[_X_Y_Z_W] & (1u << lane)))
					continue;
				xTEST(eax, 1u << lane);
				xForwardJZ8 retry_table_lane_ready;
				xPEXTR.D(ecx, native_operand, lane);
				xAND(ecx, 0xffff);
				xMOVZX(ecx, ptr8[mVUemitTableAddress(MicroVUSoftFloatTables::first_one_correction_lookup, rcx, 1)]);
				xPINSR.D(native_work, ecx, lane);
				retry_table_lane_ready.SetTarget();
			}
			xMUL.PS(native_product, native_operand);
			xPAND(native_power, native_product, ptr128[s_vu_soft_abs]);
			xVPCMPD(k6, native_power, ptr128[s_vu_soft_max_safe], 6);
			xKANDNW(k6, k1, k6);
			xKANDNW(k6, k3, k6);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryProduct);
			xPSUB.D(native_product, native_work);
			xForwardJump32 retry_table_done;
			retry_booth_regular.SetTarget();
			xMOVAPS(ptr128[rsp + register_source], native_product);
			xMOVAPS(ptr128[rsp + register_operand], native_operand);
			xMOV(r10d, eax);
			xLEA(rax, ptr[rsp + register_source]);
			xLEA(rdx, ptr[rsp + register_operand]);
			xLEA(rcx, ptr[rsp + register_booth_correction]);
			mVUemitSoftProfileCount(AVX512Profile::VuMaddRetryBooth);
			xCALL(mVU.softMulBoothPacked);
			xMOVAPS(native_operand, ptr128[rsp + register_operand]);
			xMOVAPS(native_product, ptr128[rsp + register_source]);
			xMUL.PS(native_product, native_operand);
			// A host product saturated to FLT_MAX must fail before the correction moves it below the
			// limit (the register path's Booth edge does the same).
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_max_safe], 6);
			xKANDNW(k6, k1, k6);
			xKANDNW(k6, k3, k6);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryProduct);
			// The helper already returns zero in every inactive lane.
			xMOVAPS(native_work, ptr128[rsp + register_booth_correction]);
			xPSUB.D(native_product, native_work);
			retry_table_done.SetTarget();
			retry_booth_section.reset();
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
			xKANDNW(k6, k1, k6);
			xKANDNW(k6, k3, k6);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryProduct);
			// Scale the products of the ACC-only lanes; they must stay normal (E >= 2).
			xVPSUBD(native_product, native_product, ptr128[s_vu_soft_hidden_bit], k5);
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_hidden_bit], 1, k5);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryProduct);
			// The multiply-stage Z/S does not depend on the scaling.
			if (needs_status_flags)
			{
				xMOVMSKPS(eax, native_product);
				xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
				xXOR(r9d, r9d);
				xTEST(eax, eax);
				xSETNZ(r9b);
				xSHL(r9d, 1);
				xKORTESTW(k1, k1);
				xSETNZ(al);
				xMOVZX(eax, al);
				xOR(r9d, eax);
			}
			if (op.IsKind(VuUpperFmacSoftKind::Msub))
				xPXOR(native_product, ptr128[s_vu_soft_sign]);

			xMOVAPS(native_operand, accumulator);
			if (_X_Y_Z_W != 0xf)
				xBLEND.PS(native_operand, ptr128[s_vu_soft_float_one], (~s_vu_soft_lane_mask[_X_Y_Z_W]) & 0xf);
			xPAND(native_work, native_operand, ptr128[s_vu_soft_abs]);
			// An E=255 ACC is fine in scaled lanes and in product-zero lanes (the result is the ACC).
			xVPCMPD(k6, native_work, ptr128[s_vu_soft_max_finite], 6);
			xKANDNW(k6, k7, k6);
			xKANDNW(k6, k1, k6);
			load_acc_overflow_lanes(k2);
			xKANDNW(k6, k2, k6);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryAccBig);
			xVPCMPD(k3, native_work, ptr128[s_vu_soft_hidden_bit], 1); // ACC zero
			xKANDW(k4, k3, k1);
			// Scale the nonzero ACC of the scaled lanes too; it must stay normal (E >= 2).
			xKANDNW(k5, k3, k7);
			xVPSUBD(native_invalid, native_work, ptr128[s_vu_soft_hidden_bit], k5, true);
			xVPCMPD(k6, native_invalid, ptr128[s_vu_soft_hidden_bit], 1, k5);
			xKORTESTW(k6, k6);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryAccSmall);
			xVPSUBD(native_operand, native_operand, ptr128[s_vu_soft_hidden_bit], k5);

			// The same truncating add as the k-mask register path above.
			xPSRL.D(native_work, native_operand, 23);
			xPAND(native_work, ptr128[s_vu_soft_exp_mask]);
			xPSRL.D(native_power, native_product, 23);
			xPAND(native_power, ptr128[s_vu_soft_exp_mask]);
			xPSUB.D(native_work, native_power);
			xPABS.D(native_invalid, native_work);
			xPCMP.GTD(native_power, native_invalid, ptr128[s_vu_soft_exp_24]);
			xPBLEND.VB(native_invalid, native_invalid, ptr128[s_vu_soft_exp_33], native_power);
			xPSUB.D(native_invalid, ptr128[s_vu_soft_one]);
			xPMAX.SD(native_invalid, ptr128[s_vu_soft_zero]);
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_zero], 6);
			xVPBLENDMD(native_work, native_operand, native_product, k2);
			xVPBLENDMD(native_product, native_product, native_operand, k2);
			xVPSRLVD(native_work, native_work, native_invalid);
			xVPSLLVD(native_invalid, native_work, native_invalid);
			xPXOR(native_power, native_invalid, ptr128[s_vu_soft_sign]);
			xVPCMPD(k5, native_power, native_product, 0); // exact cancellation
			xKANDNW(k5, k1, k5); // product-zero lanes take the ACC as it is (it may be E=255 here)
			xADD.PS(native_product, native_invalid);
			xVPBLENDMD(native_product, native_product, native_operand, k1);
			xKORTESTW(k4, k4);
			xForwardJZ32 retry_no_both_zero;
			xMOVAPS(native_invalid, source);
			xMOVAPS(native_work, operand);
			if (variant != 0)
				xPSHUF.D(native_work, native_work, variant >= 3 ? (variant - 3) * 0x55 : 0);
			xPXOR(native_invalid, native_work);
			if (op.IsKind(VuUpperFmacSoftKind::Msub))
				xPXOR(native_invalid, ptr128[s_vu_soft_sign]);
			xPAND(native_invalid, native_operand);
			xPAND(native_invalid, ptr128[s_vu_soft_sign]);
			xVPBLENDMD(native_product, native_product, native_invalid, k4);
			retry_no_both_zero.SetTarget();
			xKANDNW(k5, k4, k5);
			xVPTERNLOGD(native_product, native_product, native_product, 0x00, k5);
			xKORW(k4, k4, k5);
			// Range of the scaled result; product-zero lanes hold the ACC itself and always pass.
			xPAND(native_work, native_product, ptr128[s_vu_soft_abs]);
			xPADD.D(native_work, ptr128[s_vu_soft_exp_field]);
			xVPCMPD(k2, native_work, ptr128[s_vu_soft_safe_range_biased_max], 6);
			xKANDNW(k2, k4, k2);
			xKANDNW(k2, k1, k2);
			load_acc_overflow_lanes(k3);
			xKANDNW(k2, k3, k2);
			xKORTESTW(k2, k2);
			retry_fail(Jcc_NotZero, AVX512Profile::VuMaddRetryResult);
			// Undo the scaling on the nonzero results (product-zero lanes were never scaled).
			xKANDNW(k5, k4, k7);
			xVPADDD(native_product, native_product, ptr128[s_vu_soft_hidden_bit], k5);
			// Special lanes take their precomputed result (ACC or +-max).
			xMOVAPS(native_work, ptr128[rsp + register_acc_overflow_result]);
			xVPBLENDMD(native_product, native_product, native_work, k3);
			mVUemitUpperInlineCommitResult(mVU, destination, native_product);
			if (op.WritesAcc())
			{
				xMOV(eax, ptr32[rsp + register_special_lanes + 4]);
				xOR(ptr8[&mVU.regs().accflag], al); // the special lanes are overflowed results
			}
			if (mFLAG.doFlag || needs_status_flags)
			{
				xMOVMSKPS(eax, native_product);
				xKANDNW(k4, k3, k4);
				xKMOVW(edx, k4);
				const xIndirect8 special_lanes_vu = ptr8[rsp + register_special_lanes + 4];
				mVUemitSoftFastFlagWriteback(mVU, op, true, false, r9d, &special_lanes_vu);
			}
			if (switch_native_mxcsr)
				xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
			mVUemitUpperSoftStackFree(register_stack_size);
			mVUemitSoftProfileCount(AVX512Profile::VuMaddRetryDone);
			retry_finished.emplace();
		}

		std::optional<xForwardJump32> product_histogram_join;
		if (AVX512Profile::Enabled() && !use_k)
		{
			register_product_failed.SetTarget();
			mVUemitSoftProfileCount(AVX512Profile::VuMaddFailProduct);
			mVUemitSoftMaddProductFailureHistogram(mVU, source, native_operand, accumulator, native_power, native_product);
			product_histogram_join.emplace();
		}
		{
			mVUSoftFailureJoin failures;
			failures.Bind(register_acc_overflow_failed, AVX512Profile::VuMaddFailAccOverflow);
			failures.Bind(register_acc_overflow_product_edge, AVX512Profile::VuMaddRetryAccOverflow);
			failures.Bind(register_input_failed, AVX512Profile::VuMaddFailInput);
			if (!AVX512Profile::Enabled() && !use_k)
				failures.Bind(register_product_failed, AVX512Profile::VuMaddFailProduct);
			for (auto& [edge, reason] : retry_failed)
				failures.Bind(edge, reason);
			failures.Bind(register_corrected_product_failed, AVX512Profile::VuMaddFailCorrected);
			if (!use_k)
				failures.Bind(register_acc_input_failed, AVX512Profile::VuMaddFailAccInput);
			failures.Bind(register_result_failed, AVX512Profile::VuMaddFailResult);
		}
		if (product_histogram_join.has_value())
			product_histogram_join->SetTarget();
		if (switch_native_mxcsr)
			xLDMXCSR(ptr32[mVU.index == 0 ? &EmuConfig.Cpu.VU0FPCR.bitmask : &EmuConfig.Cpu.VU1FPCR.bitmask]);
		mVUemitUpperSoftStackFree(register_stack_size);
	}
	// Every vector direct miss uses one shared generated exact kernel. Scalar instructions
	// continue through the inline exact loop below.
	if (!_XYZW_SS)
	{
		constexpr int exact_vector_source = (sizeof(VuSoftFmacJitResult) + 15) & ~15;
		constexpr int exact_vector_operand = exact_vector_source + 16;
		constexpr int exact_vector_accumulator = exact_vector_operand + 16;
		constexpr int exact_vector_stack_size = exact_vector_accumulator + 16;
		mVUemitUpperSoftStackAlloc(exact_vector_stack_size);
		xMOVAPS(ptr128[rsp + exact_vector_source], source);
		mVUemitUpperInlinePrepareOperand(native_operand, operand, variant);
		xMOVAPS(ptr128[rsp + exact_vector_operand], native_operand);
		xMOVAPS(ptr128[rsp + exact_vector_accumulator], accumulator);
		xLEA(rax, ptr[rsp + exact_vector_source]);
		xLEA(rdx, ptr[rsp + exact_vector_operand]);
		xLEA(rcx, ptr[rsp + exact_vector_accumulator]);
		xMOVZX(r8d, ptr8[&mVU.regs().accflag]);
		xLEA(r9, ptr[rsp + result_offset]);
		xMOV(r10d, _X_Y_Z_W);
		mVUemitSoftProfileCount(AVX512Profile::VuMaddExactVectorCall);
		xCALL(mVU.softMaddExactVector[op.IsKind(VuUpperFmacSoftKind::Msub) ? 1 : 0]
									 [op.WritesAcc() ? 1 : 0]);

		xMOVAPS(native_product, resultPtr(offsetof(VuSoftFmacJitResult, value)));
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);
		if (op.WritesAcc())
			mVUemitUpperInlineSoftAccOverflowWriteback(mVU, result_offset);
		mVUemitSoftFlagWriteback(mVU, result_offset, op);
		mVUemitUpperSoftStackFree(exact_vector_stack_size);
		if (register_common_finished.has_value())
			register_common_finished->SetTarget();
		if (compact_common_finished.has_value())
			compact_common_finished->SetTarget();
		if (retry_finished.has_value())
			retry_finished->SetTarget();
		cold_tail.reset(); // back on the hot path right after the first fast path's success
		if (stackless_common_finished.has_value())
			stackless_common_finished->SetTarget();
		if (zero_product_common_finished.has_value())
			zero_product_common_finished->SetTarget();
		mVU.regAlloc->clearNeeded(destination);
		if (destination.Id != accumulator.Id)
			mVU.regAlloc->clearNeeded(accumulator);
		if (use_packed_native)
		{
			mVU.regAlloc->clearNeeded(native_power);
			mVU.regAlloc->clearNeeded(native_invalid);
			mVU.regAlloc->clearNeeded(native_work);
			mVU.regAlloc->clearNeeded(native_operand);
			mVU.regAlloc->clearNeeded(native_product);
		}
		mVU.regAlloc->clearNeeded(operand);
		mVU.regAlloc->clearNeeded(source);
		return;
	}

	mVUemitUpperSoftStackAlloc(stack_size);
	if (needs_result_flags)
	{
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0);
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, mul_stage_status_flags)), 0);
	}
	if (op.WritesAcc())
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)), 0);
	if (op.WritesAcc() && _XYZW_SS)
		mVUemitSoftProfileCount(AVX512Profile::VuMaddScalarAcc);
	xMOVAPS(ptr128[rsp + source_values], source);
	if (op.WritesAcc() && _XYZW_SS)
	{
		const int active_lane = _X ? 0 : (_Y ? 1 : (_Z ? 2 : 3));
		xMOVD(eax, accumulator);
		xMOV(ptr32[rsp + accumulator_values + active_lane * 4], eax);
	}
	else
	{
		xMOVAPS(ptr128[rsp + accumulator_values], accumulator);
	}
	if (variant == 0)
		xMOVAPS(ptr128[rsp + operand_values], operand);
	else
	{
		mVUemitUpperInlineExtractOperand(eax, operand, op, 0);
		for (int lane = 0; lane < 4; lane++)
			xMOV(ptr32[rsp + operand_values + lane * 4], eax);
	}

	xMOVZX(eax, ptr8[&mVU.regs().accflag]);
	xMOV(ptr32[rsp + incoming_acc_overflow], eax);

	if (variant != 0)
		mVUemitUpperInlineExtractOperand(r9d, operand, op, 0);

	// VPSRLVD/VPSLLVD make the packed helper AVX2-only. This condition is evaluated
	// while recompiling, so unsupported hosts fall through to the exact scalar path
	// without adding a branch to generated code.
	if (!switch_mxcsr && g_cpu.vectorISA >= ProcessorFeatures::VectorISA::AVX2)
	{
		// The packed helper gives up on any E=0 or E=255 input of an active lane, which was 98% of
		// single-lane MADDs in Katamari (mostly an E=255 Fs). Check the lane's Fs/Ft/ACC exponent
		// fields here and go straight to the per-lane kernel instead of calling a helper that fails.
		std::optional<xForwardJump32> skip_packed[3];
		if (_XYZW_SS)
		{
			const int active_lane = _X ? 0 : (_Y ? 1 : (_Z ? 2 : 3));
			const int offsets[3] = {source_values, operand_values, accumulator_values};
			for (int i = 0; i < 3; i++)
			{
				// (e - hidden) > (254 - 1) << 23 unsigned  <=>  e == 0 || e == 255
				xMOV(eax, ptr32[rsp + offsets[i] + active_lane * 4]);
				xAND(eax, 0x7f800000);
				xSUB(eax, 0x00800000);
				xCMP(eax, 0x7e800000);
				skip_packed[i].emplace(Jcc_Above);
			}
		}
		xLEA(rax, ptr[rsp + source_values]);
		xLEA(rdx, ptr[rsp + operand_values]);
		xLEA(rcx, ptr[rsp + accumulator_values]);
		xMOV(r8d, ptr32[rsp + incoming_acc_overflow]);
		xLEA(r9, ptr[rsp + result_offset]);
		xMOV(r10d, static_cast<u32>(_X_Y_Z_W));
		xMOV(r11d, static_cast<u32>(s_vu_soft_lane_mask[_X_Y_Z_W]));
		mVUemitSoftProfileCount(AVX512Profile::VuMaddPackedCall);
		xCALL(mVU.softMaddPacked[op.IsKind(VuUpperFmacSoftKind::Msub) ? 1 : 0]);
		xTEST(eax, eax);
		xForwardJZ32 outlined_common_failed;
		xMOVAPS(native_product, resultPtr(offsetof(VuSoftFmacJitResult, value)));
		outlined_result_ready.emplace();
		outlined_common_failed.SetTarget();
		for (std::optional<xForwardJump32>& skip : skip_packed)
		{
			if (skip.has_value())
				skip->SetTarget();
		}
	}
	// The lane mask is known while recompiling. Emit one semiraw multiply/add
	// call per active lane instead of a four-iteration runtime search and avoid
	// materializing the truncated product between two helper calls. Scalar
	// instructions consequently emit exactly one helper call.
	for (int lane = 0; lane < 4; lane++)
	{
		const u32 lane_bit = 8u >> lane;
		if (!(static_cast<u32>(_X_Y_Z_W) & lane_bit))
			continue;
		xMOV(eax, ptr32[rsp + source_values + lane * 4]);
		xMOV(edx, ptr32[rsp + operand_values + lane * 4]);
		xMOV(ecx, ptr32[rsp + accumulator_values + lane * 4]);
		xMOV(r8d, ptr32[rsp + incoming_acc_overflow]);
		xAND(r8d, lane_bit);
		xMOV(r9d, op.IsKind(VuUpperFmacSoftKind::Msub) ? 1 : 0);
		mVUemitSoftProfileCount(AVX512Profile::VuMaddLaneCall);
		xCALL(mVU.softMaddIntegratedLane);
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, value) + lane * 4), eax);
		xMOV(ptr32[rsp + lane_flags + lane * 4], edx);
		if (needs_result_flags)
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mul_stage_status_flags)), ecx);
		if (op.WritesAcc())
		{
			xTEST(edx, lane_overflow);
			xForwardJZ8 lane_did_not_overflow;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, acc_overflow_mask)), lane_bit);
			lane_did_not_overflow.SetTarget();
		}
	}
	if (use_packed_native)
	{
		xForwardJump32 exact_result_tail;
		if (outlined_result_ready.has_value())
			outlined_result_ready->SetTarget();
		mVUemitUpperInlineCommitResult(mVU, destination, native_product);

		if (needs_result_flags)
		{
			xMOVMSKPS(eax, native_product);
			xAND(eax, s_vu_soft_lane_mask[_X_Y_Z_W]);
			xMOVDZX(native_invalid, eax);
			xMOVAPS(native_power, ptr128[s_vu_soft_lane_mask]);
			xPSHUF.B(native_power, native_invalid);
			xMOVD(eax, native_power);
			xSHL(eax, 4);
			xMOV(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), eax);
		}
		native_active_flags_ready.emplace();
		exact_result_tail.SetTarget();
	}

	for (int lane = 0; lane < 4; lane++)
	{
		if (!(static_cast<u32>(_X_Y_Z_W) & (8u >> lane)))
			continue;
		const u32 shift = 3 - lane;
		xMOV(eax, resultPtr(offsetof(VuSoftFmacJitResult, value) + lane * 4));
		xPINSR.D(destination, eax, _XYZW_SS ? 0 : lane);
		if (needs_result_flags)
		{
			xTEST(eax, 0x80000000);
			xForwardJZ8 result_lane_positive;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0010u << shift);
			result_lane_positive.SetTarget();
			xTEST(ptr32[rsp + lane_flags + lane * 4], lane_underflow);
			xForwardJZ8 result_lane_not_underflow;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0101u << shift);
			xForwardJump32 result_lane_flags_ready;
			result_lane_not_underflow.SetTarget();
			xMOV(edx, eax);
			xAND(edx, 0x7fffffff);
			xForwardJNZ8 result_lane_not_zero;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0001u << shift);
			xForwardJump32 result_lane_flags_ready_from_zero;
			result_lane_not_zero.SetTarget();
			xTEST(ptr32[rsp + lane_flags + lane * 4], lane_overflow);
			xForwardJZ8 result_lane_flags_ready_nonexception;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x1000u << shift);
			result_lane_flags_ready.SetTarget();
			result_lane_flags_ready_from_zero.SetTarget();
			result_lane_flags_ready_nonexception.SetTarget();
		}
	}
	if (use_packed_native)
		native_active_flags_ready->SetTarget();

	const bool scalar_mask = _X_Y_Z_W == 0x1 || _X_Y_Z_W == 0x2 || _X_Y_Z_W == 0x4 || _X_Y_Z_W == 0x8;
	if (needs_result_flags && op.WritesAcc() && _X_Y_Z_W != 0xf && !scalar_mask)
	{
		for (int lane = 0; lane < 4; lane++)
		{
			const u32 lane_bit = 8u >> lane;
			if (static_cast<u32>(_X_Y_Z_W) & lane_bit)
				continue;
			const u32 shift = 3 - lane;
			xMOV(eax, ptr32[&mVU.regs().ACC.UL[lane]]);
			xTEST(eax, 0x80000000);
			xForwardJZ8 inactive_lane_positive;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0010u << shift);
			inactive_lane_positive.SetTarget();
			xAND(eax, 0x7fffffff);
			xForwardJNZ8 inactive_lane_nonzero;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x0001u << shift);
			xForwardJump8 inactive_lane_flags_ready;
			inactive_lane_nonzero.SetTarget();
			xTEST(ptr32[rsp + incoming_acc_overflow], lane_bit);
			xForwardJZ8 inactive_lane_flags_ready_nonoverflow;
			xOR(resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)), 0x1000u << shift);
			inactive_lane_flags_ready.SetTarget();
			inactive_lane_flags_ready_nonoverflow.SetTarget();
		}
	}
	if (needs_result_flags)
	{
		mVUemitUpperStatusFromMacFlags(
			resultPtr(offsetof(VuSoftFmacJitResult, mac_flags)),
			resultPtr(offsetof(VuSoftFmacJitResult, status_flags)));
		xOR(ecx, resultPtr(offsetof(VuSoftFmacJitResult, mul_stage_status_flags)));
		xMOV(resultPtr(offsetof(VuSoftFmacJitResult, sticky_status_flags)), ecx);
	}
	if (op.WritesAcc())
	{
		mVUemitUpperInlineSoftAccOverflowWriteback(mVU, result_offset);
	}
	mVUemitSoftFlagWriteback(mVU, result_offset, op);
	mVUemitUpperSoftStackFree(stack_size);
	if (register_common_finished.has_value())
		register_common_finished->SetTarget();
	if (compact_common_finished.has_value())
		compact_common_finished->SetTarget();
	if (retry_finished.has_value())
		retry_finished->SetTarget();
	cold_tail.reset();
	mVU.regAlloc->clearNeeded(destination);
	if (destination.Id != accumulator.Id)
		mVU.regAlloc->clearNeeded(accumulator);
	if (use_packed_native)
	{
		mVU.regAlloc->clearNeeded(native_power);
		mVU.regAlloc->clearNeeded(native_invalid);
		mVU.regAlloc->clearNeeded(native_work);
		mVU.regAlloc->clearNeeded(native_operand);
		mVU.regAlloc->clearNeeded(native_product);
	}
	mVU.regAlloc->clearNeeded(operand);
	mVU.regAlloc->clearNeeded(source);
}

static void mVUemitUpperSoftExact(microVU& mVU, VuUpperFmacSoftDescriptor op)
{
	if (op.IsAddSub())
	{
		mVUemitUpperInlineAddSubExactResult(mVU, op);
		mVU.regAlloc->markSoftNonExtended(op.WritesAcc() ? mVUsoftAccRegisterIndex : _Fd_, _X_Y_Z_W);
		return;
	}
	mVUemitSoftProfileCount(op.IsKind(VuUpperFmacSoftKind::Mul) ? AVX512Profile::VuMul : AVX512Profile::VuMadd);
	mVU.regAlloc->flushSoftFloatClobberedGPRs();
	const int variant = op.OperandVariant();
	const xmm& source = mVU.regAlloc->allocReg(_Fs_);
	xmm operand;
	if (variant == 1)
	{
		operand = mVU.regAlloc->allocReg(33);
	}
	else if (variant == 2)
	{
		operand = mVU.regAlloc->allocReg();
		getQreg(operand, mVUinfo.readQ);
	}
	else
	{
		operand = mVU.regAlloc->allocReg(_Ft_);
	}
	if (op.ReadsQ())
	{
		xMOVSS(ptr32[&mVU.regs().VI[REG_Q].UL], operand);
	}
	if (op.IsKind(VuUpperFmacSoftKind::Mul))
	{
		const int destination_reg = op.WritesAcc() ? mVUsoftAccRegisterIndex : _Fd_;
		const int destination_load = _X_Y_Z_W == 0xf ? -1 : destination_reg;
		const xmm& destination = mVU.regAlloc->allocReg(destination_load, destination_reg, _X_Y_Z_W);
		mVUemitUpperInlineMulExactResult(mVU, op, source, operand, destination);
		mVU.regAlloc->markSoftNonExtended(destination_reg, _X_Y_Z_W);
		return;
	}
	if (op.IsMultiplyAdd())
	{
		const u8 source_mask = static_cast<u8>(_X_Y_Z_W);
		const u8 operand_mask = variant == 0 ? source_mask :
		                                       (variant >= 3 ? static_cast<u8>(8u >> (variant - 3)) : 0);
		bool source_nonextended =
			(mVU.regAlloc->getSoftNonExtendedMask(_Fs_) & source_mask) == source_mask;
		bool operand_nonextended = operand_mask != 0 &&
		                           (mVU.regAlloc->getSoftNonExtendedMask(_Ft_) & operand_mask) == operand_mask;
		// "Nonextended" only means E != 255 for the covered lanes. The lowering handles
		// a one-sided proof by checking just the other input. Needs proper testing.
		const xmm& accumulator = mVU.regAlloc->allocReg(32);
		const bool accumulator_nonextended =
			mVU.regAlloc->getSoftNonExtendedMask(mVUsoftAccRegisterIndex) == 0xf;
		const int destination_reg = op.WritesAcc() ? 32 : _Fd_;
		const int destination_load = op.WritesAcc() ? 32 : (_X_Y_Z_W == 0xf ? -1 : _Fd_);
		const xmm& destination = mVU.regAlloc->allocReg(destination_load, destination_reg, _X_Y_Z_W,
			!op.WritesAcc());
		mVUemitUpperInlineMaddExactResult(mVU, op, source, operand,
			accumulator, destination, true, accumulator_nonextended,
			source_nonextended, operand_nonextended, false);
		mVU.regAlloc->markSoftNonExtended(destination_reg, _X_Y_Z_W);
		return;
	}
	pxFailRel("Unsupported upper softfloat operation reached exact lowering.");
	return;
}



static bool mVUdecodeBroadcastDotProductOp(u32 code, VuUpperFmacSoftDescriptor* op)
{
	const u32 opcode = code & 0x3f;
	const u32 sub_opcode = (code >> 6) & 0x1f;
	const u32 variant = code & 0x3;
	const VuUpperFmacSoftOperandSource source = variant == 0 ? VuUpperFmacSoftOperandSource::X :
	                                            variant == 1 ? VuUpperFmacSoftOperandSource::Y :
	                                            variant == 2 ? VuUpperFmacSoftOperandSource::Z :
	                                                           VuUpperFmacSoftOperandSource::W;

	if ((opcode & 0x3c) == 0x3c && sub_opcode == 6)
	{
		*op = {VuUpperFmacSoftKind::Mul, source, VuUpperFmacSoftDestination::Acc};
		return true;
	}
	if ((opcode & 0x3c) == 0x3c && sub_opcode == 2)
	{
		*op = {VuUpperFmacSoftKind::Madd, source, VuUpperFmacSoftDestination::Acc};
		return true;
	}
	if ((opcode & 0x3c) == 0x08)
	{
		*op = {VuUpperFmacSoftKind::Madd, source, VuUpperFmacSoftDestination::Fd};
		return true;
	}
	return false;
}



struct mVUUpperSoftRegisterDotFusion
{
	static constexpr int MAX_LENGTH = 4;
	std::array<VuUpperFmacSoftDescriptor, MAX_LENGTH> ops = {};
	std::array<u32, MAX_LENGTH> codes = {};
	int length = 0;
};

static bool mVUupperSoftIsBroadcastOp(VuUpperFmacSoftDescriptor op, VuUpperFmacSoftKind kind,
	VuUpperFmacSoftDestination destination)
{
	return op.IsKind(kind) && op.destination == destination && op.UsesBroadcastOperand();
}

static bool mVUfindUpperSoftRegisterDotFusion(microVU& mVU, u32 first_pc,
	VuUpperFmacSoftDescriptor first_op, mVUUpperSoftRegisterDotFusion* fusion)
{
	if (!mVUupperSoftIsBroadcastOp(first_op, VuUpperFmacSoftKind::Mul, VuUpperFmacSoftDestination::Acc) ||
		mVUupperSoftNeedsTruncateMxcsr(mVU))
	{
		return false;
	}

	for (int index = 0; index < mVUUpperSoftRegisterDotFusion::MAX_LENGTH; index++)
	{
		const u32 pc = first_pc + index * 2;
		if (pc >= mVU.progSize)
			return false;
		fusion->codes[index] = reinterpret_cast<const u32*>(mVU.regs().Micro)[pc];
		if (!mVUdecodeBroadcastDotProductOp(fusion->codes[index], &fusion->ops[index]) ||
			((fusion->codes[index] >> 21) & 0xf) != 0xf ||
			(index == 0 && fusion->ops[index] != first_op))
		{
			return false;
		}
		if (index > 0 && mVUupperSoftIsBroadcastOp(
							 fusion->ops[index], VuUpperFmacSoftKind::Madd, VuUpperFmacSoftDestination::Fd))
		{
			if (index < 2)
				return false;
			fusion->length = index + 1;
			break;
		}
		if (index > 0 && !mVUupperSoftIsBroadcastOp(
							 fusion->ops[index], VuUpperFmacSoftKind::Madd, VuUpperFmacSoftDestination::Acc))
		{
			return false;
		}
	}
	if (fusion->length == 0)
		return false;

	for (int index = 0; index < fusion->length; index++)
	{
		const microOp& info = mVUir.info[(first_pc + index * 2) / 2];
		if (info.swapOps || info.backupVF || info.isEOB || info.isBdelay || info.doXGKICK ||
			info.doDivFlag || info.lOp.readFlags || info.lOp.branch || info.uOp.eBit ||
			info.uOp.mBit || info.uOp.tBit || info.uOp.dBit)
		{
			return false;
		}

		const int lower_write = info.lOp.VF_write.reg;
		for (int later = index + 1; later < fusion->length; later++)
		{
			const int later_fs = (fusion->codes[later] >> 11) & 0x1f;
			const int later_ft = (fusion->codes[later] >> 16) & 0x1f;
			const bool later_writes_fd = mVUupperSoftIsBroadcastOp(
				fusion->ops[later], VuUpperFmacSoftKind::Madd, VuUpperFmacSoftDestination::Fd);
			const int later_fd = later_writes_fd ? ((fusion->codes[later] >> 6) & 0x1f) : 0;
			if (lower_write != 0 &&
				(lower_write == later_fs || lower_write == later_ft || lower_write == later_fd))
			{
				return false;
			}
			if (later_fd != 0)
			{
				for (const microVFreg& lower_read : info.lOp.VF_read)
				{
					if (lower_read.reg == later_fd)
						return false;
				}
			}
		}
	}
	return true;
}

static bool mVUtryStartUpperSoftRegisterDotFusion(microVU& mVU, VuUpperFmacSoftDescriptor first_op)
{
	const u32 first_pc = iPC;
	const u32 first_code = mVU.code;
	mVUUpperSoftRegisterDotFusion fusion;
	if (!mVUfindUpperSoftRegisterDotFusion(mVU, first_pc, first_op, &fusion))
		return false;
	mVUemitSoftProfileCount(fusion.length >= 4 ? AVX512Profile::VuDotFusion4 : AVX512Profile::VuDotFusion3);

	for (int index = 0; index < fusion.length; index++)
	{
		iPC = first_pc + index * 2;
		mVU.code = fusion.codes[index];
		mVUemitUpperSoftExact(mVU, fusion.ops[index]);
	}
	iPC = first_pc;
	mVU.code = first_code;
	return true;
}

static bool mVUisUpperSoftRegisterDotFusionContinuation(microVU& mVU, VuUpperFmacSoftDescriptor op)
{
	const u32 instructions_since_block_start =
		((iPC - mVUstartPC) & mVU.progMemMask) / 2;
	for (int stage = 1; stage < mVUUpperSoftRegisterDotFusion::MAX_LENGTH; stage++)
	{
		if (instructions_since_block_start < static_cast<u32>(stage))
			break;

		const u32 first_pc = (iPC - stage * 2) & mVU.progMemMask;
		VuUpperFmacSoftDescriptor first_op;
		if (!mVUdecodeBroadcastDotProductOp(
				reinterpret_cast<const u32*>(mVU.regs().Micro)[first_pc], &first_op))
		{
			continue;
		}

		mVUUpperSoftRegisterDotFusion fusion;
		if (mVUfindUpperSoftRegisterDotFusion(mVU, first_pc, first_op, &fusion) &&
			stage < fusion.length && fusion.codes[stage] == mVU.code && fusion.ops[stage] == op)
		{
			return true;
		}
	}
	return false;
}
