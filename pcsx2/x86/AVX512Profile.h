// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

// Opt-in hot-spot profile for deciding which AVX-512 work is worth doing.
// Enabled only when the environment variable PCSX2_AVX512_PROFILE names an
// output directory. When disabled, no instruction is added to generated code.
// Counts are per generated block: compile-time allocator events weighted by
// runtime execution count. They are host code events, not PS2 cycles.
namespace AVX512Profile
{
	enum SoftCounter : u32
	{
		VuAddSubStacklessDone, // common packed/scalar path finished without fallback
		VuAddSubStacklessFallback, // common path rejected input or result
		VuAddSubFlagPath, // flag-producing (or MXCSR-switching) path entered directly
		VuAddSubRepair, // per-lane repair helper called
		VuMul,
		VuMadd,
		VuAddSubMxcsrPath, // MXCSR switching required (rounding mode is not chop); subset of FlagPath
		VuMulStacklessDone,
		VuMulFastDone,
		VuMulBoothCall,
		VuMulExactVectorCall,
		VuMaddStacklessDone,
		VuMaddCompactDone,
		VuMaddRegisterDone,
		VuMaddExactVectorCall,
		VuMaddPackedCall,
		VuMaddLaneCall,
		VuMulFailInput,
		VuMulFailResult,
		VuMulFailCorrected,
		VuMulFailTable,
		VuMaddFailAccOverflow,
		VuMaddFailInput,
		VuMaddFailProduct,
		VuMaddFailCorrected,
		VuMaddFailAccInput,
		VuMaddFailResult,
		VuProgramRuns0, // microVU dispatcher entries (program starts and resumes)
		VuProgramRuns1,
		EeCodeCheckRuns, // block entries that ran a guest-code content check (manual protect / Full TLB RAM)
		EeCodeCheckWords, // guest words compared by those checks
		EeCodeCheckVectorWords, // subset of EeCodeCheckWords compared 32 bytes at a time (AVX2)
		EeCodeCheckArenaFull, // compile time: AVX2 check fell back to scalar because the constant arena was full
		SpuAdpcmCacheHits, // ADPCM blocks served from the decoded cache
		SpuAdpcmDecodesFilter0, // ADPCM blocks decoded with filter id 0 (no prediction)
		SpuAdpcmDecodesOther, // ADPCM blocks decoded with filter ids 1-15
		// Lanes of MULs that failed the fast input check, by the other input's exponent when one
		// input has E=255. Keep these seven contiguous and in this order (indexed from the JIT).
		VuMulBigPartnerZero, // other input E=0 (zero or denormal)
		VuMulBigPartnerBelowHalf, // other input E=1..125
		VuMulBigPartnerHalf, // other input E=126 ([0.5, 1))
		VuMulBigPartnerOne, // other input E=127 ([1, 2))
		VuMulBigPartnerTwoUp, // other input E=128..254
		VuMulBigBoth, // both inputs E=255
		VuMulBigNone, // active lane without E=255 (another lane failed)
		// Lanes of MADD/MSUB register-path product failures. Keep contiguous and in this order.
		VuMaddProductBigAccFar, // an input has E=255; product exponent exceeds ACC's by more than 24
		VuMaddProductBigAccNear, // an input has E=255; ACC within 24 exponent steps of the product
		VuMaddProductOverflow, // no E=255 input; Ea+Eb-127 >= 255
		VuMaddProductUnderflow, // no E=255 input; Ea+Eb-127 < 1
		VuMaddProductOther, // no E=255 input; 1 <= Ea+Eb-127 <= 253
		VuMaddProductSum254, // no E=255 input; Ea+Eb-127 == 254 (E=255 after a mantissa carry)
		VuMaddProductZeroInput, // an input has E=0
		VuMaddProductHostTiny, // (in Other) host product below the hidden bit
		VuMaddProductHostHuge, // (in Other) host product above max_safe
		// softMaddPacked (scalar MADD/MSUB helper) failure reasons.
		VuMaddPackedFailAccOverflow,
		VuMaddPackedFailInput, // an active input has E=0 or E=255
		VuMaddPackedFailProduct,
		VuMaddPackedFailCorrected,
		VuMaddPackedFailExponentDifference,
		VuMaddPackedFailResult,
		// Active lanes of softMaddPacked input failures; keep contiguous in this order.
		VuMaddPackedInSourceZero,
		VuMaddPackedInSourceBig,
		VuMaddPackedInOperandZero,
		VuMaddPackedInOperandBig,
		VuMaddPackedInAccZero,
		VuMaddPackedInAccBig,
		// Register dot-product chains (MULA bc + MADDA bc ... + MADD bc) emitted back to back, by length.
		VuDotFusion3,
		VuDotFusion4,
		// MUL table-path product failures, same buckets and order as VuMaddProductBigAccFar..HostHuge.
		VuMulTableBigAccFar,
		VuMulTableBigAccNear,
		VuMulTableOverflow,
		VuMulTableUnderflow,
		VuMulTableOther,
		VuMulTableSum254,
		VuMulTableZeroInput,
		VuMulTableHostTiny,
		VuMulTableHostHuge,
		VuSrtRcpCacheHit, // soft-float lower: SRT reciprocal kernel cache
		VuSrtRcpCacheMiss,
		VuDivCacheHit, // soft-float lower: DIV/RSQRT kernel cache
		VuDivCacheMiss,
		EeDivCacheHit, // EE soft-float DIV/SQRT result caches (DIV includes RSQRT's inner divide)
		EeDivCacheMiss,
		EeSqrtCacheHit,
		EeSqrtCacheMiss,
		// MADD register path E=255 retry outcomes (k-mask form), and single-lane MADDA/MSUBA.
		VuMaddRetryDone,
		VuMaddRetryNotBig,
		VuMaddRetryBooth,
		VuMaddRetryProduct,
		VuMaddRetryAccBig,
		VuMaddRetryAccSmall,
		VuMaddRetryResult,
		VuMaddScalarAcc,
		// microVU compile activity, counted from C++ (not generated code)
		Vu1CompileBlock,
		Vu1CompileBytes, // main + cold region bytes emitted by mVUcompile
		Vu1CreateProg,
		Vu1CacheReset,
		Vu1CacheResetCold, // subset of Vu1CacheReset where the cold region filled first
		Vu1ResetMainKB, // main-region KB in use at each reset (sum)
		// MADD register path entries whose written lanes include an overflowed ACC lane
		VuMaddAccOvfAllLanes, // every written lane overflowed
		VuMaddAccOvfMixed, // some written lanes overflowed
		VuMaddAccOvfFlags, // either, and the instruction needs MAC/status results
		VuMaddRetryAccOverflow, // a register-path failure with overflowed ACC lanes, sent to the exact kernel
		VuMaddAccOvfProductOvfLane, // with overflowed ACC lanes: product range failed in such a lane
		VuMaddAccOvfProductOtherLane, // ... failed in an ordinary lane
		VuMaddAccOvfBooth, // ... the Booth path was taken
		// E=255 retry entries by source (k-mask MADD register path)
		VuMaddRetryFromSS, // single-lane MADDs sent straight to the retry
		VuMaddRetryFromProduct, // product range check
		VuMaddRetryFromAccInput, // ACC E=255
		VuMaddRetryFromCorrected, // Booth-corrected product range check
		VuMaddRetrySSPlain, // single-lane retries with no E=255 input or ACC (no scaling needed)
		Vu1SearchMiss, // quick-reference miss that walked the program list
		Vu1SearchCompared, // programs compared during those walks
		// Why the stackless MADD attempt fell through to the compact/register tier
		VuMaddSlFailAccOverflow,
		VuMaddSlFailInput,
		VuMaddSlFailProduct,
		VuMaddSlFailBoothProduct,
		VuMaddSlFailAccInput,
		VuMaddSlFailDifference,
		VuMaddSlFailResult,
		SoftCounterCount
	};

	struct EEBlock
	{
		u32 startpc;
		u32 counter; // index of the runtime execution counter
		u64 reloads, writebacks, evictions, temporaries, high_temporaries, helper_spills;
	};

	struct VUBlock
	{
		u32 vu;
		u32 startpc;
		u32 counter;
		u32 vf_loads; // VF/ACC memory loads emitted by the microVU allocator
		u32 vf_writebacks; // VF/ACC memory stores emitted by the microVU allocator
		u32 vf_high_loads; // VF/ACC reloads served from an XMM16-31 copy instead
		// Why the remaining loads still came from memory (subsets of vf_loads):
		u32 vf_first_loads; // VF not touched earlier in the block
		u32 vf_flushed_reloads; // touched earlier, but copies were invalidated since (flush/call)
		u32 vf_lost_reloads; // full reload, copy missing (replaced, dropped or never stashed)
		u32 vf_partial_reloads; // single-lane reload, not served from copies
		u32 vf_copy_replaced; // stash that overwrote another valid copy (all 16 in use)
		u32 vf_copy_refused; // stash skipped because a modified register of the same VF exists
		u32 vf_home_loads; // subset of vf_high_loads served from a block-spanning VF home register
		u32 vf_home_refills; // home registers reloaded from memory after a helper call
		u32 vf_home_spills; // lazy homes: home registers stored to memory (program end, before calls)
		u32 vf_home_only_writebacks; // lazy homes: write-backs that updated only the home register
		// Per VF/ACC (index 32) load requests that reached the allocator's load path, and those
		// of them that still read memory. Used to pick which VFs get home registers.
		u32 vf_requests_by_reg[33];
		u32 vf_memory_loads_by_reg[33];
	};

	bool Enabled();

	// Returns nullptr when profiling is disabled or the counter pool is full.
	EEBlock* NewEEBlock(u32 startpc);
	VUBlock* NewVUBlock(u32 vu, u32 startpc);

	// Records one compiled occurrence of an opcode in the block owning `counter`.
	// unit is 'E' (EE), '0' (VU0 micro) or '1' (VU1). Written to ops.csv.
	void CountOp(u32 counter, char unit, const char* name);

	// Runtime counters live in a static pool so generated code can address
	// them RIP-relative like other emulator globals.
	u64* Counter(u32 index);
	u64* SoftCounterPtr(SoftCounter counter);

	// Writes ee_blocks.csv, vu_blocks.csv, vu_vf.csv, softfloat.csv and ops.csv, then resets.
	void Dump();
} // namespace AVX512Profile
