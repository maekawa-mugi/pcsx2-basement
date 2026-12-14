// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "common/emitter/internal.h"
#include "common/VectorIntrin.h"

#include <cstdlib>
#include <type_traits>

namespace x86Emitter
{
	__emitinline static u8 getSSE(SIMDInstructionInfo::Prefix prefix)
	{
		switch (prefix) {
			case SIMDInstructionInfo::Prefix::P66: return 0x66;
			case SIMDInstructionInfo::Prefix::PF3: return 0xf3;
			case SIMDInstructionInfo::Prefix::PF2: return 0xf2;
			case SIMDInstructionInfo::Prefix::None:
			default:
				pxAssert(0);
				return 0;
		}
	}

	__emitinline static u16 getSSE(SIMDInstructionInfo::Map map)
	{
		switch (map) {
			case SIMDInstructionInfo::Map::M0F38: return 0x380f;
			case SIMDInstructionInfo::Map::M0F3A: return 0x3a0f;
			case SIMDInstructionInfo::Map::M0F:
			default:
				pxAssert(0);
				return 0;
		}
	}

	__emitinline static SIMDInstructionInfo getMov(SIMDInstructionInfo::Type type)
	{
		switch (type) {
			case SIMDInstructionInfo::Type::Integer:
				return SIMDInstructionInfo(0x6f).p66().mov();
			case SIMDInstructionInfo::Type::Double:
				return SIMDInstructionInfo(0x28).p66().mov();
			default:
			case SIMDInstructionInfo::Type::Float:
				return SIMDInstructionInfo(0x28).mov();
		}
	}

	template <typename T1, typename T2>
	__emitinline static void xOpWrite0F(SIMDInstructionInfo info, T1 dst, const T2& src, int extraRIPOffset)
	{
		if (info.prefix != SIMDInstructionInfo::Prefix::None)
			xWrite8(getSSE(info.prefix));
		pxAssert(!info.w_bit); // Only used by AVX
		EmitRex(info, dst, src);
		if (info.map == SIMDInstructionInfo::Map::M0F)
		{
			xWrite16(0x0F | (info.opcode << 8));
		}
		else
		{
			xWrite16(getSSE(info.map));
			xWrite8(info.opcode);
		}
		EmitSibMagic(dst, src, extraRIPOffset);
	}

	// AVX copy fusion. Callers (microVU's register allocator above all) write "movaps d, s; op d, d, x"
	// because their ops are two-operand. VEX can do "op d, s, x" directly, so when a full-register copy is
	// the instruction emitted immediately before such an op, the copy is taken back and its source becomes the
	// op's first source. The copy is only forgotten (never moved), so nothing between the two can observe
	// either register, and it is dropped whenever something may have taken the current code address as a
	// jump target (see xInvalidateSimdCopyTracking). Needs proper testing; PCSX2_NO_COPY_FUSION=1 disables it.
	namespace
	{
		struct SimdCopyTrack
		{
			u8* start;
			u8* end; // x86Ptr right after the copy; nullptr when nothing is trackable
			int dst;
			int src;
		};
		thread_local SimdCopyTrack s_simd_copy = {};

		bool CopyFusionEnabled()
		{
			static const bool enabled = [] {
				const char* v = std::getenv("PCSX2_NO_COPY_FUSION");
				return !(v && v[0] == '1');
			}();
			return enabled;
		}
	} // namespace

	void xInvalidateSimdCopyTracking()
	{
		s_simd_copy.end = nullptr;
	}

	// movaps/movapd (0F 28 load form, 0F 29 store form) and movdqa/movdqu (0F 6F, 0F 7F) between two registers
	// copy all 128 bits. Everything else flagged as a move (movd, movq, movss, pshufd, ...) does not.
	__emitinline static bool IsFullCopyOpcode(const SIMDInstructionInfo& info, bool& load_form)
	{
		if (info.map != SIMDInstructionInfo::Map::M0F || info.w_bit || info.src_w || info.dst_w)
			return false;
		switch (info.opcode)
		{
			case 0x28:
				load_form = true;
				return info.prefix == SIMDInstructionInfo::Prefix::None || info.prefix == SIMDInstructionInfo::Prefix::P66;
			case 0x29:
				load_form = false;
				return info.prefix == SIMDInstructionInfo::Prefix::None || info.prefix == SIMDInstructionInfo::Prefix::P66;
			case 0x6f:
				load_form = true;
				return info.prefix == SIMDInstructionInfo::Prefix::P66 || info.prefix == SIMDInstructionInfo::Prefix::PF3;
			case 0x7f:
				load_form = false;
				return info.prefix == SIMDInstructionInfo::Prefix::P66 || info.prefix == SIMDInstructionInfo::Prefix::PF3;
			default:
				return false;
		}
	}

	// Register-source forms that write every bit of dst from src2 alone (pshufd/pshufhw/pshuflw).
	__emitinline static bool IsFullWriteUnaryOpcode(const SIMDInstructionInfo& info)
	{
		return info.map == SIMDInstructionInfo::Map::M0F && info.opcode == 0x70 && !info.w_bit && !info.src_w && !info.dst_w;
	}

	template <typename S2>
	__emitinline static void EmitSimdOp(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, const S2& src2, int extraRIPOffset)
	{
		if (x86Emitter::use_avx)
		{
			u8 vvvv = info.is_mov ? 0 : src1.GetId();
			u8* const op_start = x86Ptr;
			bool is_copy = false;
			int copy_dst = 0, copy_src = 0;

			if constexpr (std::is_base_of_v<xRegisterBase, S2>)
			{
				if (info.is_mov)
				{
					bool load_form = true;
					if (dst.IsSIMD() && src2.IsSIMD() && dst.GetOperandSize() == 16 && src2.GetOperandSize() == 16 &&
						dst.GetId() < 16 && src2.GetId() < 16 && dst.GetId() != src2.GetId() &&
						IsFullCopyOpcode(info, load_form))
					{
						is_copy = true;
						copy_dst = load_form ? dst.GetId() : src2.GetId();
						copy_src = load_form ? src2.GetId() : dst.GetId();
					}
				}
			}

			if constexpr (std::is_base_of_v<xRegisterBase, S2>)
			{
				// "movaps d, s; unary d, d" (pshufd d, d, imm ...) reads only its source and overwrites all of d.
				if (info.is_mov && s_simd_copy.end && s_simd_copy.end == op_start && src2.IsSIMD() &&
					src2.GetOperandSize() == 16 && dst.IsSIMD() && dst.GetOperandSize() == 16 &&
					dst.GetId() == src2.GetId() && s_simd_copy.dst == dst.GetId() && IsFullWriteUnaryOpcode(info) &&
					CopyFusionEnabled())
				{
					const xRegisterSSE real_src(s_simd_copy.src);
					x86Ptr = s_simd_copy.start;
					s_simd_copy.end = nullptr;
					EmitVEX(info, dst, 0, real_src, extraRIPOffset);
					return;
				}
			}

			if (!info.is_mov && s_simd_copy.end && s_simd_copy.end == op_start &&
				dst.IsSIMD() && dst.GetOperandSize() == 16 && src1.GetId() == dst.GetId() &&
				s_simd_copy.dst == dst.GetId() && CopyFusionEnabled())
			{
				bool src2_is_dst = false;
				if constexpr (std::is_base_of_v<xRegisterBase, S2>)
					src2_is_dst = src2.IsSIMD() && src2.GetId() == dst.GetId();
				if (!src2_is_dst)
				{
					x86Ptr = s_simd_copy.start;
					vvvv = static_cast<u8>(s_simd_copy.src);
					s_simd_copy.end = nullptr;
					EmitVEX(info, dst, vvvv, src2, extraRIPOffset);
					return;
				}
			}

			// Commutative op whose operands arrived swapped (EmitSIMDImpl puts a low register first to save a VEX
			// byte): "movaps d, s; op d, x, d" -> "op d, x, s".
			if constexpr (std::is_base_of_v<xRegisterBase, S2>)
			{
				if (!info.is_mov && info.is_commutative && s_simd_copy.end && s_simd_copy.end == op_start &&
					dst.IsSIMD() && dst.GetOperandSize() == 16 && src2.IsSIMD() && src2.GetOperandSize() == 16 &&
					src2.GetId() == dst.GetId() && src1.GetId() != dst.GetId() && s_simd_copy.dst == dst.GetId() &&
					CopyFusionEnabled())
				{
					const xRegisterSSE real_src(s_simd_copy.src);
					x86Ptr = s_simd_copy.start;
					s_simd_copy.end = nullptr;
					EmitVEX(info, dst, vvvv, real_src, extraRIPOffset);
					return;
				}
			}

			EmitVEX(info, dst, vvvv, src2, extraRIPOffset);
			if (is_copy)
				s_simd_copy = {op_start, x86Ptr, copy_dst, copy_src};
		}
		else
		{
			if (dst.GetId() != src1.GetId())
			{
				pxAssert(!info.is_mov);
				// Generate a mov to copy from src1 to dst
				xOpWrite0F(getMov(info.type), dst, src1, 0);
			}
			xOpWrite0F(info, dst, src2, extraRIPOffset);
		}
	}

	void EmitSIMDImpl(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, int extraRipOffset)
	{
		pxAssert(!info.is_mov);
		if (x86Emitter::use_avx)
		{
			// "movaps d, s; vpsrad d, d, imm" -> "vpsrad d, s, imm" (see EmitSimdOp).
			if (s_simd_copy.end && s_simd_copy.end == x86Ptr && dst.IsSIMD() && dst.GetOperandSize() == 16 &&
				src1.IsSIMD() && src1.GetOperandSize() == 16 && dst.GetId() == src1.GetId() &&
				s_simd_copy.dst == dst.GetId() && CopyFusionEnabled())
			{
				const xRegisterSSE real_src(s_simd_copy.src);
				x86Ptr = s_simd_copy.start;
				s_simd_copy.end = nullptr;
				EmitVEX(info, info.ext, dst.GetId(), real_src, extraRipOffset);
				return;
			}
			EmitVEX(info, info.ext, dst.GetId(), src1, extraRipOffset);
		}
		else
		{
			if (dst.GetId() != src1.GetId())
			{
				// Generate a mov to copy from src1 to dst
				xOpWrite0F(getMov(info.type), dst, src1, 0);
			}
			xOpWrite0F(info, info.ext, dst, extraRipOffset);
		}
	}
	void EmitSIMDImpl(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, const xRegisterBase& src2, int extraRipOffset)
	{
		pxAssert(!info.is_mov || dst.GetId() == src1.GetId());
		const xRegisterBase* ps1 = &src1;
		const xRegisterBase* ps2 = &src2;
		if (x86Emitter::use_avx)
		{
			if (info.is_commutative && info.map == SIMDInstructionInfo::Map::M0F && src2.IsExtended() && !src1.IsExtended())
			{
				// We can use a C5 op instead of a C4 op if we swap the inputs
				std::swap(ps1, ps2);
			}
		}
		else if (dst.GetId() != src1.GetId() && dst.GetId() == src2.GetId())
		{
			if (info.is_commutative)
				std::swap(ps1, ps2);
			else
				pxAssertRel(0, "SSE4 auto mov would destroy the second source!");
		}
		EmitSimdOp(info, dst, *ps1, *ps2, extraRipOffset);
	}
	void EmitSIMDImpl(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, const xIndirectVoid& src2, int extraRipOffset)
	{
		pxAssert(!info.is_mov || dst.GetId() == src1.GetId());
		if (!x86Emitter::use_avx && info.is_commutative && dst.GetId() != src1.GetId())
		{
			// Do load, op instead of mov, op+load
			// No processors differentiate between loads, so always use movaps
			EmitSimdOp(getMov(SIMDInstructionInfo::Type::Float), dst, dst, src2, 0);
			EmitSimdOp(info, dst, dst, src1, extraRipOffset);
		}
		else
		{
			EmitSimdOp(info, dst, src1, src2, extraRipOffset);
		}
	}
	void EmitSIMD(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, const xRegisterBase& src2, const xRegisterBase& src3)
	{
		pxAssert(!info.is_mov);
		pxAssertMsg(!info.is_commutative, "I don't think any blend instructions are commutative...");
		if (x86Emitter::use_avx)
		{
			// The mask register is read after the copy, so it must not be the register the copy wrote.
			if (src3.GetId() == dst.GetId())
				xInvalidateSimdCopyTracking();
			EmitSimdOp(info, dst, src1, src2, 1);
			xWrite8(src3.GetId() << 4);
		}
		else
		{
			pxAssertRel(src3.GetId() == 0, "SSE4 requires the third source to be xmm0!");
			if (dst.GetId() != src1.GetId() && dst.GetId() == src2.GetId())
				pxAssertRel(0, "SSE4 auto mov would destroy the second source!");
			EmitSimdOp(info, dst, src1, src2, 0);
		}

	}
	void EmitSIMD(SIMDInstructionInfo info, const xRegisterBase& dst, const xRegisterBase& src1, const xIndirectVoid& src2, const xRegisterBase& src3)
	{
		pxAssert(!info.is_mov);
		pxAssertMsg(!info.is_commutative, "I don't think any blend instructions are commutative...");
		if (x86Emitter::use_avx)
		{
			// The mask register is read after the copy, so it must not be the register the copy wrote.
			if (src3.GetId() == dst.GetId())
				xInvalidateSimdCopyTracking();
			EmitSimdOp(info, dst, src1, src2, 1);
			xWrite8(src3.GetId() << 4);
		}
		else
		{
			pxAssertRel(src3.GetId() == 0, "SSE4 requires the third source to be xmm0!");
			EmitSimdOp(info, dst, src1, src2, 0);
		}
	}

	// ------------------------------------------------------------------------
	// SimdPrefix - If the lower byte of the opcode is 0x38 or 0x3a, then the opcode is
	// treated as a 16 bit value (in SSE 0x38 and 0x3a denote prefixes for extended SSE3/4
	// instructions).  Any other lower value assumes the upper value is 0 and ignored.
	// Non-zero upper bytes, when the lower byte is not the 0x38 or 0x3a prefix, will
	// generate an assertion.
	//
	__emitinline void SimdPrefix(u8 prefix, u16 opcode)
	{
		pxAssertMsg(prefix == 0, "REX prefix must be just before the opcode");

		const bool is16BitOpcode = ((opcode & 0xff) == 0x38) || ((opcode & 0xff) == 0x3a);

		// If the lower byte is not a valid prefix and the upper byte is non-zero it
		// means we made a mistake!
		if (!is16BitOpcode)
			pxAssert((opcode >> 8) == 0);

		if (prefix != 0)
		{
			if (is16BitOpcode)
				xWrite32((opcode << 16) | 0x0f00 | prefix);
			else
			{
				xWrite16(0x0f00 | prefix);
				xWrite8(opcode);
			}
		}
		else
		{
			if (is16BitOpcode)
			{
				xWrite8(0x0f);
				xWrite16(opcode);
			}
			else
				xWrite16((opcode << 8) | 0x0f);
		}
	}

	// clang-format off

	const xImplSimd_3Arg xPAND  = {SIMDInstructionInfo(0xdb).i().p66().commutative()};
	const xImplSimd_3Arg xPANDN = {SIMDInstructionInfo(0xdf).i().p66()};
	const xImplSimd_3Arg xPOR   = {SIMDInstructionInfo(0xeb).i().p66().commutative()};
	const xImplSimd_3Arg xPXOR  = {SIMDInstructionInfo(0xef).i().p66().commutative()};

	// [SSE-4.1] Performs a bitwise AND of dest against src, and sets the ZF flag
	// only if all bits in the result are 0.  PTEST also sets the CF flag according
	// to the following condition: (xmm2/m128 AND NOT xmm1) == 0;
	const xImplSimd_2Arg xPTEST = {SIMDInstructionInfo(0x17).p66().m0f38()};

	// =====================================================================================================
	// SSE Conversion Operations, as looney as they are.
	// =====================================================================================================
	// These enforce pointer strictness for Indirect forms, due to the otherwise completely confusing
	// nature of the functions.  (so if a function expects an m32, you must use (u32*) or ptr32[]).
	//

	__fi void xCVTDQ2PD(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).pf3()); }
	__fi void xCVTDQ2PD(const xRegisterSSE& to, const xIndirect64& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).pf3()); }
	__fi void xCVTDQ2PS(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b)); }
	__fi void xCVTDQ2PS(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b)); }

	__fi void xCVTPD2DQ(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).pf2()); }
	__fi void xCVTPD2DQ(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).pf2()); }
	__fi void xCVTPD2PS(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5a).p66()); }
	__fi void xCVTPD2PS(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5a).p66()); }

	__fi void xCVTPI2PD(const xRegisterSSE& to, const xIndirect64& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2a).p66()); }
	__fi void xCVTPI2PS(const xRegisterSSE& to, const xIndirect64& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2a)); }

	__fi void xCVTPS2DQ(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b).p66()); }
	__fi void xCVTPS2DQ(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b).p66()); }
	__fi void xCVTPS2PD(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5a)); }
	__fi void xCVTPS2PD(const xRegisterSSE& to, const xIndirect64& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5a)); }

	__fi void xCVTSD2SI(const xRegister32or64& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2d).dstw().pf2()); }
	__fi void xCVTSD2SI(const xRegister32or64& to, const xIndirect64& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2d).dstw().pf2()); }
	__fi void xCVTSD2SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)    { EmitSIMD(SIMDInstructionInfo(0x5a).pf2(), dst, src1, src2); }
	__fi void xCVTSD2SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect64& src2)     { EmitSIMD(SIMDInstructionInfo(0x5a).pf2(), dst, src1, src2); }
	__fi void xCVTSI2SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegister32or64& src2) { EmitSIMD(SIMDInstructionInfo(0x2a).srcw().pf3(), dst, src1, src2); }
	__fi void xCVTSI2SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect32& src2)     { EmitSIMD(SIMDInstructionInfo(0x2a).srcw().pf3(), dst, src1, src2); }
	__fi void xCVTSI2SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect64& src2)     { EmitSIMD(SIMDInstructionInfo(0x2a).srcw().pf3(), dst, src1, src2); }

	__fi void xCVTSS2SI(const xRegister32or64& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2d).dstw().pf3()); }
	__fi void xCVTSS2SI(const xRegister32or64& to, const xIndirect32& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2d).dstw().pf3()); }
	__fi void xCVTSS2SD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2) { EmitSIMD(SIMDInstructionInfo(0x5a).pf3(), dst, src1, src2); }
	__fi void xCVTSS2SD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect32& src2)  { EmitSIMD(SIMDInstructionInfo(0x5a).pf3(), dst, src1, src2); }

	__fi void xCVTTPD2DQ(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).p66()); }
	__fi void xCVTTPD2DQ(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0xe6).p66()); }
	__fi void xCVTTPS2DQ(const xRegisterSSE& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b).pf3()); }
	__fi void xCVTTPS2DQ(const xRegisterSSE& to, const xIndirect128& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x5b).pf3()); }

	__fi void xCVTTSD2SI(const xRegister32or64& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2c).dstw().pf2()); }
	__fi void xCVTTSD2SI(const xRegister32or64& to, const xIndirect64& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2c).dstw().pf2()); }
	__fi void xCVTTSS2SI(const xRegister32or64& to, const xRegisterSSE& from) { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2c).dstw().pf3()); }
	__fi void xCVTTSS2SI(const xRegister32or64& to, const xIndirect32& from)  { OpWriteSIMDMovOp(SIMDInstructionInfo(0x2c).dstw().pf3()); }


	// ------------------------------------------------------------------------

	void xImplSimd_2Arg::operator()(const xRegisterSSE& dst, const xRegisterSSE& src)  const { EmitSIMD(info, dst, dst, src); }
	void xImplSimd_2Arg::operator()(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(info, dst, dst, src); }
	void xImplSimd_2ArgImm::operator()(const xRegisterSSE& dst, const xRegisterSSE& src,  u8 imm) const { EmitSIMD(info, dst, dst, src, imm); }
	void xImplSimd_2ArgImm::operator()(const xRegisterSSE& dst, const xIndirectVoid& src, u8 imm) const { EmitSIMD(info, dst, dst, src, imm); }
	void xImplSimd_3Arg::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)  const { EmitSIMD(info, dst, src1, src2); }
	void xImplSimd_3Arg::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(info, dst, src1, src2); }
	void xImplSimd_3ArgImm::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,  u8 imm) const { EmitSIMD(info, dst, src1, src2, imm); }
	void xImplSimd_3ArgImm::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2, u8 imm) const { EmitSIMD(info, dst, src1, src2, imm); }
	void xImplSimd_3ArgCmp::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,  SSE2_ComparisonType imm) const { EmitSIMD(info, dst, src1, src2, imm); }
	void xImplSimd_3ArgCmp::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2, SSE2_ComparisonType imm) const { EmitSIMD(info, dst, src1, src2, imm); }
	void xImplSimd_4ArgBlend::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,  const xRegisterSSE& src3) const { EmitSIMD(x86Emitter::use_avx ? avx : sse, dst, src1, src2, src3); }
	void xImplSimd_4ArgBlend::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2, const xRegisterSSE& src3) const { EmitSIMD(x86Emitter::use_avx ? avx : sse, dst, src1, src2, src3); }

	// =====================================================================================================
	//  SIMD Arithmetic Instructions
	// =====================================================================================================

	void _SimdShiftHelper::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)  const { EmitSIMD(info, dst, src1, src2); }
	void _SimdShiftHelper::operator()(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(info, dst, src1, src2); }


	void _SimdShiftHelper::operator()(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(infoImm, dst, src, imm8); }

	void xImplSimd_Shift::DQ(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8) const
	{
		SIMDInstructionInfo info = Q.infoImm;
		info.ext += 1;
		EmitSIMD(info, dst, src, imm8);
	}


	const xImplSimd_ShiftWithoutQ xPSRA =
	{
		{SIMDInstructionInfo(0xe1).p66().i(), SIMDInstructionInfo(0x71, 4).p66().i()}, // W
		{SIMDInstructionInfo(0xe2).p66().i(), SIMDInstructionInfo(0x72, 4).p66().i()}, // D
	};

	const xImplSimd_Shift xPSRL =
	{
		{SIMDInstructionInfo(0xd1).p66().i(), SIMDInstructionInfo(0x71, 2).p66().i()}, // W
		{SIMDInstructionInfo(0xd2).p66().i(), SIMDInstructionInfo(0x72, 2).p66().i()}, // D
		{SIMDInstructionInfo(0xd3).p66().i(), SIMDInstructionInfo(0x73, 2).p66().i()}, // Q
	};

	const xImplSimd_Shift xPSLL =
	{
		{SIMDInstructionInfo(0xf1).p66().i(), SIMDInstructionInfo(0x71, 6).p66().i()}, // W
		{SIMDInstructionInfo(0xf2).p66().i(), SIMDInstructionInfo(0x72, 6).p66().i()}, // D
		{SIMDInstructionInfo(0xf3).p66().i(), SIMDInstructionInfo(0x73, 6).p66().i()}, // Q
	};

	// vl: 0 = 128-bit, 1 = 256-bit, 2 = 512-bit (using the same register IDs).
	// evex_b on these register forms selects static rounding: vl then holds the rounding mode.
	static void EmitEVEX128(SIMDInstructionInfo info, const xRegisterSSE& dst, const xRegisterSSE& src1,
		const xRegisterSSE& src2, const xRegisterK& mask, bool zeroing, u8 vl = 0, bool evex_b = false)
	{
		pxAssert(dst.GetOperandSize() == 16 && src1.GetOperandSize() == 16 && src2.GetOperandSize() == 16);
		pxAssert(dst.GetId() >= 0 && dst.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(src1.GetId() >= 0 && src1.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(src2.GetId() >= 0 && src2.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(mask.GetId() < 8);
		pxAssert(!zeroing || mask.GetId() != 0);

		const u8 p0 =
			((~dst.GetId() & 0x08) << 4) |
			((~src2.GetId() & 0x10) << 2) |
			((~src2.GetId() & 0x08) << 2) |
			(~dst.GetId() & 0x10) |
			static_cast<u8>(info.map);
		const u8 p1 =
			(info.w_bit ? 0x80 : 0) |
			((~src1.GetId() & 0x0f) << 3) |
			0x04 |
			static_cast<u8>(info.prefix);
		const u8 p2 =
			(zeroing ? 0x80 : 0) |
			(vl << 5) |
			(evex_b ? 0x10 : 0) |
			((~src1.GetId() & 0x10) >> 1) |
			mask.GetId();

		xWrite8(0x62);
		xWrite8(p0);
		xWrite8(p1);
		xWrite8(p2);
		xWrite8(info.opcode);
		xWrite8(0xc0 | ((dst.GetId() & 7) << 3) | (src2.GetId() & 7));
	}

	static void EmitEVEXMaskDest128(SIMDInstructionInfo info, const xRegisterK& dst,
		const xRegisterSSE& src1, const xRegisterSSE& src2, const xRegisterK& writemask = k0)
	{
		pxAssert(src1.GetOperandSize() == 16 && src2.GetOperandSize() == 16);
		pxAssert(src1.GetId() >= 0 && src1.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(src2.GetId() >= 0 && src2.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(dst.GetId() < 8);

		const u8 p0 =
			0x90 |
			((~src2.GetId() & 0x10) << 2) |
			((~src2.GetId() & 0x08) << 2) |
			static_cast<u8>(info.map);
		const u8 p1 =
			(info.w_bit ? 0x80 : 0) |
			((~src1.GetId() & 0x0f) << 3) |
			0x04 |
			static_cast<u8>(info.prefix);
		pxAssert(writemask.GetId() < 8);
		const u8 p2 = ((~src1.GetId() & 0x10) >> 1) | writemask.GetId();

		xWrite8(0x62);
		xWrite8(p0);
		xWrite8(p1);
		xWrite8(p2);
		xWrite8(info.opcode);
		xWrite8(0xc0 | (dst.GetId() << 3) | (src2.GetId() & 7));
	}

	static void EmitEVEXUnaryMaskDest128(SIMDInstructionInfo info, const xRegisterK& dst,
		const xRegisterSSE& src, const xRegisterK& writemask)
	{
		pxAssert(src.GetOperandSize() == 16);
		pxAssert(src.GetId() >= 0 && src.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(dst.GetId() < 8 && writemask.GetId() < 8);

		const u8 p0 =
			0x90 |
			((~src.GetId() & 0x10) << 2) |
			((~src.GetId() & 0x08) << 2) |
			static_cast<u8>(info.map);
		const u8 p1 = (info.w_bit ? 0x80 : 0) | 0x7c | static_cast<u8>(info.prefix);
		const u8 p2 = 0x08 | writemask.GetId();

		xWrite8(0x62);
		xWrite8(p0);
		xWrite8(p1);
		xWrite8(p2);
		xWrite8(info.opcode);
		xWrite8(0xc0 | (dst.GetId() << 3) | (src.GetId() & 7));
	}

	// Widening / narrowing moves. Narrowing forms have the destination in ModRM.rm.
	// "Y" forms operate on a YMM register of the same number (AVX512VL).
	void xVPMOVSXDQY(const xRegisterSSE& dst, const xRegisterSSE& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x25).p66().m0f38().i(), dst, xmm0, src, k0, false, 1);
	}

	// 8 words (xmm) -> 8 signed dwords (ymm).
	void xVPMOVSXWDY(const xRegisterSSE& dst, const xRegisterSSE& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x23).p66().m0f38().i(), dst, xmm0, src, k0, false, 1);
	}

	void xVPMULLDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0x40).p66().m0f38().i(), dst, src1, src2, k0, false, 1);
	}

	// ymm dword shuffle by immediate / dword subtract (EVEX.256).
	void xVPSHUFDY(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEX128(SIMDInstructionInfo(0x70).p66().i(), dst, xmm0, src, k0, false, 1);
		xWrite8(imm8);
	}

	void xVPSUBDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xfa).p66().i(), dst, src1, src2, k0, false, 1);
	}

	// ymm qword permute by immediate (VPERMQ).
	void xVPERMQY(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEX128(SIMDInstructionInfo(0x00).p66().m0f3a().i().w(), dst, xmm0, src, k0, false, 1);
		xWrite8(imm8);
	}

	// dst (xmm) = 128-bit lane `lane` (0/1) of src (ymm), VEXTRACTI32X4.
	void xVEXTRACTI128Y(const xRegisterSSE& dst, const xRegisterSSE& src, u8 lane)
	{
		EmitEVEX128(SIMDInstructionInfo(0x39).p66().m0f3a().i(), src, xmm0, dst, k0, false, 1);
		xWrite8(lane);
	}

	// AVX2 (VEX.256) forms of the halfword-multiply core for hosts without AVX-512. xmm0-15 only.
	static void EmitRawVEX256(u8 map, u8 opcode, bool w, int reg, int vvvv, int rm)
	{
		pxAssert(reg < 16 && vvvv < 16 && rm < 16);
		xWrite8(0xC4);
		xWrite8(static_cast<u8>(((~reg & 8) << 4) | 0x40 | ((~rm & 8) << 2) | map));
		xWrite8(static_cast<u8>((w ? 0x80 : 0) | ((~vvvv & 0xf) << 3) | 0x04 | 0x01)); // L=1, pp=66
		xWrite8(opcode);
		xWrite8(static_cast<u8>(0xc0 | ((reg & 7) << 3) | (rm & 7)));
	}

	// VPMOVSXWD ymm, xmm
	void xVexPMOVSXWDY(const xRegisterSSE& dst, const xRegisterSSE& src)
	{
		EmitRawVEX256(2, 0x23, false, dst.GetId(), 0, src.GetId());
	}

	// VPMULLD ymm, ymm, ymm
	void xVexPMULLDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitRawVEX256(2, 0x40, false, dst.GetId(), src1.GetId(), src2.GetId());
	}

	// VPERMQ ymm, ymm, imm8
	void xVexPERMQY(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitRawVEX256(3, 0x00, true, dst.GetId(), 0, src.GetId());
		xWrite8(imm8);
	}

	// VEXTRACTI128 xmm, ymm, imm8
	void xVexEXTRACTI128Y(const xRegisterSSE& dst, const xRegisterSSE& src, u8 lane)
	{
		EmitRawVEX256(3, 0x39, false, src.GetId(), 0, dst.GetId());
		xWrite8(lane);
	}

	// VINSERTI128 ymm, ymm, xmm, imm8: dst = src1 with the 128-bit lane `lane` replaced by src2.
	void xVexINSERTI128Y(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 lane)
	{
		EmitRawVEX256(3, 0x38, false, dst.GetId(), src1.GetId(), src2.GetId());
		xWrite8(lane);
	}

	// VMOVMSKPS r32, ymm: bit i = sign of dword lane i (VEX.256.0F 50).
	void xVexMOVMSKPSY(const xRegister32& dst, const xRegisterSSE& src)
	{
		pxAssert(src.GetId() < 16);
		xWrite8(0xC4);
		xWrite8(static_cast<u8>(((~dst.GetId() & 8) << 4) | 0x40 | ((~src.GetId() & 8) << 2) | 1)); // map 0F
		xWrite8(0x7C); // W0, vvvv = 1111, L = 1, pp = none
		xWrite8(0x50);
		xWrite8(static_cast<u8>(0xc0 | ((dst.GetId() & 7) << 3) | (src.GetId() & 7)));
	}

	// VPSHUFD ymm, ymm, imm8
	void xVexPSHUFDY(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitRawVEX256(1, 0x70, false, dst.GetId(), 0, src.GetId());
		xWrite8(imm8);
	}

	// VPSUBD / VPCMPEQD / VPXOR ymm, ymm, ymm
	void xVexPSUBDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitRawVEX256(1, 0xfa, false, dst.GetId(), src1.GetId(), src2.GetId());
	}

	void xVexPCMPEQDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitRawVEX256(1, 0x76, false, dst.GetId(), src1.GetId(), src2.GetId());
	}

	void xVexPXORY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitRawVEX256(1, 0xef, false, dst.GetId(), src1.GetId(), src2.GetId());
	}

	// VPBLENDD ymm, ymm, ymm, imm8: dword i comes from src2 when imm8 bit i is set.
	void xVexPBLENDDY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8)
	{
		EmitRawVEX256(3, 0x02, false, dst.GetId(), src1.GetId(), src2.GetId());
		xWrite8(imm8);
	}

	void xVPADDQY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xd4).p66().i().w(), dst, src1, src2, k0, false, 1);
	}

	void xVPSUBQY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xfb).p66().i().w(), dst, src1, src2, k0, false, 1);
	}

	void xVPMOVSQD(const xRegisterSSE& dst, const xRegisterSSE& src, bool src256)
	{
		EmitEVEX128(SIMDInstructionInfo(0x25).pf3().m0f38().i(), src, xmm0, dst, k0, false, src256 ? 1 : 0);
	}

	void xVPMOVWB(const xRegisterSSE& dst, const xRegisterSSE& src, bool src256)
	{
		EmitEVEX128(SIMDInstructionInfo(0x30).pf3().m0f38().i(), src, xmm0, dst, k0, false, src256 ? 1 : 0);
	}

	void xVPMOVDW(const xRegisterSSE& dst, const xRegisterSSE& src, bool src256)
	{
		EmitEVEX128(SIMDInstructionInfo(0x33).pf3().m0f38().i(), src, xmm0, dst, k0, false, src256 ? 1 : 0);
	}

	void xVPMOVQD(const xRegisterSSE& dst, const xRegisterSSE& src, bool src256)
	{
		EmitEVEX128(SIMDInstructionInfo(0x35).pf3().m0f38().i(), src, xmm0, dst, k0, false, src256 ? 1 : 0);
	}

	// dst byte i = 8-bit window of the data qword starting at bit (ctrl byte i & 63), wrapping.
	void xVPMULTISHIFTQB(const xRegisterSSE& dst, const xRegisterSSE& ctrl, const xRegisterSSE& data)
	{
		EmitEVEX128(SIMDInstructionInfo(0x83).p66().m0f38().i().w(), dst, ctrl, data, k0, false);
	}

	void xVBROADCASTSS(const xRegisterSSE& dst, const xIndirect32& src)
	{
		pxAssert(use_avx && dst.GetId() < 16);
		EmitVEX(SIMDInstructionInfo(0x18).p66().f().m0f38(), dst, 0, src);
	}

	void xVPBROADCASTD(const xRegisterSSE& dst, const xRegister32& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x7c).p66().m0f38().i(), dst, xmm0, xRegisterSSE(src.GetId()), k0, false);
	}

	void xVPBROADCASTB(const xRegisterSSE& dst, const xRegister32& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x7a).p66().m0f38().i(), dst, xmm0, xRegisterSSE(src.GetId()), k0, false);
	}

	// dst holds the byte indices on entry and the result on exit; table0 = indices 0-15, table1 = 16-31.
	void xVPERMI2B(const xRegisterSSE& dst, const xRegisterSSE& table0, const xRegisterSSE& table1)
	{
		EmitEVEX128(SIMDInstructionInfo(0x75).p66().m0f38().i(), dst, table0, table1, k0, false);
	}

	void xVPLZCNTD(const xRegisterSSE& dst, const xRegisterSSE& src)
	{
		// Unary encoding reserves EVEX.vvvv/V'.
		EmitEVEX128(SIMDInstructionInfo(0x44).p66().m0f38().i(), dst, xmm0, src, k0, false);
	}

	void xVPTERNLOGD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,
		u8 imm8, const xRegisterK& mask, bool zeroing)
	{
		EmitEVEX128(SIMDInstructionInfo(0x25).p66().m0f3a().i(), dst, src1, src2, mask, zeroing);
		xWrite8(imm8);
	}

	void xVPTERNLOGQ(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,
		u8 imm8, const xRegisterK& mask, bool zeroing)
	{
		EmitEVEX128(SIMDInstructionInfo(0x25).p66().m0f3a().i().w(), dst, src1, src2, mask, zeroing);
		xWrite8(imm8);
	}

	void xVPCMPD(const xRegisterK& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8,
		const xRegisterK& writemask)
	{
		EmitEVEXMaskDest128(SIMDInstructionInfo(0x1f).p66().m0f3a().i(), dst, src1, src2, writemask);
		xWrite8(imm8);
	}

	void xVPCMPQ(const xRegisterK& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8)
	{
		EmitEVEXMaskDest128(SIMDInstructionInfo(0x1f).p66().m0f3a().i().w(), dst, src1, src2);
		xWrite8(imm8);
	}

	void xVFPCLASSPS(const xRegisterK& dst, const xRegisterSSE& src, u8 imm8,
		const xRegisterK& writemask)
	{
		EmitEVEXUnaryMaskDest128(SIMDInstructionInfo(0x66).p66().m0f3a().f(), dst, src, writemask);
		xWrite8(imm8);
	}

	void xVPTESTMD(const xRegisterK& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,
		const xRegisterK& writemask)
	{
		// EVEX.128.66.0F38.W0 27: k[i] = (src1[i] & src2[i]) != 0
		EmitEVEXMaskDest128(SIMDInstructionInfo(0x27).p66().m0f38().i(), dst, src1, src2, writemask);
	}

	void xVPTESTNMD(const xRegisterK& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,
		const xRegisterK& writemask)
	{
		// EVEX.128.F3.0F38.W0 27: k[i] = (src1[i] & src2[i]) == 0
		EmitEVEXMaskDest128(SIMDInstructionInfo(0x27).pf3().m0f38().i(), dst, src1, src2, writemask);
	}

	void xVPMOVD2M(const xRegisterK& dst, const xRegisterSSE& src)
	{
		// AVX512DQ+VL; no writemask allowed.
		EmitEVEXUnaryMaskDest128(SIMDInstructionInfo(0x39).pf3().m0f38().i(), dst, src, k0);
	}

	void xVPBLENDMD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2,
		const xRegisterK& mask)
	{
		EmitEVEX128(SIMDInstructionInfo(0x64).p66().m0f38().i(), dst, src1, src2, mask, false);
	}

	void xVPSHUFD(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		// EVEX form so XMM16-31 can be used. Unary: EVEX.vvvv/V' reserved.
		EmitEVEX128(SIMDInstructionInfo(0x70).p66().i(), dst, xmm0, src, k0, false);
		xWrite8(imm8);
	}

	void xVINSERTPS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8)
	{
		EmitEVEX128(SIMDInstructionInfo(0x21).p66().m0f3a().f(), dst, src1, src2, k0, false);
		xWrite8(imm8);
	}

	void xVMOVD(const xRegisterSSE& dst, const xRegister32& src)
	{
		// EVEX.vvvv/V' are reserved for VMOVD. The r/m operand is a GPR.
		EmitEVEX128(SIMDInstructionInfo(0x6e).p66(), dst, xmm0, xRegisterSSE(src.GetId()), k0, false);
	}

	void xVMOVD(const xRegister32& dst, const xRegisterSSE& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x7e).p66(), src, xmm0, xRegisterSSE(dst.GetId()), k0, false);
	}

	void xVSQRTSS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0x51).pf3().f(), dst, src1, src2, k0, false);
	}

	void xKMOVD(const xRegisterK& dst, const xRegister32& src)
	{
		pxAssert(dst.GetId() < 8);
		if (src.IsExtended())
		{
			xWrite8(0xc4);
			xWrite8(0xc1);
			xWrite8(0x7b);
		}
		else
		{
			xWrite8(0xc5);
			xWrite8(0xfb);
		}
		xWrite8(0x92);
		xWrite8(0xc0 | (dst.GetId() << 3) | (src.GetId() & 7));
	}

	void xKMOVD(const xRegister32& dst, const xRegisterK& src)
	{
		pxAssert(src.GetId() < 8);
		xWrite8(0xc5);
		xWrite8(dst.IsExtended() ? 0x7b : 0xfb);
		xWrite8(0x93);
		xWrite8(0xc0 | ((dst.GetId() & 7) << 3) | src.GetId());
	}

	void xKMOVW(const xRegisterK& dst, const xRegister32& src)
	{
		pxAssert(dst.GetId() < 8);
		if (src.IsExtended())
		{
			xWrite8(0xc4);
			xWrite8(0xc1);
			xWrite8(0x78);
		}
		else
		{
			xWrite8(0xc5);
			xWrite8(0xf8);
		}
		xWrite8(0x92);
		xWrite8(0xc0 | (dst.GetId() << 3) | (src.GetId() & 7));
	}

	void xKMOVW(const xRegister32& dst, const xRegisterK& src)
	{
		pxAssert(src.GetId() < 8);
		xWrite8(0xc5);
		xWrite8(dst.IsExtended() ? 0x78 : 0xf8);
		xWrite8(0x93);
		xWrite8(0xc0 | ((dst.GetId() & 7) << 3) | src.GetId());
	}

	void xKMOVQ(const xRegisterK& dst, const xRegister64& src)
	{
		pxAssert(dst.GetId() < 8);
		xWrite8(0xc4);
		xWrite8(src.IsExtended() ? 0xc1 : 0xe1);
		xWrite8(0xfb);
		xWrite8(0x92);
		xWrite8(0xc0 | (dst.GetId() << 3) | (src.GetId() & 7));
	}

	void xKMOVQ(const xRegister64& dst, const xRegisterK& src)
	{
		pxAssert(src.GetId() < 8);
		xWrite8(0xc4);
		xWrite8(dst.IsExtended() ? 0x61 : 0xe1);
		xWrite8(0xfb);
		xWrite8(0x93);
		xWrite8(0xc0 | ((dst.GetId() & 7) << 3) | src.GetId());
	}

	static void EmitKBinaryW(u8 opcode, const xRegisterK& dst, const xRegisterK& src1,
		const xRegisterK& src2)
	{
		pxAssert(dst.GetId() < 8 && src1.GetId() < 8 && src2.GetId() < 8);
		xWrite8(0xc5);
		xWrite8(0x84 | ((~src1.GetId() & 0x0f) << 3));
		xWrite8(opcode);
		xWrite8(0xc0 | (dst.GetId() << 3) | src2.GetId());
	}

	void xKORW(const xRegisterK& dst, const xRegisterK& src1, const xRegisterK& src2)
	{
		EmitKBinaryW(0x45, dst, src1, src2);
	}

	void xKXORW(const xRegisterK& dst, const xRegisterK& src1, const xRegisterK& src2)
	{
		EmitKBinaryW(0x47, dst, src1, src2);
	}

	void xKANDW(const xRegisterK& dst, const xRegisterK& src1, const xRegisterK& src2)
	{
		EmitKBinaryW(0x41, dst, src1, src2);
	}

	void xKANDNW(const xRegisterK& dst, const xRegisterK& src1, const xRegisterK& src2)
	{
		EmitKBinaryW(0x42, dst, src1, src2);
	}

	void xKTESTW(const xRegisterK& lhs, const xRegisterK& rhs)
	{
		pxAssert(lhs.GetId() < 8 && rhs.GetId() < 8);
		xWrite8(0xc5);
		xWrite8(0xf8);
		xWrite8(0x99);
		xWrite8(0xc0 | (lhs.GetId() << 3) | rhs.GetId());
	}

	void xKORTESTW(const xRegisterK& lhs, const xRegisterK& rhs)
	{
		pxAssert(lhs.GetId() < 8 && rhs.GetId() < 8);
		xWrite8(0xc5);
		xWrite8(0xf8);
		xWrite8(0x98);
		xWrite8(0xc0 | (lhs.GetId() << 3) | rhs.GetId());
	}

	void xVPXORD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xef).p66().i(), dst, src1, src2, k0, false);
	}

	void xVPADDD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xfe).p66().i(), dst, src1, src2, k0, false);
	}

	void xVPSLLVDZ(const xRegisterSSE& dst, const xRegisterSSE& src, const xRegisterSSE& counts)
	{
		EmitEVEX128(SIMDInstructionInfo(0x47).p66().m0f38().i(), dst, src, counts, k0, false, 2);
	}

	void xVPSRLVDZ(const xRegisterSSE& dst, const xRegisterSSE& src, const xRegisterSSE& counts)
	{
		EmitEVEX128(SIMDInstructionInfo(0x45).p66().m0f38().i(), dst, src, counts, k0, false, 2);
	}

	void xVPERMDZ(const xRegisterSSE& dst, const xRegisterSSE& indices, const xRegisterSSE& table)
	{
		EmitEVEX128(SIMDInstructionInfo(0x36).p66().m0f38().i(), dst, indices, table, k0, false, 2);
	}

	void xVPADDDZ(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xfe).p66().i(), dst, src1, src2, k0, false, 2);
	}

	void xVPXORDZ(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xef).p66().i(), dst, src1, src2, k0, false, 2);
	}

	void xVSHUFI32X4Z(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8)
	{
		EmitEVEX128(SIMDInstructionInfo(0x43).p66().m0f3a().i(), dst, src1, src2, k0, false, 2);
		xWrite8(imm8);
	}

	void xVEXTRACTI32X4Z(const xRegisterSSE& dst, const xRegisterSSE& src, u8 lane)
	{
		EmitEVEX128(SIMDInstructionInfo(0x39).p66().m0f3a().i(), src, xmm0, dst, k0, false, 2);
		xWrite8(lane);
	}

	void xVPMOVZXDQY(const xRegisterSSE& dst, const xRegisterSSE& src)
	{
		EmitEVEX128(SIMDInstructionInfo(0x35).p66().m0f38().i(), dst, xmm0, src, k0, false, 1);
	}

	void xVPMULUDQY(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0xf4).p66().i().w(), dst, src1, src2, k0, false, 1);
	}

	// VADDSS dst, src1, src2 {rz-sae}: round toward zero regardless of MXCSR.RC, no FP exception
	// flags. MXCSR.FTZ/DAZ still apply.
	void xVADDSS_RZ(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2)
	{
		EmitEVEX128(SIMDInstructionInfo(0x58).pf3(), dst, src1, src2, k0, false, 3, true);
	}

	static void EmitEVEXShiftImm(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8, u8 extension,
		bool w = false, u8 vl = 0, u8 opcode = 0x72)
	{
		pxAssert(dst.GetOperandSize() == 16 && src.GetOperandSize() == 16);
		pxAssert(dst.GetId() >= 0 && dst.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));
		pxAssert(src.GetId() >= 0 && src.GetId() < static_cast<int>(iREGCNT_XMM_EVEX));

		const u8 p0 =
			0x90 |
			((~src.GetId() & 0x10) << 2) |
			((~src.GetId() & 0x08) << 2) |
			0x01;
		const u8 p1 = (w ? 0x80 : 0) | ((~dst.GetId() & 0x0f) << 3) | 0x05;
		const u8 p2 = (vl << 5) | ((~dst.GetId() & 0x10) >> 1);

		xWrite8(0x62);
		xWrite8(p0);
		xWrite8(p1);
		xWrite8(p2);
		xWrite8(opcode);
		xWrite8(0xc0 | (extension << 3) | (src.GetId() & 7));
		xWrite8(imm8);
	}

	void xVPSLLDImm(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEXShiftImm(dst, src, imm8, 6);
	}

	void xVPSRLDImm(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEXShiftImm(dst, src, imm8, 2);
	}

	void xVPSRLQImmY(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEXShiftImm(dst, src, imm8, 2, true, 1, 0x73);
	}

	void xVPSRADImm(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEXShiftImm(dst, src, imm8, 4);
	}

	void xVPSRAQImm(const xRegisterSSE& dst, const xRegisterSSE& src, u8 imm8)
	{
		EmitEVEXShiftImm(dst, src, imm8, 4, true);
	}

	void xVPSRAVD(const xRegisterSSE& dst, const xRegisterSSE& src, const xRegisterSSE& counts)
	{
		EmitVEX(SIMDInstructionInfo(0x46).p66().m0f38().i(), dst, src, counts);
	}

	void xVPSLLVD(const xRegisterSSE& dst, const xRegisterSSE& src, const xRegisterSSE& counts)
	{
		EmitVEX(SIMDInstructionInfo(0x47).p66().m0f38().i(), dst, src, counts);
	}

	void xVPSRLVD(const xRegisterSSE& dst, const xRegisterSSE& src, const xRegisterSSE& counts)
	{
		EmitVEX(SIMDInstructionInfo(0x45).p66().m0f38().i(), dst, src, counts);
	}

	const xImplSimd_AddSub xPADD =
	{
		{SIMDInstructionInfo(0xfc).p66().i().commutative()}, // B
		{SIMDInstructionInfo(0xfd).p66().i().commutative()}, // W
		{SIMDInstructionInfo(0xfe).p66().i().commutative()}, // D
		{SIMDInstructionInfo(0xd4).p66().i().commutative()}, // Q

		{SIMDInstructionInfo(0xec).p66().i().commutative()}, // SB
		{SIMDInstructionInfo(0xed).p66().i().commutative()}, // SW
		{SIMDInstructionInfo(0xdc).p66().i().commutative()}, // USB
		{SIMDInstructionInfo(0xdd).p66().i().commutative()}, // USW
	};

	const xImplSimd_AddSub xPSUB =
	{
		{SIMDInstructionInfo(0xf8).p66().i()}, // B
		{SIMDInstructionInfo(0xf9).p66().i()}, // W
		{SIMDInstructionInfo(0xfa).p66().i()}, // D
		{SIMDInstructionInfo(0xfb).p66().i()}, // Q

		{SIMDInstructionInfo(0xe8).p66().i()}, // SB
		{SIMDInstructionInfo(0xe9).p66().i()}, // SW
		{SIMDInstructionInfo(0xd8).p66().i()}, // USB
		{SIMDInstructionInfo(0xd9).p66().i()}, // USW
	};

	const xImplSimd_PMul xPMUL =
	{
		{SIMDInstructionInfo(0xd5).p66().i().commutative()}, // LW
		{SIMDInstructionInfo(0xe5).p66().i().commutative()}, // HW
		{SIMDInstructionInfo(0xe4).p66().i().commutative()}, // HUW
		{SIMDInstructionInfo(0xf4).p66().i().commutative()}, // UDQ

		{SIMDInstructionInfo(0x0b).p66().m0f38().i().commutative()}, // HRSW
		{SIMDInstructionInfo(0x40).p66().m0f38().i().commutative()}, // LD
		{SIMDInstructionInfo(0x28).p66().m0f38().i().commutative()}, // DQ
	};

	const xImplSimd_rSqrt xRSQRT =
	{
		{SIMDInstructionInfo(0x52)},       // PS
		{SIMDInstructionInfo(0x52).pf3()}, // SS
	};

	const xImplSimd_rSqrt xRCP =
	{
		{SIMDInstructionInfo(0x53)},       // PS
		{SIMDInstructionInfo(0x53).pf3()}, // SS
	};

	const xImplSimd_Sqrt xSQRT =
	{
		{SIMDInstructionInfo(0x51)},       // PS
		{SIMDInstructionInfo(0x51).pf3()}, // SS
		{SIMDInstructionInfo(0x51).p66()}, // PD
		{SIMDInstructionInfo(0x51).pf2()}, // SS
	};

	const xImplSimd_AndNot xANDN =
	{
		{SIMDInstructionInfo(0x55)},       // PS
		{SIMDInstructionInfo(0x55).p66()}, // PD
	};

	const xImplSimd_PAbsolute xPABS =
	{
		{SIMDInstructionInfo(0x1c).p66().m0f38().i()}, // B
		{SIMDInstructionInfo(0x1d).p66().m0f38().i()}, // W
		{SIMDInstructionInfo(0x1e).p66().m0f38().i()}, // D
	};

	const xImplSimd_PSign xPSIGN =
	{
		{SIMDInstructionInfo(0x08).p66().m0f38().i()}, // B
		{SIMDInstructionInfo(0x09).p66().m0f38().i()}, // W
		{SIMDInstructionInfo(0x0a).p66().m0f38().i()}, // D
	};

	const xImplSimd_PMultAdd xPMADD =
	{
		{SIMDInstructionInfo(0xf5).p66().i().commutative()},         // WD
		{SIMDInstructionInfo(0x04).p66().m0f38().i().commutative()}, // UBSW
	};

	const xImplSimd_HorizAdd xHADD =
	{
		{SIMDInstructionInfo(0x7c).pf2()}, // PS
		{SIMDInstructionInfo(0x7c).p66()}, // PD
	};

	const xImplSimd_DotProduct xDP =
	{
		{SIMDInstructionInfo(0x40).p66().m0f3a().commutative()}, // PS
		{SIMDInstructionInfo(0x41).p66().m0f3a().commutative()}, // PD
	};

	const xImplSimd_Round xROUND =
	{
		{SIMDInstructionInfo(0x08).p66().m0f3a()}, // PS
		{SIMDInstructionInfo(0x09).p66().m0f3a()}, // PD
		{SIMDInstructionInfo(0x0a).p66().m0f3a()}, // SS
		{SIMDInstructionInfo(0x0b).p66().m0f3a()}, // SD
	};

	// =====================================================================================================
	//  SIMD Comparison Instructions
	// =====================================================================================================

	void xImplSimd_Compare::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE&  src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).f(), dst, src1, src2, CType); }
	void xImplSimd_Compare::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).f(), dst, src1, src2, CType); }

	void xImplSimd_Compare::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE&  src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).d().p66(), dst, src1, src2, CType); }
	void xImplSimd_Compare::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).d().p66(), dst, src1, src2, CType); }

	void xImplSimd_Compare::SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE&  src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).f().pf3(), dst, src1, src2, CType); }
	void xImplSimd_Compare::SS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).f().pf3(), dst, src1, src2, CType); }

	void xImplSimd_Compare::SD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE&  src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).d().pf2(), dst, src1, src2, CType); }
	void xImplSimd_Compare::SD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(SIMDInstructionInfo(0xc2).d().pf2(), dst, src1, src2, CType); }

	const xImplSimd_MinMax xMIN =
	{
		{SIMDInstructionInfo(0x5d).f()},       // PS
		{SIMDInstructionInfo(0x5d).d().p66()}, // PD
		{SIMDInstructionInfo(0x5d).f().pf3()}, // SS
		{SIMDInstructionInfo(0x5d).d().pf2()}, // SD
	};

	const xImplSimd_MinMax xMAX =
	{
		{SIMDInstructionInfo(0x5f).f()},       // PS
		{SIMDInstructionInfo(0x5f).d().p66()}, // PD
		{SIMDInstructionInfo(0x5f).f().pf3()}, // SS
		{SIMDInstructionInfo(0x5f).d().pf2()}, // SD
	};

	// [TODO] : Merge this into the xCMP class, so that they are notation as: xCMP.EQ

	const xImplSimd_Compare xCMPEQ = {SSE2_Equal};
	const xImplSimd_Compare xCMPLT = {SSE2_Less};
	const xImplSimd_Compare xCMPLE = {SSE2_LessOrEqual};
	const xImplSimd_Compare xCMPUNORD = {SSE2_Unordered};
	const xImplSimd_Compare xCMPNE = {SSE2_NotEqual};
	const xImplSimd_Compare xCMPNLT = {SSE2_NotLess};
	const xImplSimd_Compare xCMPNLE = {SSE2_NotLessOrEqual};
	const xImplSimd_Compare xCMPORD = {SSE2_Ordered};

	const xImplSimd_COMI xCOMI =
	{
		{SIMDInstructionInfo(0x2f)},       // SS
		{SIMDInstructionInfo(0x2f).p66()}, // SD
	};

	const xImplSimd_COMI xUCOMI =
	{
		{SIMDInstructionInfo(0x2e)},       // SS
		{SIMDInstructionInfo(0x2e).p66()}, // SD
	};

	const xImplSimd_PCompare xPCMP =
	{
		{SIMDInstructionInfo(0x74).i().p66().commutative()}, // EQB
		{SIMDInstructionInfo(0x75).i().p66().commutative()}, // EQW
		{SIMDInstructionInfo(0x76).i().p66().commutative()}, // EQD

		{SIMDInstructionInfo(0x64).i().p66()}, // GTB
		{SIMDInstructionInfo(0x65).i().p66()}, // GTW
		{SIMDInstructionInfo(0x66).i().p66()}, // GTD
	};

	const xImplSimd_PMinMax xPMIN =
	{
		{SIMDInstructionInfo(0xda).i().p66().commutative()},         // UB
		{SIMDInstructionInfo(0xea).i().p66().commutative()},         // SW
		{SIMDInstructionInfo(0x38).i().p66().m0f38().commutative()}, // SB
		{SIMDInstructionInfo(0x39).i().p66().m0f38().commutative()}, // SD
		{SIMDInstructionInfo(0x3a).i().p66().m0f38().commutative()}, // UW
		{SIMDInstructionInfo(0x3b).i().p66().m0f38().commutative()}, // UD
	};

	const xImplSimd_PMinMax xPMAX =
	{
		{SIMDInstructionInfo(0xde).i().p66().commutative()},         // UB
		{SIMDInstructionInfo(0xee).i().p66().commutative()},         // SW
		{SIMDInstructionInfo(0x3c).i().p66().m0f38().commutative()}, // SB
		{SIMDInstructionInfo(0x3d).i().p66().m0f38().commutative()}, // SD
		{SIMDInstructionInfo(0x3e).i().p66().m0f38().commutative()}, // UW
		{SIMDInstructionInfo(0x3f).i().p66().m0f38().commutative()}, // UD
	};

	// =====================================================================================================
	//  SIMD Shuffle/Pack  (Shuffle puck?)
	// =====================================================================================================

	__fi void xImplSimd_Shuffle::_selector_assertion_check(u8 selector) const
	{
		pxAssertMsg((selector & ~3) == 0,
			"Invalid immediate operand on SSE Shuffle: Upper 6 bits of the SSE Shuffle-PD Selector are reserved and must be zero.");
	}

	void xImplSimd_Shuffle::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 selector) const
	{
		EmitSIMD(SIMDInstructionInfo(0xc6), dst, src1, src2, selector);
	}

	void xImplSimd_Shuffle::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2, u8 selector) const
	{
		EmitSIMD(SIMDInstructionInfo(0xc6), dst, src1, src2, selector);
	}

	void xImplSimd_Shuffle::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 selector) const
	{
		_selector_assertion_check(selector);
		EmitSIMD(SIMDInstructionInfo(0xc6).d().p66(), dst, src1, src2, selector);
	}

	void xImplSimd_Shuffle::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2, u8 selector) const
	{
		_selector_assertion_check(selector);
		EmitSIMD(SIMDInstructionInfo(0xc6).d().p66(), dst, src1, src2, selector);
	}

	void xImplSimd_PInsert::B(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegister32& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x20).i().p66().m0f3a(), dst, src1, src2, imm8); }
	void xImplSimd_PInsert::B(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect8&  src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x20).i().p66().m0f3a(), dst, src1, src2, imm8); }

	void xImplSimd_PInsert::W(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegister32& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0xc4).i().p66(), dst, src1, src2, imm8); }
	void xImplSimd_PInsert::W(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect16& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0xc4).i().p66(), dst, src1, src2, imm8); }

	void xImplSimd_PInsert::D(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegister32& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x22).i().p66().m0f3a().srcw(), dst, src1, src2, imm8); }
	void xImplSimd_PInsert::D(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect32& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x22).i().p66().m0f3a().srcw(), dst, src1, src2, imm8); }

	void xImplSimd_PInsert::Q(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegister64& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x22).i().p66().m0f3a().srcw(), dst, src1, src2, imm8); }
	void xImplSimd_PInsert::Q(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect64& src2, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x22).i().p66().m0f3a().srcw(), dst, src1, src2, imm8); }

	void SimdImpl_PExtract::B(const xRegister32& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x14).mov().p66().m0f3a(), src, src, dst, imm8); }
	void SimdImpl_PExtract::B(const xIndirect8&  dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x14).mov().p66().m0f3a(), src, src, dst, imm8); }

	void SimdImpl_PExtract::W(const xRegister32& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0xc5).mov().p66(), dst, dst, src, imm8); }
	void SimdImpl_PExtract::W(const xIndirect16& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x15).mov().p66().m0f3a(), src, src, dst, imm8); }

	void SimdImpl_PExtract::D(const xRegister32& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x16).mov().p66().m0f3a().srcw(), src, src, dst, imm8); }
	void SimdImpl_PExtract::D(const xIndirect32& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x16).mov().p66().m0f3a().srcw(), src, src, dst, imm8); }

	void SimdImpl_PExtract::Q(const xRegister64& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x16).mov().p66().m0f3a().srcw(), src, src, dst, imm8); }
	void SimdImpl_PExtract::Q(const xIndirect64& dst, const xRegisterSSE& src, u8 imm8) const { EmitSIMD(SIMDInstructionInfo(0x16).mov().p66().m0f3a().srcw(), src, src, dst, imm8); }

	const xImplSimd_Shuffle xSHUF = {};

	const xImplSimd_PShuffle xPSHUF =
	{
		{SIMDInstructionInfo(0x70).i().p66()},         // D
		{SIMDInstructionInfo(0x70).i().pf2()},         // LW
		{SIMDInstructionInfo(0x70).i().pf3()},         // HW
		{SIMDInstructionInfo(0x00).i().p66().m0f38()}, // B
	};

	const SimdImpl_PUnpack xPUNPCK =
	{
		{SIMDInstructionInfo(0x60).i().p66()}, // LBW
		{SIMDInstructionInfo(0x61).i().p66()}, // LWD
		{SIMDInstructionInfo(0x62).i().p66()}, // LDQ
		{SIMDInstructionInfo(0x6c).i().p66()}, // LQDQ

		{SIMDInstructionInfo(0x68).i().p66()}, // HBW
		{SIMDInstructionInfo(0x69).i().p66()}, // HWD
		{SIMDInstructionInfo(0x6a).i().p66()}, // HDQ
		{SIMDInstructionInfo(0x6d).i().p66()}, // HQDQ
	};

	const SimdImpl_Pack xPACK =
	{
		{SIMDInstructionInfo(0x63).i().p66()},         // SSWB
		{SIMDInstructionInfo(0x6b).i().p66()},         // SSDW
		{SIMDInstructionInfo(0x67).i().p66()},         // USWB
		{SIMDInstructionInfo(0x2b).i().p66().m0f38()}, // USDW
	};

	const xImplSimd_Unpack xUNPCK =
	{
		{SIMDInstructionInfo(0x15).f()},       // HPS
		{SIMDInstructionInfo(0x15).d().p66()}, // HPD
		{SIMDInstructionInfo(0x14).f()},       // LPS
		{SIMDInstructionInfo(0x14).d().p66()}, // LPD
	};

	const xImplSimd_PInsert xPINSR;
	const SimdImpl_PExtract xPEXTR;

	static SIMDInstructionInfo nextop(SIMDInstructionInfo op, u32 offset = 1)
	{
		op.opcode += offset;
		return op;
	}

	// =====================================================================================================
	//  SIMD Move And Blend Instructions
	// =====================================================================================================

	void xImplSimd_MovHL::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(info, dst, src1, src2); }
	void xImplSimd_MovHL::PS(const xIndirectVoid& dst, const xRegisterSSE& src) const { EmitSIMD(nextop(info).mov(), src, src, dst); }

	void xImplSimd_MovHL::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirectVoid& src2) const { EmitSIMD(info.p66(), dst, src1, src2); }
	void xImplSimd_MovHL::PD(const xIndirectVoid& dst, const xRegisterSSE& src) const { EmitSIMD(nextop(info).p66().mov(), src, src, dst); }

	void xImplSimd_MovHL_RtoR::PS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2) const { EmitSIMD(info, dst, src1, src2); }
	void xImplSimd_MovHL_RtoR::PD(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2) const { EmitSIMD(info.p66(), dst, src1, src2); }

	static bool IsAligned(const xRegisterSSE& reg, const xIndirectVoid& mem)
	{
		u32 mask = reg.GetOperandSize() - 1;
		// Aligned if it's displacement-only and the displacement is aligned
		if (mem.Displacement & mask)
			return false;
		return mem.Index.IsEmpty() && mem.Base.IsEmpty();
	}

	static const xImplSimd_MoveSSE& GetLoadStoreOp(const xImplSimd_MoveSSE* op)
	{
		if (!x86Emitter::use_avx)
		{
			// movaps is shorter, and no processor differentiates between the various movs for load/store
			const bool aligned = std::bit_cast<u32>(op->aligned_load) == std::bit_cast<u32>(op->unaligned_load);
			return aligned ? xMOVAPS : xMOVUPS;
		}
		return *op;
	}

	void xImplSimd_MoveSSE::operator()(const xRegisterSSE& dst, const xRegisterSSE& src) const
	{
		if (dst.GetId() == src.GetId() && dst.GetOperandSize() == src.GetOperandSize())
			return;
		SIMDInstructionInfo info = aligned_load;
		const xRegisterSSE* arg0 = &dst;
		const xRegisterSSE* arg1 = &src;
		if (x86Emitter::use_avx)
		{
			if (arg1->IsExtended() && !arg0->IsExtended())
			{
				// Can save a byte by using the store opcode
				info = aligned_store;
				std::swap(arg0, arg1);
			}
		}
		EmitSIMD(info, *arg0, *arg0, *arg1);
	}

	void xImplSimd_MoveSSE::operator()(const xRegisterSSE& dst, const xIndirectVoid& src) const
	{
		const xImplSimd_MoveSSE& op = GetLoadStoreOp(this);
		EmitSIMD(IsAligned(dst, src) ? op.aligned_load : op.unaligned_load, dst, dst, src);
	}

	void xImplSimd_MoveSSE::operator()(const xIndirectVoid& dst, const xRegisterSSE& src) const
	{
		const xImplSimd_MoveSSE& op = GetLoadStoreOp(this);
		EmitSIMD(IsAligned(src, dst) ? aligned_store : op.unaligned_store, src, src, dst);
	}

	void xImplSimd_PMove::BW(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(info, dst, dst, src); }
	void xImplSimd_PMove::BW(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(info, dst, dst, src); }

	void xImplSimd_PMove::BD(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(nextop(info), dst, dst, src); }
	void xImplSimd_PMove::BD(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(nextop(info), dst, dst, src); }

	void xImplSimd_PMove::BQ(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(nextop(info, 2), dst, dst, src); }
	void xImplSimd_PMove::BQ(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(nextop(info, 2), dst, dst, src); }

	void xImplSimd_PMove::WD(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(nextop(info, 3), dst, dst, src); }
	void xImplSimd_PMove::WD(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(nextop(info, 3), dst, dst, src); }

	void xImplSimd_PMove::WQ(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(nextop(info, 4), dst, dst, src); }
	void xImplSimd_PMove::WQ(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(nextop(info, 4), dst, dst, src); }

	void xImplSimd_PMove::DQ(const xRegisterSSE& dst, const xRegisterSSE&  src) const { EmitSIMD(nextop(info, 5), dst, dst, src); }
	void xImplSimd_PMove::DQ(const xRegisterSSE& dst, const xIndirectVoid& src) const { EmitSIMD(nextop(info, 5), dst, dst, src); }


	const xImplSimd_MoveSSE xMOVAPS = {
		SIMDInstructionInfo(0x28).mov(), SIMDInstructionInfo(0x29).mov(),
		SIMDInstructionInfo(0x28).mov(), SIMDInstructionInfo(0x29).mov(),
	};
	const xImplSimd_MoveSSE xMOVUPS = {
		SIMDInstructionInfo(0x28).mov(), SIMDInstructionInfo(0x29).mov(),
		SIMDInstructionInfo(0x10).mov(), SIMDInstructionInfo(0x11).mov(),
	};

	const xImplSimd_MoveSSE xMOVDQA = {
		SIMDInstructionInfo(0x6f).p66().mov(), SIMDInstructionInfo(0x7f).p66().mov(),
		SIMDInstructionInfo(0x6f).p66().mov(), SIMDInstructionInfo(0x7f).p66().mov(),
	};
	const xImplSimd_MoveSSE xMOVDQU = {
		SIMDInstructionInfo(0x6f).p66().mov(), SIMDInstructionInfo(0x7f).p66().mov(),
		SIMDInstructionInfo(0x6f).pf3().mov(), SIMDInstructionInfo(0x7f).pf3().mov(),
	};

	const xImplSimd_MoveSSE xMOVAPD = {
		SIMDInstructionInfo(0x28).p66().mov(), SIMDInstructionInfo(0x29).p66().mov(),
		SIMDInstructionInfo(0x28).p66().mov(), SIMDInstructionInfo(0x29).p66().mov(),
	};
	const xImplSimd_MoveSSE xMOVUPD = {
		SIMDInstructionInfo(0x28).p66().mov(), SIMDInstructionInfo(0x29).p66().mov(),
		SIMDInstructionInfo(0x10).p66().mov(), SIMDInstructionInfo(0x11).p66().mov(),
	};


	const xImplSimd_MovHL xMOVH = {SIMDInstructionInfo(0x16)};
	const xImplSimd_MovHL xMOVL = {SIMDInstructionInfo(0x12)};

	const xImplSimd_MovHL_RtoR xMOVLH = {SIMDInstructionInfo(0x16)};
	const xImplSimd_MovHL_RtoR xMOVHL = {SIMDInstructionInfo(0x12)};

	const xImplSimd_PBlend xPBLEND =
	{
		{SIMDInstructionInfo(0x0e).i().p66().m0f3a()}, // W
		{SIMDInstructionInfo(0x10).i().p66().m0f38(), SIMDInstructionInfo(0x4c).i().p66().m0f3a()}, // VB
	};

	const xImplSimd_Blend xBLEND =
	{
		{SIMDInstructionInfo(0x0c).p66().f().m0f3a()}, // PS
		{SIMDInstructionInfo(0x0d).p66().d().m0f3a()}, // PD
		{SIMDInstructionInfo(0x14).p66().f().m0f38(), SIMDInstructionInfo(0x4a).f().p66().m0f3a()}, // VPS
		{SIMDInstructionInfo(0x15).p66().d().m0f38(), SIMDInstructionInfo(0x4b).d().p66().m0f3a()}, // VPD
	};

	const xImplSimd_PMove xPMOVSX = {SIMDInstructionInfo(0x20).p66().m0f38().mov()};
	const xImplSimd_PMove xPMOVZX = {SIMDInstructionInfo(0x30).p66().m0f38().mov()};

	// [SSE-3]
	const xImplSimd_2Arg xMOVSLDUP = {SIMDInstructionInfo(0x12).pf3()};

	// [SSE-3]
	const xImplSimd_2Arg xMOVSHDUP = {SIMDInstructionInfo(0x16).pf3()};

	//////////////////////////////////////////////////////////////////////////////////////////
	// MMX Mov Instructions (MOVD, MOVQ, MOVSS).
	//
	// Notes:
	//  * Some of the functions have been renamed to more clearly reflect what they actually
	//    do.  Namely we've affixed "ZX" to several MOVs that take a register as a destination
	//    since that's what they do (MOVD clears upper 32/96 bits, etc).
	//
	//  * MOVD has valid forms for MMX and XMM registers.
	//

	__fi void xMOVDZX(const xRegisterSSE& dst, const xRegister32or64& src) { EmitSIMD(SIMDInstructionInfo(0x6e).p66().srcw().mov(), dst, dst, src); }
	__fi void xMOVDZX(const xRegisterSSE& dst, const xIndirectVoid&   src) { EmitSIMD(SIMDInstructionInfo(0x6e).p66().mov(),        dst, dst, src); }

	__fi void xMOVD(const xRegister32or64& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x7e).p66().srcw().mov(), src, src, dst); }
	__fi void xMOVD(const xIndirectVoid&   dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x7e).p66().mov(),        src, src, dst); }

	__fi void xMOVQZX(const xRegisterSSE& dst, const xRegisterSSE&  src) { EmitSIMD(SIMDInstructionInfo(0x7e).pf3().mov(), dst, dst, src); }
	__fi void xMOVQZX(const xRegisterSSE& dst, const xIndirectVoid& src) { EmitSIMD(SIMDInstructionInfo(0x7e).pf3().mov(), dst, dst, src); }

	// Moves lower quad of XMM to ptr64 (no bits are cleared)
	__fi void xMOVQ(const xIndirectVoid& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0xd6).p66().mov(), src, src, dst); }

	//////////////////////////////////////////////////////////////////////////////////////////
	//

#define IMPLEMENT_xMOVS(ssd, prefix) \
	__fi void xMOV##ssd(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2) \
	{ \
		if (src1 == src2) \
			return xMOVAPS(dst, src1); \
		SIMDInstructionInfo op = SIMDInstructionInfo(0x10).prefix(); \
		const xRegisterSSE* psrc = &src2; \
		const xRegisterSSE* pdst = &dst; \
		if (x86Emitter::use_avx && src2.IsExtended() && !dst.IsExtended()) \
		{ \
			op.opcode = 0x11; \
			std::swap(psrc, pdst); \
		} \
		EmitSIMD(op, *pdst, src1, *psrc); \
	} \
	__fi void xMOV##ssd##ZX(const xRegisterSSE& dst, const xIndirectVoid& src) { EmitSIMD(SIMDInstructionInfo(0x10).prefix().mov(), dst, dst, src); } \
	__fi void xMOV##ssd    (const xIndirectVoid& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x11).prefix().mov(), src, src, dst); }

	IMPLEMENT_xMOVS(SS, pf3)
	IMPLEMENT_xMOVS(SD, pf2)

	__fi void xMOVNTDQA(const xRegisterSSE& dst, const xIndirectVoid& src) { EmitSIMD(SIMDInstructionInfo(0x2a).p66().m0f38().mov(), dst, dst, src); }
	__fi void xMOVNTDQA(const xIndirectVoid& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0xe7).p66().mov(),         src, src, dst); }

	__fi void xMOVNTPD(const xIndirectVoid& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x2b).p66().mov(), src, src, dst); }
	__fi void xMOVNTPS(const xIndirectVoid& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x2b).mov(),       src, src, dst); }

	// ------------------------------------------------------------------------

	__fi void xMOVMSKPS(const xRegister32& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x50).mov(),       dst, dst, src); }
	__fi void xMOVMSKPD(const xRegister32& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0x50).mov().p66(), dst, dst, src); }

	// xMASKMOV:
	// Selectively write bytes from mm1/xmm1 to memory location using the byte mask in mm2/xmm2.
	// The default memory location is specified by DS:EDI.  The most significant bit in each byte
	// of the mask operand determines whether the corresponding byte in the source operand is
	// written to the corresponding byte location in memory.
	__fi void xMASKMOV(const xRegisterSSE& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0xf7).mov().p66(), dst, dst, src); }

	// xPMOVMSKB:
	// Creates a mask made up of the most significant bit of each byte of the source
	// operand and stores the result in the low byte or word of the destination operand.
	// Upper bits of the destination are cleared to zero.
	//
	// When operating on a 64-bit (MMX) source, the byte mask is 8 bits; when operating on
	// 128-bit (SSE) source, the byte mask is 16-bits.
	//
	__fi void xPMOVMSKB(const xRegister32or64& dst, const xRegisterSSE& src) { EmitSIMD(SIMDInstructionInfo(0xd7).mov().p66(), dst, dst, src); }

	// [sSSE-3] Concatenates dest and source operands into an intermediate composite,
	// shifts the composite at byte granularity to the right by a constant immediate,
	// and extracts the right-aligned result into the destination.
	//
	__fi void xPALIGNR(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8) { EmitSIMD(SIMDInstructionInfo(0x0f).i().p66().m0f3a(), dst, src1, src2, imm8); }


	// --------------------------------------------------------------------------------------
	//  INSERTPS / EXTRACTPS   [SSE4.1 only!]
	// --------------------------------------------------------------------------------------
	// [TODO] these might be served better as classes, especially if other instructions use
	// the M32,sse,imm form (I forget offhand if any do).


	// [SSE-4.1] Insert a single-precision floating-point value from src into a specified
	// location in dest, and selectively zero out the data elements in dest according to
	// the mask  field in the immediate byte. The source operand can be a memory location
	// (32 bits) or an XMM register (lower 32 bits used).
	//
	// Imm8 provides three fields:
	//  * COUNT_S: The value of Imm8[7:6] selects the dword element from src.  It is 0 if
	//    the source is a memory operand.
	//  * COUNT_D: The value of Imm8[5:4] selects the target dword element in dest.
	//  * ZMASK: Each bit of Imm8[3:0] selects a dword element in dest to  be written
	//    with 0.0 if set to 1.
	//
	__emitinline void xINSERTPS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xRegisterSSE& src2, u8 imm8) { EmitSIMD(SIMDInstructionInfo(0x21).p66().m0f3a(), dst, src1, src2, imm8); }
	__emitinline void xINSERTPS(const xRegisterSSE& dst, const xRegisterSSE& src1, const xIndirect32&  src2, u8 imm8) { EmitSIMD(SIMDInstructionInfo(0x21).p66().m0f3a(), dst, src1, src2, imm8); }

	// [SSE-4.1] Extract a single-precision floating-point value from src at an offset
	// determined by imm8[1-0]*32. The extracted single precision floating-point value
	// is stored into the low 32-bits of dest (or at a 32-bit memory pointer).
	//
	__emitinline void xEXTRACTPS(const xRegister32& dst, const xRegisterSSE& src, u8 imm8) { EmitSIMD(SIMDInstructionInfo(0x17).mov().p66().m0f3a(), src, src, dst, imm8); }
	__emitinline void xEXTRACTPS(const xIndirect32& dst, const xRegisterSSE& src, u8 imm8) { EmitSIMD(SIMDInstructionInfo(0x17).mov().p66().m0f3a(), src, src, dst, imm8); }


	// =====================================================================================================
	//  Ungrouped Instructions!
	// =====================================================================================================


	// Store Streaming SIMD Extension Control/Status to Mem32.
	__emitinline void xSTMXCSR(const xIndirect32& dest)
	{
		xOpWrite0F(0, 0xae, 3, dest);
	}

	// Load Streaming SIMD Extension Control/Status from Mem32.
	__emitinline void xLDMXCSR(const xIndirect32& src)
	{
		xOpWrite0F(0, 0xae, 2, src);
	}

	// Save x87 FPU, MMX Technology, and SSE State to buffer
	// Target buffer must be at least 512 bytes in length to hold the result.
	__emitinline void xFXSAVE(const xIndirectVoid& dest)
	{
		xOpWrite0F(0, 0xae, 0, dest);
	}

	// Restore x87 FPU, MMX , XMM, and MXCSR State.
	// Source buffer should be 512 bytes in length.
	__emitinline void xFXRSTOR(const xIndirectVoid& src)
	{
		xOpWrite0F(0, 0xae, 1, src);
	}

	void xVZEROUPPER()
	{
		// rather than dealing with nonexistant operands..
		xWrite8(0xc5);
		xWrite8(0xf8);
		xWrite8(0x77);
	}
} // namespace x86Emitter
