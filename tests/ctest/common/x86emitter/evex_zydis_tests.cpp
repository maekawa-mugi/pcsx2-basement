// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Round-trip check of the hand-written EVEX forms in common/emitter: every emitted instruction is decoded
// with the vendored Zydis and its register operands, vector length, memory base/displacement and
// RIP-relative target are compared with what was asked for. Only encodes, so it runs on hosts without
// AVX-512 too. Covers the classes of bugs seen before (high registers in each operand slot, disp8*N
// compression, RIP-relative displacement with a trailing imm8).

#include <gtest/gtest.h>
#include <common/emitter/x86emitter.h>
#include "Zydis/Zydis.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace x86Emitter;

namespace
{
	alignas(64) u8 s_code[4096];
	alignas(64) u8 s_target[256];

	struct Decoded
	{
		ZydisDecodedInstruction insn;
		ZydisDecodedOperand all[ZYDIS_MAX_OPERAND_COUNT];
		// Visible operands in Intel order, without the EVEX writemask.
		std::vector<const ZydisDecodedOperand*> ops;
		size_t emitted;
	};

	bool Decode(const std::function<void()>& emit, Decoded& out)
	{
		std::memset(s_code, 0xcc, sizeof(s_code));
		xSetPtr(s_code);
		emit();
		out.emitted = static_cast<size_t>(xGetPtr() - s_code);
		ZydisDecoder decoder;
		ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
		if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, s_code, out.emitted, &out.insn, out.all)))
			return false;
		out.ops.clear();
		for (u32 i = 0; i < out.insn.operand_count; i++)
		{
			const ZydisDecodedOperand& op = out.all[i];
			if (op.visibility == ZYDIS_OPERAND_VISIBILITY_HIDDEN || op.encoding == ZYDIS_OPERAND_ENCODING_MASK)
				continue;
			out.ops.push_back(&op);
		}
		return true;
	}

	std::string EmittedHex()
	{
		std::string out;
		char buf[4];
		for (const u8* p = s_code; p < xGetPtr(); p++)
		{
			std::snprintf(buf, sizeof(buf), "%02x ", *p);
			out += buf;
		}
		return out;
	}

	ZydisRegister Vec(int id, int bits)
	{
		const ZydisRegister base = bits == 512 ? ZYDIS_REGISTER_ZMM0 : (bits == 256 ? ZYDIS_REGISTER_YMM0 : ZYDIS_REGISTER_XMM0);
		return static_cast<ZydisRegister>(base + id);
	}

	// Checks visible register operand i against `want`.
	::testing::AssertionResult RegIs(const Decoded& d, int i, ZydisRegister want)
	{
		if (i >= static_cast<int>(d.ops.size()) || d.ops[i]->type != ZYDIS_OPERAND_TYPE_REGISTER)
			return ::testing::AssertionFailure() << "operand " << i << " is not a register";
		if (d.ops[i]->reg.value != want)
			return ::testing::AssertionFailure() << "operand " << i << " is " << ZydisRegisterGetString(d.ops[i]->reg.value)
			                                     << ", want " << ZydisRegisterGetString(want);
		return ::testing::AssertionSuccess();
	}

	struct ThreeReg
	{
		const char* name;
		std::function<void(int, int, int)> emit;
		int dst_bits, src1_bits, src2_bits;
		int regs = 32; // VEX-only helpers (AVX2 forms) can only take XMM0-15
		ZydisMnemonic mnemonic = ZYDIS_MNEMONIC_INVALID;
	};
} // namespace

TEST(EVEXZydis, ThreeRegisterFormsAllRegisterIds)
{
	const std::vector<ThreeReg> forms = {
		{"VPTERNLOGD", [](int d, int a, int b) { xVPTERNLOGD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b), 0x96); }, 128, 128, 128},
		{"VPTERNLOGQ", [](int d, int a, int b) { xVPTERNLOGQ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b), 0x96); }, 128, 128, 128},
		{"VPBLENDMD", [](int d, int a, int b) { xVPBLENDMD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b), k1); }, 128, 128, 128},
		{"VPSLLVD", [](int d, int a, int b) { xVPSLLVD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128, 16},
		{"VPSRLVD", [](int d, int a, int b) { xVPSRLVD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128, 16},
		{"VPSRAVD", [](int d, int a, int b) { xVPSRAVD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128, 16},
		{"VPMULTISHIFTQB", [](int d, int a, int b) { xVPMULTISHIFTQB(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VPERMI2B", [](int d, int a, int b) { xVPERMI2B(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VPXORD", [](int d, int a, int b) { xVPXORD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VPADDD", [](int d, int a, int b) { xVPADDD(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VSQRTSS", [](int d, int a, int b) { xVSQRTSS(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VADDSS_RZ", [](int d, int a, int b) { xVADDSS_RZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 128, 128, 128},
		{"VINSERTPS", [](int d, int a, int b) { xVINSERTPS(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b), 0x10); }, 128, 128, 128},
		{"VPMULLDY", [](int d, int a, int b) { xVPMULLDY(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 256, 256, 256},
		{"VPSUBDY", [](int d, int a, int b) { xVPSUBDY(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 256, 256, 256},
		{"VPADDQY", [](int d, int a, int b) { xVPADDQY(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 256, 256, 256},
		{"VPSUBQY", [](int d, int a, int b) { xVPSUBQY(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 256, 256, 256},
		{"VPSLLVDZ", [](int d, int a, int b) { xVPSLLVDZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VPSLLVD},
		{"VPSRLVDZ", [](int d, int a, int b) { xVPSRLVDZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VPSRLVD},
		{"VPERMDZ", [](int d, int a, int b) { xVPERMDZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VPERMD},
		{"VPADDDZ", [](int d, int a, int b) { xVPADDDZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VPADDD},
		{"VPXORDZ", [](int d, int a, int b) { xVPXORDZ(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VPXORD},
		{"VSHUFI32X4Z", [](int d, int a, int b) { xVSHUFI32X4Z(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b), 0x55); }, 512, 512, 512, 32, ZYDIS_MNEMONIC_VSHUFI32X4},
		{"VPMULUDQY", [](int d, int a, int b) { xVPMULUDQY(xRegisterSSE(d), xRegisterSSE(a), xRegisterSSE(b)); }, 256, 256, 256, 32, ZYDIS_MNEMONIC_VPMULUDQ},
	};
	for (const ThreeReg& form : forms)
	{
		int failures = 0;
		for (int d = 0; d < form.regs && failures < 4; d++)
			for (int a = 0; a < form.regs && failures < 4; a++)
				for (int b = 0; b < form.regs && failures < 4; b++)
				{
					Decoded dec;
					if (!Decode([&] { form.emit(d, a, b); }, dec))
					{
						ADD_FAILURE() << form.name << " " << d << "," << a << "," << b << ": does not decode";
						failures++;
						continue;
					}
					const auto r0 = RegIs(dec, 0, Vec(d, form.dst_bits));
					const auto r1 = RegIs(dec, 1, Vec(a, form.src1_bits));
					const auto r2 = RegIs(dec, 2, Vec(b, form.src2_bits));
				const bool mnemonic_matches = form.mnemonic == ZYDIS_MNEMONIC_INVALID || dec.insn.mnemonic == form.mnemonic;
				if (dec.insn.length != dec.emitted || !mnemonic_matches || !r0 || !r1 || !r2)
					{
						ADD_FAILURE() << form.name << " d=" << d << " a=" << a << " b=" << b << " length " << int(dec.insn.length)
						              << "/" << dec.emitted << " " << r0.message() << " " << r1.message() << " " << r2.message();
						failures++;
					}
				}
	}
}

TEST(EVEXZydis, BoothMixedWidthAndMaskForms)
{
	const auto check = [](const std::function<void()>& emit, ZydisMnemonic mnemonic,
						   ZydisRegister dst, ZydisRegister src) {
		Decoded dec;
		ASSERT_TRUE(Decode(emit, dec)) << EmittedHex();
		EXPECT_EQ(dec.insn.mnemonic, mnemonic);
		EXPECT_EQ(dec.insn.length, dec.emitted);
		EXPECT_TRUE(RegIs(dec, 0, dst));
		EXPECT_TRUE(RegIs(dec, 1, src));
	};
	for (int d = 0; d < 32; d++)
		{
		for (int s = 0; s < 32; s++)
		{
			const xRegisterSSE dst(d), src(s);
			check([&] { xVEXTRACTI32X4Z(dst, src, 3); }, ZYDIS_MNEMONIC_VEXTRACTI32X4, Vec(d, 128), Vec(s, 512));
			check([&] { xVPMOVZXDQY(dst, src); }, ZYDIS_MNEMONIC_VPMOVZXDQ, Vec(d, 256), Vec(s, 128));
			check([&] { xVPSRLQImmY(dst, src, 24); }, ZYDIS_MNEMONIC_VPSRLQ, Vec(d, 256), Vec(s, 256));
			check([&] { xVPSRLDImm(dst, src, 15); }, ZYDIS_MNEMONIC_VPSRLD, Vec(d, 128), Vec(s, 128));
		}
	}
	for (int r = 0; r < 16; r++)
	{
		const xRegister64 reg(r);
		const auto gpr = static_cast<ZydisRegister>(ZYDIS_REGISTER_RAX + r);
		check([&] { xKMOVQ(k1, reg); }, ZYDIS_MNEMONIC_KMOVQ, ZYDIS_REGISTER_K1, gpr);
		check([&] { xKMOVQ(reg, k1); }, ZYDIS_MNEMONIC_KMOVQ, gpr, ZYDIS_REGISTER_K1);
	}
	for (s32 disp : {-8192, -64, 0, 64, 8128, 8192, 13})
	{
		Decoded dec;
		ASSERT_TRUE(Decode([&] { xVMOVDQA32Z(xmm29, ptr[r13 + disp]); }, dec));
		EXPECT_EQ(dec.insn.length, dec.emitted);
		EXPECT_TRUE(RegIs(dec, 0, ZYDIS_REGISTER_ZMM29));
		ASSERT_EQ(dec.ops[1]->type, ZYDIS_OPERAND_TYPE_MEMORY);
		EXPECT_EQ(dec.ops[1]->size, 512);
		EXPECT_EQ(dec.ops[1]->mem.base, ZYDIS_REGISTER_R13);
		EXPECT_EQ(dec.ops[1]->mem.disp.value, disp);
	}
}

TEST(EVEXZydis, MaskedDwordAddSubMemory)
{
	const auto check = [](const std::function<void()>& emit, ZydisMnemonic mnemonic, ZydisMaskMode mode) {
		Decoded dec;
		ASSERT_TRUE(Decode(emit, dec)) << EmittedHex();
		EXPECT_EQ(dec.insn.mnemonic, mnemonic);
		EXPECT_EQ(dec.insn.length, dec.emitted);
		EXPECT_EQ(dec.insn.avx.mask.reg, ZYDIS_REGISTER_K7);
		EXPECT_EQ(dec.insn.avx.mask.mode, mode);
		EXPECT_TRUE(RegIs(dec, 0, ZYDIS_REGISTER_XMM29));
		EXPECT_TRUE(RegIs(dec, 1, ZYDIS_REGISTER_XMM19));
		ASSERT_EQ(dec.ops[2]->type, ZYDIS_OPERAND_TYPE_MEMORY);
		EXPECT_EQ(dec.ops[2]->mem.base, ZYDIS_REGISTER_R13);
		EXPECT_EQ(dec.ops[2]->mem.disp.value, -64);
	};
	check([] { xVPADDD(xmm29, xmm19, ptr128[r13 - 64], k7); }, ZYDIS_MNEMONIC_VPADDD, ZYDIS_MASK_MODE_MERGING);
	check([] { xVPSUBD(xmm29, xmm19, ptr128[r13 - 64], k7, true); }, ZYDIS_MNEMONIC_VPSUBD, ZYDIS_MASK_MODE_ZEROING);
}

TEST(EVEXZydis, StaticRoundingForms)
{
	for (int reg = 0; reg < 32; reg++)
	{
		Decoded dec;
		ASSERT_TRUE(Decode([&] { xVADDSS_RZ(xRegisterSSE(reg), xRegisterSSE(reg ^ 0x15), xRegisterSSE(reg ^ 0x0a)); }, dec));
		EXPECT_EQ(dec.insn.mnemonic, ZYDIS_MNEMONIC_VADDSS) << EmittedHex();
		EXPECT_EQ(dec.insn.encoding, ZYDIS_INSTRUCTION_ENCODING_EVEX) << EmittedHex();
		EXPECT_EQ(dec.insn.avx.rounding.mode, ZYDIS_ROUNDING_MODE_RZ) << EmittedHex();
		EXPECT_TRUE(dec.insn.avx.has_sae) << EmittedHex();
		EXPECT_EQ(dec.insn.avx.mask.reg, ZYDIS_REGISTER_K0) << EmittedHex();
	}
}

TEST(EVEXZydis, MaskDestinationForms)
{
	for (int k = 1; k < 8; k++)
		for (int a = 0; a < 32; a++)
			for (int b = 0; b < 32; b++)
			{
				Decoded dec;
				ASSERT_TRUE(Decode([&] { xVPCMPD(xRegisterK(k), xRegisterSSE(a), xRegisterSSE(b), 6); }, dec));
				ASSERT_EQ(dec.insn.length, dec.emitted);
				ASSERT_TRUE(RegIs(dec, 0, static_cast<ZydisRegister>(ZYDIS_REGISTER_K0 + k)));
				ASSERT_TRUE(RegIs(dec, 1, Vec(a, 128)));
				ASSERT_TRUE(RegIs(dec, 2, Vec(b, 128))) << "VPCMPD k" << k << " " << a << " " << b;
				ASSERT_TRUE(Decode([&] { xVPTESTMD(xRegisterK(k), xRegisterSSE(a), xRegisterSSE(b)); }, dec));
				ASSERT_EQ(dec.insn.length, dec.emitted);
				ASSERT_TRUE(RegIs(dec, 0, static_cast<ZydisRegister>(ZYDIS_REGISTER_K0 + k)));
				ASSERT_TRUE(RegIs(dec, 1, Vec(a, 128)));
				ASSERT_TRUE(RegIs(dec, 2, Vec(b, 128))) << "VPTESTMD k" << k << " " << a << " " << b;
				ASSERT_TRUE(Decode([&] { xVPTESTNMD(xRegisterK(k), xRegisterSSE(a), xRegisterSSE(b)); }, dec));
				ASSERT_EQ(dec.insn.length, dec.emitted);
				ASSERT_EQ(dec.insn.mnemonic, ZYDIS_MNEMONIC_VPTESTNMD) << EmittedHex();
				ASSERT_TRUE(RegIs(dec, 0, static_cast<ZydisRegister>(ZYDIS_REGISTER_K0 + k)));
				ASSERT_TRUE(RegIs(dec, 1, Vec(a, 128)));
				ASSERT_TRUE(RegIs(dec, 2, Vec(b, 128))) << "VPTESTNMD k" << k << " " << a << " " << b;
			}
}

// Memory operands: base + displacement around the disp8*16 boundaries, and RIP-relative absolute addresses
// with and without a trailing immediate (extraRIPOffset).
TEST(EVEXZydis, MemoryForms)
{
	static const s32 disps[] = {0, 16, 32, 64, -64, 1008, 1024, 2032, 2048, -2048, -2064, 8, 24, 4096, 0x12340, -0x12340};
	static const int bases[] = {0 /*rax*/, 3 /*rbx*/, 5 /*rbp*/, 12 /*r12*/, 13 /*r13*/};
	for (int base : bases)
		for (s32 disp : disps)
			for (int reg : {0, 7, 16, 31})
			{
				const xAddressReg b(base);
				Decoded dec;
				ASSERT_TRUE(Decode([&] { xVPTERNLOGD(xRegisterSSE(reg), xRegisterSSE(reg ^ 1), ptr128[b + disp], 0xe8); }, dec))
					<< "VPTERNLOGD base " << base << " disp " << disp << " reg " << reg << ": " << EmittedHex();
				ASSERT_EQ(dec.insn.length, dec.emitted);
				ASSERT_EQ(dec.ops[2]->type, ZYDIS_OPERAND_TYPE_MEMORY);
				EXPECT_EQ(dec.ops[2]->mem.base, static_cast<ZydisRegister>(ZYDIS_REGISTER_RAX + base));
				EXPECT_EQ(dec.ops[2]->mem.disp.value, disp) << "VPTERNLOGD base " << base << " disp " << disp;
				ASSERT_TRUE(Decode([&] { xVPCMPD(k2, xRegisterSSE(reg), ptr128[b + disp], 1); }, dec));
				ASSERT_EQ(dec.insn.length, dec.emitted);
				EXPECT_EQ(dec.ops[2]->mem.disp.value, disp) << "VPCMPD base " << base << " disp " << disp;
				ASSERT_TRUE(Decode([&] { xVMOVDQA32(xRegisterSSE(reg), ptr128[b + disp]); }, dec));
				EXPECT_EQ(dec.ops[1]->mem.disp.value, disp) << "VMOVDQA32 load base " << base << " disp " << disp;
				ASSERT_TRUE(Decode([&] { xVMOVDQA32(ptr128[b + disp], xRegisterSSE(reg)); }, dec));
				EXPECT_EQ(dec.ops[0]->mem.disp.value, disp) << "VMOVDQA32 store base " << base << " disp " << disp;
			}

	// RIP-relative: the decoded absolute address must be the requested one, imm8 or not.
	for (int offset = 0; offset < 128; offset += 16)
		for (int reg : {0, 16, 31})
		{
			const uptr target = reinterpret_cast<uptr>(s_target) + offset;
			const auto check = [&](const char* name, const std::function<void()>& emit, int mem_index) {
				Decoded dec;
				ASSERT_TRUE(Decode(emit, dec)) << name << ": " << EmittedHex();
				ASSERT_EQ(dec.insn.length, dec.emitted) << name;
				ZyanU64 absolute = 0;
				ASSERT_TRUE(ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&dec.insn, dec.ops[mem_index],
					reinterpret_cast<ZyanU64>(s_code), &absolute))) << name;
				EXPECT_EQ(absolute, target) << name << " offset " << offset << " reg " << reg;
			};
			check("VPTERNLOGD rip", [&] { xVPTERNLOGD(xRegisterSSE(reg), xRegisterSSE(reg ^ 1), ptr128[(void*)target], 0x6c); }, 2);
			check("VPCMPD rip", [&] { xVPCMPD(k1, xRegisterSSE(reg), ptr128[(void*)target], 6); }, 2);
			check("VPTESTMD rip", [&] { xVPTESTMD(k3, xRegisterSSE(reg), ptr128[(void*)target]); }, 2);
			check("VMOVDQA32 rip", [&] { xVMOVDQA32(xRegisterSSE(reg), ptr128[(void*)target]); }, 1);
			check("VMOVDQA32Z rip", [&] { xVMOVDQA32Z(xRegisterSSE(reg), ptr[(void*)target]); }, 1);
			check("VPTERNLOGDY rip", [&] { xVPTERNLOGDY(xRegisterSSE(reg), xRegisterSSE(reg ^ 1), ptr[(void*)target], 0xf8); }, 2);
		}
}

// The same base/displacement checks for the legacy and VEX encoders (shared ModRM/SIB code): lone [r12]
// needs a SIB and [r13]/[rbp] need an explicit +0, like [rsp]/[rbp].
TEST(EVEXZydis, LegacyAndVEXBaseRegisters)
{
	static const s32 disps[] = {0, 8, -8, 512, 0x12340};
	const bool saved_avx = use_avx;
	for (const int base : {4 /*rsp*/, 5 /*rbp*/, 12 /*r12*/, 13 /*r13*/, 0 /*rax*/})
		for (const s32 disp : disps)
			for (const bool avx : {false, true})
			{
				use_avx = avx;
				const xAddressReg b(base);
				Decoded dec;
				ASSERT_TRUE(Decode([&] { xMOV(eax, ptr32[b + disp]); }, dec)) << "MOV base " << base << ": " << EmittedHex();
				ASSERT_EQ(dec.insn.length, dec.emitted) << "MOV base " << base << ": " << EmittedHex();
				EXPECT_EQ(dec.ops[1]->mem.base, static_cast<ZydisRegister>(ZYDIS_REGISTER_RAX + base)) << "MOV base " << base << " disp " << disp << ": " << EmittedHex();
				EXPECT_EQ(dec.ops[1]->mem.disp.value, disp) << "MOV base " << base << " disp " << disp << ": " << EmittedHex();
				ASSERT_TRUE(Decode([&] { xMOVAPS(xmm9, ptr128[b + disp]); }, dec)) << "MOVAPS base " << base << ": " << EmittedHex();
				ASSERT_EQ(dec.insn.length, dec.emitted) << "MOVAPS avx " << avx << " base " << base << ": " << EmittedHex();
				EXPECT_EQ(dec.ops[1]->mem.base, static_cast<ZydisRegister>(ZYDIS_REGISTER_RAX + base)) << "MOVAPS avx " << avx << " base " << base << " disp " << disp << ": " << EmittedHex();
				EXPECT_EQ(dec.ops[1]->mem.disp.value, disp) << "MOVAPS avx " << avx << " base " << base << " disp " << disp << ": " << EmittedHex();
			}
	use_avx = saved_avx;
}

// Absolute operands near xSetDataPtr()/xSetTextPtr(): legacy/VEX take [rbp/rbx + disp8] within +-128 bytes,
// EVEX takes the compressed disp8*16 form within +-2 KB (never an unscaled disp8), and anything further
// keeps the absolute encoding. Every form must decode to base + displacement == the requested address.
TEST(EVEXZydis, DataAndTextPointerForms)
{
	alignas(64) static u8 pool[8192];
	u8* const base_ptr = pool + 4096;
	const bool saved_avx = use_avx;
	for (const bool data : {true, false})
	{
		xSetDataPtr(data ? base_ptr : nullptr);
		xSetTextPtr(data ? nullptr : base_ptr);
		const ZydisRegister want_base = data ? ZYDIS_REGISTER_RBP : ZYDIS_REGISTER_RBX;
		for (const sptr offset : {sptr(0), sptr(16), sptr(-128), sptr(112), sptr(120), sptr(128), sptr(-144), sptr(2032), sptr(-2048), sptr(2048), sptr(-2064), sptr(4)})
		{
			const uptr target = reinterpret_cast<uptr>(base_ptr) + offset;
			const auto check = [&](const char* name, const std::function<void()>& emit, int mem_index, bool evex) {
				Decoded dec;
				ASSERT_TRUE(Decode(emit, dec)) << name << ": " << EmittedHex();
				ASSERT_EQ(dec.insn.length, dec.emitted) << name;
				const ZydisDecodedOperand& m = *dec.ops[mem_index];
				ASSERT_EQ(m.type, ZYDIS_OPERAND_TYPE_MEMORY) << name;
				const bool near = evex ? (offset % 16 == 0 && offset >= -2048 && offset <= 2032) : (offset >= -128 && offset <= 127);
				if (m.mem.base == want_base)
				{
					EXPECT_EQ(m.mem.disp.value, offset) << name << " data " << data << " offset " << offset << ": " << EmittedHex();
					if (data)
						EXPECT_TRUE(near) << name << " used rbp for offset " << offset;
				}
				else
				{
					EXPECT_FALSE(data && near) << name << " missed the rbp form for offset " << offset << ": " << EmittedHex();
					EXPECT_NE(m.mem.base, ZYDIS_REGISTER_RBP) << name;
					ZyanU64 absolute = 0;
					ASSERT_TRUE(ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&dec.insn, &m, reinterpret_cast<ZyanU64>(s_code), &absolute))) << name;
					EXPECT_EQ(absolute, target) << name << " offset " << offset;
				}
			};
			for (const bool avx : {false, true})
			{
				use_avx = avx;
				check("PAND", [&] { xPAND(xmm3, ptr128[(void*)target]); }, avx ? 2 : 1, false);
				check("MOV", [&] { xMOV(ecx, ptr32[(void*)target]); }, 1, false);
			}
			use_avx = true;
			check("PDEP", [&] { xPDEP(eax, ecx, ptr32[(void*)target]); }, 2, false);
			check("VPTERNLOGD", [&] { xVPTERNLOGD(xmm17, xmm2, ptr128[(void*)target], 0x54); }, 2, true);
			check("VPCMPD", [&] { xVPCMPD(k1, xmm20, ptr128[(void*)target], 6); }, 2, true);
			check("VPTESTNMD", [&] { xVPTESTNMD(k3, xmm5, ptr128[(void*)target]); }, 2, true);
		}
	}
	xSetDataPtr(nullptr);
	xSetTextPtr(nullptr);
	use_avx = saved_avx;
}
