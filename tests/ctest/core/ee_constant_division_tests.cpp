// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "common/Pcsx2Defs.h"

#ifdef ARCH_X86

#include "common/HostSys.h"
#include "common/ScopedGuard.h"
#include "pcsx2/R5900OpcodeTables.h"
#include "pcsx2/x86/iR5900.h"

#include <gtest/gtest.h>
#include <random>

TEST(EEConstantDivision, ExecuteSignedAndUnsignedBothPipelines)
{
	using namespace x86Emitter;
	using namespace R5900::Dynarec::OpcodeImpl;

	// Exercise the public opcode emitters, allocator and HI/LO writeback, not
	// just the formulas used to choose multipliers at JIT compile time.
	auto area = SharedMemoryMappingArea::Create(_64kb, true);
	ASSERT_NE(area, nullptr);
	u8* const code = area->Map(nullptr, 0, area->BasePointer(), _64kb, PageAccess_ReadWrite());
	ASSERT_NE(code, nullptr);

	const auto saved_cpu = cpuRegs;
	const auto saved_t1 = g_cpuConstRegs[9];
	const u32 saved_const = g_cpuHasConstReg;
	const u32 saved_flushed = g_cpuFlushedConstReg;
	auto* const saved_info = g_pCurInstInfo;
	u8* const saved_ptr = xGetPtr();
	u8* const saved_text = xGetTextPtr();
	u8* const saved_data = xGetDataPtr();
	ScopedGuard cleanup = [&]() {
		_initX86regs();
		_initXMMregs();
		cpuRegs = saved_cpu;
		g_cpuConstRegs[9] = saved_t1;
		g_cpuHasConstReg = saved_const;
		g_cpuFlushedConstReg = saved_flushed;
		g_pCurInstInfo = saved_info;
		xSetPtr(saved_ptr);
		xSetTextPtr(saved_text);
		xSetDataPtr(saved_data);
		EXPECT_TRUE(area->Unmap(code, _64kb, false));
	};

	EEINST info;
	_recClearInst(&info);
	g_pCurInstInfo = &info;
	xSetTextPtr(R5900_TEXTPTR);
	xSetDataPtr(nullptr);
	std::mt19937 rng(0x5900);
	for (const bool upper : {false, true})
	{
		for (const bool sign : {false, true})
		{
			for (const u32 divisor : {0u, 1u, 2u, 3u, 5u, 7u, 10u, 31u, 32u, 33u, 0x10000u, 0x10001u,
					 0x40000000u, 0x40000001u, 0x7fffffffu, 0x80000000u, 0x80000001u, 0xfffffff9u, 0xfffffffeu, 0xffffffffu})
			{
				SCOPED_TRACE(testing::Message() << "divisor=" << divisor << " sign=" << sign << " upper=" << upper);
				_initX86regs();
				_initXMMregs();
				cpuRegs.code = (upper ? 0x70000000 : 0) | (8 << 21) | (9 << 16) | (sign ? 0x1a : 0x1b);
				g_cpuHasConstReg = 1u | (1u << 9);
				g_cpuFlushedConstReg = 1;
				g_cpuConstRegs[9].UD[0] = divisor;
				cpuRegs.GPR.r[9].UD[0] = ~divisor; // the constant is not yet in memory
				xSetPtr(code + 16);
				xPUSH(RTEXTPTR);
				xLoadFarAddr(RTEXTPTR, R5900_TEXTPTR);
				(upper ? (sign ? recDIV1 : recDIVU1) : (sign ? recDIV : recDIVU))();
				xPOP(RTEXTPTR);
				xRET();
				HostSys::MemProtect(code, _64kb, PageAccess_ExecOnly());

				const u32 edges[] = {0, 1, 0x7fffffffu, 0x80000000u, 0x80000001u, 0xfffffffeu, 0xffffffffu, divisor - 1, divisor, divisor + 1};
				for (unsigned i = 0; i < 128; ++i)
				{
					const u32 bits = i < std::size(edges) ? edges[i] : static_cast<u32>(rng());
					const s64 n = sign ? static_cast<s64>(static_cast<s32>(bits)) : static_cast<s64>(bits);
					const s64 d = sign ? static_cast<s64>(static_cast<s32>(divisor)) : static_cast<s64>(divisor);
					const s64 q = d ? n / d : (n < 0 ? 1 : -1);
					const s64 r = d ? n % d : n;
					cpuRegs.GPR.r[8].UD[0] = 0x1234567800000000ull | bits;
					cpuRegs.LO.UD[upper] = cpuRegs.HI.UD[upper] = 0xdeadbeefdeadbeefull;
					cpuRegs.LO.UD[!upper] = 0x0123456789abcdefull;
					cpuRegs.HI.UD[!upper] = 0xfedcba9876543210ull;
					reinterpret_cast<void (*)()>(code + 16)();
					ASSERT_EQ(cpuRegs.LO.SD[upper], static_cast<s32>(q)) << "dividend=" << n;
					ASSERT_EQ(cpuRegs.HI.SD[upper], static_cast<s32>(r)) << "dividend=" << n;
					ASSERT_EQ(cpuRegs.LO.UD[!upper], 0x0123456789abcdefull);
					ASSERT_EQ(cpuRegs.HI.UD[!upper], 0xfedcba9876543210ull);
				}
				HostSys::MemProtect(code, _64kb, PageAccess_ReadWrite());
			}
		}
	}
}

#endif
