// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "CDVD/CDVD.h"
#include "DebugTools/Breakpoints.h"
#include "EEMemory.h"
#include "FullTLBStats.h"
#include "Elfheader.h"
#include "GS.h"
#include "Host.h"
#include "Memory.h"
#include "Patch.h"
#include "R3000A.h"
#include "R5900OpcodeTables.h"
#include "VMManager.h"
#include "vtlb.h"
#include "x86/AVX512Profile.h"
#include "x86/BaseblockEx.h"
#include "x86/iR5900.h"
#include "x86/iR5900Analysis.h"

#include "cpuinfo.h"

#include "common/AlignedMalloc.h"
#include "common/FastJmp.h"
#include "common/HeapArray.h"
#include "common/Perf.h"
#include "common/Timer.h"

#include "EECarry.h"
#include "EEIntegerEmitter.h"
#include "EETierEmitter.h"
#include "EEWaitLoop.h"

#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <unordered_set>
#include <memory>
#include <unordered_map>
#include <vector>

#include "fmt/format.h"

#ifdef _WIN32
#include "common/RedtapeWindows.h"
#include <DbgHelp.h>
#include <timeapi.h>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "winmm.lib")
#endif

// Only for MOVQ workaround.
#include "common/emitter/internal.h"

//#define DUMP_BLOCKS 1
//#define TRACE_BLOCKS 1

#ifdef DUMP_BLOCKS
#include "Zydis/Zydis.h"
#include "Zycore/Format.h"
#include "Zycore/Status.h"
#endif

#ifdef TRACE_BLOCKS
#include <zlib-ng.h>
#endif

using namespace x86Emitter;
using namespace R5900;

static bool eeRecNeedsReset = false;
static bool eeCpuExecuting = false;
static bool eeRecExitRequested = false;
static bool g_resetEeScalingStats = false;

#define PC_GETBLOCK(x) PC_GETBLOCK_(x, recLUT)

u32 maxrecmem = 0;
alignas(16) static uptr recLUT[_64kb];
alignas(16) static u32 hwLUT[_64kb];

static __fi u32 HWADDR(u32 mem)
{
	return EmuConfig.Cpu.EnableExperimentalEETLB ? mem : hwLUT[mem >> 16] + mem;
}

u32 s_nBlockCycles = 0; // cycles of current block recompiling
bool s_nBlockInterlocked = false; // Block is VU0 interlocked
u32 pc; // recompiler pc
int g_branch; // set for branch

alignas(16) GPR_reg64 g_cpuConstRegs[32] = {};
u32 g_cpuHasConstReg = 0, g_cpuFlushedConstReg = 0;
bool g_cpuFlushedPC, g_cpuFlushedCode, g_recompilingDelaySlot, g_maySignalException;

eeProfiler EE::Profiler;

////////////////////////////////////////////////////////////////
// Static Private Variables - R5900 Dynarec

#define X86

static DynamicHeapArray<u8, 4096> recRAMCopy;
static DynamicHeapArray<BASEBLOCK, 4096> recLutReserve_RAM;
static DynamicHeapArray<BASEBLOCK, 4096> recLutUnmapped;
static std::unordered_map<u32, std::unique_ptr<BASEBLOCK[]>> s_full_tlb_rec_pages;
static EEMemory::FetchPage s_rec_fetch_page;
static bool s_rec_lut_uses_full_tlb = false;
static size_t recLutEntries;
static bool extraRam;

static BASEBLOCK* recRAM = nullptr; // and the ptr to the blocks here
static BASEBLOCK* recROM = nullptr; // and here
static BASEBLOCK* recROM1 = nullptr; // also here
static BASEBLOCK* recROM2 = nullptr; // also here

static BaseBlocks recBlocks;
static u8* recPtr = nullptr;
static u8* recPtrEnd = nullptr;
EEINST* s_pInstCache = nullptr;
static u32 s_nInstCacheSize = 0;

static BASEBLOCK* s_pCurBlock = nullptr;
static BASEBLOCKEX* s_pCurBlockEx = nullptr;
u32 s_nEndBlock = 0; // what pc the current block ends
u32 s_branchTo;
static bool s_nBlockFF;

// save states for branches
GPR_reg64 s_saveConstRegs[32];
static u32 s_saveHasConstReg = 0, s_saveFlushedConstReg = 0;
static EEINST* s_psaveInstInfo = nullptr;

static u32 s_savenBlockCycles = 0;

static void iBranchTest(u32 newpc = 0xffffffff, bool register_exit = false);
static void ClearRecLUT(BASEBLOCK* base, int count);
static u32 scaleblockcycles();
static void recExitExecution();

#ifdef TRACE_BLOCKS
static void pauseAAA()
{
	fprintf(stderr, "\nPaused\n");
	fflush(stdout);
	fflush(stderr);
#ifdef _MSC_VER
	__debugbreak();
#else
	sleep(1);
#endif
}
#endif

#ifdef DUMP_BLOCKS
static ZydisFormatterFunc s_old_print_address;
static ZydisFormatterFunc s_old_print_disp;

static bool Address2Symbol(u64 address, SmallString& buf)
{

#define A(x) ((u64)(x))

	if (address >= A(eeMem->Main) && address < A(eeMem->Scratch))
	{
		buf.append_format("eeMem+0x{:08X}", static_cast<u32>(address - A(eeMem->Main)));
	}
	else if (address >= A(eeMem->Scratch) && address < A(eeMem->ROM))
	{

		buf.append_format("eeScratchpad+0x{:08X}", static_cast<u32>(address - A(eeMem->Scratch)));
	}
	else if (address >= A(&cpuRegs.GPR) && address < A(&cpuRegs.HI))
	{
		const u32 offset = static_cast<u32>(address - A(&cpuRegs)) % 16u;
		if (offset != 0)
			buf.append_format("cpuRegs.GPR.{}+{}", GPR_REG[static_cast<u32>(address - A(&cpuRegs)) / 16u], offset);
		else
			buf.append_format("cpuRegs.GPR.{}", GPR_REG[static_cast<u32>(address - A(&cpuRegs)) / 16u]);
	}
	else if (address >= A(&cpuRegs.HI) && address < A(&cpuRegs.CP0))
	{
		const u32 offset = static_cast<u32>(address - A(&cpuRegs.HI)) % 16u;
		if (offset != 0)
			buf.append_format("cpuRegs.{}+{}", (address >= A(&cpuRegs.LO) ? "LO" : "HI"), offset);
		else
			buf.append_format("cpuRegs.{}", (address >= A(&cpuRegs.LO) ? "LO" : "HI"));
	}
	else if (address == A(&cpuRegs.pc))
	{
		buf.append_format("cpuRegs.pc");
	}
	else if (address == A(&cpuRegs.cycle))
	{
		buf.append_format("cpuRegs.cycle");
	}
	else if (address == A(&cpuRegs.nextEventCycle))
	{
		buf.append_format("cpuRegs.nextEventCycle");
	}
	else if (address >= A(fpuRegs.fpr) && address < A(fpuRegs.fcr31))
	{
		buf.append_format("fpuRegs.f{:02}", static_cast<u32>(address - A(fpuRegs.fpr)) / 4u);
	}
	else if (address >= A(&VU0.VF[0]) && address < A(&VU0.VI[0]))
	{
		const u32 offset = static_cast<u32>(address - A(&VU0.VF[0])) % 16u;
		if (offset != 0)
			buf.append_format("VU0.VF[{:02}]+{}", static_cast<u32>(address - A(&VU0.VF[0])) / 16u, offset);
		else
			buf.append_format("VU0.VF[{:02}]", static_cast<u32>(address - A(&VU0.VF[0])) / 16u);
	}
	else if (address >= A(&VU0.VI[0]) && address < A(&VU0.ACC))
	{
		const u32 offset = static_cast<u32>(address - A(&VU0.VI[0])) % 16u;
		const u32 vi = static_cast<u32>(address - A(&VU0.VI[0])) / 16u;
		if (offset != 0)
			buf.append_format("VU0.{}+{}", COP2_REG_CTL[vi], offset);
		else
			buf.append_format("VU0.{}", COP2_REG_CTL[vi]);
	}
	else if (address >= A(&VU0.ACC) && address < A(&VU0.q))
	{
		const u32 offset = static_cast<u32>(address - A(&VU0.ACC));
		if (offset != 0)
			buf.append_format("VU0.ACC+{}", offset);
		else
			buf.append("VU0.ACC");
	}
	else if (address >= A(&VU0.q) && address < A(&VU0.idx))
	{
		const u32 offset = static_cast<u32>(address - A(&VU0.q)) % 16u;
		const char* reg = (address >= A(&VU0.p)) ? "p" : "q";
		if (offset != 0)
			buf.append_format("VU0.{}+{}", reg, offset);
		else
			buf.append_format("VU0.{}", reg);
	}
	else
	{
		return false;
	}

#undef A

	return true;
}

static ZyanStatus ZydisFormatterPrintDisplacement(const ZydisFormatter* formatter,
	ZydisFormatterBuffer* buffer, ZydisFormatterContext* context)
{
	u64 address = (u64)R5900_TEXTPTR + context->operand->mem.disp.value;
	bool did_print = false;
	SmallString buf;

	// hardcoded RTEXTPTR
	if (context->operand->mem.base == ZYDIS_REGISTER_RBX)
	{
		did_print = Address2Symbol(address, buf);
	}

	if (did_print)
	{
		ZYAN_CHECK(ZydisFormatterBufferAppend(buffer, ZYDIS_TOKEN_SYMBOL));
		ZyanString* string;
		ZYAN_CHECK(ZydisFormatterBufferGetString(buffer, &string));
		return ZyanStringAppendFormat(string, "-%s+&%s", "R5900_TEXTPTR", buf.c_str());
	}

	return s_old_print_disp(formatter, buffer, context);
}

static ZyanStatus ZydisFormatterPrintAddressAbsolute(const ZydisFormatter* formatter,
	ZydisFormatterBuffer* buffer, ZydisFormatterContext* context)
{
	ZyanU64 address;
	ZYAN_CHECK(ZydisCalcAbsoluteAddress(context->instruction, context->operand,
		context->runtime_address, &address));

	bool did_print = false;
	SmallString buf;

	did_print = Address2Symbol(address, buf);

	if (did_print)
	{
		ZYAN_CHECK(ZydisFormatterBufferAppend(buffer, ZYDIS_TOKEN_SYMBOL));
		ZyanString* string;
		ZYAN_CHECK(ZydisFormatterBufferGetString(buffer, &string));
		return ZyanStringAppendFormat(string, "&%s", buf.c_str());
	}

	return s_old_print_address(formatter, buffer, context);
}
#endif

void _eeFlushAllDirty()
{
	_flushXMMregs();
	_flushX86regs();

	// flush constants, do them all at once for slightly better codegen
	_flushConstRegs(false);
}

void _eeMoveGPRtoR(const xRegister32& to, int fromgpr, bool allow_preload)
{
	if (fromgpr == 0)
		xXOR(to, to);
	else if (GPR_IS_CONST1(fromgpr))
		xMOV(to, g_cpuConstRegs[fromgpr].UL[0]);
	else
	{
		int x86reg = _checkX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		int xmmreg = _checkXMMreg(XMMTYPE_GPRREG, fromgpr, MODE_READ);

		if (allow_preload && x86reg < 0 && xmmreg < 0)
		{
			if (EEINST_XMMUSEDTEST(fromgpr))
			{
				// Only the low 32/64 bits are needed here, so do not preload the whole register into an XMM: the
				// 16-byte load usually follows the 8-byte store that flushed it at the end of the previous block
				// and cannot be store-forwarded (about 12 cycles, on the address path of loads and stores).
				// The scalar load below forwards. Needs proper testing.
			}
			else if (EEINST_USEDTEST(fromgpr))
				x86reg = _allocX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		}

		if (x86reg >= 0)
			xMOV(to, xRegister32(x86reg));
		else if (xmmreg >= 0)
			xMOVD(to, xRegisterSSE(xmmreg));
		else
			xMOV(to, ptr[&cpuRegs.GPR.r[fromgpr].UL[0]]);
	}
}

void _eeMoveGPRtoR(const xRegister64& to, int fromgpr, bool allow_preload)
{
	if (fromgpr == 0)
		xXOR(xRegister32(to), xRegister32(to));
	else if (GPR_IS_CONST1(fromgpr))
		xMOV64(to, g_cpuConstRegs[fromgpr].UD[0]);
	else
	{
		int x86reg = _checkX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		int xmmreg = _checkXMMreg(XMMTYPE_GPRREG, fromgpr, MODE_READ);

		if (allow_preload && x86reg < 0 && xmmreg < 0)
		{
			if (EEINST_XMMUSEDTEST(fromgpr))
			{
				// Only the low 32/64 bits are needed here, so do not preload the whole register into an XMM: the
				// 16-byte load usually follows the 8-byte store that flushed it at the end of the previous block
				// and cannot be store-forwarded (about 12 cycles, on the address path of loads and stores).
				// The scalar load below forwards. Needs proper testing.
			}
			else if (EEINST_USEDTEST(fromgpr))
				x86reg = _allocX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		}

		if (x86reg >= 0)
			xMOV(to, xRegister64(x86reg));
		else if (xmmreg >= 0)
			xMOVD(to, xRegisterSSE(xmmreg));
		else
			xMOV(to, ptr32[&cpuRegs.GPR.r[fromgpr].UD[0]]);
	}
}

void _eeMoveGPRtoM(uptr to, int fromgpr)
{
	if (GPR_IS_CONST1(fromgpr))
		xMOV(ptr32[(u32*)(to)], g_cpuConstRegs[fromgpr].UL[0]);
	else
	{
		int x86reg = _checkX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		int xmmreg = _checkXMMreg(XMMTYPE_GPRREG, fromgpr, MODE_READ);

		if (x86reg < 0 && xmmreg < 0)
		{
			if (EEINST_XMMUSEDTEST(fromgpr))
			{
				// Only the low 32/64 bits are needed here, so do not preload the whole register into an XMM: the
				// 16-byte load usually follows the 8-byte store that flushed it at the end of the previous block
				// and cannot be store-forwarded (about 12 cycles, on the address path of loads and stores).
				// The scalar load below forwards. Needs proper testing.
			}
			else if (EEINST_USEDTEST(fromgpr))
				x86reg = _allocX86reg(X86TYPE_GPR, fromgpr, MODE_READ);
		}

		if (x86reg >= 0)
		{
			xMOV(ptr32[(void*)(to)], xRegister32(x86reg));
		}
		else if (xmmreg >= 0)
		{
			xMOVSS(ptr32[(void*)(to)], xRegisterSSE(xmmreg));
		}
		else
		{
			xMOV(eax, ptr32[&cpuRegs.GPR.r[fromgpr].UL[0]]);
			xMOV(ptr32[(void*)(to)], eax);
		}
	}
}

// Use this to call into interpreter functions that require an immediate branchtest
// to be done afterward (anything that throws an exception or enables interrupts, etc).
void recBranchCall(void (*func)())
{
	// In order to make sure a branch test is performed, the nextBranchCycle is set
	// to the current cpu cycle.

	xMOV(rax, ptr64[&cpuRegs.cycle]);
	xMOV(ptr64[&cpuRegs.nextEventCycle], rax);

	recCall(func);
	g_branch = 2;
}

void recCall(void (*func)())
{
	iFlushCall(FLUSH_INTERPRETER);
	xFastCall((void*)func);
}

// =====================================================================================================
//  R5900 Dispatchers
// =====================================================================================================

static void recRecompile(const u32 startpc);
static void dyna_block_discard(u32 start, u32 sz);
static void dyna_page_reset(u32 start, u32 sz);
static void recError(u32 error);
static void ClearRecLUT(BASEBLOCK* base, int memsize);

static void recMapFullTLBPage(u32 address)
{
	const u32 page = address >> 16;
	if (s_full_tlb_rec_pages.find(page) != s_full_tlb_rec_pages.end())
		return;

	auto blocks = std::make_unique<BASEBLOCK[]>(_64kb / 4);
	ClearRecLUT(blocks.get(), _64kb);
	recLUT[page] = reinterpret_cast<uptr>(blocks.get()) -
	               static_cast<uptr>(page) * (_64kb / 4) * sizeof(BASEBLOCK);
	s_full_tlb_rec_pages.emplace(page, std::move(blocks));
}

static const void* DispatcherEvent = nullptr;
static const void* DispatcherReg = nullptr;
static const void* JITCompile = nullptr;
static const void* EnterRecompiledCode = nullptr;
static const void* DispatchBlockDiscard = nullptr;
static const void* DispatchPageReset = nullptr;
static const void* UnmappedRecLUTPage = nullptr;

static void recEventTest()
{
	_cpuEventTest_Shared();

	if (FullTLBStats::g_enabled)
	{
		FullTLBStats::Add(FullTLBStats::EventTests);
		FullTLBStats::MaybeReport();
	}

	if (eeRecExitRequested)
	{
		eeRecExitRequested = false;
		recExitExecution();
	}
}

// The address for all cleared blocks.  It recompiles the current pc and then
// dispatches to the recompiled block address.
static const void* _DynGen_JITCompile()
{
	pxAssertMsg(DispatcherReg != NULL, "Please compile the DispatcherReg subroutine *before* JITComple.  Thanks.");

	u8* retval = xGetAlignedCallTarget();

	xFastCall((const void*)recRecompile, ptr32[&cpuRegs.pc]);

	// C equivalent:
	// u32 addr = cpuRegs.pc;
	// void(**base)() = (void(**)())recLUT[addr >> 16];
	// base[addr >> 2]();
	xMOV(eax, ptr[&cpuRegs.pc]);
	xMOV(edx, eax);
	xSHR(eax, 16);
	xMOV(rcx, ptrNative[xComplexAddress(rcx, recLUT, rax * wordsize)]);
	xJMP(ptrNative[rdx * (wordsize / 4) + rcx]);

	return retval;
}

// called when jumping to variable pc address
static const void* _DynGen_DispatcherReg()
{
	u8* retval = xGetPtr(); // fallthrough target, can't align it!

	// C equivalent:
	// u32 addr = cpuRegs.pc;
	// void(**base)() = (void(**)())recLUT[addr >> 16];
	// base[addr >> 2]();
	xMOV(eax, ptr[&cpuRegs.pc]);
	xMOV(edx, eax);
	xSHR(eax, 16);
	xMOV(rcx, ptrNative[xComplexAddress(rcx, recLUT, rax * wordsize)]);
	xJMP(ptrNative[rdx * (wordsize / 4) + rcx]);

	return retval;
}

static const void* _DynGen_DispatcherEvent()
{
	u8* retval = xGetPtr();

	xFastCall((const void*)recEventTest);

	return retval;
}

static const void* _DynGen_EnterRecompiledCode()
{
	pxAssertMsg(DispatcherReg, "Dynamically generated dispatchers are required prior to generating EnterRecompiledCode!");

	u8* retval = xGetAlignedCallTarget();

#ifdef ENABLE_VTUNE
	xScopedStackFrame frame(true, true);
#else
#ifdef _WIN32
	// Shadow space for Win32
	static constexpr u32 stack_size = 32 + 8;
#else
	// Stack still needs to be aligned
	static constexpr u32 stack_size = 8;
#endif

	// We never return through this function, instead we fastjmp() out.
	// So we don't need to worry about preserving callee-saved registers, but we do need to align the stack.
	xSUB(rsp, stack_size);

	if (u8* ptr = xGetTextPtr())
		xLoadFarAddr(RTEXTPTR, ptr);
#endif

	if (CHECK_FASTMEM || EmuConfig.Cpu.IsFullTLBKsegFastmemEnabled())
		xMOV(RFASTMEMBASE, ptrNative[&vtlb_private::vtlbdata.fastmem_base]);

	xJMP(DispatcherReg);

	return retval;
}

static const void* _DynGen_DispatchBlockDiscard()
{
	u8* retval = xGetPtr();
	xFastCall((const void*)dyna_block_discard);
	// A stale Full-TLB block can otherwise discard and redispatch forever without
	// observing a VM shutdown request. Discards are rare, so always test events here.
	xJMP(DispatcherEvent);
	return retval;
}

static const void* _DynGen_DispatchPageReset()
{
	u8* retval = xGetPtr();
	xFastCall((const void*)dyna_page_reset);
	xJMP(DispatcherReg);
	return retval;
}

static const void* _DynGen_UnmappedRecLUTPage()
{
	u8* retval = xGetPtr();
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		xFastCall((const void*)recMapFullTLBPage, ptr32[&cpuRegs.pc]);
		xJMP(DispatcherEvent);
	}
	else
	{
		xFastCall((const void*)recError, 0);
	}
	return retval;
}

static void _DynGen_Dispatchers()
{
	const u8* start = xGetAlignedCallTarget();

	// Place the EventTest and DispatcherReg stuff at the top, because they get called the
	// most and stand to benefit from strong alignment and direct referencing.
	DispatcherEvent = _DynGen_DispatcherEvent();
	DispatcherReg = _DynGen_DispatcherReg();

	JITCompile = _DynGen_JITCompile();
	EnterRecompiledCode = _DynGen_EnterRecompiledCode();
	DispatchBlockDiscard = _DynGen_DispatchBlockDiscard();
	DispatchPageReset = _DynGen_DispatchPageReset();
	UnmappedRecLUTPage = _DynGen_UnmappedRecLUTPage();

	recBlocks.SetJITCompile(JITCompile);

	Perf::any.Register(start, static_cast<u32>(xGetPtr() - start), "EE Dispatcher");
}


//////////////////////////////////////////////////////////////////////////////////////////
//

static void recError(u32 error)
{
	switch (error)
	{
		case 0:
			Host::ReportErrorAsync("R5900 Exception", fmt::format("Jump to unmapped recLUT page (PC: 0x{:08x})", cpuRegs.pc));
			break;
		case 1:
			Host::ReportErrorAsync("R5900 Exception", fmt::format("Jump to unaligned address (PC: 0x{:08x})", cpuRegs.pc));
			break;
	}

	VMManager::SetPaused(true);
	recExitExecution();
}

static __ri void ClearRecLUT(BASEBLOCK* base, int memsize)
{
	for (int i = 0; i < memsize / 4; i++)
		base[i].SetFnptr((uptr)JITCompile);
}

static void recReserveRAM()
{
	// One entry per possible call target
	recLutEntries = (Ps2MemSize::ExposedRam + Ps2MemSize::Rom + Ps2MemSize::Rom1 + Ps2MemSize::Rom2) / 4;

	if (recRAMCopy.size() != Ps2MemSize::ExposedRam)
		recRAMCopy.resize(Ps2MemSize::ExposedRam);

	if (recLutReserve_RAM.size() != recLutEntries)
		recLutReserve_RAM.resize(recLutEntries);

	// Allocate one LUT page of memory for unmapped pages to reference
	recLutUnmapped.resize(_64kb / 4);

	BASEBLOCK* basepos = recLutReserve_RAM.data();
	recRAM = basepos;
	basepos += (Ps2MemSize::ExposedRam / 4);
	recROM = basepos;
	basepos += (Ps2MemSize::Rom / 4);
	recROM1 = basepos;
	basepos += (Ps2MemSize::Rom1 / 4);
	recROM2 = basepos;
	basepos += (Ps2MemSize::Rom2 / 4);

	BASEBLOCK* unmapped = recLutUnmapped.data();
	for (int i = 0; i < 0x10000; i++)
	{
		recLUT_SetPage(recLUT, hwLUT, unmapped, i, 0, 0);
	}

	for (int i = 0x0000; i < (int)(Ps2MemSize::ExposedRam / 0x10000); i++)
	{
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0x0000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0x2000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0x3000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0x8000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0xa000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0xb000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0xc000, i, i);
		recLUT_SetPage(recLUT, hwLUT, recRAM, 0xd000, i, i);
	}

	for (int i = 0x1fc0; i < 0x2000; i++)
	{
		recLUT_SetPage(recLUT, hwLUT, recROM, 0x0000, i, i - 0x1fc0);
		recLUT_SetPage(recLUT, hwLUT, recROM, 0x8000, i, i - 0x1fc0);
		recLUT_SetPage(recLUT, hwLUT, recROM, 0xa000, i, i - 0x1fc0);
	}

	for (int i = 0x1e00; i < 0x1e40; i++)
	{
		recLUT_SetPage(recLUT, hwLUT, recROM1, 0x0000, i, i - 0x1e00);
		recLUT_SetPage(recLUT, hwLUT, recROM1, 0x8000, i, i - 0x1e00);
		recLUT_SetPage(recLUT, hwLUT, recROM1, 0xa000, i, i - 0x1e00);
	}

	for (int i = 0x1e40; i < 0x1e80; i++)
	{
		recLUT_SetPage(recLUT, hwLUT, recROM2, 0x0000, i, i - 0x1e40);
		recLUT_SetPage(recLUT, hwLUT, recROM2, 0x8000, i, i - 0x1e40);
		recLUT_SetPage(recLUT, hwLUT, recROM2, 0xa000, i, i - 0x1e40);
	}
}

static void recReserve()
{
	recPtr = SysMemory::GetEERec();
	recPtrEnd = SysMemory::GetEERecEnd() - _64kb;
	recReserveRAM();

	pxAssertRel(!s_pInstCache, "InstCache not allocated");
	s_nInstCacheSize = 128;
	s_pInstCache = (EEINST*)malloc(sizeof(EEINST) * s_nInstCacheSize);
	if (!s_pInstCache)
		pxFailRel("Failed to allocate R5900 InstCache array");
}

alignas(16) static u16 manual_page[Ps2MemSize::TotalRam >> 12];
alignas(16) static u8 manual_counter[Ps2MemSize::TotalRam >> 12];

////////////////////////////////////////////////////
namespace
{
	// Runtime state for a Full TLB block-entry guard. The JIT compares the raw context first;
	// the helpers below decide on a mismatch whether the block is still valid (needs proper
	// testing with broader Linux workloads).
	struct FullTLBFetchGuard;

	// The JIT compares the raw context with the last context this block was validated in, and
	// publishes that context's translation keys. The helper revalidates on a mismatch and
	// updates these fields, so a block shared by two processes costs one helper call per
	// switch instead of a recompile.
	struct FullTLBContextGuard
	{
		u32 raw_status; // Status & 0x1e last validated
		u32 config_key; // fixed: compile-time decisions depend on it
		u32 asid; // EntryHi ASID last validated
		u32 translation_keys[2]; // published to EEMemory::g_recompilerJitContextKeys
		u32 status_key; // fixed: EEMmu::TranslationStatusKey() at compile time
		FullTLBFetchGuard* fetch_guards[2]; // TLB-translated fetch pages
	};

	struct FullTLBFetchGuard
	{
		const u32* generation_address;
		u32 generation;
		u32 virtual_page;
		u32 physical_page;
		EEMmu::Target target;
		u8 cache_mode;
	};

	static_assert(offsetof(FullTLBFetchGuard, generation_address) == 0, "the JIT loads it through [rax]");

	// Pointers into these are baked into JIT code, so they live until the next JIT reset.
	std::deque<FullTLBContextGuard> s_full_tlb_context_guards;
	std::deque<FullTLBFetchGuard> s_full_tlb_fetch_guards;
	FullTLBContextGuard* s_full_tlb_current_context_guard = nullptr;
} // namespace

static u8* s_ee_rec_dispatchers_end = nullptr;

// Expected guest words for the AVX2 block-entry content check. A static array so the JIT can
// address it RIP-relative like other emulator globals; generated code that points into it is
// discarded by recResetRaw(), which also rewinds the arena.
static constexpr u32 CODE_CHECK_ARENA_WORDS = 1u << 20; // 4 MiB
alignas(32) static u32 s_code_check_expected[CODE_CHECK_ARENA_WORDS];
static u32 s_code_check_expected_used = 0;

// The generated code embeds Site pointers. Keep even invalidated sites alive until
// the entire code cache is retired (an SMC store can invalidate its own block).
static std::deque<EETier::Site> s_tier_sites;
static std::unordered_map<u32, EETier::Plan> s_tier_pending;
static EETier::Plan s_tier_plan;
static bool s_tier_enabled = false;

// Experiment: compile a conditional branch and the block after it as one, so that
// the fallthrough edge keeps host registers and constants. The range stays
// contiguous, so invalidation works as for any block. Needs proper testing.
static bool s_join_enabled = false;
static bool s_join_defer = false;
static bool s_join_measure = false;
static bool s_join_force_exit = false;
static struct
{
	u64 entries, continued, exits, dirty, bytes;
} s_join_stats{};
static u32 s_join_pc = 0; // Start of the joined second block, 0 once it is reached.
static u32 s_join_segment = 0; // Start of the part being compiled.
static u32 s_join_count = 0;
static struct
{
	decltype(x86regs) x86;
	decltype(xmmregs) xmm;
	decltype(g_cpuConstRegs) consts;
	u32 has_const;
	u32 flushed_const;
} s_join_state;
static u32 s_tier_direct = 0;
static u32 s_tier_generic = 0;
static u32 s_tier_deopts = 0;
static bool s_carry_enabled = false;
static bool s_ir_enabled = false;
static int s_ir_diag = -1;
static u32 s_ir_input = 0, s_ir_output = 0, s_ir_bytes = 0;
static EECarry::Links s_carry_links;
static u8* recCarryAdapter(u32 from, u32 to, u8* body, u32 live_in);
static std::deque<u32> s_carry_counts;
static u32 s_carry_blocks = 0;

// Measurement only (PCSX2_EE_TIER_COUNT=1): execution counts of the carry paths.
// Nothing is emitted when it is off. Needs proper testing on real games.
enum : u32
{
	CountEntry, // Entries through the block's own entry point.
	CountBody, // Carry blocks: all executions, including linked entries.
	CountEvent, // Carry blocks: exits to the event test.
	CountSpill, // Carry blocks: exits which wrote the registers back.
	CountExit0, // Other blocks: exits to the first and second static target.
	CountExit1,
	CountSlots,
};
struct CountRecord
{
	u32 pc;
	u32 size;
	u32 reasons;
	bool carry;
	u32 detail; // EECarry::Detail and the gate bits below.
	u32 target[2] = {}; // Static exit targets, 0 if unused.
	u32 loop_words[16] = {}; // Instructions of a block which branches to itself.
	u32 terminator = 0; // Instruction before the delay slot, to tell the kind of exit.
};
enum : u32
{
	GateOutsideRam = 1 << 16,
	GatePageCross = 1 << 17,
	GateGameFix = 1 << 18,
	GateWaitLoop = 1 << 19,
	GatePatches = 1 << 20,
	GateBreakpoint = 1 << 21,
	GateSplit = 1 << 22, // Block split before an existing block or at a page end.
	GateSkipped = 1 << 23, // Replaced by a speed hack.
	GateHook = 1 << 24, // Entry hook or manual code check.
};
static constexpr u32 COUNT_RECORDS = 1u << 17;
static u64 s_exec_counts[COUNT_RECORDS][CountSlots]; // RIP-relative from JIT code.
static u64 s_adapter_count = 0;
static std::vector<CountRecord> s_count_records; // One per compilation.
static u32 s_count_dropped = 0;
static bool s_count_enabled = false;
static s32 s_count_record = -1;
// Where recTryCarry() expects the emitter: the block start, or just past the counter.
static const u8* s_count_start = nullptr;

static void recCount(u32 slot)
{
	if (s_count_record >= 0)
		xADD(ptr64[&s_exec_counts[s_count_record][slot]], 1);
}

// Counts a static exit. Flags must be dead at the call site.
static void recCountExit(u32 target)
{
	if (s_count_record < 0)
		return;
	CountRecord& record = s_count_records[s_count_record];
	for (u32 i = 0; i < 2; i++)
	{
		if (!record.target[i] || record.target[i] == target)
		{
			record.target[i] = target;
			recCount(CountExit0 + i);
			if (const void* word = PSM(s_nEndBlock - 8))
				std::memcpy(&record.terminator, word, sizeof(u32));
			const void* words = PSM(s_pCurBlockEx->startpc);
			if (HWADDR(target) == record.pc && words)
			{
				const u32 size = std::min<u32>((HWADDR(s_nEndBlock) - record.pc) / 4, std::size(record.loop_words));
				std::memcpy(record.loop_words, words, size * sizeof(u32));
			}
			return;
		}
	}
}

enum class ExitKind
{
	Conditional,
	Likely,
	Jump,
	Split, // No branch: the block was cut short.
};

static ExitKind recClassifyExit(u32 word)
{
	const u32 op = word >> 26;
	const u32 rs = (word >> 21) & 0x1f;
	const u32 rt = (word >> 16) & 0x1f;
	if (op == 2 || op == 3)
		return ExitKind::Jump;
	if ((op >= 4 && op <= 7) || (op == 1 && (rt & 0xe) == 0))
		return ExitKind::Conditional;
	if ((op >= 20 && op <= 23) || (op == 1 && (rt & 0xe) == 2))
		return ExitKind::Likely;
	if (op == 1 && (rt & 0xc) == 0x10)
		return (rt & 2) ? ExitKind::Likely : ExitKind::Conditional;
	if (op >= 16 && op <= 18 && rs == 8)
		return (rt & 2) ? ExitKind::Likely : ExitKind::Conditional;
	return ExitKind::Split;
}

// How often execution leaves a block along one heavily used static edge: the
// upper bound of what joining two blocks could remove. Needs proper testing.
static void recReportEdges(u64 executions)
{
	std::map<std::pair<u32, u32>, u64> edges;
	std::map<u32, u64> exits;
	for (size_t i = 0; i < s_count_records.size(); i++)
	{
		const CountRecord& record = s_count_records[i];
		for (u32 side = 0; side < 2; side++)
		{
			const u64 count = s_exec_counts[i][CountExit0 + side];
			if (!count)
				continue;
			edges[{record.pc, HWADDR(record.target[side])}] += count;
			exits[record.pc] += count;
		}
	}

	// Blocks branching to themselves, split by whether the wait loop hack sees them.
	u64 self = 0, self_insts = 0, wait = 0, wait_insts = 0;
	std::map<u32, std::pair<u64, size_t>> loops;
	for (size_t i = 0; i < s_count_records.size(); i++)
	{
		const CountRecord& record = s_count_records[i];
		for (u32 side = 0; side < 2; side++)
		{
			const u64 count = s_exec_counts[i][CountExit0 + side];
			if (!count || HWADDR(record.target[side]) != record.pc)
				continue;
			const bool waits = (record.detail & GateWaitLoop) != 0;
			(waits ? wait : self) += count;
			(waits ? wait_insts : self_insts) += count * record.size;
			if (!waits)
			{
				auto& loop = loops[record.pc];
				loop.first += count;
				loop.second = i;
			}
		}
	}
	Console.WriteLn("[EE Count] self executions=%llu insts=%llu waitloop_executions=%llu waitloop_insts=%llu",
		static_cast<unsigned long long>(self), static_cast<unsigned long long>(self_insts),
		static_cast<unsigned long long>(wait), static_cast<unsigned long long>(wait_insts));
	std::vector<std::pair<u32, std::pair<u64, size_t>>> hot(loops.begin(), loops.end());
	const size_t hot_top = std::min<size_t>(hot.size(), 8);
	std::partial_sort(hot.begin(), hot.begin() + hot_top, hot.end(),
		[](const auto& a, const auto& b) { return a.second.first > b.second.first; });
	for (size_t i = 0; i < hot_top; i++)
	{
		const CountRecord& record = s_count_records[hot[i].second.second];
		std::string words;
		for (u32 j = 0; j < std::min<u32>(record.size, std::size(record.loop_words)); j++)
			words += fmt::format(" {:08x}", record.loop_words[j]);
		Console.WriteLn("[EE Count] loop pc=%08x count=%llu size=%u words=%s", hot[i].first,
			static_cast<unsigned long long>(hot[i].second.first), record.size, words.c_str());
	}

	u64 total = 0, biased = 0, biased_same_page = 0, biased_self = 0;
	for (const auto& [source, count] : exits)
		total += count;
	for (const auto& [edge, count] : edges)
	{
		if (count * 100 < exits[edge.first] * 95)
			continue;
		biased += count;
		if (edge.first == edge.second)
			biased_self += count;
		if ((edge.first >> 12) == (edge.second >> 12) && edge.first != edge.second)
			biased_same_page += count;
	}
	Console.WriteLn("[EE Count] exits executions=%llu static=%llu biased=%llu biased_same_page=%llu biased_self=%llu",
		static_cast<unsigned long long>(executions), static_cast<unsigned long long>(total),
		static_cast<unsigned long long>(biased), static_cast<unsigned long long>(biased_same_page),
		static_cast<unsigned long long>(biased_self));

	// Which of those edges a join could follow. A fallthrough successor keeps the
	// joined block one contiguous range; any other successor does not.
	std::unordered_set<u32> self_loops;
	for (const auto& [edge, count] : edges)
	{
		if (edge.first == edge.second)
			self_loops.insert(edge.first);
	}
	u64 fall = 0, fall_biased = 0, taken_biased = 0, jump_biased = 0, split_biased = 0, likely_biased = 0;
	for (size_t i = 0; i < s_count_records.size(); i++)
	{
		const CountRecord& record = s_count_records[i];
		const ExitKind kind = recClassifyExit(record.terminator);
		for (u32 side = 0; side < 2; side++)
		{
			const u64 count = s_exec_counts[i][CountExit0 + side];
			const u32 target = HWADDR(record.target[side]);
			if (!count || self_loops.count(record.pc) || self_loops.count(target) || (record.pc >> 12) != (target >> 12))
				continue;
			const bool fallthrough = target == record.pc + record.size * 4;
			const bool biased_edge = count * 100 >= exits[record.pc] * 95;
			if (kind == ExitKind::Conditional && fallthrough)
			{
				fall += count;
				fall_biased += biased_edge ? count : 0;
			}
			else if (biased_edge)
			{
				(kind == ExitKind::Conditional ? taken_biased :
					kind == ExitKind::Jump     ? jump_biased :
					kind == ExitKind::Likely   ? likely_biased :
												 split_biased) += count;
			}
		}
	}
	Console.WriteLn("[EE Count] shape fall=%llu fall_biased=%llu taken_biased=%llu jump_biased=%llu split_biased=%llu likely_biased=%llu",
		static_cast<unsigned long long>(fall), static_cast<unsigned long long>(fall_biased),
		static_cast<unsigned long long>(taken_biased), static_cast<unsigned long long>(jump_biased),
		static_cast<unsigned long long>(split_biased), static_cast<unsigned long long>(likely_biased));

	std::vector<std::pair<std::pair<u32, u32>, u64>> sorted(edges.begin(), edges.end());
	const size_t top = std::min<size_t>(sorted.size(), 32);
	std::partial_sort(sorted.begin(), sorted.begin() + top, sorted.end(),
		[](const auto& a, const auto& b) { return a.second > b.second; });
	for (size_t i = 0; i < top; i++)
		Console.WriteLn("[EE Count] edge from=%08x to=%08x count=%llu", sorted[i].first.first, sorted[i].first.second,
			static_cast<unsigned long long>(sorted[i].second));
}

static void recReportCounts()
{
	if (s_count_records.empty())
		return;

	struct Block
	{
		u64 executions = 0;
		u32 reasons = 0;
		bool carry = false;
	};
	std::unordered_map<u32, Block> blocks;
	u64 totals[CountSlots] = {};
	u64 normal = 0, weight = 0;
	u64 by_reason[32] = {}, by_reason_insts[32] = {};
	std::map<std::pair<u32, u32>, std::pair<u64, u64>> combos;
	for (size_t i = 0; i < s_count_records.size(); i++)
	{
		const CountRecord& record = s_count_records[i];
		const u64* counts = s_exec_counts[i];
		const u64 executions = counts[record.carry ? CountBody : CountEntry];
		for (u32 slot = 0; slot < CountSlots; slot++)
			totals[slot] += (record.carry || slot != CountEntry) ? counts[slot] : 0;
		if (!record.carry)
			normal += executions;
		weight += executions;
		by_reason[record.reasons] += executions;
		by_reason_insts[record.reasons] += executions * record.size;
		if (executions)
		{
			auto& combo = combos[{record.reasons, record.detail}];
			combo.first += executions;
			combo.second += executions * record.size;
		}
		Block& block = blocks[record.pc];
		block.executions += executions;
		block.reasons = record.reasons;
		block.carry |= record.carry;
	}

	Console.WriteLn("[EE Count] records=%zu dropped=%u executions=%llu normal=%llu carry_entry=%llu carry_body=%llu "
					"event=%llu spill=%llu adapter=%llu",
		s_count_records.size(), s_count_dropped, static_cast<unsigned long long>(weight),
		static_cast<unsigned long long>(normal), static_cast<unsigned long long>(totals[CountEntry]),
		static_cast<unsigned long long>(totals[CountBody]), static_cast<unsigned long long>(totals[CountEvent]),
		static_cast<unsigned long long>(totals[CountSpill]), static_cast<unsigned long long>(s_adapter_count));
	// Mask bits: 1 memory, 2 delay slot, 4 GPR count, 8 other, 16 recompiler gate; 0 is eligible.
	// With the gate bit the others say what else would still reject the block.
	for (u32 reasons = 0; reasons < 32; reasons++)
	{
		if (by_reason[reasons])
			Console.WriteLn("[EE Count] reasons=%u executions=%llu insts=%llu", reasons,
				static_cast<unsigned long long>(by_reason[reasons]), static_cast<unsigned long long>(by_reason_insts[reasons]));
	}

	recReportEdges(weight);

	// For offline analysis of which extensions would unlock the most.
	for (const auto& [key, value] : combos)
		Console.WriteLn("[EE Count] combo reasons=%u detail=%u executions=%llu insts=%llu", key.first, key.second,
			static_cast<unsigned long long>(value.first), static_cast<unsigned long long>(value.second));

	std::vector<std::pair<u32, Block>> sorted(blocks.begin(), blocks.end());
	const size_t top = std::min<size_t>(sorted.size(), 32);
	std::partial_sort(sorted.begin(), sorted.begin() + top, sorted.end(),
		[](const auto& a, const auto& b) { return a.second.executions > b.second.executions; });
	for (size_t i = 0; i < top; i++)
		Console.WriteLn("[EE Count] pc=%08x executions=%llu reasons=%u carry=%d", sorted[i].first,
			static_cast<unsigned long long>(sorted[i].second.executions), sorted[i].second.reasons, sorted[i].second.carry);
}

static bool recAtJoinBranch()
{
	// pc is after the delay slot, or at it when the slot is about to be recompiled.
	return s_join_pc && (pc == s_join_pc || pc + 4 == s_join_pc);
}

void recFlushBranchDirty(int memory_gpr)
{
	if (!s_join_defer || !recAtJoinBranch())
		_eeFlushAllDirty();
	else if (memory_gpr >= 0)
		_deleteGPRtoXMMreg(memory_gpr, DELETE_REG_FLUSH);
}

void recSaveBranchPoint()
{
	if (!recAtJoinBranch())
		return;
	std::memcpy(s_join_state.x86, x86regs, sizeof(x86regs));
	std::memcpy(s_join_state.xmm, xmmregs, sizeof(xmmregs));
	std::memcpy(s_join_state.consts, g_cpuConstRegs, sizeof(g_cpuConstRegs));
	s_join_state.has_const = g_cpuHasConstReg;
	s_join_state.flushed_const = g_cpuFlushedConstReg;
}

// The taken exit freed every allocation; the fallthrough still has them.
void recRestoreBranchPoint()
{
	if (!recAtJoinBranch())
		return;
	std::memcpy(x86regs, s_join_state.x86, sizeof(x86regs));
	std::memcpy(xmmregs, s_join_state.xmm, sizeof(xmmregs));
	std::memcpy(g_cpuConstRegs, s_join_state.consts, sizeof(g_cpuConstRegs));
	g_cpuHasConstReg = s_join_state.has_const;
	g_cpuFlushedConstReg = s_join_state.flushed_const;
}

void recBranchNotTaken()
{
	if (!s_join_pc || pc != s_join_pc)
	{
		SetBranchImm(pc);
		return;
	}

	if (!s_join_defer)
		_eeFlushAllDirty();
	if (x86regs[rax.GetId()].inuse)
		_freeX86reg(rax.GetId());
	xMOV(rax, ptr64[&cpuRegs.cycle]);
	xADD(rax, scaleblockcycles());
	xMOV(ptr64[&cpuRegs.cycle], rax);
	xSUB(rax, ptr64[&cpuRegs.nextEventCycle]);
	// Exercise the same writeback path on every fallthrough in diagnostic
	// runs. Recheck the real deadline after flushing, which can clobber rax.
	if (s_join_force_exit)
		xXOR(eax, eax);
	xForwardJS32 proceed;
	if (s_join_defer)
	{
		// The taken exit already consumed its snapshot. Preserve the post-slot
		// mappings and dirty bits across emission of the event-only stores.
		recSaveBranchPoint();
		_eeFlushAllDirty();
		recRestoreBranchPoint();
	}
	if (s_join_measure)
		xADD(ptr64[&s_join_stats.exits], 1);
	xMOV(ptr32[&cpuRegs.pc], pc);
	if (s_join_force_exit)
	{
		xMOV(rax, ptr64[&cpuRegs.cycle]);
		xSUB(rax, ptr64[&cpuRegs.nextEventCycle]);
		xJS(DispatcherReg);
	}
	xJMP((void*)DispatcherEvent);
	proceed.SetTarget();
	if (s_join_measure)
	{
		// Pending mappings, not a net store count: a later eviction may
		// still write the same register before the next guest definition.
		int dirty = std::popcount(g_cpuHasConstReg & ~g_cpuFlushedConstReg & ~1u);
		for (const auto& reg : x86regs)
			dirty += reg.inuse && (reg.mode & MODE_WRITE);
		for (const auto& reg : xmmregs)
			dirty += reg.inuse && (reg.mode & MODE_WRITE);
		xADD(ptr64[&s_join_stats.continued], 1);
		if (dirty)
			xADD(ptr64[&s_join_stats.dirty], dirty);
	}

	// From here the second block starts as it would on its own.
	g_branch = 0;
	s_nBlockCycles = 0;
	s_nBlockInterlocked = false;
	s_join_segment = pc;
	s_join_pc = 0;
	s_join_count++;
}

static void recResetTiers()
{
	recReportCounts();
	if (s_join_count)
		Console.WriteLn("[EE Join] joined=%u", s_join_count);
	if (s_join_measure && s_join_stats.entries)
		Console.WriteLn("[EE Join Stats] entries=%llu continued=%llu exits=%llu dirty=%llu bytes=%llu",
			static_cast<unsigned long long>(s_join_stats.entries), static_cast<unsigned long long>(s_join_stats.continued),
			static_cast<unsigned long long>(s_join_stats.exits), static_cast<unsigned long long>(s_join_stats.dirty),
			static_cast<unsigned long long>(s_join_stats.bytes));
	s_join_stats = {};
	s_join_count = 0;
	std::memset(s_exec_counts, 0, s_count_records.size() * sizeof(s_exec_counts[0]));
	s_count_records.clear();
	s_count_record = -1;
	s_count_dropped = 0;
	s_adapter_count = 0;
	if (s_ir_input)
		Console.WriteLn("[EE IR] input=%u output=%u body_bytes=%u", s_ir_input, s_ir_output, s_ir_bytes);
	s_ir_input = s_ir_output = s_ir_bytes = 0;
	if (!s_carry_counts.empty())
		Console.WriteLn("[EE Carry] candidates=%zu compiled=%u links=%u adapted=%u", s_carry_counts.size(), s_carry_blocks,
			s_carry_links.linked, s_carry_links.adapted);
	s_carry_links = {};
	s_carry_counts.clear();
	s_carry_blocks = 0;
	if (!s_tier_sites.empty())
		Console.WriteLn("[EE Tiered] sites=%zu direct=%u generic=%u deopts=%u", s_tier_sites.size(),
			s_tier_direct, s_tier_generic, s_tier_deopts);
	s_tier_direct = s_tier_generic = s_tier_deopts = 0;
	s_tier_sites.clear();
	s_tier_pending.clear();
}

static void recResetRaw()
{
	recResetTiers();
	// Tier 4 unless overridden; PCSX2_EE_TIERED=0 turns tiering off.
	// Only tested on Windows so far; needs proper testing elsewhere.
	const char* tier_env = std::getenv("PCSX2_EE_TIERED");
	const char* tier = (tier_env && tier_env[0]) ? tier_env : "4";
	s_tier_enabled = tier[0] >= '1' && tier[0] <= '4' && !tier[1] && !EmuConfig.Cpu.EnableExperimentalEETLB;
	s_carry_enabled = s_tier_enabled && tier[0] >= '2';
	s_ir_enabled = s_carry_enabled && tier[0] == '4';
	const char* ir_diag = std::getenv("PCSX2_EE_IR_DIAG");
	s_ir_diag = s_ir_enabled && ir_diag && ir_diag[0] >= '0' && ir_diag[0] <= '3' && !ir_diag[1] ? ir_diag[0] - '0' : -1;
	if (s_carry_enabled && tier[0] >= '3')
		s_carry_links.adapt = recCarryAdapter;
	const char* count = std::getenv("PCSX2_EE_TIER_COUNT");
	s_count_enabled = count && count[0] == '1' && !count[1] && !EmuConfig.Cpu.EnableExperimentalEETLB;

	// Off while counting, whose records describe single blocks, and with the hacks
	// that look at where a block starts or ends.
	const char* join = std::getenv("PCSX2_EE_JOIN");
	s_join_defer = join && join[0] == '2' && !join[1];
	s_join_enabled = (s_join_defer || (join && join[0] == '1' && !join[1])) && !s_count_enabled && !EmuConfig.Cpu.EnableExperimentalEETLB &&
	                 !EmuConfig.Gamefixes.GoemonTlbHack && !CHECK_SKIPMPEGHACK;
	const char* diag = std::getenv("PCSX2_EE_JOIN_DIAG");
	s_join_force_exit = s_join_enabled && diag && std::strcmp(diag, "force") == 0;
	s_join_measure = !s_count_enabled && !EmuConfig.Cpu.EnableExperimentalEETLB &&
		(s_join_force_exit || (diag && std::strcmp(diag, "count") == 0));
	if (!EmuConfig.Cpu.EnableExperimentalEETLB)
		Console.WriteLn(Color_StrongBlack, "EE/iR5900 Recompiler Reset");
	FullTLBStats::Add(FullTLBStats::JitResets);

	if (CHECK_EXTRAMEM != extraRam)
	{
		recReserveRAM();
		extraRam = !extraRam;
	}

	EE::Profiler.Reset();

	xSetTextPtr(R5900_TEXTPTR);
	xSetPtr(SysMemory::GetEERec());
	_DynGen_Dispatchers();
	vtlb_DynGenDispatchers();
	R5900::Dynarec::OpcodeImpl::COP1::GenerateSoftFloatKernels();
	recPtr = xGetPtr();
	s_ee_rec_dispatchers_end = recPtr;

	s_full_tlb_context_guards.clear();
	s_full_tlb_fetch_guards.clear();
	s_full_tlb_current_context_guard = nullptr;
	s_code_check_expected_used = 0;
	EEMemory::UpdateRecompilerJitContextKeys();

	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		s_full_tlb_rec_pages.clear();
		BASEBLOCK* unmapped = recLutUnmapped.data();
		for (u32 i = 0; i < _64kb; i++)
			recLUT_SetPage(recLUT, hwLUT, unmapped, i, 0, 0);
		s_rec_lut_uses_full_tlb = true;
	}
	else
	{
		if (s_rec_lut_uses_full_tlb)
			recReserveRAM();
		ClearRecLUT(recLutReserve_RAM.data(),
			Ps2MemSize::ExposedRam + Ps2MemSize::Rom + Ps2MemSize::Rom1 + Ps2MemSize::Rom2);
		s_rec_lut_uses_full_tlb = false;
	}

	for (int i = 0; i < _64kb / 4; i++)
		recLutUnmapped.data()[i].SetFnptr((uptr)UnmappedRecLUTPage);

	recRAMCopy.fill(0);

	maxrecmem = 0;

	if (s_pInstCache)
		memset(s_pInstCache, 0, sizeof(EEINST) * s_nInstCacheSize);

	recBlocks.Reset();
	vtlb_ClearLoadStoreInfo();

	g_branch = 0;
	g_resetEeScalingStats = true;

	memset(manual_page, 0, sizeof(manual_page));
	memset(manual_counter, 0, sizeof(manual_counter));
}

void recShutdown()
{
	recResetTiers();
	s_full_tlb_rec_pages.clear();
	s_rec_lut_uses_full_tlb = false;
	recRAMCopy.deallocate();
	recLutReserve_RAM.deallocate();

	recBlocks.Reset();

	recRAM = recROM = recROM1 = recROM2 = nullptr;

	safe_free(s_pInstCache);
	s_nInstCacheSize = 0;

	recPtr = nullptr;
	recPtrEnd = nullptr;
}

void recStep()
{
}

static fastjmp_buf m_SetJmp_StateCheck;

static void recExitExecution()
{
	fastjmp_jmp(&m_SetJmp_StateCheck, 1);
}

static void recSafeExitExecution()
{
	// If we're currently processing events, we can't safely jump out of the recompiler here, because we'll
	// leave things in an inconsistent state. So instead, we flag it for exiting once cpuEventTest() returns.
	// Exiting in the middle of a rec block with the registers unsaved would be a bad idea too..
	eeRecExitRequested = true;

	// Force an event test at the end of this block.
	if (!eeEventTestIsActive)
	{
		// EE is running.
		cpuRegs.nextEventCycle = 0;
	}
	else
	{
		// IOP might be running, so break out if so.
		if (psxRegs.iopCycleEE > 0)
		{
			psxRegs.iopBreak += psxRegs.iopCycleEE; // record the number of cycles the IOP didn't run.
			psxRegs.iopCycleEE = 0;
		}
	}
}

namespace
{
	void FullTLBRegisterEEThread();
} // namespace

static void recResetEE()
{
	if (eeCpuExecuting)
	{
		// get outta here as soon as we can
		eeRecNeedsReset = true;
		recSafeExitExecution();
		return;
	}

	recResetRaw();
}

static void recCancelInstruction()
{
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
		recExitExecution();
	else
		pxFailRel("recCancelInstruction() called, this should never happen!");
}

static void recExecute()
{
	// Reset before we try to execute any code, if there's one pending.
	// We need to do this here, because if we reset while we're executing, it sets the "needs reset"
	// flag, which triggers a JIT exit (the fastjmp_set below), and eventually loops back here.
	if (eeRecNeedsReset)
	{
		eeRecNeedsReset = false;
		recResetRaw();
	}

	// setjmp will save the register context and will return 0
	// A call to longjmp will restore the context (included the eip/rip)
	// but will return the longjmp 2nd parameter (here 1)
	if (!fastjmp_set(&m_SetJmp_StateCheck))
	{
		FullTLBRegisterEEThread();
		eeCpuExecuting = true;
		((void (*)())EnterRecompiledCode)();

		// Generally unreachable code here ...
	}

	eeCpuExecuting = false;

	// Savestates and the debugger read the registers directly.
	EEMmu::SyncRandom();

	EE::Profiler.Print();
}

////////////////////////////////////////////////////
void R5900::Dynarec::OpcodeImpl::recSYSCALL()
{
	EE::Profiler.EmitOp(eeOpcode::SYSCALL);
	if (!EmuConfig.Cpu.EnableExperimentalEETLB && GPR_IS_CONST1(3))
	{
		// If it's FlushCache or iFlushCache, we can skip it since we don't support cache in the JIT.
		if (g_cpuConstRegs[3].UC[0] == 0x64 || g_cpuConstRegs[3].UC[0] == 0x68)
		{
			// Emulate the amount of cycles it takes for the exception handlers to run
			// This number was found by using github.com/F0bes/flushcache-cycles
			s_nBlockCycles += 5650;
			return;
		}
	}
	recCall(R5900::Interpreter::OpcodeImpl::SYSCALL);
	g_branch = 2; // Indirect branch with event check.
}

////////////////////////////////////////////////////
void R5900::Dynarec::OpcodeImpl::recBREAK()
{
	EE::Profiler.EmitOp(eeOpcode::BREAK);

	recCall(R5900::Interpreter::OpcodeImpl::BREAK);
	g_branch = 2; // Indirect branch with event check.
}

// Size is in dwords (4 bytes)
void recClear(u32 addr, u32 size)
{
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		// Full TLB blocks are keyed by virtual address and can have multiple aliases.
		// The first correctness version invalidates all aliases instead of maintaining a reverse map.
		FullTLBStats::Add(FullTLBStats::RecClears);
		recResetEE();
		return;
	}

	if ((addr) >= maxrecmem || !(recLUT[(addr) >> 16] + (addr & ~0xFFFFUL)))
		return;
	addr = HWADDR(addr);

	int blockidx = recBlocks.LastIndex(addr + size * 4 - 4);

	if (blockidx == -1)
		return;

	u32 lowerextent = static_cast<u32>(-1), upperextent = 0, ceiling = static_cast<u32>(-1);

	BASEBLOCKEX* pexblock = recBlocks[blockidx + 1];
	if (pexblock)
		ceiling = pexblock->startpc;

	int toRemoveLast = blockidx;

	while ((pexblock = recBlocks[blockidx]))
	{
		u32 blockstart = pexblock->startpc;
		u32 blockend = pexblock->startpc + pexblock->size * 4;
		BASEBLOCK* pblock = PC_GETBLOCK(blockstart);

		if (pblock == s_pCurBlock)
		{
			if (toRemoveLast != blockidx)
			{
				recBlocks.Remove((blockidx + 1), toRemoveLast);
			}
			toRemoveLast = --blockidx;
			continue;
		}

		if (blockend <= addr)
		{
			lowerextent = std::max(lowerextent, blockend);
			break;
		}

		lowerextent = std::min(lowerextent, blockstart);
		upperextent = std::max(upperextent, blockend);
		pblock->SetFnptr((uptr)JITCompile);
		if (s_carry_enabled)
			s_carry_links.Remove(blockstart);

		blockidx--;
	}

	if (toRemoveLast != blockidx)
	{
		recBlocks.Remove((blockidx + 1), toRemoveLast);
	}

	upperextent = std::min(upperextent, ceiling);

	for (int i = 0; (pexblock = recBlocks[i]); i++)
	{
		if (s_pCurBlock == PC_GETBLOCK(pexblock->startpc))
			continue;
		u32 blockend = pexblock->startpc + pexblock->size * 4;
		if ((pexblock->startpc >= addr && pexblock->startpc < addr + size * 4) || (pexblock->startpc < addr && blockend > addr)) [[unlikely]]
		{
			Console.Error("[EE] Impossible block clearing failure");
			pxFail("[EE] Impossible block clearing failure");
		}
	}

	if (upperextent > lowerextent)
		ClearRecLUT(PC_GETBLOCK(lowerextent), upperextent - lowerextent);
}


static int* s_pCode;

static bool recInstructionHasDelaySlot(u32 instruction)
{
	const u32 flags = GetInstruction(instruction).flags;
	if ((flags & IS_BRANCH) == 0)
		return false;

	const u32 branch_type = flags & BRANCHTYPE_MASK;
	return branch_type != BRANCHTYPE_SYSCALL && branch_type != BRANCHTYPE_ERET;
}

static void recExecuteCrossPageBranchInterpreter(u32 branch_pc)
{
	pxAssert(cpuRegs.pc == branch_pc);

	// A taken branch executes its delay slot inside the interpreter helper. A normal
	// not-taken branch leaves PC at the delay slot, so execute that instruction explicitly
	// while retaining BD state. This path is only used until the delay-slot page is mapped
	// and needs proper testing with nested branches in a delay slot.
	intCpu.Step();
	if (cpuRegs.pc != branch_pc + 4)
		return;

	intUpdateCPUCycles();
	cpuRegs.branch = 1;
	intCpu.Step();
	cpuRegs.branch = 0;
	intUpdateCPUCycles();
}

// CP0.Random is decremented for every instruction, but hardly anything reads it. Blocks only count their instructions
// where they are left, and EEMmu::SyncRandom() does the rest when needed. Needs proper testing.
static u32 s_random_steps = 0; // instructions compiled on this path which were not counted yet
static u32 s_saved_random_steps = 0;

static void recEmitRandomSteps(u32 steps)
{
	if (steps != 0)
		xADD(ptr32[&EEMmu::g_pending_random_steps], steps);
}

u32 recGetPendingRandomSteps()
{
	return s_random_steps;
}

// For code in the middle of a block which is about to use Random.
void recFlushRandomSteps()
{
	recEmitRandomSteps(s_random_steps);
	s_random_steps = 0;
}

u32 recFetchInstruction(u32 address)
{
	if (!EmuConfig.Cpu.EnableExperimentalEETLB)
		return *(u32*)PSM(address);

	if ((address & ~vtlb_private::VTLB_PAGE_MASK) == s_rec_fetch_page.virtual_page)
		return EEMemory::Fetch32(s_rec_fetch_page, address);

	// Delay slots can straddle a 4KB boundary. Keep the common block-page translation cached,
	// and translate only the exceptional cross-page fetch (needs proper testing).
	return EEMemory::Fetch32(address);
}

// Branch to a runtime variable target
// pass the target in eax
void SetBranchReg()
{
	g_branch = 1;

	xMOV(ptr32[&cpuRegs.pc], eax);

	// Test for jump to unaligned, only needed for register branches
	//  since unaligned targets can't be encoded with imm
	xTEST(eax, 3);
	xForwardJNZ32 unaligned;

	iFlushCall(FLUSH_EVERYTHING);
	iBranchTest(0xffffffff, true);

	unaligned.SetTarget();
	xFastCall((const void*)recError, 1);
}

void SetBranchImm(u32 imm)
{
	g_branch = 1;

	pxAssert(imm);

	// end the current block
	iFlushCall(FLUSH_EVERYTHING);
	xMOV(ptr32[&cpuRegs.pc], imm);
	recCountExit(imm);
	iBranchTest(imm);
}

u8* recBeginThunk()
{
	// if recPtr reached the mem limit reset whole mem
	if (recPtr >= recPtrEnd)
		eeRecNeedsReset = true;

	xSetTextPtr(R5900_TEXTPTR);
	xSetPtr(recPtr);
	recPtr = xGetAlignedCallTarget();

	x86Ptr = recPtr;
	return recPtr;
}

u8* recEndThunk()
{
	u8* block_end = x86Ptr;

	pxAssert(block_end < SysMemory::GetEERecEnd());
	recPtr = block_end;
	return block_end;
}

bool TrySwapDelaySlot(u32 rs, u32 rt, u32 rd, bool allow_loadstore)
{
#if 1
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
		return false;

	if (g_recompilingDelaySlot)
		return false;

	const u32 opcode_encoded = recFetchInstruction(pc);
	if (opcode_encoded == 0)
	{
		recompileNextInstruction(true, true);
		return true;
	}

	//std::string disasm;
	//disR5900Fasm(disasm, opcode_encoded, pc, false);

	const u32 opcode_rs = ((opcode_encoded >> 21) & 0x1F);
	const u32 opcode_rt = ((opcode_encoded >> 16) & 0x1F);
	const u32 opcode_rd = ((opcode_encoded >> 11) & 0x1F);

	switch (opcode_encoded >> 26)
	{
		case 8: // ADDI
		case 9: // ADDIU
		case 10: // SLTI
		case 11: // SLTIU
		case 12: // ANDI
		case 13: // ORI
		case 14: // XORI
		case 24: // DADDI
		case 25: // DADDIU
		{
			if ((rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && (rd == opcode_rs || rd == opcode_rt)))
				goto is_unsafe;
		}
		break;

		case 26: // LDL
		case 27: // LDR
		case 30: // LQ
		case 31: // SQ
		case 32: // LB
		case 33: // LH
		case 34: // LWL
		case 35: // LW
		case 36: // LBU
		case 37: // LHU
		case 38: // LWR
		case 39: // LWU
		case 40: // SB
		case 41: // SH
		case 42: // SWL
		case 43: // SW
		case 44: // SDL
		case 45: // SDR
		case 46: // SWR
		case 55: // LD
		case 63: // SD
		{
			// We can't allow loadstore swaps for BC0x/BC2x, since they could affect the condition.
			if (!allow_loadstore || (rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && (rd == opcode_rs || rd == opcode_rt)))
				goto is_unsafe;
		}
		break;

		case 15: // LUI
		{
			if ((rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && rd == opcode_rt))
				goto is_unsafe;
		}
		break;

		case 49: // LWC1
		case 57: // SWC1
		case 54: // LQC2
		case 62: // SQC2
		{
			// If link register is used as a base, it could point to bad memory.
			if (!allow_loadstore || (rd != 0 && rd == opcode_rs))
				goto is_unsafe;
		}
		break;

		case 0: // SPECIAL
		{
			switch (opcode_encoded & 0x3F)
			{
				case 0: // SLL
				case 2: // SRL
				case 3: // SRA
				case 4: // SLLV
				case 6: // SRLV
				case 7: // SRAV
				case 10: // MOVZ
				case 11: // MOVN
				case 20: // DSLLV
				case 22: // DSRLV
				case 23: // DSRAV
				case 24: // MULT
				case 25: // MULTU
				case 32: // ADD
				case 33: // ADDU
				case 34: // SUB
				case 35: // SUBU
				case 36: // AND
				case 37: // OR
				case 38: // XOR
				case 39: // NOR
				case 42: // SLT
				case 43: // SLTU
				case 44: // DADD
				case 45: // DADDU
				case 46: // DSUB
				case 47: // DSUBU
				case 56: // DSLL
				case 58: // DSRL
				case 59: // DSRA
				case 60: // DSLL32
				case 62: // DSRL32
				case 63: // DSRA32
				{
					if ((rs != 0 && rs == opcode_rd) || (rt != 0 && rt == opcode_rd) || (rd != 0 && (rd == opcode_rs || rd == opcode_rt || rd == opcode_rd)))
						goto is_unsafe;
				}
				break;

				case 15: // SYNC
				case 26: // DIV
				case 27: // DIVU
					break;

				default:
					goto is_unsafe;
			}
		}
		break;

		case 16: // COP0
		{
			switch ((opcode_encoded >> 21) & 0x1F)
			{
				case 0: // MFC0
				case 2: // CFC0
				{
					if ((rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && rd == opcode_rt))
						goto is_unsafe;
				}
				break;

				case 4: // MTC0
				case 6: // CTC0
					break;

				case 16: // TLB (technically would be safe, but we don't use it anyway)
				default:
					goto is_unsafe;
			}
			break;
		}
		break;

		case 17: // COP1
		{
			switch ((opcode_encoded >> 21) & 0x1F)
			{
				case 0: // MFC1
				case 2: // CFC1
				{
					if ((rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && rd == opcode_rt))
						goto is_unsafe;
				}
				break;

				case 4: // MTC1
				case 6: // CTC1
				case 16: // S
				{
					// If any of the following are passed, it's not a COP branch, so we don't care if the condition flag is changing here.
					if (rs != 0 || rt != 0 || rd != 0)
						break;

					// CTC1 is writing to the condition register.
					if (((opcode_encoded >> 21) & 0x1F) == 6 && opcode_rd == 31)
						goto is_unsafe;

					const u32 funct = (opcode_encoded & 0x3F);
					if (funct == 50 || funct == 52 || funct == 54 || funct == 48) // C.EQ, C.LT, C.LE, C.F update condition flag being used.
						goto is_unsafe;
				}
					[[fallthrough]];

				case 20: // W
				{
					// fprintf(stderr, "Swapping FPU delay slot (block %08X) %08X %s\n", s_pCurBlockEx->startpc, pc, disasm.c_str());
				}
				break;

				default:
					goto is_unsafe;
			}
		}
		break;

		case 18: // COP2
		{
			switch ((opcode_encoded >> 21) & 0x1F)
			{
				case 8: // BC2XX
					goto is_unsafe;

				case 1: // QMFC2
				case 2: // CFC2
				{
					if ((rs != 0 && rs == opcode_rt) || (rt != 0 && rt == opcode_rt) || (rd != 0 && rd == opcode_rt))
						goto is_unsafe;
				}
				break;

				case 6: // CTC2
					if (opcode_rd == REG_CMSAR1 || opcode_rd == REG_FBRST) // Can change VU1 running state.
						goto is_unsafe;
				break;

				default:
					break;
			}

			// fprintf(stderr, "Swapping COP2 delay slot (block %08X) %08X %s\n", s_pCurBlockEx->startpc, pc, disasm.c_str());
		}
		break;

		case 28: // MMI
		{
			switch (opcode_encoded & 0x3F)
			{
				case 8: // MMI0
				case 9: // MMI2
				case 40: // MMI1
				case 41: // MMI3
				case 52: // PSLLH
				case 54: // PSRLH
				case 55: // PSRAH
				case 60: // PSLLW
				case 62: // PSRLW
				case 63: // PSRAW
				{
					if ((rs != 0 && rs == opcode_rd) || (rt != 0 && rt == opcode_rd) || (rd != 0 && (rd == opcode_rd || rd == opcode_rs || rd == opcode_rt)))
						goto is_unsafe;
				}
				break;

				default:
					goto is_unsafe;
			}
		}
		break;

		default:
			goto is_unsafe;
	}

	// fprintf(stderr, "Swapping delay slot %08X %s\n", pc, disasm.c_str());
	recompileNextInstruction(true, true);
	return true;

is_unsafe:
	// fprintf(stderr, "NOT SWAPPING delay slot %08X %s\n", pc, disasm.c_str());
	return false;
#else
	return false;
#endif
}

void SaveBranchState()
{
	s_savenBlockCycles = s_nBlockCycles;
	s_saved_random_steps = s_random_steps;
	memcpy(s_saveConstRegs, g_cpuConstRegs, sizeof(g_cpuConstRegs));
	s_saveHasConstReg = g_cpuHasConstReg;
	s_saveFlushedConstReg = g_cpuFlushedConstReg;
	s_psaveInstInfo = g_pCurInstInfo;

	memcpy(s_saveXMMregs, xmmregs, sizeof(xmmregs));
}

void LoadBranchState()
{
	s_nBlockCycles = s_savenBlockCycles;
	s_random_steps = s_saved_random_steps;

	memcpy(g_cpuConstRegs, s_saveConstRegs, sizeof(g_cpuConstRegs));
	g_cpuHasConstReg = s_saveHasConstReg;
	g_cpuFlushedConstReg = s_saveFlushedConstReg;
	g_pCurInstInfo = s_psaveInstInfo;

	memcpy(xmmregs, s_saveXMMregs, sizeof(xmmregs));
}

void iFlushCall(int flushtype)
{
	// Free registers that are not saved across function calls (x86-32 ABI):
	for (u32 i = 0; i < iREGCNT_GPR; i++)
	{
		if (!x86regs[i].inuse)
			continue;

		if (xRegisterBase::IsCallerSaved(i) ||
			((flushtype & FLUSH_FREE_VU0) && x86regs[i].type == X86TYPE_VIREG) ||
			((flushtype & FLUSH_FREE_NONTEMP_X86) && x86regs[i].type != X86TYPE_TEMP) ||
			((flushtype & FLUSH_FREE_TEMP_X86) && x86regs[i].type == X86TYPE_TEMP))
		{
			_freeX86reg(i);
		}
	}

	for (u32 i = 0; i < iREGCNT_XMM_EVEX; i++)
	{
		if (!xmmregs[i].inuse)
			continue;

		pxAssertRel(i < iREGCNT_XMM || xmmregs[i].type != XMMTYPE_TEMP,
			"Consume high temporaries before a flushing call; use _eeCallWithHighXMM for preserving calls");

		if (xRegisterSSE::IsCallerSaved(i) ||
			(flushtype & FLUSH_FREE_XMM) ||
			((flushtype & FLUSH_FREE_VU0) && xmmregs[i].type == XMMTYPE_VFREG))
		{
			_freeXMMreg(i);
		}
	}

	if (flushtype & FLUSH_ALL_X86)
		_flushX86regs();

	if (flushtype & FLUSH_FLUSH_XMM)
		_flushXMMregs();

	if (flushtype & FLUSH_CONSTANT_REGS)
		_flushConstRegs(true);

	if ((flushtype & FLUSH_PC) && !g_cpuFlushedPC)
	{
		xMOV(ptr32[&cpuRegs.pc], pc);
		g_cpuFlushedPC = true;
	}

	if ((flushtype & FLUSH_CODE) && !g_cpuFlushedCode)
	{
		xMOV(ptr32[&cpuRegs.code], cpuRegs.code);
		g_cpuFlushedCode = true;
	}

#if 0
	if ((flushtype == FLUSH_CAUSE) && !g_maySignalException)
	{
		if (g_recompilingDelaySlot)
			xOR(ptr32[&cpuRegs.CP0.n.Cause], 1 << 31); // BD
		g_maySignalException = true;
	}
#endif
}

// Note: scaleblockcycles() scales s_nBlockCycles respective to the EECycleRate value for manipulating the cycles of current block recompiling.
// s_nBlockCycles is 3 bit fixed point.  Divide by 8 when done!
// Scaling blocks under 40 cycles seems to produce countless problem, so let's try to avoid them.

#define DEFAULT_SCALED_BLOCKS() (s_nBlockCycles >> 3)

static u32 scaleblockcycles_calculation()
{
	const bool lowcycles = (s_nBlockCycles <= 40);
	const s8 cyclerate = EmuConfig.Speedhacks.EECycleRate;
	u32 scale_cycles = 0;

	if (cyclerate == 0 || lowcycles || cyclerate < -99 || cyclerate > 3)
		scale_cycles = DEFAULT_SCALED_BLOCKS();

	else if (cyclerate > 1)
		scale_cycles = s_nBlockCycles >> (2 + cyclerate);

	else if (cyclerate == 1)
		scale_cycles = DEFAULT_SCALED_BLOCKS() / 1.3f; // Adds a mild 30% increase in clockspeed for value 1.

	else if (cyclerate == -1) // the mildest value.
		// These values were manually tuned to yield mild speedup with high compatibility
		scale_cycles = (s_nBlockCycles <= 80 || s_nBlockCycles > 168 ? 5 : 7) * s_nBlockCycles / 32;

	else
		scale_cycles = ((5 + (-2 * (cyclerate + 1))) * s_nBlockCycles) >> 5;

	// Ensure block cycle count is never less than 1.
	return (scale_cycles < 1) ? 1 : scale_cycles;
}

static u32 scaleblockcycles()
{
	const u32 scaled = scaleblockcycles_calculation();

#if 0 // Enable this to get some runtime statistics about the scaling result in practice
	static u32 scaled_overall = 0, unscaled_overall = 0;
	if (g_resetEeScalingStats)
	{
		scaled_overall = unscaled_overall = 0;
		g_resetEeScalingStats = false;
	}
	u32 unscaled = DEFAULT_SCALED_BLOCKS();
	if (!unscaled) unscaled = 1;

	scaled_overall += scaled;
	unscaled_overall += unscaled;
	float ratio = static_cast<float>(unscaled_overall) / scaled_overall;

	DevCon.WriteLn(L"Unscaled overall: %d,  scaled overall: %d,  relative EE clock speed: %d %%",
	               unscaled_overall, scaled_overall, static_cast<int>(100 * ratio));
#endif

	return scaled;
}

void recEmitFullTLBAccessFaultExit()
{
	pxAssert(EmuConfig.Cpu.EnableExperimentalEETLB);

	// Calls into EEMemory leave callee-saved guest allocations live on success. On
	// an exception, emit writebacks only on the side-exit path and restore the
	// compile-time allocator state before continuing to generate the success path.
	// This needs proper testing with faults in swapped and nested delay slots.
	_x86regs saved_x86regs[iREGCNT_GPR];
	_xmmregs saved_xmmregs[iREGCNT_XMM_EVEX];
	std::memcpy(saved_x86regs, x86regs, sizeof(saved_x86regs));
	std::memcpy(saved_xmmregs, xmmregs, sizeof(saved_xmmregs));
	const u32 saved_has_const = g_cpuHasConstReg;
	const u32 saved_flushed_const = g_cpuFlushedConstReg;

	xCMP(ptr8[EEMemory::GetRecompilerAccessFaultAddress()], 0);
	xForwardJZ32 no_fault;
	_eeFlushAllDirty();
	recEmitRandomSteps(s_random_steps);
	xADD(ptr64[&cpuRegs.cycle], scaleblockcycles());
	xJMP(DispatcherReg);

	std::memcpy(x86regs, saved_x86regs, sizeof(saved_x86regs));
	std::memcpy(xmmregs, saved_xmmregs, sizeof(saved_xmmregs));
	g_cpuHasConstReg = saved_has_const;
	g_cpuFlushedConstReg = saved_flushed_const;
	no_fault.SetTarget();
}

void recPrepareFullTLBAccessContext()
{
	pxAssert(EmuConfig.Cpu.EnableExperimentalEETLB);
	if (g_recompilingDelaySlot)
	{
		// Interpreter memory helpers expect pc to point one instruction past the
		// faulting delay-slot instruction and use branch to construct EPC/BD.
		xMOV(ptr32[&cpuRegs.pc], pc + 4);
		xMOV(ptr32[&cpuRegs.branch], 1);
	}
	else
	{
		xMOV(ptr32[&cpuRegs.pc], pc);
		xMOV(ptr32[&cpuRegs.branch], 0);
	}
}

void recFinishFullTLBAccessContext()
{
	xMOV(ptr32[&cpuRegs.branch], 0);
	recEmitFullTLBAccessFaultExit();
}

u32 recGetFullTLBScaledBlockCycles()
{
	return scaleblockcycles();
}

void recEmitFullTLBAccessFaultExitForThunk(u32 stack_size, u32 scaled_cycles, u32 random_steps)
{
	pxAssert(EmuConfig.Cpu.EnableExperimentalEETLB);

	_x86regs saved_x86regs[iREGCNT_GPR];
	_xmmregs saved_xmmregs[iREGCNT_XMM_EVEX];
	std::memcpy(saved_x86regs, x86regs, sizeof(saved_x86regs));
	std::memcpy(saved_xmmregs, xmmregs, sizeof(saved_xmmregs));
	GPR_reg64 saved_const_regs[32];
	std::memcpy(saved_const_regs, g_cpuConstRegs, sizeof(saved_const_regs));
	const u32 saved_has_const = g_cpuHasConstReg;
	const u32 saved_flushed_const = g_cpuFlushedConstReg;

	xCMP(ptr8[EEMemory::GetRecompilerAccessFaultAddress()], 0);
	xForwardJZ32 no_fault;
	_eeFlushAllDirty();
	if (stack_size != 0)
		xADD(rsp, stack_size);
	recEmitRandomSteps(random_steps);
	xADD(ptr64[&cpuRegs.cycle], scaled_cycles);
	xJMP(DispatcherReg);

	std::memcpy(x86regs, saved_x86regs, sizeof(saved_x86regs));
	std::memcpy(xmmregs, saved_xmmregs, sizeof(saved_xmmregs));
	std::memcpy(g_cpuConstRegs, saved_const_regs, sizeof(saved_const_regs));
	g_cpuHasConstReg = saved_has_const;
	g_cpuFlushedConstReg = saved_flushed_const;
	no_fault.SetTarget();
}

u32 scaleblockcycles_clear()
{
	u32 scaled = scaleblockcycles_calculation();

#if 0 // Enable this to get some runtime statistics about the scaling result in practice
	static u32 scaled_overall = 0, unscaled_overall = 0;
	if (g_resetEeScalingStats)
	{
		scaled_overall = unscaled_overall = 0;
		g_resetEeScalingStats = false;
	}
	u32 unscaled = DEFAULT_SCALED_BLOCKS();
	if (!unscaled) unscaled = 1;

	scaled_overall += scaled;
	unscaled_overall += unscaled;
	float ratio = static_cast<float>(unscaled_overall) / scaled_overall;

	DevCon.WriteLn(L"Unscaled overall: %d,  scaled overall: %d,  relative EE clock speed: %d %%",
		unscaled_overall, scaled_overall, static_cast<int>(100 * ratio));
#endif
	const s8 cyclerate = EmuConfig.Speedhacks.EECycleRate;
	const bool lowcycles = (s_nBlockCycles <= 40);

	if (!lowcycles && cyclerate > 1)
	{
		s_nBlockCycles &= (0x1 << (cyclerate + 2)) - 1;
	}
	else
	{
		s_nBlockCycles &= 0x7;
	}

	return scaled;
}

static void recSampleExit(EETier::Site* site)
{
	const bool deopt = site->plan.mode == EETier::Mode::Direct;
	if (!site->Sample(cpuRegs.pc, Ps2MemSize::ExposedRam))
		return;

	const int index = recBlocks.Index(site->source);
	const BASEBLOCKEX* block = recBlocks[index];
	if (!block || block->startpc != site->source || block->fnptr != site->owner)
		return;

	if (deopt)
		s_tier_deopts++;
	// Retire only this version. The next entry (including a self-edge) will
	// recompile from guest memory through JITCompile and relink incoming edges.
	s_tier_pending[site->source] = site->plan;
	PC_GETBLOCK(site->source)->SetFnptr((uptr)JITCompile);
	if (s_carry_enabled)
		s_carry_links.Remove(site->source);
	recBlocks.Remove(index, index);
}

static void recEmitTieredExit()
{
	const u32 source = s_pCurBlockEx->startpc;
	if (s_tier_plan.mode == EETier::Mode::Direct)
		s_tier_direct++;

	auto& site = s_tier_sites.emplace_back(EETier::Site{source, s_pCurBlockEx->fnptr, s_tier_plan});
	EETier::EmitExit(site, recBlocks, &cpuRegs.pc, DispatcherReg, recSampleExit);
}

// Only JR/JALR exits are eligible. Exception paths also use the dynamic PC sentinel.
static void iBranchTest(u32 newpc, bool register_exit)
{
	// Check the Event scheduler if our "cycle target" has been reached.
	// Equiv code to:
	//    cpuRegs.cycle += blockcycles;
	//    if ( cpuRegs.cycle > g_nextEventCycle ) { DoEvents(); }

	recEmitRandomSteps(s_random_steps);

	if (!EmuConfig.Cpu.EnableExperimentalEETLB && EmuConfig.Speedhacks.WaitLoop && s_nBlockFF && newpc == s_branchTo)
	{
		xMOV(rax, ptr64[&cpuRegs.nextEventCycle]);
		xADD(ptr64[&cpuRegs.cycle], scaleblockcycles());
		xCMP(rax, ptr64[&cpuRegs.cycle]);
		xCMOVS(rax, ptr64[&cpuRegs.cycle]);
		xMOV(ptr64[&cpuRegs.cycle], rax);

		xJMP((void*)DispatcherEvent);
	}
	else
	{
		xMOV(rax, ptr64[&cpuRegs.cycle]);
		xADD(rax, scaleblockcycles());
		xMOV(ptr64[&cpuRegs.cycle], rax); // update cycles
		xSUB(rax, ptr64[&cpuRegs.nextEventCycle]);

		if (register_exit && s_tier_enabled && s_pCurBlockEx->startpc < Ps2MemSize::ExposedRam)
		{
			if (s_tier_plan.mode != EETier::Mode::Generic)
			{
				xJNS(DispatcherEvent);
				recEmitTieredExit();
				return;
			}
			s_tier_generic++;
		}

		if (newpc == 0xffffffff)
			xJS(DispatcherReg);
		else
			recBlocks.Link(HWADDR(newpc), xJcc32(Jcc_Signed));

		xJMP((void*)DispatcherEvent);
	}
}

// opcode 'code' modifies:
// 1: status
// 2: MAC
// 4: clip
int cop2flags(u32 code)
{
	if (code >> 26 != 022)
		return 0; // not COP2
	if ((code >> 25 & 1) == 0)
		return 0; // a branch or transfer instruction

	switch (code >> 2 & 15)
	{
		case 15:
			switch (code >> 6 & 0x1f)
			{
				case 4: // ITOF*
				case 5: // FTOI*
				case 12: // MOVE MR32
				case 13: // LQI SQI LQD SQD
				case 15: // MTIR MFIR ILWR ISWR
				case 16: // RNEXT RGET RINIT RXOR
					return 0;
				case 7: // MULAq, ABS, MULAi, CLIP
					if ((code & 3) == 1) // ABS
						return 0;
					if ((code & 3) == 3) // CLIP
						return 4;
					return 3;
				case 11: // SUBA, MSUBA, OPMULA, NOP
					if ((code & 3) == 3) // NOP
						return 0;
					return 3;
				case 14: // DIV, SQRT, RSQRT, WAITQ
					if ((code & 3) == 3) // WAITQ
						return 0;
					return 1; // but different timing, ugh
				default:
					break;
			}
			break;
		case 4: // MAXbc
		case 5: // MINbc
		case 12: // IADD, ISUB, IADDI
		case 13: // IAND, IOR
		case 14: // VCALLMS, VCALLMSR
			return 0;
		case 7:
			if ((code & 1) == 1) // MAXi, MINIi
				return 0;
			return 3;
		case 10:
			if ((code & 3) == 3) // MAX
				return 0;
			return 3;
		case 11:
			if ((code & 3) == 3) // MINI
				return 0;
			return 3;
		default:
			break;
	}
	return 3;
}

int COP2DivUnitTimings(u32 code)
{
	// Note: Cycles are off by 1 since the check ignores the actual op, so they are off by 1
	switch (code & 0x3FF)
	{
		case 0x3BC: // DIV
		case 0x3BD: // SQRT
			return 6;
		case 0x3BE: // RSQRT
			return 12;
		default:
			return 0; // Used mainly for WAITQ
	}
}

bool COP2IsQOP(u32 code)
{
	if (_Opcode_ != 022) // Not COP2 operation
		return false;

	if ((code & 0x3f) == 0x20) // VADDq
		return true;
	if ((code & 0x3f) == 0x21) // VMADDq
		return true;
	if ((code & 0x3f) == 0x24) // VSUBq
		return true;
	if ((code & 0x3f) == 0x25) // VMSUBq
		return true;
	if ((code & 0x3f) == 0x1C) // VMULq
		return true;
	if ((code & 0x7FF) == 0x1FC) // VMULAq
		return true;
	if ((code & 0x7FF) == 0x23C) // VADDAq
		return true;
	if ((code & 0x7FF) == 0x23D) // VMADDAq
		return true;
	if ((code & 0x7FF) == 0x27C) // VSUBAq
		return true;
	if ((code & 0x7FF) == 0x27D) // VMSUBAq
		return true;

	return false;
}


void dynarecCheckBreakpoint()
{
	u32 pc = cpuRegs.pc;
	if (CBreakPoints::CheckSkipFirst(BREAKPOINT_EE, pc) != 0)
	{
		CBreakPoints::ClearSkipFirst(BREAKPOINT_EE);
		return;
	}

	const int bpFlags = isBreakpointNeeded(pc);
	bool hit = false;
	//check breakpoint at current pc
	if (bpFlags & 1)
	{
		auto cond = CBreakPoints::GetBreakPointCondition(BREAKPOINT_EE, pc);
		if (cond == NULL || cond->Evaluate())
		{
			if(CBreakPoints::HandleBreakpointHit(BREAKPOINT_EE, pc))
				hit = true;
		}
	}
	//check breakpoint in delay slot
	if (bpFlags & 2)
	{
		auto cond = CBreakPoints::GetBreakPointCondition(BREAKPOINT_EE, pc + 4);
		if (cond == NULL || cond->Evaluate())
			if(CBreakPoints::HandleBreakpointHit(BREAKPOINT_EE, pc + 4))
				hit = true;
	}

	if (!hit)
		return;

	CBreakPoints::SetBreakpointTriggered(true, BREAKPOINT_EE);
	VMManager::SetPaused(true);
	recExitExecution();
}

void dynarecMemcheck(size_t i)
{
	if (CBreakPoints::CheckSkipFirst(BREAKPOINT_EE, pc) != 0)
	{
		CBreakPoints::ClearSkipFirst(BREAKPOINT_EE);
		return;
	}

	const auto mc = CBreakPoints::GetMemChecks(BREAKPOINT_EE)[i];

	if (mc.hasCond)
	{
		if (!mc.cond.Evaluate())
			return;
	}

	if (!CBreakPoints::HandleMemCheckHit(BREAKPOINT_EE, mc.start, mc.end))
		return;

	CBreakPoints::SetBreakpointTriggered(true, BREAKPOINT_EE);
	VMManager::SetPaused(true);
	recExitExecution();
}

void recMemcheck(u32 op, u32 bits, bool store)
{
	iFlushCall(FLUSH_EVERYTHING | FLUSH_PC);

	// compute accessed address
	// Do not cache reg, we'll call outside jit here
	_eeMoveGPRtoR(ecx, (op >> 21) & 0x1F, false);
	if (static_cast<s16>(op) != 0)
		xADD(ecx, static_cast<s16>(op));
	if (bits == 128)
		xAND(ecx, ~0x0F);

	xFastCall((void*)standardizeBreakpointAddress, ecx);
	xMOV(ecx, eax);
	xMOV(edx, eax);
	xADD(edx, bits / 8);

	// ecx = access address
	// edx = access address+size

	const auto checks = CBreakPoints::GetMemChecks(BREAKPOINT_EE);
	for (size_t i = 0; i < checks.size(); i++)
	{
		if (checks[i].result == 0)
			continue;
		if ((checks[i].memCond & MEMCHECK_WRITE) == 0 && store)
			continue;
		if ((checks[i].memCond & MEMCHECK_READ) == 0 && !store)
			continue;

		// logic: memAddress < bpEnd && bpStart < memAddress+memSize

		xMOV(eax, standardizeBreakpointAddress(checks[i].end));
		xCMP(ecx, eax); // address < end
		xForwardJGE8 next1; // if address >= end then goto next1

		xMOV(eax, standardizeBreakpointAddress(checks[i].start));
		xCMP(eax, edx); // start < address+size
		xForwardJGE8 next2; // if start >= address+size then goto next2

		// hit the breakpoint
		if (checks[i].result & MEMCHECK_BREAK)
		{
			xMOV(eax, i);
			xFastCall((void*)dynarecMemcheck, eax);
		}

		next1.SetTarget();
		next2.SetTarget();
	}
}

bool encodeBreakpoint()
{
	if (isBreakpointNeeded(pc) != 0)
	{
		iFlushCall(FLUSH_EVERYTHING | FLUSH_PC);
		xFastCall((void*)dynarecCheckBreakpoint);
		return true;
	}
	return false;
}

bool encodeMemcheck()
{
	const int needed = isMemcheckNeeded(pc);
	if (needed == 0)
		return false;

	const u32 op = recFetchInstruction(needed == 2 ? pc + 4 : pc);
	const OPCODE& opcode = GetInstruction(op);

	const bool store = (opcode.flags & IS_STORE) != 0;
	switch (opcode.flags & MEMTYPE_MASK)
	{
		case MEMTYPE_BYTE:
			recMemcheck(op, 8, store);
			break;
		case MEMTYPE_HALF:
			recMemcheck(op, 16, store);
			break;
		case MEMTYPE_WORD:
			recMemcheck(op, 32, store);
			break;
		case MEMTYPE_DWORD:
			recMemcheck(op, 64, store);
			break;
		case MEMTYPE_QWORD:
			recMemcheck(op, 128, store);
			break;
	}
	return true;
}

// Counter of the block being compiled when the AVX-512 planning profile is on.
static AVX512Profile::EEBlock* s_profile_block = nullptr;

void recProfileEEOp(const char* name)
{
	if (s_profile_block)
		AVX512Profile::CountOp(s_profile_block->counter, 'E', name);
}

void recompileNextInstruction(bool delayslot, bool swapped_delay_slot)
{
	if (EmuConfig.EnablePatches)
		Patch::ApplyDynamicPatches(pc);

	// add breakpoint
	if (!delayslot)
	{
		if (encodeBreakpoint() || encodeMemcheck())
			xFastCall((void*)CBreakPoints::CommitClearSkipFirst, BREAKPOINT_EE);
	}
	else
	{
#ifdef DUMP_BLOCKS
		std::string disasm;
		disR5900Fasm(disasm, recFetchInstruction(pc), pc, false);
		fprintf(stderr, "Compiling delay slot %08X %s\n", pc, disasm.c_str());
#endif

		_clearNeededX86regs();
		_clearNeededXMMregs();
	}

	const u32 instruction = recFetchInstruction(pc);
	s_pCode = EmuConfig.Cpu.EnableExperimentalEETLB ? nullptr : (int*)PSM(pc);
	pxAssert(EmuConfig.Cpu.EnableExperimentalEETLB || s_pCode);

#if 0
	// acts as a tag for delimiting recompiled instructions when viewing x86 disasm.
	if (IsDevBuild)
		xNOP();
	if (IsDebugBuild)
		xMOV(eax, pc);
#endif

	const int old_code = cpuRegs.code;
	EEINST* old_inst_info = g_pCurInstInfo;

	cpuRegs.code = instruction;
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
		s_random_steps++;

	if (!delayslot)
	{
		pc += 4;
		g_cpuFlushedPC = false;
		g_cpuFlushedCode = false;
	}
	else
	{
		// increment after recompiling so that pc points to the branch during recompilation
		g_recompilingDelaySlot = true;
	}

	g_pCurInstInfo++;

	// pc might be past s_nEndBlock if the last instruction in the block is a DI.
	if (pc <= s_nEndBlock && (g_pCurInstInfo + (s_nEndBlock - pc) / 4 + 1) <= s_pInstCache + s_nInstCacheSize)
	{
		int count;
		for (u32 i = 0; i < iREGCNT_GPR; ++i)
		{
			if (x86regs[i].inuse)
			{
				count = _recIsRegReadOrWritten(g_pCurInstInfo, (s_nEndBlock - pc) / 4 + 1, x86regs[i].type, x86regs[i].reg);
				if (count > 0)
					x86regs[i].counter = 1000 - count;
				else
					x86regs[i].counter = 0;
			}
		}

		for (u32 i = 0; i < iREGCNT_XMM_EVEX; ++i)
		{
			if (xmmregs[i].inuse)
			{
				count = _recIsRegReadOrWritten(g_pCurInstInfo, (s_nEndBlock - pc) / 4 + 1, xmmregs[i].type, xmmregs[i].reg);
				if (count > 0)
					xmmregs[i].counter = 1000 - count;
				else
					xmmregs[i].counter = 0;
			}
		}
	}

	if (g_pCurInstInfo->info & EEINST_COP2_FLUSH_VU0_REGISTERS)
	{
		RALOG("Flushing cop2 registers\n");
		_flushCOP2regs();
	}

	const OPCODE& opcode = GetCurrentInstruction();
	if (s_profile_block)
	{
		AVX512Profile::CountOp(s_profile_block->counter, 'E', opcode.Name);
		if (!std::strcmp(opcode.Name, "PPACB") || !std::strcmp(opcode.Name, "PPACH"))
		{
			const bool half = opcode.Name[4] == 'H';
			if (!_Rd_)
				recProfileEEOp(half ? "~PPACH.discard" : "~PPACB.discard");
			else if (!_Rs_ || !_Rt_)
				recProfileEEOp(half ? "~PPACH.zero" : "~PPACB.zero");
			else if (_Rs_ == _Rt_)
				recProfileEEOp(half ? "~PPACH.same" : "~PPACB.same");
			else
				recProfileEEOp(half ? "~PPACH.pair" : "~PPACB.pair");
		}
	}

	//pxAssert( !(g_pCurInstInfo->info & EEINSTINFO_NOREC) );
	//Console.Warning("opcode name = %s, it's cycles = %d\n",opcode.Name,opcode.cycles);
	// if this instruction is a jump or a branch, exit right away
	if (delayslot)
	{
		bool check_branch_delay = false;
		switch (_Opcode_)
		{
			case 0:
				switch (_Funct_)
				{
					case 8: // jr
					case 9: // jalr
						check_branch_delay = true;
						break;
				}
				break;

			case 1:
				switch (_Rt_)
				{
					case 0:
					case 1:
					case 2:
					case 3:
					case 0x10:
					case 0x11:
					case 0x12:
					case 0x13:
						check_branch_delay = true;
						break;
				}
				break;

			case 2:
			case 3:
			case 4:
			case 5:
			case 6:
			case 7:
			case 0x14:
			case 0x15:
			case 0x16:
			case 0x17:
				check_branch_delay = true;
				break;
		}
		// Check for branch in delay slot, new code by FlatOut.
		// Gregory tested this in 2017 using the ps2autotests suite and remarked "So far we return 1 (even with this PR), and the HW 2.
		// Original PR and discussion at https://github.com/PCSX2/pcsx2/pull/1783 so we don't forget this information.
		if (check_branch_delay)
		{
			DevCon.Warning("Branch %x in delay slot!", cpuRegs.code);
			_clearNeededX86regs();
			_clearNeededXMMregs();
			pc += 4;
			g_cpuFlushedPC = false;
			g_cpuFlushedCode = false;
			if (g_maySignalException)
				xAND(ptr32[&cpuRegs.CP0.n.Cause], ~(1 << 31)); // BD

			g_recompilingDelaySlot = false;
			return;
		}
	}
	// Check for NOP
	if (cpuRegs.code == 0x00000000)
	{
		// Note: Tests on a ps2 suggested more like 5 cycles for a NOP. But there's many factors in this..
		s_nBlockCycles += 9 * (2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1));
	}
	else
	{
		//If the COP0 DIE bit is disabled, cycles should be doubled.
		s_nBlockCycles += opcode.cycles * (2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1));
		opcode.recompile();
	}

	if (!swapped_delay_slot)
	{
		_clearNeededX86regs();
		_clearNeededXMMregs();
	}
	_validateRegs();

	if (delayslot)
	{
		pc += 4;
		g_cpuFlushedPC = false;
		g_cpuFlushedCode = false;
		if (g_maySignalException)
			xAND(ptr32[&cpuRegs.CP0.n.Cause], ~(1 << 31)); // BD
		g_recompilingDelaySlot = false;
	}

	g_maySignalException = false;

	// Stalls normally occur as necessary on the R5900, but when using COP2 (VU0 macro mode),
	// there are some exceptions to this.  We probably don't even know all of them.
	// We emulate the R5900 as if it was fully interlocked (which is mostly true), and
	// in fact we don't have good enough cycle counting to do otherwise.  So for now,
	// we'll try to identify problematic code in games create patches.
	// Look ahead is probably the most reasonable way to do this given the deficiency
	// of our cycle counting.  Real cycle counting is complicated and will have to wait.
	// Instead of counting the cycles I'm going to count instructions.  There are a lot of
	// classes of instructions which use different resources and specific restrictions on
	// coissuing but this is just for printing a warning so I'll simplify.
	// Even when simplified this is not simple and it is very very wrong.

	// CFC2 flag register after arithmetic operation: 5 cycles
	// CTC2 flag register after arithmetic operation... um.  TODO.
	// CFC2 address register after increment/decrement load/store: 5 cycles TODO
	// CTC2 CMSAR0, VCALLMSR CMSAR0: 3 cycles but I want to do some tests.
	// Don't even want to think about DIV, SQRT, RSQRT now.

	if (_Opcode_ == 022) // COP2
	{
		if ((cpuRegs.code >> 25 & 1) == 1 && (cpuRegs.code >> 2 & 0x1ff) == 0xdf) // [LS]Q[DI]
			; // TODO
		else if (_Rs_ == 6) // CTC2
			; // TODO
		else if ((cpuRegs.code & 0x7FC) == 0x3BC) // DIV/RSQRT/SQRT/WAITQ
		{
			int cycles = COP2DivUnitTimings(cpuRegs.code);
			for (u32 p = pc; cycles > 0 && p < s_nEndBlock; p += 4, cycles--)
			{
				cpuRegs.code = EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(p) : memRead32(p);

				if ((_Opcode_ == 022) && (cpuRegs.code & 0x7FC) == 0x3BC) // WaitQ or another DIV op hit (stalled), we're safe
					break;

				else if (COP2IsQOP(cpuRegs.code))
				{
					Console.Warning("Possible incorrect Q value used in COP2. If the game is broken, please report to https://github.com/pcsx2/pcsx2.");
					for (u32 i = s_pCurBlockEx->startpc; i < s_nEndBlock; i += 4)
					{
						std::string disasm = "";
						disR5900Fasm(disasm, EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(i) : memRead32(i), i, false);
						Console.Warning("%x %s%08X %s", i, i == pc - 4 ? "*" : i == p ? "=" :
																						" ",
							EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(i) : memRead32(i), disasm.c_str());
					}
					break;
				}
			}
		}
		else
		{
			int s = cop2flags(cpuRegs.code);
			int all_count = 0, cop2o_count = 0, cop2m_count = 0;
			for (u32 p = pc; s != 0 && p < s_nEndBlock && all_count < 10 && cop2m_count < 5 && cop2o_count < 4; p += 4)
			{
				// I am so sorry.
				cpuRegs.code = EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(p) : memRead32(p);
				if (_Opcode_ == 022 && _Rs_ == 2) // CFC2
					// rd is fs
					if ((_Rd_ == 16 && s & 1) || (_Rd_ == 17 && s & 2) || (_Rd_ == 18 && s & 4))
					{
						std::string disasm;
						Console.Warning("Possible old value used in COP2 code. If the game is broken, please report to https://github.com/pcsx2/pcsx2.");
						for (u32 i = s_pCurBlockEx->startpc; i < s_nEndBlock; i += 4)
						{
							disasm = "";
							disR5900Fasm(disasm, EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(i) : memRead32(i), i, false);
							Console.Warning("%x %s%08X %s", i, i == pc - 4 ? "*" : i == p ? "=" :
																							" ",
								EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(i) : memRead32(i), disasm.c_str());
						}
						break;
					}
				s &= ~cop2flags(cpuRegs.code);
				all_count++;
				if (_Opcode_ == 022 && _Rs_ == 8) // COP2 branch, handled incorrectly like most things
					;
				else if (_Opcode_ == 022 && (cpuRegs.code >> 25 & 1) == 0)
					cop2m_count++;
				else if (_Opcode_ == 022)
					cop2o_count++;
			}
		}
	}
	cpuRegs.code = instruction;

	if (swapped_delay_slot)
	{
		cpuRegs.code = old_code;
		g_pCurInstInfo = old_inst_info;
	}
}

// (Called from recompiled code)]
// This function is called from the recompiler prior to starting execution of *every* recompiled block.
// Calling of this function can be enabled or disabled through the use of EmuConfig.Recompiler.PreBlockChecks
#ifdef TRACE_BLOCKS
static void PreBlockCheck(u32 blockpc)
{
#if 0
	static FILE* fp = nullptr;
	static bool fp_opened = false;
	if (!fp_opened && cpuRegs.cycle >= 0)
	{
		fp = std::fopen("C:\\Dumps\\comp\\reglog.txt", "wb");
		fp_opened = true;
	}
	if (fp)
	{
		u32 hash = zng_crc32(0, (const u8*)&cpuRegs, offsetof(cpuRegisters, pc));
		u32 hashf = zng_crc32(0, (const u8*)&fpuRegs, sizeof(fpuRegisters));
		u32 hashi = zng_crc32(0, (const u8*)&VU0, offsetof(VURegs, idx));

#if 1
		std::fprintf(fp, "%08X (%u; %08X; %08X; %08X):", cpuRegs.pc, cpuRegs.cycle, hash, hashf, hashi);
		for (int i = 0; i < 34; i++)
		{
			std::fprintf(fp, " %s: %08X%08X%08X%08X", R3000A::disRNameGPR[i], cpuRegs.GPR.r[i].UL[3], cpuRegs.GPR.r[i].UL[2], cpuRegs.GPR.r[i].UL[1], cpuRegs.GPR.r[i].UL[0]);
		}
#if 1
		std::fprintf(fp, "\nFPR: CR: %08X ACC: %08X", fpuRegs.fcr31, fpuRegs.ACC.UL);
		for (int i = 0; i < 32; i++)
			std::fprintf(fp, " %08X", fpuRegs.fpr[i].UL);
#endif
#if 1
		std::fprintf(fp, "\nVF: ");
		for (int i = 0; i < 32; i++)
			std::fprintf(fp, " %u: %08X %08X %08X %08X", i, VU0.VF[i].UL[0], VU0.VF[i].UL[1], VU0.VF[i].UL[2], VU0.VF[i].UL[3]);
		std::fprintf(fp, "\nVI: ");
		for (int i = 0; i < 32; i++)
			std::fprintf(fp, " %u: %08X", i, VU0.VI[i].UL);
		std::fprintf(fp, "\nACC: %08X %08X %08X %08X Q: %08X P: %08X", VU0.ACC.UL[0], VU0.ACC.UL[1], VU0.ACC.UL[2], VU0.ACC.UL[3], VU0.q.UL, VU0.p.UL);
		std::fprintf(fp, " MAC %08X %08X %08X %08X", VU0.micro_macflags[3], VU0.micro_macflags[2], VU0.micro_macflags[1], VU0.micro_macflags[0]);
		std::fprintf(fp, " CLIP %08X %08X %08X %08X", VU0.micro_clipflags[3], VU0.micro_clipflags[2], VU0.micro_clipflags[1], VU0.micro_clipflags[0]);
		std::fprintf(fp, " STATUS %08X %08X %08X %08X", VU0.micro_statusflags[3], VU0.micro_statusflags[2], VU0.micro_statusflags[1], VU0.micro_statusflags[0]);
#endif
		std::fprintf(fp, "\n");
#else
		std::fprintf(fp, "%08X (%u): %08X %08X %08X\n", cpuRegs.pc, cpuRegs.cycle, hash, hashf, hashi);
#endif
		// std::fflush(fp);
	}
#endif
#if 0
	if (cpuRegs.cycle == 0)
		pauseAAA();
#endif
}
#endif

// Called when a block under manual protection fails it's pre-execution integrity check.
// (meaning the actual code area has been modified -- ie dynamic modules being loaded or,
//  less likely, self-modifying code)
void dyna_block_discard(u32 start, u32 sz)
{
	eeRecPerfLog.Write(Color_StrongGray, "Clearing Manual Block @ 0x%08X  [size=%d]", start, sz * 4);
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		if (FullTLBStats::g_enabled)
			FullTLBStats::RecordDiscard(start);
		const int index = recBlocks.Index(start);
		BASEBLOCKEX* block = recBlocks[index];
		if (block && block->startpc == start)
		{
			PC_GETBLOCK(start)->SetFnptr((uptr)JITCompile);
			recBlocks.Remove(index, index);
		}
		return;
	}
	recClear(start, sz);
}

// called when a page under manual protection has been run enough times to be a candidate
// for being reset under the faster vtlb write protection.  All blocks in the page are cleared
// and the block is re-assigned for write protection.
void dyna_page_reset(u32 start, u32 sz)
{
	recClear(start & ~0xfffUL, 0x400);
	manual_counter[start >> 12]++;
	mmap_MarkCountedRamPage(start);
}


static u32 recFullTLBRevalidateFetchGuard(FullTLBFetchGuard* guard);

// Returns 1 when the block may run in the current context, 2 when one of its fetch pages
// is not in the TLB (take the fetch exception), 0 to discard. The folded Status must still
// select the compile-time translation mode. The ASID only matters for fetch pages that go
// through the TLB; those are translated again, so processes sharing a physical text page
// (fork, the same binary, global kernel module mappings) share the block. Data accesses
// compare the translation cache with the keys published here.
// PCSX2_FULLTLB_STATS only: catch a Status/Config/EntryHi writer that forgot to refresh
// EEMemory::g_recompilerJitContextKeys (block entries trust them). Reports once, then repairs.
static void recFullTLBCheckContextKeys(u32 startpc)
{
	const u32 key0 = EEMemory::GetRecompilerJitTranslationContextKey(false);
	const u32 key1 = EEMemory::GetRecompilerJitTranslationContextKey(true);
	if (key0 == EEMemory::g_recompilerJitContextKeys[0] && key1 == EEMemory::g_recompilerJitContextKeys[1])
		return;
	static bool s_reported = false;
	if (!s_reported)
	{
		s_reported = true;
		Console.Error("[FullTLBStats] stale JIT context keys at block %08x: have %08x/%08x, want %08x/%08x",
			startpc, EEMemory::g_recompilerJitContextKeys[0], EEMemory::g_recompilerJitContextKeys[1], key0, key1);
	}
	EEMemory::UpdateRecompilerJitContextKeys();
}

static u32 recFullTLBContextGuard(FullTLBContextGuard* guard)
{
	u32 reason;
	const u32 asid = cpuRegs.CP0.n.EntryHi & 0xff;
	if ((cpuRegs.CP0.n.Config & 0x10007) != guard->config_key)
		reason = FullTLBStats::ReasonConfig;
	else if (EEMmu::TranslationStatusKey(cpuRegs.CP0.n.Status.val) != guard->status_key)
		reason = FullTLBStats::ReasonStatus;
	else
	{
		if (asid != guard->asid)
		{
			for (FullTLBFetchGuard* fetch_guard : guard->fetch_guards)
			{
				if (!fetch_guard)
					continue;
				const u32 result = recFullTLBRevalidateFetchGuard(fetch_guard);
				if (result != 1)
				{
					if (result == 0)
						FullTLBStats::g_last_discard_reason = FullTLBStats::ReasonAsid;
					return result;
				}
			}
		}

		guard->raw_status = cpuRegs.CP0.n.Status.val & 0x1e;
		guard->asid = asid;
		guard->translation_keys[0] = EEMemory::GetRecompilerJitTranslationContextKey(false);
		guard->translation_keys[1] = EEMemory::GetRecompilerJitTranslationContextKey(true);
		EEMemory::UpdateRecompilerJitContextKeys();
		FullTLBStats::Add(FullTLBStats::ContextContinued);
		return 1;
	}

	FullTLBStats::g_last_discard_reason = reason;
	return 0;
}

// A TLBWR/TLBWI replaced the entry this fetch page was translated through. Linux refills
// the TLB constantly, and the same mapping often comes back in another slot, so translate
// again and keep the block when the page still maps to the same physical page.
static u32 recFullTLBFetchGuard(FullTLBFetchGuard* guard)
{
	return recFullTLBRevalidateFetchGuard(guard);
}

static u32 recFullTLBRevalidateFetchGuard(FullTLBFetchGuard* guard)
{
	const EEMmu::TranslationResult translation = EEMemory::ProbeFetchTranslation(guard->virtual_page);
	if (translation.fault == EEMmu::Fault::Refill || translation.fault == EEMmu::Fault::Invalid)
	{
		// The page fell out of the TLB. Keep the block: JITCompile raises the fetch exception
		// without compiling, and after the refill this guard revalidates the new entry.
		FullTLBStats::Add(FullTLBStats::TlbFetchMiss);
		return 2;
	}
	const u32 physical_page = translation.target == EEMmu::Target::Scratchpad ? translation.scratch_offset : translation.paddr;
	if (translation.fault != EEMmu::Fault::None || translation.matched_tlb_index < 0 ||
		translation.target != guard->target || translation.cache_mode != guard->cache_mode ||
		physical_page != guard->physical_page)
	{
		FullTLBStats::g_last_discard_reason = FullTLBStats::ReasonTlbGeneration;
		return 0;
	}

	guard->generation_address = EEMmu::GetTLBEntryGenerationAddress(static_cast<size_t>(translation.matched_tlb_index));
	guard->generation = *guard->generation_address;
	FullTLBStats::Add(FullTLBStats::TlbRevalidated);
	return 1;
}

static void recFinishFullTLBBlockGuard()
{
	s_full_tlb_current_context_guard = nullptr;
}

// Emits a check that `count` guest words at `host` still equal `expected`, jumping to
// DispatchBlockDiscard on any difference (arg1/arg2 must already hold the discard arguments).
// With AVX2, each 8-word run is XORed against the arena copy and ORed into ymm0, then a single
// VPTEST/JNZ replaces 8 CMP/JNE pairs; the remainder (and SSE-only hosts) keep the scalar form.
// ymm0/ymm1 are free at block entry. Needs proper testing in games (manual and Full TLB pages).
static void recEmitCodeContentCheck(const u8* host, const u32* expected, u32 count)
{
	// PCSX2_EE_CODE_CHECK_SCALAR=1 keeps the CMP/JNE form, for A/B timing with one binary.
	static const bool s_use_avx2 = [] {
		const char* scalar = std::getenv("PCSX2_EE_CODE_CHECK_SCALAR");
		return !(scalar && scalar[0] && scalar[0] != '0') && cpuinfo_initialize() && cpuinfo_has_x86_avx2();
	}();

	u32 vector_words = 0;
	if (count >= 8 && s_use_avx2 && x86Emitter::use_avx)
	{
		const u32 words = count & ~7u;
		if (s_code_check_expected_used + words <= CODE_CHECK_ARENA_WORDS)
		{
			u32* const consts = &s_code_check_expected[s_code_check_expected_used];
			s_code_check_expected_used += words;
			std::memcpy(consts, expected, words * sizeof(u32));
			for (u32 c = 0; c < words / 8; c++)
			{
				const xRegisterSSE& acc = (c == 0) ? ymm0 : ymm1;
				xMOVUPS(acc, ptr[host + c * 32]);
				xPXOR(acc, acc, ptr[consts + c * 8]);
				if (c != 0)
					xPOR(ymm0, ymm0, ymm1);
			}
			xPTEST(ymm0, ymm0);
			xVZEROUPPER(); // leaves EFLAGS alone
			xJNE(DispatchBlockDiscard);
			vector_words = words;
		}
		else if (AVX512Profile::Enabled())
		{
			(*AVX512Profile::SoftCounterPtr(AVX512Profile::EeCodeCheckArenaFull))++;
		}
	}

	for (u32 i = vector_words; i < count; i++)
	{
		xCMP(ptr32[host + i * 4], expected[i]);
		xJNE(DispatchBlockDiscard);
	}

	if (AVX512Profile::Enabled())
	{
		xADD(ptr64[AVX512Profile::SoftCounterPtr(AVX512Profile::EeCodeCheckWords)], count);
		if (vector_words)
			xADD(ptr64[AVX512Profile::SoftCounterPtr(AVX512Profile::EeCodeCheckVectorWords)], vector_words);
	}
}

static void memory_protect_recompiled_code(u32 startpc, u32 size)
{
	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		struct ProtectedFetchPage
		{
			EEMemory::FetchPage fetch;
			const u32* translation_generation_address = nullptr;
			u32 translation_generation = 0;
			const u32* write_generation_address = nullptr;
			u32 write_generation = 0;
			u8* writable_code_page = nullptr;
		};

		const u32 status_key = cpuRegs.CP0.n.Status.val & 0x1e;
		const u32 config_key = cpuRegs.CP0.n.Config & 0x10007;
		const u32 asid_key = cpuRegs.CP0.n.EntryHi & 0xff;
		FullTLBContextGuard* const context_guard = &s_full_tlb_context_guards.emplace_back(FullTLBContextGuard{
			status_key, config_key, asid_key,
			{EEMemory::GetRecompilerJitTranslationContextKey(false), EEMemory::GetRecompilerJitTranslationContextKey(true)},
			EEMmu::TranslationStatusKey(cpuRegs.CP0.n.Status.val), {nullptr, nullptr}});
		s_full_tlb_current_context_guard = context_guard;
		const u32 first_virtual_page = startpc & ~vtlb_private::VTLB_PAGE_MASK;
		const u32 last_address = startpc + (size - 1) * sizeof(u32);
		const u32 last_virtual_page = last_address & ~vtlb_private::VTLB_PAGE_MASK;
		const u32 protected_page_count = first_virtual_page == last_virtual_page ? 1 : 2;
		std::array<ProtectedFetchPage, 2> protected_pages;
		protected_pages[0].fetch = s_rec_fetch_page;
		if (protected_page_count == 2)
		{
			// A branch in the final word of a page includes its delay slot from the next
			// virtual page. That page need not be physically contiguous with the first.
			protected_pages[1].fetch = EEMemory::TranslateFetchPage(last_address);
		}

		for (u32 i = 0; i < protected_page_count; i++)
		{
			ProtectedFetchPage& page = protected_pages[i];
			if (page.fetch.translation.matched_tlb_index >= 0)
			{
				const size_t tlb_index = static_cast<size_t>(page.fetch.translation.matched_tlb_index);
				page.translation_generation_address = EEMmu::GetTLBEntryGenerationAddress(tlb_index);
				page.translation_generation = *page.translation_generation_address;
			}
			if (page.fetch.translation.target == EEMmu::Target::Scratchpad)
			{
				page.write_generation_address = EEMemory::GetScratchpadWriteGenerationAddress();
				page.writable_code_page = &eeMem->Scratch[page.fetch.translation.scratch_offset & 0x3fff];
			}
			else
			{
				const u32 physical_page = page.fetch.translation.paddr;
				page.write_generation_address = EEMemory::GetPhysicalWriteGenerationAddress(physical_page);
				// BIOS ROM pages are immutable. RAM remains content-checked because a few DMA paths
				// write through raw host pointers and cannot advance the EE write generation yet.
				if (physical_page < 0x1e000000)
					page.writable_code_page = static_cast<u8*>(PSM(physical_page));
			}
			page.write_generation = *page.write_generation_address;
		}

		// Avoid a runtime TLB lookup at every block entry. Each translated fetch page watches
		// only the TLB entry which supplied it, so unrelated TLBWI/TLBWR operations leave this
		// block alive. The context key still catches privilege, ASID, and direct-segment changes.
		// EEMemory::g_recompilerJitContextKeys is kept current by every Status/Config/EntryHi
		// writer (cpuUpdateOperationMode, WriteCP0Status/Config, MTC0 EntryHi, TLBR, reset,
		// savestate load, debugger). Key [1] holds the translation status key, Config.K0/DCE
		// and the ASID, so one compare replaces reading and masking all three registers, and
		// the keys no longer need publishing here. Needs proper testing.
		if (FullTLBStats::g_enabled)
			xFastCall(reinterpret_cast<const void*>(recFullTLBCheckContextKeys), startpc);
		xLoadFarAddr(arg2reg, context_guard);
		xMOV(eax, ptr32[&EEMemory::g_recompilerJitContextKeys[1]]);
		xCMP(eax, ptr32[arg2reg + static_cast<sptr>(offsetof(FullTLBContextGuard, translation_keys) + 4)]);
		xForwardJE32 mapping_context_matches;

		xMOV(arg1reg, arg2reg);
		xFastCall(reinterpret_cast<const void*>(recFullTLBContextGuard));
		xCMP(eax, 1);
		xForwardJE32 context_still_valid;
		xForwardJA32 context_fetch_missing;
		xMOV(arg1regd, startpc);
		xMOV(arg2regd, size);
		xJMP(DispatchBlockDiscard);
		context_fetch_missing.SetTarget();
		xMOV(ptr32[&cpuRegs.pc], startpc);
		xJMP(JITCompile);
		mapping_context_matches.SetTarget();
		context_still_valid.SetTarget();

		for (u32 i = 0; i < protected_page_count; i++)
		{
			const ProtectedFetchPage& page = protected_pages[i];
			if (!page.translation_generation_address)
				continue;

			const bool scratchpad = page.fetch.translation.target == EEMmu::Target::Scratchpad;
			FullTLBFetchGuard* const fetch_guard = &s_full_tlb_fetch_guards.emplace_back(FullTLBFetchGuard{
				page.translation_generation_address, page.translation_generation, page.fetch.virtual_page,
				scratchpad ? page.fetch.translation.scratch_offset : page.fetch.translation.paddr,
				page.fetch.translation.target, page.fetch.translation.cache_mode});
			context_guard->fetch_guards[i] = fetch_guard;

			xLoadFarAddr(rax, fetch_guard);
			xMOV(arg1reg, ptrNative[rax]);
			xMOV(arg1regd, ptr32[arg1reg]);
			xCMP(arg1regd, ptr32[rax + static_cast<sptr>(offsetof(FullTLBFetchGuard, generation))]);
			xForwardJE32 mapping_entry_unchanged;
			xMOV(arg1reg, rax);
			xFastCall(reinterpret_cast<const void*>(recFullTLBFetchGuard));
			xCMP(eax, 1);
			xForwardJE32 mapping_entry_revalidated;
			xForwardJA32 mapping_entry_missing;
			xMOV(arg1regd, startpc);
			xMOV(arg2regd, size);
			xJMP(DispatchBlockDiscard);
			mapping_entry_missing.SetTarget();
			xMOV(ptr32[&cpuRegs.pc], startpc);
			xJMP(JITCompile);
			mapping_entry_unchanged.SetTarget();
			mapping_entry_revalidated.SetTarget();
		}

		// All Full TLB EE writes advance a physical-page generation. DMA and external writers
		// already call Cpu::Clear(). Check both pages when a cross-page delay slot is present.
		for (u32 i = 0; i < protected_page_count; i++)
		{
			xCMP(ptr32[protected_pages[i].write_generation_address], protected_pages[i].write_generation);
			xForwardJE8 page_unchanged;
			if (FullTLBStats::g_enabled)
				xMOV(ptr32[&FullTLBStats::g_last_discard_reason], FullTLBStats::ReasonWriteGeneration);
			xMOV(arg1regd, startpc);
			xMOV(arg2regd, size);
			xJMP(DispatchBlockDiscard);
			page_unchanged.SetTarget();
		}

		xMOV(arg1regd, startpc);
		xMOV(arg2regd, size);
		// Each virtual page maps to its own host range, so compare one contiguous run per page.
		bool checked_any = false;
		for (u32 i = 0; i < size;)
		{
			const u32 address = startpc + i * sizeof(u32);
			const u32 page_index = (address & ~vtlb_private::VTLB_PAGE_MASK) == first_virtual_page ? 0 : 1;
			const ProtectedFetchPage& page = protected_pages[page_index];
			const u32 page_offset = address & vtlb_private::VTLB_PAGE_MASK;
			const u32 run = std::min(size - i, (vtlb_private::VTLB_PAGE_SIZE - page_offset) / static_cast<u32>(sizeof(u32)));
			if (page.writable_code_page)
			{
				std::array<u32, vtlb_private::VTLB_PAGE_SIZE / sizeof(u32)> expected;
				for (u32 j = 0; j < run; j++)
					expected[j] = EEMemory::Fetch32(page.fetch, address + j * sizeof(u32));
				recEmitCodeContentCheck(page.writable_code_page + page_offset, expected.data(), run);
				checked_any = true;
			}
			i += run;
		}
		if (checked_any && AVX512Profile::Enabled())
			xADD(ptr64[AVX512Profile::SoftCounterPtr(AVX512Profile::EeCodeCheckRuns)], 1);
		return;
	}

	u32 inpage_ptr = HWADDR(startpc);
	const u32 inpage_sz = size * 4;

	// The kernel context register is stored @ 0x800010C0-0x80001300
	// The EENULL thread context register is stored @ 0x81000-....
	const bool contains_thread_stack = ((startpc >> 12) == 0x81) || ((startpc >> 12) == 0x80001);

	// note: blocks are guaranteed to reside within the confines of a single page.
	const vtlb_ProtectionMode PageType = contains_thread_stack ? ProtMode_Manual : mmap_GetRamPageInfo(inpage_ptr);

	switch (PageType)
	{
		case ProtMode_NotRequired:
			break;

		case ProtMode_None:
		case ProtMode_Write:
			mmap_MarkCountedRamPage(inpage_ptr);
			manual_page[inpage_ptr >> 12] = 0;
			break;

		case ProtMode_Manual:
			xMOV(arg1regd, inpage_ptr);
			xMOV(arg2regd, inpage_sz / 4);
			//xMOV( eax, startpc );		// uncomment this to access startpc (as eax) in dyna_block_discard

			// The block is within one page, so the host words are contiguous.
			recEmitCodeContentCheck(static_cast<const u8*>(PSM(inpage_ptr)), static_cast<const u32*>(PSM(inpage_ptr)), inpage_sz / 4);
			if (AVX512Profile::Enabled())
				xADD(ptr64[AVX512Profile::SoftCounterPtr(AVX512Profile::EeCodeCheckRuns)], 1);

			// Tweakpoint!  3 is a 'magic' number representing the number of times a counted block
			// is re-protected before the recompiler gives up and sets it up as an uncounted (permanent)
			// manual block.  Higher thresholds result in more recompilations for blocks that share code
			// and data on the same page.  Side effects of a lower threshold: over extended gameplay
			// with several map changes, a game's overall performance could degrade.

			// (ideally, perhaps, manual_counter should be reset to 0 every few minutes?)

			if (!contains_thread_stack && manual_counter[inpage_ptr >> 12] <= 3)
			{
				// Counted blocks add a weighted (by block size) value into manual_page each time they're
				// run.  If the block gets run a lot, it resets and re-protects itself in the hope
				// that whatever forced it to be manually-checked before was a 1-time deal.

				// Counted blocks have a secondary threshold check in manual_counter, which forces a block
				// to 'uncounted' mode if it's recompiled several times.  This protects against excessive
				// recompilation of blocks that reside on the same codepage as data.

				// fixme? Currently this algo is kinda dumb and results in the forced recompilation of a
				// lot of blocks before it decides to mark a 'busy' page as uncounted.  There might be
				// be a more clever approach that could streamline this process, by doing a first-pass
				// test using the vtlb memory protection (without recompilation!) to reprotect a counted
				// block.  But unless a new algo is relatively simple in implementation, it's probably
				// not worth the effort (tests show that we have lots of recompiler memory to spare, and
				// that the current amount of recompilation is fairly cheap).

				xADD(ptr16[&manual_page[inpage_ptr >> 12]], size);
				xJC(DispatchPageReset);

				// note: clearcnt is measured per-page, not per-block!
				eeRecPerfLog.Write("Manual block @ %08X : size =%3d  page/offs = 0x%05X/0x%03X  inpgsz = %d  clearcnt = %d",
					startpc, size, inpage_ptr >> 12, inpage_ptr & 0xfff, inpage_sz, manual_counter[inpage_ptr >> 12]);
			}
			else
			{
				eeRecPerfLog.Write("Uncounted Manual block @ 0x%08X : size =%3d page/offs = 0x%05X/0x%03X  inpgsz = %d",
					startpc, size, inpage_ptr >> 12, inpage_ptr & 0xfff, inpage_sz);
			}
			break;
	}
}

// Skip MPEG Game-Fix
static bool skipMPEG_By_Pattern(u32 sPC)
{
	if (EmuConfig.Cpu.EnableExperimentalEETLB || !CHECK_SKIPMPEGHACK)
		return 0;

	// sceMpegIsEnd: lw reg, 0x40(a0); jr ra; lw v0, 0(reg)
	if ((s_nEndBlock == sPC + 12) &&
		(EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(sPC + 4) : memRead32(sPC + 4)) == 0x03e00008)
	{
		const u32 code = EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(sPC) : memRead32(sPC);
		const u32 p1 = 0x8c800040;
		const u32 p2 = 0x8c020000 | (code & 0x1f0000) << 5;
		if ((code & 0xffe0ffff) != p1)
			return 0;
		if ((EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(sPC + 8) : memRead32(sPC + 8)) != p2)
			return 0;
		xMOV(ptr32[&cpuRegs.GPR.n.v0.UL[0]], 1);
		xMOV(ptr32[&cpuRegs.GPR.n.v0.UL[1]], 0);
		xMOV(eax, ptr32[&cpuRegs.GPR.n.ra.UL[0]]);
		xMOV(ptr32[&cpuRegs.pc], eax);
		iBranchTest();
		g_branch = 1;
		pc = s_nEndBlock;
		Console.WriteLn(Color_StrongGreen, "sceMpegIsEnd pattern found! Recompiling skip video fix...");
		return 1;
	}
	return 0;
}

static bool recSkipTimeoutLoop(s32 reg, bool is_timeout_loop)
{
	if (EmuConfig.Cpu.EnableExperimentalEETLB || !EmuConfig.Speedhacks.WaitLoop || !is_timeout_loop)
		return false;

	DevCon.WriteLn("[EE] Skipping timeout loop at 0x%08X -> 0x%08X", s_pCurBlockEx->startpc, s_nEndBlock);

	// Keep the existing eight-cycle estimate per iteration. Compare distances
	// rather than absolute end times so the projected loop end cannot wrap.
	xMOV(r12, ptr64[&cpuRegs.cycle]);
	xMOV(rcx, ptr64[&cpuRegs.nextEventCycle]);
	xSUB(rcx, r12);
	xJBE(DispatcherEvent);

	// ADDIU precedes BNE: an initial zero runs 2^32 iterations, not zero.
	xMOV(edx, ptr32[&cpuRegs.GPR.r[reg].UL[0]]);
	xDEC(edx);
	xINC(rdx);
	xMOV(rax, rdx);
	xSHL(rax, 3);
	xCMP(rcx, rax);
	xCMOVB(rax, rcx); // elapsed = min(time to event, time to completion)
	xADD(r12, rax);
	xMOV(ptr64[&cpuRegs.cycle], r12);
	xSHR(rax, 3);
	xJZ(DispatcherEvent); // no complete iteration, leave the entire register alone

	xSUB(rdx, rax);
	xMOVSX(rdx, edx); // ADDIU sign-extends the word without touching bits 64..127
	xMOV(ptr64[&cpuRegs.GPR.r[reg].UD[0]], rdx);
	xJNZ(DispatcherEvent);

	// At exact completion, dispatch the event before any fallthrough instruction.
	xMOV(ptr32[&cpuRegs.pc], s_nEndBlock);
	xCMP(r12, ptr64[&cpuRegs.nextEventCycle]);
	xJAE(DispatcherEvent);
	recBlocks.Link(HWADDR(s_nEndBlock), xJcc32());

	g_branch = 1;
	pc = s_nEndBlock;

	return true;
}

namespace
{
	struct FullTLBCompileScope
	{
		Common::Timer::Value start = 0;
		const u8* start_ptr = nullptr;

		FullTLBCompileScope(u32 startpc)
		{
			if (!FullTLBStats::g_enabled)
				return;
			start = Common::Timer::GetCurrentValue();
			start_ptr = recPtr;
			FullTLBStats::Add(FullTLBStats::Recompiles);
			if (startpc >= 0x80000000)
				FullTLBStats::Add(FullTLBStats::RecompilesKernel);
		}

		~FullTLBCompileScope()
		{
			if (!FullTLBStats::g_enabled)
				return;
			FullTLBStats::g_compile_ticks += Common::Timer::GetCurrentValue() - start;
			if (recPtr > start_ptr)
				FullTLBStats::Add(FullTLBStats::RecompileBytes, static_cast<u32>(recPtr - start_ptr));
		}
	};

	struct FullTLBDiscardSite
	{
		u32 count;
		u32 reasons[FullTLBStats::DiscardContent + 1];
	};

	std::unordered_map<u32, FullTLBDiscardSite> s_full_tlb_discard_sites;
	Common::Timer::Value s_full_tlb_stats_last_report = 0;
	u64 s_full_tlb_stats_last_cycle = 0;

#ifdef _WIN32
	// EE thread sampler for the Full TLB stats. The sampler suspends the EE thread, so it must
	// not allocate or take locks while the thread is stopped (the EE may hold the heap lock).
	struct FullTLBSample
	{
		u64 rip;
		u32 guest_pc;
	};

	static constexpr u32 FULL_TLB_MAX_SAMPLES = 16384;
	std::mutex s_full_tlb_sample_lock;
	FullTLBSample s_full_tlb_samples[FULL_TLB_MAX_SAMPLES];
	u32 s_full_tlb_sample_count = 0;
	std::atomic<HANDLE> s_full_tlb_ee_thread{nullptr};
	DWORD s_full_tlb_ee_thread_id = 0;
	bool s_full_tlb_sampler_started = false;

	void FullTLBSamplerThread()
	{
		timeBeginPeriod(1);
		for (;;)
		{
			Sleep(1);
			const HANDLE thread = s_full_tlb_ee_thread.load();
			if (!thread)
				continue;

			if (SuspendThread(thread) == static_cast<DWORD>(-1))
				continue;
			CONTEXT context = {};
			context.ContextFlags = CONTEXT_CONTROL;
			const BOOL got_context = GetThreadContext(thread, &context);
			const u32 guest_pc = cpuRegs.pc;
			ResumeThread(thread);
			if (!got_context)
				continue;

			std::unique_lock lock(s_full_tlb_sample_lock);
			if (s_full_tlb_sample_count < FULL_TLB_MAX_SAMPLES)
				s_full_tlb_samples[s_full_tlb_sample_count++] = {context.Rip, guest_pc};
		}
	}

	void FullTLBRegisterEEThread()
	{
		if (!FullTLBStats::g_enabled)
			return;

		const DWORD id = GetCurrentThreadId();
		if (id != s_full_tlb_ee_thread_id)
		{
			const HANDLE handle = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, id);
			// The sampler may still be using the old handle; leak it rather than race.
			s_full_tlb_ee_thread.store(handle);
			s_full_tlb_ee_thread_id = id;
		}

		if (!s_full_tlb_sampler_started)
		{
			s_full_tlb_sampler_started = true;
			std::thread(FullTLBSamplerThread).detach();
		}
	}

	std::string FullTLBHostSymbol(u64 rip)
	{
		static bool initialized = false;
		if (!initialized)
		{
			initialized = true;
			SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
			SymInitialize(GetCurrentProcess(), nullptr, TRUE);
		}

		alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 256];
		SYMBOL_INFO* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
		symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
		symbol->MaxNameLen = 255;
		DWORD64 displacement = 0;
		if (SymFromAddr(GetCurrentProcess(), rip, &displacement, symbol))
			return symbol->Name;

		HMODULE module = nullptr;
		char module_name[MAX_PATH] = {};
		if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCSTR>(rip), &module) &&
			GetModuleFileNameA(module, module_name, MAX_PATH))
		{
			const char* base = std::strrchr(module_name, '\\');
			return fmt::format("{}!?", base ? base + 1 : module_name);
		}
		return "?";
	}

	void FullTLBReportSamples()
	{
		std::vector<FullTLBSample> samples;
		{
			std::unique_lock lock(s_full_tlb_sample_lock);
			samples.assign(s_full_tlb_samples, s_full_tlb_samples + s_full_tlb_sample_count);
			s_full_tlb_sample_count = 0;
		}
		if (samples.empty())
			return;

		const u64 ee_begin = reinterpret_cast<u64>(SysMemory::GetEERec());
		const u64 ee_end = reinterpret_cast<u64>(SysMemory::GetEERecEnd());
		const u64 iop_begin = reinterpret_cast<u64>(SysMemory::GetIOPRec());
		const u64 iop_end = reinterpret_cast<u64>(SysMemory::GetIOPRecEnd());
		const u64 vu0_begin = reinterpret_cast<u64>(SysMemory::GetVU0Rec());
		const u64 vu0_end = reinterpret_cast<u64>(SysMemory::GetVU0RecEnd());
		const u64 vu1_begin = reinterpret_cast<u64>(SysMemory::GetVU1Rec());
		const u64 vu1_end = reinterpret_cast<u64>(SysMemory::GetVU1RecEnd());

		// Map EE JIT samples to blocks. recBlocks is EE-thread state, and this runs on the EE thread.
		std::vector<std::pair<u64, const BASEBLOCKEX*>> blocks;
		for (int i = 0;; i++)
		{
			const BASEBLOCKEX* block = recBlocks[i];
			if (!block)
				break;
			blocks.emplace_back(block->fnptr, block);
		}
		std::sort(blocks.begin(), blocks.end(),
			[](const auto& a, const auto& b) { return a.first < b.first; });

		std::unordered_map<std::string, u32> buckets;
		std::unordered_map<u64, std::string> symbol_cache;
		u32 jit_kernel = 0, jit_user = 0, ee_jit = 0;
		for (const FullTLBSample& sample : samples)
		{
			std::string key;
			if (sample.rip >= ee_begin && sample.rip < ee_end)
			{
				ee_jit++;
				if (sample.guest_pc >= 0x80000000)
					jit_kernel++;
				else
					jit_user++;

				auto it = std::upper_bound(blocks.begin(), blocks.end(), sample.rip,
					[](u64 rip, const auto& b) { return rip < b.first; });
				if (it != blocks.begin() && sample.rip < std::prev(it)->first + std::prev(it)->second->x86size)
				{
					const BASEBLOCKEX* block = std::prev(it)->second;
					const u32 offset = static_cast<u32>(sample.rip - block->fnptr);
					key = fmt::format("EEJIT blk {:08x} (+{:x}/{:x})", block->startpc, offset & ~0x3fu, block->x86size);
				}
				else if (sample.rip < reinterpret_cast<u64>(s_ee_rec_dispatchers_end))
				{
					key = "EEJIT dispatchers/kernels";
				}
				else
				{
					key = "EEJIT other (thunk/discarded)";
				}
			}
			else if (sample.rip >= iop_begin && sample.rip < iop_end)
				key = "IOP JIT";
			else if (sample.rip >= vu0_begin && sample.rip < vu0_end)
				key = "VU0 JIT";
			else if (sample.rip >= vu1_begin && sample.rip < vu1_end)
				key = "VU1 JIT";
			else
			{
				auto it = symbol_cache.find(sample.rip);
				if (it == symbol_cache.end())
					it = symbol_cache.emplace(sample.rip, FullTLBHostSymbol(sample.rip)).first;
				key = it->second;
			}
			buckets[key]++;
		}

		std::vector<std::pair<std::string, u32>> sorted(buckets.begin(), buckets.end());
		std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
		const double total = static_cast<double>(samples.size());
		Console.WriteLn("[FullTLBStats]   samples=%zu eejit=%.1f%% (guest kernel %u user %u)", samples.size(),
			ee_jit * 100.0 / total, jit_kernel, jit_user);
		const size_t top = std::min<size_t>(sorted.size(), 20);
		for (size_t i = 0; i < top; i++)
			Console.WriteLn("[FullTLBStats]     %5.1f%% %s", sorted[i].second * 100.0 / total, sorted[i].first.c_str());
	}
#else
	void FullTLBRegisterEEThread() {}
	void FullTLBReportSamples() {}
#endif
} // namespace

void FullTLBStats::RecordDiscard(u32 startpc)
{
	const u32 reason = g_last_discard_reason <= DiscardContent ? g_last_discard_reason : DiscardContent;
	g_last_discard_reason = ReasonContent;
	g_counters[reason]++;
	g_counters[startpc >= 0x80000000 ? DiscardKernel : DiscardUser]++;
	FullTLBDiscardSite& site = s_full_tlb_discard_sites[startpc];
	site.count++;
	site.reasons[reason]++;
}

void FullTLBStats::MaybeReport()
{
	const Common::Timer::Value now = Common::Timer::GetCurrentValue();
	if (s_full_tlb_stats_last_report == 0)
	{
		s_full_tlb_stats_last_report = now;
		return;
	}

	const double elapsed = Common::Timer::ConvertValueToSeconds(now - s_full_tlb_stats_last_report);
	if (elapsed < 1.0)
		return;
	s_full_tlb_stats_last_report = now;

	const u32* c = g_counters;
	const double ee_speed = static_cast<double>(cpuRegs.cycle - s_full_tlb_stats_last_cycle) * 100.0 / (PS2CLK * elapsed);
	s_full_tlb_stats_last_cycle = cpuRegs.cycle;
	Console.WriteLn("[FullTLBStats] EE speed=%.1f%% of real time", ee_speed);
	const double compile_pct = Common::Timer::ConvertValueToSeconds(g_compile_ticks) * 100.0 / elapsed;
	Console.WriteLn("[FullTLBStats] %.2fs compile=%.1f%% recompiles=%u (kernel %u) bytes=%u | "
					"discards status=%u config=%u asid=%u tlbgen=%u writegen=%u content=%u (kernel %u user %u) | "
					"jit_resets=%u recClear=%u | fastmem_faults=%u (slowpath %u) | "
					"xlat_miss page=%u context=%u gen=%u | events=%u | continued=%u tlb_revalidated=%u tlb_fetch_miss=%u",
		elapsed, compile_pct, c[Recompiles], c[RecompilesKernel], c[RecompileBytes],
		c[DiscardStatus], c[DiscardConfig], c[DiscardAsid], c[DiscardTlbGeneration], c[DiscardWriteGeneration],
		c[DiscardContent], c[DiscardKernel], c[DiscardUser],
		c[JitResets], c[RecClears], c[FastmemFaults], c[FastmemFaultsSlowpath],
		c[TranslationMissPage], c[TranslationMissContext], c[TranslationMissGeneration], c[EventTests],
		c[ContextContinued], c[TlbRevalidated], c[TlbFetchMiss]);

	static constexpr const char* exc_names[32] = {"Int", "Mod", "TLBL", "TLBS", "AdEL", "AdES", "IBE", "DBE",
		"Sys", "Bp", "RI", "CpU", "Ov", "Tr", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24",
		"25", "26", "27", "28", "29", "30", "31"};
	std::string exc_line;
	for (u32 i = 0; i < 32; i++)
	{
		if (g_exceptions[i])
			exc_line += fmt::format(" {}={}", exc_names[i], g_exceptions[i]);
	}
	if (!exc_line.empty())
		Console.WriteLn("[FullTLBStats]   exceptions:%s", exc_line.c_str());

	if (!s_full_tlb_discard_sites.empty())
	{
		std::vector<std::pair<u32, FullTLBDiscardSite>> sites(s_full_tlb_discard_sites.begin(), s_full_tlb_discard_sites.end());
		const size_t top = std::min<size_t>(sites.size(), 8);
		std::partial_sort(sites.begin(), sites.begin() + top, sites.end(),
			[](const auto& a, const auto& b) { return a.second.count > b.second.count; });
		std::string line;
		for (size_t i = 0; i < top; i++)
		{
			const FullTLBDiscardSite& site = sites[i].second;
			line += fmt::format(" {:08x}x{}(st{}/cf{}/as{}/tg{}/wg{}/ct{})", sites[i].first, site.count,
				site.reasons[DiscardStatus], site.reasons[DiscardConfig], site.reasons[DiscardAsid],
				site.reasons[DiscardTlbGeneration], site.reasons[DiscardWriteGeneration], site.reasons[DiscardContent]);
		}
		Console.WriteLn("[FullTLBStats]   top discards (%zu sites):%s", sites.size(), line.c_str());
		s_full_tlb_discard_sites.clear();
	}

	FullTLBReportSamples();

	std::fill(std::begin(g_counters), std::end(g_counters), 0u);
	std::fill(std::begin(g_exceptions), std::end(g_exceptions), 0u);
	g_compile_ticks = 0;
}

static void recPromoteCarry(u32 start)
{
	// Invoked at the original entry, before any guest instruction has run.
	const int index = recBlocks.Index(start);
	if (index < 0 || recBlocks[index]->startpc != start)
		return;
	s_tier_pending[start] = {EETier::Mode::Carry};
	PC_GETBLOCK(start)->SetFnptr((uptr)JITCompile);
	recBlocks.Remove(index, index);
}

static u8* recCarryAdapter(u32 from, u32 to, u8* body, u32 live_in)
{
	// A popular destination may resolve many incoming edges at once. Leave
	// the code cache's normal 64 KiB safety margin for finishing this block.
	u8* entry = xGetPtr();
	if (entry >= recPtrEnd)
		return nullptr;
	if (s_count_enabled)
		xADD(ptr64[&s_adapter_count], 1);
	EECarry::Transfer(from, to,
		[](int guest, int host) { xMOV(ptr64[&cpuRegs.GPR.r[guest]], xRegister64(host)); },
		[](int dst, int src) { xMOV(xRegister64(dst), xRegister64(src)); },
		[](int host, int guest) { xMOV(xRegister64(host), ptr64[&cpuRegs.GPR.r[guest]]); }, live_in);
	xJMP(body);
	return entry;
}

static s32* recCarryExit(const EECarry::Block& block, u32 target)
{
	// The sign flag comes from the same cycle comparison as iBranchTest.
	// Invalidated and incompatible successors fall through to the spill path.
	xCMP(rax, ptr64[&cpuRegs.nextEventCycle]);
	s32* link = xJcc32(Jcc_Signed);
	// Only MOVs before the second JS: preserve the scheduler comparison.
	xMOV(ptr64[&cpuRegs.cycle], rax);
	for (u32 mask = block.mask; mask; mask &= mask - 1)
	{
		const int reg = std::countr_zero(mask);
		xMOV(ptr64[&cpuRegs.GPR.r[reg]], xRegister64(block.Host(reg)));
	}
	xMOV(ptr32[&cpuRegs.pc], target);
	if (s_count_record < 0)
	{
		recBlocks.Link(target, xJcc32(Jcc_Signed));
		xJMP(DispatcherEvent);
		return link;
	}
	// The counters clobber flags, so branch before touching them.
	xForwardJS32 ordinary;
	recCount(CountEvent);
	xJMP(DispatcherEvent);
	ordinary.SetTarget();
	recCount(CountSpill);
	recBlocks.Link(target, xJcc32());
	return link;
}

static void recCarryALU(const EECarry::Block& block, u32 word)
{
	const unsigned rs = (word >> 21) & 31;
	const unsigned rt = (word >> 16) & 31;
	const unsigned op = word >> 26;
	const unsigned rd = op ? rt : (word >> 11) & 31;
	const xRegister64 dst(block.Host(rd));
	// Preserve the old right operand for instructions such as SUBU rt, rs, rt.
	const xRegister64 out = (!op && rd == rt && rs != rt) ? rcx : dst;
	const xRegister32 low(out.Id);
	if (!rs)
		xXOR(low, low);
	else
		xMOV(out, xRegister64(block.Host(rs)));

	switch (op)
	{
		case 9:
			xADD(low, static_cast<s16>(word));
			xMOVSX(out, low);
			break;
		case 25: xADD(out, static_cast<s16>(word)); break;
		case 12: xAND(low, word & 0xffff); break;
		case 13: xOR(out, word & 0xffff); break;
		case 14: xXOR(out, word & 0xffff); break;
		case 0:
		{
			const unsigned fn = word & 63;
			if (rt)
			{
				const xRegister64 rhs(block.Host(rt));
				switch (fn)
				{
					case 0x21: xADD(low, xRegister32(rhs.Id)); break;
					case 0x23: xSUB(low, xRegister32(rhs.Id)); break;
					case 0x24: xAND(out, rhs); break;
					case 0x25: xOR(out, rhs); break;
					case 0x26: xXOR(out, rhs); break;
					case 0x2d: xADD(out, rhs); break;
					case 0x2f: xSUB(out, rhs); break;
				}
			}
			else if (fn == 0x24)
				xXOR(low, low);
			if (fn == 0x21 || fn == 0x23)
				xMOVSX(out, low);
			xMOV(dst, out);
			break;
		}
	}
}

// The conditions on a carry block which do not depend on its instruction words.
// Returns the Gate bits which forbid it.
static u32 recCarryGate(u32 start, u32 branch_to)
{
	u32 gate = 0;
	if (start >= Ps2MemSize::ExposedRam ||
		branch_to >= Ps2MemSize::ExposedRam || s_nEndBlock >= Ps2MemSize::ExposedRam)
		gate |= GateOutsideRam;
	if ((start >> 12) != ((s_nEndBlock - 1) >> 12))
		gate |= GatePageCross;
	if (EmuConfig.Gamefixes.GoemonTlbHack)
		gate |= GateGameFix;
	if (s_nBlockFF && EmuConfig.Speedhacks.WaitLoop)
		gate |= GateWaitLoop;
	if (EmuConfig.EnablePatches && Patch::HasDynamicPatches())
		gate |= GatePatches;
	for (u32 addr = start; addr < s_nEndBlock; addr += 4)
	{
		if (isBreakpointNeeded(addr) || isMemcheckNeeded(addr))
			return gate | GateBreakpoint;
	}
	return gate;
}

static void recCarryReasons(CountRecord& record, u32 start, u32 gate)
{
	// Without tier 2 or above, report what tier 4 would accept.
	// Indirect exits have no static target (-1); leave those to Classify().
	gate |= recCarryGate(start, s_branchTo == 0xffffffff ? 0 : s_branchTo);
	record.reasons = gate ? EECarry::RejectGate : 0;
	record.detail = gate;
	const u32* words = static_cast<const u32*>(PSM(start));
	if (!words)
		return;
	const u32 count = (s_nEndBlock - start) / 4;
	const bool extended = !s_carry_enabled || s_carry_links.adapt != nullptr;
	const bool shifts = !s_carry_enabled || s_ir_enabled;
	record.reasons |= EECarry::Classify(words, count, extended, shifts);
	record.detail |= EECarry::Details(words, count, extended, shifts);
}

static bool recTryCarry(u32 start)
{
	// Never bypass an entry hook, a manual code check or a debugger stop.
	if (!s_carry_enabled || xGetPtr() != s_count_start || recCarryGate(start, s_branchTo))
		return false;

	const u32 count = (s_nEndBlock - start) / 4;
	const u32* words = static_cast<const u32*>(PSM(start));
	EECarry::Block block;
	if (!block.Decode(words, count, s_carry_links.adapt != nullptr, s_ir_enabled))
		return false;

	if (s_tier_plan.mode != EETier::Mode::Carry)
	{
		auto& visits = s_carry_counts.emplace_back(1024);
		xMOV64(rax, reinterpret_cast<uptr>(&visits));
		xDEC(ptr32[rax]);
		xForwardJNZ32 cold;
		xFastCall((const void*)recPromoteCarry, start);
		xJMP(DispatcherReg);
		cold.SetTarget();
		return false;
	}

	EEIntegerIR::Program ir;
	if (s_ir_enabled && !ir.Build(words, count - 2, (s_ir_diag & 1) != 0))
		return false;
	if (!(s_ir_diag & 2))
		ir.live_in = ~0u;
	s_carry_blocks++;
	// No memory accesses, calls or exceptions in these guest blocks. Keep
	// the cycle accumulator live until the first event or ordinary exit.
	xMOV(rax, ptr64[&cpuRegs.cycle]);
	for (u32 mask = block.mask & ir.live_in; mask; mask &= mask - 1)
	{
		const int reg = std::countr_zero(mask);
		xMOV(xRegister64(block.Host(reg)), ptr64[&cpuRegs.GPR.r[reg]]);
	}
	u8* body = xGetPtr();
	recCount(CountBody);
	if (s_join_measure)
		xADD(ptr64[&s_join_stats.entries], 1);
	const u8* ops = xGetPtr();
	if (s_count_record >= 0)
		s_count_records[s_count_record].carry = true;
	for (u32 i = 0; i < count; i++)
	{
		const u32 word = words[i];
		s_nBlockCycles += (word ? GetInstruction(word).cycles : 9) * (2 - ((cpuRegs.CP0.n.Config >> 18) & 1));
		if (s_ir_enabled || !word || i >= count - 2)
			continue;
		recCarryALU(block, word);
	}
	if (s_ir_enabled)
	{
		static const bool bmi2 = cpuinfo_initialize() && cpuinfo_has_x86_bmi2();
		for (unsigned i = 0; i < ir.count; i++)
			EEIntegerIR::Emit(block, ir.nodes[i], bmi2);
		s_ir_input += ir.input;
		s_ir_output += ir.count;
		s_ir_bytes += static_cast<u32>(xGetPtr() - ops);
		if (s_ir_diag >= 0)
			Console.WriteLn("[EE IR Layout] pc=%08x body_mod64=%u loads=%u bytes=%u", start,
				static_cast<u32>(reinterpret_cast<uptr>(body) & 63), static_cast<u32>(std::popcount(block.mask & ir.live_in)),
				static_cast<u32>(xGetPtr() - ops));
	}
	xADD(rax, scaleblockcycles());
	s32* fallthrough = nullptr;
	if ((block.branch >> 26) != 2)
	{
		const u32 rs = (block.branch >> 21) & 31;
		const u32 rt = (block.branch >> 16) & 31;
		if (rs && rt)
			xCMP(xRegister64(block.Host(rs)), xRegister64(block.Host(rt)));
		else if (rs || rt)
			xCMP(xRegister64(block.Host(rs | rt)), 0);
		else
			xCMP(eax, eax);
		xForwardJump32 taken((block.branch >> 26) == 4 ? Jcc_Equal : Jcc_NotEqual);
		fallthrough = recCarryExit(block, s_nEndBlock);
		taken.SetTarget();
	}
	s32* branch = recCarryExit(block, s_branchTo);
	s_carry_links.Publish(start, block.mask, body, ir.live_in);
	if (fallthrough)
		s_carry_links.Connect(start, s_nEndBlock, fallthrough);
	s_carry_links.Connect(start, s_branchTo, branch);
	pc = s_nEndBlock;
	g_branch = 1;
	return true;
}

static void recRecompile(const u32 startpc)
{
	u32 i = 0;
	u32 willbranch3 = 0;
	const FullTLBCompileScope full_tlb_compile_scope(startpc);
	const x86Emitter::PoisonCallClobbersScope poison_call_clobbers_scope;

	pxAssert(startpc);

	// if recPtr reached the mem limit reset whole mem
	if (recPtr >= recPtrEnd)
		eeRecNeedsReset = true;

	if (HWADDR(startpc) == VMManager::Internal::GetCurrentELFEntryPoint())
		VMManager::Internal::EntryPointCompilingOnCPUThread();

	if (eeRecNeedsReset)
	{
		eeRecNeedsReset = false;
		recResetRaw();
	}

	if (EmuConfig.Cpu.EnableExperimentalEETLB)
	{
		// recResetRaw() can run from this function when the code cache rolls over.
		// It deliberately returns every recLUT page to the shared unmapped page, so
		// restore this block's private virtual page before obtaining s_pCurBlock.
		// Otherwise the compiled pointer is written into recLutUnmapped and aliases
		// every virtual address with the same 64KB offset (needs proper testing).
		recMapFullTLBPage(startpc);
		s_full_tlb_current_context_guard = nullptr;
		// A TLB miss here used to unwind out of the JIT through CancelInstruction(), and every
		// unwind went through the Qt event loop. JITCompile dispatches to the vector instead.
		s_rec_fetch_page = EEMemory::TranslateFetchPage(startpc, false);
		// A miss raised while JITCompile is resolving the block start must enter the
		// guest exception vector without publishing a block compiled from paddr 0.
		if (s_rec_fetch_page.translation.fault != EEMmu::Fault::None)
			return;

		// Compiling a branch in the last word of a mapped page must not fetch an
		// unmapped delay-slot page before earlier guest instructions have run. If the
		// branch itself is the block entry, execute it through the precise interpreter
		// path; the TLB fault then reports EPC=branch_pc with Cause.BD set.
		const u32 start_instruction = EEMemory::Fetch32(s_rec_fetch_page, startpc);
		if ((startpc & vtlb_private::VTLB_PAGE_MASK) == vtlb_private::VTLB_PAGE_MASK - 3 &&
			recInstructionHasDelaySlot(start_instruction))
		{
			u32 delay_instruction;
			if (!EEMemory::TryFetch32(startpc + 4, &delay_instruction))
			{
				if (EmuConfig.Cpu.EnableFullTLBDiagnosticTrace)
				{
					Console.WriteLn("[FullTLBTrace] cross-page delay fallback branch=%08x delay=%08x",
						startpc, startpc + 4);
				}
				recExecuteCrossPageBranchInterpreter(startpc);
				return;
			}
		}
	}

	xSetTextPtr(R5900_TEXTPTR);
	xSetPtr(recPtr);
	recPtr = xGetAlignedCallTarget();

	s_pCurBlock = PC_GETBLOCK(startpc);

	pxAssert(s_pCurBlock->GetFnptr() == (uptr)JITCompile);

	s_pCurBlockEx = recBlocks.Get(HWADDR(startpc));
	pxAssert(!s_pCurBlockEx || s_pCurBlockEx->startpc != HWADDR(startpc));

	s_pCurBlockEx = recBlocks.New(HWADDR(startpc), (uptr)recPtr);
	if (s_tier_enabled)
	{
		const auto pending = s_tier_pending.extract(HWADDR(startpc));
		s_tier_plan = pending.empty() ? EETier::Plan{} : pending.mapped();
	}

	pxAssert(s_pCurBlockEx);

	if (HWADDR(startpc) == EELOAD_START)
	{
		// The EELOAD _start function is the same across all BIOS versions
		const u32 mainjump = memRead32(EELOAD_START + 0x9c);
		if (mainjump >> 26 == 3) // JAL
			g_eeloadMain = ((EELOAD_START + 0xa0) & 0xf0000000U) | (mainjump << 2 & 0x0fffffffU);
	}

	if (g_eeloadMain && HWADDR(startpc) == HWADDR(g_eeloadMain))
	{
		xFastCall((void*)eeloadHook);
		if (VMManager::Internal::IsFastBootInProgress())
		{
			// There are four known versions of EELOAD, identifiable by the location of the 'jal' to the EELOAD function which
			// calls ExecPS2(). The function itself is at the same address in all BIOSs after v1.00-v1.10.
			const u32 typeAexecjump = memRead32(EELOAD_START + 0x470); // v1.00, v1.01?, v1.10?
			const u32 typeBexecjump = memRead32(EELOAD_START + 0x5B0); // v1.20, v1.50, v1.60 (3000x models)
			const u32 typeCexecjump = memRead32(EELOAD_START + 0x618); // v1.60 (3900x models)
			const u32 typeDexecjump = memRead32(EELOAD_START + 0x600); // v1.70, v1.90, v2.00, v2.20, v2.30
			if ((typeBexecjump >> 26 == 3) || (typeCexecjump >> 26 == 3) || (typeDexecjump >> 26 == 3)) // JAL to 0x822B8
				g_eeloadExec = EELOAD_START + 0x2B8;
			else if (typeAexecjump >> 26 == 3) // JAL to 0x82170
				g_eeloadExec = EELOAD_START + 0x170;
			else // There might be other types of EELOAD, because these models' BIOSs have not been examined: 18000, 3500x, 3700x, 5500x, and 7900x. However, all BIOS versions have been examined except for v1.01 and v1.10.
				Console.WriteLn("recRecompile: Could not enable launch arguments for fast boot mode; unidentified BIOS version! Please report this to the PCSX2 developers.");
		}
	}

	if (g_eeloadExec && HWADDR(startpc) == HWADDR(g_eeloadExec))
		xFastCall((void*)eeloadHook2);

	g_branch = 0;

	// reset recomp state variables
	s_nBlockCycles = 0;
	s_random_steps = 0;
	s_nBlockInterlocked = false;
	pc = startpc;
	g_cpuHasConstReg = g_cpuFlushedConstReg = 1;
	pxAssert(g_cpuConstRegs[0].UD[0] == 0);

	_initX86regs();
	_initXMMregs();
	vtlb_BeginFullTLBFastmemBlock();

	// Opt-in AVX-512 planning profile; emits nothing unless enabled.
	AVX512Profile::EEBlock* const profile_block = AVX512Profile::NewEEBlock(HWADDR(startpc));
	EEXMMAllocatorStats profile_stats;
	if (profile_block)
	{
		xADD(ptr64[AVX512Profile::Counter(profile_block->counter)], 1);
		g_eeXMMAllocatorStats = &profile_stats;
	}
	s_profile_block = profile_block;

	s_count_record = -1;
	s_count_start = recPtr;
	if (s_count_enabled)
	{
		if (s_count_records.size() < COUNT_RECORDS)
		{
			const bool clean = xGetPtr() == recPtr;
			s_count_record = static_cast<s32>(s_count_records.size());
			s_count_records.push_back({HWADDR(startpc), 0, 0, false, 0});
			recCount(CountEntry);
			if (clean)
				s_count_start = xGetPtr();
		}
		else
			s_count_dropped++;
	}

#ifdef TRACE_BLOCKS
	xFastCall((void*)PreBlockCheck, pc);
#endif

	if (EmuConfig.Gamefixes.GoemonTlbHack)
	{
		if (pc == 0x33ad48 || pc == 0x35060c)
		{
			// 0x33ad48 and 0x35060c are the return address of the function (0x356250) that populate the TLB cache
			xFastCall((void*)GoemonPreloadTlb);
		}
		else if (pc == 0x3563b8)
		{
			// Game will unmap some virtual addresses. If a constant address were hardcoded in the block, we would be in a bad situation.
			eeRecNeedsReset = true;
			// 0x3563b8 is the start address of the function that invalidate entry in TLB cache
			xFastCall((void*)GoemonUnloadTlb, ptr32[&cpuRegs.GPR.n.a0.UL[0]]);
		}
	}

	// go until the next branch
	i = startpc;
	s_nEndBlock = 0xffffffff;
	s_branchTo = -1;

	// Timeout loop speedhack.
	// God of War 2 and other games (e.g. NFS series) have these timeout loops which just spin for a few thousand
	// iterations, usually after kicking something which results in an IRQ, but instead of cancelling the loop,
	// they just let it finish anyway. Such loops look like:
	//
	//   00186D6C addiu  v0,v0, -0x1
	//   00186D70 nop
	//   00186D74 nop
	//   00186D78 nop
	//   00186D7C nop
	//   00186D80 bne    v0, zero, ->$0x00186D6C
	//   00186D84 nop
	//
	// Skipping them entirely seems to have no negative effects, but we skip cycles based on the incoming value
	// if the register being decremented, which appears to vary. So far I haven't seen any which increment instead
	// of decrementing, so we'll limit the test to that to be safe.
	//
	s32 timeout_reg = -1;
	bool is_timeout_loop = true;

	s_join_pc = 0;
	s_join_segment = startpc;
	u32 join_target = 0; // Taken target of the branch that was joined across.
	// Called at a conditional branch which would end the block at i + 8.
	const auto try_join = [&]() {
		if (!s_join_enabled || s_join_pc || s_nEndBlock != i + 8 || s_branchTo == startpc || ((i + 8) ^ startpc) >> 12)
			return false;
		join_target = s_branchTo;
		s_join_pc = s_join_segment = i = i + 8;
		s_branchTo = -1;
		s_nEndBlock = 0xffffffff;
		return true;
	};

	// compile breakpoints as individual blocks
	const int n1 = isBreakpointNeeded(i);
	const int n2 = isMemcheckNeeded(i);
	const int n = std::max<int>(n1, n2);
	if (n != 0)
	{
		s_nEndBlock = i + n * 4;
		goto StartRecomp;
	}

	while (1)
	{
		BASEBLOCK* pblock = PC_GETBLOCK(i);

		// stop before breakpoints
		if (isBreakpointNeeded(i) != 0 || isMemcheckNeeded(i) != 0)
		{
			s_nEndBlock = i;
			break;
		}

		if (i != s_join_segment) // Block size truncation checks.
		{
			if ((i & 0xffc) == 0x0) // breaks blocks at 4k page boundaries
			{
				willbranch3 = 1;
				s_nEndBlock = i;

				eeRecPerfLog.Write("Pagesplit @ %08X : size=%d insts", startpc, (i - startpc) / 4);
				break;
			}

			if (pblock->GetFnptr() != (uptr)JITCompile)
			{
				willbranch3 = 1;
				s_nEndBlock = i;
				break;
			}
		}

		//HUH ? PSM ? whut ? THIS IS VIRTUAL ACCESS GOD DAMMIT
		cpuRegs.code = recFetchInstruction(i);

		if (EmuConfig.Cpu.EnableExperimentalEETLB &&
			(i & vtlb_private::VTLB_PAGE_MASK) == vtlb_private::VTLB_PAGE_MASK - 3 &&
			recInstructionHasDelaySlot(cpuRegs.code))
		{
			u32 delay_instruction;
			if (!EEMemory::TryFetch32(i + 4, &delay_instruction))
			{
				// Publish and run the mapped prefix first. Dispatching the final branch as
				// a new block will then use the interpreter fallback above, preserving the
				// architectural order of the prefix and the delay-slot fetch exception.
				pxAssert(i != startpc);
				willbranch3 = 1;
				s_nEndBlock = i;
				break;
			}
		}

		if (is_timeout_loop)
		{
			if ((cpuRegs.code >> 26) == 9) // ADDIU only; ADDI can trap on overflow.
			{
				// The timeout shortcut subtracts one per iteration, not any negative step.
				if (timeout_reg >= 0 || !_Rs_ || _Rs_ != _Rt_ || _Imm_ != -1)
					is_timeout_loop = false;
				else
					timeout_reg = _Rs_;
			}
			else if ((cpuRegs.code >> 26) == 5)
			{
				// bne
				if (timeout_reg != static_cast<s32>(_Rs_) || _Rt_ != 0 ||
					(EmuConfig.Cpu.EnableExperimentalEETLB ? recFetchInstruction(i + 4) : memRead32(i + 4)) != 0)
					is_timeout_loop = false;
			}
			else if (cpuRegs.code != 0)
			{
				is_timeout_loop = false;
			}
		}

		switch (cpuRegs.code >> 26)
		{
			case 0: // special
				if (_Funct_ == 8 || _Funct_ == 9) // JR, JALR
				{
					s_nEndBlock = i + 8;
					goto StartRecomp;
				}
				else if (_Funct_ == 12 || _Funct_ == 13) // SYSCALL, BREAK
				{
					s_nEndBlock = i + 4; // No delay slot.
					goto StartRecomp;
				}
				break;

			case 1: // regimm

				if (_Rt_ < 4 || (_Rt_ >= 16 && _Rt_ < 20))
				{
					// branches
					s_branchTo = _Imm_ * 4 + i + 4;
					if (s_branchTo > s_join_segment && s_branchTo < i)
						s_nEndBlock = s_branchTo;
					else
						s_nEndBlock = i + 8;

					if (_Rt_ < 2 && try_join())
						continue;
					goto StartRecomp;
				}
				break;

			case 2: // J
			case 3: // JAL
				s_branchTo = (_InstrucTarget_ << 2) | ((i + 4) & 0xf0000000);
				s_nEndBlock = i + 8;
				goto StartRecomp;

			// branches
			case 4:
			case 5:
			case 6:
			case 7:
			case 20:
			case 21:
			case 22:
			case 23:
				s_branchTo = _Imm_ * 4 + i + 4;
				if (s_branchTo > s_join_segment && s_branchTo < i)
					s_nEndBlock = s_branchTo;
				else
					s_nEndBlock = i + 8;

				if ((cpuRegs.code >> 26) < 8 && try_join())
					continue;
				goto StartRecomp;

			case 16: // cp0
				if (_Rs_ == 16)
				{
					if (_Funct_ == 24) // eret
					{
						s_nEndBlock = i + 4;
						goto StartRecomp;
					}
				}
				// Fall through!
				// COP0's branch opcodes line up with COP1 and COP2's

			case 17: // cp1
			case 18: // cp2
				if (_Rs_ == 8)
				{
					// BC1F, BC1T, BC1FL, BC1TL
					// BC2F, BC2T, BC2FL, BC2TL
					s_branchTo = _Imm_ * 4 + i + 4;
					if (s_branchTo > s_join_segment && s_branchTo < i)
						s_nEndBlock = s_branchTo;
					else
						s_nEndBlock = i + 8;

					goto StartRecomp;
				}
				break;
		}

		i += 4;
	}

StartRecomp:

	if (s_join_pc)
	{
		// Undo when nothing followed, when the second block loops onto itself (it
		// would lose its own loop handling), and with VU0 macro code, whose passes
		// and timing lookahead assume straight line code.
		bool cancel = s_nEndBlock == s_join_pc || s_branchTo == s_join_pc;
		for (u32 addr = startpc; !cancel && addr < s_nEndBlock; addr += 4)
		{
			const u32 word = recFetchInstruction(addr);
			const u32 op = word >> 26;
			cancel = op == 18 || op == 54 || op == 62; // COP2, LQC2, SQC2
			// A store (including the delay slot) can invalidate the successor
			// while executing this block. Keep its normal dispatch boundary.
			if (addr < s_join_pc && (GetInstruction(word).flags & IS_STORE))
				cancel = true;
		}
		if (cancel)
		{
			s_nEndBlock = s_join_pc;
			s_branchTo = join_target;
			s_join_pc = 0;
			s_join_segment = startpc;
			willbranch3 = 0;
		}
	}

	s_nBlockFF = false;
	if (!s_join_pc && s_branchTo == startpc && EmuConfig.Speedhacks.WaitLoop &&
		!EmuConfig.Cpu.EnableExperimentalEETLB && !(EmuConfig.EnablePatches && Patch::HasDynamicPatches()))
	{
		EEWaitLoop wait_loop;
		s_nBlockFF = true;
		for (i = startpc; i < s_nEndBlock; i += 4)
		{
			if (!wait_loop.Step(recFetchInstruction(i), i == s_nEndBlock - 8))
			{
				s_nBlockFF = false;
				break;
			}
		}
	}
	else
	{
		is_timeout_loop = false;
	}

	// rec info //
	bool has_cop2_instructions = false;
	{
		if (s_nInstCacheSize < (s_nEndBlock - startpc) / 4 + 1)
		{
			free(s_pInstCache);
			s_nInstCacheSize = (s_nEndBlock - startpc) / 4 + 10;
			s_pInstCache = (EEINST*)malloc(sizeof(EEINST) * s_nInstCacheSize);
			pxAssert(s_pInstCache != NULL);
		}

		EEINST* pcur = s_pInstCache + (s_nEndBlock - startpc) / 4;
		_recClearInst(pcur);
		pcur->info = 0;

		for (i = s_nEndBlock; i > startpc; i -= 4)
		{
			cpuRegs.code = recFetchInstruction(i - 4);
			// The taken exit leaves in the middle, so everything is live there.
			if (i == s_join_pc)
				_recClearInst(pcur);
			pcur[-1] = pcur[0];
			recBackpropBSC(cpuRegs.code, pcur - 1, pcur);
			pcur--;

			has_cop2_instructions |= (_Opcode_ == 022 || _Opcode_ == 066 || _Opcode_ == 076);
		}
	}

	// eventually we'll want to have a vector of passes or something.
	if (has_cop2_instructions)
	{
		COP2MicroFinishPass().Run(startpc, s_nEndBlock, s_pInstCache + 1);

		if (EmuConfig.Speedhacks.vuFlagHack)
			COP2FlagHackPass().Run(startpc, s_nEndBlock, s_pInstCache + 1);
	}

#ifdef DUMP_BLOCKS
	ZydisDecoder disas_decoder;
	ZydisDecoderInit(&disas_decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);

	ZydisFormatter disas_formatter;
	ZydisFormatterInit(&disas_formatter, ZYDIS_FORMATTER_STYLE_INTEL);

	s_old_print_address = (ZydisFormatterFunc)&ZydisFormatterPrintAddressAbsolute;
	ZydisFormatterSetHook(&disas_formatter, ZYDIS_FORMATTER_FUNC_PRINT_ADDRESS_ABS, (const void**)&s_old_print_address);
	s_old_print_disp = (ZydisFormatterFunc)&ZydisFormatterPrintDisplacement;
	ZydisFormatterSetHook(&disas_formatter, ZYDIS_FORMATTER_FUNC_PRINT_DISP, (const void**)&s_old_print_disp);

#if 0
	const bool dump_block = (startpc == 0x00000000);
#elif 1
	const bool dump_block = true;
#else
	const bool dump_block = false;
#endif
#endif

	// Detect and handle self-modified code
	memory_protect_recompiled_code(startpc, (s_nEndBlock - startpc) >> 2);

	// Skip Recompilation if sceMpegIsEnd Pattern detected
	const bool doRecompilation = !skipMPEG_By_Pattern(startpc) && !recSkipTimeoutLoop(timeout_reg, is_timeout_loop);

	if (s_count_record >= 0)
	{
		const u32 gate = (willbranch3 ? GateSplit : 0) | (doRecompilation ? 0 : GateSkipped) |
			(xGetPtr() != s_count_start ? GateHook : 0);
		recCarryReasons(s_count_records[s_count_record], startpc, gate);
	}

	if (doRecompilation && (willbranch3 || s_join_pc || !recTryCarry(startpc)))
	{
		if (s_join_measure)
			xADD(ptr64[&s_join_stats.entries], 1);
		// Finally: Generate x86 recompiled code!
		g_pCurInstInfo = s_pInstCache;
		while (!g_branch && pc < s_nEndBlock)
		{
#ifdef DUMP_BLOCKS
			if (dump_block)
			{
				std::string disasm;
				disR5900Fasm(disasm, recFetchInstruction(pc), pc, false);
				fprintf(stderr, "Compiling %08X %s\n", pc, disasm.c_str());

				const u8* inst_start = x86Ptr;
				recompileNextInstruction(false, false);

				const u8* inst_ptr = inst_start;
				ZyanUSize inst_length = static_cast<ZyanUSize>(x86Ptr - inst_start);

				ZydisDecodedInstruction instruction;
				ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];

				while (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&disas_decoder, inst_ptr, inst_length, &instruction, operands)))
				{
					char buffer[256];
					ZyanStatus status = ZydisFormatterFormatInstruction(
						&disas_formatter,
						&instruction,
						operands,
						instruction.operand_count,
						buffer,
						sizeof(buffer),
						reinterpret_cast<ZyanU64>(inst_ptr),
						nullptr);

					if (ZYAN_SUCCESS(status))
						std::fprintf(stderr, "    %016" PRIX64 "    %s\n", reinterpret_cast<u64>(inst_ptr), buffer);

					inst_ptr += instruction.length;
					inst_length -= instruction.length;
				}
			}
			else
			{
				recompileNextInstruction(false, false);
			}
#else
			recompileNextInstruction(false, false); // For the love of recursion, batman!
#endif
		}
	}

	// A constant or unconditional branch never reached the second block, so a
	// split scheduled for its end does not apply.
	if (s_join_pc)
		willbranch3 = 0;

	pxAssert((pc - startpc) >> 2 <= 0xffff);
	s_pCurBlockEx->size = (pc - startpc) >> 2;
	if (s_count_record >= 0)
		s_count_records[s_count_record].size = (pc - startpc) >> 2;

	if (!EmuConfig.Cpu.EnableExperimentalEETLB && HWADDR(pc) <= Ps2MemSize::ExposedRam)
	{
		BASEBLOCKEX* oldBlock;
		int i;

		i = recBlocks.LastIndex(HWADDR(pc) - 4);
		while ((oldBlock = recBlocks[i--]))
		{
			if (oldBlock == s_pCurBlockEx)
				continue;
			if (oldBlock->startpc >= HWADDR(pc))
				continue;
			if ((oldBlock->startpc + oldBlock->size * 4) <= HWADDR(startpc))
				break;

			if (memcmp(&recRAMCopy[oldBlock->startpc], PSM(oldBlock->startpc),
					oldBlock->size * 4))
			{
				recClear(startpc, (pc - startpc) / 4);
				s_pCurBlockEx = recBlocks.Get(HWADDR(startpc));
				pxAssert(s_pCurBlockEx->startpc == HWADDR(startpc));
				break;
			}
		}

		memcpy(&recRAMCopy[HWADDR(startpc)], PSM(startpc), pc - startpc);
	}

	s_pCurBlock->SetFnptr((uptr)recPtr);

	if (!EmuConfig.Cpu.EnableExperimentalEETLB && !(pc & 0x10000000))
		maxrecmem = std::max((pc & ~0xa0000000), maxrecmem);

	if (g_branch == 2)
	{
		// Branch type 2 - This is how I "think" this works (air):
		// Performs a branch/event test but does not actually "break" the block.
		// This allows exceptions to be raised, and is thus sufficient for
		// certain types of things like SYSCALL, EI, etc.  but it is not sufficient
		// for actual branching instructions.

		iFlushCall(FLUSH_EVERYTHING);
		iBranchTest();
	}
	else
	{
		if (g_branch)
			pxAssert(!willbranch3);

		if (willbranch3 || !g_branch)
		{

			iFlushCall(FLUSH_EVERYTHING);

			// Split Block concatenation mode.
			// This code is run when blocks are split either to keep block sizes manageable
			// or because we're crossing a 4k page protection boundary in ps2 mem.  The latter
			// case can result in very short blocks which should not issue branch tests for
			// performance reasons.

			const int numinsts = (pc - s_join_segment) / 4;
			if (numinsts > 6)
				SetBranchImm(pc);
			else
			{
				xMOV(ptr32[&cpuRegs.pc], pc);
				recCountExit(pc);
				recEmitRandomSteps(s_random_steps);
				xADD(ptr64[&cpuRegs.cycle], scaleblockcycles());
				recBlocks.Link(HWADDR(pc), xJcc32());
			}
		}
	}

	pxAssert(xGetPtr() < SysMemory::GetEERecEnd());

	// Slow paths are unreachable from normal block fallthrough because every block
	// has already emitted its terminal dispatch above. Keep them out of the block's
	// profiling size, but advance recPtr past them so the next block cannot overwrite
	// them.
	const u8* block_code_end = xGetPtr();
	vtlb_EndFullTLBFastmemBlock();
	pxAssert(xGetPtr() < SysMemory::GetEERecEnd());

	s_pCurBlockEx->x86size = static_cast<u32>(block_code_end - recPtr);
	if (s_join_measure)
		s_join_stats.bytes += block_code_end - recPtr;
	recFinishFullTLBBlockGuard();

#if 0
	// Example: Dump both x86/EE code
	if (startpc == 0x456630) {
		iDumpBlock(s_pCurBlockEx->startpc, s_pCurBlockEx->size*4, s_pCurBlockEx->fnptr, s_pCurBlockEx->x86size);
	}
#endif
	Perf::ee.RegisterPC((void*)s_pCurBlockEx->fnptr, s_pCurBlockEx->x86size, s_pCurBlockEx->startpc);

	recPtr = xGetPtr();

	s_profile_block = nullptr;
	if (profile_block)
	{
		g_eeXMMAllocatorStats = nullptr;
		profile_block->reloads = profile_stats.guest_reloads;
		profile_block->writebacks = profile_stats.guest_writebacks;
		profile_block->evictions = profile_stats.evictions;
		profile_block->temporaries = profile_stats.temporaries;
		profile_block->high_temporaries = profile_stats.high_temporaries;
		profile_block->helper_spills = profile_stats.helper_stack_spills;
	}

	pxAssert((g_cpuHasConstReg & g_cpuFlushedConstReg) == g_cpuHasConstReg);

	s_count_record = -1;
	s_join_pc = 0;
	s_pCurBlock = nullptr;
	s_pCurBlockEx = nullptr;
}

R5900cpu recCpu = {
	recReserve,
	recShutdown,

	recResetEE,
	recStep,
	recExecute,

	recSafeExitExecution,
	recCancelInstruction,
	recClear};
