// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "IopBios.h"
#include <cstring>
#include "VUmicro.h"
#include "MTVU.h"

alignas(16) VURegs vuRegs[2];

void vuMemAllocate()
{
	u8* curpos = SysMemory::GetVUMem();
	VU0.Micro	= curpos; curpos += VU0_PROGSIZE;
	VU0.Mem		= curpos; curpos += VU0_MEMSIZE;
	VU1.Micro	= curpos; curpos += VU1_PROGSIZE;
	VU1.Mem		= curpos; curpos += VU1_MEMSIZE;
}

void vuMemRelease()
{
	VU0.Micro = VU0.Mem = nullptr;
	VU1.Micro = VU1.Mem = nullptr;
}

void vuMemReset()
{
	pxAssert( VU0.Mem );
	pxAssert( VU1.Mem );

	// Below memMap is already called by "void eeMemoryReserve::Reset()"
	//memMapVUmicro();

	// === VU0 Initialization ===
	std::memset(&VU0.ACC, 0, sizeof(VU0.ACC));
	VU0.accflag = 0;
	std::memset(VU0.VF, 0, sizeof(VU0.VF));
	std::memset(VU0.VI, 0, sizeof(VU0.VI));
    VU0.VF[0].f.x = 0.0f;
	VU0.VF[0].f.y = 0.0f;
	VU0.VF[0].f.z = 0.0f;
	VU0.VF[0].f.w = 1.0f;
	VU0.VI[0].UL = 0;

	// === VU1 Initialization ===
	std::memset(&VU1.ACC, 0, sizeof(VU1.ACC));
	VU1.accflag = 0;
	std::memset(VU1.VF, 0, sizeof(VU1.VF));
	std::memset(VU1.VI, 0, sizeof(VU1.VI));
	VU1.VF[0].f.x = 0.0f;
	VU1.VF[0].f.y = 0.0f;
	VU1.VF[0].f.z = 0.0f;
	VU1.VF[0].f.w = 1.0f;
	VU1.VI[0].UL = 0;
}

static bool PeekStateTag(const std::vector<u8>& mem, size_t pos, const char* tag)
{
	char tagspace[32] = {};
	std::strncpy(tagspace, tag, sizeof(tagspace) - 1);
	return mem.size() >= pos + sizeof(tagspace) && std::memcmp(&mem[pos], tagspace, sizeof(tagspace)) == 0;
}

// Savestate compatibility with upstream PCSX2: the accflag of both VUs is not part of the upstream
// format, so it is stored in a trailer after everything upstream reads (forkExtFreeze). States written
// by older builds of this fork carried it inline here; those are detected by length when loading.
// Needs proper testing with real states from both directions.
static bool s_loaded_legacy_accflag = false;

bool SaveStateBase::vuMicroFreeze()
{
	if(IsSaving())
		vu1Thread.WaitVU();

	if (!FreezeTag("vuMicroRegs"))
		return false;

	bool legacy_accflag = false;
	s_loaded_legacy_accflag = false;
	if (IsLoading())
	{
		// Length of the upstream-format block (this body plus the two 96-byte JIT entry states).
		static const size_t s_block_len = [] {
			VmStateBuffer tmp;
			memSavingState scratch(tmp);
			scratch.vuMicroFreezeBody(false);
			scratch.vuJITFreeze();
			return tmp.size();
		}();
		const size_t pos = static_cast<size_t>(m_idx) + s_block_len;
		if (!PeekStateTag(m_memory, pos, "VIF0dma") && PeekStateTag(m_memory, pos + 2 * sizeof(u32), "VIF0dma"))
			legacy_accflag = s_loaded_legacy_accflag = true;
	}

	vuMicroFreezeBody(legacy_accflag);
	return IsOkay();
}

bool SaveStateBase::forkExtFreeze()
{
	static constexpr const char* tag = "PCSX2-AVX512-Ext1";
	if (IsLoading())
	{
		if (!PeekStateTag(m_memory, static_cast<size_t>(m_idx), tag))
		{
			// An upstream state, or one from before the trailer existed.
			if (!s_loaded_legacy_accflag)
				VU0.accflag = VU1.accflag = 0;
			R3000A::ioman::programHostDevice = false;
			return true;
		}
	}

	if (!FreezeTag(tag))
		return false;
	Freeze(VU0.accflag);
	Freeze(VU1.accflag);

	// Added later, under its own tag: states which end after the block above are still valid.
	// Keeps a program's own IOP "host" device across a state taken during an IOP reboot.
	static constexpr const char* host_tag = "PCSX2-Basement-Ext2";
	if (IsLoading() && !PeekStateTag(m_memory, static_cast<size_t>(m_idx), host_tag))
	{
		R3000A::ioman::programHostDevice = false;
		return IsOkay();
	}

	if (!FreezeTag(host_tag))
		return false;
	Freeze(R3000A::ioman::programHostDevice);
	return IsOkay();
}

void SaveStateBase::vuMicroFreezeBody(bool legacy_accflag)
{

	// VU0 state information

	Freeze(VU0.ACC);
	Freeze(VU0.VF);
	Freeze(VU0.VI);
	Freeze(VU0.q);

	Freeze(VU0.cycle);
	Freeze(VU0.flags);
	Freeze(VU0.code);
	Freeze(VU0.start_pc);
	Freeze(VU0.branch);
	Freeze(VU0.branchpc);
	Freeze(VU0.delaybranchpc);
	Freeze(VU0.takedelaybranch);
	Freeze(VU0.ebit);
	Freeze(VU0.pending_q);
	Freeze(VU0.pending_p);
	Freeze(VU0.micro_macflags);
	Freeze(VU0.micro_clipflags);
	Freeze(VU0.micro_statusflags);
	Freeze(VU0.macflag);
	Freeze(VU0.statusflag);
	if (legacy_accflag)
		Freeze(VU0.accflag);
	Freeze(VU0.clipflag);
	Freeze(VU0.nextBlockCycles);
	Freeze(VU0.VIBackupCycles);
	Freeze(VU0.VIOldValue);
	Freeze(VU0.VIRegNumber);
	Freeze(VU0.fmac);
	Freeze(VU0.fmacreadpos);
	Freeze(VU0.fmacwritepos);
	Freeze(VU0.fmaccount);
	Freeze(VU0.fdiv);
	Freeze(VU0.efu);
	Freeze(VU0.ialu);
	Freeze(VU0.ialureadpos);
	Freeze(VU0.ialuwritepos);
	Freeze(VU0.ialucount);

	// VU1 state information
	Freeze(VU1.ACC);
	Freeze(VU1.VF);
	Freeze(VU1.VI);
	Freeze(VU1.q);
	Freeze(VU1.p);

	Freeze(VU1.cycle);
	Freeze(VU1.flags);
	Freeze(VU1.code);
	Freeze(VU1.start_pc);
	Freeze(VU1.branch);
	Freeze(VU1.branchpc);
	Freeze(VU1.delaybranchpc);
	Freeze(VU1.takedelaybranch);
	Freeze(VU1.ebit);
	Freeze(VU1.pending_q);
	Freeze(VU1.pending_p);
	Freeze(VU1.micro_macflags);
	Freeze(VU1.micro_clipflags);
	Freeze(VU1.micro_statusflags);
	Freeze(VU1.macflag);
	Freeze(VU1.statusflag);
	if (legacy_accflag)
		Freeze(VU1.accflag);
	Freeze(VU1.clipflag);
	Freeze(VU1.nextBlockCycles);
	Freeze(VU1.xgkickaddr);
	Freeze(VU1.xgkickdiff);
	Freeze(VU1.xgkicksizeremaining);
	Freeze(VU1.xgkicklastcycle);
	Freeze(VU1.xgkickcyclecount);
	Freeze(VU1.xgkickenable);
	Freeze(VU1.xgkickendpacket);
	Freeze(VU1.VIBackupCycles);
	Freeze(VU1.VIOldValue);
	Freeze(VU1.VIRegNumber);
	Freeze(VU1.fmac);
	Freeze(VU1.fmacreadpos);
	Freeze(VU1.fmacwritepos);
	Freeze(VU1.fmaccount);
	Freeze(VU1.fdiv);
	Freeze(VU1.efu);
	Freeze(VU1.ialu);
	Freeze(VU1.ialureadpos);
	Freeze(VU1.ialuwritepos);
	Freeze(VU1.ialucount);

}
