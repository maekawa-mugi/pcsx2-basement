// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

// The idea here is that as long as a loop doesn't write to a register it's already read
// (excepting registers initialised with constants or memory loads) or use any instructions
// which alter the machine state apart from registers, it will do the same thing on every
// iteration.
struct EEWaitLoop
{
	u32 reads = 0; // Registers whose value may come from the previous iteration.
	u32 loads = 1; // Registers set from constants or loads in this iteration.

	// Feed the block's instructions in order, without the branch itself.
	// Returns false once the loop cannot be skipped.
	bool Step(u32 code)
	{
		const u32 op = code >> 26;
		const u32 rs = (code >> 21) & 31;
		const u32 rt = (code >> 16) & 31;
		const u32 rd = (code >> 11) & 31;
		const u32 funct = code & 63;

		// nop
		if (code == 0)
			return true;
		// cache, sync
		if (op == 057 || (op == 0 && funct == 017))
			return true;
		// imm arithmetic
		if ((op & 070) == 010 || (op & 076) == 030)
		{
			if (loads & 1u << rs)
			{
				loads |= 1u << rt;
				return true;
			}
			reads |= 1u << rs;
			return Overwrite(rt);
		}
		// common register arithmetic instructions
		if (op == 0 && (funct & 060) == 040 && (funct & 076) != 050)
		{
			if (loads & 1u << rs && loads & 1u << rt)
			{
				loads |= 1u << rd;
				return true;
			}
			// A value loaded in this iteration is not carried over from the last one,
			// e.g. mfc0 v0, Status; and v0, v0, s1. Needs proper testing across games.
			reads |= (1u << rs | 1u << rt) & ~loads;
			return Overwrite(rd);
		}
		// loads
		if ((op & 070) == 040 || (op & 076) == 032 || op == 067)
		{
			if (loads & 1u << rs)
			{
				loads |= 1u << rt;
				return true;
			}
			reads |= 1u << rs;
			return Overwrite(rt);
		}
		// mfc*, cfc*
		if ((op & 074) == 020 && rs < 4)
		{
			loads |= 1u << rt;
			return true;
		}
		return false;
	}

private:
	// A write which does not come only from constants or loads. The register no
	// longer counts as loaded, or a later copy could hide an accumulation.
	bool Overwrite(u32 reg)
	{
		if (reads & 1u << reg)
			return false;
		loads &= ~(1u << reg) | 1;
		return true;
	}
};
