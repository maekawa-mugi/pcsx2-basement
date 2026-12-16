// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

// A register read before its first definition is a loop input. If any instruction
// (including the delay slot) writes an input, the next iteration can be different.
struct EEWaitLoop
{
	// Visit instructions in execution order on the taken path. Only the penultimate
	// instruction may be the branch. A false result disqualifies the entire block.
	bool Step(u32 code, bool branch)
	{
		const u32 op = code >> 26;
		const u32 rs = (code >> 21) & 31;
		const u32 rt = (code >> 16) & 31;
		const u32 rd = (code >> 11) & 31;
		const u32 funct = code & 63;
		const u32 s = 1u << rs;
		const u32 t = 1u << rt;
		const u32 d = 1u << rd;

		if (branch)
		{
			switch (op)
			{
				case 2: // J, not JAL
					return true;
				case 1: // BLTZ, BGEZ and likely variants, not link branches
					return rt < 4 && Track(s);
				case 6: // BLEZ, BGTZ and likely variants
				case 7:
				case 22:
				case 23:
					return rt == 0 && Track(s);
				case 4: // BEQ, BNE and likely variants
				case 5:
				case 20:
				case 21:
					return Track(s | t);
				default:
					return false;
			}
		}

		if (code == 0 || op == 057 || (op == 0 && funct == 017)) // NOP, CACHE, SYNC
			return true;
		if ((op & 070) == 010 || (op & 076) == 030) // immediate arithmetic
			return Track(s, t);
		if ((op & 070) == 040 || (op & 076) == 032 || op == 067)
		{
			// LWL, LWR, LDL and LDR merge into the old destination.
			const bool merge = op == 042 || op == 046 || (op & 076) == 032;
			return Track(merge ? s | t : s, t);
		}
		if (op == 0)
		{
			if ((funct & 060) == 040 && (funct & 076) != 050) // register arithmetic
				return Track(s | t, d);

			switch (funct)
			{
				case 0x00: // SLL, SRL, SRA
				case 0x02:
				case 0x03:
				case 0x38: // DSLL, DSRL, DSRA
				case 0x3a:
				case 0x3b:
				case 0x3c: // DSLL32, DSRL32, DSRA32
				case 0x3e:
				case 0x3f:
					return rs == 0 && Track(t, d);
				case 0x04: // SLLV, SRLV, SRAV
				case 0x06:
				case 0x07:
				case 0x14: // DSLLV, DSRLV, DSRAV
				case 0x16:
				case 0x17:
					return (code & 0x7c0) == 0 && Track(s | t, d);
				default:
					return false;
			}
		}

		// Count and the performance counters can advance before the next event.
		// The debug register (24) is ignored by recMFC0, so it cannot define rt.
		if (op == 020 && rs == 0)
			return rd != 9 && rd != 24 && rd != 25 && Track(0, t);
		if ((op == 021 && (rs == 0 || rs == 2)) || (op == 022 && (rs == 1 || rs == 2)))
			return Track(0, t); // MFC1, CFC1, QMFC2, CFC2
		return false;
	}

private:
	u32 inputs = 0;
	u32 defined = 1; // $zero

	bool Track(u32 sources, u32 destination = 0)
	{
		inputs |= sources & ~defined;
		defined |= destination;
		return (inputs & destination) == 0;
	}
};
