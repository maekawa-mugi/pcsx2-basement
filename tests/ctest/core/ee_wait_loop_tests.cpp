// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "pcsx2/x86/ix86-32/EEWaitLoop.h"

#include <gtest/gtest.h>
#include <initializer_list>

namespace
{
	bool CanSkip(std::initializer_list<u32> block)
	{
		EEWaitLoop loop;
		for (auto word = block.begin(); word != block.end(); ++word)
		{
			if (!loop.Step(*word, word == block.end() - 2))
				return false;
		}
		return true;
	}
}

TEST(EEWaitLoop, BranchReadsBeforeItsDelaySlot)
{
	EXPECT_FALSE(CanSkip({0x1500ffff, 0x24080000})); // bne t0,zero; li t0,0
	EXPECT_FALSE(CanSkip({0x5008ffff, 0x8c880000})); // beql zero,t0; lw t0,0(a0)
	EXPECT_FALSE(CanSkip({0x0501ffff, 0x40086000})); // bgez t0; mfc0 t0,Status
	EXPECT_FALSE(CanSkip({0x1d00ffff, 0x01084021})); // bgtz t0; addu t0,t0,t0
	EXPECT_FALSE(CanSkip({0x0c000000, 0})); // jal
	EXPECT_FALSE(CanSkip({0x0511ffff, 0})); // bgezal t0
	EXPECT_FALSE(CanSkip({0x4501ffff, 0})); // bc1t
	EXPECT_TRUE(CanSkip({0x08000000, 0})); // j; nop
}

TEST(EEWaitLoop, ClockAndInputDependencies)
{
	EXPECT_FALSE(CanSkip({0x40084800, 0x1500fffe, 0})); // Count
	EXPECT_FALSE(CanSkip({0x4008c801, 0x1500fffe, 0})); // performance counter 0
	EXPECT_FALSE(CanSkip({0x4008c803, 0x1500fffe, 0})); // performance counter 1
	EXPECT_FALSE(CanSkip({0x4008c000, 0x25080001, 0x1500fffd, 0})); // ignored MFC0, not a definition
	EXPECT_FALSE(CanSkip({0x25090001, 0x24080000, 0x1520fffd, 0})); // t1 = t0+1; t0 = 0
	EXPECT_FALSE(CanSkip({0x8c880000, 0x1500fffe, 0x24040000})); // clobber load base
	EXPECT_FALSE(CanSkip({0xac880000, 0x1500fffe, 0})); // store
	EXPECT_TRUE(CanSkip({0x40086000, 0x31080001, 0x1500fffd, 0})); // MFC0 Status; ANDI
}

TEST(EEWaitLoop, PartialLoadsDependOnOldDestination)
{
	for (const u32 op : {0x22u, 0x26u, 0x1au, 0x1bu}) // LWL, LWR, LDL, LDR
	{
		const u32 merge = (op << 26) | 0x880000; // t0,0(a0)
		EXPECT_FALSE(CanSkip({merge, 0x1500fffe, 0}));
		EXPECT_TRUE(CanSkip({0x24080000, merge, 0x1500fffd, 0}));
	}
}

TEST(EEWaitLoop, ShiftedPollVersusShiftedAccumulator)
{
	EXPECT_TRUE(CanSkip({0x8c880000, 0x00084102, 0x1500fffd, 0})); // LW; SRL t0,t0,4
	EXPECT_TRUE(CanSkip({0x8c880000, 0x01284006, 0x1500fffd, 0})); // LW; SRLV t0,t0,t1
	EXPECT_FALSE(CanSkip({0x00084102, 0x1500fffe, 0})); // shifted value carried
	EXPECT_FALSE(CanSkip({0x8c880000, 0x01284006, 0x1500fffd, 0x24090000})); // shift count overwritten
	EXPECT_FALSE(CanSkip({0x8c880000, 0x01284102, 0x1500fffd, 0})); // reserved SRL encoding
	EXPECT_FALSE(CanSkip({0x8c880000, 0x01284106, 0x1500fffd, 0})); // reserved SRLV encoding
}
