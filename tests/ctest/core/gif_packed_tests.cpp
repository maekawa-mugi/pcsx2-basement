// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "Gif_Unit.h"
#include "MTVU.h"

#include <gtest/gtest.h>

namespace
{
	class GifPackedTest : public ::testing::Test
	{
	protected:
		void SetUp() override
		{
			path.Init(GIF_PATH_2, 1024, 16);
			gifRegs.stat.APATH = 2;
			gifUnit.gsSIGNAL.Reset();
			CSRreg.SIGNAL = 1; // Another SIGNAL must queue, not raise an IRQ.
			vif1.transfer_registers[0] = vif1.transfer_registers[1] = 0;
		}

		void TearDown() override
		{
			gifRegs.stat = old_stat;
			gifUnit.gsSIGNAL = old_signal;
			CSRreg.SIGNAL = old_csr_signal;
			vif1.transfer_registers[0] = old_bitbltbuf;
			vif1.transfer_registers[1] = old_trxpos;
			vu1Thread.mtvuInterrupts.store(old_interrupts);
			vu1Thread.gsLabel.store(old_label);
		}

		void SetTag(u32 width, u32 loops, u32 registers)
		{
			Gif_Tag::HW_Gif_Tag tag{};
			tag.EOP = 1;
			tag.NREG = width & 15;
			tag.NLOOP = loops;
			tag.REGS[0] = registers;
			path.curSize = (1 + width * loops) * 16;
			std::memset(path.buffer, 0, path.curSize);
			std::memcpy(path.buffer, &tag, sizeof(tag));
		}

		void SetWord(u32 index, u8 addr, u64 value)
		{
			u8* word = path.buffer + (index + 1) * 16;
			std::memcpy(word, &value, sizeof(value));
			word[8] = addr;
		}

		Gif_Path path;

	private:
		const tGIF_STAT old_stat = gifRegs.stat;
		const GS_SIGNAL old_signal = gifUnit.gsSIGNAL;
		const bool old_csr_signal = CSRreg.SIGNAL;
		const u64 old_bitbltbuf = vif1.transfer_registers[0];
		const u64 old_trxpos = vif1.transfer_registers[1];
		const u32 old_interrupts = vu1Thread.mtvuInterrupts.load();
		const u64 old_label = vu1Thread.gsLabel.load();
	};
} // namespace

TEST_F(GifPackedTest, SplitRowAndStalledSignalKeepTheNextSlot)
{
	SetTag(4, 2, 0xee3e); // A+D, non-A+D, A+D, A+D.
	SetWord(0, GIF_A_D_REG_BITBLTBUF, 11);
	SetWord(1, GIF_A_D_REG_SIGNAL, 12);
	SetWord(2, GIF_A_D_REG_SIGNAL, 13);
	SetWord(3, GIF_A_D_REG_TRXPOS, 14);
	SetWord(4, 0xd0, 15); // The EE handler does not mask bit 7.
	SetWord(7, GIF_A_D_REG_SIGNAL, 18);

	bool done = false;
	path.curSize = 3 * 16;
	path.ExecuteGSPacket(done);
	ASSERT_FALSE(done);
	EXPECT_FALSE(gifUnit.gsSIGNAL.queued);
	EXPECT_EQ(path.gifTag.nRegIdx, 2u);
	EXPECT_EQ(vif1.transfer_registers[0], 11u);

	path.curSize = 9 * 16;
	path.ExecuteGSPacket(done);
	ASSERT_FALSE(done);
	EXPECT_TRUE(gifUnit.gsSIGNAL.queued);
	EXPECT_EQ(gifUnit.gsSIGNAL.data[0], 13u);
	EXPECT_EQ(path.curOffset, 4 * 16u);
	EXPECT_EQ(path.gsPack.size, path.curOffset);
	EXPECT_EQ(path.gifTag.nRegIdx, 3u);
	EXPECT_EQ(path.gifTag.nLoop, 2u);
	EXPECT_EQ(vif1.transfer_registers[1], 0u);

	gifUnit.gsSIGNAL.Reset();
	const GS_Packet packet = path.ExecuteGSPacket(done);
	EXPECT_TRUE(done); // The second stall was on the final word of an EOP tag.
	EXPECT_EQ(packet.size, 9 * 16u);
	EXPECT_EQ(packet.cycles, 2 + 8 * 32);
	EXPECT_EQ(path.gsPack.offset, packet.size);
	EXPECT_EQ(vif1.transfer_registers[0], 11u);
	EXPECT_EQ(vif1.transfer_registers[1], 14u);
	EXPECT_EQ(gifUnit.gsSIGNAL.data[0], 18u);
}

TEST_F(GifPackedTest, DrawingGroupsDoNotSkipEventsOrTheTail)
{
	SetTag(1, 13, GIF_REG_A_D);
	SetWord(5, GIF_A_D_REG_SIGNAL, 23);
	SetWord(6, GIF_A_D_REG_BITBLTBUF, 24);
	SetWord(12, GIF_A_D_REG_TRXPOS, 25);

	bool done = false;
	path.ExecuteGSPacket(done);
	ASSERT_FALSE(done);
	EXPECT_EQ(path.curOffset, 7 * 16u);
	EXPECT_EQ(path.gifTag.nLoop, 7u);
	EXPECT_EQ(gifUnit.gsSIGNAL.data[0], 23u);
	EXPECT_EQ(vif1.transfer_registers[0], 0u);

	gifUnit.gsSIGNAL.Reset();
	path.ExecuteGSPacket(done);
	EXPECT_TRUE(done);
	EXPECT_EQ(vif1.transfer_registers[0], 24u);
	EXPECT_EQ(vif1.transfer_registers[1], 25u);
}

TEST_F(GifPackedTest, MtvuKeepsMaskedLabelAtTheEndOfAGroup)
{
	vu1Thread.mtvuInterrupts.store(0);
	vu1Thread.gsLabel.store(0);
	SetTag(1, 8, GIF_REG_A_D);
	SetWord(7, GIF_A_D_REG_LABEL | 0x80, 0xffffffff00001234ull);

	path.ExecuteGSPacketMTVU();
	EXPECT_EQ(path.curOffset, path.curSize);
	EXPECT_EQ(path.gsPack.size, path.curSize);
	EXPECT_EQ(vu1Thread.gsLabel.load(), 0xffffffff00001234ull);
	EXPECT_EQ(vu1Thread.mtvuInterrupts.load(), static_cast<u32>(VU_Thread::InterruptFlagLabel));
}
