// SPDX-License-Identifier: GPL-3.0+

#include "common/Pcsx2Defs.h"

#ifdef ARCH_X86

#include "x86/InterpreterAVX512.h"

#include <cpuinfo.h>
#include <gtest/gtest.h>

#include <array>
#include <cstring>

namespace
{
	// Read a complete vector before writing: this also models the previous
	// interpreter's transfer order when a destination aliases the source.
	void ExpandReference(u8* dest, const u8* src, u32 count, u32 format, bool usn)
	{
		const u32 components = (format >> 2) + 1;
		const u32 bytes = (format & 3) == 1 ? 2 : 1;
		for (u32 i = 0; i < count; ++i)
		{
			u32 lanes[4];
			for (u32 j = 0; j < 4; ++j)
			{
				const u8* item = src + (j % components) * bytes;
				if (bytes == 1)
					lanes[j] = usn ? *item : static_cast<s8>(*item);
				else
				{
					u16 raw;
					std::memcpy(&raw, item, sizeof(raw));
					lanes[j] = usn ? raw : static_cast<s16>(raw);
				}
			}
			std::memcpy(dest, lanes, sizeof(lanes));
			dest += sizeof(lanes);
			src += components * bytes;
		}
	}
} // namespace

TEST(VifUnpackAVX2, ReplicationSignExtensionAndTails)
{
	if (!cpuinfo_initialize() || !cpuinfo_has_x86_avx2())
		GTEST_SKIP() << "Host does not support AVX2";

	std::array<u8, 256 * 8 + 1> input;
	for (u32 i = 0; i < input.size(); ++i)
		input[i] = static_cast<u8>(i * 71 + 137);

	for (u32 format : {1u, 2u, 5u, 6u, 13u, 14u})
	{
		for (bool usn : {false, true})
		{
			for (u32 count = 1; count <= 256; ++count)
			{
				// Leave guard bytes on both sides and deliberately misalign the input.
				alignas(32) std::array<u8, 258 * 16> actual;
				actual.fill(0xa5);
				auto expected = actual;
				ExpandReference(expected.data() + 16, input.data() + 1, count, format, usn);
				if (format >= 12)
					InterpreterAVX2::UnpackV4(actual.data() + 16, input.data() + 1, count, format, usn);
				else
					InterpreterAVX2::UnpackSV(actual.data() + 16, input.data() + 1, count, format, usn, 0, 1);
				ASSERT_EQ(actual, expected) << "format=" << format << ", count=" << count << ", USN=" << usn;
			}
		}
	}
}

TEST(VifUnpackAVX2, OverlappingSVRetainsVectorOrder)
{
	if (!cpuinfo_initialize() || !cpuinfo_has_x86_avx2())
		GTEST_SKIP() << "Host does not support AVX2";

	for (u32 format : {1u, 2u, 5u, 6u})
	{
		for (u32 src_offset : {12u, 16u, 24u})
		{
			std::array<u8, 18 * 16> actual;
			for (u32 i = 0; i < actual.size(); ++i)
				actual[i] = static_cast<u8>(i * 83 + 7);
			auto expected = actual;
			ExpandReference(expected.data() + 16, expected.data() + src_offset, 16, format, false);
			InterpreterAVX2::UnpackSV(actual.data() + 16, actual.data() + src_offset, 16, format, false, 0, 1);
			ASSERT_EQ(actual, expected) << "format=" << format << ", source offset=" << src_offset;
		}
	}
}

#endif
