// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "CDVD/ThreadedFileReader.h"

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <vector>

namespace
{
	// A single decoded chunk with no disk or host memory availability requirements.
	// Inspect the chunk read count only after Close() has stopped the worker.
	class PrecachedReader final : public ThreadedFileReader
	{
	public:
		explicit PrecachedReader(std::span<const u8> image) { m_decodedPrecache = image; }
		~PrecachedReader() override { Close(); }
		u32 GetBlockCount() const override { return static_cast<u32>(m_decodedPrecache.size() / m_blocksize); }
		u32 chunk_reads = 0;

	private:
		bool Open2(std::string, Error*) override { return false; }
		void Close2() override { m_decodedPrecache = {}; }
		Chunk ChunkForOffset(u64 offset) override
		{
			if (offset >= m_decodedPrecache.size())
				return {-1, 0, 0};
			return {0, 0, static_cast<u32>(m_decodedPrecache.size())};
		}
		int ReadChunk(void* dst, s64 id) override
		{
			if (id != 0)
				return -1;
			chunk_reads++;
			std::memcpy(dst, m_decodedPrecache.data(), m_decodedPrecache.size());
			return static_cast<int>(m_decodedPrecache.size());
		}
	};
} // namespace

TEST(CDVDPrecache, ReadsOffsetAndLastSectorWithoutChunkStaging)
{
	constexpr u32 offset = 13;
	std::vector<u8> image(offset + 65 * 2048);
	for (size_t i = 0; i < image.size(); i++)
		image[i] = static_cast<u8>(i + i / 2048);
	std::array<u8, 4098> out{};
	PrecachedReader reader(image);
	reader.SetDataOffset(offset);
	ASSERT_EQ(reader.ReadSync(out.data() + 1, 63, 2), 4096);
	EXPECT_EQ(std::memcmp(out.data() + 1, image.data() + offset + 63 * 2048, 4096), 0);
	EXPECT_EQ(out.front(), 0);
	EXPECT_EQ(out.back(), 0);
	reader.BeginRead(out.data(), 64, 1);
	reader.CancelRead(); // Already completed by the caller.
	ASSERT_EQ(reader.FinishRead(), 2048);
	EXPECT_EQ(std::memcmp(out.data(), image.data() + offset + 64 * 2048, 2048), 0);
	reader.Close();
	EXPECT_EQ(reader.chunk_reads, 0u);
}

TEST(CDVDPrecache, PreservesPendingResultDuringProbeAndCancelsReplacedRead)
{
	std::vector<u8> image(70 * 2048, 0x55);
	image[69 * 2048] = 0x42;
	std::vector<u8> large(65 * 2048);
	std::array<u8, 2048> probe{};
	PrecachedReader reader(image);
	reader.BeginRead(large.data(), 0, 65);
	ASSERT_EQ(reader.ReadSync(probe.data(), 69, 1), 2048);
	EXPECT_EQ(probe[0], 0x42);
	EXPECT_EQ(reader.FinishRead(), 65 * 2048);
	EXPECT_EQ(std::memcmp(large.data(), image.data(), large.size()), 0);
	reader.Close();
	EXPECT_GT(reader.chunk_reads, 0u);

	// Start cold so the worker, not a previous chunk hit, owns the first read.
	PrecachedReader replacement(image);
	replacement.BeginRead(large.data(), 0, 65);
	replacement.BeginRead(large.data(), 69, 1);
	ASSERT_EQ(replacement.FinishRead(), 2048);
	EXPECT_EQ(large[0], 0x42);
}

TEST(CDVDPrecache, RejectsShortLastSectorAndWrappedCount)
{
	std::array<u8, 2049> image{};
	std::array<u8, 2048> out{};
	PrecachedReader reader(image);
	reader.BeginRead(out.data(), 1, 1);
	EXPECT_LE(reader.FinishRead(), 0);
	EXPECT_EQ(reader.ReadSync(out.data(), 0, 0), 0);
	constexpr u32 wrapped_count = (1u << 21) + 1; // 4 GiB + one sector.
	EXPECT_EQ(reader.ReadSync(out.data(), 0, wrapped_count), -1);
	reader.BeginRead(out.data(), 0, wrapped_count);
	EXPECT_EQ(reader.FinishRead(), -1);
}
