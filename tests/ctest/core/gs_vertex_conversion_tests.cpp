// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/GSDrawingContext.h"
#include "GS/Renderers/Common/GSVertex.h"

#include <gtest/gtest.h>

#include <array>
#include <cstring>

TEST(GSVertexConversion, NonSpriteBatchesMatchSingleVertices)
{
	GSVertexSW::InitStatic();
	GSDrawingContext ctx{};
	ctx.XYOFFSET.OFX = 0x8000;
	ctx.XYOFFSET.OFY = 0x7800;
	ctx.TEX0.TW = 9;
	ctx.TEX0.TH = 7;

	constexpr std::array<u32, 9> depths = {
		0, 0xffffffff, 1, 0x7fffffff, 0x80000000, 0x80000001, 0xffff, 0x1000001, 0xfffffffe};
	std::array<GSVertex, depths.size()> src{};
	for (u32 i = 0; i < src.size(); i++)
	{
		src[i].XYZ.X = static_cast<u16>(i * 8111);
		src[i].XYZ.Y = static_cast<u16>(0xffff - i * 7307);
		src[i].XYZ.Z = depths[i];
		src[i].ST.S = i * 0.25f - 1.5f;
		src[i].ST.T = 2.0f - i * 0.125f;
		src[i].RGBAQ.U32[0] = 0x407f00ff ^ (0x01020304 * i);
		src[i].RGBAQ.Q = 0.75f + i * 0.125f;
		src[i].UV = (0x02340321 * i) & 0x3fff3fff;
		src[i].FOG = 255 - i * 11;
	}

	for (const auto prim : {GS_POINT_CLASS, GS_LINE_CLASS, GS_TRIANGLE_CLASS})
	{
		for (u32 mode = 0; mode < 8; mode++)
		{
			const auto convert = GSVertexSW::s_cvb[prim][mode >> 2][(mode >> 1) & 1][mode & 1];
			std::array<GSVertexSW, depths.size()> single;
			for (u32 i = 0; i < src.size(); i++)
			{
				single[i]._pad = GSVector4::cxpr(-1.0f);
				convert(&ctx, &single[i], &src[i], 1);
			}

			// Cover the pair threshold and the scalar tail, including untouched padding.
			for (const u32 count : {3u, 4u, 5u, 8u, 9u})
			{
				std::array<GSVertexSW, depths.size()> batch;
				for (GSVertexSW& v : batch)
				{
					v = GSVertexSW::zero();
					v._pad = GSVector4::cxpr(-1.0f);
				}
				convert(&ctx, batch.data(), src.data(), count);
				for (u32 i = 0; i < count; i++)
				{
					EXPECT_EQ(std::memcmp(&batch[i], &single[i], sizeof(GSVertexSW)), 0)
						<< "prim=" << prim << " mode=" << mode << " count=" << count << " vertex=" << i;
				}
			}
		}
	}
}
