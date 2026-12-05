// SPDX-License-Identifier: GPL-3.0+
#pragma once

#include "common/Pcsx2Defs.h"

// Per-row 4-pixel dither matrices of IPU RGB32 -> RGB16 (same as the SSE2 version), shared by the AVX2 and AVX-512 kernels.
alignas(16) inline constexpr u32 s_ipu_dither_add[4][4] = {
	{0x00000000, 0x00000000, 0x00000000, 0x00010101},
	{0x00020202, 0x00000000, 0x00030303, 0x00000000},
	{0x00000000, 0x00010101, 0x00000000, 0x00000000},
	{0x00030303, 0x00000000, 0x00020202, 0x00000000},
};
alignas(16) inline constexpr u32 s_ipu_dither_sub[4][4] = {
	{0x00040404, 0x00000000, 0x00030303, 0x00000000},
	{0x00000000, 0x00020202, 0x00000000, 0x00010101},
	{0x00030303, 0x00000000, 0x00040404, 0x00000000},
	{0x00000000, 0x00010101, 0x00000000, 0x00020202},
};
