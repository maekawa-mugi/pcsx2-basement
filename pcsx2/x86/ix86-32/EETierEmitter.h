// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "EETier.h"
#include "common/emitter/x86emitter.h"
#include "pcsx2/x86/BaseblockEx.h"

namespace EETier
{
	inline void EmitExit(Site& site, BaseBlocks& blocks, const u32* pc, const void* dispatch, void (*sample)(Site*))
	{
		using namespace x86Emitter;
		if (site.plan.mode == Mode::Direct)
		{
			// Compare the virtual PC before taking the normal invalidatable RAM link.
			xCMP(ptr32[pc], site.plan.target);
			blocks.Link(site.plan.target, xJcc32(Jcc_Equal));
		}

		// Heap storage may be outside the RIP-relative addressing range.
		xMOV64(arg1reg, reinterpret_cast<uptr>(&site));
		xDEC(ptr32[arg1reg + offsetof(Site, remaining)]);
		xJNZ(dispatch);
		xMOV64(rax, reinterpret_cast<uptr>(sample));
		xCALL(rax);
		xJMP(dispatch);
	}
}
