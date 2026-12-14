// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include <cstdint>

namespace EETier
{
	enum class Mode
	{
		Profile,
		Direct,
		Generic,
		Carry,
	};

	struct Plan
	{
		Mode mode = Mode::Profile;
		std::uint32_t target = 0;
	};

	struct Site
	{
		std::uint32_t source;
		std::uintptr_t owner;
		Plan plan;
		std::uint32_t remaining = plan.mode == Mode::Direct ? 64 : 61;
		unsigned samples = 0;
		unsigned matches = 0;
		std::uint32_t second_target = 0;

		// Called on counter expiry. A direct exit counts only guard misses.
		bool Sample(std::uint32_t target, std::uint32_t ram_size)
		{
			if (plan.mode == Mode::Direct)
			{
				plan = {Mode::Generic};
				return true;
			}
			if (samples == 0)
				plan.target = target;
			else if (samples == 1)
				second_target = target;
			else if (samples == 2 && matches == 1 && target == second_target)
			{
				// A 15-of-16 winner must occur twice in the first three.
				// Switch candidates if only the first observation was atypical.
				// The new candidate also has one match before this sample.
				plan.target = target;
			}
			matches += target == plan.target;
			// Vary the interval to avoid sampling a single phase of a short loop.
			remaining = 61 + (++samples % 7);
			if (samples < 16)
				return false;

			const bool stable = matches >= 15 && plan.target != 0 && plan.target < ram_size && !(plan.target & 3);
			plan.mode = stable ? Mode::Direct : Mode::Generic;
			return true;
		}
	};
}
