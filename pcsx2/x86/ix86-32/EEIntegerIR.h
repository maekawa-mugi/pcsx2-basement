// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

#include <array>
#include <bit>

namespace EEIntegerIR
{
	enum class Op : u8
	{
		Constant, Add32, Sub32, Add64, Sub64, And, Or, Xor,
		Shl32, Shr32, Sar32, Shl64, Shr64, Sar64
	};

	// A zero rhs selects the literal. For shifts a zero lhs selects the
	// masked immediate count, with the data register in rhs.
	struct Node
	{
		Op op;
		u8 dst;
		u8 lhs;
		u8 rhs;
		u64 literal;
	};

	inline u64 Evaluate(Op op, u64 a, u64 b)
	{
		switch (op)
		{
			case Op::Add32: return static_cast<s32>(a + b);
			case Op::Sub32: return static_cast<s32>(a - b);
			case Op::Add64: return a + b;
			case Op::Sub64: return a - b;
			case Op::And: return a & b;
			case Op::Or: return a | b;
			case Op::Xor: return a ^ b;
			// MIPS variable shifts use rs for the count and rt for the data.
			case Op::Shl32: return static_cast<s32>(b << (a & 31));
			case Op::Shr32: return static_cast<s32>(static_cast<u32>(b) >> (a & 31));
			case Op::Sar32: return static_cast<s32>(b) >> (a & 31);
			case Op::Shl64: return b << (a & 63);
			case Op::Shr64: return b >> (a & 63);
			case Op::Sar64: return static_cast<s64>(b) >> (a & 63);
			case Op::Constant: return b;
		}
		return 0;
	}

	struct Program
	{
		std::array<Node, 14> nodes{};
		unsigned count = 0;
		unsigned input = 0;
		u32 live_in = ~0u;

		// Only called for a validated, side-effect-free EECarry body. The
		// terminal branch, delay slot and cycle accounting stay outside the IR.
		bool Build(const u32* words, unsigned length, bool fold_shift_counts = true)
		{
			count = input = 0;
			live_in = ~0u;
			if (length > nodes.size())
				return false;
			u32 known = 1;
			u64 values[32] = {};
			for (unsigned i = 0; i < length; i++)
			{
				const u32 w = words[i];
				if (!w)
					continue;
				input++;
				const u8 rs = (w >> 21) & 31;
				const u8 rt = (w >> 16) & 31;
				Node n{Op::Constant, rt, rs, 0, w & 0xffff};
				switch (w >> 26)
				{
					case 9: n.op = Op::Add32; n.literal = static_cast<s16>(w); break;
					case 25: n.op = Op::Add64; n.literal = static_cast<s16>(w); break;
					case 12: n.op = Op::And; break;
					case 13: n.op = Op::Or; break;
					case 14: n.op = Op::Xor; break;
					case 0:
						n.dst = (w >> 11) & 31;
						n.rhs = rt;
						n.literal = 0;
						switch (w & 63)
						{
							case 4: n.op = Op::Shl32; break;
							case 6: n.op = Op::Shr32; break;
							case 7: n.op = Op::Sar32; break;
							case 0x14: n.op = Op::Shl64; break;
							case 0x16: n.op = Op::Shr64; break;
							case 0x17: n.op = Op::Sar64; break;
							case 0x21: n.op = Op::Add32; break;
							case 0x23: n.op = Op::Sub32; break;
							case 0x24: n.op = Op::And; break;
							case 0x25: n.op = Op::Or; break;
							case 0x26: n.op = Op::Xor; break;
							case 0x2d: n.op = Op::Add64; break;
							case 0x2f: n.op = Op::Sub64; break;
							default: return false;
						}
						break;
					default: return false;
				}
				if (!n.dst)
					return false;
				const u32 bit = 1u << n.dst;
				const bool known_lhs = (known & (1u << rs)) != 0;
				if ((n.op >= Op::Shl32 && !n.rhs) || (known_lhs && (known & (1u << n.rhs))))
				{
					values[n.dst] = Evaluate(n.op, values[rs], n.rhs ? values[n.rhs] : n.literal);
					known |= bit;
					n = {Op::Constant, n.dst, 0, 0, values[n.dst]};
				}
				else
				{
					known &= ~bit;
					if (fold_shift_counts && n.op >= Op::Shl32 && known_lhs)
					{
						n.lhs = 0;
						n.literal = values[rs] & (n.op >= Op::Shl64 ? 63 : 31);
					}
					if (count && !n.rhs && n.lhs == n.dst)
					{
						Node& prev = nodes[count - 1];
						if (prev.dst == n.dst && !prev.rhs && prev.op == n.op &&
							n.op != Op::Sub32 && n.op != Op::Sub64)
						{
							// At most 14 signed 16-bit addends fit a sign-extended imm32.
							prev.literal = Evaluate(n.op, prev.literal, n.literal);
							continue;
						}
					}
				}
				nodes[count++] = n;
			}
			// Every architectural register is observable at the exit.
			u32 live = ~0u;
			unsigned first = count;
			for (unsigned i = count; i > 0; i--)
			{
				const Node n = nodes[i - 1];
				const u32 bit = 1u << n.dst;
				if (!(live & bit))
					continue;
				live = (live & ~bit) | (1u << n.lhs) | (1u << n.rhs);
				nodes[--first] = n;
			}
			// Unmodified registers (including branch-only inputs) stay live.
			live_in = live & ~1u;
			count -= first;
			for (unsigned i = 0; i < count; i++)
				nodes[i] = nodes[first + i];
			return true;
		}
	};
}
