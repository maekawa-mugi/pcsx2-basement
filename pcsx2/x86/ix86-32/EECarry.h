// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"

#include <array>
#include <bit>
#include <cstring>
#include <map>

namespace EECarry
{
	// Adds the registers of a body instruction to mask, or returns false if it
	// cannot be held in a carry block. word must not be a NOP.
	inline bool AluRegisters(u32 word, bool extended, bool variable_shifts, u32& mask)
	{
		const unsigned alu = word >> 26;
		const unsigned rs = (word >> 21) & 31;
		const unsigned rt = (word >> 16) & 31;
		if (extended && !alu)
		{
			const unsigned rd = (word >> 11) & 31;
			const unsigned fn = word & 63;
			const bool shift = variable_shifts && (fn == 4 || fn == 6 || fn == 7 ||
													  fn == 0x14 || fn == 0x16 || fn == 0x17);
			if (!rd || (word & 0x7c0) || (!shift && fn != 0x21 && fn != 0x23 && fn != 0x24 && fn != 0x25 && fn != 0x26 && fn != 0x2d && fn != 0x2f))
				return false;
			mask |= (1u << rd) | (1u << rs) | (1u << rt);
			return true;
		}
		if (alu != 9 && alu != 25 && alu != 13 && alu != 14 && !(extended && alu == 12))
			return false;
		if (!rt || (!extended && rt != rs))
			return false;
		mask |= (1u << rt) | (1u << rs);
		return true;
	}

	// Why a block cannot be a carry block. Measurement only; needs proper testing.
	enum Reject : u32
	{
		RejectMemory = 1,
		RejectDelaySlot = 2,
		RejectRegisters = 4,
		RejectOther = 8,
		RejectGate = 16, // Decided by the recompiler, not by the instruction words.
	};

	// Returns every reason that applies; zero exactly when Block::Decode accepts.
	inline u32 Classify(const u32* words, unsigned count, bool extended, bool variable_shifts)
	{
		const auto memory = [](u32 word) {
			const unsigned op = word >> 26;
			return op == 0x1a || op == 0x1b || op == 0x1e || op == 0x1f || (op >= 0x20 && op != 0x2f && op != 0x33);
		};
		const auto branches = [](u32 word) {
			const unsigned op = word >> 26, rs = (word >> 21) & 31, rt = (word >> 16) & 31, fn = word & 63;
			return (op >= 2 && op <= 7) || (op >= 20 && op <= 23) || (!op && (fn == 8 || fn == 9)) ||
			       (op == 1 && (rt < 4 || (rt >= 16 && rt < 20))) || (op >= 16 && op <= 18 && rs == 8);
		};

		u32 result = (count < 3 || count > 16) ? RejectOther : 0;
		u32 mask = 0;
		const bool terminal = count >= 2 && branches(words[count - 2]);
		const unsigned body = terminal ? count - 2 : count;
		const auto instruction = [&](u32 word) {
			if (word && !AluRegisters(word, extended, variable_shifts, mask))
				result |= memory(word) ? RejectMemory : RejectOther;
		};
		for (unsigned i = 0; i < body; i++)
			instruction(words[i]);
		if (!terminal)
			return result | RejectOther;

		const u32 branch = words[count - 2];
		const unsigned op = branch >> 26;
		if (op != 2 && op != 4 && op != 5)
			result |= RejectOther;
		if (words[count - 1])
		{
			result |= RejectDelaySlot;
			instruction(words[count - 1]);
		}
		mask &= ~1u;
		if (!mask && !result)
			return RejectOther;
		if (op == 4 || op == 5)
			mask |= ((1u << ((branch >> 21) & 31)) | (1u << ((branch >> 16) & 31))) & ~1u;
		if (std::popcount(mask) > 4)
			result |= RejectRegisters;
		return result;
	}

	// What lies behind RejectOther. Measurement only, kept apart from the reason
	// mask. The recompiler adds its gate conditions from bit 16 upwards.
	enum Detail : u32
	{
		DetailJumpRegister = 1 << 0, // JR, JALR
		DetailCall = 1 << 1, // JAL
		DetailLikely = 1 << 2,
		DetailCompareZero = 1 << 3, // REGIMM, BLEZ, BGTZ
		DetailCopBranch = 1 << 4,
		DetailNoBranch = 1 << 5,
		DetailLength = 1 << 6,
		DetailLui = 1 << 7,
		DetailImmShift = 1 << 8,
		DetailSet = 1 << 9, // SLT, SLTU, SLTI, SLTIU
		DetailMulDiv = 1 << 10, // Including HI/LO moves.
		DetailMmi = 1 << 11,
		DetailFpu = 1 << 12,
		DetailVu = 1 << 13,
		DetailOp = 1 << 14, // Any other instruction.
	};

	inline u32 Details(const u32* words, unsigned count, bool extended, bool variable_shifts)
	{
		u32 result = (count < 3 || count > 16) ? DetailLength : 0;
		u32 mask = 0;
		bool terminal = false;
		if (count >= 2)
		{
			const u32 word = words[count - 2];
			const unsigned op = word >> 26, rs = (word >> 21) & 31, rt = (word >> 16) & 31, fn = word & 63;
			u32 kind = 0;
			terminal = true;
			if (!op && (fn == 8 || fn == 9))
				kind = DetailJumpRegister;
			else if (op == 3)
				kind = DetailCall;
			else if ((op >= 20 && op <= 23) || (op == 1 && (rt == 2 || rt == 3 || rt == 18 || rt == 19)) ||
				(op >= 16 && op <= 18 && rs == 8 && (rt & 2)))
				kind = DetailLikely;
			else if (op == 6 || op == 7 || (op == 1 && (rt < 2 || rt == 16 || rt == 17)))
				kind = DetailCompareZero;
			else if (op >= 16 && op <= 18 && rs == 8)
				kind = DetailCopBranch;
			else if (op != 2 && op != 4 && op != 5)
				terminal = false;
			result |= kind;
		}
		if (!terminal)
			result |= DetailNoBranch;

		const auto instruction = [&](u32 word) {
			if (!word || AluRegisters(word, extended, variable_shifts, mask))
				return;
			const unsigned op = word >> 26, fn = word & 63;
			if (op == 0x1a || op == 0x1b || op == 0x1e || op == 0x1f || (op >= 0x20 && op != 0x2f && op != 0x33))
				return; // RejectMemory
			if (op == 15)
				result |= DetailLui;
			else if (!op && (fn == 0 || fn == 2 || fn == 3 || fn == 0x38 || fn == 0x3a || fn == 0x3b ||
								fn == 0x3c || fn == 0x3e || fn == 0x3f))
				result |= DetailImmShift;
			else if ((!op && (fn == 0x2a || fn == 0x2b)) || op == 10 || op == 11)
				result |= DetailSet;
			else if (!op && ((fn >= 0x10 && fn <= 0x13) || (fn >= 0x18 && fn <= 0x1f)))
				result |= DetailMulDiv;
			else if (op == 0x1c)
				result |= DetailMmi;
			else if (op == 17)
				result |= DetailFpu;
			else if (op == 18)
				result |= DetailVu;
			else
				result |= DetailOp;
		};
		const unsigned body = terminal ? count - 2 : count;
		for (unsigned i = 0; i < body; i++)
			instruction(words[i]);
		if (terminal)
			instruction(words[count - 1]);
		return result;
	}

	// Ascending guest register numbers occupy r8..r11.
	struct Block
	{
		u32 mask = 0;
		u32 branch = 0;

		bool Decode(const u32* words, unsigned count, bool extended = false, bool variable_shifts = false)
		{
			if (count < 3 || count > 16 || words[count - 1] != 0)
				return false;
			branch = words[count - 2];
			const unsigned op = branch >> 26;
			if (op != 2 && op != 4 && op != 5) // J, BEQ, BNE
				return false;
			mask = 0;
			for (unsigned i = 0; i < count - 2; i++)
			{
				const u32 word = words[i];
				if (!word)
					continue;
				if (!AluRegisters(word, extended, variable_shifts, mask))
					return false;
			}
			mask &= ~1u;
			if (!mask)
				return false;
			if (op != 2)
				mask |= ((1u << ((branch >> 21) & 31)) | (1u << ((branch >> 16) & 31))) & ~1u;
			return std::popcount(mask) <= 4;
		}

		int Host(unsigned guest) const { return 8 + std::popcount(mask & ((1u << guest) - 1)); }
	};

	// The shared guest registers occur in the same order in both layouts.
	// Move left in ascending order and right in descending order so that no
	// unread value is overwritten. No scratch register or stack is needed.
	template <typename Store, typename Move, typename Load>
	void Transfer(u32 from, u32 to, Store store, Move move, Load load, u32 live_in = ~0u)
	{
		const Block src{from}, dst{to};
		for (u32 bits = from & ~to; bits; bits &= bits - 1)
		{
			const int reg = std::countr_zero(bits);
			store(reg, src.Host(reg));
		}
		u32 right = 0;
		for (u32 bits = from & to & live_in; bits; bits &= bits - 1)
		{
			const int reg = std::countr_zero(bits);
			if (dst.Host(reg) < src.Host(reg))
				move(dst.Host(reg), src.Host(reg));
			else if (dst.Host(reg) > src.Host(reg))
				right |= 1u << reg;
		}
		while (right)
		{
			const int reg = 31 - std::countl_zero(right);
			move(dst.Host(reg), src.Host(reg));
			right &= ~(1u << reg);
		}
		for (u32 bits = to & ~from & live_in; bits; bits &= bits - 1)
		{
			const int reg = std::countr_zero(bits);
			load(dst.Host(reg), reg);
		}
	}

	// A zero displacement falls through to the source's ordinary spill/dispatch
	// path. Only the EE thread patches these sites, as with BaseBlocks::Link.
	class Links
	{
		struct Edge
		{
			u32 source;
			s32* patch;
		};
		using Edges = std::multimap<u32, Edge>;
		struct Entry
		{
			u32 mask;
			u32 live_in;
			u8* body;
			std::array<Edges::iterator, 2> outgoing;
			unsigned count;
		};
		std::map<u32, Entry> entries;
		Edges edges;

		static void Patch(s32* site, const u8* body)
		{
			const s32 offset = body ? static_cast<s32>(reinterpret_cast<sptr>(body) - reinterpret_cast<sptr>(site + 1)) : 0;
			std::memcpy(site, &offset, sizeof(offset));
		}

		void Resolve(const Edge& edge, const Entry& to)
		{
			const u32 from = entries.at(edge.source).mask;
			u8* target = to.body;
			if (from != to.mask)
			{
				target = adapt && (from & to.mask) ? adapt(from, to.mask, to.body, to.live_in) : nullptr;
				if (target)
					adapted++;
			}
			Patch(edge.patch, target);
			if (target)
				linked++;
		}

	public:
		// Publish and Connect must run after the terminal jumps. Adapters are
		// appended to the same code cache and retired with the corresponding edge.
		u8* (*adapt)(u32, u32, u8*, u32) = nullptr;
		u32 linked = 0;
		u32 adapted = 0;

		void Publish(u32 pc, u32 mask, u8* body, u32 live_in = ~0u)
		{
			const auto entry = entries.emplace(pc, Entry{mask, live_in, body, {}, 0}).first;
			auto [it, end] = edges.equal_range(pc);
			for (; it != end; ++it)
				Resolve(it->second, entry->second);
		}

		void Connect(u32 source, u32 target, s32* patch)
		{
			auto& from = entries.at(source);
			const auto edge = edges.emplace(target, Edge{source, patch});
			from.outgoing[from.count++] = edge;
			const auto to = entries.find(target);
			if (to != entries.end())
				Resolve(edge->second, to->second);
			else
				Patch(patch, nullptr);
		}

		void Remove(u32 pc)
		{
			const auto entry = entries.find(pc);
			if (entry == entries.end())
				return;
			for (unsigned i = 0; i < entry->second.count; i++)
				edges.erase(entry->second.outgoing[i]);
			auto [it, end] = edges.equal_range(pc);
			for (; it != end; ++it)
				Patch(it->second.patch, nullptr);
			entries.erase(entry);
		}
	};
}
