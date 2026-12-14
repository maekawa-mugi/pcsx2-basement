// SPDX-FileCopyrightText: 2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "EECarry.h"
#include "EEIntegerIR.h"
#include "common/emitter/x86emitter.h"

namespace EEIntegerIR
{
	inline void Emit(const EECarry::Block& block, Node n, bool bmi2)
	{
		using namespace x86Emitter;
		const xRegister64 dst(block.Host(n.dst));
		if (n.op == Op::Constant)
		{
			xMOV64(dst, n.literal);
			return;
		}
		if (n.op >= Op::Shl32)
		{
			const bool wide = n.op >= Op::Shl64;
			const bool left = n.op == Op::Shl32 || n.op == Op::Shl64;
			const bool logical = n.op == Op::Shr32 || n.op == Op::Shr64;
			const int data = block.Host(n.rhs);
			const int count = block.Host(n.lhs);
			if (bmi2 && n.lhs)
			{
				const auto& shift = left ? xSHLX : logical ? xSHRX : xSARX;
				if (wide)
					shift(dst, xRegister64(count), xRegister64(data));
				else
					shift(xRegister32(dst.Id), xRegister32(count), xRegister32(data));
			}
			else
			{
				// Copy the count before overwriting rd when it aliases rs.
				if (n.lhs)
					xMOV(ecx, xRegister32(count));
				xMOV(dst, xRegister64(data));
				if (n.lhs || n.literal)
				{
					const auto& shift = left ? xSHL : logical ? xSHR : xSAR;
					if (!n.lhs)
					{
						if (wide)
							shift(dst, static_cast<u8>(n.literal));
						else
							shift(xRegister32(dst.Id), static_cast<u8>(n.literal));
					}
					else if (wide)
						shift(dst, cl);
					else
						shift(xRegister32(dst.Id), cl);
				}
			}
			if (!wide)
				xMOVSX(dst, xRegister32(dst.Id));
			return;
		}

		const bool subtract = n.op == Op::Sub32 || n.op == Op::Sub64;
		if (!subtract && n.rhs && (n.dst == n.rhs || !n.lhs))
			std::swap(n.lhs, n.rhs);
		const xRegister64 lhs(block.Host(n.lhs));
		const xRegister64 rhs(block.Host(n.rhs));
		if (n.op == Op::Add32 || n.op == Op::Add64)
		{
			if (n.dst != n.lhs)
			{
				if (n.rhs)
					xLEA(dst, ptr[xAddressReg(lhs.Id) + xAddressReg(rhs.Id)]);
				else
					xLEA(dst, ptr[xAddressReg(lhs.Id) + static_cast<s32>(n.literal)]);
			}
			else if (n.rhs)
				xADD(dst, rhs);
			else if (n.literal)
				xADD(dst, static_cast<s32>(n.literal));
			if (n.op == Op::Add32)
				xMOVSX(dst, xRegister32(dst.Id));
			return;
		}
		const xRegister64 out = (subtract && n.dst == n.rhs && n.lhs != n.rhs) ? rcx : dst;
		const xRegister32 low(out.Id);
		if (n.lhs)
			xMOV(out, lhs);
		else
			xXOR(low, low);
		switch (n.op)
		{
			case Op::Sub32:
			case Op::Sub64:
				if (n.rhs)
					xSUB(out, rhs);
				if (n.op == Op::Sub32)
					xMOVSX(out, low);
				break;
			case Op::And:
				if (n.rhs)
					xAND(out, rhs);
				else
					xAND(low, static_cast<u32>(n.literal));
				break;
			case Op::Or:
				if (n.rhs)
					xOR(out, rhs);
				else if (n.literal)
					xOR(out, static_cast<u32>(n.literal));
				break;
			case Op::Xor:
				if (n.rhs)
					xXOR(out, rhs);
				else if (n.literal)
					xXOR(out, static_cast<u32>(n.literal));
				break;
			default: break;
		}
		xMOV(dst, out);
	}
}
