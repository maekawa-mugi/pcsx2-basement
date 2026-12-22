// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSRenderer.h"
#include "GS/Renderers/Common/GSFastList.h"
#include <atomic>
#include <unordered_set>
#include <vector>

class GSTextureCacheSW
{
public:
	class Texture
	{
	public:
		GSOffset m_offset;
		GSOffset::PageLooper m_pages;
		GIFRegTEX0 m_TEX0;
		GIFRegTEXA m_TEXA;
		void* m_buff;
		u32 m_tw;
		u32 m_age;
		bool m_complete;
		bool m_repeating;
		bool m_stale; // blocks which queued draws may still sample were invalidated, see Update()
		std::atomic<s32> m_in_flight{0}; // number of references held by queued draws
		std::vector<GSVector2i>* m_p2t;
		u32 m_valid[GS_MAX_PAGES];
		std::array<u16, GS_MAX_PAGES> m_erase_it;
		const u32* RESTRICT m_sharedbits;

		// m_valid
		// fast mode: each u32 bits map to the 32 blocks of that page
		// repeating mode: 1 bpp image of the texture tiles (8x8), also having 512 elements is just a coincidence (worst case: (1024*1024)/(8*8)/(sizeof(u32)*8))

		Texture(u32 tw0, const GIFRegTEX0& TEX0, const GIFRegTEXA& TEXA);
		virtual ~Texture();

		void Reset(u32 tw0, const GIFRegTEX0& TEX0, const GIFRegTEXA& TEXA);

		struct BlockCopy
		{
			Texture* t;
			u8* dst;
			u32 block;
		};

		bool NeedsUpdate(const GSVector4i& r) const;
		/// Adds the copies to the list instead of doing them when one is given.
		bool Update(const GSVector4i& r, std::vector<BlockCopy>* deferred = nullptr);
		static void RunCopies(const std::vector<BlockCopy>& copies);
		bool Save(const std::string& fn) const;
	};

protected:
	std::unordered_set<Texture*> m_textures;
	std::array<FastList<Texture*>, GS_MAX_PAGES> m_map;

public:
	GSTextureCacheSW();
	virtual ~GSTextureCacheSW();

	Texture* Lookup(const GIFRegTEX0& TEX0, const GIFRegTEXA& TEXA, u32 tw0 = 0);

	void InvalidatePages(const GSOffset::PageLooper& pages, u32 psm);

	void RemoveAll();
	void IncAge();
};
