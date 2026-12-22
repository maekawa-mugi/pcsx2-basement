// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Host/AudioStream.h"
#include "SPU2/Debug.h"
#include "SPU2/defs.h"
#include "SPU2/spu2.h"
#include "SPU2/interpolate_table.h"

#include "common/Assertions.h"

#include <bit>
#include <cstring>
#include "common/VectorIntrin.h"

#ifdef _M_X86
#include "x86/AVX512Profile.h"
#endif
#ifdef _M_X86
#include <smmintrin.h>
#endif

// LOOP/END sets the ENDX bit and sets NAX to LSA, and the voice is muted if LOOP is not set
// LOOP seems to only have any effect on the block with LOOP/END set, where it prevents muting the voice
// (the documented requirement that every block in a loop has the LOOP bit set is nonsense according to tests)
// LOOP/START sets LSA to NAX unless LSA was written manually since sound generation started
// (see LoopMode, the method by which this is achieved on the real SPU2 is unknown)
#define XAFLAG_LOOP_END (1ul << 0)
#define XAFLAG_LOOP (1ul << 1)
#define XAFLAG_LOOP_START (1ul << 2)

#if MULTI_ISA_COMPILE_ONCE
// decoded pcm data, used to cache the decoded data so that it needn't be decoded
// multiple times.  Cache chunks are decoded when the mixer requests the blocks, and
// invalided when DMA transfers and memory writes are performed.
PcmCacheEntry pcm_cache_data[pcm_BlockCount];

int g_counter_cache_hits = 0;
int g_counter_cache_misses = 0;
int g_counter_cache_ignores = 0;
#endif

MULTI_ISA_UNSHARED_START

static const s32 tbl_XA_Factor[16][2] =
	{
		{0, 0},
		{60, 0},
		{115, -52},
		{98, -55},
		{122, -60}};

static void __forceinline XA_decode_block(s16* buffer, const s16* block, s32& prev1, s32& prev2)
{
	const s32 header = *block;
	const s32 shift = (header & 0xF) + 16;
	const int id = header >> 4 & 0xF;
	if (id > 4 && SPU2::MsgToConsole())
		SPU2::ConLog("* SPU2: Unknown ADPCM coefficients table id %d\n", id);
	const s32 pred1 = tbl_XA_Factor[id][0];
	const s32 pred2 = tbl_XA_Factor[id][1];

#ifdef _M_X86
	static const bool s_profile = AVX512Profile::Enabled();
	if (s_profile)
		(*AVX512Profile::SoftCounterPtr((pred1 | pred2) ? AVX512Profile::SpuAdpcmDecodesOther : AVX512Profile::SpuAdpcmDecodesFilter0))++;
#endif

#if _M_SSE >= 0x501
	if ((pred1 | pred2) == 0)
	{
		// No prediction (filter 0, and the unknown ids 5-15 whose table entries are zero): every
		// sample is just its nibble shifted, so all 28 are independent. The 16-byte block is the
		// header word plus 14 data bytes; sample 2k is the low nibble of byte k, 2k+1 the high one.
		// Each word gets its data byte in the high half, x16 (even) or x1 (odd) moves the wanted
		// nibble to bits 12-15, then the arithmetic shift by (shift - 16) matches
		// ((nibble << 28) >> shift). No clamp needed: the result already fits in s16.
		// Matches the scalar loop for every shift and nibble; needs proper testing in games.
		const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block)));
		const __m256i idx_lo = _mm256_setr_epi8(
			-1, 2, -1, 2, -1, 3, -1, 3, -1, 4, -1, 4, -1, 5, -1, 5,
			-1, 6, -1, 6, -1, 7, -1, 7, -1, 8, -1, 8, -1, 9, -1, 9);
		const __m256i idx_hi = _mm256_setr_epi8(
			-1, 10, -1, 10, -1, 11, -1, 11, -1, 12, -1, 12, -1, 13, -1, 13,
			-1, 14, -1, 14, -1, 15, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1);
		const __m256i nibble_mul = _mm256_set1_epi32(0x00010010); // words {16, 1}
		const __m256i nibble_mask = _mm256_set1_epi16(static_cast<s16>(0xF000));
		const __m128i count = _mm_cvtsi32_si128(header & 0xF);
		__m256i lo = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, idx_lo), nibble_mul), nibble_mask);
		__m256i hi = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, idx_hi), nibble_mul), nibble_mask);
		lo = _mm256_sra_epi16(lo, count);
		hi = _mm256_sra_epi16(hi, count);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(buffer), lo);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(buffer + 16), _mm256_castsi256_si128(hi));
		_mm_storel_epi64(reinterpret_cast<__m128i*>(buffer + 24), _mm256_extracti128_si256(hi, 1));
		prev2 = buffer[26];
		prev1 = buffer[27];
		return;
	}
#endif

	const s8* blockbytes = (s8*)&block[1];
	const s8* blockend = &blockbytes[13];

	for (; blockbytes <= blockend; ++blockbytes)
	{
		s32 data = ((*blockbytes) << 28) & 0xF0000000;
		s32 pcm = (data >> shift) + (((pred1 * prev1) + (pred2 * prev2) + 32) >> 6);

		pcm = std::clamp<s32>(pcm, -0x8000, 0x7fff);
		*(buffer++) = pcm;

		data = ((*blockbytes) << 24) & 0xF0000000;
		s32 pcm2 = (data >> shift) + (((pred1 * pcm) + (pred2 * prev1) + 32) >> 6);

		pcm2 = std::clamp<s32>(pcm2, -0x8000, 0x7fff);
		*(buffer++) = pcm2;

		prev2 = pcm;
		prev1 = pcm2;
	}
}

// EXT-SPU-04: snapshot of "either core has IRQEnable set", taken once per spu2Mix(). Mixing runs on the
// thread that writes the SPU2 registers, and nothing below changes IRQEnable, so it cannot go stale
// within one call. Needs proper testing with IRQ-driven streaming games.
static bool s_mixIrqAny = true;

static void __forceinline IncrementNextA(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Important!  Both cores signal IRQ when an address is read, regardless of
	// which core actually reads the address.

	for (int i = 0; s_mixIrqAny && i < 2; i++)
	{
		if (Cores[i].IRQEnable && (vc.NextA == Cores[i].IRQA))
		{
			//if( IsDevBuild )
			//	ConLog(" * SPU2 Core %d: IRQ Requested (IRQA (%05X) passed; voice %d).\n", i, Cores[i].IRQA, thiscore.Index * 24 + voiceidx);

			SetIrqCall(i);
		}
	}

	vc.NextA++;
	vc.NextA &= 0xFFFFF;
}

static __forceinline void GetNextDataBuffered(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.SBuffer == nullptr)
	{
		const int cacheIdx = (vc.NextA & 0xFFFF8) / pcm_WordsPerBlock;
		PcmCacheEntry& cacheLine = pcm_cache_data[cacheIdx];
		vc.SBuffer = cacheLine.Sampledata;

		if (cacheLine.Validated && vc.Prev1 == cacheLine.Prev1 && vc.Prev2 == cacheLine.Prev2)
		{
			// Cached block!  Read from the cache directly.
			// Make sure to propagate the prev1/prev2 ADPCM:

			vc.Prev1 = vc.SBuffer[27];
			vc.Prev2 = vc.SBuffer[26];

			//ConLog( "* SPU2: Cache Hit! NextA=0x%x, cacheIdx=0x%x\n", vc.NextA, cacheIdx );

#ifdef _M_X86
			static const bool s_profile = AVX512Profile::Enabled();
			if (s_profile)
				(*AVX512Profile::SoftCounterPtr(AVX512Profile::SpuAdpcmCacheHits))++;
#endif

			if (IsDevBuild)
				g_counter_cache_hits++;
		}
		else
		{
			// Only flag the cache if it's a non-dynamic memory range.
			if (vc.NextA >= SPU2_DYN_MEMLINE)
			{
				cacheLine.Validated = true;
				cacheLine.Prev1 = vc.Prev1;
				cacheLine.Prev2 = vc.Prev2;
			}

			if (IsDevBuild)
			{
				if (vc.NextA < SPU2_DYN_MEMLINE)
					g_counter_cache_ignores++;
				else
					g_counter_cache_misses++;
			}


			s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
			XA_decode_block(vc.SBuffer, memptr, vc.Prev1, vc.Prev2);
		}
	}

	// Get the sample index for NextA, we have to subtract 1 to ignore the loop header
	int sampleIdx = ((vc.NextA % pcm_WordsPerBlock) - 1) * 4;
	for (int i = 0; i < 4; i++)
	{
		vc.DecodeFifo[(vc.DecPosWrite + i) % 32] = vc.SBuffer[sampleIdx + i];
	}
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

static __forceinline s32 ApplyVolume(s32 data, s32 volume)
{
	return (volume * data) >> 15;
}

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeLR& volume)
{
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left),
		ApplyVolume(data.Right, volume.Right));
}

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeSlideLR& volume)
{
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left.Value),
		ApplyVolume(data.Right, volume.Right.Value));
}

static __forceinline void UpdateBlockHeader(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	for (int i = 0; s_mixIrqAny && i < 2; i++)
		if (Cores[i].IRQEnable && Cores[i].IRQA == (vc.NextA & 0xFFFF8))
			SetIrqCall(i);

	s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
	vc.LoopFlags = *memptr >> 8; // grab loop flags from the upper byte.

	if ((vc.LoopFlags & XAFLAG_LOOP_START) && !vc.LoopMode)
	{
		vc.LoopStartA = vc.NextA & 0xFFFF8;
	}
}

static __forceinline void EndBlock(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.LoopFlags & XAFLAG_LOOP_END)
	{
		thiscore.Regs.ENDX |= (1 << voiceidx);
		vc.NextA = vc.LoopStartA;
		if (!(vc.LoopFlags & XAFLAG_LOOP))
		{
			vc.Stop();

			if (IsDevBuild)
			{
				if (SPU2::MsgVoiceOff())
					SPU2::ConLog("* SPU2: Voice Off by EndPoint: %d \n", voiceidx);
			}
		}
	}

	IncrementNextA(thiscore, voiceidx);
	vc.SBuffer = nullptr;
}

// Returns true if the voice moved to another block.
static __forceinline bool AdvanceDecoder(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// When a voice is started at 0 pitch, NAX quickly advances to SSA + 5
	// So that would mean the decode buffer holds around 12 samples
	if (((int)(vc.DecPosWrite - vc.DecPosRead)) > 12) {
		// Sufficient data buffered
		return false;
	}

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		GetNextDataBuffered(thiscore, voiceidx);
	}

	vc.DecPosWrite += 4;

	IncrementNextA(thiscore, voiceidx);
	if ((vc.NextA & 7) == 0)
	{
		EndBlock(thiscore, voiceidx);
		return true;
	}

	return false;
}

static __forceinline void DecodeSamples(uint coreidx, uint voiceidx)
{
	V_Core& thiscore(Cores[coreidx]);

	// Update the block header on every audio frame
	UpdateBlockHeader(thiscore, voiceidx);

	AdvanceDecoder(thiscore, voiceidx);
}

static void __forceinline UpdatePitch(uint coreidx, uint voiceidx)
{
	V_Voice& vc(Cores[coreidx].Voices[voiceidx]);
	s32 pitch;

	// [Air] : re-ordered comparisons: Modulated is much more likely to be zero than voice,
	//   and so the way it was before it's have to check both voice and modulated values
	//   most of the time.  Now it'll just check Modulated and short-circuit past the voice
	//   check (not that it amounts to much, but eh every little bit helps).
	if ((vc.Modulated == 0) || (voiceidx == 0))
		pitch = vc.Pitch;
	else
		pitch = std::clamp((vc.Pitch * (32768 + Cores[coreidx].Voices[voiceidx - 1].OutX)) >> 15, 0, 0x3fff);

	pitch = std::min(pitch, 0x3FFF);
	vc.SP += pitch;
}

static __forceinline void CalculateADSR(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED)
	{
		vc.ADSR.Value = 0;
		return;
	}

	if (!vc.ADSR.Calculate(thiscore.Index | (voiceidx << 1)))
	{
		if (IsDevBuild)
		{
			if (SPU2::MsgVoiceOff())
				SPU2::ConLog("* SPU2: Voice Off by ADSR: %d \n", voiceidx);
		}
		vc.Stop();
	}

	pxAssume(vc.ADSR.Value >= 0); // ADSR should never be negative...
}

static __forceinline void ConsumeSamples(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	int consumed = vc.SP >> 12;
	vc.SP &= 0xfff;
	vc.DecPosRead += consumed;
}

static __forceinline s32 GetVoiceValues(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	int phase = (vc.SP & 0x0ff0) >> 4;
#ifdef _M_X86
	// Four contiguous taps (29 of 32 ring positions): one 16-byte load, per-tap (t * d) >> 15 kept as in the scalar
	// code, then a horizontal sum. Needs proper testing against the scalar path.
	const u32 pos = static_cast<u32>(vc.DecPosRead) & 31;
	if (pos <= 28)
	{
		const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&vc.DecodeFifo[pos]));
		const __m128i t = _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(interpTable[phase].data())));
		__m128i p = _mm_srai_epi32(_mm_mullo_epi32(d, t), 15);
		p = _mm_add_epi32(p, _mm_shuffle_epi32(p, 0x4e));
		p = _mm_add_epi32(p, _mm_shuffle_epi32(p, 0xb1));
		return _mm_cvtsi128_si32(p);
	}
#endif
	s32 out = 0;
	out += (interpTable[phase][0] * vc.DecodeFifo[(vc.DecPosRead + 0) % 32]) >> 15;
	out += (interpTable[phase][1] * vc.DecodeFifo[(vc.DecPosRead + 1) % 32]) >> 15;
	out += (interpTable[phase][2] * vc.DecodeFifo[(vc.DecPosRead + 2) % 32]) >> 15;
	out += (interpTable[phase][3] * vc.DecodeFifo[(vc.DecPosRead + 3) % 32]) >> 15;

	return out;
}

// This is Dr. Hell's noise algorithm as implemented in pcsxr
// Supposedly this is 100% accurate
static __forceinline void UpdateNoise(V_Core& thiscore)
{
	static const uint16_t noise_freq_add[5] = {
		0, 84, 140, 180, 210};


	u32 level = 0x8000 >> (thiscore.NoiseClk >> 2);
	level <<= 16;

	thiscore.NoiseCnt += 0x10000;

	thiscore.NoiseCnt += noise_freq_add[thiscore.NoiseClk & 3];
	if ((thiscore.NoiseCnt & 0xffff) >= noise_freq_add[4])
	{
		thiscore.NoiseCnt += 0x10000;
		thiscore.NoiseCnt -= noise_freq_add[thiscore.NoiseClk & 3];
	}

	if (thiscore.NoiseCnt >= level)
	{
		if ((level & (level - 1)) == 0)
			thiscore.NoiseCnt &= level - 1; // power-of-two level: repeated subtraction == mask (ADD-SPU-07)
		else
			while (thiscore.NoiseCnt >= level)
				thiscore.NoiseCnt -= level;

		// noise_add[(NoiseOut >> 10) & 63] == 1 ^ parity(index & 0x27) (ADD-SPU-08, needs proper testing)
		thiscore.NoiseOut = (thiscore.NoiseOut << 1) | (1u ^ (std::popcount((thiscore.NoiseOut >> 10) & 0x27u) & 1));
	}
}

static __forceinline s32 GetNoiseValues(V_Core& thiscore)
{
	return (s16)thiscore.NoiseOut;
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

// writes a signed value to the SPU2 ram
// Performs no cache invalidation -- use only for dynamic memory ranges
// of the SPU2 (between 0x0000 and SPU2_DYN_MEMLINE)
static __forceinline void spu2M_WriteFast(u32 addr, s16 value)
{
	// Fixes some of the oldest hangs in pcsx2's history! :p
	for (int i = 0; s_mixIrqAny && i < 2; i++)
	{
		if (Cores[i].IRQEnable && Cores[i].IRQA == addr)
		{
			//printf("Core %d special write IRQ Called (IRQ passed). IRQA = %x\n",i,addr);
			SetIrqCall(i);
		}
	}
// throw an assertion if the memory range is invalid:
#ifndef DEBUG_FAST
	pxAssume(addr < SPU2_DYN_MEMLINE);
#endif
	*GetMemPtr(addr) = value;
}


static __forceinline StereoOut32 MixVoice(uint coreidx, uint voiceidx)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Most games don't use much volume slide effects.  So only call the UpdateVolume
	// methods when needed by checking the flag outside the method here...
	// (Note: Ys 6 : Ark of Nephistm uses these effects)

	vc.Volume.Update();

	DecodeSamples(coreidx, voiceidx);

	StereoOut32 voiceOut(0, 0);
	s32 Value = 0;

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		if (vc.Noise)
			Value = GetNoiseValues(thiscore);
		else
			Value = GetVoiceValues(thiscore, voiceidx);

		// Update and Apply ADSR  (applies to normal and noise sources)

		CalculateADSR(thiscore, voiceidx);
		Value = ApplyVolume(Value, vc.ADSR.Value);
		vc.OutX = Value;

		if (IsDevBuild)
			DebugCores[coreidx].Voices[voiceidx].displayPeak = std::max(DebugCores[coreidx].Voices[voiceidx].displayPeak, (s32)vc.OutX);

		voiceOut = ApplyVolume(StereoOut32(Value, Value), vc.Volume);
	}

	// SPU2 Note: The spu2 continues to process voices for eternity, always, so we
	// have to run through all the motions of updating the voice regardless of it's
	// audible status.  Otherwise IRQs might not trigger and emulation might fail.

	UpdatePitch(coreidx, voiceidx);

	ConsumeSamples(thiscore, voiceidx);

	// Write-back of raw voice data (post ADSR applied)
	if (voiceidx == 1)
		spu2M_WriteFast(((0 == coreidx) ? 0x400 : 0xc00) + OutPos, Value);
	else if (voiceidx == 3)
		spu2M_WriteFast(((0 == coreidx) ? 0x600 : 0xe00) + OutPos, Value);

	return voiceOut;
}

static __forceinline void MixCoreVoices(VoiceMixSet& dest, const uint coreidx)
{
	V_Core& thiscore(Cores[coreidx]);

	for (uint voiceidx = 0; voiceidx < V_Core::NumVoices; ++voiceidx)
	{
		StereoOut32 VVal(MixVoice(coreidx, voiceidx));

		// Note: Results from MixVoice are ranged at 16 bits.

		dest.Dry.Left += VVal.Left & thiscore.VoiceGates[voiceidx].DryL;
		dest.Dry.Right += VVal.Right & thiscore.VoiceGates[voiceidx].DryR;
		dest.Wet.Left += VVal.Left & thiscore.VoiceGates[voiceidx].WetL;
		dest.Wet.Right += VVal.Right & thiscore.VoiceGates[voiceidx].WetR;
	}
}

static __forceinline StereoOut32 MixCore(const uint coreidx, const VoiceMixSet& inVoices, const StereoOut32& Input, const StereoOut32& Ext)
{
	V_Core& thiscore(Cores[coreidx]);

	thiscore.MasterVol.Update();

	// Saturate final result to standard 16 bit range.
	const VoiceMixSet Voices(clamp_mix(inVoices.Dry), clamp_mix(inVoices.Wet));

	// Write Mixed results To Output Area
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1000 : 0x1800) + OutPos, Voices.Dry.Left);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1200 : 0x1A00) + OutPos, Voices.Dry.Right);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1400 : 0x1C00) + OutPos, Voices.Wet.Left);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1600 : 0x1E00) + OutPos, Voices.Wet.Right);

	// Write mixed results to logfile (if enabled)

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_DryVoiceMix, Voices.Dry);
	WaveDump::WriteCore(thiscore.Index, CoreSrc_WetVoiceMix, Voices.Wet);
#endif

	// Mix in the Input data

	StereoOut32 TD(
		Input.Left & thiscore.DryGate.InpL,
		Input.Right & thiscore.DryGate.InpR);

	// Mix in the Voice data
	TD.Left += Voices.Dry.Left & thiscore.DryGate.SndL;
	TD.Right += Voices.Dry.Right & thiscore.DryGate.SndR;

	// Mix in the External (nothing/core0) data
	TD.Left += Ext.Left & thiscore.DryGate.ExtL;
	TD.Right += Ext.Right & thiscore.DryGate.ExtR;

	// ----------------------------------------------------------------------------
	//    Reverberation Effects Processing
	// ----------------------------------------------------------------------------
	// SPU2 has an FxEnable bit which seems to disable all reverb processing *and*
	// output, but does *not* disable the advancing buffers.  IRQs are not triggered
	// and reverb is rendered silent.
	//
	// Technically we should advance the buffers even when fx are disabled.  However
	// there are two things that make this very unlikely to matter:
	//
	//  1. Any SPU2 app wanting to avoid noise or pops needs to clear the reverb buffers
	//     when adjusting settings anyway; so the read/write positions in the reverb
	//     buffer after FxEnabled is set back to 1 doesn't really matter.
	//
	//  2. Writes to ESA (and possibly EEA) reset the buffer pointers to 0.
	//
	// On the other hand, updating the buffer is cheap and easy, so might as well. ;)

	StereoOut32 TW;

	// Mix Input, Voice, and External data:

	TW.Left = Input.Left & thiscore.WetGate.InpL;
	TW.Right = Input.Right & thiscore.WetGate.InpR;

	TW.Left += Voices.Wet.Left & thiscore.WetGate.SndL;
	TW.Right += Voices.Wet.Right & thiscore.WetGate.SndR;
	TW.Left += Ext.Left & thiscore.WetGate.ExtL;
	TW.Right += Ext.Right & thiscore.WetGate.ExtR;

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PreReverb, TW);
#endif

	StereoOut32 RV = thiscore.DoReverb(TW);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PostReverb, RV);
#endif

	// Mix Dry + Wet
	// (master volume is applied later to the result of both outputs added together).
	return TD + ApplyVolume(RV, thiscore.FxVol);
}

static __forceinline void MixOutput(const StereoOut32* input, const VoiceMixSet* VoiceData)
{
	// Note: Playmode 4 is SPDIF, which overrides other inputs.
	StereoOut32 InputData[2] =
		{
			// SPDIF is on Core 0:
			// Fixme:
			// 1. We do not have an AC3 decoder for the bitstream.
			// 2. Games usually provide a normal ADMA stream as well and want to see it getting read!
			/*(PlayMode&4) ? StereoOut32::Empty : */ ApplyVolume(input[0], Cores[0].InpVol),

			// CDDA is on Core 1:
			(PlayMode & 8) ? StereoOut32::Empty : ApplyVolume(input[1], Cores[1].InpVol)};

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_Input, InputData[0]);
	WaveDump::WriteCore(1, CoreSrc_Input, InputData[1]);
#endif

	StereoOut32 Ext(MixCore(0, VoiceData[0], InputData[0], StereoOut32::Empty));

	if ((PlayMode & 4) || (Cores[0].Mute != 0))
		Ext = StereoOut32::Empty;
	else
	{
		Ext = ApplyVolume(clamp_mix(Ext), Cores[0].MasterVol);
	}

	// Commit Core 0 output to ram before mixing Core 1:
	spu2M_WriteFast(0x800 + OutPos, Ext.Left);
	spu2M_WriteFast(0xA00 + OutPos, Ext.Right);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_External, Ext);
#endif

	Ext = ApplyVolume(Ext, Cores[1].ExtVol);
	StereoOut32 Out(MixCore(1, VoiceData[1], InputData[1], Ext));

	if (PlayMode & 8)
	{
		// Experimental CDDA support
		// The CDDA overrides all other mixer output.  It's a direct feed!

		Out = Cores[1].ReadInput_HiFi();
		//WaveLog::WriteCore( 1, "CDDA-32", OutL, OutR );
	}
	else
	{
		Out = ApplyVolume(clamp_mix(Out), Cores[1].MasterVol);
	}

#ifdef PCSX2_DEVBUILD
	// Log final output to wavefile.
	WaveDump::WriteCore(1, CoreSrc_External, Out);
#endif

	spu2Output(Out);

	// Update AutoDMA output positioning
	OutPos++;
	if (OutPos >= 0x200)
		OutPos = 0;

	if constexpr (IsDevBuild)
	{
		// used to throttle the output rate of cache stat reports
		static int p_cachestat_counter = 0;

		p_cachestat_counter++;
		if (p_cachestat_counter > (48000 * 10))
		{
			p_cachestat_counter = 0;
			if (SPU2::MsgCache())
			{
				SPU2::ConLog(" * SPU2 > CacheStats > Hits: %d  Misses: %d  Ignores: %d\n",
					g_counter_cache_hits,
					g_counter_cache_misses,
					g_counter_cache_ignores);
			}

			g_counter_cache_hits =
				g_counter_cache_misses =
					g_counter_cache_ignores = 0;
		}
	}
}

void spu2Mix(const StereoOut32* input)
{
	s_mixIrqAny = Cores[0].IRQEnable || Cores[1].IRQEnable;

	VoiceMixSet VoiceData[2] = {{StereoOut32::Empty, StereoOut32::Empty}, {StereoOut32::Empty, StereoOut32::Empty}}; // mixed voice data for each core.

	MixCoreVoices(VoiceData[0], 0);
	MixCoreVoices(VoiceData[1], 1);
	UpdateNoise(Cores[0]);
	UpdateNoise(Cores[1]);

	MixOutput(input, VoiceData);
}

// A stopped voice is silent, but it still runs through its blocks, which can be seen in NAX, LSAX and ENDX.
// Does that for count samples at once, or returns false if they have to be done one by one.
static __forceinline bool SkipStoppedVoice(V_Core& thiscore, const uint voiceidx, const uint count, const s32 pitch)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// The decoder adds four samples whenever there are 12 or less left. No more than four get consumed at a time, so
	// from here on a single addition is always enough to get above 12 again.
	const s32 buffered = static_cast<s32>(vc.DecPosWrite - vc.DecPosRead);
	if (buffered <= 8)
		return false;

	// Additions done by the time the given sample got its turn.
	const auto additions = [&vc, buffered, pitch](uint sample) {
		const s32 left = buffered - ((vc.SP + static_cast<s32>(sample) * pitch) >> 12);
		return (left > 12) ? 0u : static_cast<uint>((12 - left) / 4 + 1);
	};
	uint words = additions(count - 1);
	const bool last_sample_adds = (words != ((count > 1) ? additions(count - 2) : 0u));

	vc.DecPosWrite += words * 4;
	vc.SP += static_cast<s32>(count) * pitch;
	vc.DecPosRead += vc.SP >> 12;
	vc.SP &= 0xfff;

	UpdateBlockHeader(thiscore, voiceidx);
	while (words > 0)
	{
		const uint step = std::min<uint>(words, pcm_WordsPerBlock - (vc.NextA & 7));
		words -= step;
		vc.NextA = (vc.NextA + step) & 0xFFFFF;
		if (vc.NextA & 7)
			break;

		EndBlock(thiscore, voiceidx);

		// The next header is looked at by the sample after this one.
		if (words > 0 || !last_sample_adds)
			UpdateBlockHeader(thiscore, voiceidx);
	}

	return true;
}

// MixVoice() for count samples in a row. noise holds the core's noise output for each of them, and outx the previous
// voice's OutX, which gets replaced by this voice's.
static __forceinline void MixVoiceBatch(VoiceMixSet* dest, const uint coreidx, const uint voiceidx, const uint count, const s32* noise, s32* outx)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);
	const V_VoiceGates gates = thiscore.VoiceGates[voiceidx];
	const bool sliding = vc.Volume.Left.Enable || vc.Volume.Right.Enable;
	const bool modulated = vc.Modulated && voiceidx != 0;
	const s32 base_pitch = std::min<s32>(vc.Pitch, 0x3FFF);
	const bool capture = (voiceidx == 1 || voiceidx == 3);
	s16* const capture_mem = GetMemPtr(((voiceidx == 1) ? 0x400 : 0x600) + (coreidx ? 0x800 : 0));

	// Samples left for which the envelope does nothing but count.
	u32 envelope_steady = 0;
	u32 envelope_inc = 0;
	bool new_block = true;

	for (uint i = 0; i < count; i++)
	{
		if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED && !modulated && SkipStoppedVoice(thiscore, voiceidx, count - i, base_pitch))
		{
			for (uint j = i; sliding && j < count; j++)
				vc.Volume.Update();
			std::fill(outx + i, outx + count, vc.OutX);
			for (uint j = i; capture && j < count; j++)
				capture_mem[(OutPos + j) & 0x1ff] = 0;
			return;
		}

		if (sliding)
			vc.Volume.Update();

		// Sample memory does not change during a batch, so the header only needs another look in a new block.
		if (new_block)
			UpdateBlockHeader(thiscore, voiceidx);
		new_block = AdvanceDecoder(thiscore, voiceidx);

		s32 Value = 0;
		if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
		{
			Value = vc.Noise ? noise[i] : GetVoiceValues(thiscore, voiceidx);

			if (envelope_steady > 0)
			{
				envelope_steady--;
				vc.ADSR.Counter += envelope_inc;
			}
			else
			{
				const u8 phase = vc.ADSR.Phase;
				CalculateADSR(thiscore, voiceidx);

				// The end of phase test just failed, and will keep failing until the level changes.
				if (vc.ADSR.Phase == phase)
				{
					envelope_inc = vc.ADSR.GetCounterIncrement();
					envelope_steady = (0x7fff - vc.ADSR.Counter) / envelope_inc;
				}
			}

			Value = ApplyVolume(Value, vc.ADSR.Value);
			vc.OutX = Value;

			if (IsDevBuild)
				DebugCores[coreidx].Voices[voiceidx].displayPeak = std::max(DebugCores[coreidx].Voices[voiceidx].displayPeak, (s32)vc.OutX);

			const StereoOut32 VVal(ApplyVolume(StereoOut32(Value, Value), vc.Volume));
			dest[i].Dry.Left += VVal.Left & gates.DryL;
			dest[i].Dry.Right += VVal.Right & gates.DryR;
			dest[i].Wet.Left += VVal.Left & gates.WetL;
			dest[i].Wet.Right += VVal.Right & gates.WetR;
		}

		vc.SP += modulated ? std::min(std::clamp((vc.Pitch * (32768 + outx[i])) >> 15, 0, 0x3fff), 0x3fff) : base_pitch;
		outx[i] = vc.OutX;

		ConsumeSamples(thiscore, voiceidx);

		if (capture)
			capture_mem[(OutPos + i) & 0x1ff] = Value;
	}
}

// Voices which play the same block from a different decoder state share its cache entry and overwrite each other's samples.
// That happens in a different order here than in spu2Mix(), it is wrong either way.
void spu2MixBatch(const StereoOut32 (*input)[2], uint count)
{
	pxAssume(count <= SPU2_MAX_MIX_BATCH);

	s_mixIrqAny = false;

	VoiceMixSet VoiceData[2][SPU2_MAX_MIX_BATCH];
	std::memset(static_cast<void*>(VoiceData), 0, sizeof(VoiceData));

	for (uint coreidx = 0; coreidx < 2; coreidx++)
	{
		s32 noise[SPU2_MAX_MIX_BATCH];
		s32 outx[SPU2_MAX_MIX_BATCH];
		for (uint i = 0; i < count; i++)
		{
			noise[i] = GetNoiseValues(Cores[coreidx]);
			UpdateNoise(Cores[coreidx]);
		}

		for (uint voiceidx = 0; voiceidx < V_Core::NumVoices; ++voiceidx)
			MixVoiceBatch(VoiceData[coreidx], coreidx, voiceidx, count, noise, outx);
	}

	for (uint i = 0; i < count; i++)
	{
		Cycles++;
		const VoiceMixSet sample[2] = {VoiceData[0][i], VoiceData[1][i]};
		MixOutput(input[i], sample);
	}
}

MULTI_ISA_UNSHARED_END
