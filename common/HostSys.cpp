// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "HostSys.h"
#include "Console.h"
#include "Threading.h"
#include "VectorIntrin.h"

#if defined(ARCH_X86) && !defined(_MSC_VER)
#include <cpuid.h>
#include <x86intrin.h>
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>

#ifndef __APPLE__
#include "cpuinfo.h"
#endif

static u32 PAUSE_TIME = 0;

static void MultiPause()
{
#ifdef ARCH_X86
	_mm_pause();
	_mm_pause();
	_mm_pause();
	_mm_pause();
	_mm_pause();
	_mm_pause();
	_mm_pause();
	_mm_pause();
#elif defined(ARCH_ARM64) && defined(_MSC_VER)
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
	__isb(_ARM64_BARRIER_SY);
#elif defined(ARCH_ARM64)
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
	__asm__ __volatile__("isb");
#else
#error Unknown architecture.
#endif
}

static u32 MeasurePauseTime()
{
	// GetCPUTicks may have resolution as low as 1µs
	// One call to MultiPause could take anywhere from 20ns (fast Haswell) to 400ns (slow Skylake)
	// We want a measurement of reasonable resolution, but don't want to take too long
	// So start at a fairly small number and increase it if it's too fast
	for (int testcnt = 64; true; testcnt *= 2)
	{
		u64 start = GetCPUTicks();
		for (int i = 0; i < testcnt; i++)
		{
			MultiPause();
		}
		u64 time = GetCPUTicks() - start;
		if (time > 100)
		{
			u64 nanos = (time * 1000000000) / GetTickFrequency();
			return (nanos / testcnt) + 1;
		}
	}
}

__noinline static void UpdatePauseTime()
{
	u64 wait = GetCPUTicks() + GetTickFrequency() / 100; // Wake up processor (spin for 10ms)
	while (GetCPUTicks() < wait)
		;
	u32 pause = MeasurePauseTime();
	// Take a few measurements in case something weird happens during one
	// (e.g. OS interrupt)
	for (int i = 0; i < 4; i++)
		pause = std::min(pause, MeasurePauseTime());
	PAUSE_TIME = pause;
	DevCon.WriteLn("MultiPause time: %uns", pause);
}

u32 ShortSpin()
{
	u32 inc = PAUSE_TIME;
	if (inc == 0) [[unlikely]]
	{
		UpdatePauseTime();
		inc = PAUSE_TIME;
	}

	u32 time = 0;
	// Sleep for approximately 500ns
	for (; time < 500; time += inc)
		MultiPause();

	return time;
}

#ifdef ARCH_X86
static std::array<u32, 4> ReadCPUID(u32 leaf)
{
#ifdef _MSC_VER
	int regs[4];
	__cpuidex(regs, static_cast<int>(leaf), 0);
	return {static_cast<u32>(regs[0]), static_cast<u32>(regs[1]), static_cast<u32>(regs[2]), static_cast<u32>(regs[3])};
#else
	std::array<u32, 4> regs;
	__cpuid_count(leaf, 0, regs[0], regs[1], regs[2], regs[3]);
	return regs;
#endif
}

static double DetectWaitpkgTscFrequency()
{
	if (ReadCPUID(0)[0] < 0x15 || (ReadCPUID(7)[2] & (1u << 5)) == 0 ||
		ReadCPUID(0x80000000)[0] < 0x80000007 || (ReadCPUID(0x80000007)[3] & (1u << 8)) == 0)
		return 0.0;

	const auto [denominator, numerator, crystal_hz, reserved] = ReadCPUID(0x15);
	if (denominator == 0 || numerator == 0 || crystal_hz == 0)
		return 0.0;

	return static_cast<double>(crystal_hz) * numerator / denominator;
}

static double GetWaitpkgTscFrequency()
{
	static const double frequency = DetectWaitpkgTscFrequency();
	return frequency;
}

// WAITPKG paths are always on when the CPU reports WAITPKG + an invariant TSC with a known frequency
// (e.g. Alder Lake). There is no env switch any more; CPUs without WAITPKG fall back to PAUSE.
static double GetThrottleTpauseRatio()
{
	static const double ratio = GetWaitpkgTscFrequency() / GetTickFrequency();
	return ratio;
}

static u64 GetGpuFenceTpauseTicks()
{
	static const u64 ticks = static_cast<u64>(GetWaitpkgTscFrequency() / 2000000.0); // 500 ns
	return ticks;
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
static void TpauseUntil(u64 deadline)
{
	_tpause(1, deadline); // C0.1 favors faster wakeup.
}

template <typename T>
#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("waitpkg")))
#endif
static void UmwaitForChange(const std::atomic<T>& state, T expected, u64 ticks)
{
	_umonitor(const_cast<std::atomic<T>*>(&state));
	// Arm the monitor before the recheck so a write racing with this wait cannot be missed.
	std::atomic_signal_fence(std::memory_order_seq_cst);
	if (state.load(std::memory_order_relaxed) == expected)
		_umwait(1, __rdtsc() + ticks);
}
#endif

void ShortWaitUntil(u64 deadline)
{
#ifdef ARCH_X86
	const double tsc_ticks_per_host_tick = GetThrottleTpauseRatio();
	if (tsc_ticks_per_host_tick > 0.0)
	{
		const u64 max_wait_ticks = GetTickFrequency() / 20000; // 50 us
		const u64 spin_ticks = GetTickFrequency() / 500000; // 2 us
		for (;;)
		{
			const u64 tsc = __rdtsc();
			const u64 now = GetCPUTicks();
			if (now >= deadline)
				return;
			if (deadline - now <= spin_ticks)
				break;

			// TPAUSE can return early. Keep the frame deadline in the host timer's clock domain.
			const u64 remaining = std::min(deadline - now, max_wait_ticks);
			TpauseUntil(tsc + static_cast<u64>(remaining * tsc_ticks_per_host_tick));
		}
		// ShortSpin calibrates on first use, which would overrun this final window.
		while (GetCPUTicks() < deadline)
			_mm_pause();
		return;
	}
#endif
	while (GetCPUTicks() < deadline)
		ShortSpin();
}

void SleepUntilWithShortWait(u64 deadline, [[maybe_unused]] u64 short_wait_ticks)
{
#ifdef ARCH_X86
	if (GetThrottleTpauseRatio() > 0.0)
	{
		const u64 now = GetCPUTicks();
		if (deadline > now && deadline - now > short_wait_ticks)
			Threading::SleepUntil(deadline - short_wait_ticks);
		ShortWaitUntil(deadline);
		return;
	}
#endif
	Threading::SleepUntil(deadline);
}

bool IsGpuFenceTpauseEnabled()
{
#ifdef ARCH_X86
	return GetGpuFenceTpauseTicks() != 0;
#else
	return false;
#endif
}

void ShortGpuFenceSpin()
{
#ifdef ARCH_X86
	if (const u64 ticks = GetGpuFenceTpauseTicks(); ticks != 0)
	{
		TpauseUntil(__rdtsc() + ticks);
		return;
	}
#endif
	ShortSpin();
}

u32 ShortSpinOn([[maybe_unused]] const std::atomic<s32>& state, [[maybe_unused]] s32 expected, [[maybe_unused]] u32 remaining_ns)
{
#ifdef ARCH_X86
	static const double ticks_per_ns = GetWaitpkgTscFrequency() / 1000000000.0;
	if (ticks_per_ns > 0.0)
	{
		const u64 start = GetCPUTicks();
		const u32 wait_ns = std::min(remaining_ns, 50000u);
		UmwaitForChange(state, expected, static_cast<u64>(wait_ns * ticks_per_ns));
		// UMWAIT can return early after a notification, an interrupt, or an OS-imposed time limit.
		const double elapsed_ns = (GetCPUTicks() - start) * (1000000000.0 / GetTickFrequency());
		return static_cast<u32>(std::clamp(elapsed_ns, 1.0, static_cast<double>(remaining_ns)));
	}
#endif
	return ShortSpin();
}

template <typename T>
bool TryShortWaitForChange([[maybe_unused]] const std::atomic<T>& state, [[maybe_unused]] T expected, [[maybe_unused]] u32 wait_ns)
{
#ifdef ARCH_X86
	static const double ticks_per_ns = GetWaitpkgTscFrequency() / 1000000000.0;
	if (ticks_per_ns > 0.0)
	{
		UmwaitForChange(state, expected, static_cast<u64>(wait_ns * ticks_per_ns));
		return state.load(std::memory_order_relaxed) != expected;
	}
#endif
	return false;
}

template bool TryShortWaitForChange(const std::atomic<s32>&, s32, u32);
template bool TryShortWaitForChange(const std::atomic<size_t>&, size_t, u32);

#ifdef ARCH_X86
static bool HasCldemote()
{
	// PCSX2_NO_CLDEMOTE=1 turns it off for A/B timing.
	static const bool has = ReadCPUID(0)[0] >= 7 && (ReadCPUID(7)[2] & (1u << 25)) != 0 && !std::getenv("PCSX2_NO_CLDEMOTE");
	return has;
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("cldemote")))
#endif
static void DemoteLines(uintptr_t first, uintptr_t end)
{
	for (uintptr_t line = first; line < end; line += 64)
		_cldemote(reinterpret_cast<const void*>(line));
}
#endif

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("prfchw")))
#endif
static void PrefetchLinesW(uintptr_t first, uintptr_t end)
{
	for (uintptr_t line = first; line < end; line += 64)
		_m_prefetchw(reinterpret_cast<const void*>(line));
}

void PrefetchRingForWrite([[maybe_unused]] const void* ptr, [[maybe_unused]] size_t bytes)
{
#ifdef ARCH_X86
	// PREFETCHW (CPUID 0x80000001 ECX[8]) pulls the next ring slots in exclusive state so the producer's
	// stores do not wait on an ownership request to the consumer core. Needs proper testing.
	// PCSX2_NO_PREFETCHW=1 turns it off for A/B timing.
	static const bool has = ReadCPUID(0x80000000)[0] >= 0x80000001 && (ReadCPUID(0x80000001)[2] & (1u << 8)) != 0 &&
	                        !std::getenv("PCSX2_NO_PREFETCHW");
	if (!has) [[unlikely]]
		return;
	const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63);
	const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + bytes + 63) & ~uintptr_t(63);
	PrefetchLinesW(begin, std::min<uintptr_t>(end, begin + 4 * 64));
#endif
}

void DemoteWrittenLines([[maybe_unused]] const void* ptr, [[maybe_unused]] size_t bytes)
{
#ifdef ARCH_X86
	// Needs proper testing: demoting lines the consumer is not about to read just costs a later re-fetch.
	if (!HasCldemote()) [[unlikely]]
		return;
	constexpr size_t max_lines = 8;
	const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
	const uintptr_t first = (begin + 63) & ~uintptr_t(63);
	uintptr_t end = (begin + bytes) & ~uintptr_t(63);
	if (end <= first)
		return;
	end = std::min<uintptr_t>(end, first + max_lines * 64);
	DemoteLines(first, end);
#endif
}

static u32 GetSpinTime()
{
	if (char* req = getenv("WAIT_SPIN_MICROSECONDS"))
	{
		return 1000 * atoi(req);
	}
	else
	{
		return 50 * 1000; // 50µs
	}
}

const u32 SPIN_TIME_NS = GetSpinTime();

#ifdef __APPLE__
// https://alastairs-place.net/blog/2013/01/10/interesting-os-x-crash-report-tidbits/
// https://opensource.apple.com/source/WebKit2/WebKit2-7608.3.10.0.3/Platform/spi/Cocoa/CrashReporterClientSPI.h.auto.html
struct crash_info_t
{
	u64 version;
	u64 message;
	u64 signature;
	u64 backtrace;
	u64 message2;
	u64 reserved;
	u64 reserved2;
};
#define CRASH_ANNOTATION __attribute__((used, section("__DATA,__crash_info")))
#define CRASH_VERSION 4
extern "C" crash_info_t gCRAnnotations CRASH_ANNOTATION = { CRASH_VERSION };
#endif

void AbortWithMessage(const char* msg)
{
#ifdef __APPLE__
	gCRAnnotations.message = reinterpret_cast<size_t>(msg);
	// Some macOS's seem to have issues displaying non-static `message`s, so throw it in here too
	gCRAnnotations.backtrace = gCRAnnotations.message;
#endif
	abort();
}

#ifndef __APPLE__
// MacOS version is in DarwinMisc
static CPUInfo CalcCPUInfo()
{
	CPUInfo out;
	out.name = cpuinfo_get_package(0)->name;
	out.num_threads = cpuinfo_get_processors_count();
	out.num_clusters = cpuinfo_get_clusters_count();
	out.num_big_cores = 0;
	out.num_small_cores = 0;
	const cpuinfo_cluster* clusters = cpuinfo_get_clusters();
	uint64_t big_freq = 0;
	for (uint32_t i = 0; i < out.num_clusters; i++)
	{
		const cpuinfo_cluster& cluster = clusters[i];
		if (cluster.frequency > big_freq)
		{
			out.num_small_cores += out.num_big_cores;
			out.num_big_cores = cluster.core_count;
			big_freq = cluster.frequency;
		}
		else if (cluster.frequency == big_freq)
		{
			out.num_big_cores += cluster.core_count;
		}
		else
		{
			out.num_small_cores += cluster.core_count;
		}
	}
	return out;
}

const CPUInfo& GetCPUInfo()
{
	static const CPUInfo info = CalcCPUInfo();
	return info;
}
#endif
