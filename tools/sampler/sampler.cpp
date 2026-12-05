// SPDX-License-Identifier: GPL-3.0+
// Minimal user-mode sampling profiler for Windows (no admin needed): suspends every thread of a process
// at a fixed rate, reads RIP, and prints a per-thread histogram resolved through the PDB (dbghelp).
// Addresses outside any loaded module are reported as "<JIT/unknown>" (recompiled EE/VU code).
// Usage: sampler.exe <pid> <seconds> <hz> <symbol-search-path> [top-n-functions] [top-n-threads]
// Build: cl /EHsc /O2 sampler.cpp dbghelp.lib
// Suspending threads perturbs timing a little; treat the result as a distribution, not as absolute speed.

#include <windows.h>
#include <dbghelp.h>
#include <tlhelp32.h>
#include <psapi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct ThreadStat
{
	std::string name;
	unsigned long long total = 0;
	std::unordered_map<unsigned long long, unsigned> hist;
	// For leaf routines (memcpy/memset): the word at [rsp] is the caller, per hot address.
	std::unordered_map<unsigned long long, std::unordered_map<unsigned long long, unsigned>> callers;
	// Full call stacks (3 frames above a CRT routine) for samples inside the MSVC runtime.
	std::map<std::vector<unsigned long long>, unsigned> crt_stacks;
};

static std::string ThreadName(HANDLE th)
{
	using Fn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
	static Fn fn = reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "GetThreadDescription"));
	if (!fn)
		return "";
	PWSTR w = nullptr;
	if (FAILED(fn(th, &w)) || !w)
		return "";
	char buf[128];
	WideCharToMultiByte(CP_UTF8, 0, w, -1, buf, sizeof(buf), nullptr, nullptr);
	LocalFree(w);
	return buf;
}

int main(int argc, char** argv)
{
	if (argc < 5)
	{
		std::fprintf(stderr, "usage: sampler <pid> <seconds> <hz> <searchpath> [topfn] [topthreads]\n");
		return 2;
	}
	const DWORD pid = static_cast<DWORD>(std::atoi(argv[1]));
	const double seconds = std::atof(argv[2]);
	const int hz = std::atoi(argv[3]);
	const char* sympath = argv[4];
	const int topfn = argc > 5 ? std::atoi(argv[5]) : 12;
	const int topthreads = argc > 6 ? std::atoi(argv[6]) : 8;

	HANDLE proc = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, FALSE, pid);
	if (!proc)
	{
		std::fprintf(stderr, "OpenProcess failed (%lu)\n", GetLastError());
		return 1;
	}

	SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_NO_PROMPTS | SYMOPT_LOAD_LINES);
	SymInitialize(proc, sympath, TRUE);

	// Address range of the MSVC runtime (memcpy/memset live there) for the stack walks below.
	unsigned long long crt_base = 0, crt_end = 0;
	{
		HMODULE mods[1024];
		DWORD needed = 0;
		if (EnumProcessModules(proc, mods, sizeof(mods), &needed))
		{
			for (DWORD i = 0; i < needed / sizeof(HMODULE); i++)
			{
				char name[MAX_PATH];
				if (GetModuleBaseNameA(proc, mods[i], name, sizeof(name)) && _stricmp(name, "VCRUNTIME140.dll") == 0)
				{
					MODULEINFO mi = {};
					if (GetModuleInformation(proc, mods[i], &mi, sizeof(mi)))
					{
						crt_base = reinterpret_cast<unsigned long long>(mi.lpBaseOfDll);
						crt_end = crt_base + mi.SizeOfImage;
					}
				}
			}
		}
	}

	std::map<DWORD, ThreadStat> stats;
	std::map<DWORD, HANDLE> handles;
	LARGE_INTEGER freq, start, now;
	QueryPerformanceFrequency(&freq);
	QueryPerformanceCounter(&start);
	const double period = 1.0 / hz;
	double next = 0.0;
	unsigned long long rounds = 0;

	for (;;)
	{
		QueryPerformanceCounter(&now);
		const double t = double(now.QuadPart - start.QuadPart) / freq.QuadPart;
		if (t >= seconds)
			break;
		if (t < next)
		{
			Sleep(0);
			continue;
		}
		next += period;
		++rounds;

		// Refresh the thread list occasionally (threads are created at startup).
		if (rounds % 64 == 1)
		{
			HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
			THREADENTRY32 te = {sizeof(te)};
			if (snap != INVALID_HANDLE_VALUE && Thread32First(snap, &te))
			{
				do
				{
					if (te.th32OwnerProcessID == pid && !handles.count(te.th32ThreadID))
					{
						HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
						if (th)
							handles[te.th32ThreadID] = th;
					}
				} while (Thread32Next(snap, &te));
			}
			if (snap != INVALID_HANDLE_VALUE)
				CloseHandle(snap);
		}

		for (auto& [tid, th] : handles)
		{
			if (SuspendThread(th) == static_cast<DWORD>(-1))
				continue;
			CONTEXT ctx = {};
			ctx.ContextFlags = CONTEXT_FULL;
			const bool ok = GetThreadContext(th, &ctx) != 0;
			std::vector<unsigned long long> crt_stack;
			if (ok && ctx.Rip >= crt_base && ctx.Rip < crt_end)
			{
				// Walk while the thread is still suspended: the three frames above the runtime routine.
				CONTEXT walk = ctx;
				STACKFRAME64 f = {};
				f.AddrPC.Offset = walk.Rip;
				f.AddrPC.Mode = AddrModeFlat;
				f.AddrFrame.Offset = walk.Rsp;
				f.AddrFrame.Mode = AddrModeFlat;
				f.AddrStack.Offset = walk.Rsp;
				f.AddrStack.Mode = AddrModeFlat;
				for (int depth = 0; depth < 4; depth++)
				{
					if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, th, &f, &walk, nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr))
						break;
					if (depth > 0)
						crt_stack.push_back(f.AddrPC.Offset);
				}
			}
			ResumeThread(th);
			if (!ok)
				continue;
			ThreadStat& s = stats[tid];
			if (s.name.empty())
				s.name = ThreadName(th);
			s.total++;
			s.hist[ctx.Rip]++;
			if (!crt_stack.empty())
				s.crt_stacks[crt_stack]++;
			unsigned long long ret = 0;
			if (ReadProcessMemory(proc, reinterpret_cast<LPCVOID>(ctx.Rsp), &ret, sizeof(ret), nullptr))
				s.callers[ctx.Rip][ret]++;
		}
	}

	std::vector<std::pair<DWORD, ThreadStat*>> order;
	for (auto& [tid, s] : stats)
		order.push_back({tid, &s});
	std::sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.second->total > b.second->total; });

	std::printf("samples/thread: %llu rounds at %d Hz over %.1f s (crt range %llx-%llx)\n", rounds, hz, seconds, crt_base, crt_end);
	int shown = 0;
	for (auto& [tid, sp] : order)
	{
		ThreadStat& s = *sp;
		if (shown >= topthreads)
			break;
		// Resolve per unique address, then merge by function.
		std::map<std::string, unsigned long long> byfn, byline;
		for (auto& [rip, n] : s.hist)
		{
			char buf[sizeof(SYMBOL_INFO) + 256] = {};
			PSYMBOL_INFO sym = reinterpret_cast<PSYMBOL_INFO>(buf);
			sym->SizeOfStruct = sizeof(SYMBOL_INFO);
			sym->MaxNameLen = 255;
			DWORD64 disp = 0;
			std::string name;
			IMAGEHLP_MODULE64 mod = {sizeof(mod)};
			if (!SymGetModuleInfo64(proc, rip, &mod))
				name = "<JIT/unknown>";
			else if (SymFromAddr(proc, rip, &disp, sym))
				name = std::string(mod.ModuleName) + "!" + sym->Name;
			else
				name = std::string(mod.ModuleName) + "!?";
			byfn[name] += n;
			// Source line (needs the PDB line table); merged per file:line below.
			IMAGEHLP_LINE64 line = {sizeof(line)};
			DWORD ldisp = 0;
			if (SymGetLineFromAddr64(proc, rip, &ldisp, &line))
			{
				const char* base = std::strrchr(line.FileName, '\\');
				byline[std::string(base ? base + 1 : line.FileName) + ":" + std::to_string(line.LineNumber)] += n;
			}
		}
		std::vector<std::pair<std::string, unsigned long long>> v(byfn.begin(), byfn.end());
		std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
		// Skip threads that are almost entirely parked in a wait.
		if (!v.empty() && v[0].first.find("Wait") != std::string::npos && v[0].second * 10 >= s.total * 9)
			continue;
		std::printf("\n== thread %lu \"%s\"  %llu samples ==\n", tid, s.name.c_str(), s.total);
		for (int i = 0; i < topfn && i < static_cast<int>(v.size()); i++)
			std::printf("  %5.1f%%  %s\n", 100.0 * v[i].second / s.total, v[i].first.c_str());
		{
			std::vector<std::pair<std::string, unsigned long long>> lv(byline.begin(), byline.end());
			std::sort(lv.begin(), lv.end(), [](auto& a, auto& b) { return a.second > b.second; });
			std::printf("  -- hottest source lines --\n");
			for (int i = 0; i < 14 && i < static_cast<int>(lv.size()); i++)
				std::printf("  %5.1f%%  %s\n", 100.0 * lv[i].second / s.total, lv[i].first.c_str());
		}
		// Raw hot addresses as module+offset, for code the symbol table cannot name precisely.
		std::vector<std::pair<unsigned long long, unsigned>> addrs(s.hist.begin(), s.hist.end());
		std::sort(addrs.begin(), addrs.end(), [](auto& a, auto& b) { return a.second > b.second; });
		if (!s.crt_stacks.empty())
		{
			std::vector<std::pair<std::vector<unsigned long long>, unsigned>> sv(s.crt_stacks.begin(), s.crt_stacks.end());
			std::sort(sv.begin(), sv.end(), [](auto& a, auto& b) { return a.second > b.second; });
			std::printf("  -- callers of runtime routines (memcpy/memset...) --\n");
			for (int i = 0; i < 6 && i < static_cast<int>(sv.size()); i++)
			{
				std::printf("  %5.1f%% ", 100.0 * sv[i].second / s.total);
				for (unsigned long long a : sv[i].first)
				{
					char buf[sizeof(SYMBOL_INFO) + 256] = {};
					PSYMBOL_INFO sym = reinterpret_cast<PSYMBOL_INFO>(buf);
					sym->SizeOfStruct = sizeof(SYMBOL_INFO);
					sym->MaxNameLen = 255;
					DWORD64 disp = 0;
					IMAGEHLP_MODULE64 rm = {sizeof(rm)};
					if (SymGetModuleInfo64(proc, a, &rm) && SymFromAddr(proc, a, &disp, sym))
						std::printf(" <- %s+0x%llx", sym->Name, disp);
					else
						std::printf(" <- 0x%llx", a);
				}
				std::printf("\n");
			}
		}
		{
			// Samples in code outside any module, bucketed by 4MB (recompiler caches: tell EE/IOP/VU apart by base).
			std::map<unsigned long long, unsigned long long> jb;
			for (auto& [rip, n] : s.hist)
			{
				IMAGEHLP_MODULE64 jm = {sizeof(jm)};
				if (!SymGetModuleInfo64(proc, rip, &jm))
					jb[rip >> 22] += n;
			}
			std::vector<std::pair<unsigned long long, unsigned long long>> jv(jb.begin(), jb.end());
			std::sort(jv.begin(), jv.end(), [](auto& a, auto& b) { return a.second > b.second; });
			std::printf("  -- JIT samples by 4MB region --\n");
			for (int i = 0; i < 12 && i < static_cast<int>(jv.size()); i++)
				std::printf("  %5.1f%%  0x%llx\n", 100.0 * jv[i].second / s.total, jv[i].first << 22);
		}
		if (const char* dump_dir = std::getenv("SAMPLER_DUMPJIT"))
		{
			// Dump the 64KB pages that hold the most JIT samples (code bytes + per-address counts), so the
			// sample-weighted instruction mix can be computed offline with a disassembler.
			std::map<unsigned long long, unsigned long long> page_samples;
			for (auto& [rip, n] : s.hist)
			{
				IMAGEHLP_MODULE64 jm = {sizeof(jm)};
				if (!SymGetModuleInfo64(proc, rip, &jm))
					page_samples[rip >> 16] += n;
			}
			std::vector<std::pair<unsigned long long, unsigned long long>> pv(page_samples.begin(), page_samples.end());
			std::sort(pv.begin(), pv.end(), [](auto& a, auto& b) { return a.second > b.second; });
			char path[512];
			std::snprintf(path, sizeof(path), "%s\\t%lu.counts.txt", dump_dir, tid);
			FILE* cf = std::fopen(path, "w");
			for (int i = 0; i < 40 && i < static_cast<int>(pv.size()); i++)
			{
				const unsigned long long base = pv[i].first << 16;
				std::vector<unsigned char> mem(0x10000);
				SIZE_T got = 0;
				if (!ReadProcessMemory(proc, reinterpret_cast<LPCVOID>(base), mem.data(), mem.size(), &got) || got == 0)
					continue;
				std::snprintf(path, sizeof(path), "%s\\t%lu_%llx.bin", dump_dir, tid, base);
				if (FILE* bf = std::fopen(path, "wb"))
				{
					std::fwrite(mem.data(), 1, got, bf);
					std::fclose(bf);
				}
			}
			if (cf)
			{
				for (auto& [rip, n] : s.hist)
				{
					IMAGEHLP_MODULE64 jm = {sizeof(jm)};
					if (!SymGetModuleInfo64(proc, rip, &jm))
						std::fprintf(cf, "%llx %u\n", rip, static_cast<unsigned>(n));
				}
				std::fclose(cf);
			}
		}
		std::printf("  -- hottest addresses --\n");
		const char* naddr_env = std::getenv("SAMPLER_ADDRS");
		const int naddr = naddr_env ? std::atoi(naddr_env) : 6;
		for (int i = 0; i < naddr && i < static_cast<int>(addrs.size()); i++)
		{
			IMAGEHLP_MODULE64 mod = {sizeof(mod)};
			if (SymGetModuleInfo64(proc, addrs[i].first, &mod))
				std::printf("  %5.1f%%  %s+0x%llx\n", 100.0 * addrs[i].second / s.total, mod.ModuleName, addrs[i].first - mod.BaseOfImage);
			else
				std::printf("  %5.1f%%  jit 0x%llx\n", 100.0 * addrs[i].second / s.total, addrs[i].first);
			// Most common [rsp] words for this address (a return address if the routine is a leaf).
			auto& cm = s.callers[addrs[i].first];
			std::vector<std::pair<unsigned long long, unsigned>> cv(cm.begin(), cm.end());
			std::sort(cv.begin(), cv.end(), [](auto& a, auto& b) { return a.second > b.second; });
			for (int j = 0; j < 3 && j < static_cast<int>(cv.size()); j++)
			{
				char buf[sizeof(SYMBOL_INFO) + 256] = {};
				PSYMBOL_INFO sym = reinterpret_cast<PSYMBOL_INFO>(buf);
				sym->SizeOfStruct = sizeof(SYMBOL_INFO);
				sym->MaxNameLen = 255;
				DWORD64 disp = 0;
				IMAGEHLP_MODULE64 rm = {sizeof(rm)};
				if (SymGetModuleInfo64(proc, cv[j].first, &rm) && SymFromAddr(proc, cv[j].first, &disp, sym))
					std::printf("            [rsp] %s!%s+0x%llx  (%u)\n", rm.ModuleName, sym->Name, disp, cv[j].second);
				else
					std::printf("            [rsp] 0x%llx  (%u)\n", cv[j].first, cv[j].second);
			}
		}
	}
	return 0;
}
