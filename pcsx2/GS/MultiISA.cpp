// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "MultiISA.h"

#include "common/Console.h"

#include "cpuinfo.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#define strcasecmp _stricmp
#endif

#ifdef _M_X86

static ProcessorFeatures::VectorISA getCurrentISA(bool disableAVX512)
{
	// For debugging
	if (const char* over = std::getenv("OVERRIDE_VECTOR_ISA"))
	{
		if (!disableAVX512 && (strcasecmp(over, "avx512") == 0 || strcasecmp(over, "avx512f") == 0))
		{
			fprintf(stderr, "Vector ISA Override: AVX512 (Ice Lake)\n");
			return ProcessorFeatures::VectorISA::AVX512;
		}
		if (strcasecmp(over, "avx2") == 0)
		{
			fprintf(stderr, "Vector ISA Override: AVX2\n");
			return ProcessorFeatures::VectorISA::AVX2;
		}
		if (strcasecmp(over, "avx") == 0)
		{
			fprintf(stderr, "Vector ISA Override: AVX\n");
			return ProcessorFeatures::VectorISA::AVX;
		}
		if (strcasecmp(over, "sse4") == 0)
		{
			fprintf(stderr, "Vector ISA Override: SSE4\n");
			return ProcessorFeatures::VectorISA::SSE4;
		}
	}

	if (!cpuinfo_has_x86_avx())
		return ProcessorFeatures::VectorISA::SSE4;
	if (!cpuinfo_has_x86_avx2())
		return ProcessorFeatures::VectorISA::AVX;
	// The isa_avx512 build targets Ice Lake, so plain AVX-512F (Skylake-X) stays on AVX2.
	if (disableAVX512 || !(cpuinfo_has_x86_avx512f() && cpuinfo_has_x86_avx512vl() && cpuinfo_has_x86_avx512bw() &&
			cpuinfo_has_x86_avx512dq() && cpuinfo_has_x86_avx512cd() && cpuinfo_has_x86_avx512vbmi() &&
			cpuinfo_has_x86_avx512vbmi2() && cpuinfo_has_x86_avx512vnni() && cpuinfo_has_x86_avx512bitalg() &&
			cpuinfo_has_x86_avx512vpopcntdq() && cpuinfo_has_x86_vpclmulqdq() && cpuinfo_has_x86_gfni()))
		return ProcessorFeatures::VectorISA::AVX2;
	return ProcessorFeatures::VectorISA::AVX512;
}

#endif

#if defined(_M_X86) && defined(__linux__)
// Intel parts (Skylake through Tiger Lake) with the Gather Data Sampling microcode mitigation run
// VPGATHERDD several times slower than scalar loads. Needs proper testing on other CPUs.
static bool hasGatherDataSamplingMitigation()
{
	FILE* fp = fopen("/sys/devices/system/cpu/vulnerabilities/gather_data_sampling", "r");
	if (!fp)
		return false;
	char buf[32] = {};
	const size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
	fclose(fp);
	return n >= 10 && strncmp(buf, "Mitigation", 10) == 0;
}
#endif

static ProcessorFeatures getProcessorFeatures()
{
	cpuinfo_initialize();

	ProcessorFeatures features = {};
#if defined(_M_X86)
	const char* disable_avx512 = std::getenv("PCSX2_NO_AVX512");
	features.disableAVX512 = disable_avx512 && std::strcmp(disable_avx512, "1") == 0;
	if (features.disableAVX512)
		std::fprintf(stderr, "PCSX2_NO_AVX512=1: runtime AVX-512 paths disabled\n");
	const char* vl_only = std::getenv("PCSX2_AVX512_VL_ONLY");
	features.disableAVX512Zmm = vl_only && std::strcmp(vl_only, "1") == 0;
	if (features.disableAVX512Zmm && !features.disableAVX512)
		std::fprintf(stderr, "PCSX2_AVX512_VL_ONLY=1: 512-bit emulator paths disabled\n");
	// Compiled GS AVX-512 variants contain explicit ZMM operations. Use their AVX2 variants.
	features.vectorISA = getCurrentISA(features.disableAVX512 || features.disableAVX512Zmm);
	features.hasFMA = cpuinfo_has_x86_fma3();
	features.hasBMI2 = cpuinfo_has_x86_bmi() && cpuinfo_has_x86_bmi2();
	features.hasFastPext = features.hasBMI2;
	if (features.hasFastPext && cpuinfo_get_uarchs_count() > 0)
	{
		const enum cpuinfo_uarch uarch = cpuinfo_get_uarch(0)->uarch;
		// PEXT is slowly microcoded on Zen and Zen 2
		features.hasFastPext = uarch != cpuinfo_uarch_zen && uarch != cpuinfo_uarch_zen2;
	}
	if (const char* over = getenv("OVERRIDE_FMA"))
	{
		features.hasFMA = over[0] == 'Y' || over[0] == 'y' || over[0] == '1';
		fprintf(stderr, "Processor FMA override: %s\n", features.hasFMA ? "Supported" : "Unsupported");
	}
	if (const char* over = getenv("OVERRIDE_BMI2"))
	{
		features.hasBMI2 = over[0] == 'Y' || over[0] == 'y' || over[0] == '1';
		fprintf(stderr, "Processor BMI2 override: %s\n", features.hasBMI2 ? "Supported" : "Unsupported");
	}
	features.hasSlowGather = false;
	if (const char* over = getenv("OVERRIDE_SLOW_GATHER")) // Easy override for comparing on vs off
	{
		features.hasSlowGather = over[0] == 'Y' || over[0] == 'y' || over[0] == '1';
		fprintf(stderr, "Processor gather override: %s\n", features.hasSlowGather ? "Slow" : "Fast");
	}
	else if (features.vectorISA >= ProcessorFeatures::VectorISA::AVX2)
	{
		if (cpuinfo_get_cores_count() > 0 && cpuinfo_get_core(0)->vendor == cpuinfo_vendor_intel)
		{
			// Slow on Haswell
			features.hasSlowGather = (cpuinfo_get_uarchs_count() == 0 || cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_haswell);
#ifdef __linux__
			if (!features.hasSlowGather)
				features.hasSlowGather = hasGatherDataSamplingMitigation();
#endif
		}
		else
		{
			// Currently no Zen CPUs with fast VPGATHERDD
			// Check https://uops.info/table.html as new CPUs come out for one that doesn't split it into like 40 µops
			// Doing it manually is about 28 µops (8x xmm -> gpr, 6x extr, 8x load, 6x insr)
			features.hasSlowGather = true;
		}
	}
#endif
	return features;
}

const ProcessorFeatures g_cpu = getProcessorFeatures();

// Keep init order by defining these here

#include "GSXXH.h"

u64 (&MultiISAFunctions::GSXXH3_64_Long)(const void* data, size_t len) = MULTI_ISA_SELECT(GSXXH3_64_Long);
u32 (&MultiISAFunctions::GSXXH3_64_Update)(void* state, const void* data, size_t len) = MULTI_ISA_SELECT(GSXXH3_64_Update);
u64 (&MultiISAFunctions::GSXXH3_64_Digest)(void* state) = MULTI_ISA_SELECT(GSXXH3_64_Digest);
