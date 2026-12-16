add_pcsx2_test(core_test
	agent_console_tests.cpp
	iop_dma_tests.cpp
	ee_config_tests.cpp
	gif_packed_tests.cpp
	ee_constant_division_tests.cpp
	vif_unpack_tests.cpp
	gs_texture_interpolation_tests.cpp
	gs_vertex_conversion_tests.cpp
	ee_xmm_allocator_tests.cpp
	ee_physical_memory_tests.cpp
	ee_synthetic_mmu_tests.cpp
	ee_tlb_tests.cpp
	ee_wait_loop_tests.cpp
	patch_tests.cpp
	softfloat_tests.cpp
	cdvd_precache_tests.cpp
	MockMemoryInterface.h
	StubHost.cpp
)

set(multi_isa_sources
	GS/swizzle_test_main.cpp
)

target_link_libraries(core_test PUBLIC
	PCSX2_FLAGS
	PCSX2
	common
)

if(DISABLE_ADVANCE_SIMD AND ARCH_X86)
	if(WIN32)
		set(compile_options_avx512 /arch:AVX512)
		if(USE_CLANG_CL)
			list(APPEND compile_options_avx512 -mavx512vbmi -mavx512vbmi2 -mavx512vnni -mavx512bitalg
				-mavx512vpopcntdq -mvpclmulqdq -mgfni)
		endif()
		set(compile_options_avx2 /arch:AVX2)
		set(compile_options_avx  /arch:AVX)
	elseif(USE_GCC)
		# GCC can't inline into multi-isa functions if we use march and mtune, but can if we use feature flags
		set(compile_options_avx512 -msse4.1 -mavx -mavx2 -mbmi -mbmi2 -mfma -mavx512f -mavx512vl -mavx512bw
			-mavx512dq -mavx512cd -mavx512vbmi -mavx512vbmi2 -mavx512vnni -mavx512bitalg -mavx512vpopcntdq
			-mvpclmulqdq -mgfni)
		set(compile_options_avx2 -msse4.1 -mavx -mavx2 -mbmi -mbmi2 -mfma)
		set(compile_options_avx  -msse4.1 -mavx)
		set(compile_options_sse4 -msse4.1)
	else()
		set(compile_options_avx512 -march=icelake-client -mtune=icelake-client)
		set(compile_options_avx2 -march=haswell -mtune=haswell)
		set(compile_options_avx  -march=sandybridge -mtune=sandybridge)
		set(compile_options_sse4 -msse4.1 -mtune=nehalem)
	endif()

	# This breaks when running on Apple Silicon, because even though we skip the test itself, the
	# gtest constructor still generates AVX code, and that's a global object which gets constructed
	# at binary load time. So, for now, only compile SSE4 if running on ARM64.
	if (NOT APPLE OR "${CMAKE_HOST_SYSTEM_PROCESSOR}" STREQUAL "x86_64")
		# No avx512 here: its gtest registrations are global constructors compiled for Ice Lake,
		# so the binary would die at load on other CPUs. The native build on an Ice Lake host
		# covers the AVX-512 paths.
		set(isa_list "sse4" "avx" "avx2")
	else()
		set(isa_list "sse4")
	endif()

	# ODR violation time!
	# Everything would be fine if we only defined things in cpp files, but C++ tends to like inline functions (STL anyone?)
	# Each ISA will bring with it its own copies of these inline header functions, and the linker gets to choose whichever one it wants!  Not fun if the linker chooses the avx2 version and uses it with everything
	# Thankfully, most linkers don't choose at random.  When presented with a bunch of .o files, most linkers seem to choose the first implementation they see, so make sure you order these from oldest to newest
	# Note: ld64 (macOS's linker) does not act the same way when presented with .a files, unless linked with `-force_load` (cmake WHOLE_ARCHIVE).
	set(is_first_isa "1")
	foreach(isa IN LISTS isa_list)
		add_library(core_test_${isa} STATIC ${multi_isa_sources})
		target_link_libraries(core_test_${isa} PRIVATE PCSX2_FLAGS gtest)
		target_compile_definitions(core_test_${isa} PRIVATE MULTI_ISA_UNSHARED_COMPILATION=isa_${isa} MULTI_ISA_IS_FIRST=${is_first_isa} ${pcsx2_defs_${isa}})
		target_compile_options(core_test_${isa} PRIVATE ${compile_options_${isa}})
		if (${CMAKE_VERSION} VERSION_GREATER_EQUAL 3.24)
			target_link_libraries(core_test PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,core_test_${isa}>)
		elseif(APPLE)
			message(FATAL_ERROR "MacOS builds with DISABLE_ADVANCE_SIMD=ON require CMake 3.24")
		else()
			target_link_libraries(core_test PRIVATE core_test_${isa})
		endif()
		set(is_first_isa "0")
	endforeach()
else()
	target_sources(core_test PRIVATE ${multi_isa_sources})
endif()

if(WIN32 AND TARGET SDL3::SDL3)
	# Copy SDL3 DLL to binary directory.
	if(CMAKE_BUILD_TYPE STREQUAL "Debug")
		get_property(SDL3_DLL_PATH TARGET SDL3::SDL3 PROPERTY IMPORTED_LOCATION_DEBUG)
	else()
		get_property(SDL3_DLL_PATH TARGET SDL3::SDL3 PROPERTY IMPORTED_LOCATION_RELEASE)
	endif()
	if(SDL3_DLL_PATH)
		add_custom_command(TARGET core_test POST_BUILD
			COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:core_test>"
			COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${SDL3_DLL_PATH}" "$<TARGET_FILE_DIR:core_test>")
	endif()
endif()
