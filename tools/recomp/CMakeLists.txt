# Builds the recompiled game (output of `ppc2c.py --full`) as a static library.
#
# Vita:  cmake -S tools/recomp -B build/recomp/cmake-vita -G Ninja \
#          -DCMAKE_TOOLCHAIN_FILE=$VITASDK/share/vita.toolchain.cmake
# Host:  cmake -S tools/recomp -B build/recomp/cmake-host -G Ninja
#        (host builds also get the differential tests: rec_test_libc, rec_test_ps)
#
# tools/recomp/build_full.sh does all of this.
cmake_minimum_required(VERSION 3.16)
project(rre_recomp C)

set(REC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../build/recomp/full" CACHE PATH
    "Directory with ppc2c --full output")
set(REC_OPT "-O2" CACHE STRING "Optimisation flags for generated code")
option(REC_TRACE "Call rec_trace_enter() on every function entry (host debugging)" OFF)
option(REC_BUILD_TESTS "Build the differential tests (host only)" ON)

if(NOT EXISTS "${REC_DIR}/sources.txt")
  message(FATAL_ERROR "No generated code in ${REC_DIR}. Run: python3 tools/recomp/ppc2c.py --full ${REC_DIR}")
endif()
file(STRINGS "${REC_DIR}/sources.txt" REC_FILES)
list(TRANSFORM REC_FILES PREPEND "${REC_DIR}/")

add_library(rre_game STATIC ${REC_FILES} runtime/ppc_runtime.c)
target_include_directories(rre_game PUBLIC runtime "${REC_DIR}")
# -fno-math-errno: sqrt (frsqrte, fsqrt) as the one instruction, without the errno
# check and library call around it; the same results (the game never reads errno)
target_compile_options(rre_game PRIVATE
  ${REC_OPT} -std=gnu11 -fno-strict-aliasing -fno-math-errno
  -Wall -Wno-unused-label -Wno-unused-variable -Wno-unused-but-set-variable)

option(REC_PROFILE "Record the last entered function for a sampling profiler (device builds)" OFF)
option(REC_PROFILE_CHAIN "With REC_PROFILE: also keep the call chain, for inclusive time (slower)" OFF)
option(REC_FAST_MADD "Single-precision multiply-adds in float (faster on ARM; last-bit differences)" OFF)
if(REC_FAST_MADD)
  target_compile_definitions(rre_game PRIVATE REC_FAST_MADD)
endif()
if(REC_TRACE)
  target_compile_definitions(rre_game PUBLIC REC_TRACE)
elseif(REC_PROFILE)
  target_compile_definitions(rre_game PUBLIC REC_PROFILE)
  if(REC_PROFILE_CHAIN)
    target_compile_definitions(rre_game PUBLIC REC_PROFILE_CHAIN)
  endif()
endif()

if(VITA)
  target_compile_options(rre_game PRIVATE -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard)
elseif(REC_BUILD_TESTS AND NOT REC_TRACE)
  enable_testing()
  foreach(t libc ps)
    add_executable(rec_test_${t} test/test_${t}.c)
    target_include_directories(rec_test_${t} PRIVATE test)
    target_link_libraries(rec_test_${t} PRIVATE rre_game m)
    add_test(NAME ${t} COMMAND rec_test_${t} "${CMAKE_CURRENT_SOURCE_DIR}/../../extracted/GC/sys/main.dol")
  endforeach()
endif()
