# The port: boot code, HLE replacements for SDK functions, and the hosts.
#
# PC (debug harness):
#   cmake -S src/port -B build/port-pc -G Ninja -DREC_OPT=-O1 && ninja -C build/port-pc
#   build/port-pc/rre_pc --trace-new
cmake_minimum_required(VERSION 3.16)
project(rre_port C)

set(RRE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# The recompiled game library. On PC, trace function entries for debugging.
# PC profiling build (call-chain sampler, pc/prof_pc.c), in its own build directory:
#   cmake -S src/port -B build/port-pc-prof -G Ninja -DREC_OPT=-O2 -DRRE_PC_PROFILE=ON
option(RRE_PC_PROFILE "PC: build the game with the profiler's call-chain support instead of tracing" OFF)
if(NOT VITA AND RRE_PC_PROFILE)
  set(REC_TRACE OFF CACHE BOOL "" FORCE)
  set(REC_PROFILE ON CACHE BOOL "" FORCE)
  set(REC_PROFILE_CHAIN ON CACHE BOOL "" FORCE)
  set(REC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
elseif(NOT VITA)
  set(REC_TRACE ON CACHE BOOL "" FORCE)
  set(REC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
else()
  # on-device sampling profiler (vita/prof_vita.c); -DREC_PROFILE=OFF for release builds
  set(REC_PROFILE ON CACHE BOOL "")
  # Multiply-adds stay exact (REC_FAST_MADD off, ppc_runtime.h): the attract demos
  # replay recorded driving, and float multiply-adds' last-bit differences in the
  # physics sent the cars off the road.
endif()
add_subdirectory("${RRE_ROOT}/tools/recomp" recomp)

find_package(Threads REQUIRED)
set(GX_SOURCES gx/gx_fifo.c gx/gx_xform.c gx/gx_jobs.c gx/gx_texture.c gx/gx_raster.c)
add_library(rre_port STATIC boot.c hle_util.c hle_os.c hle_hw.c hle_mmio.c hle_gx.c hle_ar.c hle_audio.c hle_math.c hle_pad.c
            hle_movie.c hle_mpeg.c hle_race.c hle_sched.c hle_card.c disc.c dvd.c selftest.c
            ${GX_SOURCES} gx/gx_gl.c)
# Native movie decoder routines: optimised, and NEON on the Vita (paired singles as float32x2)
if(VITA)
  set_source_files_properties(hle_movie.c hle_mpeg.c hle_math.c PROPERTIES COMPILE_OPTIONS "-O3;-mcpu=cortex-a9;-mfpu=neon;-mfloat-abi=hard")
else()
  set_source_files_properties(hle_movie.c hle_mpeg.c hle_math.c PROPERTIES COMPILE_OPTIONS "-O2")
endif()
if(VITA)
  # OpenGL through vitaGL (GXM underneath)
  target_sources(rre_port PRIVATE vita/input_vita.c)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2)
  pkg_check_modules(GLEW REQUIRED IMPORTED_TARGET glew)
  target_link_libraries(rre_port PUBLIC PkgConfig::GLEW)
endif()
target_link_libraries(rre_port PUBLIC rre_game m Threads::Threads)
# The port's own code: -O1 on the PC (debugging); -O2 on the Vita, where it is the
# audio mixer, the GL draw path, the scheduler and the hardware glue the game calls
# all the time. RRE_PORT_OPT overrides (a PC build with the Vita's: -DRRE_PORT_OPT=-O2).
if(VITA)
  set(RRE_PORT_OPT "-O2" CACHE STRING "Optimisation flags for the port's code")
else()
  set(RRE_PORT_OPT "-O1" CACHE STRING "Optimisation flags for the port's code")
endif()
target_compile_options(rre_port PRIVATE -std=gnu11 ${RRE_PORT_OPT} -fno-strict-aliasing -g -Wall)
# The software renderer is the hot path: always optimise it.
set_source_files_properties(${GX_SOURCES} PROPERTIES COMPILE_OPTIONS "-O3")
# the vertex transform: sqrtf as one instruction (same result, no errno)
set_source_files_properties(gx/gx_xform.c gx/gx_jobs.c PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno")
# The audio mixer: its bus loops vectorise (NEON on the Vita)
if(VITA)
  set_source_files_properties(hle_audio.c PROPERTIES COMPILE_OPTIONS "-O3;-mcpu=cortex-a9;-mfpu=neon;-mfloat-abi=hard")
elseif(RRE_PORT_OPT STREQUAL "-O2")
  set_source_files_properties(hle_audio.c PROPERTIES COMPILE_OPTIONS "-O3")
endif()

if(VITA)
  # The Vita app: build/port-vita/rre-vita.vpk (title ID RREV00001)
  include("$ENV{VITASDK}/share/vita.cmake" REQUIRED)
  set(VITA_APP_NAME "R: Racing Evolution")
  set(VITA_TITLEID "RREV00001")
  set(VITA_VERSION "00.10")
  # extended memory mode: the recompiled game, its 48 MB of guest memory and vitaGL's pools
  set(VITA_MKSFOEX_FLAGS "${VITA_MKSFOEX_FLAGS} -d ATTRIBUTE2=12")
  add_executable(rre_vita vita/main_vita.c vita/gl_vita.c vita/audio_vita.c vita/resample.c vita/prof_vita.c
                 vita/chip_vita.c vita/draw_vita.c)
  target_compile_options(rre_vita PRIVATE -std=gnu11 -O2 -g -Wall)
  target_link_libraries(rre_vita PRIVATE -Wl,--whole-archive rre_port -Wl,--no-whole-archive rre_game
                        vitaGL vitashark SceShaccCgExt mathneon taihen_stub SceShaccCg_stub SceKernelDmacMgr_stub
                        SceGxm_stub SceDisplay_stub SceAppMgr_stub SceCommonDialog_stub SceCtrl_stub SceAudio_stub
                        ScePower_stub SceRtc_stub SceAppUtil_stub SceSysmodule_stub SceIofilemgr_stub pthread stdc++ m c)
  target_link_options(rre_vita PRIVATE -Wl,-T,${CMAKE_CURRENT_SOURCE_DIR}/vita/gap.ld)
  # vitaGL's calls to the graphics chip are timed (vita/chip_vita.c)
  target_link_options(rre_vita PRIVATE -Wl,--wrap=sceGxmBeginScene,--wrap=sceGxmEndScene,--wrap=sceGxmDraw
                      -Wl,--wrap=sceGxmDisplayQueueAddEntry,--wrap=sceGxmFinish)
  # and what its draws set is seen (vita/draw_vita.c)
  target_link_options(rre_vita PRIVATE -Wl,--wrap=sceGxmSetVertexProgram,--wrap=sceGxmSetFragmentProgram
                      -Wl,--wrap=sceGxmSetVertexDefaultUniformBuffer,--wrap=sceGxmSetFragmentDefaultUniformBuffer
                      -Wl,--wrap=sceGxmSetVertexStream,--wrap=sceGxmSetFragmentTexture)
  set_property(TARGET rre_vita APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/vita/gap.ld)
  # The functions races run, side by side at the start of the code (fewer
  # instruction cache and TLB misses): each in a section of its own, and the list
  # in config/GRJEAF/race_order.txt (hot_order.py) made into the linker's order
  target_compile_options(rre_game PRIVATE -ffunction-sections)
  target_compile_options(rre_port PRIVATE -ffunction-sections)
  set(RACE_ORDER ${RRE_ROOT}/config/GRJEAF/race_order.txt)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${RACE_ORDER})
  file(STRINGS ${RACE_ORDER} RACE_FUNCS REGEX "^[0-9A-F]+$")
  list(TRANSFORM RACE_FUNCS REPLACE "(.+)" "    *(.text.f_\\1)\n")
  string(JOIN "" RACE_FUNCS ${RACE_FUNCS})
  file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/race_order.ld CONTENT ".text : {\n${RACE_FUNCS}}\n")
  target_link_options(rre_vita PRIVATE -Wl,--section-ordering-file=${CMAKE_CURRENT_BINARY_DIR}/race_order.ld)
  set_property(TARGET rre_vita APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/race_order.ld)
  vita_create_self(eboot.bin rre_vita UNSAFE)
  # The artwork in art/out/ (git-ignored: the user's own images) when it is there:
  # the bubble icon, the LiveArea background and start image (8-bit PNGs) and the
  # picture shown while the game starts (boot.rgba, 960x544 RGBA, top row first)
  set(ART ${CMAKE_CURRENT_SOURCE_DIR}/../../art/out)
  set(VPK_FILES FILE ${CMAKE_CURRENT_SOURCE_DIR}/vita/sce_sys/icon0.png sce_sys/icon0.png)
  if(EXISTS ${ART}/icon0.png AND EXISTS ${ART}/bg.png AND EXISTS ${ART}/startup.png AND EXISTS ${ART}/boot.rgba)
    message(STATUS "Vita artwork: ${ART}")
    set(VPK_FILES
      FILE ${ART}/icon0.png sce_sys/icon0.png
      FILE ${ART}/bg.png sce_sys/livearea/contents/bg.png
      FILE ${ART}/startup.png sce_sys/livearea/contents/startup.png
      FILE ${CMAKE_CURRENT_SOURCE_DIR}/vita/sce_sys/livearea/contents/template.xml
           sce_sys/livearea/contents/template.xml
      FILE ${ART}/boot.rgba boot.rgba)
  endif()
  vita_create_vpk(rre-vita.vpk ${VITA_TITLEID} eboot.bin
    VERSION ${VITA_VERSION}
    NAME ${VITA_APP_NAME}
    ${VPK_FILES}
  )
else()
  add_executable(rre_pc pc/main_pc.c pc/input_pc.c pc/png_write.c pc/gl_pc.c pc/prof_pc.c pc/shader_cache_test.c)
  target_compile_options(rre_pc PRIVATE -std=gnu11 -O1 -g -Wall)
  # HLE functions must override the weak translated ones: link the port objects whole.
  target_link_libraries(rre_pc PRIVATE -Wl,--whole-archive rre_port -Wl,--no-whole-archive rre_game m Threads::Threads
                        PkgConfig::SDL2 PkgConfig::GLEW)
  # The Vita's 32 -> 48 kHz output resampler is plain C: its response, checked here
  #   build/port-pc/rre_resample_test   (exit status 1 if out of bounds)
  add_executable(rre_resample_test vita/resample_test.c vita/resample.c)
  target_compile_options(rre_resample_test PRIVATE -std=gnu11 -O2 -Wall)
  target_link_libraries(rre_resample_test PRIVATE m)
endif()
