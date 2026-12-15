cmake_minimum_required(VERSION 3.16)
project(axdiffusion CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fopenmp-simd")
# Keep build-machine paths out of the binaries (assert messages in third_party headers carry __FILE__).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=)
endif()

# AXCL runtime shipped with the board SDK. Override with -DAXCL_ROOT=/path/to/axcl
set(AXCL_ROOT "/usr/local/axhelix" CACHE PATH "AXCL SDK root (contains include/ and lib/)")
# Where libaxcl_rt.so lives on the board at run time (differs from AXCL_ROOT when cross-compiling).
set(AXCL_RUNTIME_DIR "/usr/local/axhelix/lib" CACHE PATH "Directory of the AXCL libraries on the target")

# The built-in web page is web/index.html, compiled in as a string. A running server can also read the page from
# a directory (--web-dir), so the page can be edited without rebuilding.
file(READ ${CMAKE_SOURCE_DIR}/web/index.html AXD_WEB_HTML)
configure_file(src/server/web_ui.hpp.in ${CMAKE_BINARY_DIR}/gen/web_ui.hpp @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/web/index.html)

# libaxcl_rt.so is itself C++ and uses the system libstdc++.so. Linking a second, static copy into the program makes
# the two share template code and allocations across copies, so the shared runtime is the default.
option(AXD_STATIC_LIBSTDCXX "Link libstdc++/libgcc statically (not recommended)" OFF)
# Backend of the NPU wrapper: "axcl" (AXCL host runtime, the default) or "native" (ax_engine on the chip itself).
set(AXD_BACKEND "axcl" CACHE STRING "NPU backend: axcl or native")
set(AX_SDK_ROOT "" CACHE PATH "Board SDK root for the native backend (contains include/ax_engine_api.h and lib/)")
option(AXD_BUILD_TESTS "Build host-only unit tests (no AXCL SDK required)" OFF)
# A native x86 build has no compatible AXCL runtime to link, so the app targets
# are cross-compiled for the board.  Keep them out of the host-test configuration
# unless explicitly requested; tests never link axdcore.
set(AXD_BUILD_APPS_DEFAULT ON)
if(AXD_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
  set(AXD_BUILD_APPS_DEFAULT OFF)
endif()
option(AXD_BUILD_APPS "Build axdiffusion-cli and axdiffusion-server" ${AXD_BUILD_APPS_DEFAULT})

file(GLOB AXD_SOURCES CONFIGURE_DEPENDS
  src/runtime/*.cpp
  src/components/*/*.cpp
  src/models/*.cpp
  src/models/*/*.cpp
  src/server/*.cpp)
if(AXD_BACKEND STREQUAL "native")
  list(FILTER AXD_SOURCES EXCLUDE REGEX "runtime/npu\\.cpp$")
else()
  list(FILTER AXD_SOURCES EXCLUDE REGEX "runtime/npu_native\\.cpp$")
endif()
add_library(axdcore STATIC ${AXD_SOURCES} third_party/unicode.cpp third_party/unicode-data.cpp)
target_include_directories(axdcore PUBLIC
  src/runtime
  src/components/tokenizer src/components/text_qwen src/components/dit_h3 src/components/lora src/components/vae_image src/components/vision_qwen
  src/components/video_host src/components/vae_sol src/components/audio_bigvgan src/components/refine_h3
  src/models src/models/minimax_h3_image src/models/minimax_h3_video src/models/qwen_image21
  src/server ${CMAKE_BINARY_DIR}/gen
  third_party)
if(AXD_BACKEND STREQUAL "native")
  target_include_directories(axdcore PUBLIC ${AX_SDK_ROOT}/include)
  target_link_directories(axdcore PUBLIC ${AX_SDK_ROOT}/lib)
  target_link_libraries(axdcore PUBLIC ax_engine ax_sys pthread ${CMAKE_DL_LIBS})
  set(AXD_RUNTIME_LIB_DIR "/opt/lib")
  set(AXD_LINK_LIB_DIR "${AX_SDK_ROOT}/lib")
else()
  target_include_directories(axdcore PUBLIC ${AXCL_ROOT}/include)
  target_link_directories(axdcore PUBLIC ${AXCL_ROOT}/lib)
  target_link_libraries(axdcore PUBLIC axcl_rt pthread ${CMAKE_DL_LIBS})
  set(AXD_RUNTIME_LIB_DIR "${AXCL_RUNTIME_DIR}")
  set(AXD_LINK_LIB_DIR "${AXCL_ROOT}/lib")
endif()
if(CMAKE_CROSSCOMPILING)
  # The SDK libraries depend on other board libraries that only need to resolve on the board.
  target_link_options(axdcore PUBLIC -Wl,-rpath-link,${AXD_LINK_LIB_DIR} -Wl,--allow-shlib-undefined)
endif()

if(AXD_BUILD_APPS)
  foreach(tool axdiffusion-cli axdiffusion-server)
    string(REPLACE "-" "_" src ${tool})
    add_executable(${tool} tools/${src}.cpp)
    target_link_libraries(${tool} axdcore)
    if(AXD_STATIC_LIBSTDCXX)
      target_link_libraries(${tool} -static-libstdc++ -static-libgcc)
    endif()
    if(CMAKE_CROSSCOMPILING)
      set_target_properties(${tool} PROPERTIES SKIP_BUILD_RPATH ON LINK_FLAGS "-Wl,-rpath,${AXD_RUNTIME_LIB_DIR}")
    else()
      set_target_properties(${tool} PROPERTIES BUILD_RPATH "${AXD_LINK_LIB_DIR}" INSTALL_RPATH "${AXD_LINK_LIB_DIR}")
    endif()
  endforeach()
  install(TARGETS axdiffusion-cli axdiffusion-server RUNTIME DESTINATION bin)
endif()

if(AXD_BUILD_TESTS)
  enable_testing()
  add_executable(axd_host_tests
    tests/test_video_host.cpp
    src/runtime/common.cpp
    src/runtime/image_io.cpp
    src/runtime/model_dir.cpp
    src/runtime/random.cpp
    src/runtime/safetensors.cpp
    src/components/tokenizer/tokenizer.cpp
    src/models/minimax_h3_image/edit_host.cpp
    third_party/unicode.cpp
    third_party/unicode-data.cpp
    src/components/video_host/video_host.cpp)
  target_include_directories(axd_host_tests PRIVATE
    src/runtime src/components/video_host src/components/tokenizer src/models/minimax_h3_image third_party)
  target_compile_definitions(axd_host_tests PRIVATE
    AXD_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data/video_host_ref.json"
    AXD_REF2VA_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data/ref2va")
  add_test(NAME host_math COMMAND axd_host_tests)

  add_executable(qi21_host_tests
    tests/test_qi21_host.cpp
    src/runtime/common.cpp
    src/runtime/image_io.cpp
    src/runtime/random.cpp
    src/components/tokenizer/tokenizer.cpp
    src/models/qwen_image21/qi21_host.cpp
    third_party/unicode.cpp
    third_party/unicode-data.cpp)
  target_include_directories(qi21_host_tests PRIVATE
    src/runtime src/components/tokenizer src/models/qwen_image21 third_party)
  target_link_libraries(qi21_host_tests PRIVATE pthread)
  add_test(NAME qi21_host_math COMMAND qi21_host_tests)

  # Low-memory runtime pieces (arena, layer streaming) against a host stand-in for the NPU wrapper.
  add_executable(lowmem_tests
    tests/test_lowmem.cpp
    tests/fake_npu.cpp
    src/runtime/common.cpp
    src/runtime/arena.cpp
    src/runtime/direct_io.cpp
    src/runtime/layer_stream.cpp)
  target_include_directories(lowmem_tests PRIVATE src/runtime)
  target_link_libraries(lowmem_tests PRIVATE pthread)
  add_test(NAME lowmem COMMAND lowmem_tests)
endif()
