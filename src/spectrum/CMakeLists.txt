set(source_files
    helper/adhoc-aloha-noack-ideal-phy-helper.cc
    helper/spectrum-analyzer-helper.cc
    helper/spectrum-helper.cc
    helper/tv-spectrum-transmitter-helper.cc
    helper/waveform-generator-helper.cc
    model/aloha-noack-mac-header.cc
    model/aloha-noack-net-device.cc
    model/constant-spectrum-propagation-loss.cc
    model/friis-spectrum-propagation-loss.cc
    model/half-duplex-ideal-phy-signal-parameters.cc
    model/half-duplex-ideal-phy.cc
    model/hexagonal-wraparound-model.cc
    model/ism-spectrum-value-helper.cc
    model/matrix-based-channel-model.cc
    model/microwave-oven-spectrum-value-helper.cc
    model/multi-model-spectrum-channel.cc
    model/non-communicating-net-device.cc
    model/phased-array-spectrum-propagation-loss-model.cc
    model/single-model-spectrum-channel.cc
    model/spectrum-analyzer.cc
    model/spectrum-channel.cc
    model/spectrum-converter.cc
    model/spectrum-error-model.cc
    model/spectrum-interference.cc
    model/spectrum-model-300kHz-300GHz-log.cc
    model/spectrum-model-ism2400MHz-res1MHz.cc
    model/spectrum-model.cc
    model/spectrum-phy.cc
    model/spectrum-propagation-loss-model.cc
    model/spectrum-signal-parameters.cc
    model/spectrum-transmit-filter.cc
    model/spectrum-value.cc
    model/three-gpp-channel-model.cc
    model/three-gpp-spectrum-propagation-loss-model.cc
    model/trace-fading-loss-model.cc
    model/tv-spectrum-transmitter.cc
    model/two-ray-spectrum-propagation-loss-model.cc
    model/waveform-generator.cc
    model/wraparound-model.cc
)

set(header_files
    helper/adhoc-aloha-noack-ideal-phy-helper.h
    helper/spectrum-analyzer-helper.h
    helper/spectrum-helper.h
    helper/tv-spectrum-transmitter-helper.h
    helper/waveform-generator-helper.h
    model/aloha-noack-mac-header.h
    model/aloha-noack-net-device.h
    model/constant-spectrum-propagation-loss.h
    model/friis-spectrum-propagation-loss.h
    model/half-duplex-ideal-phy-signal-parameters.h
    model/half-duplex-ideal-phy.h
    model/hexagonal-wraparound-model.h
    model/ism-spectrum-value-helper.h
    model/matrix-based-channel-model.h
    model/microwave-oven-spectrum-value-helper.h
    model/multi-model-spectrum-channel.h
    model/non-communicating-net-device.h
    model/phased-array-spectrum-propagation-loss-model.h
    model/single-model-spectrum-channel.h
    model/spectrum-analyzer.h
    model/spectrum-channel.h
    model/spectrum-converter.h
    model/spectrum-error-model.h
    model/spectrum-interference.h
    model/spectrum-model-300kHz-300GHz-log.h
    model/spectrum-model-ism2400MHz-res1MHz.h
    model/spectrum-model.h
    model/spectrum-phy.h
    model/spectrum-propagation-loss-model.h
    model/spectrum-signal-parameters.h
    model/spectrum-transmit-filter.h
    model/spectrum-value.h
    model/three-gpp-channel-model.h
    model/three-gpp-spectrum-propagation-loss-model.h
    model/trace-fading-loss-model.h
    model/tv-spectrum-transmitter.h
    model/two-ray-spectrum-propagation-loss-model.h
    model/waveform-generator.h
    model/wraparound-model.h
    utils/spectrum-test.h
)

check_deps(
  sionna_deps
  PYTHON_PACKAGES
  cppyy # enables python bindings/dependencies search in venv
  sionna.rt # main sionna package
  pybind11 # required to call sionna from c++
)
set(sionna_test_sources)
if(NOT
   ("${sionna_deps}"
    STREQUAL
    "")
   OR WIN32
)
  message(STATUS "Sionna supports requires extra dependencies: ${sionna_deps}")
else()
  set(sionna_deps
      ${sionna_deps}
      CACHE STRING
            ""
            FORCE
  )
  set(PYBIND11_FINDPYTHON
      ON
  )
  disable_cmake_warnings()
  find_package(
    pybind11
    REQUIRED
  )
  enable_cmake_warnings()
  link_libraries(
    pybind11::headers
    pybind11::embed
    ${CMAKE_DL_LIBS}
  )
  message(
    STATUS "Sionna-RT support enabled: all required dependencies were found."
  )
  find_program(
    NVCC_EXECUTABLE
    nvcc
  )
  if(NOT
     NVCC_EXECUTABLE
  )
    message(
      STATUS
        "Sionna-RT: CUDA toolkit (nvcc) not found. "
        "Dr.Jit will fall back to the CPU/LLVM backend at runtime, "
        "which may result in significantly longer simulation times. "
        "Install the CUDA toolkit and a compatible GPU driver to enable GPU acceleration."
    )
  endif()
  list(
    APPEND
    source_files
    model/sionna-rt-channel-model.cc
    model/sionna-rt-spectrum-propagation-loss-model.cc
  )
  list(
    APPEND
    header_files
    model/sionna-rt-channel-model.h
    model/sionna-rt-spectrum-propagation-loss-model.h
  )
  add_compile_definitions(SIONNA_RT=1)
  set(sionna_test_sources
      test/sionna-channel-model-test.cc
  )

endif()


# ── 3GPP TR 38.901 GPU back-ends ────────────────────────────────────────────
# The channel model can generate and evaluate the channel on a GPU. Two
# back-ends implement the same data plane (model/sls-chan-data-plane.h):
#
#   WebGPU  portable, runs on Apple/AMD/Intel/NVIDIA GPUs and, through a
#           software Vulkan implementation, on the CPU. This is the
#           preferred back-end.
#   CUDA    NVIDIA's cu3gppchan generator, on NVIDIA hardware only, as the
#           generation stage in front of the WebGPU data plane (it needs
#           NS3_WEBGPU too).
#
# Both are OFF by default: a stock ns-3 build neither fetches nor links any
# GPU dependency, and the channel model behaves exactly as before.
option(NS3_WEBGPU
       "Fetch WebGPU (Dawn) and build the GPU back-end of the 3GPP channel model"
       OFF
)
option(NS3_CU3GPPCHAN
       "Also build NVIDIA's cu3gppchan CUDA back-end, when a CUDA runtime and the library are present"
       OFF
)

option(NS3_3GPP_CALIBRATION_TRACE
       "Compile the 3GPP channel model's per-link parameter and channel-matrix traces, used to calibrate the CPU and GPU generators against each other"
       OFF
)

set(NS3_3GPP_GPU_ACTIVE FALSE)
set(NS3_3GPP_CUDA_ACTIVE FALSE)

if(NS3_WEBGPU)
  # The WebGPU implementation is fetched at configure time; nothing is
  # vendored in the tree. Dawn (Chrome's implementation) is the default
  # because it ships a current C++ wrapper; WEBGPU_BACKEND=WGPU selects
  # gfx-rs/wgpu-native instead, in which case WGPU_VERSION must stay on a
  # release whose C API matches the bundled wrapper.
  include(FetchContent)
  set(WEBGPU_LINK_TYPE SHARED)
  set(WEBGPU_BACKEND "DAWN" CACHE STRING "WebGPU implementation (WGPU or DAWN)")
  set(WGPU_VERSION "v24.0.3.1" CACHE STRING "gfx-rs/wgpu-native release tag (WEBGPU_BACKEND=WGPU)")
  set(NS3_WEBGPU_REPOSITORY
      "https://github.com/eliemichel/WebGPU-distribution"
      CACHE STRING "Repository providing the WebGPU distribution"
  )
  set(NS3_WEBGPU_TAG "main" CACHE STRING "Tag of the WebGPU distribution to fetch")
  FetchContent_Declare(webgpu
                       GIT_REPOSITORY ${NS3_WEBGPU_REPOSITORY}
                       GIT_TAG ${NS3_WEBGPU_TAG}
  )
  FetchContent_MakeAvailable(webgpu)

  # WEBGPU_LOCATION differs per backend: for wgpu-native the `webgpu` target
  # is the imported shared library itself, whereas Dawn exposes an INTERFACE
  # target whose runtime library the distribution publishes as
  # WEBGPU_RUNTIME_LIB. Take whichever is set so the copy rules below work
  # for both.
  get_target_property(WEBGPU_INCLUDES webgpu INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(WEBGPU_DEFS webgpu INTERFACE_COMPILE_DEFINITIONS)
  get_target_property(WEBGPU_LOCATION webgpu IMPORTED_LOCATION)
  if(NOT WEBGPU_LOCATION OR WEBGPU_LOCATION STREQUAL "WEBGPU_LOCATION-NOTFOUND")
    set(WEBGPU_LOCATION "${WEBGPU_RUNTIME_LIB}")
  endif()

  set(NS3_3GPP_GPU_ACTIVE TRUE)
  # NOTE: model/three-gpp-channel-model-wgpu.h is deliberately NOT a public header. It is an
  # implementation detail of the back-end; exporting it would put the WebGPU
  # headers on the include path of every consumer of libspectrum.
  list(APPEND source_files model/three-gpp-channel-model-wgpu.cc)
  message(STATUS "3GPP channel GPU back-end: WebGPU (${WEBGPU_BACKEND})")
endif()

if(NS3_CU3GPPCHAN)
  # CUDA replaces the generation stage in front of the WebGPU data plane. It
  # needs a CUDA toolkit and NVIDIA's gpu3GPPChan library; when either is missing the
  # channel model silently stays on the CPU, so enabling this option on a
  # machine without a GPU is harmless.
  # Only the CUDA runtime and NVRTC are needed: the data-plane kernels are
  # compiled at start-up by NVRTC, so the ns-3 build itself needs no nvcc.
  find_package(CUDAToolkit QUIET)
  if(NOT NS3_WEBGPU)
    message(FATAL_ERROR
            "NS3_CU3GPPCHAN currently requires NS3_WEBGPU=ON: the channel model's "
            "device pipeline is shared with the WebGPU back-end. Configure with both."
    )
  endif()
  set(CU3GPPCHAN_ROOT
      ""
      CACHE PATH "Directory of an existing gpu3GPPChan (or cu3gppchan) build; empty fetches it"
  )
  set(CU3GPPCHAN_LIBRARY
      "${CU3GPPCHAN_ROOT}/build/src/libchanModels.so"
      CACHE FILEPATH "The gpu3GPPChan (or cu3gppchan) shared library"
  )
  set(NS3_CU3GPPCHAN_REPOSITORY
      "https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git"
      CACHE STRING "Aerial SDK repository to fetch gpu3GPPChan from when CU3GPPCHAN_ROOT is empty"
  )
  set(NS3_CU3GPPCHAN_TAG "26.2.1" CACHE STRING "Aerial SDK tag to fetch gpu3GPPChan from")
  set(NS3_CU3GPPCHAN_CUDA_ARCHITECTURES
      "native"
      CACHE STRING "CUDA architectures to build the fetched gpu3GPPChan for"
  )
  set(NS3_MATHDX_URL
      "https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda13/nvidia-mathdx-26.03.0-cuda13.tar.gz"
      CACHE STRING "NVIDIA mathdx (cuFFTDx) archive gpu3GPPChan is built with"
  )
  if(NOT CU3GPPCHAN_ROOT AND CUDAToolkit_FOUND)
    # gpu3GPPChan is the generator of NVIDIA's Aerial SDK (Apache-2.0). Only
    # its directory and the one common header directory it uses are checked
    # out, at configure time like WebGPU, and built as a shared library with
    # the TR 38.901 Rel-18 tables the CPU model implements. Nothing is copied
    # into the ns-3 tree.
    find_package(Git REQUIRED)
    set(_g3_deps "${CMAKE_BINARY_DIR}/_deps")
    set(_g3_src "${_g3_deps}/gpu3gppchan-src")
    # ns-3 carries five changes to the generator and a test of them, as one git
    # format-patch series: a per-link site position, so that under wraparound
    # each terminal sees the wrapped copy of a site; per-ray CIR terms shared
    # across the BS antennas, and LSP random fields with the exp(-d/dcor)
    # autocorrelation of eq. 7.4-5 sampled at the terminal position in place of
    # the filtered grids; Procedure A of TR 38.901 Sec. 7.6.3.2 between updates;
    # the regeneration of a link whose LOS override changes; a consistency test
    # of these features; and CIR taps that ns-3 can rotate between two updates,
    # one per cluster or sub-cluster and all at the rate of their cluster.
    set(_g3_patch "${CMAKE_CURRENT_SOURCE_DIR}/model/gpu3gppchan-ns3.patch")
    file(MD5 "${_g3_patch}" _g3_patch_md5)
    set(_g3_stamp "${NS3_CU3GPPCHAN_REPOSITORY}@${NS3_CU3GPPCHAN_TAG}+${_g3_patch_md5}")
    set(_g3_stamp_file "${_g3_src}.stamp")
    set(_g3_have "")
    if(EXISTS "${_g3_stamp_file}")
      file(READ "${_g3_stamp_file}" _g3_have)
    endif()
    if(NOT _g3_have STREQUAL _g3_stamp)
      message(STATUS "Fetching gpu3GPPChan from ${_g3_stamp}")
      file(REMOVE_RECURSE "${_g3_src}" "${_g3_deps}/gpu3gppchan-build")
      execute_process(
        COMMAND ${GIT_EXECUTABLE} clone --depth 1 --branch ${NS3_CU3GPPCHAN_TAG} --filter=blob:none
                --sparse ${NS3_CU3GPPCHAN_REPOSITORY} ${_g3_src} RESULT_VARIABLE _g3_result
      )
      if(_g3_result EQUAL 0)
        execute_process(
          COMMAND ${GIT_EXECUTABLE} -C ${_g3_src} sparse-checkout set testBenches/gpu3GPPChan
                  cuPHY/examples/common RESULT_VARIABLE _g3_result
        )
      endif()
      if(_g3_result EQUAL 0)
        execute_process(
          COMMAND ${GIT_EXECUTABLE} -C ${_g3_src} apply --whitespace=nowarn ${_g3_patch}
          RESULT_VARIABLE _g3_result
        )
      endif()
      if(_g3_result EQUAL 0)
        file(WRITE "${_g3_stamp_file}" "${_g3_stamp}")
      endif()
    endif()

    include(FetchContent)
    FetchContent_Declare(ns3_mathdx URL ${NS3_MATHDX_URL} SOURCE_SUBDIR ns3-no-add-subdirectory)
    FetchContent_MakeAvailable(ns3_mathdx)
    file(GLOB _g3_mathdx_dir "${ns3_mathdx_SOURCE_DIR}/nvidia/mathdx/*/lib/cmake/mathdx")

    set(_g3_lib_dir "${_g3_src}/testBenches/gpu3GPPChan")
    set(_g3_wrap "${_g3_deps}/gpu3gppchan-wrap")
    set(_g3_build "${_g3_deps}/gpu3gppchan-build")
    file(GLOB_RECURSE _g3_built "${_g3_build}/libgpu3gppchan.so")
    if(NOT _g3_built AND EXISTS "${_g3_lib_dir}/src/CMakeLists.txt")
      # The library's CMake expects the SDK's top level; this stands in for it.
      file(WRITE "${_g3_wrap}/CMakeLists.txt"
           "cmake_minimum_required(VERSION 3.24)\n"
           "project(gpu3gppchan_for_ns3 LANGUAGES C CXX CUDA)\n"
           "set(CMAKE_CXX_STANDARD 20)\n"
           "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
           "set(CMAKE_CUDA_STANDARD 17)\n"
           "set(BUILD_SHARED_LIBS ON)\n"
           "set(CUDA_FOUND TRUE)\n"
           "find_package(Threads REQUIRED)\n"
           "find_package(HDF5 REQUIRED COMPONENTS C)\n"
           "find_package(CUDAToolkit REQUIRED)\n"
           "find_package(yaml-cpp REQUIRED)\n"
           "# CUDA 13 keeps libcu++ (cuda/std/...) under include/cccl.\n"
           "foreach(d \${CUDAToolkit_INCLUDE_DIRS})\n"
           "  if(EXISTS \"\${d}/cccl/cuda/std/complex\")\n"
           "    include_directories(\"\${d}/cccl\")\n"
           "  endif()\n"
           "endforeach()\n"
           "add_subdirectory(\"${_g3_lib_dir}/src\" gpu3gppchan)\n"
      )
      message(STATUS "Building gpu3GPPChan in ${_g3_build}")
      execute_process(
        COMMAND
          ${CMAKE_COMMAND} -S ${_g3_wrap} -B ${_g3_build} -DCMAKE_BUILD_TYPE=Release
          -DTR38901_REL18_PARAMS=ON -DCMAKE_CUDA_ARCHITECTURES=${NS3_CU3GPPCHAN_CUDA_ARCHITECTURES}
          -DCMAKE_CUDA_COMPILER=${CUDAToolkit_NVCC_EXECUTABLE} -Dmathdx_DIR=${_g3_mathdx_dir}
        RESULT_VARIABLE _g3_result
      )
      if(_g3_result EQUAL 0)
        execute_process(COMMAND ${CMAKE_COMMAND} --build ${_g3_build} --target gpu3gppchan
                                --parallel
        )
      endif()
      file(GLOB_RECURSE _g3_built "${_g3_build}/libgpu3gppchan.so")
    endif()
    set(CU3GPPCHAN_ROOT "${_g3_lib_dir}")
    if(_g3_built)
      list(GET _g3_built 0 CU3GPPCHAN_LIBRARY)
    endif()
  endif()
  if(NOT CUDAToolkit_FOUND)
    message(STATUS "3GPP channel GPU back-end: CUDA requested but no CUDA "
                   "runtime was found -- channel model stays on the CPU"
    )
  elseif((NOT EXISTS "${CU3GPPCHAN_ROOT}/src/chanModelsApi.hpp"
          AND NOT EXISTS "${CU3GPPCHAN_ROOT}/src/gpu3gppchanApi.hpp")
         OR NOT EXISTS "${CU3GPPCHAN_LIBRARY}"
  )
    message(STATUS "3GPP channel GPU back-end: CUDA toolkit found but gpu3GPPChan could "
                   "not be fetched or built -- channel model stays on the CPU"
    )
  else()
    set(NS3_3GPP_GPU_ACTIVE TRUE)
    set(NS3_3GPP_CUDA_ACTIVE TRUE)
    # sls-chan-aerial.h is not a public header, for the same reason as
    # three-gpp-channel-model-wgpu.h above.
    list(APPEND source_files model/sls-chan-aerial.cc model/sls-chan-cuda.cc)
    message(STATUS "3GPP channel GPU back-end: CUDA (${CU3GPPCHAN_ROOT})")
  endif()
endif()

if(NS3_3GPP_GPU_ACTIVE)
  list(APPEND source_files model/three-gpp-channel-model-wgpu-mezzanine.cc)
  list(APPEND header_files model/sls-chan-data-plane.h
                           model/three-gpp-channel-model-wgpu-mezzanine.h
  )
endif()

# Note: the webgpu link dependency is attached below with
# target_link_libraries(${libspectrum} PRIVATE webgpu) rather than through
# LIBRARIES_TO_LINK, because ns-3's build_lib emits install(EXPORT ...) rules
# that reject targets outside its export set, and the imported `webgpu`
# target is not (and should not be) installed.

build_lib(
  LIBNAME spectrum
  SOURCE_FILES ${source_files}
  HEADER_FILES ${header_files}
  LIBRARIES_TO_LINK
    ${libpropagation}
    ${libantenna}
    ${libbuildings}
  TEST_SOURCES
    test/spectrum-ideal-phy-test.cc
    test/spectrum-interference-test.cc
    test/spectrum-phased-array-tx-beam-test.cc
    test/spectrum-traced-callback-typedef-test-suite.cc
    test/spectrum-value-test.cc
    test/spectrum-waveform-generator-test.cc
    test/three-gpp-channel-calibration-test-suite.cc
    test/three-gpp-channel-test-suite.cc
    test/tv-helper-distribution-test.cc
    test/tv-spectrum-transmitter-test.cc
    test/two-ray-splm-test-suite.cc
    test/wraparound-model-test.cc
    ${sionna_test_sources}
)

# The GPU back-end carries scaffolding (diagnostic counters, packed-buffer
# offset constants, multi-backend fallback variables) that the production
# code paths do not currently read. Do not let those break the build under
# -Werror.
if(NS3_3GPP_CALIBRATION_TRACE)
  target_compile_definitions(${libspectrum} PRIVATE NS3_3GPP_CALIBRATION_TRACE=1)
  message(STATUS "3GPP channel calibration traces: ENABLED "
                 "(MEZ_PARAM_CSV / MEZ_H_STAT select the output files)"
  )
endif()

if(NS3_3GPP_GPU_ACTIVE)
  target_compile_options(${libspectrum} PRIVATE -Wno-error=unused-variable
                                                -Wno-error=unused-const-variable
                                                -Wno-error=unused-but-set-variable
  )
  target_compile_definitions(${libspectrum} PRIVATE NS3_3GPP_GPU=1)
  # Modules and programs that link spectrum detect the GPU channel model from
  # this definition, so that toggling the back-end changes their compile line
  # (and rebuilds them, ccache included). Only for source files: no public
  # header may change its layout on it.
  target_compile_definitions(${libspectrum} INTERFACE NS3_3GPP_GPU_CHANNEL_MODEL=1)
  # The test library guards its GPU-only cases on the same definition.
  if(TARGET spectrum-test)
    target_compile_definitions(spectrum-test PRIVATE NS3_3GPP_GPU=1)
  endif()
endif()

if(NS3_WEBGPU)
  # The WebGPU include directories and defines are needed only while
  # compiling spectrum's own translation units. BUILD_INTERFACE keeps them
  # out of the install interface, which would otherwise expose build-tree
  # paths.
  set(_webgpu_build_includes "")
  foreach(_inc IN LISTS WEBGPU_INCLUDES)
    list(APPEND _webgpu_build_includes "$<BUILD_INTERFACE:${_inc}>")
  endforeach()
  target_include_directories(${libspectrum} PRIVATE ${_webgpu_build_includes})
  target_compile_definitions(${libspectrum} PRIVATE ${WEBGPU_DEFS} NS3_WEBGPU=1)
  # PRIVATE so the link does not leak into ns-3's install export set.
  target_link_libraries(${libspectrum} PRIVATE webgpu)
  # Put the WebGPU runtime next to the spectrum library so that executables
  # linking against it find the implementation at run time.
  target_copy_webgpu_binaries(${libspectrum})

  # Dawn's D3D12 backend also needs the DirectX shader compiler at run time.
  # The Windows SDK ships it under Windows Kits\10\bin\<version>\x64; copy
  # the first version found next to the spectrum library. Without it Dawn
  # falls back to Vulkan.
  if(WEBGPU_BACKEND STREQUAL "DAWN" AND WIN32)
    file(GLOB _dxc_candidates
         "C:/Program Files (x86)/Windows Kits/10/bin/*/x64/dxcompiler.dll"
    )
    if(_dxc_candidates)
      list(GET _dxc_candidates 0 _dxc_dll)
      get_filename_component(_dxc_dir "${_dxc_dll}" DIRECTORY)
      message(STATUS "Copying the DirectX shader compiler from ${_dxc_dir}")
      configure_file("${_dxc_dir}/dxcompiler.dll"
                     "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/lib/dxcompiler.dll" COPYONLY
      )
      configure_file("${_dxc_dir}/dxil.dll"
                     "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/lib/dxil.dll" COPYONLY
      )
    else()
      message(WARNING "Dawn's D3D12 backend needs dxcompiler.dll and dxil.dll at run time, "
                      "but neither was found under the Windows Kits directory"
      )
    endif()
  endif()
endif()

if(NS3_3GPP_CUDA_ACTIVE)
  # CUDA back-end. libnvrtc compiles the data-plane kernels at start-up for
  # the generator's device, so the ns-3 build itself needs no CUDA compiler.
  target_compile_definitions(${libspectrum} PRIVATE NS3_CU3GPPCHAN=1)
  # A generator built from ns-3's fetch places wrapped sites per link; one
  # supplied through CU3GPPCHAN_ROOT may not.
  if(EXISTS "${CU3GPPCHAN_ROOT}/src/gpu3gppchanApi.hpp")
    file(STRINGS "${CU3GPPCHAN_ROOT}/src/gpu3gppchanApi.hpp" _g3_link_sites
         REGEX "setStatisChanModelLinkSiteLocations"
    )
    if(_g3_link_sites)
      target_compile_definitions(${libspectrum} PRIVATE NS3_CU3GPPCHAN_LINK_SITES=1)
    endif()
  endif()
  # The test library guards its CUDA-only cases on the same definition.
  if(TARGET spectrum-test)
    target_compile_definitions(spectrum-test PRIVATE NS3_CU3GPPCHAN=1)
  endif()
  target_include_directories(${libspectrum}
                             PRIVATE "$<BUILD_INTERFACE:${CU3GPPCHAN_ROOT}/src>"
                                     "$<BUILD_INTERFACE:${CU3GPPCHAN_ROOT}/src/ofdm_src>"
                                     "$<BUILD_INTERFACE:${CU3GPPCHAN_ROOT}/src/tdl_chan_src>"
                                     "$<BUILD_INTERFACE:${CU3GPPCHAN_ROOT}/src/cdl_chan_src>"
                                     "$<BUILD_INTERFACE:${CU3GPPCHAN_ROOT}/src/sls_chan_src>"
  )
  # CUDA 13 moved libcu++/CCCL under an architecture-specific target directory;
  # its public C++ types are part of the cu3gppchan ABI, so never mix targets.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(_cccl_target "sbsa-linux")
  else()
    set(_cccl_target "x86_64-linux")
  endif()
  set(_cccl_dir "${CUDAToolkit_TARGET_DIR}/include/cccl")
  if(NOT EXISTS "${_cccl_dir}/cuda/std/complex")
    set(_cccl_dir "/usr/local/cuda/targets/${_cccl_target}/include/cccl")
  endif()
  if(EXISTS "${_cccl_dir}/cuda/std/complex")
    target_include_directories(${libspectrum} PRIVATE "$<BUILD_INTERFACE:${_cccl_dir}>")
  endif()

  # cu3gppchan's headers include hdf5.h.
  find_package(HDF5 QUIET COMPONENTS C)
  if(HDF5_FOUND)
    target_include_directories(${libspectrum} PRIVATE "$<BUILD_INTERFACE:${HDF5_INCLUDE_DIRS}>")
  endif()
  # PRIVATE so the CUDA and cu3gppchan links do not leak into the export set.
  target_link_libraries(${libspectrum} PRIVATE "${CU3GPPCHAN_LIBRARY}" CUDA::cudart
                                               CUDA::nvrtc
  )
  # Follow the library that was actually linked. Hardcoding the default build
  # directory here makes a CU3GPPCHAN_LIBRARY pointing at another build (the
  # Rel-18 tables live in a second one) link one library and load the other,
  # which shows up only as a quiet shift in the drawn angular spreads.
  get_filename_component(_cu3gppchan_libdir "${CU3GPPCHAN_LIBRARY}" DIRECTORY)
  set_property(TARGET ${libspectrum} APPEND PROPERTY BUILD_RPATH
                                                     "${_cu3gppchan_libdir}"
  )
endif()
