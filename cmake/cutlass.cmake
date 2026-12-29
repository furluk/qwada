# The CUTLASS headers for the fused products, looked up once for the engine and the vision library: `_cutlass_include` is empty
# without them, and the kernels then come from cuBLAS and separate launches.
include_guard(GLOBAL)
option(QWADA_CUTLASS "Build fused kernels when CUTLASS headers are available" ON)
set(QWADA_CUTLASS_ROOT "" CACHE PATH "CUTLASS source directory for the fused kernels")
if(QWADA_CUTLASS)
  if(QWADA_CUTLASS_ROOT)
    set(_cutlass_include "${QWADA_CUTLASS_ROOT}/include")
    if(NOT EXISTS "${_cutlass_include}/cutlass/gemm/device/gemm.h")
      message(FATAL_ERROR "QWADA_CUTLASS_ROOT must contain include/cutlass/gemm/device/gemm.h")
    endif()
  else()
    find_path(_cutlass_include cutlass/gemm/device/gemm.h NO_CACHE
      HINTS ENV CUTLASS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../third_party/cutlass" PATH_SUFFIXES include)
    if(NOT _cutlass_include)
      message(WARNING "CUTLASS headers not found: building the slower prompt and image kernels (docs/installation.md)")
    endif()
  endif()
endif()
