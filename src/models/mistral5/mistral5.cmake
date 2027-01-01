# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(model_mistral5_kernels STATIC
  src/models/mistral5/kernels/draft_pick.cu
  src/models/mistral5/kernels/gdp_prompt.cu
  src/models/mistral5/kernels/moe_ring.cu
  src/models/mistral5/kernels/ops.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/sdsa_select.cu
  src/models/mistral5/kernels/streams.cu
  src/models/mistral5/kernels/vision.cu
  src/models/mistral5/kernels/vision_attention.cu)
target_include_directories(model_mistral5_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_mistral5_kernels PUBLIC kernels)
include(${CMAKE_CURRENT_LIST_DIR}/../../../cmake/cutlass.cmake)
if(QWADA_CUTLASS AND _cutlass_include)
  set(_mistral5_fused src/models/mistral5/kernels/prompt_products_cutlass.cu src/models/mistral5/kernels/vision_products_cutlass.cu)
  target_sources(model_mistral5_kernels PRIVATE ${_mistral5_fused})
  set_source_files_properties(${_mistral5_fused} PROPERTIES
    INCLUDE_DIRECTORIES "${_cutlass_include}" COMPILE_OPTIONS "--expt-relaxed-constexpr")
else()
  target_sources(model_mistral5_kernels PRIVATE src/models/mistral5/kernels/fused_products_none.cpp)
endif()

add_library(model_mistral5 STATIC
  src/models/mistral5/adapter.cpp
  src/models/mistral5/cells.cpp
  src/models/mistral5/draft_vocab.cpp
  src/models/mistral5/experts.cpp
  src/models/mistral5/model.cpp
  src/models/mistral5/pack.cpp
  src/models/mistral5/placement.cpp
  src/models/mistral5/prompt.cpp
  src/models/mistral5/prompt_blocks.cpp
  src/models/mistral5/session.cpp
  src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_prompt.cpp
  src/models/mistral5/session_state.cpp
  src/models/mistral5/tokenizer/pretok.cpp
  src/models/mistral5/vision.cpp
  src/models/mistral5/window.cpp
  src/models/mistral5/window_blocks.cpp
  src/models/mistral5/window_cells.cpp
  src/models/mistral5/window_draft.cpp)
target_include_directories(model_mistral5 PRIVATE ${_gpu_include_directories})
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_mistral5 PUBLIC model tokenizer core tiers kernels_cpu model_mistral5_kernels prefill_mx vision_core ${_gpu_blas_target}
                      ${_gpu_runtime_target})
target_link_libraries(models PUBLIC model_mistral5)

if(BUILD_TESTING)
  add_executable(mistral5_pretok_test tests/models/mistral5/pretok_test.cpp src/models/mistral5/tokenizer/pretok.cpp
                 src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(mistral5_pretok_test PRIVATE include src)
  qwada_cpu_test(NAME mistral5_pretok_test COMMAND mistral5_pretok_test)
  add_executable(mistral5_placement_test tests/models/mistral5/placement_test.cpp src/models/mistral5/placement.cpp)
  target_include_directories(mistral5_placement_test PRIVATE include src)
  qwada_cpu_test(NAME mistral5_placement_test COMMAND mistral5_placement_test)
  add_executable(mistral5_vision_test tests/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  qwada_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_kernels_parity tests/models/mistral5/kernels_parity.cpp)
  target_include_directories(mistral5_kernels_parity PRIVATE src ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE model_mistral5_kernels ${_gpu_blas_target} ${_gpu_runtime_target})
  qwada_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  set_tests_properties(mistral5_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(mistral5_cells_test tests/models/mistral5/cells_test.cpp)
  target_link_libraries(mistral5_cells_test PRIVATE model_mistral5)
  qwada_gpu_test(NAME mistral5_cells_test COMMAND mistral5_cells_test)
  set_tests_properties(mistral5_cells_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
