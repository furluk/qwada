# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(model_mistral5_kernels STATIC
  src/models/mistral5/kernels/moe_ring.cu
  src/models/mistral5/kernels/ops.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu)
target_include_directories(model_mistral5_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_mistral5_kernels PUBLIC kernels)

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity tests/models/mistral5/kernels_parity.cpp)
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE model_mistral5_kernels ${_gpu_runtime_target})
  qwada_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  set_tests_properties(mistral5_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
