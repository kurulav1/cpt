add_library(cpt_linalg STATIC
    linalg_collective.cpp
    linalg_runtime.cpp
    linalg_cuda.cu
)

target_include_directories(cpt_linalg PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(cpt_linalg PUBLIC
    CUDA::cudart
    CUDA::cublas
)

set_target_properties(cpt_linalg PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
