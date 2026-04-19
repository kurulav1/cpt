cmake_minimum_required(VERSION 3.22)
project(cpt_llm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CPT_DEFAULT_CUDA_ARCHITECTURES "native")
else()
    set(CPT_DEFAULT_CUDA_ARCHITECTURES "")
endif()
set(CPT_CUDA_ARCHITECTURES "${CPT_DEFAULT_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures override, for example native, 120-real, 89, or 80-real")
if(CPT_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES ${CPT_CUDA_ARCHITECTURES})
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(CPT_DATA_SOURCES
    src/data_loader.cpp
    src/dataset_metadata.cpp
)

add_subdirectory(src/linalg)

set(CPT_APP_SOURCES
    src/main.cpp
    src/model_config.cpp
    src/model_runtime.cpp
    src/transformer.cpp
    ${CPT_DATA_SOURCES}
)

add_executable(cpt_llm ${CPT_APP_SOURCES})

target_include_directories(cpt_llm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(cpt_llm PRIVATE cpt_linalg)

enable_testing()

if(CMAKE_CONFIGURATION_TYPES)
    set(CPT_LLM_TEST_EXECUTABLE "$<CONFIG>/cpt_llm${CMAKE_EXECUTABLE_SUFFIX}")
else()
    set(CPT_LLM_TEST_EXECUTABLE "cpt_llm${CMAKE_EXECUTABLE_SUFFIX}")
endif()
add_test(
    NAME prepare_dataset_tests
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prepare_dataset.py ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(
    NAME data_loader_cli_tests
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_data_loader_cli.py ${CPT_LLM_TEST_EXECUTABLE}
)
set_tests_properties(data_loader_cli_tests PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(
    NAME tiny_training_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tiny_training.py ${CMAKE_CURRENT_SOURCE_DIR} ${CPT_LLM_TEST_EXECUTABLE}
)
set_tests_properties(tiny_training_test PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(
    NAME create_tiny_llm_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_create_tiny_llm.py ${CMAKE_CURRENT_SOURCE_DIR} ${CPT_LLM_TEST_EXECUTABLE}
)
set_tests_properties(create_tiny_llm_test PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
