cmake_minimum_required(VERSION 3.15)
project(optix_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(optix_core src/bindings.cpp)
target_include_directories(optix_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
  target_compile_options(optix_core PRIVATE /O2 /bigobj)
else()
  target_compile_options(optix_core PRIVATE -O3)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(optix_core PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
