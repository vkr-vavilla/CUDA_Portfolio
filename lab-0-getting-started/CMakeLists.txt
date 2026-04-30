cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

include(FetchContent)
include(ExternalProject)

# Allow the user to specify a desired compiler version and install path
set(USER_SPECIFIED_C_COMPILER "" CACHE STRING "User-specified C compiler")
set(USER_SPECIFIED_CXX_COMPILER "" CACHE STRING "User-specified C++ compiler")
set(GPUTK_INSTALL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libgputk" CACHE PATH "Installation path for libgputk")

# Set compilers before project declaration
if(NOT "${USER_SPECIFIED_CXX_COMPILER}" STREQUAL "")
    set(CMAKE_CXX_COMPILER "${USER_SPECIFIED_CXX_COMPILER}")
endif()

if(NOT "${USER_SPECIFIED_C_COMPILER}" STREQUAL "")
    set(CMAKE_C_COMPILER "${USER_SPECIFIED_C_COMPILER}")
endif()

# Set CUDA flags before project declaration
set(CMAKE_CUDA_COMPILER_FLAGS "-allow-unsupported-compiler")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")
if(NOT "${USER_SPECIFIED_C_COMPILER}" STREQUAL "")
    set(CMAKE_CUDA_HOST_COMPILER "${USER_SPECIFIED_C_COMPILER}")
endif()

project(lab0 LANGUAGES CXX CUDA)

# Set C++ standard
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Define paths
set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Find CUDA
find_package(CUDA REQUIRED)

# Use ExternalProject for libgputk to control build and install steps
ExternalProject_Add(libgputk
    GIT_REPOSITORY https://github.com/ajdillhoff/libgputk.git
    GIT_TAG main
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${GPUTK_INSTALL_PATH}
        -DBUILD_SHARED_LIBS=ON
    BUILD_ALWAYS OFF
    TEST_COMMAND ""
)

# Add include and library directories
include_directories(${GPUTK_INSTALL_PATH})
include_directories(${GPUTK_INSTALL_PATH}/libgputk/include)
link_directories(${GPUTK_INSTALL_PATH}/libgputk/lib)

# Additional CUDA flags
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS}
    -allow-unsupported-compiler
)

# Collect source files
file(GLOB CUDA_SOURCES "${SRC_PATH}/*.cu")
file(GLOB CPP_SOURCES "${SRC_PATH}/*.cpp")

# Create main executable
add_executable(main ${CUDA_SOURCES})
target_link_libraries(main
    gputk
    m
    stdc++
)
add_dependencies(main libgputk)

# Create datagen executable
add_executable(datagen ${CPP_SOURCES})
target_link_libraries(datagen
    gputk
    m
    stdc++
)
add_dependencies(datagen libgputk)

# Set output directories
set_target_properties(main datagen
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/release")