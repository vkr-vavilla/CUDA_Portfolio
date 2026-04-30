set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Collect source files
file(GLOB CUDA_SOURCES "${SRC_PATH}/*.cu")
file(GLOB DATAGEN_SOURCES "${SRC_PATH}/dataset_generator.cpp")

# Create main executable
add_executable(reduce_test ${CUDA_SOURCES} "${SRC_PATH}/main_test.cpp")
target_include_directories(reduce_test PRIVATE ${COMMON_INCLUDE_DIRS})
target_link_directories(reduce_test PRIVATE ${COMMON_LINK_DIRS})
target_link_libraries(reduce_test ${COMMON_LIBS})
add_dependencies(reduce_test libgputk)

# Create datagen executable
add_executable(reduce_datagen ${DATAGEN_SOURCES})
target_include_directories(reduce_datagen PRIVATE ${COMMON_INCLUDE_DIRS})
target_link_directories(reduce_datagen PRIVATE ${COMMON_LINK_DIRS})
target_link_libraries(reduce_datagen ${COMMON_LIBS})
add_dependencies(reduce_datagen libgputk)

# Set output directories
set_target_properties(reduce_test reduce_datagen
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/release")