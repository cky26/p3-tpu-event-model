cmake_minimum_required(VERSION 3.18)
project(p3-tpu-event-model CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release flags
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

include(cmake/FetchDeps.cmake)

add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)

enable_testing()
