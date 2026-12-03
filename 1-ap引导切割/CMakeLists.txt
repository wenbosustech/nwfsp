cmake_minimum_required(VERSION 3.16)
project(nwfsp_ap_sahid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(nwfsp_ap_sahid src/main.cpp)
target_include_directories(nwfsp_ap_sahid PRIVATE src)

add_executable(nwfsp_v3_minimal src/main_v3.cpp)
target_include_directories(nwfsp_v3_minimal PRIVATE src)

add_executable(test_suite tests/test_suite.cpp)
target_include_directories(test_suite PRIVATE src)

add_executable(test_v3_minimal tests/test_v3_minimal.cpp)
target_include_directories(test_v3_minimal PRIVATE src)

if(MSVC)
    target_compile_options(nwfsp_ap_sahid PRIVATE /O2 /W4)
    target_compile_options(nwfsp_v3_minimal PRIVATE /O2 /W4)
    target_compile_options(test_suite PRIVATE /O2 /W4)
    target_compile_options(test_v3_minimal PRIVATE /O2 /W4)
else()
    target_compile_options(nwfsp_ap_sahid PRIVATE -O3 -march=native -Wall -Wextra)
    target_compile_options(nwfsp_v3_minimal PRIVATE -O3 -march=native -Wall -Wextra)
    target_compile_options(test_suite PRIVATE -O3 -march=native -Wall -Wextra)
    target_compile_options(test_v3_minimal PRIVATE -O3 -march=native -Wall -Wextra)
endif()

enable_testing()
add_test(NAME NwfspApSahidUnitTests COMMAND test_suite)
add_test(NAME NwfspV3MinimalUnitTests COMMAND test_v3_minimal)
