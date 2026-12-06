cmake_minimum_required(VERSION 3.16)
project(llm_grpc_server)
set(CMAKE_CXX_STANDARD 17)

find_package(Threads REQUIRED)
find_package(OpenMP QUIET)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GRPCPP REQUIRED IMPORTED_TARGET grpc++ protobuf)

set(LLAMA_DIR   /home/xh/llama.cpp)
set(LLAMA_BUILD ${LLAMA_DIR}/build)

# ===== 探测库：优先静态 .a，回退 build/bin 下的动态 .so =====
set(USING_SHARED OFF)
file(GLOB LLAMA_LIBS ${LLAMA_BUILD}/src/*.a)
file(GLOB GGML_LIBS  ${LLAMA_BUILD}/ggml/src/*.a)
if(NOT LLAMA_LIBS)
    set(USING_SHARED ON)
    file(GLOB LLAMA_LIBS ${LLAMA_BUILD}/bin/libllama.so)
    if(NOT LLAMA_LIBS)
        file(GLOB LLAMA_LIBS ${LLAMA_BUILD}/bin/libllama.so.[0-9]*)
    endif()
    file(GLOB GGML_LIBS ${LLAMA_BUILD}/bin/libggml.so* ${LLAMA_BUILD}/bin/libggml-*.so*)
endif()
message(STATUS "llama libs: ${LLAMA_LIBS}")
message(STATUS "ggml  libs: ${GGML_LIBS}")
list(LENGTH LLAMA_LIBS N_L)
if(N_L EQUAL 0)
    message(FATAL_ERROR "llama 库还是没找到，把 build/bin 的 ls 输出发给助手")
endif()

add_executable(server server.cpp llm_chat.grpc.pb.cc llm_chat.pb.cc)
target_include_directories(server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include)
target_link_libraries(server PRIVATE
    PkgConfig::GRPCPP
    Threads::Threads
    -Wl,--start-group
        ${LLAMA_LIBS} ${GGML_LIBS}
    -Wl,--end-group
    ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(server PRIVATE OpenMP::OpenMP_CXX)
endif()
if(USING_SHARED)
    # 让 server 运行时能自己找到 build/bin 下的 .so
    target_link_options(server PRIVATE "-Wl,-rpath,${LLAMA_BUILD}/bin")
endif()

add_executable(client client.cpp llm_chat.grpc.pb.cc llm_chat.pb.cc)
target_include_directories(client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(client PRIVATE
    PkgConfig::GRPCPP
    Threads::Threads)
