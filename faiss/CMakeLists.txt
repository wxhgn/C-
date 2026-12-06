cmake_minimum_required(VERSION 3.16)
project(faiss_rag_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# FAISS 的 CMake 配置里引用了 OpenMP::OpenMP_CXX 这个 imported target，
# 但它自己不负责找。必须在 find_package(FAISS) 之前定义出来。
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(FAISS CONFIG REQUIRED)

enable_testing()

# 不同版本的 FAISS 导出的 target 名字不一样，两个都兼容一下
if(TARGET faiss::faiss)
  set(FAISS_TARGET faiss::faiss)
else()
  set(FAISS_TARGET faiss)
endif()

# 推理模块里的纯逻辑：无模型依赖，单元测试直接链接这个库
add_library(inference_core STATIC inference_core.cpp)
target_include_directories(inference_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

# ============================================================
# 目标 1：FAISS 基础示例
# 兼容把 faiss_demo.cpp 拷成 faiss.cpp 的情况
# ============================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/faiss.cpp")
  set(FAISS_DEMO_SRC faiss.cpp)
else()
  set(FAISS_DEMO_SRC faiss_demo.cpp)
endif()

add_executable(faiss_demo ${FAISS_DEMO_SRC})
target_link_libraries(faiss_demo PRIVATE ${FAISS_TARGET} OpenMP::OpenMP_CXX)

# ============================================================
# 目标 1a：日志模块（有 spdlog 用 spdlog，否则降级到 stderr）
# ============================================================
add_library(app_log STATIC app_log.cpp)
target_link_libraries(app_log PUBLIC Threads::Threads)

find_package(spdlog QUIET)
if(spdlog_FOUND)
  target_link_libraries(app_log PUBLIC spdlog::spdlog)
  target_compile_definitions(app_log PUBLIC RAG_SPDLOG=1)
  message(STATUS "已启用 spdlog 日志（请求/耗时/错误）")
else()
  find_path(_spdlog_h NAMES spdlog/spdlog.h PATHS /usr/local/include /usr/include)
  find_library(_spdlog_lib NAMES spdlog PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
  if(_spdlog_h AND _spdlog_lib)
    target_include_directories(app_log PUBLIC "${_spdlog_h}")
    target_link_libraries(app_log PUBLIC "${_spdlog_lib}")
    target_compile_definitions(app_log PUBLIC RAG_SPDLOG=1)
    message(STATUS "已启用 spdlog 日志（回退探测: ${_spdlog_lib}）")
  else()
    message(WARNING "未找到 spdlog：日志降级到 stderr。安装：sudo apt install libspdlog-dev")
  endif()
endif()

# ============================================================
# 目标 1b：限流模块（令牌桶 / 漏桶），只依赖线程库
# ============================================================
add_library(rate_limiter STATIC rate_limiter.cpp)
target_link_libraries(rate_limiter PUBLIC Threads::Threads)

add_executable(rate_limiter_demo rate_limiter_demo.cpp)
target_link_libraries(rate_limiter_demo PRIVATE rate_limiter)

# ============================================================
# 目标 1c：请求路由 / 负载均衡（只依赖线程库）
# ============================================================
add_library(router STATIC router.cpp)
target_link_libraries(router PUBLIC Threads::Threads)

add_executable(router_demo router_demo.cpp)
target_link_libraries(router_demo PRIVATE router)

# ============================================================
# 目标 2：简易 RAG（额外依赖 llama.cpp）
#
# 三种方式，按优先级：
#   1) -DLLAMA_INCLUDE_DIR=... -DLLAMA_LIBRARY=...   手动指定预编译库
#   2) -DLLAMA_CPP_DIR=/home/xh/llama.cpp            把源码当子目录直接编译
#   3) 什么也不传，自动探测 /home/xh/llama.cpp
# ============================================================
set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp 源码根目录，例如 /home/xh/llama.cpp")
set(LLAMA_INCLUDE_DIR "" CACHE PATH "llama.h 所在目录（可选）")
set(LLAMA_LIBRARY "" CACHE FILEPATH "libllama 库文件（可选）")

set(_llama_target "")
set(_llama_libs "")
set(_llama_inc "")

if(LLAMA_INCLUDE_DIR AND LLAMA_LIBRARY)
  set(_llama_inc "${LLAMA_INCLUDE_DIR}")
  set(_llama_libs "${LLAMA_LIBRARY}")
  message(STATUS "使用手动指定的 llama.cpp: ${LLAMA_LIBRARY}")
else()
  # 定位源码目录：用户给的优先，其次默认路径
  set(_llama_src "")
  if(LLAMA_CPP_DIR AND EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    set(_llama_src "${LLAMA_CPP_DIR}")
  elseif(EXISTS "/home/xh/llama.cpp/CMakeLists.txt")
    set(_llama_src "/home/xh/llama.cpp")
  endif()

  if(_llama_src)
    # 直接编源码，头文件路径和 ggml 依赖由 llama.cpp 自己的 CMake 带出来，
    # 不需要你先 make install，也不怕 find_library 缓存了 NOTFOUND。
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    add_subdirectory(${_llama_src} ${CMAKE_BINARY_DIR}/llama_build EXCLUDE_FROM_ALL)

    if(TARGET llama)
      set(_llama_target llama)
    elseif(TARGET llama-static)
      set(_llama_target llama-static)
    endif()
    message(STATUS "使用 llama.cpp 源码目录: ${_llama_src}")
  else()
    # 兜底：只装了预编译库的情况
    find_path(_llama_h NAMES llama.h PATHS /usr/local/include /usr/include)
    find_library(_llama_lib NAMES llama PATHS /usr/local/lib /usr/lib)
    if(_llama_h AND _llama_lib)
      set(_llama_inc "${_llama_h}")
      set(_llama_libs "${_llama_lib}")
      foreach(_g ggml ggml-base ggml-cpu ggml-blas)
        unset(_ggml_lib CACHE)
        find_library(_ggml_lib NAMES ${_g} PATHS /usr/local/lib /usr/lib)
        if(_ggml_lib)
          list(APPEND _llama_libs ${_ggml_lib})
        endif()
      endforeach()
      message(STATUS "使用预编译 llama.cpp: ${_llama_lib}")
    endif()
  endif()
endif()

if(_llama_target OR (_llama_inc AND _llama_libs))
  # RAG 服务层：做成静态库，供 demo 和你自己的 gRPC 服务复用
  add_library(rag_service STATIC rag_service.cpp)
  target_include_directories(rag_service PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  if(_llama_inc)
    target_include_directories(rag_service PRIVATE ${_llama_inc})
  endif()
  target_link_libraries(rag_service PUBLIC
    inference_core
    ${FAISS_TARGET}
    ${_llama_target}
    ${_llama_libs}
    OpenMP::OpenMP_CXX
    Threads::Threads
    ${CMAKE_DL_LIBS}
    m)

  # 目标 2a：原来的单文件 RAG demo
  add_executable(rag_demo rag_demo.cpp)
  if(_llama_inc)
    target_include_directories(rag_demo PRIVATE ${_llama_inc})
  endif()
  target_link_libraries(rag_demo PRIVATE
    ${FAISS_TARGET}
    ${_llama_target}
    ${_llama_libs}
    OpenMP::OpenMP_CXX
    Threads::Threads
    ${CMAKE_DL_LIBS}
    m)

  # 目标 2b：服务化用法 demo（演示建库/落盘/加载/流式问答）
  add_executable(rag_service_demo rag_service_demo.cpp)
  target_link_libraries(rag_service_demo PRIVATE rag_service)

  # ============================================================
  # 目标 2c：gRPC + RAG 服务端
  # 需要本机装了 protobuf / gRPC 开发包：
  #   sudo apt install libprotobuf-dev protobuf-compiler libgrpc++-dev protobuf-compiler-grpc
  # 找不到就只跳过这个目标，其他 demo 照常构建。
  # ============================================================
  find_package(Protobuf QUIET)
  find_package(gRPC CONFIG QUIET)

  # 回退：apt 老版本或手动编译安装的 gRPC 常常没有 CMake config 文件。
  # 这时直接按头文件/库文件定位，并凑出同名 imported target，后面写法不变。
  if(NOT Protobuf_FOUND OR NOT gRPC_FOUND)
    find_path(_grpc_inc NAMES grpcpp/grpcpp.h PATHS /usr/local/include /usr/include)
    find_library(_grpc_lib NAMES grpc++ PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
    find_path(_proto_inc NAMES google/protobuf/message.h PATHS /usr/local/include /usr/include)
    find_library(_proto_lib NAMES protobuf PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
    if(_grpc_inc AND _grpc_lib AND _proto_inc AND _proto_lib)
      if(NOT TARGET gRPC::grpc++)
        add_library(gRPC::grpc++ INTERFACE IMPORTED)
        set_target_properties(gRPC::grpc++ PROPERTIES
          INTERFACE_INCLUDE_DIRECTORIES "${_grpc_inc};${_proto_inc}"
          INTERFACE_LINK_LIBRARIES "${_grpc_lib};${_proto_lib}")
      endif()
      if(NOT TARGET protobuf::libprotobuf)
        add_library(protobuf::libprotobuf INTERFACE IMPORTED)
        set_target_properties(protobuf::libprotobuf PROPERTIES
          INTERFACE_INCLUDE_DIRECTORIES "${_proto_inc}"
          INTERFACE_LINK_LIBRARIES "${_proto_lib}")
      endif()
      set(Protobuf_FOUND TRUE)
      set(gRPC_FOUND TRUE)
      message(STATUS "gRPC/protobuf 通过头文件+库文件回退定位成功")
    endif()
  endif()

  if(Protobuf_FOUND AND gRPC_FOUND)
    find_program(_protoc NAMES protoc PATHS /usr/local/bin /usr/bin)
    if(NOT _protoc AND Protobuf_PROTOC_EXECUTABLE)
      set(_protoc "${Protobuf_PROTOC_EXECUTABLE}")
    endif()
    find_program(_grpc_plugin NAMES grpc_cpp_plugin PATHS /usr/local/bin /usr/bin)
    # find_program 的结果会缓存；如果插件后来被卸载/替换，缓存里会留一个坏路径，
    # 直到 make 阶段才报 "program not found or is not executable"。这里提前验一次。
    if(_grpc_plugin AND UNIX)
      execute_process(COMMAND test -x "${_grpc_plugin}" RESULT_VARIABLE _plugin_x)
      if(NOT _plugin_x EQUAL 0)
        message(FATAL_ERROR
          "grpc_cpp_plugin 不可执行：${_grpc_plugin}\n"
          "修复：sudo apt install --reinstall protobuf-compiler-grpc\n"
          "然后删除 build 目录重新 cmake（清掉缓存的坏路径）。")
      endif()
      # 文件存在且有 x 权限，但可能缺动态库，导致 protoc 调用时报
      # "program not found or is not executable"。配置阶段先查一遍。
      execute_process(COMMAND ldd "${_grpc_plugin}"
                      OUTPUT_VARIABLE _ldd_out ERROR_QUIET)
      if(_ldd_out MATCHES "not found")
        string(REGEX MATCHALL "[^ \t\n]+ not found" _missing "${_ldd_out}")
        message(FATAL_ERROR
          "grpc_cpp_plugin 缺少动态库：${_missing}\n"
          "修复：sudo apt install --reinstall protobuf-compiler-grpc libgrpc++-dev && sudo ldconfig\n"
          "然后删除 build 目录重新 cmake。")
      endif()
    endif()
    set(_proto_in "${CMAKE_CURRENT_SOURCE_DIR}/llm_chat.proto")
    if(_protoc AND _grpc_plugin AND EXISTS "${_proto_in}")
      set(_pb_cc   "${CMAKE_CURRENT_BINARY_DIR}/llm_chat.pb.cc")
      set(_pb_h    "${CMAKE_CURRENT_BINARY_DIR}/llm_chat.pb.h")
      set(_grpc_cc "${CMAKE_CURRENT_BINARY_DIR}/llm_chat.grpc.pb.cc")
      set(_grpc_h  "${CMAKE_CURRENT_BINARY_DIR}/llm_chat.grpc.pb.h")
      add_custom_command(
        OUTPUT "${_pb_cc}" "${_pb_h}" "${_grpc_cc}" "${_grpc_h}"
        COMMAND "${_protoc}"
          ARGS --cpp_out "${CMAKE_CURRENT_BINARY_DIR}"
               --grpc_out "${CMAKE_CURRENT_BINARY_DIR}"
               --proto_path "${CMAKE_CURRENT_SOURCE_DIR}"
               "--plugin=protoc-gen-grpc=${_grpc_plugin}"
               "${_proto_in}"
        DEPENDS "${_proto_in}"
        COMMENT "Generating protobuf/gRPC stubs from llm_chat.proto"
        VERBATIM)
      # proto stub 抽成 OBJECT 库：服务端和客户端共用同一份生成代码，
      # 只生成/编译一次，两个目标都链接它。
      add_library(llm_chat_proto OBJECT "${_pb_cc}" "${_grpc_cc}")
      target_include_directories(llm_chat_proto PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
      target_link_libraries(llm_chat_proto PUBLIC gRPC::grpc++ protobuf::libprotobuf)

      add_executable(grpc_rag_server grpc_rag_integration.cpp)
      target_include_directories(grpc_rag_server PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}" "${_llama_inc}")
      target_link_libraries(grpc_rag_server PRIVATE
        llm_chat_proto rag_service rate_limiter app_log gRPC::grpc++ protobuf::libprotobuf)

      # 带路由的客户端：一致性哈希把 user_id 映射到不同实例，
      # 只依赖 stub + router，不需要 llama.cpp / FAISS 模型。
      add_executable(grpc_rag_client grpc_rag_client.cpp)
      target_include_directories(grpc_rag_client PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
      target_link_libraries(grpc_rag_client PRIVATE llm_chat_proto router app_log)

      # Redis 缓存：找到 hiredis 就编真实现，否则编空实现（--redis 被忽略）
      find_path(_hiredis_inc NAMES hiredis/hiredis.h PATHS /usr/local/include /usr/include)
      find_library(_hiredis_lib NAMES hiredis PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
      if(_hiredis_inc AND _hiredis_lib)
        target_sources(grpc_rag_server PRIVATE redis_cache.cpp)
        target_include_directories(grpc_rag_server PRIVATE "${_hiredis_inc}")
        target_link_libraries(grpc_rag_server PRIVATE "${_hiredis_lib}")
        target_compile_definitions(grpc_rag_server PRIVATE RAG_REDIS=1)
        message(STATUS "已启用 Redis 问答缓存（hiredis: ${_hiredis_lib}）")
      else()
        target_sources(grpc_rag_server PRIVATE redis_cache_stub.cpp)
        message(WARNING "未找到 hiredis：grpc_rag_server 使用空缓存实现，--redis 参数将被忽略")
      endif()

      message(STATUS "已启用 grpc_rag_server 目标（llm_chat.proto -> gRPC stub）")
      message(STATUS "  protoc=${_protoc}, grpc_cpp_plugin=${_grpc_plugin}")
    else()
      message(WARNING
        "跳过 grpc_rag_server：需要 llm_chat.proto + protoc + grpc_cpp_plugin。\n"
        "当前 protoc=${_protoc}, grpc_cpp_plugin=${_grpc_plugin}")
    endif()
  else()
    message(WARNING
      "跳过 grpc_rag_server：未找到 protobuf/gRPC。\n"
      "Protobuf_FOUND=${Protobuf_FOUND}, gRPC_FOUND=${gRPC_FOUND}\n"
      "回退探测：_grpc_inc=${_grpc_inc}, _grpc_lib=${_grpc_lib}, "
      "_proto_inc=${_proto_inc}, _proto_lib=${_proto_lib}\n"
      "安装：sudo apt install libprotobuf-dev protobuf-compiler libgrpc++-dev protobuf-compiler-grpc\n"
      "装完必须删掉 build 目录再重新 cmake（find_* 的 NOTFOUND 会被缓存）。")
  endif()
else()
  message(WARNING
    "llama.cpp 未找到，跳过 rag_service / rag_demo。\n"
    "试试：cmake -S . -B build -DLLAMA_CPP_DIR=/home/xh/llama.cpp\n"
    "若之前配置过，先删掉 build 目录再试（find_* 结果会被缓存）。")
endif()

# ============================================================
# 目标 4：GTest 单元测试
#   test_inference_core : 纯逻辑，不装模型、不装 gRPC 也能跑
#   test_rag_service    : 真实模型；模型缺失时自动 GTEST_SKIP
# ============================================================
find_package(GTest QUIET)

set(_gtest_libs "")
set(_gtest_extra_inc "")

if(GTest_FOUND)
  if(TARGET GTest::gtest_main)
    set(_gtest_libs GTest::gtest_main)
  elseif(TARGET GTest::Main AND TARGET GTest::GTest)
    set(_gtest_libs GTest::Main GTest::GTest)
  elseif(GTEST_MAIN_LIBRARIES AND GTEST_LIBRARIES)
    set(_gtest_libs ${GTEST_MAIN_LIBRARIES} ${GTEST_LIBRARIES})
  endif()
else()
  # 回退：手动定位，兼容只装了头文件和静态库的发行版
  find_path(_gtest_h NAMES gtest/gtest.h PATHS /usr/local/include /usr/include)
  find_library(_gtest_a NAMES gtest PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
  find_library(_gtest_main_a NAMES gtest_main PATHS /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
  if(_gtest_h AND _gtest_a AND _gtest_main_a)
    if(NOT TARGET GTest::gtest)
      add_library(GTest::gtest STATIC IMPORTED)
      set_target_properties(GTest::gtest PROPERTIES
        IMPORTED_LOCATION "${_gtest_a}"
        INTERFACE_INCLUDE_DIRECTORIES "${_gtest_h}")
    endif()
    if(NOT TARGET GTest::gtest_main)
      add_library(GTest::gtest_main STATIC IMPORTED)
      set_target_properties(GTest::gtest_main PROPERTIES
        IMPORTED_LOCATION "${_gtest_main_a}"
        INTERFACE_LINK_LIBRARIES GTest::gtest)
    endif()
    set(_gtest_libs GTest::gtest_main)
    set(_gtest_extra_inc "${_gtest_h}")
  endif()
endif()

if(_gtest_libs)
  add_executable(test_inference_core test_inference_core.cpp)
  target_include_directories(test_inference_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" ${_gtest_extra_inc})
  target_link_libraries(test_inference_core PRIVATE
    inference_core ${_gtest_libs} Threads::Threads)
  add_test(NAME inference_core COMMAND test_inference_core)

  if(TARGET rag_service)
    add_executable(test_rag_service test_rag_service.cpp)
    target_include_directories(test_rag_service PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}" ${_gtest_extra_inc})
    target_link_libraries(test_rag_service PRIVATE
      rag_service ${_gtest_libs} Threads::Threads)
    add_test(NAME rag_service_integration COMMAND test_rag_service)
  endif()

  message(STATUS "已启用 GTest：test_inference_core；"
                 "若 rag_service 可用则同时构建 test_rag_service")
else()
  message(WARNING
    "未找到 GTest，跳过单元测试。安装：sudo apt install libgtest-dev cmake\n"
    "若 /usr/lib 下没有 libgtest.a：cd /usr/src/googletest && "
    "sudo cmake -S . -B build && sudo cmake --build build --target install\n"
    "装完删掉 build 目录重新 cmake（find_* 结果会被缓存）。")
endif()
