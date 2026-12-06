#include "app_log.h"

#include <ctime>
#include <iostream>
#include <mutex>

// RAG_SPDLOG 由 CMake 探测到 spdlog 时定义；没有就走降级实现
#ifdef RAG_SPDLOG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#endif

namespace applog {
namespace {

std::mutex g_log_mtx;

std::string timestamp() {
    std::time_t t = std::time(nullptr);
    char buf[32] = {0};
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

// 降级输出：timestamp [LEVEL] message
void fallback(const char* level, const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_log_mtx);
    std::cerr << "[" << timestamp() << "] [" << level << "] " << msg << "\n";
}

} // namespace

void init(const std::string& log_file) {
#ifdef RAG_SPDLOG
    try {
        std::vector<spdlog::sink_ptr> sinks;
        sinks.push_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
        if (!log_file.empty())
            sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file, true));
      //新建一个日志器，之后往logger打日志，日志会同时送到所有sink
            auto logger = std::make_shared<spdlog::logger>("rag", sinks.begin(), sinks.end());
        logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
        //info debug这类日志先放在内存缓冲区，不立刻写磁盘提升赋能
        //一旦出现warn，error，critical，强制刷到磁盘，防止程序崩溃时重要报错还留在内存丢了
        logger->flush_on(spdlog::level::warn);
        //把这个logger设置成spdlog全局默认log容器
        spdlog::set_default_logger(logger);
        spdlog::set_level(spdlog::level::info);
    } catch (const std::exception& e) {
        std::cerr << "[log] spdlog init failed, fallback to stderr: " << e.what() << "\n";
    }
#else
    if (!log_file.empty()) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        std::cerr << "[log] 未编译 spdlog 支持，--log 参数被忽略\n";
    }
#endif
}

void emit(Level lv, const std::string& msg) {
#ifdef RAG_SPDLOG
    switch (lv) {
        case Level::Info:  spdlog::info("{}", msg);  break;
        case Level::Warn:  spdlog::warn("{}", msg);  break;
        case Level::Error: spdlog::error("{}", msg); break;
    }
#else
    switch (lv) {
        case Level::Info:  fallback("INFO ", msg); break;
        case Level::Warn:  fallback("WARN ", msg); break;
        case Level::Error: fallback("ERROR", msg); break;
    }
#endif
}

Elapsed::~Elapsed() {
    emit(Level::Info, tag_ + " 耗时 " + std::to_string(ms()) + " ms");
}

} // namespace applog
